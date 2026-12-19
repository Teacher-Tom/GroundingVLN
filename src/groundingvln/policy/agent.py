from __future__ import annotations

import json
import logging
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from groundingvln.common.prompts import (
    NAV_SFT_MAX_HISTORY_TURNS,
    NAV_SFT_MAX_PATH_CONTEXT_IMAGES,
)
from groundingvln.execution.mapper import PointCloudMapper
from groundingvln.habitatsim.simulator import PolarAction, SimWrapper

from .control import ControlMixin
from .decisions import DecisionMixin
from .navigation import NavigationMixin
from .perception import PerceptionMixin
from .recovery import RecoveryMixin
from .rules import (
    _STOP_BY_LANDMARK_RE,
    _as_bool,
    _cot_turn_intent_override_enabled,
    _env_flag,
    _mapper_sensor_depth_range,
)


class GroundingVLNAgent(
    RecoveryMixin, PerceptionMixin, DecisionMixin, NavigationMixin, ControlMixin
):
    """Orchestrate grounded decisions, low-level movement and recovery."""

    def __init__(
        self,
        sim_wrapper: SimWrapper,
        config: dict,
        instruction: str,
        initial_position=None,
        initial_rotation=None,
        model_name_or_path: Optional[str] = None,
        max_new_tokens: int = 1024,
        max_history_turns: int = NAV_SFT_MAX_HISTORY_TURNS,
        inference_url: Optional[str] = None,
        instruction_decomposition: Optional[Dict[str, Any]] = None,
    ):
        self.sim_wrapper = sim_wrapper
        self.config = config
        self.instruction = instruction
        self.forward_step = config.get("forward_step", 1.0)
        command_turn_deg = float(
            config.get(
                "turn_angle_deg", os.environ.get("GROUNDINGVLN_NAV_SFT_TURN_ANGLE_DEG", "90")
            )
        )
        if not np.isfinite(command_turn_deg) or not 0.0 < command_turn_deg <= 180.0:
            raise ValueError("Command turn angle must be in (0, 180] degrees")
        self.turn_angle_rad = np.deg2rad(command_turn_deg)
        self._auxiliary_depth_enabled = _as_bool(
            config.get(
                "qwen35_nav_sft_auxiliary_depth",
                os.environ.get("GROUNDINGVLN_NAV_SFT_AUXILIARY_DEPTH", "1"),
            )
        )
        self.max_new_tokens = int(max_new_tokens)
        self.max_history_turns = int(max_history_turns)
        # Optional RGB-only geometry is an observation adapter, not a change to
        # the simulator controller.  Keeping it default-off preserves the
        # original simulator-depth / simulator-pose execution byte-for-byte.
        self.estimated_geometry = _as_bool(
            config.get(
                "qwen35_nav_sft_estimated_geometry",
                os.environ.get("GROUNDINGVLN_NAV_SFT_ESTIMATED_GEOMETRY"),
            ),
            default=False,
        )
        self.projection_ground_support_check = _as_bool(
            config.get(
                "qwen35_nav_sft_projection_ground_support_check",
                os.environ.get("GROUNDINGVLN_NAV_SFT_PROJECTION_GROUND_SUPPORT_CHECK"),
            ),
            default=True,
        )
        raw_path_planner = (
            str(
                config.get(
                    "qwen35_nav_sft_path_planner",
                    os.environ.get("GROUNDINGVLN_NAV_SFT_PATH_PLANNER", "mapper"),
                )
                or "mapper"
            )
            .strip()
            .lower()
            .replace("-", "_")
        )
        path_planner_aliases = {
            "mapper": "mapper",
            "rgbd_mapper": "mapper",
            "habitat_spf": "habitat_spf",
            "spf": "habitat_spf",
            "shortest_path_follower": "habitat_spf",
            "habitat_shortest_path_follower": "habitat_spf",
        }
        if raw_path_planner not in path_planner_aliases:
            raise ValueError(
                "qwen35_nav_sft_path_planner must be mapper or habitat_spf, "
                f"got {raw_path_planner!r}"
            )
        self.path_planner_backend = path_planner_aliases[raw_path_planner]
        self._habitat_spf_goal_radius_m = float(
            config.get("qwen35_habitat_spf_goal_radius_m", 0.25)
        )
        self._habitat_spf_aggregate_actions = _as_bool(
            config.get("qwen35_habitat_spf_aggregate_actions"),
            default=True,
        )
        self._habitat_spf_max_forward_m = float(config.get("qwen35_habitat_spf_max_forward_m", 1.0))
        self._habitat_spf_max_turn_deg = float(config.get("qwen35_habitat_spf_max_turn_deg", 180.0))
        self._habitat_spf_planner = None
        self._habitat_spf_last_action_audit: Optional[Dict[str, Any]] = None
        if self.path_planner_backend == "habitat_spf" and self.estimated_geometry:
            raise ValueError(
                "Habitat SPF is an oracle-pose/navmesh ablation and cannot be "
                "combined with qwen35_nav_sft_estimated_geometry"
            )
        self._geometry_backend = None
        self._tracking_replan_pending = False
        slam_backend_name = str(config.get("qwen35_slam_backend", "")).strip().lower()
        self._continue_tracking_recovery_turn = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_CONTINUE_TRACKING_RECOVERY_TURN", False)
        )
        self._verify_final_waypoint_clearance = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_VERIFY_FINAL_WAYPOINT_CLEARANCE", False)
        )
        self._final_waypoint_clearance_checks = {"verified": 0, "kept_default_tolerance": 0}
        self._preserve_map_after_in_place_restart = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_PRESERVE_MAP_AFTER_IN_PLACE_RESTART", False)
        )
        self._align_grounded_turn = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_ALIGN_GROUNDED_TURN", False)
        )
        self._initial_view_consensus = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_INITIAL_VIEW_CONSENSUS", True)
        )
        self._finish_short_approach = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_FINISH_SHORT_APPROACH", True)
        )
        self._approach_remaining_m = None
        self._review_stop_near_start = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_REVIEW_STOP_NEAR_START", True)
        )
        self._reviewed_stop_near_start = False
        self._align_initial_stair_around = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_ALIGN_INITIAL_STAIR_AROUND", False)
        )
        self._use_local_map_backtrack = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_LOCAL_MAP_BACKTRACK", False)
        )
        self._repeated_target_review_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_REPEATED_VISUAL_TARGET_REVIEW", False)
        )
        self._repeated_target_review_count = 0
        self._last_repeated_target_review_xy = None
        self._terminal_next_doorway_stop_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_TERMINAL_NEXT_DOORWAY_STOP", False)
        )
        self._terminal_doorway_review_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and (
                self._terminal_next_doorway_stop_enabled
                or _env_flag("GROUNDINGVLN_TERMINAL_DOORWAY_REVIEW", False)
            )
        )
        self._terminal_doorway_review_used = False
        self._terminal_next_doorway_stop_pending = None
        self._terminal_departure_review_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_TERMINAL_DEPARTURE_REVIEW", False)
        )
        self._terminal_landmark_switch_review_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_TERMINAL_LANDMARK_SWITCH_REVIEW", False)
        )
        self._terminal_landmark_switch_turn_enabled = (
            self._terminal_landmark_switch_review_enabled
            and _env_flag("GROUNDINGVLN_TERMINAL_LANDMARK_SWITCH_TURN", False)
        )
        self._terminal_departure_review_used = False
        self._failed_plan_reselect_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_RESELECT_FAILED_LOCAL_PLAN", False)
        )
        self._failed_plan_reselect_positions: List[np.ndarray] = []
        self._preserve_reselect_path_context = _env_flag(
            "GROUNDINGVLN_PRESERVE_RESELECT_PATH_CONTEXT", False
        )
        self._distinct_path_context_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_DISTINCT_PATH_CONTEXT", False)
        )
        self._projection_reselect_rejected_point = _env_flag(
            "GROUNDINGVLN_PROJECTION_RESELECT_REJECTED_POINT", False
        )
        self._projection_floor_approach_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_PROJECTION_FLOOR_APPROACH", False)
        )
        self._unproductive_floor_approach_enabled = (
            self._projection_floor_approach_enabled
            and _env_flag("GROUNDINGVLN_APPROACH_BEFORE_UNPRODUCTIVE_BACKTRACK", False)
        )
        self._projection_floor_approach_count = 0
        self._replan_on_path_completion = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_REPLAN_ON_PATH_COMPLETION", True)
        )
        self._review_nearby_detour_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_REVIEW_NEARBY_ASTAR_DETOUR", True)
        )
        self._nearby_detour_review_used = False
        self._coarse_budget_retry_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_PLANNER_COARSE_BUDGET_RETRY", False)
        )
        self._reachable_prefix_recovery_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_REACHABLE_PREFIX_RECOVERY", False)
        )
        self._reachable_prefix_recovery_count = 0
        self._subtask_motion_feedback_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_SUBTASK_MOTION_FEEDBACK", False)
        )
        default_visual_turn_deg = (
            5.0 if self.estimated_geometry and slam_backend_name == "rtabmap_rgbd" else 45.0
        )
        self._slam_max_visual_turn_rad = np.deg2rad(
            float(config.get("qwen35_slam_max_visual_turn_deg", default_visual_turn_deg))
        )
        self._slam_control_step_m = float(
            config.get(
                "qwen35_slam_control_step_m",
                0.5 if slam_backend_name == "rtabmap_rgbd" else 0.25,
            )
        )
        self._rtabmap_visual_sample_step_m = (
            float(config.get("qwen35_rtabmap_visual_sample_step_m", 0.05))
            if slam_backend_name == "rtabmap_rgbd"
            else None
        )
        self._rtabmap_start_sampling_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_RTABMAP_NEAR_START_STRIDE", False)
        )
        self._rtabmap_start_sampling = None
        visual_sample_step = config.get(
            "qwen35_slam_visual_sample_step_m",
            os.environ.get("GROUNDINGVLN_SLAM_VISUAL_SAMPLE_STEP_M", ""),
        )
        self._slam_visual_sample_step_m = (
            float(visual_sample_step)
            if visual_sample_step is not None and str(visual_sample_step).strip()
            else None
        )
        if self.estimated_geometry and not 0.0 < self._slam_max_visual_turn_rad <= np.pi / 2.0:
            raise ValueError("qwen35_slam_max_visual_turn_deg must be in (0, 90]")
        if self.estimated_geometry and not 0.0 < self._slam_control_step_m <= 2.0:
            raise ValueError("qwen35_slam_control_step_m must be in (0, 2]")
        effective_translation_sample = (
            self._rtabmap_visual_sample_step_m
            if self._rtabmap_visual_sample_step_m is not None
            else self._slam_visual_sample_step_m
        )
        if (
            self.estimated_geometry
            and self._slam_control_step_m > 1.0
            and (
                effective_translation_sample is None
                or not 0.0 < effective_translation_sample <= 0.25
            )
        ):
            raise ValueError("Control steps over 1m require visual samples at most every 0.25m")
        if (
            self.estimated_geometry
            and self._slam_visual_sample_step_m is not None
            and not 0.0 < self._slam_visual_sample_step_m <= 1.0
        ):
            raise ValueError("qwen35_slam_visual_sample_step_m must be in (0, 1]")
        if (
            self.estimated_geometry
            and self._rtabmap_visual_sample_step_m is not None
            and not 0.0 < self._rtabmap_visual_sample_step_m <= 1.0
        ):
            raise ValueError("qwen35_rtabmap_visual_sample_step_m must be in (0, 1]")
        self._visual_waypoint_servo_enabled = bool(
            self.estimated_geometry
            and _as_bool(
                config.get(
                    "qwen35_visual_waypoint_servo",
                    os.environ.get("GROUNDINGVLN_VISUAL_WAYPOINT_SERVO", "0"),
                )
            )
        )
        if self._visual_waypoint_servo_enabled and (
            effective_translation_sample is None or not 0.0 < effective_translation_sample <= 0.25
        ):
            raise ValueError("Visual waypoint servo requires visual samples at most every0.25m")
        self._visual_waypoint_servo_stats = {
            "commands": 0,
            "early_stops": 0,
            "shortened_command_distance_m": 0.0,
        }
        self.cot_turn_intent_override = _cot_turn_intent_override_enabled(config)
        self.multistep_recovery = _as_bool(
            config.get("qwen35_nav_sft_multistep_recovery"),
            default=False,
        )
        self.subtask_timeout_recovery = _as_bool(
            config.get(
                "qwen35_nav_sft_subtask_timeout_recovery",
                os.environ.get("GROUNDINGVLN_NAV_SFT_SUBTASK_TIMEOUT_RECOVERY"),
            ),
            default=True,
        )
        self.error_backtrack_recovery = _as_bool(
            config.get(
                "qwen35_nav_sft_error_backtrack_recovery",
                os.environ.get("GROUNDINGVLN_NAV_SFT_ERROR_BACKTRACK_RECOVERY"),
            ),
            default=True,
        )
        self._max_error_backtrack_recoveries = int(
            config.get(
                "qwen35_nav_sft_max_error_backtrack_recoveries",
                os.environ.get("GROUNDINGVLN_NAV_SFT_MAX_ERROR_BACKTRACK_RECOVERIES", 2),
            )
        )
        self._subtask_timeout_steps = int(
            config.get(
                "qwen35_nav_sft_subtask_timeout_steps",
                os.environ.get("GROUNDINGVLN_NAV_SFT_SUBTASK_TIMEOUT_STEPS", 60),
            )
        )
        self._subtask_timeout_distance_m = float(
            config.get(
                "qwen35_nav_sft_subtask_timeout_distance_m",
                os.environ.get("GROUNDINGVLN_NAV_SFT_SUBTASK_TIMEOUT_DISTANCE_M", 20.0),
            )
        )
        self._runtime_extensions_enabled = bool(
            self.multistep_recovery
            or self.subtask_timeout_recovery
            or self.error_backtrack_recovery
        )
        self._runtime_recovery = None
        self._backtrack_controller = None
        self._next_decision_id = 1
        self._cot_turn_override_query_index = 0
        self._last_cot_turn_override_query_index: Optional[int] = None
        self._active_owner_decision_id: Optional[int] = None
        self._active_plan_id: Optional[str] = None
        self._pending_action_source = "initialization"
        self._pending_step_is_backtrack_primitive = False
        self._last_step_was_backtrack = False
        self._runtime_env_step_id = 0
        self._last_remote_input_image_bytes: List[bytes] = []
        self._runtime_episode_start_pose = None
        self._last_committed_normal_plan: Optional[Dict[str, Any]] = None
        self._backtrack_session: Optional[Dict[str, Any]] = None
        self._last_backtrack_command = None
        self._last_rendered_wrong_event_ids: List[str] = []
        self._runtime_decision_audit: List[Dict[str, Any]] = []
        self._runtime_backtrack_audit: List[Dict[str, Any]] = []
        self._repeat_timeout_replan_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_REPLAN_REPEATED_TIMEOUT_IN_PLACE", False)
        )
        self._terminal_timeout_replan_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_REPLAN_PROGRESSING_TERMINAL_TIMEOUT", True)
        )
        self._finish_progressing_path_before_timeout = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_FINISH_PROGRESSING_PATH_BEFORE_TIMEOUT", False)
        )
        self._resume_earlier_error_checkpoint = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_RESUME_EARLIER_ERROR_CHECKPOINT", False)
        )
        self._prune_verified_backtrack_loops = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_PRUNE_VERIFIED_BACKTRACK_LOOPS", True)
        )
        self._handle_backtrack_vertical_residuals = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_HANDLE_BACKTRACK_VERTICAL_RESIDUALS", True)
        )
        self._nearby_checkpoint_return_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_RETURN_DIRECTLY_TO_NEARBY_CHECKPOINT", False)
        )
        self._subtask_timeout_review_until_step: Optional[int] = None
        self._subtask_timeout_occurrence_index: Optional[int] = None
        self._subtask_timeout_anchor_env_step = 0
        self._subtask_timeout_trace_start_env_step = 0
        self._subtask_timeout_traveled_m = 0.0
        self._pending_backtrack_last_step_rule: Optional[Dict[str, Any]] = None
        self._pending_error_backtrack_trigger: Optional[Dict[str, Any]] = None
        self._error_backtrack_recovery_count = 0
        self._backtrack_arrival_m = float(config.get("qwen35_nav_sft_backtrack_arrival_m", 0.35))
        self._backtrack_yaw_deg = float(config.get("qwen35_nav_sft_backtrack_yaw_deg", 15.0))
        self._flat_timeout_backtrack_spacing_m = 0.4
        if (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and self.subtask_timeout_recovery
        ):
            spacing = float(os.environ.get("GROUNDINGVLN_FLAT_TIMEOUT_BACKTRACK_SPACING_M", "0.4"))
            if not np.isfinite(spacing) or spacing <= 0:
                raise ValueError(
                    "GROUNDINGVLN_FLAT_TIMEOUT_BACKTRACK_SPACING_M must be a positive finite distance"
                )
            self._flat_timeout_backtrack_spacing_m = spacing
        self._runtime_heading_source = (
            os.environ.get(
                "GROUNDINGVLN_RUNTIME_HEADING_SOURCE",
                "projected_forward",
            )
            .strip()
            .lower()
        )
        if self._runtime_heading_source not in {"projected_forward", "legacy_axis_angle"}:
            raise ValueError(
                "Runtime heading source must be projected_forward or legacy_axis_angle"
            )
        self._visual_backtrack_vertical_tolerance_m = None
        backtrack_height_tolerance = config.get(
            "qwen35_visual_backtrack_height_tolerance_m",
            os.environ.get("GROUNDINGVLN_VISUAL_BACKTRACK_HEIGHT_TOL_M", ""),
        )
        if (
            self.estimated_geometry
            and backtrack_height_tolerance is not None
            and str(backtrack_height_tolerance).strip()
        ):
            value = float(backtrack_height_tolerance)
            if not np.isfinite(value) or not 0.25 <= value <= 0.75:
                raise ValueError("Visual backtrack height tolerance must be in[0.25,0.75] metres")
            self._visual_backtrack_vertical_tolerance_m = value
        self._wrong_memory_radius_m = float(
            config.get("qwen35_nav_sft_wrong_memory_radius_m", 0.75)
        )
        self._stall_backtrack_window_decisions = int(
            config.get("qwen35_nav_sft_stall_backtrack_window_decisions", 8)
        )
        self._stall_backtrack_max_displacement_m = float(
            config.get("qwen35_nav_sft_stall_backtrack_max_displacement_m", 0.5)
        )
        # Dormant recovery settings must not affect the legacy, feature-off
        # execution path.  Validate them only when trace/recovery state is in use.
        if self._runtime_extensions_enabled:
            if self._backtrack_arrival_m <= 0.0:
                raise ValueError("qwen35_nav_sft_backtrack_arrival_m must be positive")
            if not 0.0 < self._backtrack_yaw_deg <= 180.0:
                raise ValueError("qwen35_nav_sft_backtrack_yaw_deg must be in (0, 180]")
            if self._wrong_memory_radius_m <= 0.0:
                raise ValueError("qwen35_nav_sft_wrong_memory_radius_m must be positive")
            if self._stall_backtrack_window_decisions < 2:
                raise ValueError(
                    "qwen35_nav_sft_stall_backtrack_window_decisions must be at least two"
                )
            if self._stall_backtrack_max_displacement_m <= 0.0:
                raise ValueError(
                    "qwen35_nav_sft_stall_backtrack_max_displacement_m must be positive"
                )
            if self.subtask_timeout_recovery and self._subtask_timeout_steps <= 0:
                raise ValueError("qwen35_nav_sft_subtask_timeout_steps must be positive")
            if self.subtask_timeout_recovery and (
                not np.isfinite(self._subtask_timeout_distance_m)
                or self._subtask_timeout_distance_m <= 0.0
            ):
                raise ValueError(
                    "qwen35_nav_sft_subtask_timeout_distance_m must be finite and positive"
                )
            if self._max_error_backtrack_recoveries < 0:
                raise ValueError(
                    "qwen35_nav_sft_max_error_backtrack_recoveries must be non-negative"
                )
        self.max_path_context_images = int(
            config.get("qwen35_nav_sft_path_context_images", NAV_SFT_MAX_PATH_CONTEXT_IMAGES)
        )
        # Keep the heavyweight YOLOE pass opt-in for multi-worker evaluation,
        # but make the mapper's semantic furniture veto reachable without
        # changing every experiment constructor.
        self.enable_instance_segmentation = False
        # cot_grounding models emit "<think>...</think>\n{json}"; when enabled we
        # must NOT ban the <think> tokens and should allow more output tokens.
        self.cot_grounding = bool(
            config.get("qwen35_nav_sft_cot_grounding")
            or str(os.environ.get("GROUNDINGVLN_NAV_SFT_COT_GROUNDING", "")).strip().lower()
            in {"1", "true", "yes"}
        )
        self.json_only_targets = bool(
            config.get("qwen35_nav_sft_json_only_targets")
            or _env_flag("GROUNDINGVLN_NAV_SFT_JSON_ONLY_TARGETS", False)
        )
        if self.cot_grounding and self.json_only_targets:
            raise ValueError("cot_grounding and json_only_targets are mutually exclusive")
        if self.cot_grounding and self.max_new_tokens < 2048:
            self.max_new_tokens = 2048
        self.inference_url = (
            inference_url
            or config.get("qwen35_nav_sft_inference_url")
            or os.environ.get("GROUNDINGVLN_NAV_SFT_INFERENCE_URL")
            or ""
        ).rstrip("/")
        self.model_name_or_path = model_name_or_path or "groundingvln"

        self.curr_obs = None
        self.instances = []
        self._current_panels: List[Dict[str, Any]] = []
        self._stitched_size: Tuple[int, int] = (0, 0)
        self._last_vlm_visual_panels: List[Dict[str, Any]] = []
        self._last_vlm_input_step: Optional[int] = None
        self._last_vlm_input_text: str = ""
        self._last_vlm_input_text_source: str = ""
        self._last_vlm_prediction_text: str = ""
        self._last_vlm_prediction_json: Optional[Dict[str, Any]] = None
        self._last_vlm_input_images: List[np.ndarray] = []
        self._last_vlm_current_input_image: Optional[np.ndarray] = None
        self._motion_since_last_vlm_distance_m = 0.0
        self._motion_since_last_vlm_turn_rad = 0.0
        self._motion_since_last_vlm_steps = 0
        self._stop_move_on_tracking_loss_enabled = _as_bool(
            config.get(
                "qwen35_stop_move_on_tracking_loss",
                os.environ.get("GROUNDINGVLN_STOP_MOVE_ON_TRACKING_LOSS", "0"),
            )
        )
        if self._stop_move_on_tracking_loss_enabled and not self.estimated_geometry:
            raise ValueError("Tracking-loss translation interruption requires estimated geometry")
        self._tracking_loss_translation_stops = 0
        self._replan_stale_vertical_path_enabled = _as_bool(
            config.get(
                "qwen35_replan_stale_vertical_path",
                os.environ.get("GROUNDINGVLN_REPLAN_STALE_VERTICAL_PATH", "0"),
            )
        )
        if self._replan_stale_vertical_path_enabled and not self.estimated_geometry:
            raise ValueError("Stale vertical path replanning requires estimated geometry")
        self._stale_vertical_path_replans = 0
        self._pending_stale_vertical_path_replan = None
        self._review_ambiguous_vertical_projection = _env_flag(
            "GROUNDINGVLN_REVIEW_AMBIGUOUS_VERTICAL_PROJECTION",
            False,
        )
        self._ambiguous_vertical_projection_reviews = 0
        self._pending_ambiguous_vertical_projection_review = None
        self._projection_fallback_intent_feedback_enabled = _as_bool(
            config.get(
                "qwen35_projection_fallback_intent_feedback",
                os.environ.get("GROUNDINGVLN_PROJECTION_FALLBACK_INTENT_FEEDBACK", "0"),
            )
        )
        if self._projection_fallback_intent_feedback_enabled and not self.estimated_geometry:
            raise ValueError("Projection fallback intent feedback requires estimated geometry")
        self._pending_projection_fallback_feedback = None
        self._active_projection_fallback_notice = None
        self._projection_fallback_preserved_targets = 0
        self.last_action = PolarAction.null
        self.last_vlm_response = "Initializing GroundingVLNAgent."
        self.vlm_responses: List[Dict[str, Any]] = []
        self._error_debug_step_history: List[Dict[str, Any]] = []
        self._error_debug_total_steps = 0
        self._max_error_debug_step_history = max(
            1,
            int(
                config.get(
                    "qwen35_nav_sft_error_debug_history_steps",
                    os.environ.get("GROUNDINGVLN_NAV_SFT_ERROR_DEBUG_HISTORY_STEPS", 256),
                )
            ),
        )
        self.history_turns: List[Dict[str, Any]] = []
        self._pending_history_turns: Dict[int, Dict[str, Any]] = {}
        self._vlm_path_points: List[Dict[str, Any]] = []
        self._path_context_frames: List[Dict[str, Any]] = []
        self._last_query_path_context: Optional[Tuple[int, List[Dict[str, Any]]]] = None
        self.current_path: List[Tuple[float, float, float]] = []
        # Snapshot the path's height semantics when it is planned.  Recomputing
        # this from a foot-following floor reference halfway through a stair move
        # can turn an originally same-surface path into a cross-height path after
        # the simulator has naturally descended past its final waypoint.
        self._current_path_vertical_tracking = False
        self._heading_before_nav = 0.0
        self._need_restore_heading = False
        self._restore_heading_enabled = _as_bool(
            config.get(
                "qwen35_nav_sft_restore_heading",
                os.environ.get("GROUNDINGVLN_NAV_SFT_RESTORE_HEADING", "1"),
            )
        )
        self._retain_lateral_path_heading = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_RETAIN_LATERAL_PATH_HEADING", False)
        )
        self._floor_ray_projection_enabled = _as_bool(
            config.get(
                "qwen35_slam_floor_ray_projection",
                os.environ.get("GROUNDINGVLN_SLAM_FLOOR_RAY_PROJECTION", "0"),
            )
        )
        self._floor_ray_requires_ground_label = _as_bool(
            config.get(
                "qwen35_slam_floor_ray_require_ground_label",
                os.environ.get("GROUNDINGVLN_SLAM_FLOOR_RAY_REQUIRE_GROUND_LABEL", "0"),
            )
        )
        self._floor_ray_preserve_xy = _as_bool(
            config.get(
                "qwen35_slam_floor_ray_preserve_xy",
                os.environ.get("GROUNDINGVLN_SLAM_FLOOR_RAY_PRESERVE_XY", "0"),
            )
        )
        self._floor_ray_min_height_offset_m = 0.0
        if self._floor_ray_projection_enabled:
            self._floor_ray_min_height_offset_m = float(
                config.get(
                    "qwen35_slam_floor_ray_min_height_offset_m",
                    os.environ.get("GROUNDINGVLN_SLAM_FLOOR_RAY_MIN_HEIGHT_OFFSET_M", "0"),
                )
            )
            if not 0.0 <= self._floor_ray_min_height_offset_m <= 0.20:
                raise ValueError("Floor ray minimum height offset must be in [0, 0.20] metres")
        self._floor_ray_projection_counts = {
            "attempts": 0,
            "accepted": 0,
            "stair_skips": 0,
            "small_offsets_retained": 0,
            "non_ground_labels_retained": 0,
        }
        self._stair_waypoint_overshoot_m = float(
            config.get(
                "qwen35_stair_waypoint_overshoot_m",
                os.environ.get("GROUNDINGVLN_STAIR_WAYPOINT_OVERSHOOT_M", "0"),
            )
        )
        if (
            not np.isfinite(self._stair_waypoint_overshoot_m)
            or not 0.0 <= self._stair_waypoint_overshoot_m <= 0.5
        ):
            raise ValueError("Stair waypoint overshoot allowance must be in [0, 0.5] metres")
        if self._stair_waypoint_overshoot_m and not self.estimated_geometry:
            raise ValueError("Stair waypoint overshoot allowance requires estimated geometry")
        self._stair_waypoint_overshoot_skips = 0
        self._recent_waypoint_reverse_turns = []
        self._visual_multiview_map_enabled = _as_bool(
            config.get(
                "qwen35_visual_multiview_map",
                os.environ.get("GROUNDINGVLN_VISUAL_MULTIVIEW_MAP", "0"),
            )
        )
        if self._visual_multiview_map_enabled and not self.estimated_geometry:
            raise ValueError("Visual multiview mapping requires estimated geometry")
        self._pending_visual_map_views: Dict[str, Dict[str, Any]] = {}
        self._visual_multiview_map_stats = {
            "registered_views": 0,
            "integrated_views": 0,
            "map_updates": 0,
            "stale_views_discarded": 0,
            "max_integrated_age_frames": 0,
        }
        restore_threshold_deg = float(
            config.get(
                "qwen35_nav_sft_restore_heading_threshold_deg",
                os.environ.get("GROUNDINGVLN_NAV_SFT_RESTORE_HEADING_THRESHOLD_DEG", "30"),
            )
        )
        if not np.isfinite(restore_threshold_deg) or not 0 <= restore_threshold_deg <= 180:
            raise ValueError("Heading restoration threshold must be in [0, 180] degrees")
        self._restore_heading_threshold_rad = np.deg2rad(restore_threshold_deg)
        self.target_world_position = None
        # Preserve the depth-projected point before it is snapped to the
        # mapper's navigable cloud.  On stairs, a snapped A* waypoint can be
        # horizontally reached while its expected tread height is not.  That
        # point supplies a visually grounded escape direction for the
        # one-shot fallback below.
        self._unsnapped_target_world_position: Optional[np.ndarray] = None
        self._vertical_mismatch_fallback_distance = max(
            0.05,
            float(
                config.get(
                    "qwen35_nav_sft_vertical_mismatch_fallback_distance",
                    1.0,
                )
            ),
        )
        self._path_follow_override: Optional[Dict[str, Any]] = None
        self.error = False
        self.error_reason: Optional[str] = None
        self.error_details: Optional[Dict[str, Any]] = None
        self.first_stop = False
        self.second_stop = False
        self.traveled_distance = 0.0
        self.prev_agent_position = None
        self._consecutive_parse_failures = 0
        self._consecutive_plan_failures = 0
        self._max_consecutive_failures = int(config.get("qwen35_nav_sft_max_failures", 3))
        self._max_consecutive_direct_moves = int(config.get("qwen35_nav_sft_max_direct_moves", 6))
        self._consecutive_direct_moves = 0
        self._stuck_window_steps = int(config.get("qwen35_nav_sft_stuck_window_steps", 10))
        self._stuck_displacement_threshold = float(
            config.get("qwen35_nav_sft_stuck_displacement_threshold", 1.0)
        )
        self._stuck_commanded_distance_threshold = float(
            config.get("qwen35_nav_sft_stuck_commanded_distance_threshold", 2.0)
        )
        self._stuck_min_forward_actions = int(
            config.get("qwen35_nav_sft_stuck_min_forward_actions", 1)
        )
        self._stuck_positions: List[np.ndarray] = []
        self._stuck_commanded_distances: List[float] = []
        self._stuck_forward_actions: List[int] = []
        self._stuck_actual_distances: List[float] = []
        self._target_pose_history: List[Dict[str, Any]] = []
        self._max_target_pose_history = int(config.get("qwen35_nav_sft_target_pose_history", 8))
        self._recovering_from_stuck = False
        self._recovery_target_pose: Optional[Dict[str, Any]] = None
        # A target on a clearly different height can expose a false RGB-D
        # connector (for example, walking off the side of a bed toward the
        # real floor).  When that edge causes a stuck event, make one direct
        # attempt toward the selected target before falling back to the legacy
        # historical-target recovery below.  Confirmed stair transitions are
        # deliberately excluded from this furniture/ledge escape behavior.
        self._cross_height_stuck_direct_retry: Optional[Dict[str, Any]] = None
        self._cross_height_stuck_threshold_m = max(
            0.0,
            float(
                config.get(
                    "qwen35_nav_sft_cross_height_stuck_threshold_m",
                    0.3,
                )
            ),
        )
        self._cross_height_stuck_direct_distance_m = max(
            0.05,
            float(
                config.get(
                    "qwen35_nav_sft_cross_height_stuck_direct_distance_m",
                    1.0,
                )
            ),
        )
        self._cross_height_stuck_min_progress_m = max(
            0.0,
            float(
                config.get(
                    "qwen35_nav_sft_cross_height_stuck_min_progress_m",
                    0.05,
                )
            ),
        )
        self._stuck_recovery_steps = 0
        self._max_stuck_recovery_steps = int(
            config.get("qwen35_nav_sft_max_stuck_recovery_steps", 25)
        )
        self._stuck_recovery_no_progress_patience = int(
            config.get("qwen35_nav_sft_stuck_recovery_no_progress_patience", 8)
        )
        self._stuck_actual_distance_threshold = float(
            config.get(
                "qwen35_nav_sft_stuck_actual_distance_threshold",
                self._stuck_displacement_threshold,
            )
        )
        self._stuck_event_count = 0
        self._recovery_last_distance: Optional[float] = None
        self._recovery_no_progress_steps = 0
        self._failed_path_edge_blocking = _as_bool(
            config.get("qwen35_nav_sft_failed_path_edge_blocking"),
            default=True,
        )
        self._track_direct_fallback_edges = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_TRACK_DIRECT_FALLBACK_EDGES", False)
        )
        self._replan_blocked_path_endpoint = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_REPLAN_BLOCKED_PATH_ENDPOINT", False)
        )
        self._blocked_path_replan_owner: Optional[int] = None
        self._keep_local_path_corners = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_KEEP_LOCAL_PATH_CORNERS", False)
        )
        self._local_path_corners_retained = 0
        self._exclude_blocked_moves_from_history = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_EXCLUDE_BLOCKED_MOVES_FROM_HISTORY", True)
        )
        self._scan_after_reversed_blocked_edge_turn = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_SCAN_AFTER_REVERSED_BLOCKED_EDGE_TURN", False)
        )
        self._trim_backtrack_history = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_TRIM_BACKTRACK_HISTORY", False)
        )
        self._failed_path_edge_confirmations = max(
            1,
            int(config.get("qwen35_nav_sft_failed_path_edge_confirmations", 2)),
        )
        self._failed_path_edge_min_command_m = max(
            0.05,
            float(config.get("qwen35_nav_sft_failed_path_edge_min_command_m", 0.20)),
        )
        self._failed_path_edge_max_progress_m = max(
            0.0,
            float(config.get("qwen35_nav_sft_failed_path_edge_max_progress_m", 0.05)),
        )
        self._failed_path_edge_max_progress_ratio = float(
            np.clip(
                float(config.get("qwen35_nav_sft_failed_path_edge_max_progress_ratio", 0.15)),
                0.0,
                0.50,
            )
        )
        failed_edge_radius = config.get("qwen35_nav_sft_failed_path_edge_radius_m", 0.20)
        if self.estimated_geometry and slam_backend_name == "rtabmap_rgbd":
            failed_edge_radius = os.environ.get(
                "GROUNDINGVLN_FAILED_PATH_EDGE_RADIUS_M", failed_edge_radius
            )
        failed_edge_radius = float(failed_edge_radius)
        if not math.isfinite(failed_edge_radius):
            raise ValueError("The failed path edge radius must be finite")
        self._failed_path_edge_radius_m = float(np.clip(failed_edge_radius, 0.05, 1.0))
        self._failed_path_edge_length_m = float(
            np.clip(
                float(config.get("qwen35_nav_sft_failed_path_edge_length_m", 0.50)),
                0.10,
                2.0,
            )
        )
        self._pending_path_follow_edge: Optional[Dict[str, Any]] = None
        self._failed_path_edge_candidate: Optional[Dict[str, Any]] = None
        self._failed_path_edge_events: List[Dict[str, Any]] = []
        self._min_move_target_distance = float(
            config.get("qwen35_nav_sft_min_move_target_distance", 0.3)
        )
        self._unproductive_target_epsilon = float(
            config.get("qwen35_nav_sft_unproductive_target_epsilon", 0.25)
        )
        self._max_repeated_unproductive_targets = int(
            config.get("qwen35_nav_sft_max_repeated_unproductive_targets", 3)
        )
        self._max_unproductive_reselect_attempts = int(
            config.get("qwen35_nav_sft_max_unproductive_reselect_attempts", 1)
        )
        if self._max_unproductive_reselect_attempts < 0:
            self._max_unproductive_reselect_attempts = 0
        self._max_invalid_stop_reselect_attempts = int(
            config.get("qwen35_nav_sft_max_invalid_stop_reselect_attempts", 1)
        )
        if self._max_invalid_stop_reselect_attempts < 0:
            self._max_invalid_stop_reselect_attempts = 0
        self._stop_guard_enabled = _as_bool(
            config.get(
                "qwen35_nav_sft_stop_guard",
                os.environ.get("GROUNDINGVLN_NAV_SFT_STOP_GUARD"),
            ),
            default=False,
        )
        self._initial_stair_direction = 0
        self._stair_stop_start_height = None
        self._stair_stop_reviews = 0
        self._stair_stop_review_enabled = _env_flag("GROUNDINGVLN_VISUAL_STAIR_STOP_REVIEW", False)
        self._stair_progress_feedback_enabled = _env_flag(
            "GROUNDINGVLN_VISUAL_STAIR_PROGRESS_FEEDBACK", False
        )
        self._pending_initial_stair_feedback_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_REPORT_PENDING_INITIAL_STAIRS", False)
        )
        self._pending_initial_stair_feedback_used = False
        self._initial_stair_progress_complete = False
        self._terminal_stair_review_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_TERMINAL_STAIR_PROGRESS_REVIEW", False)
        )
        self._terminal_stair_review_used = False
        self._pending_terminal_turn_review_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_REVIEW_STOP_AFTER_PENDING_TERMINAL_TURN", False)
        )
        self._pending_terminal_turn_review_used = False
        self._skipped_required_turn_review_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_REVIEW_STOP_AFTER_SKIPPED_REQUIRED_TURN", False)
        )
        self._skipped_required_turn_review_used = False
        self._contradictory_stop_review_enabled = _env_flag(
            "GROUNDINGVLN_REVIEW_CONTRADICTORY_STOP", False
        )
        self._contradictory_stop_review_used = False
        self._stop_landmark = None
        self._stop_landmark_review_used = False
        self._terminal_grounding_review_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_VISUAL_TERMINAL_GROUNDING_REVIEW", False)
        )
        self._terminal_depth_conflict_review_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_REVIEW_TERMINAL_DEPTH_CONFLICT", False)
        )
        self._terminal_spatial_conflict_review_enabled = (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_REVIEW_TERMINAL_SPATIAL_CONFLICT", False)
        )
        if (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and _env_flag("GROUNDINGVLN_VISUAL_LANDMARK_STOP_REVIEW", False)
        ):
            match = _STOP_BY_LANDMARK_RE.search(instruction.strip())
            if match is not None:
                self._stop_landmark = self._normalize_landmark(match["landmark"])
        if (
            self.estimated_geometry
            and slam_backend_name == "rtabmap_rgbd"
            and (
                self._stair_stop_review_enabled
                or self._stair_progress_feedback_enabled
                or self._pending_initial_stair_feedback_enabled
            )
        ):
            from groundingvln.common.route import initial_stair_direction

            self._initial_stair_direction = initial_stair_direction(instruction)
        self._last_unproductive_target: Optional[np.ndarray] = None
        self._repeated_unproductive_targets = 0
        self._navigation_feedback = ""
        # A separate watchdog catches state-machine loops made of valid
        # turn/null actions interleaved with controlled planning failures.
        # Such loops never trip the consecutive-failure or forward-motion
        # stuck guards, and previously ran until max_steps.
        self._control_flow_loop_window_steps = max(
            2,
            int(config.get("qwen35_nav_sft_control_loop_window_steps", 12)),
        )
        self._control_flow_loop_min_failure_steps = min(
            self._control_flow_loop_window_steps,
            max(
                1,
                int(config.get("qwen35_nav_sft_control_loop_min_failure_steps", 6)),
            ),
        )
        self._control_flow_loop_min_hard_failure_steps = min(
            self._control_flow_loop_min_failure_steps,
            max(
                1,
                int(config.get("qwen35_nav_sft_control_loop_min_hard_failure_steps", 3)),
            ),
        )
        self._control_flow_loop_progress_threshold_m = max(
            1e-6,
            float(config.get("qwen35_nav_sft_control_loop_progress_threshold_m", 0.10)),
        )
        self._pending_control_flow_failures: Dict[int, set] = {}
        self._control_flow_watchdog_history: List[Dict[str, Any]] = []
        self._max_vlm_decision_move_distance = float(
            config.get("qwen35_nav_sft_max_decision_move_distance", 3.5)
        )
        terminal_move_cap = os.environ.get("GROUNDINGVLN_TERMINAL_MOVE_CAP_M", "").strip()
        self._terminal_move_cap_m = None
        if self.estimated_geometry and slam_backend_name == "rtabmap_rgbd" and terminal_move_cap:
            self._terminal_move_cap_m = float(terminal_move_cap)
            if not np.isfinite(self._terminal_move_cap_m) or self._terminal_move_cap_m <= 0:
                raise ValueError(
                    "GROUNDINGVLN_TERMINAL_MOVE_CAP_M must be a positive finite distance"
                )
        self._detour_distance_exemption = _as_bool(
            config.get("qwen35_nav_sft_detour_distance_exemption"),
            default=False,
        )
        self._bottom_center_fallback_point = np.asarray(
            config.get("qwen35_nav_sft_bottom_center_fallback_point", [500.5, 1000.0]),
            dtype=np.float32,
        )
        self._bottom_center_fallback_tolerance = float(
            config.get("qwen35_nav_sft_bottom_center_fallback_tolerance", 2.0)
        )
        self._path_point_height_offset_m = float(
            config.get("qwen35_nav_sft_path_point_height_offset_m", 1.2)
        )
        self.instruction_decomposition = instruction_decomposition
        if (
            config.get("qwen35_nav_sft_decompose_instruction", True)
            and instruction_decomposition is None
        ):
            raise ValueError("Navigation requires a prepared instruction decomposition")
        self.instruction_decomposition_text = ""
        self.decomposed_subtasks_prompt_block = ""

        if initial_position is not None:
            self.sim_wrapper.set_initial_state(initial_position, initial_rotation)

        camera_params = config["camera"]
        cam_intrinsics = np.array(
            [
                [camera_params["fx"], 0, camera_params["width"] / 2],
                [0, camera_params["fy"], camera_params["height"] / 2],
                [0, 0, 1],
            ],
            dtype=np.float32,
        )
        self.mapper = PointCloudMapper(
            device=os.environ.get("GROUNDINGVLN_MAPPER_DEVICE", "cuda:0"),
            camera_intrinsic=cam_intrinsics,
            grid_resolution=config["map"].get("grid_resolution", 0.05),
            floor_height=config["map"].get("floor_height", -1.2),
            ceiling_height=config["map"].get("ceiling_height", 0.6),
            pcd_resolution=config["map"].get("pcd_resolution", 0.025),
            resolution=(camera_params["height"], camera_params["width"]),
            temporal_obstacle_filter=self.estimated_geometry,
            sensor_depth_range=_mapper_sensor_depth_range(
                camera_params,
                self.path_planner_backend,
                slam_backend=slam_backend_name if self.estimated_geometry else None,
            ),
        )
        if self.path_planner_backend == "habitat_spf":
            from groundingvln.execution.spf.follower import (
                HabitatShortestPathPlanner,
            )

            self._habitat_spf_planner = HabitatShortestPathPlanner(
                self.sim_wrapper,
                goal_radius_m=self._habitat_spf_goal_radius_m,
                aggregate_actions=self._habitat_spf_aggregate_actions,
                max_forward_m=self._habitat_spf_max_forward_m,
                max_turn_deg=self._habitat_spf_max_turn_deg,
            )
            logging.info(
                "Enabled Habitat ShortestPathFollower oracle-navmesh backend "
                "(goal_radius=%.2fm, aggregate=%s, max_forward=%.2fm)",
                self._habitat_spf_goal_radius_m,
                self._habitat_spf_aggregate_actions,
                self._habitat_spf_max_forward_m,
            )
        if self.estimated_geometry:
            from groundingvln.execution.rtabmap.runtime import (
                create_estimated_geometry_backend,
            )

            self._geometry_backend = create_estimated_geometry_backend(
                config,
                cam_intrinsics,
            )
        if not self.inference_url:
            raise ValueError("A model server URL is required")

        if self._geometry_backend is not None:
            obs = self.sim_wrapper.step(PolarAction.null, include_side_views=False)
            self._select_rtabmap_start_sampling(obs)
            obs = self._geometry_backend.adapt_observation(obs, initialize=True)
        else:
            initial_state = self.sim_wrapper.sim.get_agent(0).get_state()
            self.mapper.reset(initial_state.position, initial_state.rotation)
            obs = self.sim_wrapper.step(PolarAction.null, include_side_views=False)
        self.mapper.reset(obs["agent_state"].position, obs["agent_state"].rotation)
        self.instances = self.update_map(obs)
        self.curr_obs = obs
        self.prev_agent_position = np.asarray(obs["agent_state"].position, dtype=np.float32).copy()
        if self._initial_stair_direction and self._geometry_backend.current_frame_tracked:
            self._stair_stop_start_height = float(self.prev_agent_position[1])
        self._stuck_positions = [self.prev_agent_position.copy()]
        self._stuck_commanded_distances = [0.0]
        self._stuck_forward_actions = [0]
        self._stuck_actual_distances = [0.0]
        self._initialize_runtime_extensions()

    def _initialize_runtime_extensions(self) -> None:
        if not self._runtime_extensions_enabled:
            return
        self._runtime_episode_start_pose = self._current_runtime_pose(trace_index=0)

    def step(self, step: int = 0) -> PolarAction:
        """Execute one command and return the actual action, including recovery."""
        # Avoid leaking the previous action's accounting state if this call
        # takes a non-backtrack branch.
        self._pending_step_is_backtrack_primitive = False
        self._last_step_was_backtrack = False
        remaining = getattr(self, "_approach_remaining_m", None)
        if remaining is not None:
            self._pending_action_source = "finish_short_approach"
            if (
                remaining > 0
                and self.last_action.type == "move_forward"
                and self._motion_since_last_vlm_distance_m >= 0.35
                and self._approach_clearance() >= remaining + 0.35
            ):
                action = PolarAction(r=remaining, theta=0.0, type="move_forward")
                self._approach_remaining_m = 0.0
            else:
                self._approach_remaining_m = None
                self.first_stop = self.second_stop = True
                action = PolarAction.stop
            final = {
                "step": int(step),
                "source": self._pending_action_source,
                "executed_action": self._polar_action_to_dict(action),
            }
            self.vlm_responses.append(final)
            self.last_vlm_response = json.dumps(final)
            self._execute_and_track(action, step=step)
            return self.last_action
        if self._backtrack_controller is not None:
            self._pending_step_is_backtrack_primitive = True
            automatic_backtrack = bool(
                isinstance(self._backtrack_session, dict)
                and self._backtrack_session.get("automatic")
            )
            if automatic_backtrack:
                self._active_owner_decision_id = None
                self._active_plan_id = None
            if automatic_backtrack and isinstance(self._backtrack_session, dict):
                self._pending_action_source = str(
                    self._backtrack_session.get("action_source") or "auto_subtask_timeout_backtrack"
                )
            else:
                self._pending_action_source = "backtrack"
            action = self._backtrack_action(step)
            self._execute_and_track(action, step=step)
            return self.last_action

        error_backtrack_action = self._start_error_backtrack(step)
        if error_backtrack_action is not None:
            self._pending_action_source = "auto_error_backtrack"
            self._execute_and_track(error_backtrack_action, step=step)
            return self.last_action

        timeout_action = self._start_subtask_timeout_backtrack(step)
        if timeout_action is not None:
            self._pending_action_source = "auto_subtask_timeout_backtrack"
            self._execute_and_track(timeout_action, step=step)
            return self.last_action

        if self._recovering_from_stuck:
            self._active_owner_decision_id = None
            self._active_plan_id = None
            self._pending_action_source = "stuck_recovery"
            action = self._stuck_recovery_action(step)
            self._execute_and_track(action, step=step)
            return self.last_action

        if self.current_path:
            self._pending_action_source = "path_follow"
            check_failed_edge = (
                getattr(self, "_replan_blocked_path_endpoint", False)
                and self._active_owner_decision_id is not None
                and self._active_owner_decision_id == self._blocked_path_replan_owner
            )
            action = self._get_action_for_next_waypoint(
                check_failed_edge=check_failed_edge,
                following_path=True,
            )
            if action is None:
                path_completed = not self.current_path
                self.current_path = []
                self._current_path_vertical_tracking = False
                action = self._restore_heading_action(step)
                if action is None:
                    if not (path_completed and getattr(self, "_replan_on_path_completion", False)):
                        action = PolarAction.null
                        self._record_path_follow_action(step, action)
                else:
                    self._pending_action_source = "restore_heading"
                    self._record_restore_heading_action(step, action)
                if getattr(self, "_pending_ambiguous_vertical_projection_review", None) is not None:
                    self._record_path_follow_action(step, PolarAction.null)
            else:
                self._record_path_follow_action(step, action)
            if action is not None:
                self._execute_and_track(action, step=step)
                return self.last_action

        restore_action = self._restore_heading_action(step)
        if restore_action is not None:
            self._pending_action_source = "restore_heading"
            self._record_restore_heading_action(step, restore_action)
            self._execute_and_track(restore_action, step=step)
            return self.last_action

        decision_source = (
            "vlm_tracking_recovery" if getattr(self, "_tracking_replan_pending", False) else "vlm"
        )
        self._tracking_replan_pending = False
        decision_record = self._decide_with_vlm(step, source=decision_source)
        if (
            step == 0
            and decision_source == "vlm"
            and getattr(self, "_initial_view_consensus", False)
            and not self.history_turns
            and not decision_record.get("cot_action_override")
            and not decision_record.get("initial_panorama_calibration")
            and getattr(self._geometry_backend, "current_frame_tracked", False)
        ):
            self._review_initial_heading(decision_record)
        action = self._decision_to_action(decision_record)
        retry_recent_motion = str(decision_record.get("recent_motion_summary") or "")
        max_reselect_attempts = max(
            self._max_unproductive_reselect_attempts,
            self._max_invalid_stop_reselect_attempts,
        )
        for retry_idx in range(max_reselect_attempts):
            if not self._record_requests_vlm_reselect(decision_record):
                break
            if decision_record["planning_status"].get("status") == "review_stop_near_start":
                retry_recent_motion = self._recent_motion_summary()
            self._discard_pending_history_turn(decision_record)
            self._finalize_rollout_decision(decision_record, committed=False)
            decision_record = self._decide_with_vlm(
                step,
                recent_motion_summary_override=retry_recent_motion,
                reset_motion_summary=False,
                source="vlm_reselect",
            )
            decision_record["reselect_attempt"] = retry_idx + 1
            action = self._decision_to_action(decision_record)
        if self._record_requests_vlm_reselect(decision_record):
            self._discard_pending_history_turn(decision_record)
            action = self._null_after_reselect_exhausted(decision_record, max_reselect_attempts)
            self._finalize_rollout_decision(decision_record, committed=False)
            self._active_owner_decision_id = None
            self._active_plan_id = None
            self._pending_action_source = "control_flow_recovery"
        else:
            if self._runtime_extensions_enabled:
                self._commit_runtime_decision(decision_record)
                self._finalize_rollout_decision(decision_record, committed=True)
            self._commit_pending_history_turn(decision_record)
            if self._runtime_extensions_enabled:
                self._active_owner_decision_id = int(decision_record["decision_id"])
                self._active_plan_id = (
                    str(decision_record["plan_id"])
                    if decision_record.get("plan_id") is not None
                    else None
                )
            committed_prediction = decision_record.get("prediction_json")
            committed_action = (
                committed_prediction.get("action")
                if isinstance(committed_prediction, dict)
                else None
            )
            committed_action_type = (
                str(committed_action.get("type", "")).strip().lower()
                if isinstance(committed_action, dict)
                else ""
            )
            self._pending_action_source = (
                "backtrack"
                if committed_action_type == "backtrack"
                else str(decision_record.get("source") or "vlm")
            )
        self._execute_and_track(action, step=step)
        return self.last_action

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True

        try:
            geometry_backend = getattr(self, "_geometry_backend", None)
            if geometry_backend is not None:
                close_geometry = getattr(geometry_backend, "close", None)
                if callable(close_geometry):
                    close_geometry()
        except Exception:
            logging.exception("Failed to close estimated-geometry backend")
        finally:
            self._geometry_backend = None

        try:
            self._clear_habitat_spf_goal("agent_closed")
        except Exception:
            logging.exception("Failed to close Habitat SPF planner")
        finally:
            self._habitat_spf_planner = None

        try:
            mapper = getattr(self, "mapper", None)
            if mapper is not None:
                release = getattr(mapper, "release_all_vram", None)
                if callable(release):
                    release()
        except Exception:
            logging.exception("Failed to release Qwen35 mapper resources")
        finally:
            self.mapper = None

        self.curr_obs = None
        self.instances = []
        self._current_panels = []
        self._last_vlm_visual_panels = []
        self._last_vlm_input_images = []
        self._last_vlm_current_input_image = None
        self._path_context_frames = []
        self._last_query_path_context = None
        self.history_turns = []
        self._pending_history_turns = {}

        self._error_debug_step_history = []
        self._error_debug_total_steps = 0
        self.vlm_responses = []
        self._runtime_recovery = None
        self._backtrack_controller = None
        self._backtrack_session = None

        self.sim_wrapper = None

        try:
            import gc

            gc.collect()
        except Exception:
            pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
