from __future__ import annotations

import json
import logging
import math
import os
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from groundingvln.habitatsim.simulator import PolarAction

from .rules import (
    _COT_INCOMPLETE_ROUTE_RE,
    _COT_LANDMARK_DIRECTION_RE,
    _COT_PENDING_EARLIER_TURN_RE,
    _COT_PENDING_TURN_RE,
    _COT_TERMINAL_DISTANCE_CLAIM_RE,
    _ORDINAL_LANDMARK_RE,
    _ROUTE_REQUIRED_TURN_RE,
    _STAIR_ENDPOINT_RE,
    _STOP_IN_NEXT_DOORWAY_RE,
    _STOP_IN_PASSAGE_RE,
    _STOP_LANDMARK_RECHECK_DISTANCE_M,
    _TERMINAL_LOCATIVE_RE,
    _TERMINAL_TURN_RE,
    _detect_strong_stop_intent_from_cot,
    _env_flag,
)


class NavigationMixin:
    """Interpret local targets and select reachable waypoints."""

    def _apply_stall_backtrack_override(
        self,
        record: Dict[str, Any],
        proposed_action_type: str,
    ) -> bool:
        """Convert a full compact-decision stall window into a backtrack.

        The untouched Student response remains in ``prediction_text``.  The
        postprocessed JSON and effective history reflect the action that was
        actually committed, while the trace audit binds both representations.
        """

        if not self.multistep_recovery or self._runtime_recovery is None:
            return False
        runtime_id = record.get("runtime_decision_id")
        if runtime_id is None:
            return False
        status = self._runtime_recovery.decision_stall_status(int(runtime_id), proposed_action_type)
        if not status.triggered:
            return False

        prediction = record.get("prediction_json")
        if not isinstance(prediction, dict):
            return False
        original_action = prediction.get("action")
        if not isinstance(original_action, dict):
            return False
        corrected = dict(prediction)
        corrected["action"] = {"type": "backtrack"}
        corrected.pop("target_point", None)
        record["prediction_json"] = corrected
        self._last_vlm_prediction_json = dict(corrected)

        audit = status.to_dict()
        record["stall_backtrack_trigger"] = audit
        record["stall_action_override"] = {
            "status": "decision_stall_backtrack_override",
            "original_action": dict(original_action),
            "corrected_action": {"type": "backtrack"},
            "trigger": audit,
        }
        record["planning_status"] = {
            "status": "decision_stall_backtrack_override",
            "trigger": audit,
        }

        current_task = str(corrected.get("current_task") or "").strip()
        effective_output = (
            "<think>I have remained in essentially the same place across several "
            "recent decisions, so repeating these attempts is not making progress. "
            "I should backtrack and reassess the current task.</think>\n"
            + json.dumps(
                {
                    "current_task": current_task,
                    "action": {"type": "backtrack"},
                },
                ensure_ascii=False,
            )
        )
        pending = self._pending_history_turns.get(id(record))
        if isinstance(pending, dict):
            pending["assistant"] = effective_output
        record["history_action_rewrite"] = {
            "status": "rewritten",
            "reason": "decision_stall_backtrack_override",
            "original_action": dict(original_action),
            "corrected_action": {"type": "backtrack"},
        }
        self.last_vlm_response = effective_output
        return True

    def _approach_clearance(self) -> float:
        if not self._geometry_backend.current_frame_tracked or getattr(
            self._geometry_backend, "_tracking_restart_count", 0
        ):
            return 0.0
        depth = np.asarray(self.curr_obs.get("depth_sensor")).squeeze()
        if depth.ndim != 2 or min(depth.shape) < 16:
            return 0.0
        h, w = depth.shape
        # Inspect the forward corridor from the horizon down. Missing, clipped
        # or close measurements veto the extra motion.
        corridor = depth[h // 2 : 9 * h // 10, 2 * w // 5 : 3 * w // 5]
        return float(np.min(corridor)) if np.isfinite(corridor).all() else 0.0

    def _short_approach_action(self, record: Dict[str, Any]) -> Optional[PolarAction]:
        """Finish an uninterrupted short approach in separately counted control steps."""
        if (
            record.get("source") != "vlm"
            or record.get("step", 25) >= 25
            or not 0.0 < self.traveled_distance <= 9.5
            or record.get("approach_distance_m", 0.0) < 0.75
            or getattr(self.last_action, "type", None) != "move_forward"
        ):
            return None
        clearance = self._approach_clearance()
        if clearance < 0.85:
            return None
        action = PolarAction(r=0.5, theta=0.0, type="move_forward")
        # The downward-facing depth camera often sees the floor at about 1 m.
        # Decide the second increment only provisionally. After the first 0.5 m,
        # require observed translation, a new depth check and valid tracking.
        if self.traveled_distance < 8.0 and clearance >= 1.0:
            self._approach_remaining_m = 0.5 if clearance >= 1.1 else 0.35
        else:
            self._approach_remaining_m = 0.0
        record["planning_status"] = {
            "status": "finish_short_approach",
            "min_depth_m": clearance,
            "traveled_m": float(self.traveled_distance),
            "pending_m": self._approach_remaining_m,
        }
        record["executed_action"] = self._polar_action_to_dict(action)
        return action

    def _reconsider_stop_near_start(self, record: Dict[str, Any]) -> bool:
        """Check an apparent completion near the origin once, using live RGB-D odometry."""
        if (
            not getattr(self, "_review_stop_near_start", False)
            or self._reviewed_stop_near_start
            or record.get("source") != "vlm"
            or self._max_invalid_stop_reselect_attempts < 1
            or self._runtime_recovery is None
            or self.multistep_recovery
            or not self._geometry_backend.current_frame_tracked
            or getattr(self._geometry_backend, "_tracking_restart_count", 0)
        ):
            return False
        state = self._runtime_recovery
        pose = self._current_runtime_pose()
        previous = state.active_occurrence_index
        # A very short trip or a loop back to the departure area can leave
        # the visual history claiming progress that the current view lacks.
        radius = 3.0 if self.traveled_distance < 3.0 else 2.0
        checkpoint = state.reopen_route_near_start(pose, radius_m=radius)
        if checkpoint is None:
            return False
        self._reviewed_stop_near_start = True
        record["planning_status"] = {
            "status": "review_stop_near_start",
            "reselect_vlm": True,
            "previous_occurrence": previous,
            "checkpoint": checkpoint.to_dict(),
            "traveled_m": float(self.traveled_distance),
            "displacement_m": math.dist(
                pose.habitat_position, state.episode_checkpoint.pose.habitat_position
            ),
        }
        # Drop the stale completion narrative and image overlays for the new
        # query. The ordinary reselect path discards the pending STOP itself.
        self.history_turns.clear()
        self._vlm_path_points.clear()
        self._path_context_frames.clear()
        self._last_query_path_context = None
        self._last_committed_normal_plan = None
        self._reset_recent_motion_summary()
        self._reset_unproductive_target_loop()
        self._reset_subtask_timeout_watchdog()
        return True

    def _decision_to_action(self, record: Dict[str, Any]) -> PolarAction:
        doorway = getattr(self, "_terminal_next_doorway_stop_pending", None)
        if doorway is not None:
            self._terminal_next_doorway_stop_pending = None
        pred = record.get("prediction_json")
        if not isinstance(pred, dict):
            return self._fallback_after_failure(record, "parse_failed")

        action = pred.get("action") or {}
        action_type = str(action.get("type", "")).strip().lower()
        if (
            doorway is not None
            and action_type == "move"
            and self._normalize_task_text(pred.get("current_task")) == doorway["subtask"]
        ):
            point = (pred.get("target_point") or {}).get("point_2d")
            resolved = self._resolve_stitched_point(point)
            if resolved is not None and resolved[0]["view_name"] == "front":
                if not self._allow_stop_for_current_subtask(pred, record):
                    return PolarAction.null
                self._consecutive_plan_failures = 0
                self._need_restore_heading = False
                self.first_stop = self.second_stop = True
                record["planning_status"] = {"status": "terminal_next_doorway_stop", **doorway}
                record["executed_action"] = {
                    "type": "stop",
                    "reason": "terminal_next_doorway_stop",
                    "original_action": action,
                }
                return PolarAction.stop
        if action_type in {"move", "turn"} and self._apply_stall_backtrack_override(
            record, action_type
        ):
            pred = record["prediction_json"]
            action = pred["action"]
            action_type = "backtrack"
        if action_type == "backtrack":
            if not self.multistep_recovery:
                return self._fallback_after_failure(record, "unsupported_action:backtrack")
            return self._start_runtime_backtrack(record)
        if action_type == "stop":
            if (
                not self._allow_stop_for_current_subtask(pred, record)
                or not self._allow_stop_after_skipped_required_turn(pred, record)
                or not self._allow_stop_with_consistent_reasoning(record)
            ):
                return PolarAction.null
            self._consecutive_plan_failures = 0
            self._need_restore_heading = False
            if getattr(self, "_finish_short_approach", False):
                approach = self._short_approach_action(record)
                if approach is not None:
                    return approach
            if self._reconsider_stop_near_start(record):
                return PolarAction.null
            self.first_stop = True
            self.second_stop = True
            record["executed_action"] = {"type": "stop"}
            return PolarAction.stop
        stop_intent_audit = _detect_strong_stop_intent_from_cot(
            str(record.get("prediction_text") or ""),
            pred,
        )
        if stop_intent_audit is not None:
            if not self._allow_stop_for_current_subtask(pred, record):
                return PolarAction.null
            self._consecutive_plan_failures = 0
            self._need_restore_heading = False
            self.first_stop = True
            self.second_stop = True
            record["planning_status"] = {
                **stop_intent_audit,
                "original_action": action,
            }
            record["executed_action"] = {
                "type": "stop",
                "reason": "strong_stop_intent",
                "original_action": action,
            }
            self.last_vlm_response = json.dumps(
                {
                    "prediction_json": pred,
                    "postprocess": record["planning_status"],
                    "executed_action": record["executed_action"],
                },
                ensure_ascii=False,
            )
            return PolarAction.stop
        if action_type == "turn":
            self._consecutive_plan_failures = 0
            self._need_restore_heading = False
            self._reset_unproductive_target_loop()
            direction = self._turn_direction(action, pred)
            if direction == "around":
                theta = self._initial_stair_around_angle(pred, record)
            else:
                theta = self.turn_angle_rad if direction == "left" else -self.turn_angle_rad
                theta = self._grounded_turn_angle(pred, record, theta)
            record["executed_action"] = {"type": "turn", "direction": direction, "theta": theta}
            return PolarAction(r=0, theta=theta, type="turn")
        if action_type == "move":
            return self._move_decision_to_action(pred, record)
        return self._fallback_after_failure(record, f"unsupported_action:{action_type}")

    def _move_decision_to_action(self, pred: Dict[str, Any], record: Dict[str, Any]) -> PolarAction:
        # A new committed MOVE supersedes any exhausted/failed follower goal.
        self._clear_habitat_spf_goal("new_move_decision")
        self._habitat_spf_last_action_audit = None
        target_point = pred.get("target_point") or {}
        point = target_point.get("point_2d")
        side_view_turn = self._side_view_turn_for_move_target(point)
        if side_view_turn is not None:
            direction, view_name = side_view_turn
            self._consecutive_plan_failures = 0
            self._need_restore_heading = False
            self._reset_unproductive_target_loop()
            theta = self.turn_angle_rad if direction == "left" else -self.turn_angle_rad
            converted_action = {
                "type": "turn",
                "direction": direction,
                "theta": float(theta),
            }
            record["planning_status"] = {
                "status": "move_target_side_view_override",
                "reason": "move_target_is_in_side_view",
                "target_point": point,
                "target_view": view_name,
                "original_action": pred.get("action"),
                "converted_action": dict(converted_action),
            }
            record["executed_action"] = {
                **converted_action,
                "reason": "move_target_is_in_side_view",
            }
            self._record_control_flow_failure(record, "move_target_is_in_side_view")
            return PolarAction(r=0, theta=float(theta), type="turn")

        if (
            getattr(self, "_geometry_backend", None) is not None
            and not self._geometry_backend.current_frame_tracked
        ):
            self._navigation_feedback = (
                "Visual tracking needs more features. Turn to a textured view "
                "before requesting forward movement."
            )
            record["planning_status"] = {"status": "awaiting_tracking"}
            record["executed_action"] = {"type": "null"}
            return PolarAction.null

        explicit_bottom_center = self._is_bottom_center_move_target(point)
        target_world = None
        unsnapped_target_world = None
        self._unsnapped_target_world_position = None
        self._path_follow_override = None
        projection_reason = "invalid_or_missing_depth"
        if explicit_bottom_center:
            # The former implementation executed an unchecked 1 m forward
            # action for this sentinel.  Resolve it to safe known ground so it
            # goes through the same collision-checked planner as every other
            # move target.
            target_world = self._nearest_navigable_point_for_unprojectable_target(
                point,
                bottom_center=True,
            )
            if target_world is not None:
                record["projection_fallback"] = {
                    "type": "explicit_bottom_center_safe_navigable_ground",
                    "reason": "vlm_move_target_is_bottom_center",
                }
            projection_reason = "bottom_center_without_safe_navigable_ground"
        else:
            if getattr(self, "_floor_ray_requires_ground_label", False):
                projected_world = self._project_point_2d_to_world(
                    point, target_label=target_point.get("label")
                )
            else:
                projected_world = self._project_point_2d_to_world(point)
            if projected_world is not None:
                record["projected_world_position"] = [
                    float(x) for x in np.asarray(projected_world).tolist()
                ]
                projected_array = np.asarray(projected_world, dtype=np.float32).reshape(-1)
                projected_agent_foot_z = float(
                    self.mapper.current_position[2] + self.mapper.initial_floor_height
                )
                projected_height_diff = float(projected_array[2] - projected_agent_foot_z)
                same_floor_height_tolerance = self._target_same_floor_height_tolerance()
                record["projected_target_height_diff"] = projected_height_diff
                record["projected_target_same_floor_tolerance_m"] = same_floor_height_tolerance
                projected_target_same_floor = bool(
                    abs(projected_height_diff) < same_floor_height_tolerance
                )
                record["projected_target_same_floor"] = projected_target_same_floor
                transition_fresh_fn = getattr(self.mapper, "_transition_fresh", None)
                transition_is_fresh = bool(callable(transition_fresh_fn) and transition_fresh_fn())
                record["transition_target_bias_suppressed"] = bool(
                    projected_target_same_floor and transition_is_fresh
                )
                snapped_projection = self._nearest_navigable_point(projected_world)
                record["projection_snap_distance_xy"] = float(
                    np.linalg.norm(
                        np.asarray(snapped_projection, dtype=np.float32)[:2]
                        - np.asarray(projected_world, dtype=np.float32)[:2]
                    )
                )
                record["projection_ground_support_check_enabled"] = bool(
                    self.projection_ground_support_check
                )
                if not self.projection_ground_support_check:
                    record["projection_ground_support_check_bypassed"] = True
                if self._has_navigable_ground_support(snapped_projection):
                    target_world = snapped_projection
                    unsnapped_target_world = np.asarray(
                        projected_world,
                        dtype=np.float32,
                    ).copy()
                else:
                    projection_reason = "depth_hit_without_navigable_ground_support"
                    record["rejected_projected_world_position"] = [
                        float(x) for x in np.asarray(projected_world).tolist()
                    ]

        # First recovery: select the nearest safe navigable ground along the
        # target panel's horizontal camera ray.  This intentionally ignores
        # the ray's vertical component: a pixel on the horizon/wall should
        # still lead to floor in that direction, not reject all floor points
        # because they sit below the optical ray.
        if target_world is None and not explicit_bottom_center:
            target_world = self._nearest_navigable_point_for_unprojectable_target(
                point,
                bottom_center=False,
            )
            if target_world is not None:
                record["projection_fallback"] = {
                    "type": "nearest_safe_navigable_ground_by_ray",
                    "reason": projection_reason,
                }

        # Second recovery: use the bottom-centre ray of the same view.  This
        # provides a conservative visible-floor target when the requested ray
        # points entirely at sky, glass, a wall or an invalid depth region.
        if target_world is None and not explicit_bottom_center:
            target_world = self._nearest_navigable_point_for_unprojectable_target(
                point,
                bottom_center=True,
            )
            if target_world is not None:
                record["projection_fallback"] = {
                    "type": "bottom_center_safe_navigable_ground",
                    "reason": projection_reason,
                }

        if target_world is None:
            return self._request_projection_reselect(
                record,
                point_2d=point,
                reason=projection_reason,
            )

        target_world = self._nearest_navigable_point(target_world)
        record["target_world_position"] = [float(x) for x in np.asarray(target_world).tolist()]
        wrong_target_reason = self._wrong_memory_target_rejection(
            target_world,
            current_task=pred.get("current_task"),
        )
        if wrong_target_reason is not None:
            return self._request_wrong_memory_reselect(
                record,
                target_world=target_world,
                rejection=wrong_target_reason,
            )
        try:
            self._rewrite_projection_fallback_history_point2d(record, target_world)
        except Exception as exc:
            fallback = record.get("projection_fallback")
            if isinstance(fallback, dict):
                fallback["history_reprojection_status"] = "error"
                fallback["history_reprojection_error"] = f"{type(exc).__name__}: {exc}"
            logging.exception("failed to rewrite repaired target in VLM history")
        self.target_world_position = np.asarray(target_world, dtype=np.float32)
        self._unsnapped_target_world_position = unsnapped_target_world
        save_target_history = (
            getattr(self, "_terminal_departure_review_enabled", False)
            or getattr(self, "_terminal_landmark_switch_review_enabled", False)
            or getattr(self, "_review_nearby_detour_enabled", False)
        )
        previous_target_history = list(self._target_pose_history) if save_target_history else None
        self._remember_target_pose(pred, self.target_world_position)
        agent_pos = np.asarray(self.mapper.current_position, dtype=np.float32)
        agent_foot_z = float(agent_pos[2] + self.mapper.initial_floor_height)
        target_distance = float(np.linalg.norm(self.target_world_position[:2] - agent_pos[:2]))
        target_height_diff = float(self.target_world_position[2] - agent_foot_z)
        record["target_distance"] = target_distance
        record["target_height_diff"] = target_height_diff
        target_is_same_level = abs(target_height_diff) < float(
            os.environ.get("GROUNDINGVLN_TARGET_REACHED_Z_TOL", "0.10")
        )
        if not np.isfinite(target_distance) or (
            target_distance < self._min_move_target_distance and target_is_same_level
        ):
            return self._handle_unproductive_move_target(
                record,
                reason="target_too_close_after_projection",
                target_distance=target_distance,
            )

        use_habitat_spf = bool(getattr(self, "path_planner_backend", "mapper") == "habitat_spf")
        if not use_habitat_spf and str(
            os.environ.get("GROUNDINGVLN_PLANNER_DEBUG", "")
        ).strip().lower() in {"1", "true", "yes", "on"}:
            try:
                self.mapper.last_path_debug_records = []
            except Exception:
                pass

        habitat_spf_plan = None
        dense_retry = None
        relaxed_dense_retry = None
        reachable_prefix = None
        coarse_status = {}

        if use_habitat_spf:
            path, habitat_spf_plan = self._plan_with_habitat_spf(self.target_world_position)
            planner_used = "habitat_shortest_path_follower" if path and len(path) > 1 else None
            record["habitat_spf_plan"] = dict(habitat_spf_plan)
        else:
            path = self.mapper.plan_path_to_target_naive(self.target_world_position)
            planner_used = "naive_straight" if (path and len(path) > 1) else None

        if not use_habitat_spf and planner_used is None:
            coarse_options = {}
            if (
                getattr(self, "_coarse_budget_retry_enabled", False)
                and self._geometry_backend.current_frame_tracked
                and abs(target_height_diff) < 0.30
            ):
                coarse_options["search_status"] = coarse_status
            path = self.mapper.plan_path_to_target(
                self.target_world_position,
                use_waypoint_buffer=False,
                **coarse_options,
            )
            if path and len(path) > 1:
                planner_used = "astar"

        # A 0.5 m waypoint voxel is usually much faster, but furniture can
        # occlude a narrow passage so that its two coarse graph components end
        # up just over the 1.0 m neighbour radius (ep199).  Retry only after
        # the fast graph fails, using denser nodes while keeping the original
        # neighbour radius and clearance first.  Only if that strict dense
        # graph also fails do we mildly relax horizontal clearance to match the
        # simulator's 0.04 m collision radius (ep88).  This avoids the much
        # riskier alternative of globally linking nodes across furniture.
        if (
            not use_habitat_spf
            and planner_used is None
            and _env_flag("GROUNDINGVLN_PLANNER_DENSE_RETRY", True)
        ):
            try:
                dense_resolution = float(
                    os.environ.get("GROUNDINGVLN_PLANNER_DENSE_WAYPOINT_RESOLUTION", "0.25")
                )
            except ValueError:
                dense_resolution = 0.25
            try:
                dense_max_iterations = int(
                    os.environ.get("GROUNDINGVLN_PLANNER_DENSE_MAX_ITERATIONS", "400")
                )
            except ValueError:
                dense_max_iterations = 400
            if not np.isfinite(dense_resolution):
                dense_resolution = 0.25
            dense_resolution = float(np.clip(dense_resolution, 0.10, 0.49))
            dense_max_iterations = max(100, dense_max_iterations)
            prefix_options = {}
            if (
                getattr(self, "_reachable_prefix_recovery_enabled", False)
                and self._reachable_prefix_recovery_count < 4
                and self._geometry_backend.current_frame_tracked
                and abs(target_height_diff) < 0.30
            ):
                reachable_prefix = []
                prefix_options["reachable_prefix"] = reachable_prefix
            path = self.mapper.plan_path_to_target(
                self.target_world_position,
                use_waypoint_buffer=False,
                max_iterations=dense_max_iterations,
                waypoint_grid_resolution=dense_resolution,
                **prefix_options,
            )
            dense_retry = {
                "attempted": True,
                "waypoint_grid_resolution": dense_resolution,
                "waypoint_clearance_radius": 0.20,
                "edge_obstacle_radius": 0.10,
                "max_iterations": dense_max_iterations,
                "success": bool(path and len(path) > 1),
                "path_length": int(len(path)) if path else 0,
            }
            record["dense_astar_retry"] = dense_retry
            if path and len(path) > 1:
                planner_used = "astar_dense_retry"

        if (
            not use_habitat_spf
            and planner_used is None
            and dense_retry is not None
            and _env_flag("GROUNDINGVLN_PLANNER_DENSE_CLEARANCE_RETRY", True)
        ):
            try:
                relaxed_waypoint_clearance = float(
                    os.environ.get("GROUNDINGVLN_PLANNER_RELAXED_WAYPOINT_CLEARANCE_RADIUS", "0.15")
                )
            except ValueError:
                relaxed_waypoint_clearance = 0.15
            try:
                relaxed_edge_clearance = float(
                    os.environ.get("GROUNDINGVLN_PLANNER_RELAXED_EDGE_OBSTACLE_RADIUS", "0.08")
                )
            except ValueError:
                relaxed_edge_clearance = 0.08
            if not np.isfinite(relaxed_waypoint_clearance):
                relaxed_waypoint_clearance = 0.15
            if not np.isfinite(relaxed_edge_clearance):
                relaxed_edge_clearance = 0.08
            relaxed_waypoint_clearance = float(np.clip(relaxed_waypoint_clearance, 0.04, 0.20))
            relaxed_edge_clearance = float(np.clip(relaxed_edge_clearance, 0.04, 0.10))
            path = self.mapper.plan_path_to_target(
                self.target_world_position,
                use_waypoint_buffer=False,
                max_iterations=dense_max_iterations,
                waypoint_grid_resolution=dense_resolution,
                waypoint_cylinder_radius=relaxed_waypoint_clearance,
                edge_obstacle_radius=relaxed_edge_clearance,
            )
            relaxed_dense_retry = {
                "attempted": True,
                "waypoint_grid_resolution": dense_resolution,
                "waypoint_clearance_radius": relaxed_waypoint_clearance,
                "edge_obstacle_radius": relaxed_edge_clearance,
                "max_iterations": dense_max_iterations,
                "success": bool(path and len(path) > 1),
                "path_length": int(len(path)) if path else 0,
            }
            record["relaxed_dense_astar_retry"] = relaxed_dense_retry
            if path and len(path) > 1:
                planner_used = "astar_dense_clearance_retry"

        # Snapping can select a supported mapper point that is nevertheless
        # disconnected from the agent (or belongs to stale transition
        # support).  Once the complete snapped-target planner chain has
        # failed, retry the original depth projection as requested.  Do not
        # retry when the two points are effectively identical, and preserve
        # wrong-memory rejection for the raw target as well.
        unsnapped_planning_retry = None
        if not use_habitat_spf and planner_used is None and unsnapped_target_world is not None:
            raw_target = np.asarray(unsnapped_target_world, dtype=np.float32).reshape(-1)
            snapped_target = np.asarray(self.target_world_position, dtype=np.float32).reshape(-1)
            raw_target_valid = bool(
                raw_target.size >= 3
                and snapped_target.size >= 3
                and np.all(np.isfinite(raw_target[:3]))
                and np.all(np.isfinite(snapped_target[:3]))
            )
            snap_delta = (
                float(np.linalg.norm(raw_target[:3] - snapped_target[:3]))
                if raw_target_valid
                else 0.0
            )
            if raw_target_valid and snap_delta > 1e-4:
                raw_wrong_target_reason = self._wrong_memory_target_rejection(
                    raw_target[:3],
                    current_task=pred.get("current_task"),
                )
                if raw_wrong_target_reason is not None:
                    unsnapped_planning_retry = {
                        "attempted": False,
                        "reason": "wrong_memory_target_rejected",
                        "snap_delta_3d": snap_delta,
                        "rejection": raw_wrong_target_reason,
                    }
                else:
                    (
                        raw_path,
                        raw_planner,
                        unsnapped_planning_retry,
                    ) = self._plan_unsnapped_projection_retry(raw_target[:3])
                    unsnapped_planning_retry["snap_delta_3d"] = snap_delta
                    if raw_planner is not None and raw_path:
                        record["snapped_target_world_position"] = [
                            float(x) for x in snapped_target[:3]
                        ]
                        self.target_world_position = raw_target[:3].copy()
                        record["target_world_position"] = [float(x) for x in raw_target[:3]]
                        target_distance = float(
                            np.linalg.norm(self.target_world_position[:2] - agent_pos[:2])
                        )
                        target_height_diff = float(self.target_world_position[2] - agent_foot_z)
                        record["target_distance"] = target_distance
                        record["target_height_diff"] = target_height_diff
                        if self._target_pose_history:
                            self._target_pose_history[-1]["target_world_position"] = (
                                self.target_world_position.copy()
                            )
                        path = raw_path
                        planner_used = raw_planner
            elif raw_target_valid:
                unsnapped_planning_retry = {
                    "attempted": False,
                    "reason": "unsnapped_matches_snapped_target",
                    "snap_delta_3d": snap_delta,
                }
        if unsnapped_planning_retry is not None:
            record["unsnapped_planning_retry"] = unsnapped_planning_retry

        if planner_used is None and coarse_status.get("budget_exhausted"):
            path = self.mapper.plan_path_to_target(
                self.target_world_position,
                use_waypoint_buffer=False,
                max_iterations=200,
            )
            record["coarse_budget_retry"] = {"max_expansions": 200, "path_length": len(path)}
            if len(path) > 1:
                planner_used = "astar_coarse_budget_retry"

        if (
            planner_used is None
            and reachable_prefix
            and self._wrong_memory_target_rejection(
                reachable_prefix[-1], current_task=pred.get("current_task")
            )
            is None
        ):
            path = reachable_prefix
            planner_used = "astar_reachable_prefix"

        if path and len(path) > 1:
            terminal_cap = self._terminal_move_cap(pred, path)
            (
                limited_path,
                full_path_distance,
                executed_path_distance,
                path_truncated,
                path_distance_limit,
            ) = self._limit_path_distance(
                path,
                terminal_cap if terminal_cap is not None else self._max_vlm_decision_move_distance,
                allow_detour=terminal_cap is None,
            )
            if terminal_cap is not None:
                path_distance_limit["terminal_move_cap_m"] = terminal_cap
            review_detour = (
                planner_used is not None
                and planner_used.startswith("astar")
                and planner_used != "astar_reachable_prefix"
                and self._review_nearby_astar_detour(record, path, path_distance_limit)
            )
            review_switch = (
                planner_used == "naive_straight"
                and self._review_terminal_landmark_switch(
                    pred,
                    record,
                    limited_path,
                )
            )
            if review_switch:
                self._target_pose_history = previous_target_history
                return self._terminal_landmark_viewpoint_action(record) or PolarAction.null
            if review_detour or self._review_terminal_landmark_departure(
                pred, record, limited_path
            ):
                self._target_pose_history = previous_target_history
                return PolarAction.null
            habitat_spf_activation = None
            if use_habitat_spf:
                habitat_spf_activation = self._activate_habitat_spf_goal(limited_path[-1])
                record["habitat_spf_activation"] = dict(habitat_spf_activation)
                if not bool(habitat_spf_activation.get("success")):
                    self.current_path = []
                    self._current_path_vertical_tracking = False
                    self._consecutive_plan_failures += 1
                    record["planning_status"] = {
                        "status": "failed",
                        "planner": "habitat_shortest_path_follower",
                        "reason": "habitat_spf_goal_activation_failed",
                        "oracle_navmesh": True,
                        "habitat_spf_plan": habitat_spf_plan,
                        "habitat_spf_activation": habitat_spf_activation,
                    }
                    direct_action = self._direct_move_fallback(
                        record,
                        reason="path_planning_failed",
                    )
                    if direct_action is not None:
                        return direct_action
                    return self._fallback_after_failure(
                        record,
                        "path_planning_failed",
                    )
                # The official follower owns the dynamic route.  Keep one
                # endpoint sentinel so the ordinary path-follow control flow
                # invokes it after every simulator action.
                self.current_path = [tuple(float(value) for value in limited_path[-1])]
                self._current_path_vertical_tracking = False
            else:
                self.current_path = list(limited_path[1:])
                self._current_path_vertical_tracking = bool(
                    self._path_requires_vertical_waypoint_tracking()
                )
            action = self._get_action_for_next_waypoint()
            if action is None or action.type == "null":
                return self._handle_unproductive_move_target(
                    record,
                    reason="path_exhausted_without_motion",
                    target_distance=target_distance,
                    path_length=len(path),
                )
            self._heading_before_nav = self._get_agent_yaw()
            self._need_restore_heading = True
            self._consecutive_plan_failures = 0
            self._consecutive_direct_moves = 0
            self._reset_unproductive_target_loop()
            if terminal_cap is not None and path_truncated:
                self._navigation_feedback = (
                    "The previous move was shortened to obtain a fresh view of the stopping area. "
                    "Check the requested stopping position from the current view before moving farther."
                )
            if planner_used == "astar_reachable_prefix":
                self._reachable_prefix_recovery_count += 1
                self._navigation_feedback = (
                    "The previous move used a reachable waypoint along the approach. Recheck the "
                    "intended destination from this view and ground the next action."
                )
            record["executed_target_world_position"] = [
                float(x) for x in np.asarray(limited_path[-1]).tolist()
            ]
            record["planning_status"] = {
                "status": "success",
                "planner": planner_used,
                "path_length": len(path),
                "executed_path_length": len(limited_path),
                "full_path_distance": full_path_distance,
                "executed_path_distance": executed_path_distance,
                "max_decision_move_distance": self._max_vlm_decision_move_distance,
                "path_truncated": path_truncated,
                "path_distance_limit": path_distance_limit,
                "path_planner_backend": ("habitat_spf" if use_habitat_spf else "mapper"),
                "oracle_navmesh": bool(use_habitat_spf),
            }
            if habitat_spf_plan is not None:
                record["planning_status"]["habitat_spf_plan"] = dict(habitat_spf_plan)
            if habitat_spf_activation is not None:
                record["planning_status"]["habitat_spf_activation"] = dict(habitat_spf_activation)
            if self._habitat_spf_last_action_audit is not None:
                record["planning_status"]["habitat_spf_first_action"] = dict(
                    self._habitat_spf_last_action_audit
                )
            if dense_retry is not None:
                record["planning_status"]["dense_retry"] = dict(dense_retry)
            if relaxed_dense_retry is not None:
                record["planning_status"]["relaxed_dense_retry"] = dict(relaxed_dense_retry)
            if unsnapped_planning_retry is not None:
                record["planning_status"]["unsnapped_retry"] = dict(unsnapped_planning_retry)
            record["executed_action"] = self._polar_action_to_dict(action)
            return action

        self.current_path = []
        self._clear_habitat_spf_goal("path_planning_failed")
        self._current_path_vertical_tracking = False
        self._consecutive_plan_failures += 1
        if not use_habitat_spf and str(
            os.environ.get("GROUNDINGVLN_PLANNER_DEBUG", "")
        ).strip().lower() in {"1", "true", "yes", "on"}:
            try:
                retry_iterations = int(
                    os.environ.get("GROUNDINGVLN_PLANNER_DEBUG_RETRY_ITER", "5000")
                )
            except ValueError:
                retry_iterations = 5000
            if retry_iterations > 0:
                retry_path = self.mapper.plan_path_to_target(
                    self.target_world_position,
                    use_waypoint_buffer=False,
                    max_iterations=retry_iterations,
                )
                record["debug_retry_astar"] = {
                    "max_iterations": int(retry_iterations),
                    "success": bool(retry_path and len(retry_path) > 1),
                    "path_length": int(len(retry_path)) if retry_path else 0,
                }
        record["planning_debug"] = self._mapper_planning_debug()
        direct_action = self._direct_move_fallback(record, reason="path_planning_failed")
        if direct_action is not None:
            return direct_action
        return self._fallback_after_failure(record, "path_planning_failed")

    def _plan_unsnapped_projection_retry(
        self,
        target_world: np.ndarray,
    ) -> Tuple[List[Any], Optional[str], Dict[str, Any]]:
        """Retry the normal planners against the raw depth projection.

        Snapping is a target-selection aid, not a guarantee that the selected
        mapper sample remains connected to the agent.  If every planner fails
        for the snapped point, retry the original depth hit without applying
        another navigable-point snap.  The planners retain their ordinary
        navigability and obstacle checks, so this does not become an unchecked
        direct movement fallback.
        """

        raw_target = np.asarray(target_world, dtype=np.float32).reshape(-1)
        audit: Dict[str, Any] = {
            "attempted": True,
            "target_world_position": [float(x) for x in raw_target[:3]],
            "attempts": [],
            "success": False,
            "planner": None,
        }
        if raw_target.size < 3 or not np.all(np.isfinite(raw_target[:3])):
            audit["reason"] = "invalid_unsnapped_projection"
            return [], None, audit
        raw_target = raw_target[:3].copy()

        path = self.mapper.plan_path_to_target_naive(raw_target)
        success = bool(path and len(path) > 1)
        audit["attempts"].append(
            {
                "planner": "naive_straight",
                "success": success,
                "path_length": int(len(path)) if path else 0,
            }
        )
        if success:
            audit.update(
                {
                    "success": True,
                    "planner": "unsnapped_naive_straight",
                }
            )
            return list(path), "unsnapped_naive_straight", audit

        path = self.mapper.plan_path_to_target(
            raw_target,
            use_waypoint_buffer=False,
        )
        success = bool(path and len(path) > 1)
        audit["attempts"].append(
            {
                "planner": "astar",
                "success": success,
                "path_length": int(len(path)) if path else 0,
            }
        )
        if success:
            audit.update({"success": True, "planner": "unsnapped_astar"})
            return list(path), "unsnapped_astar", audit

        if not _env_flag("GROUNDINGVLN_PLANNER_DENSE_RETRY", True):
            audit["reason"] = "all_unsnapped_planners_failed"
            return [], None, audit

        try:
            dense_resolution = float(
                os.environ.get("GROUNDINGVLN_PLANNER_DENSE_WAYPOINT_RESOLUTION", "0.25")
            )
        except ValueError:
            dense_resolution = 0.25
        try:
            dense_max_iterations = int(
                os.environ.get("GROUNDINGVLN_PLANNER_DENSE_MAX_ITERATIONS", "400")
            )
        except ValueError:
            dense_max_iterations = 400
        if not np.isfinite(dense_resolution):
            dense_resolution = 0.25
        dense_resolution = float(np.clip(dense_resolution, 0.10, 0.49))
        dense_max_iterations = max(100, dense_max_iterations)

        path = self.mapper.plan_path_to_target(
            raw_target,
            use_waypoint_buffer=False,
            max_iterations=dense_max_iterations,
            waypoint_grid_resolution=dense_resolution,
        )
        success = bool(path and len(path) > 1)
        audit["attempts"].append(
            {
                "planner": "astar_dense_retry",
                "success": success,
                "path_length": int(len(path)) if path else 0,
                "waypoint_grid_resolution": dense_resolution,
                "max_iterations": dense_max_iterations,
            }
        )
        if success:
            audit.update(
                {
                    "success": True,
                    "planner": "unsnapped_astar_dense_retry",
                }
            )
            return list(path), "unsnapped_astar_dense_retry", audit

        if not _env_flag("GROUNDINGVLN_PLANNER_DENSE_CLEARANCE_RETRY", True):
            audit["reason"] = "all_unsnapped_planners_failed"
            return [], None, audit

        try:
            waypoint_clearance = float(
                os.environ.get("GROUNDINGVLN_PLANNER_RELAXED_WAYPOINT_CLEARANCE_RADIUS", "0.15")
            )
        except ValueError:
            waypoint_clearance = 0.15
        try:
            edge_clearance = float(
                os.environ.get("GROUNDINGVLN_PLANNER_RELAXED_EDGE_OBSTACLE_RADIUS", "0.08")
            )
        except ValueError:
            edge_clearance = 0.08
        if not np.isfinite(waypoint_clearance):
            waypoint_clearance = 0.15
        if not np.isfinite(edge_clearance):
            edge_clearance = 0.08
        waypoint_clearance = float(np.clip(waypoint_clearance, 0.04, 0.20))
        edge_clearance = float(np.clip(edge_clearance, 0.04, 0.10))

        path = self.mapper.plan_path_to_target(
            raw_target,
            use_waypoint_buffer=False,
            max_iterations=dense_max_iterations,
            waypoint_grid_resolution=dense_resolution,
            waypoint_cylinder_radius=waypoint_clearance,
            edge_obstacle_radius=edge_clearance,
        )
        success = bool(path and len(path) > 1)
        audit["attempts"].append(
            {
                "planner": "astar_dense_clearance_retry",
                "success": success,
                "path_length": int(len(path)) if path else 0,
                "waypoint_grid_resolution": dense_resolution,
                "waypoint_clearance_radius": waypoint_clearance,
                "edge_obstacle_radius": edge_clearance,
                "max_iterations": dense_max_iterations,
            }
        )
        if success:
            audit.update(
                {
                    "success": True,
                    "planner": "unsnapped_astar_dense_clearance_retry",
                }
            )
            return (
                list(path),
                "unsnapped_astar_dense_clearance_retry",
                audit,
            )

        audit["reason"] = "all_unsnapped_planners_failed"
        return [], None, audit

    def _side_view_turn_for_move_target(self, point_2d: Any) -> Optional[Tuple[str, str]]:
        """Convert a MOVE target in a side panel into its corresponding turn."""
        resolved = self._resolve_stitched_point(point_2d)
        if resolved is None:
            return None
        panel, _, _ = resolved
        view_name = str(panel.get("view_name", "")).strip().lower()
        if view_name in {"left", "panorama_left"}:
            return "left", view_name
        if view_name in {"right", "panorama_right"}:
            return "right", view_name
        return None

    def _marked_turn_bearing(self, point):
        ray = self._camera_ray_direction_from_point_2d(point)
        if ray is None:
            return None
        front = -np.asarray(self.mapper.current_rotation)[:2, 2]
        cross = float(front[0] * ray[1] - front[1] * ray[0])
        return -math.atan2(cross, float(np.dot(front, ray[:2])))

    def _initial_stair_around_angle(self, pred: Dict[str, Any], record: Dict[str, Any]) -> float:
        """Bias the initial half-turn toward a nearby, marked staircase."""
        if (
            not getattr(self, "_align_initial_stair_around", False)
            or record.get("step") != 0
            or not self._geometry_backend.current_frame_tracked
        ):
            return math.pi
        from groundingvln.common.route import initial_stair_direction

        if not initial_stair_direction(self.instruction):
            return math.pi
        target = pred.get("target_point") or {}
        if not re.search(
            r"\b(?:stairs|steps|staircase|stairway)\b", str(target.get("label", "")), re.I
        ):
            return math.pi
        point = target.get("point_2d")
        bearing = self._marked_turn_bearing(point)
        if bearing is None or not math.radians(135.0) <= abs(bearing) <= math.radians(165.0):
            return math.pi
        hit = self._project_point_2d_to_world(point, project_to_floor=False)
        if hit is None or not np.isfinite(hit).all():
            return math.pi
        distance = float(np.linalg.norm(hit[:2] - self.mapper.current_position[:2]))
        if not 0.5 <= distance <= 3.0:
            return math.pi
        angle = math.copysign((math.pi + abs(bearing)) / 2, bearing)
        record["initial_stair_turn_alignment"] = {
            "marked_bearing_deg": math.degrees(bearing),
            "horizontal_distance_m": distance,
            "command_theta_deg": math.degrees(angle),
        }
        return angle

    def _grounded_turn_angle(
        self, pred: Dict[str, Any], record: Dict[str, Any], nominal: float
    ) -> float:
        """Align a requested turn with its optional, same-floor visual target."""
        if (
            not getattr(self, "_align_grounded_turn", False)
            or not self._geometry_backend.current_frame_tracked
            or self.mapper._transition_fresh()
        ):
            return nominal

        point = (pred.get("target_point") or {}).get("point_2d")
        bearing = self._marked_turn_bearing(point)
        if bearing is None:
            return nominal
        correction = bearing - nominal
        if (
            bearing * nominal <= 0.0
            or not math.radians(45.0) <= abs(bearing) <= math.radians(135.0)
            or abs(correction) < math.radians(15.0)
        ):
            return nominal

        depth_hit = self._project_point_2d_to_world(point, project_to_floor=False)
        origin = self.mapper.current_position
        floor_z = float(origin[2] + self.mapper.initial_floor_height)
        if (
            depth_hit is None
            or not np.isfinite(depth_hit).all()
            or abs(float(depth_hit[2]) - floor_z) > 0.25
            or np.linalg.norm(depth_hit[:2] - origin[:2]) < 0.55
        ):
            return nominal

        limit = math.radians(30.0)
        theta = nominal + float(np.clip(correction, -limit, limit))
        record["grounded_turn_alignment"] = {
            "point_2d": point,
            "nominal_theta_deg": math.degrees(nominal),
            "target_bearing_deg": math.degrees(bearing),
            "command_theta_deg": math.degrees(theta),
        }
        return theta

    def _is_bottom_center_move_target(self, point_2d) -> bool:
        if not isinstance(point_2d, (list, tuple)) or len(point_2d) != 2:
            return False
        try:
            point = np.asarray([float(point_2d[0]), float(point_2d[1])], dtype=np.float32)
        except (TypeError, ValueError):
            return False
        return (
            float(np.linalg.norm(point - self._bottom_center_fallback_point))
            <= self._bottom_center_fallback_tolerance
        )

    def _request_projection_reselect(
        self,
        record: Dict[str, Any],
        point_2d: Any,
        reason: str,
    ) -> PolarAction:
        """Ask for a different visible point without accumulating a hard stop."""
        self.current_path = []
        self._clear_habitat_spf_goal("projection_reselect")
        self._current_path_vertical_tracking = False
        self._need_restore_heading = False
        self._consecutive_plan_failures = 0
        self._consecutive_direct_moves = 0
        self._navigation_feedback = (
            "The previous move point had no valid depth and no safe navigable "
            "ground along either its viewing ray or the bottom center of the "
            "current view. Do not repeat that point. Choose a visible floor "
            "point nearer the bottom of the current image, or output an "
            "explicit turn action to reveal the route."
        )
        if (
            getattr(self, "_projection_reselect_rejected_point", False)
            and isinstance(point_2d, (tuple, list))
            and len(point_2d) == 2
            and all(isinstance(value, (int, float)) and 0 <= value <= 1000 for value in point_2d)
        ):
            x, y = (int(round(value)) for value in point_2d)
            self._navigation_feedback = (
                f"The MOVE target [{x}, {y}] in the current image could not be mapped to reachable floor. "
                "Choose a visibly separate patch of walkable floor that advances the same subtask. "
                "If you cannot see suitable floor in the direction of the route, turn to reveal it."
            )
        record["planning_status"] = {
            "status": "target_projection_unusable",
            "reason": str(reason),
            "target_point": point_2d,
            "reselect_vlm": True,
            "recovery": "request_vlm_reselect",
            "hard_failure_accumulated": False,
        }
        record["executed_action"] = None
        self._record_control_flow_failure(record, "target_projection_failed")
        return PolarAction.null

    @staticmethod
    def _path_distance(path: Sequence[Any]) -> float:
        if not path or len(path) <= 1:
            return 0.0
        points = [np.asarray(p, dtype=np.float32) for p in path]
        return float(
            sum(np.linalg.norm(points[i][:2] - points[i - 1][:2]) for i in range(1, len(points)))
        )

    def _terminal_move_cap(
        self, prediction: Dict[str, Any], path: Sequence[Any]
    ) -> Optional[float]:
        distance = getattr(self, "_terminal_move_cap_m", None)
        if distance is None:
            return None
        subtasks = self._subtasks_for_stop_guard()
        if not subtasks or not _TERMINAL_LOCATIVE_RE.search(subtasks[-1]):
            return None
        if self._normalize_task_text(prediction.get("current_task")) != self._normalize_task_text(
            subtasks[-1]
        ):
            return None
        if np.ptp(np.asarray(path, dtype=np.float32)[:, 2]) >= 0.35:
            return None
        normal = self._max_vlm_decision_move_distance
        return distance if normal <= 0 or distance < normal else None

    def _review_nearby_astar_detour(
        self,
        record: Dict[str, Any],
        path: Sequence[Any],
        distances: Dict[str, Any],
    ) -> bool:
        """Recheck a nearby target when the mapped path initially moves away."""
        if (
            not getattr(self, "_review_nearby_detour_enabled", False)
            or self._nearby_detour_review_used
            or record.get("source") != "vlm"
            or not self._geometry_backend.current_frame_tracked
            or self.mapper._transition_fresh()
            or max(
                self._max_unproductive_reselect_attempts, self._max_invalid_stop_reselect_attempts
            )
            < 1
        ):
            return False

        direct = distances["straight_line_distance"]
        full = distances["full_path_distance"]
        if not 0.50 <= direct <= 1.50 or full < max(2.50, 2.0 * direct):
            return False
        points = np.asarray(path, dtype=np.float32)
        if not np.isfinite(points).all() or np.ptp(points[:, 2]) > 0.20:
            return False
        prefix, _, _, _, _ = self._limit_path_distance(path, 1.0, allow_detour=False)
        prefix_distance = float(np.linalg.norm(points[-1, :2] - prefix[-1][:2]))
        if prefix_distance < direct + 0.25:
            return False

        self._nearby_detour_review_used = True
        self._navigation_feedback = (
            f"The marked target is about {direct:.1f} m away, but the mapped walking route "
            f"is about {full:.1f} m and initially moves farther from it. Check whether going "
            "around is required by the current subtask. If so, select the target again. "
            "Otherwise, select a reachable point on the visible route for this subtask."
        )
        record["planning_status"] = {
            "status": "review_nearby_astar_detour",
            "reselect_vlm": True,
            "straight_distance_m": direct,
            "full_path_distance_m": full,
            "distance_after_first_metre_m": prefix_distance,
        }
        record["executed_action"] = None
        return True

    def _limit_path_distance(
        self,
        path: Sequence[Any],
        max_distance: float,
        *,
        allow_detour: bool = True,
    ) -> Tuple[List[np.ndarray], float, float, bool, Dict[str, Any]]:
        points = [np.asarray(p, dtype=np.float32) for p in path]
        full_distance = self._path_distance(points)
        straight_distance = (
            float(np.linalg.norm(points[-1][:2] - points[0][:2])) if len(points) > 1 else 0.0
        )
        straight_ratio = 0.75
        detour_multiplier = 3.0
        audit = {
            "straight_line_distance": straight_distance,
            "full_path_distance": full_distance,
            "max_distance": float(max_distance),
            "detour_straight_ratio": straight_ratio,
            "detour_path_multiplier": detour_multiplier,
            "detour_exemption_enabled": allow_detour
            and bool(getattr(self, "_detour_distance_exemption", False)),
            "detour_exemption_applied": False,
        }
        if (
            not np.isfinite(max_distance)
            or max_distance <= 0
            or full_distance <= max_distance
            or len(points) <= 1
        ):
            audit["reason"] = "within_limit_or_limit_disabled"
            return points, full_distance, full_distance, False, audit

        detour_exempt = bool(
            audit["detour_exemption_enabled"]
            and np.isfinite(straight_distance)
            and straight_distance <= max_distance * straight_ratio
            and full_distance < max_distance * detour_multiplier
        )
        if detour_exempt:
            audit.update(
                {
                    "detour_exemption_applied": True,
                    "reason": "nearby_endpoint_bounded_detour",
                }
            )
            return points, full_distance, full_distance, False, audit

        limited = [points[0]]
        traveled = 0.0
        for prev, curr in zip(points[:-1], points[1:]):
            segment_vec = curr[:2] - prev[:2]
            segment_len = float(np.linalg.norm(segment_vec))
            if segment_len <= 1e-6:
                continue
            if traveled + segment_len <= max_distance:
                limited.append(curr)
                traveled += segment_len
                continue

            remaining = max_distance - traveled
            ratio = max(0.0, min(1.0, remaining / segment_len))
            interp = prev + (curr - prev) * ratio
            limited.append(interp.astype(np.float32))
            traveled = max_distance
            break

        if len(limited) == 1 and len(points) > 1:
            limited.append(points[1])
            traveled = float(np.linalg.norm(points[1][:2] - points[0][:2]))

        audit["reason"] = "path_distance_limit"
        return limited, full_distance, traveled, True, audit

    def _reset_unproductive_target_loop(self) -> None:
        self._last_unproductive_target = None
        self._repeated_unproductive_targets = 0
        self._navigation_feedback = ""

    def _handle_unproductive_move_target(
        self,
        record: Dict[str, Any],
        reason: str,
        target_distance: float,
        path_length: Optional[int] = None,
    ) -> PolarAction:
        self.current_path = []
        self._clear_habitat_spf_goal("unproductive_target")
        self._current_path_vertical_tracking = False
        self._need_restore_heading = False
        target = (
            np.asarray(self.target_world_position, dtype=np.float32)
            if self.target_world_position is not None
            else None
        )
        if target is not None and self._last_unproductive_target is not None:
            same_target = (
                float(np.linalg.norm(target[:2] - self._last_unproductive_target[:2]))
                < self._unproductive_target_epsilon
            )
        else:
            same_target = False

        if same_target:
            self._repeated_unproductive_targets += 1
        else:
            self._repeated_unproductive_targets = 1
        if target is not None:
            self._last_unproductive_target = target.copy()

        self._navigation_feedback = (
            "The previous move target projected too close to the current position or produced no motion. "
            "Do not repeat the same floor point. Choose a farther navigable point in the direction of the next landmark. "
            "If the next landmark is not visible, output an explicit turn action instead of a move target near your feet."
        )
        repeated = self._repeated_unproductive_targets
        status = {
            "status": "unproductive_move_target",
            "reason": reason,
            "target_distance": target_distance,
            "min_move_target_distance": self._min_move_target_distance,
            "repeated_count": repeated,
            "repeat_threshold": self._max_repeated_unproductive_targets,
            "reselect_vlm": True,
            "recovery": "request_vlm_reselect",
        }
        if path_length is not None:
            status["path_length"] = path_length

        if repeated >= self._max_repeated_unproductive_targets:
            status["loop_breaker"] = True

        record["planning_status"] = status
        record["executed_action"] = None
        self._record_control_flow_failure(record, reason)
        self._consecutive_plan_failures = 0
        self._consecutive_direct_moves = 0
        return PolarAction.null

    def _null_after_reselect_exhausted(
        self, record: Dict[str, Any], max_reselect_attempts: int
    ) -> PolarAction:
        status = dict(record.get("planning_status") or {})
        previous_status = str(status.get("status") or "")
        repeated_count = int(status.get("repeated_count") or 0)
        repeat_threshold = int(
            status.get("repeat_threshold") or self._max_repeated_unproductive_targets
        )
        unproductive_loop = previous_status == "unproductive_move_target" and (
            bool(status.get("loop_breaker")) or repeated_count >= repeat_threshold
        )
        if unproductive_loop:
            reason = str(status.get("reason") or "unproductive_move_target")
            if getattr(self, "_unproductive_floor_approach_enabled", False):
                point = ((record.get("prediction_json") or {}).get("target_point") or {}).get(
                    "point_2d"
                )
                approach = self._projection_floor_approach(record, point)
                if approach is not None:
                    self._last_unproductive_target = None
                    self._repeated_unproductive_targets = 0
                    status.update(
                        {
                            "status": "unproductive_move_recovery_approach",
                            "previous_status": previous_status,
                            "reselect_vlm": False,
                            "recovery": "approach_visible_floor",
                            "max_reselect_attempts": int(max_reselect_attempts),
                        }
                    )
                    record["planning_status"] = status
                    record["executed_action"] = {
                        **self._polar_action_to_dict(approach),
                        "reason": reason,
                    }
                    self.last_vlm_response = json.dumps(
                        {
                            "prediction_json": record.get("prediction_json"),
                            "postprocess": status,
                            "executed_action": record["executed_action"],
                        },
                        ensure_ascii=False,
                    )
                    return approach
            error_details = {
                "type": "control_flow_loop",
                "reason": reason,
                "step": record.get("step"),
                "previous_status": previous_status,
                "repeated_count": repeated_count,
                "repeat_threshold": repeat_threshold,
                "reselect_attempts": int(max_reselect_attempts),
            }
            recovery_queued = self._mark_control_flow_error(
                reason,
                {
                    key: value
                    for key, value in error_details.items()
                    if key not in {"type", "reason"}
                },
            )
            status.update(
                {
                    "status": (
                        "error_backtrack_queued" if recovery_queued else "control_flow_loop"
                    ),
                    "previous_status": previous_status,
                    "terminal_reason": None if recovery_queued else "control_flow_loop",
                    "reselect_vlm": False,
                    "recovery": ("automatic_backtrack" if recovery_queued else "terminate_episode"),
                    "max_reselect_attempts": int(max_reselect_attempts),
                }
            )
            record["planning_status"] = status
            record["executed_action"] = {
                "type": "null" if recovery_queued else "stop",
                "reason": ("error_backtrack_queued" if recovery_queued else "control_flow_loop"),
            }
            self.last_vlm_response = json.dumps(
                {
                    "prediction_json": record.get("prediction_json"),
                    "postprocess": status,
                    "executed_action": record["executed_action"],
                },
                ensure_ascii=False,
            )
            return PolarAction.null if recovery_queued else PolarAction.stop

        if previous_status == "invalid_nonfinal_stop":
            status["status"] = "invalid_nonfinal_stop_reselect_exhausted"
        elif previous_status == "target_projection_unusable":
            approach = self._projection_floor_approach(record, status.get("target_point"))
            if approach is None:
                # Reorient when the current view has no verified approach.
                action = PolarAction(r=0, theta=float(0.5 * self.turn_angle_rad), type="turn")
                recovery = "turn_for_new_depth_view"
                outcome = "target_projection_reselect_exhausted_scan"
            else:
                action = approach
                recovery = "approach_visible_floor"
                outcome = "target_projection_recovery_approach"
            status.update(
                {
                    "status": outcome,
                    "reselect_vlm": False,
                    "recovery": recovery,
                    "max_reselect_attempts": int(max_reselect_attempts),
                }
            )
            record["planning_status"] = status
            record["executed_action"] = {
                **self._polar_action_to_dict(action),
                "reason": "target_projection_unusable",
                "reselect_attempts": int(max_reselect_attempts),
            }
            self.last_vlm_response = json.dumps(
                {
                    "prediction_json": record.get("prediction_json"),
                    "postprocess": status,
                    "executed_action": record["executed_action"],
                },
                ensure_ascii=False,
            )
            return action
        else:
            status["status"] = "unproductive_move_target_reselect_exhausted"
        status["reselect_vlm"] = False
        status["recovery"] = "null_wait_for_next_vlm_step"
        status["max_reselect_attempts"] = int(max_reselect_attempts)
        record["planning_status"] = status
        record["executed_action"] = {
            "type": "null",
            "reason": status.get("reason", previous_status or "vlm_reselect"),
            "reselect_attempts": int(max_reselect_attempts),
        }
        self.last_vlm_response = json.dumps(
            {
                "prediction_json": record.get("prediction_json"),
                "postprocess": status,
                "executed_action": record["executed_action"],
            },
            ensure_ascii=False,
        )
        return PolarAction.null

    def _projection_floor_approach(
        self, record: Dict[str, Any], point_2d: Any
    ) -> Optional[PolarAction]:
        """Execute a locally verified approach after the VLM projection retry fails."""
        if (
            not getattr(self, "_projection_floor_approach_enabled", False)
            or not self._geometry_backend.current_frame_tracked
            or self._projection_floor_approach_count >= 4
            or getattr(self, "path_planner_backend", "mapper") != "mapper"
        ):
            return None
        ray = self._camera_ray_direction_from_point_2d(point_2d)
        if ray is None:
            return None
        path = self.mapper.plan_visible_floor_approach(ray[:2])
        if not path:
            return None
        target = np.asarray(path[-1], dtype=np.float32)
        current_task = (record.get("prediction_json") or {}).get("current_task")
        if self._wrong_memory_target_rejection(target, current_task=current_task) is not None:
            return None

        previous_target = self.target_world_position
        self.target_world_position = target
        self.current_path = list(path[1:])
        action = self._get_action_for_next_waypoint()
        if action is None or action.type == "null":
            self.current_path = []
            self.target_world_position = previous_target
            return None
        self._projection_floor_approach_count += 1
        self._navigation_feedback = (
            "The rejected click was replaced by a short approach on visible floor. "
            "Use the current observation to ground the intended destination."
        )
        record["projection_floor_approach"] = {
            "target_world_position": target.tolist(),
            "distance_m": self._path_distance(path),
        }
        return action

    @staticmethod
    def _normalize_task_text(text: Any) -> str:
        value = str(text or "").lower()
        value = re.sub(r"[^a-z0-9]+", " ", value)
        return " ".join(value.split())

    def _subtasks_for_stop_guard(self) -> List[str]:
        decomposition = self.instruction_decomposition
        subtasks = decomposition.get("subtasks") if isinstance(decomposition, dict) else None
        if not isinstance(subtasks, list):
            return []
        values = []
        for item in subtasks:
            if not isinstance(item, dict):
                continue
            text = str(item.get("subtask", "")).strip()
            if text:
                values.append(text)
        return values

    def _match_current_subtask_index(
        self, current_task: Any, subtasks: Sequence[str]
    ) -> Optional[int]:
        current_norm = self._normalize_task_text(current_task)
        if not current_norm:
            return None
        best_idx = None
        best_score = 0.0
        for idx, subtask in enumerate(subtasks):
            sub_norm = self._normalize_task_text(subtask)
            if not sub_norm:
                continue
            if current_norm == sub_norm:
                return idx
            if current_norm in sub_norm or sub_norm in current_norm:
                score = 0.98
            else:
                score = SequenceMatcher(None, current_norm, sub_norm).ratio()
            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx if best_score >= 0.72 else None

    def _allow_stop_for_current_subtask(self, pred: Dict[str, Any], record: Dict[str, Any]) -> bool:
        if (
            not self._allow_stop_after_initial_stairs(record)
            or not self._allow_stop_after_terminal_stairs(pred, record)
            or not self._allow_stop_by_landmark(record)
            or not self._allow_stop_by_terminal_grounding(pred, record)
            or not self._allow_stop_after_pending_terminal_turn(pred, record)
        ):
            return False
        if not self._stop_guard_enabled:
            return True

        subtasks = self._subtasks_for_stop_guard()
        if len(subtasks) <= 1:
            return True
        current_task = pred.get("current_task", "")
        matched_idx = self._match_current_subtask_index(current_task, subtasks)
        if matched_idx is None or matched_idx >= len(subtasks) - 1:
            return True

        next_subtask = subtasks[matched_idx + 1] if matched_idx + 1 < len(subtasks) else ""
        final_subtask = subtasks[-1]
        self._navigation_feedback = (
            "Your previous decision tried to stop after completing a non-final subtask. "
            f'The matched current subtask is {matched_idx + 1}/{len(subtasks)}: "{subtasks[matched_idx]}". '
            f'Do not stop yet. Continue with the next subtask: "{next_subtask}". '
            f'Only output stop when the final subtask is complete: "{final_subtask}".'
        )
        record["planning_status"] = {
            "status": "invalid_nonfinal_stop",
            "reason": "stop_before_final_subtask",
            "reselect_vlm": True,
            "recovery": "request_vlm_reselect",
            "matched_subtask_index": int(matched_idx),
            "subtask_count": int(len(subtasks)),
            "current_task": str(current_task),
            "next_subtask": next_subtask,
            "final_subtask": final_subtask,
        }
        record["executed_action"] = None
        self._record_control_flow_failure(record, "stop_before_final_subtask")
        self._consecutive_plan_failures = 0
        self._consecutive_direct_moves = 0
        self._need_restore_heading = False
        return False

    def _allow_stop_with_consistent_reasoning(self, record: Dict[str, Any]) -> bool:
        """Ask once for a fresh decision when STOP contradicts the current explanation."""
        if (
            not getattr(self, "_contradictory_stop_review_enabled", False)
            or self._contradictory_stop_review_used
            or record.get("source") == "vlm_reselect"
            or self._max_invalid_stop_reselect_attempts < 1
        ):
            return True
        prefix, close_tag, _ = str(record.get("prediction_text") or "").partition("</think>")
        _, open_tag, reasoning = prefix.partition("<think>")
        if not open_tag or not close_tag:
            return True
        reasoning = re.sub(
            r"<(obj|prev_obj|target)>([^|<>]*)\|[^<>]*</\1>",
            r"\2",
            reasoning,
            flags=re.IGNORECASE,
        )
        pending = _COT_INCOMPLETE_ROUTE_RE.search(reasoning)
        if pending is None:
            return True

        self._contradictory_stop_review_used = True
        evidence = pending.group().strip()
        self._navigation_feedback = (
            f'Your previous explanation described unfinished navigation ("{evidence}") and chose STOP. '
            "Check the instruction, current view and recent motion to resolve this. "
            "If a required step remains, choose a grounded action to complete it. "
            "Choose STOP if the requested stopping location has been reached."
        )
        record["planning_status"] = {
            "status": "review_contradictory_stop",
            "reason": "stop_reasoning_reports_incomplete_route",
            "reselect_vlm": True,
            "evidence": evidence,
        }
        record["executed_action"] = None
        return False

    def _observed_review_turn_degrees(self, runtime, prior_step, step, direction):
        trace = [point for point in runtime.trace if prior_step <= point.trace_index <= step]
        if not trace or trace[0].trace_index != prior_step or trace[-1].trace_index != step:
            return None
        if any(
            "backtrack" in point.action_source or point.action_source == "tracking_recovery"
            for point in trace[1:]
        ):
            return None
        sign = 1.0 if direction == "left" else -1.0
        return math.degrees(
            sum(
                max(0.0, sign * self._normalize_angle(curr.yaw - prev.yaw))
                for prev, curr in zip(trace, trace[1:])
            )
        )

    def _allow_stop_after_skipped_required_turn(
        self, pred: Dict[str, Any], record: Dict[str, Any]
    ) -> bool:
        """Review a jump to STOP after an explicitly unfinished earlier turn."""
        if (
            not getattr(self, "_skipped_required_turn_review_enabled", False)
            or self._skipped_required_turn_review_used
            or record.get("source") == "vlm_reselect"
            or self._max_invalid_stop_reselect_attempts < 1
            or not self._geometry_backend.current_frame_tracked
        ):
            return True
        runtime = self._runtime_recovery
        if runtime is None:
            return True
        active = runtime.active_occurrence_index
        if active is None or not 0 <= active < len(runtime.subtasks) - 2:
            return True
        earlier = runtime.subtasks[active]
        earlier_task = self._normalize_task_text(earlier)
        final_task = self._normalize_task_text(runtime.subtasks[-1])
        directions = _ROUTE_REQUIRED_TURN_RE.findall(earlier.lower())
        if (
            len(directions) != 1
            or self._normalize_task_text(pred.get("current_task")) != final_task
            or sum(self._normalize_task_text(task) == earlier_task for task in runtime.subtasks)
            != 1
        ):
            return True
        step = int(record["step"])
        prior = next(
            (
                decision
                for decision in reversed(self.vlm_responses)
                if decision.get("step", step) < step
                and decision.get("prediction_json")
                and decision.get("executed_action")
            ),
            None,
        )
        if (
            prior is None
            or self._normalize_task_text(prior["prediction_json"].get("current_task"))
            != earlier_task
        ):
            return True
        reasoning = str(prior.get("prediction_text") or "").partition("</think>")[0]
        if not _COT_PENDING_EARLIER_TURN_RE.search(reasoning):
            return True
        direction = directions[0]
        prior_step = int(prior["step"])
        rotation = self._observed_review_turn_degrees(runtime, prior_step, step, direction)
        if rotation is None or rotation >= 25.0:
            return True

        self._skipped_required_turn_review_used = True
        self._navigation_feedback = (
            f'Your previous decision was working on "{earlier}" and said its {direction} turn was still pending. '
            f"The observed {direction} rotation since then is about {rotation:.0f} degrees. "
            "Check the current view against that maneuver and subsequent route steps before choosing STOP."
        )
        record["planning_status"] = {
            "status": "review_stop_after_skipped_required_turn",
            "reselect_vlm": True,
            "active_subtask_index": active,
            "final_subtask_index": len(runtime.subtasks) - 1,
            "direction": direction,
            "observed_turn_deg": rotation,
            "prior_step": prior_step,
        }
        record["executed_action"] = None
        return False

    def _allow_stop_after_pending_terminal_turn(
        self, pred: Dict[str, Any], record: Dict[str, Any]
    ) -> bool:
        """Review a STOP when the previous reasoning explicitly left a turn pending."""
        if (
            not getattr(self, "_pending_terminal_turn_review_enabled", False)
            or self._pending_terminal_turn_review_used
            or record.get("source") == "vlm_reselect"
            or not self._geometry_backend.current_frame_tracked
        ):
            return True
        runtime = self._runtime_recovery
        if runtime is None or runtime.active_occurrence_index != len(runtime.subtasks) - 1:
            return True
        final = runtime.subtasks[-1]
        task = self._normalize_task_text(pred.get("current_task"))
        directions = _TERMINAL_TURN_RE.findall(final.lower())
        if len(directions) != 1 or task != self._normalize_task_text(final):
            return True

        step = int(record["step"])
        prior = next(
            (
                decision
                for decision in reversed(self.vlm_responses)
                if decision.get("step", step) < step
                and decision.get("prediction_json")
                and decision.get("executed_action")
            ),
            None,
        )
        if prior is None or task != self._normalize_task_text(
            prior["prediction_json"].get("current_task")
        ):
            return True
        reasoning = str(prior.get("prediction_text") or "").partition("</think>")[0]
        if not _COT_PENDING_TURN_RE.search(reasoning):
            return True

        prior_step = int(prior["step"])
        direction = directions[0]
        rotation = self._observed_review_turn_degrees(runtime, prior_step, step, direction)
        if rotation is None or rotation >= 25.0:
            return True

        self._pending_terminal_turn_review_used = True
        self._navigation_feedback = (
            f"Your previous decision said the final subtask still required a {direction} turn. "
            f"The observed {direction} rotation since then is about {rotation:.0f} degrees. "
            "Check the current view and path to determine whether the requested maneuver and stopping location are complete."
        )
        record["planning_status"] = {
            "status": "review_stop_after_pending_terminal_turn",
            "reselect_vlm": True,
            "direction": direction,
            "observed_turn_deg": rotation,
            "prior_step": prior_step,
        }
        record["executed_action"] = None
        return False

    def _allow_stop_after_initial_stairs(self, record: Dict[str, Any]) -> bool:
        if not getattr(self, "_stair_stop_review_enabled", False):
            return True
        progress = self._initial_stair_progress_m()
        if progress is None or progress >= 1.0 or self._stair_stop_reviews >= 2:
            return True
        stair_direction = "up" if self._initial_stair_direction > 0 else "down"
        self._stair_stop_reviews += 1
        self._navigation_feedback = (
            f"Before stopping, verify the initial instruction to go {stair_direction} the stairs. "
            f"Observed height change in that direction is {max(0.0, progress):.1f} m. "
            "Check whether you are still at an intermediate landing and continue to the "
            "requested destination if the staircase or final landmark is still ahead."
        )
        record["planning_status"] = {
            "status": "review_stair_stop",
            "reason": "initial_stair_transition_unverified",
            "reselect_vlm": True,
            "direction": stair_direction,
            "signed_height_change_m": progress,
            "review_attempt": self._stair_stop_reviews,
        }
        record["executed_action"] = None
        return False

    def _initial_stair_progress_m(self) -> Optional[float]:
        direction = getattr(self, "_initial_stair_direction", 0)
        start_height = getattr(self, "_stair_stop_start_height", None)
        if not direction or start_height is None:
            return None
        backend = self._geometry_backend
        if not backend.current_frame_tracked or getattr(backend, "_tracking_restart_count", 0):
            return None
        height = float(self.curr_obs["agent_state"].position[1])
        progress = direction * (height - start_height)
        return progress if np.isfinite(progress) else None

    def _allow_stop_after_terminal_stairs(
        self, pred: Dict[str, Any], record: Dict[str, Any]
    ) -> bool:
        """Recheck an explicit staircase when the tracked subtask stays on its entry level."""
        if (
            not getattr(self, "_terminal_stair_review_enabled", False)
            or self._terminal_stair_review_used
            or record.get("source") == "vlm_reselect"
        ):
            return True
        backend = self._geometry_backend
        runtime = self._runtime_recovery
        if (
            runtime is None
            or not backend.current_frame_tracked
            or getattr(backend, "_tracking_restart_count", 0)
        ):
            return True
        subtasks = self._subtasks_for_stop_guard()
        if not subtasks or runtime.active_occurrence_index != len(subtasks) - 1:
            return True
        task = subtasks[-1]
        if self._normalize_task_text(pred.get("current_task")) != self._normalize_task_text(task):
            return True
        from groundingvln.common.route import terminal_stair_direction

        direction = terminal_stair_direction(task)
        checkpoint = runtime.checkpoint_for_occurrence(runtime.active_occurrence_index)
        if not direction or checkpoint is None:
            return True
        height = float(self.curr_obs["agent_state"].position[1])
        progress = direction * (height - checkpoint.pose.habitat_position[1])
        if not np.isfinite(progress) or progress >= 0.45:
            return True
        stair_direction = "up" if direction > 0 else "down"
        motion = (
            f"The measured height change since the start of this subtask is {abs(progress):.1f} m "
            f"in the opposite direction."
            if progress < -0.20
            else "The measured height has changed only slightly since the start of this subtask."
        )
        self._terminal_stair_review_used = True
        self._navigation_feedback = (
            f"The final subtask calls for walking {stair_direction} a staircase. {motion} "
            "Check the current view and your recent path for the specified flight and destination. "
            "If you have reached the requested stopping position, stop. Otherwise continue the route."
        )
        record["planning_status"] = {
            "status": "review_terminal_stair_progress",
            "reselect_vlm": True,
            "direction": stair_direction,
            "signed_height_change_m": progress,
        }
        record["executed_action"] = None
        return False

    def _stair_progress_feedback(self) -> str:
        ordinary_feedback = getattr(self, "_stair_progress_feedback_enabled", False)
        pending_feedback = getattr(self, "_pending_initial_stair_feedback_enabled", False)
        if not (ordinary_feedback or pending_feedback) or self._initial_stair_progress_complete:
            return ""
        progress = self._initial_stair_progress_m()
        if progress is None:
            return ""
        expected = "up" if self._initial_stair_direction > 0 else "down"
        if (
            pending_feedback
            and not self._pending_initial_stair_feedback_used
            and abs(progress) < 0.25
            and self.traveled_distance >= 1.1
        ):
            self._pending_initial_stair_feedback_used = True
            return (
                "The observed camera height remains within 0.25 m of the starting floor "
                "after the recent approach. "
                f"The first instruction goes {expected} the stairs. "
                "Check that the next path follows the staircase before moving toward later landmarks."
            )
        if not ordinary_feedback or abs(progress) < 0.25:
            return ""
        if progress >= 1.2:
            self._initial_stair_progress_complete = True
            return ""
        motion = "risen" if progress * self._initial_stair_direction > 0 else "descended"
        observed = f"Since the start, the camera has {motion} about {abs(progress):.1f} m."
        if progress < 0:
            return f"{observed} The first instruction goes {expected} the stairs. Look for the staircase leading {expected}."
        return f"{observed} Verify from the current view whether the initial stair flight continues beyond this point."

    def _repeated_visual_target_feedback(self) -> str:
        """Ask for fresh endpoint evidence after repeated image-relative moves."""
        if (
            not getattr(self, "_repeated_target_review_enabled", False)
            or not self._geometry_backend.current_frame_tracked
        ):
            return ""
        recent = self._target_pose_history[-3:]
        subtasks = self._subtasks_for_stop_guard()
        if (
            len(recent) != 3
            or not subtasks
            or not re.search(r"\b(?:stop|wait)\b", subtasks[-1], re.I)
        ):
            return ""
        final_task = self._normalize_task_text(subtasks[-1])
        if any(
            self._normalize_task_text(pose.get("current_task")) != final_task for pose in recent
        ):
            return ""
        targets = [pose.get("target_point") or {} for pose in recent]
        labels = [self._normalize_landmark(target.get("label", "")) for target in targets]
        if (
            not labels[0]
            or len(set(labels)) != 1
            or any(not target.get("point_2d") for target in targets)
        ):
            return ""
        pixels = np.asarray([target["point_2d"] for target in targets], dtype=np.float32)
        if (
            pixels.shape != (3, 2)
            or not np.isfinite(pixels).all()
            or np.any(np.ptp(pixels, axis=0) > 35)
        ):
            return ""

        current = np.asarray(self.mapper.current_position, dtype=np.float32)
        positions = np.asarray([pose["agent_position"] for pose in recent] + [current])
        if not np.isfinite(positions).all() or np.ptp(positions[:, 2]) > 0.35:
            return ""
        traveled = np.linalg.norm(np.diff(positions[:, :2], axis=0), axis=1)
        advance = float(np.linalg.norm(current[:2] - positions[0, :2]))
        if np.any(traveled < 0.50) or advance < 2.5:
            return ""

        previous_review = self._last_repeated_target_review_xy
        since_review = (
            float(np.linalg.norm(current[:2] - previous_review))
            if previous_review is not None
            else float("inf")
        )
        if since_review >= 3.0 and self._repeated_target_review_count < 2:
            self._repeated_target_review_count += 1
            self._last_repeated_target_review_xy = current[:2].copy()
        elif since_review > 0.05:
            return ""
        return (
            f"You advanced about {advance:.1f} m while targeting nearly the same image point "
            f"three times. Check the current view and your visual history against the stopping "
            f'condition in "{subtasks[-1]}". Determine whether that location is still ahead, '
            "currently here, or already passed before choosing your next action."
        )

    def _terminal_doorway_feedback(self) -> str:
        """Check a requested doorway while the front depth view brackets it."""
        if (
            not getattr(self, "_terminal_doorway_review_enabled", False)
            or self._terminal_doorway_review_used
            or not self._geometry_backend.current_frame_tracked
        ):
            return ""
        subtasks = self._subtasks_for_stop_guard()
        targets = self._target_pose_history
        if not subtasks or not targets or not _STOP_IN_PASSAGE_RE.search(subtasks[-1]):
            return ""
        if self._normalize_task_text(targets[-1].get("current_task")) != self._normalize_task_text(
            subtasks[-1]
        ):
            return ""

        depth = np.asarray(self.curr_obs.get("depth_sensor"))
        if depth.ndim == 3 and depth.shape[2] == 1:
            depth = depth[:, :, 0]
        if depth.ndim != 2 or min(depth.shape) < 16:
            return ""
        height, width = depth.shape
        band = depth[int(0.15 * height) : int(0.40 * height)]
        ranges = []
        for lo, hi in ((0.12, 0.28), (0.45, 0.55), (0.72, 0.88)):
            section = band[:, int(lo * width) : int(hi * width)]
            valid = section[np.isfinite(section) & (section > 0)]
            if valid.size < 0.65 * section.size:
                return ""
            ranges.append(float(np.median(valid)))
        left, forward, right = ranges
        if max(left, right) > 1.0 or forward < 2.5:
            return ""

        self._terminal_doorway_review_used = True
        if getattr(
            self, "_terminal_next_doorway_stop_enabled", False
        ) and _STOP_IN_NEXT_DOORWAY_RE.search(subtasks[-1]):
            task = self._normalize_task_text(subtasks[-1])
            # Confirm an approach to this passage during the final subtask.
            # A narrow start location or a sideways glimpse is insufficient.
            current = np.asarray(self.mapper.current_position, dtype=np.float32)
            for pose in reversed(targets):
                if self._normalize_task_text(pose.get("current_task")) != task:
                    break
                start = np.asarray(pose["agent_position"], dtype=np.float32)
                approach = float(np.linalg.norm(current[:2] - start[:2]))
                if approach >= 2.0 and abs(float(current[2] - start[2])) < 0.35:
                    self._terminal_next_doorway_stop_pending = {
                        "subtask": task,
                        "approach_m": approach,
                        "left_depth_m": left,
                        "right_depth_m": right,
                        "forward_depth_m": forward,
                    }
                    break
        return (
            "The depth view shows close surfaces on both sides and an opening ahead, consistent "
            "with being at a doorway. Check whether this is the doorway specified by the final "
            "subtask. If you are at the requested stopping point, stop here before going farther."
        )

    @staticmethod
    def _normalize_landmark(label: str) -> str:
        normalized = NavigationMixin._normalize_task_text(label)
        return re.sub(r"^(?:the|a|an) ", "", normalized)

    @staticmethod
    def _stop_grounding_tags(record: Dict[str, Any]) -> Sequence[Any]:
        from groundingvln.common.grounding import parse_grounding_tags

        text = str(record.get("prediction_text") or "")
        think = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
        if think is None:
            return ()
        tags, error = parse_grounding_tags(think[1])
        return () if error else tags

    def _review_terminal_landmark_switch(
        self,
        pred: Dict[str, Any],
        record: Dict[str, Any],
        path: Sequence[Any],
    ) -> bool:
        """Recheck a final move that leaves a recently corroborated landmark."""
        if (
            not getattr(self, "_terminal_landmark_switch_review_enabled", False)
            or self._terminal_departure_review_used
            or not self._geometry_backend.current_frame_tracked
        ):
            return False
        subtasks = self._subtasks_for_stop_guard()
        if not subtasks or self._normalize_task_text(
            pred.get("current_task")
        ) != self._normalize_task_text(subtasks[-1]):
            return False
        locative = _TERMINAL_LOCATIVE_RE.search(subtasks[-1])
        if locative is None or locative["relation"].lower() not in {
            "at",
            "by",
            "near",
            "next to",
            "beside",
            "in front of",
        }:
            return False
        label = self._normalize_landmark(locative["where"])
        if label in {"room", "floor", "wall", "hallway", "hall", "area", "place"}:
            return False
        points = np.asarray(path, dtype=np.float64)
        if len(points) < 2 or not np.isfinite(points).all() or np.ptp(points[:, 2]) >= 0.35:
            return False

        markers = []
        for tag in self._stop_grounding_tags(record):
            if tag.kind == "obj" and self._normalize_landmark(tag.label) == label:
                marker = self._project_point_2d_to_world(tag.point_2d, project_to_floor=False)
                if marker is not None and np.isfinite(marker).all():
                    markers.append(marker[:2])
        if not markers or any(np.linalg.norm(marker - markers[0]) > 0.35 for marker in markers[1:]):
            return False
        marker = np.median(markers, axis=0)
        origin = points[0, :2]
        step = int(record["step"])
        restart_count = int(getattr(self._geometry_backend, "_tracking_restart_count", 0))
        record["terminal_landmark_observation"] = {
            "label": label,
            "point_xy": marker.tolist(),
            "origin_xy": origin.tolist(),
            "tracking_restart_count": restart_count,
        }
        prior = []
        for row in reversed(self.vlm_responses):
            observation = row.get("terminal_landmark_observation")
            if (
                observation
                and row.get("committed")
                and 0 < step - row["step"] <= 20
                and observation["label"] == label
                and observation["tracking_restart_count"] == restart_count
            ):
                prior.append(observation)
                if len(prior) == 2:
                    break
        if len(prior) < 2:
            return False
        last, first = prior
        first_point, last_point = np.asarray(first["point_xy"]), np.asarray(last["point_xy"])
        if (
            np.linalg.norm(first_point - last_point) > 0.35
            or np.linalg.norm(np.subtract(first["origin_xy"], last["origin_xy"])) < 0.45
        ):
            return False
        anchor = (first_point + last_point) / 2
        ranges = np.linalg.norm(points[:, :2] - anchor, axis=1)
        current_range = float(np.linalg.norm(marker - origin))
        marker_shift = float(np.linalg.norm(marker - anchor))
        if (
            ranges[0] > 1.50
            or ranges[-1] - ranges[0] < 0.55
            or np.min(ranges) < ranges[0] - 0.15
            or current_range < 2.50
            or marker_shift < 1.50
        ):
            return False

        self._terminal_departure_review_used = True
        self._navigation_feedback = (
            f"Two recent views placed the {label} consistently about {ranges[0]:.1f} m from here. "
            f"The new marking is {marker_shift:.1f} m from that location, and the proposed move "
            f"would take you farther from the earlier marking. Check whether the views show "
            f'the same landmark and verify the final subtask, "{subtasks[-1]}". '
            "Choose STOP if you are already at the requested position. Otherwise choose a grounded next action."
        )
        record["planning_status"] = {
            "status": "review_terminal_landmark_switch",
            "landmark": label,
            "marker_shift_m": marker_shift,
            "earlier_landmark_xy": anchor.tolist(),
            "reselect_vlm": True,
        }
        record["executed_action"] = None
        return True

    def _terminal_landmark_viewpoint_action(self, record: Dict[str, Any]) -> Optional[PolarAction]:
        """Turn to obtain a new view when the remembered landmark is off to the side."""
        if not getattr(self, "_terminal_landmark_switch_turn_enabled", False):
            return None
        review = record["planning_status"]
        offset = np.asarray(review["earlier_landmark_xy"]) - self.mapper.current_position[:2]
        forward = -np.asarray(self.mapper.current_rotation)[:2, 2]
        if (
            not np.isfinite(offset).all()
            or not np.isfinite(forward).all()
            or np.linalg.norm(forward) < 1e-6
        ):
            return None
        cross = float(forward[0] * offset[1] - forward[1] * offset[0])
        bearing = -math.atan2(cross, float(np.dot(forward, offset)))
        if abs(bearing) < math.radians(60):
            return None
        theta = float(np.clip(bearing, -math.pi / 2, math.pi / 2))
        action = PolarAction(r=0, theta=theta, type="turn")
        self._need_restore_heading = False
        self._navigation_feedback += (
            " The camera is turning to inspect the earlier marking. Check the new view."
        )
        review.update(
            status="turn_for_terminal_landmark_review",
            reselect_vlm=False,
            turn_degrees=math.degrees(theta),
        )
        record["executed_action"] = self._polar_action_to_dict(action)
        return action

    def _review_terminal_landmark_departure(
        self,
        pred: Dict[str, Any],
        record: Dict[str, Any],
        path: Sequence[Any],
    ) -> bool:
        """Review a final move that leaves an explicitly grounded stopping landmark."""
        if (
            not getattr(self, "_terminal_departure_review_enabled", False)
            or self._terminal_departure_review_used
            or not self._geometry_backend.current_frame_tracked
        ):
            return False
        subtasks = self._subtasks_for_stop_guard()
        if not subtasks or self._normalize_task_text(
            pred.get("current_task")
        ) != self._normalize_task_text(subtasks[-1]):
            return False
        match = _TERMINAL_LOCATIVE_RE.search(subtasks[-1])
        if match is None or match["relation"].lower() not in {
            "at",
            "by",
            "near",
            "next to",
            "beside",
            "in front of",
        }:
            return False
        where = self._normalize_task_text(match["where"])
        points = np.asarray(path, dtype=np.float32)
        if len(points) < 2 or not np.isfinite(points).all() or np.ptp(points[:, 2]) >= 0.35:
            return False

        matches = []
        for tag in self._stop_grounding_tags(record):
            label = self._normalize_landmark(tag.label)
            if (
                tag.kind == "target"
                or not label
                or f" {label} " not in f" {where} "
                or label in {"room", "floor", "wall", "hallway", "hall", "area", "place"}
                or (_ORDINAL_LANDMARK_RE.search(where) and not _ORDINAL_LANDMARK_RE.search(label))
            ):
                continue
            point = self._project_point_2d_to_world(tag.point_2d, project_to_floor=False)
            if (
                point is None
                or not np.isfinite(point).all()
                or not -0.20 <= point[2] - points[0, 2] <= 2.35
            ):
                continue
            ranges = np.linalg.norm(points[:, :2] - point[:2], axis=1)
            # The same label may refer to a second instance farther ahead.
            if np.min(ranges) < ranges[0] - 0.15:
                return False
            if 0.35 <= ranges[0] <= 1.75:
                matches.append((label, ranges))
        if not matches:
            return False
        if any(ranges[-1] < ranges[0] + 0.60 for _, ranges in matches):
            return False

        label, ranges = min(matches, key=lambda item: item[1][0])
        self._terminal_departure_review_used = True
        self._navigation_feedback = (
            f"Your marked {label} is about {ranges[0]:.1f} m away and the proposed move "
            f"would increase that distance to about {ranges[-1]:.1f} m. Recheck the stopping "
            f'condition in "{subtasks[-1]}" against the current view. If you are already at '
            "the requested position, stop. Otherwise ground the next action toward the correct place."
        )
        record["planning_status"] = {
            "status": "review_terminal_landmark_departure",
            "landmark": label,
            "current_distance_m": float(ranges[0]),
            "planned_endpoint_distance_m": float(ranges[-1]),
            "reselect_vlm": True,
        }
        record["executed_action"] = None
        return True

    def _allow_stop_by_landmark(self, record: Dict[str, Any]) -> bool:
        """Recheck a STOP when its explicitly named nearby object is still far away."""

        landmark = getattr(self, "_stop_landmark", None)
        if not landmark or self._stop_landmark_review_used:
            return True
        if not self._geometry_backend.current_frame_tracked:
            return True

        position_xy = self.mapper.current_position[:2]
        distances = []
        for tag in self._stop_grounding_tags(record):
            if tag.kind == "target" or self._normalize_landmark(tag.label) != landmark:
                continue
            point = self._project_point_2d_to_world(tag.point_2d, project_to_floor=False)
            if point is None or not np.isfinite(point).all():
                return True
            distances.append(float(np.linalg.norm(point[:2] - position_xy)))
        if not distances or min(distances) <= _STOP_LANDMARK_RECHECK_DISTANCE_M:
            return True

        distance = min(distances)
        self._stop_landmark_review_used = True
        self._navigation_feedback = (
            f"Recheck STOP: the visible {landmark} you marked is still about {distance:.1f} m away. "
            "If it is the object specified by the instruction, continue towards its adjacent walkable floor. "
            "If you marked a different instance, identify the specified one before stopping."
        )
        record["planning_status"] = {
            "status": "review_landmark_stop",
            "reason": "grounded_stop_landmark_is_distant",
            "reselect_vlm": True,
            "landmark": landmark,
            "horizontal_distance_m": distance,
        }
        record["executed_action"] = None
        return False

    def _allow_stop_by_terminal_grounding(
        self, pred: Dict[str, Any], record: Dict[str, Any]
    ) -> bool:
        """Check whether the grounded end landmark supports the final STOP."""
        broad_review = getattr(self, "_terminal_grounding_review_enabled", False)
        conflict_review = getattr(self, "_terminal_depth_conflict_review_enabled", False)
        spatial_review = getattr(self, "_terminal_spatial_conflict_review_enabled", False)
        if (
            not (broad_review or conflict_review or spatial_review)
            or self._stop_landmark_review_used
            or not self._geometry_backend.current_frame_tracked
        ):
            return True
        if not broad_review and record.get("source") == "vlm_reselect":
            return True
        subtasks = self._subtasks_for_stop_guard()
        if not subtasks or self._normalize_task_text(
            pred.get("current_task")
        ) != self._normalize_task_text(subtasks[-1]):
            return True
        match = _TERMINAL_LOCATIVE_RE.search(subtasks[-1])
        if match is None:
            return True
        where = self._normalize_task_text(match["where"])
        matches = []
        current = np.asarray(self.mapper.current_position, dtype=np.float32)
        tags = self._stop_grounding_tags(record)
        for tag in tags:
            label = self._normalize_landmark(tag.label)
            if (
                tag.kind == "target"
                or not label
                or f" {label} " not in f" {where} "
                or label in {"room", "floor", "wall", "hallway", "hall", "area", "place"}
            ):
                continue
            point = self._project_point_2d_to_world(tag.point_2d, project_to_floor=False)
            if point is None or not np.isfinite(point).all():
                return True
            matches.append(
                (
                    label,
                    float(np.linalg.norm(point[:2] - current[:2])),
                    float(point[2] - current[2] + self._geometry_backend.camera_height_m),
                )
            )
        if not matches:
            return True

        nearest = min(matches, key=lambda item: item[1])
        reasoning = (
            str(record.get("prediction_text") or "")
            .partition("<think>")[2]
            .partition("</think>")[0]
        )
        near_claim = _COT_TERMINAL_DISTANCE_CLAIM_RE.search(reasoning) if conflict_review else None
        endpoints = [item for item in matches if _STAIR_ENDPOINT_RE.search(item[0])]
        if (
            near_claim
            and float(near_claim[1]) <= 1.5
            and nearest[1] > _STOP_LANDMARK_RECHECK_DISTANCE_M
        ):
            reason = "terminal_landmark_depth_conflict"
            observation = (
                f"Your reasoning reports being within {near_claim[1]} m of the destination. "
                f"Depth at the nearest matching landmark, {nearest[0]}, places it about {nearest[1]:.1f} m away."
            )
        elif (
            spatial_review
            and nearest[1] > 2.75
            and self._has_conflicting_stop_landmark_claim(reasoning, tags, nearest[0])
        ):
            reason = "terminal_landmark_spatial_conflict"
            observation = (
                f"Your reasoning reports already being at {nearest[0]}, while also marking it away from you. "
                f"Depth at that marking is about {nearest[1]:.1f} m away."
            )
        elif not broad_review:
            return True
        elif nearest[1] > 2.75:
            reason = "terminal_landmark_distance"
            observation = f"Your nearest grounded stopping landmark, {nearest[0]}, is about {nearest[1]:.1f} m away."
        elif endpoints and all(abs(item[2]) > 0.9 for item in endpoints):
            reason = "terminal_stair_endpoint_height"
            observation = "The stair endpoint you marked appears to be on a different level."
        elif _ORDINAL_LANDMARK_RE.search(where) and not any(
            _ORDINAL_LANDMARK_RE.search(item[0]) for item in matches
        ):
            reason = "terminal_landmark_order"
            observation = "The instruction specifies an ordered landmark. Check the approach history to confirm its position in the sequence."
        else:
            return True

        self._stop_landmark_review_used = True
        self._navigation_feedback = (
            f"{observation} Verify that your current position satisfies the final subtask, "
            f'"{subtasks[-1]}"\nIf the stopping condition is satisfied, choose stop again. '
            "Otherwise ground a reachable next action toward the specified location."
        )
        record["planning_status"] = {
            "status": "review_terminal_grounding",
            "reason": reason,
            "landmark_groundings": matches,
            "reselect_vlm": True,
        }
        record["executed_action"] = None
        return False

    @classmethod
    def _has_conflicting_stop_landmark_claim(
        cls, reasoning: str, tags: Sequence[Any], label: str
    ) -> bool:
        """Recognize a close-position claim and a directional cue for the same marker."""
        if not any(
            tag.kind == "obj"
            and cls._normalize_landmark(tag.label) == label
            and _COT_LANDMARK_DIRECTION_RE.match(reasoning, tag.end)
            for tag in tags
        ):
            return False
        quoted = re.escape(label)
        plain = re.sub(r"<obj>([^<>|]+)\|[^<>]+</obj>", r"\1", reasoning)
        return bool(
            re.search(
                r"\b(?:standing|positioned|stopped|waiting|located|arrived) "
                r"(?:(?:just|right|already|now) )?(?:inside|in|at|near|by|next to|beside) "
                rf"(?:the |a |an )?{quoted}\b",
                cls._normalize_task_text(plain),
            )
        )

    def _mapper_planning_debug(self) -> Dict[str, Any]:
        debug = {}
        try:
            waypoints = getattr(self.mapper, "waypoints", np.array([]))
            debug["waypoint_count"] = int(waypoints.shape[0]) if hasattr(waypoints, "shape") else 0
        except Exception:
            debug["waypoint_count"] = None
        for name in (
            "navigable_pcd",
            "obstacle_pcd",
            "stair_pcd",
            "landing_pcd",
            "transition_support_pcd",
        ):
            try:
                pcd = getattr(self.mapper, name, None)
                debug[f"{name}_points"] = (
                    0 if pcd is None or pcd.is_empty() else int(pcd.point.positions.shape[0])
                )
            except Exception:
                debug[f"{name}_points"] = None
        try:
            debug["current_position"] = [
                float(x) for x in np.asarray(self.mapper.current_position).tolist()
            ]
        except Exception:
            debug["current_position"] = None
        debug["floor_level"] = int(getattr(self.mapper, "floor_level", 0))
        for name in ("floor_height", "last_floor_height"):
            value = getattr(self.mapper, name, None)
            debug[name] = None if value is None else float(value)
        try:
            debug["agent_foot_height"] = float(
                self.mapper.current_position[2] + self.mapper.initial_floor_height
            )
            debug["floor_height_foot_error"] = float(
                debug["floor_height"] - debug["agent_foot_height"]
            )
        except Exception:
            debug["agent_foot_height"] = None
            debug["floor_height_foot_error"] = None
        debug["transition_active"] = bool(getattr(self.mapper, "transition_active", False))
        debug["transition_direction"] = int(getattr(self.mapper, "transition_direction", 0))
        target_height = getattr(self.mapper, "transition_target_height", None)
        debug["transition_target_height"] = None if target_height is None else float(target_height)
        try:
            records = getattr(self.mapper, "last_path_debug_records", None)
            if isinstance(records, list):
                debug["path_debug_records"] = records
        except Exception:
            debug["path_debug_records"] = None
        try:
            debug["failed_path_edges"] = self.mapper.failed_path_edges_snapshot()
        except Exception:
            debug["failed_path_edges"] = []
        try:
            debug["obstacle_evidence"] = dict(
                getattr(self.mapper, "last_obstacle_evidence_audit", {})
            )
        except Exception:
            debug["obstacle_evidence"] = None
        return debug

    def _direct_move_fallback(self, record: Dict[str, Any], reason: str) -> Optional[PolarAction]:
        """Use the VLM target direction for early exploration when map waypoints are not ready."""
        if self._consecutive_direct_moves >= self._max_consecutive_direct_moves:
            return None
        target = self.target_world_position
        if target is None:
            return None
        agent_pos = np.asarray(self.mapper.current_position, dtype=np.float32)
        target = np.asarray(target, dtype=np.float32)
        vec = target[:2] - agent_pos[:2]
        dist = float(np.linalg.norm(vec))
        if not np.isfinite(dist) or dist < 0.05:
            return None

        fallback_step = min(float(self.forward_step), 1.0)
        fallback_end = agent_pos.copy()
        fallback_end[:2] += vec / dist * min(dist, fallback_step)
        failed_edge_start = agent_pos.copy()
        try:
            failed_edge_start[2] += float(self.mapper.initial_floor_height)
        except Exception:
            pass
        failed_edge_end = fallback_end.copy()
        failed_edge_end[2] = failed_edge_start[2]
        try:
            failed_edge = self.mapper.failed_path_edge_for_segment(
                failed_edge_start,
                failed_edge_end,
            )
        except Exception:
            failed_edge = None
        if failed_edge is not None:
            record["failed_path_edge_direct_fallback_rejection"] = {
                "reason": "runtime_failed_edge_blocked",
                "blocked_by": failed_edge,
                "candidate_start": [float(value) for value in failed_edge_start[:3]],
                "candidate_end": [float(value) for value in failed_edge_end[:3]],
            }
            self._navigation_feedback = (
                "The previous planned edge was physically blocked. Choose a "
                "different route around the obstacle and do not retry the same "
                "narrow passage."
            )
            return None

        self._consecutive_direct_moves += 1
        self._need_restore_heading = False
        action = self._action_towards_vector(vec, max_forward=fallback_step)
        if (
            getattr(self, "_track_direct_fallback_edges", False)
            and action.type == "move_forward"
            and self._geometry_backend.current_frame_tracked
        ):
            # The controller can accept a target slightly off its current
            # heading. Quarantine the commanded segment, using its actual
            # forward direction and control distance.
            forward = -self.mapper.current_rotation[:2, 2]
            heading_norm = float(np.linalg.norm(forward))
            if np.isfinite(heading_norm) and heading_norm > 1e-6:
                commanded_end = failed_edge_start.copy()
                commanded_end[:2] += forward * (action.r / heading_norm)
                self._pending_path_follow_edge = {
                    "start": failed_edge_start,
                    "end": commanded_end,
                    "motion_source": "direct_fallback",
                }

        record["planning_status"] = {
            "status": "direct_fallback",
            "reason": reason,
            "distance_to_target": dist,
            "max_forward_distance": fallback_step,
            "direct_fallback_count": self._consecutive_direct_moves,
        }
        record["executed_action"] = self._polar_action_to_dict(action)
        self._record_control_flow_failure(record, reason)
        return action

    def _remember_target_pose(self, pred: Dict[str, Any], target_world: np.ndarray) -> None:
        pose = {
            "target_world_position": np.asarray(target_world, dtype=np.float32).copy(),
            "agent_position": np.asarray(self.mapper.current_position, dtype=np.float32).copy(),
            "agent_rotation": np.asarray(self.mapper.current_rotation, dtype=np.float32).copy(),
            "target_point": pred.get("target_point"),
            "action": pred.get("action"),
            "current_task": pred.get("current_task"),
        }
        self._target_pose_history.append(pose)
        self._target_pose_history = self._target_pose_history[-self._max_target_pose_history :]

    def _select_stuck_recovery_pose(self) -> Optional[Dict[str, Any]]:
        if not self._target_pose_history:
            return None
        # Prefer the target before the current stuck target. If only one exists,
        # use it as the best available pre-stuck target point.
        idx = -2 if len(self._target_pose_history) >= 2 else -1
        pose = self._target_pose_history[idx]
        return {
            "target_world_position": np.asarray(
                pose["target_world_position"], dtype=np.float32
            ).copy(),
            "agent_rotation": np.asarray(pose["agent_rotation"], dtype=np.float32).copy(),
            "target_point": pose.get("target_point"),
        }

    def _build_cross_height_stuck_direct_retry(self) -> Optional[Dict[str, Any]]:
        """Build the one-shot direct retry used for non-stair height mismatches."""

        target = getattr(self, "target_world_position", None)
        if target is None:
            return None
        try:
            target = np.asarray(target, dtype=np.float32).reshape(-1)
            agent_position = np.asarray(
                self.mapper.current_position,
                dtype=np.float32,
            ).reshape(-1)
            if (
                target.size < 3
                or agent_position.size < 3
                or not np.all(np.isfinite(target[:3]))
                or not np.all(np.isfinite(agent_position[:3]))
            ):
                return None
            foot_z = float(agent_position[2] + self.mapper.initial_floor_height)
            height_diff = float(target[2] - foot_z)
        except (AttributeError, TypeError, ValueError):
            return None

        threshold = float(
            getattr(
                self,
                "_cross_height_stuck_threshold_m",
                0.3,
            )
        )
        # Treat the configured boundary as inclusive despite float32 depth
        # projection noise: the retry is for differences strictly above it.
        if abs(height_diff) <= threshold + 1e-6:
            return None

        transition_fresh = False
        try:
            transition_fresh_fn = getattr(self.mapper, "_transition_fresh", None)
            transition_fresh = bool(callable(transition_fresh_fn) and transition_fresh_fn())
        except Exception:
            transition_fresh = False
        if transition_fresh:
            return None

        direction = target[:2] - agent_position[:2]
        if float(np.linalg.norm(direction)) <= 1e-6:
            return None
        return {
            "phase": "align_or_move",
            "target_world_position": target[:3].copy(),
            "height_diff_m": height_diff,
            "height_threshold_m": threshold,
            "max_direct_distance_m": float(
                getattr(
                    self,
                    "_cross_height_stuck_direct_distance_m",
                    1.0,
                )
            ),
            "min_progress_m": float(
                getattr(
                    self,
                    "_cross_height_stuck_min_progress_m",
                    0.05,
                )
            ),
        }

    def _start_stuck_recovery(
        self,
        step: Optional[int],
        displacement: float,
        commanded_distance: float,
        actual_distance: float,
    ) -> None:
        self._stuck_event_count += 1
        self.current_path = []
        self._clear_habitat_spf_goal("stuck_recovery")
        self._current_path_vertical_tracking = False
        self._need_restore_heading = False
        self._consecutive_direct_moves = 0
        self._recovering_from_stuck = True
        self._stuck_recovery_steps = 0
        self._recovery_last_distance = None
        self._recovery_no_progress_steps = 0
        self._recovery_target_pose = self._select_stuck_recovery_pose()
        self._cross_height_stuck_direct_retry = self._build_cross_height_stuck_direct_retry()
        record = {
            "step": int(step) if step is not None else None,
            "source": "stuck_detector",
            "prediction_text": None,
            "prediction_json": None,
            "parse_error": None,
            "target_world_position": (
                [
                    float(x)
                    for x in np.asarray(
                        self._recovery_target_pose["target_world_position"]
                    ).tolist()
                ]
                if self._recovery_target_pose is not None
                else None
            ),
            "planning_status": {
                "status": "stuck_detected",
                "window_steps": self._stuck_window_steps,
                "actual_displacement": float(displacement),
                "actual_path_distance": float(actual_distance),
                "commanded_distance": float(commanded_distance),
                "threshold": self._stuck_displacement_threshold,
                "actual_distance_threshold": self._stuck_actual_distance_threshold,
                "commanded_distance_threshold": self._stuck_commanded_distance_threshold,
                "min_forward_actions": self._stuck_min_forward_actions,
                "stuck_event_count": self._stuck_event_count,
                "recovery_target_point": (
                    self._recovery_target_pose.get("target_point")
                    if self._recovery_target_pose is not None
                    else None
                ),
                "cross_height_direct_retry": (
                    {
                        key: (
                            [float(value) for value in np.asarray(value).tolist()]
                            if key == "target_world_position"
                            else value
                        )
                        for key, value in self._cross_height_stuck_direct_retry.items()
                        if key != "phase"
                    }
                    if self._cross_height_stuck_direct_retry is not None
                    else None
                ),
            },
            "executed_action": None,
        }
        self.vlm_responses.append(record)
        self.last_vlm_response = json.dumps(record["planning_status"], ensure_ascii=False)

    def _stuck_recovery_action(self, step: int) -> PolarAction:
        self._stuck_recovery_steps += 1
        pose = self._recovery_target_pose
        direct_retry = self._cross_height_stuck_direct_retry
        direct_retry_result = None
        record_target_world_position = None
        if isinstance(direct_retry, dict) and direct_retry.get("phase") == "evaluate_move":
            agent_pos = np.asarray(self.mapper.current_position, dtype=np.float32)
            move_start = np.asarray(
                direct_retry.get("move_start_position"),
                dtype=np.float32,
            )
            actual_progress = float(np.linalg.norm(agent_pos[:2] - move_start[:2]))
            direct_retry["actual_progress_m"] = actual_progress
            min_progress = float(direct_retry.get("min_progress_m", 0.05))
            self._cross_height_stuck_direct_retry = None
            if actual_progress >= min_progress:
                self._recovering_from_stuck = False
                self._recovery_target_pose = None
                self._reset_stuck_window()
                action = PolarAction.null
                status = "cross_height_direct_retry_succeeded"
                direct_retry_result = {
                    "status": "succeeded",
                    "actual_progress_m": actual_progress,
                    "min_progress_m": min_progress,
                }
                record_target_world_position = np.asarray(
                    direct_retry["target_world_position"],
                    dtype=np.float32,
                )
            else:
                direct_retry_result = {
                    "status": "failed_no_progress",
                    "actual_progress_m": actual_progress,
                    "min_progress_m": min_progress,
                }

        if isinstance(self._cross_height_stuck_direct_retry, dict):
            direct_retry = self._cross_height_stuck_direct_retry
            target = np.asarray(
                direct_retry["target_world_position"],
                dtype=np.float32,
            )
            record_target_world_position = target
            agent_pos = np.asarray(self.mapper.current_position, dtype=np.float32)
            vec = target[:2] - agent_pos[:2]
            action = self._action_towards_vector(
                vec,
                max_forward=float(direct_retry["max_direct_distance_m"]),
            )
            if action.type == "move_forward":
                direct_retry["phase"] = "evaluate_move"
                direct_retry["move_start_position"] = agent_pos[:3].copy()
                status = "cross_height_direct_retry_moving"
            elif action.type == "turn":
                status = "cross_height_direct_retry_aligning"
            else:
                self._cross_height_stuck_direct_retry = None
                direct_retry_result = {
                    "status": "failed_invalid_direction",
                }
                status = "cross_height_direct_retry_invalid_direction"
        elif direct_retry_result is not None and direct_retry_result["status"] == "succeeded":
            pass
        elif pose is None or self._stuck_recovery_steps > self._max_stuck_recovery_steps:
            action = self._finish_stuck_recovery_with_scan()
            status = "stuck_recovery_give_up_scan"
        else:
            target = np.asarray(pose["target_world_position"], dtype=np.float32)
            agent_pos = np.asarray(self.mapper.current_position, dtype=np.float32)
            vec = target[:2] - agent_pos[:2]
            dist = float(np.linalg.norm(vec))
            if (
                self._recovery_last_distance is not None
                and dist >= self._recovery_last_distance - 0.05
            ):
                self._recovery_no_progress_steps += 1
            else:
                self._recovery_no_progress_steps = 0
            self._recovery_last_distance = dist

            if self._recovery_no_progress_steps >= self._stuck_recovery_no_progress_patience:
                action = self._finish_stuck_recovery_with_scan()
                status = "stuck_recovery_no_progress_scan"
            elif dist > 0.35:
                action = self._action_towards_vector(vec, max_forward=0.5)
                status = "returning_to_pre_stuck_target"
            else:
                angle_diff = self._yaw_diff_to_rotation(
                    np.asarray(pose["agent_rotation"], dtype=np.float32)
                )
                if abs(angle_diff) > np.deg2rad(10):
                    action = PolarAction(
                        r=0,
                        theta=float(
                            np.clip(-angle_diff, -self.turn_angle_rad, self.turn_angle_rad)
                        ),
                        type="turn",
                    )
                    status = "restoring_pre_stuck_heading"
                else:
                    self._recovering_from_stuck = False
                    self._recovery_target_pose = None
                    self._reset_stuck_window()
                    action = PolarAction.null
                    status = "stuck_recovery_complete"

        record = {
            "step": int(step),
            "source": "stuck_recovery",
            "prediction_text": None,
            "prediction_json": None,
            "parse_error": None,
            "target_world_position": (
                [
                    float(x)
                    for x in np.asarray(
                        record_target_world_position
                        if record_target_world_position is not None
                        else pose["target_world_position"]
                    ).tolist()
                ]
                if record_target_world_position is not None or pose is not None
                else None
            ),
            "planning_status": {
                "status": status,
                "recovery_step": self._stuck_recovery_steps,
                "max_recovery_steps": self._max_stuck_recovery_steps,
                "no_progress_steps": self._recovery_no_progress_steps,
                "no_progress_patience": self._stuck_recovery_no_progress_patience,
                "cross_height_direct_retry_result": direct_retry_result,
            },
            "executed_action": self._polar_action_to_dict(action),
        }
        self.vlm_responses.append(record)
        self.last_vlm_response = json.dumps(
            {
                "source": "stuck_recovery",
                "planning_status": record["planning_status"],
                "executed_action": record["executed_action"],
            },
            ensure_ascii=False,
        )
        return action

    def _finish_stuck_recovery_with_scan(self) -> PolarAction:
        self._recovering_from_stuck = False
        self._recovery_target_pose = None
        self._cross_height_stuck_direct_retry = None
        self._reset_stuck_window()
        self._navigation_feedback = (
            "The previous recovery did not make enough progress. Re-evaluate the scene after this turn "
            "and choose a different navigable target instead of returning to the same point."
        )
        direction = -1.0 if self._stuck_event_count % 2 else 1.0
        return PolarAction(r=0, theta=float(direction * self.turn_angle_rad), type="turn")

    def _action_towards_vector(self, vec_xy: np.ndarray, max_forward: float = 0.5) -> PolarAction:
        dist = float(np.linalg.norm(vec_xy))
        if not np.isfinite(dist) or dist < 1e-6:
            return PolarAction.null
        forward_vec_3d = -self.mapper.current_rotation[:, 2]
        forward_vec_2d = forward_vec_3d[:2]
        forward_norm = float(np.linalg.norm(forward_vec_2d))
        if forward_norm < 1e-6:
            return PolarAction.null
        forward_vec_2d = forward_vec_2d / forward_norm
        agent_angle = float(np.arctan2(forward_vec_2d[1], forward_vec_2d[0]))
        target_angle = float(np.arctan2(vec_xy[1], vec_xy[0]))
        angle_diff = (target_angle - agent_angle + np.pi) % (2 * np.pi) - np.pi
        if abs(angle_diff) > np.deg2rad(15):
            return PolarAction(
                r=0,
                theta=float(np.clip(-angle_diff, -self.turn_angle_rad, self.turn_angle_rad)),
                type="turn",
            )
        return PolarAction(
            r=min(
                dist,
                self._estimated_geometry_forward_limit(max_forward),
            ),
            theta=0,
            type="move_forward",
        )

    def _yaw_diff_to_rotation(self, target_rotation: np.ndarray) -> float:
        curr_forward = -self.mapper.current_rotation[:, 2]
        target_forward = -target_rotation[:, 2]
        curr_2d = curr_forward[:2]
        target_2d = target_forward[:2]
        if np.linalg.norm(curr_2d) < 1e-6 or np.linalg.norm(target_2d) < 1e-6:
            return 0.0
        curr_angle = float(np.arctan2(curr_2d[1], curr_2d[0]))
        target_angle = float(np.arctan2(target_2d[1], target_2d[0]))
        return (target_angle - curr_angle + np.pi) % (2 * np.pi) - np.pi
