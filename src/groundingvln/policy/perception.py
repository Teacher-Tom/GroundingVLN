from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import PIL.Image
from PIL import Image

from groundingvln.habitatsim.simulator import PolarAction


class PerceptionMixin:
    """Integrate depth, odometry, camera panels, and visual memory."""

    def get_estimated_geometry_summary(self) -> Optional[Dict[str, Any]]:
        """Return compact provenance/audit data for optional geometry."""

        if self._geometry_backend is None:
            return None
        summary = dict(self._geometry_backend.summary())
        summary["closed_loop_control_step_m"] = float(self._slam_control_step_m)
        summary["normal_turn_angle_deg"] = float(np.rad2deg(self.turn_angle_rad))
        summary["auxiliary_depth_enabled"] = bool(self._auxiliary_depth_enabled)
        summary["visual_turn_sample_deg"] = float(np.rad2deg(self._slam_max_visual_turn_rad))
        summary["visual_translation_sample_step_m"] = getattr(
            self, "_slam_visual_sample_step_m", None
        )
        summary["restore_heading_enabled"] = bool(getattr(self, "_restore_heading_enabled", True))
        summary["restore_heading_threshold_deg"] = float(
            np.rad2deg(
                getattr(
                    self,
                    "_restore_heading_threshold_rad",
                    np.deg2rad(30.0),
                )
            )
        )
        summary["backtrack_vertical_waypoint_tolerance_m"] = getattr(
            self,
            "_visual_backtrack_vertical_tolerance_m",
            None,
        )
        summary["runtime_heading_source"] = getattr(
            self,
            "_runtime_heading_source",
            os.environ.get("GROUNDINGVLN_RUNTIME_HEADING_SOURCE", "projected_forward"),
        )
        summary["visual_waypoint_servo"] = {
            "enabled": bool(getattr(self, "_visual_waypoint_servo_enabled", False)),
            **getattr(self, "_visual_waypoint_servo_stats", {}),
        }
        summary["visual_multiview_map"] = {
            "enabled": bool(getattr(self, "_visual_multiview_map_enabled", False)),
            **getattr(self, "_visual_multiview_map_stats", {}),
        }
        summary["waypoint_reached_z_tolerance_m"] = float(
            os.environ.get(
                "GROUNDINGVLN_WAYPOINT_REACHED_Z_TOL",
                ".10",
            )
        )
        if getattr(self, "_verify_final_waypoint_clearance", False):
            summary["final_waypoint_clearance_checks"] = dict(self._final_waypoint_clearance_checks)
        summary["stair_waypoint_overshoot"] = {
            "allowance_m": float(getattr(self, "_stair_waypoint_overshoot_m", 0.0)),
            "skipped_waypoints": int(getattr(self, "_stair_waypoint_overshoot_skips", 0)),
        }
        summary["waypoint_reverse_turns"] = list(
            getattr(
                self,
                "_recent_waypoint_reverse_turns",
                [],
            )
        )
        summary["projection_fallback_intent_feedback"] = {
            "enabled": bool(getattr(self, "_projection_fallback_intent_feedback_enabled", False)),
            "preserved_targets": int(getattr(self, "_projection_fallback_preserved_targets", 0)),
        }
        summary["tracking_loss_translation_stop"] = {
            "enabled": bool(getattr(self, "_stop_move_on_tracking_loss_enabled", False)),
            "stopped_commands": int(getattr(self, "_tracking_loss_translation_stops", 0)),
        }
        summary["stale_vertical_path_replan"] = {
            "enabled": bool(getattr(self, "_replan_stale_vertical_path_enabled", False)),
            "cancelled_paths": int(getattr(self, "_stale_vertical_path_replans", 0)),
        }
        if getattr(self, "_review_ambiguous_vertical_projection", False):
            summary["ambiguous_vertical_projection_reviews"] = (
                self._ambiguous_vertical_projection_reviews
            )
        summary["backtrack_height_tolerance_skips"] = sum(
            (event.get("result") or {}).get("height_tolerance_skips", 0)
            for event in getattr(self, "_runtime_backtrack_audit", [])
        ) + int(getattr(getattr(self, "_backtrack_controller", None), "height_tolerance_skips", 0))
        summary["floor_ray_projection"] = {
            "enabled": bool(getattr(self, "_floor_ray_projection_enabled", False)),
            "requires_ground_label": bool(getattr(self, "_floor_ray_requires_ground_label", False)),
            "preserves_xy": bool(getattr(self, "_floor_ray_preserve_xy", False)),
            "min_height_offset_m": float(getattr(self, "_floor_ray_min_height_offset_m", 0.0)),
            **getattr(self, "_floor_ray_projection_counts", {}),
        }
        evidence = getattr(self.mapper, "obstacle_evidence", None)
        naive_support = getattr(self.mapper, "naive_support_audit", None)
        if naive_support is not None:
            summary["naive_path_support"] = dict(naive_support)
        if evidence is not None:
            summary["temporal_obstacle_map"] = evidence.summary()
            summary["temporal_obstacle_map"]["floor_top_margin_m"] = float(
                getattr(
                    self.mapper,
                    "last_navigation_floor_margin_m",
                    float(os.environ.get("GROUNDINGVLN_VISUAL_FLOOR_TOP_MARGIN_M", ".15") or ".15"),
                )
            )
        if getattr(self, "_rtabmap_visual_sample_step_m", None) is not None:
            summary["rtabmap_visual_sample_step_m"] = float(self._rtabmap_visual_sample_step_m)
        selection = getattr(self, "_rtabmap_start_sampling", None)
        if selection is not None:
            summary["rtabmap_start_sampling"] = dict(selection)
        return summary

    def _select_rtabmap_start_sampling(self, observation: dict) -> None:
        """Keep more RGB-D overlap when the first view is almost entirely near surfaces."""
        if not getattr(self, "_rtabmap_start_sampling_enabled", False):
            return
        threshold = float(os.environ.get("GROUNDINGVLN_RTABMAP_NEAR_START_FRACTION", "0.95"))
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("The RTAB-Map near-depth fraction must be in [0, 1]")
        configured = self._rtabmap_visual_sample_step_m
        depth = np.asarray(observation.get("depth_sensor"), dtype=np.float32)
        valid = (
            np.isfinite(depth)
            & (depth >= self.sim_wrapper.min_depth)
            & (depth <= self.sim_wrapper.max_depth)
        )
        usable = int(np.count_nonzero(valid))
        near_count = int(np.count_nonzero(valid & (depth < 2.0)))
        near_fraction = near_count / usable if usable else None
        if near_fraction is not None and near_fraction >= threshold:
            self._rtabmap_visual_sample_step_m = min(configured, 0.10)
        self._rtabmap_start_sampling = {
            "valid_depth_count": usable,
            "near_valid_depth_count": near_count,
            "near_valid_depth_fraction": near_fraction,
            "near_depth_fraction_threshold": threshold,
            "configured_stride_m": configured,
            "selected_stride_m": self._rtabmap_visual_sample_step_m,
        }

    def _configure_stair_detection_from_instruction(self, instruction: str) -> None:
        """Configure stair detection and its persistent route-instruction prior."""
        text = str(instruction).lower()
        stair_words = (
            "stair",
            "stairs",
            "step",
            "steps",
            "upstairs",
            "downstairs",
            "ascend",
            "descend",
        )
        stair_phrases = (
            "go up",
            "go down",
            "walk up",
            "walk down",
            "climb up",
            "climb down",
            "head up",
            "head down",
        )
        has_stair_instruction = any(word in text for word in stair_words) or any(
            phrase in text for phrase in stair_phrases
        )
        self.mapper.enable_stair_detection = bool(has_stair_instruction)
        self.mapper.stair_instruction_prior = bool(has_stair_instruction)

    def update_map(self, obs: dict):
        """Fuse the front view and optionally cache-aligned side RGB-D views."""
        if self._geometry_backend is not None and not self._geometry_backend.current_frame_tracked:
            # Do not fuse a depth map under a stale pose during a short SLAM
            # relocalization gap.  The image/depth remain available to the VLM
            # while tracking is being rebuilt.
            logging.warning("Skipping map fusion for an untracked SLAM frame")
            return []
        agent_state = obs["agent_state"]
        if getattr(self, "_visual_multiview_map_enabled", False):
            cached = getattr(self, "_pending_visual_map_views", {})
            frame_index = int(getattr(self._geometry_backend, "_frame_index", -1))
            views = []
            for entry in cached.values():
                age = frame_index - entry["frame_index"]
                if not 0 <= age <= 24:
                    self._visual_multiview_map_stats["stale_views_discarded"] += 1
                    continue
                views.append(entry["view"])
                self._visual_multiview_map_stats["max_integrated_age_frames"] = max(
                    self._visual_multiview_map_stats["max_integrated_age_frames"],
                    age,
                )
            cached.clear()
            if views:
                side_view_count = len(views)
                views.append(
                    {
                        "rgb": obs["color_sensor"],
                        "depth": obs.get("map_depth_sensor", obs["depth_sensor"]),
                        "position": agent_state.position,
                        "rotation": agent_state.sensor_states["color_sensor"].rotation,
                        "camera_intrinsic": self.mapper.camera_intrinsic,
                    }
                )
                instances = self.mapper.update_multiview(
                    views,
                    primary_index=len(views) - 1,
                    do_instance_segmentation=self.enable_instance_segmentation,
                    interpolation_steps=50,
                    floor_top_margin=0.10,
                )
                self._visual_multiview_map_stats["integrated_views"] += side_view_count
                self._visual_multiview_map_stats["map_updates"] += 1
                return instances if instances is not None else []
        instances = self.mapper.update(
            obs["color_sensor"],
            obs.get("map_depth_sensor", obs["depth_sensor"]),
            agent_state.position,
            agent_state.sensor_states["color_sensor"].rotation,
            do_instance_segmentation=self.enable_instance_segmentation,
        )
        return instances if instances is not None else []

    def _cache_visual_map_view(self, view_name, rgb, depth, intrinsic, state):
        """Retain a side RGB-D frame with its original estimated rig pose."""
        backend = self._geometry_backend
        if (
            not getattr(self, "_visual_multiview_map_enabled", False)
            or not backend.current_frame_tracked
        ):
            return
        frame_index = int(getattr(backend, "_frame_index", -1))
        if frame_index < 0:
            return
        values = np.asarray(depth, dtype=np.float32)
        if values.shape != np.asarray(rgb).shape[:2]:
            raise ValueError("Visual map view depth must match its RGB coordinates")
        valid = (
            np.isfinite(values)
            & (values >= float(backend.min_depth_m))
            & (values <= float(backend.max_depth_m))
        )
        rotation = state.sensor_states["color_sensor"].rotation
        self._pending_visual_map_views[view_name] = {
            "frame_index": frame_index,
            "view": {
                "rgb": np.asarray(rgb)[:, :, :3].copy(),
                "depth": np.where(valid, values, 0.0).astype(np.float32),
                "position": np.asarray(state.position, dtype=np.float32).copy(),
                "rotation": rotation.copy() if isinstance(rotation, np.ndarray) else rotation,
                "camera_intrinsic": np.asarray(intrinsic, dtype=np.float32).copy(),
            },
        }
        self._visual_multiview_map_stats["registered_views"] += 1

    def _visual_waypoint_servo_target(self, action: PolarAction):
        """Bind feedback to the current ordinary path node, never a recovery."""
        if (
            not getattr(self, "_visual_waypoint_servo_enabled", False)
            or action.type != "move_forward"
            or float(action.r) <= 0.0
            or abs(float(action.theta)) > 1e-6
            or getattr(self, "_pending_step_is_backtrack_primitive", False)
            or getattr(self, "_path_follow_override", None)
            or not getattr(self, "current_path", None)
        ):
            return None
        target = np.asarray(self.current_path[0], dtype=np.float32).copy()
        xy_tolerance = float(os.environ.get("GROUNDINGVLN_WAYPOINT_REACHED_XY_TOL", ".30"))
        final = getattr(self._geometry_backend, "final_waypoint_tolerance_m", None)
        if len(self.current_path) == 1 and final is not None:
            xy_tolerance = min(xy_tolerance, float(final))
        if (
            target.shape != (3,)
            or not np.isfinite(target).all()
            or np.linalg.norm(target[:2] - self.mapper.current_position[:2]) <= xy_tolerance
        ):
            return None
        stats = getattr(self, "_visual_waypoint_servo_stats", None)
        if stats is None:
            stats = self._visual_waypoint_servo_stats = {
                "commands": 0,
                "early_stops": 0,
                "shortened_command_distance_m": 0.0,
            }
        stats["commands"] += 1
        return dict(
            target=target,
            xy_tolerance_m=xy_tolerance,
            z_tolerance_m=float(os.environ.get("GROUNDINGVLN_WAYPOINT_REACHED_Z_TOL", ".10")),
            vertical_tracking=bool(getattr(self, "_current_path_vertical_tracking", False)),
        )

    def _visual_waypoint_servo_feedback(self, target, observation):
        # observation has already passed through the RGB-only adapter. Use the
        # mapper's own coordinate conversion without fusing this final frame
        # twice; _execute_and_track owns its final map update.
        position = (
            self.mapper.translation_func(observation["agent_state"].position)
            - self.mapper.initial_position
        )
        xy_error = float(np.linalg.norm(target["target"][:2] - position[:2]))
        z_error = abs(float(target["target"][2] - (position[2] + self.mapper.initial_floor_height)))
        arrived = bool(
            np.isfinite(xy_error)
            and np.isfinite(z_error)
            and xy_error < target["xy_tolerance_m"]
            and (not target["vertical_tracking"] or z_error < target["z_tolerance_m"])
        )
        return dict(arrived=arrived, xy_error_m=xy_error, z_error_m=z_error)

    def _record_visual_waypoint_servo_stop(self, action, requested, feedback, observation):
        event = dict(
            reason="waypoint_reached_in_visual_sample",
            requested_distance_m=requested,
            commanded_distance_m=float(action.r),
            **feedback,
        )
        stats = self._visual_waypoint_servo_stats
        stats["early_stops"] += 1
        stats["shortened_command_distance_m"] += requested - float(action.r)
        observation.setdefault("estimated_geometry", {})["waypoint_servo"] = event
        # These are executed-primitive fields, not a rewrite of a VLM decision.
        # Preserve the request separately and report only actual command bytes
        # to clipping detection, motion history, and rollout tracing.
        records = getattr(self, "vlm_responses", [])
        if records:
            record = records[-1]
            executed = record.get("executed_action") or {}
            if (
                executed.get("type") == "move_forward"
                and abs(float(executed.get("r", 0.0)) - requested) < 1e-6
            ):
                record["executed_action"] = self._polar_action_to_dict(action)
                record["visual_waypoint_servo"] = event

    def _step_with_estimated_geometry(self, action: PolarAction) -> dict:
        """Execute one action while retaining visual overlap for SLAM turns.

        Pure turns are sampled at the configured visual increment. Optional
        translation samples update geometry inside one control command.
        When tracking margin is low, sample turns at most 2.5 degrees
        apart and pure translation at most 2.5 cm apart.  Every intermediate
        RGB-D frame advances SLAM without supplying commanded-motion odometry.
        A tracking restart may use the executed turn increment to anchor the
        new odometry frame while visual orientation is unavailable.
        """

        if self._geometry_backend is None:
            return self.sim_wrapper.step(action, include_side_views=False)
        radius = float(getattr(action, "r", 0.0) or 0.0)
        theta = float(getattr(action, "theta", 0.0) or 0.0)
        pure_turn = abs(radius) <= 1e-6
        pure_move = not pure_turn and abs(theta) <= 1e-6
        continue_recovery_turn = (
            pure_turn
            and getattr(action, "type", None) == "turn"
            and getattr(self, "_continue_tracking_recovery_turn", False)
            and self._pending_action_source == "vlm_tracking_recovery"
        )
        recovery_turn_budget = math.radians(15.0)
        first_interrupted_theta = 0.0
        turn_recovery = None
        servo_target = self._visual_waypoint_servo_target(action) if pure_move else None
        remaining_radius = radius
        remaining_theta = theta
        cautious_turn = False
        cautious_move = False
        observation = None
        for _ in range(4096):
            low_margin = bool(getattr(self._geometry_backend, "low_tracking_margin", False))
            if pure_turn:
                # Do not return to a larger camera jump midway through the
                # same turn just because one frame briefly gains inliers.
                cautious_turn = cautious_turn or low_margin
                turn_limit = self._slam_max_visual_turn_rad
                if cautious_turn:
                    turn_limit = min(turn_limit, np.deg2rad(2.5))
                if turn_recovery is not None:
                    turn_limit = min(turn_limit, recovery_turn_budget)
                segment_theta = np.sign(remaining_theta) * min(abs(remaining_theta), turn_limit)
                segment_radius = 0.0
            elif pure_move:
                cautious_move = cautious_move or low_margin
                sample_step = getattr(self, "_rtabmap_visual_sample_step_m", None)
                if sample_step is None:
                    sample_step = getattr(self, "_slam_visual_sample_step_m", None)
                forward_limit = sample_step if sample_step is not None else abs(remaining_radius)
                if cautious_move:
                    forward_limit = min(forward_limit, 0.025)
                segment_radius = np.sign(remaining_radius) * min(
                    abs(remaining_radius), forward_limit
                )
                segment_theta = 0.0
            else:
                segment_radius = remaining_radius
                segment_theta = remaining_theta
            segment_action = PolarAction(
                r=float(segment_radius),
                theta=float(segment_theta),
                type=getattr(action, "type", "turn"),
            )
            raw_observation = self.sim_wrapper.step(
                segment_action,
                include_side_views=False,
            )
            motion_hint = (
                {
                    "commanded_translation_m": float(segment_radius),
                    "commanded_turn_rad": float(segment_theta),
                }
                if getattr(self._geometry_backend, "supports_control_motion_hint", False)
                else {}
            )
            observation = self._geometry_backend.adapt_observation(
                raw_observation,
                initialize=False,
                **motion_hint,
            )
            pose_audit_callback = getattr(self, "_pose_audit_callback", None)
            if pose_audit_callback is not None:
                # Evaluation-only observer. Its raw Habitat pose is never
                # inserted into the observation or used by the controller.
                pose_audit_callback(raw_observation, observation, segment_action)
            remaining_radius -= float(segment_radius)
            remaining_theta -= float(segment_theta)
            if turn_recovery is not None:
                recovery_turn_budget -= abs(float(segment_theta))
            recovery = observation.get("estimated_geometry", {}).get("tracking_recovery")
            if (
                recovery is None
                and pure_move
                and radius > 0.0
                and getattr(self, "_stop_move_on_tracking_loss_enabled", False)
                and not getattr(self, "_pending_step_is_backtrack_primitive", False)
                and not self._geometry_backend.current_frame_tracked
            ):
                geometry = observation.setdefault("estimated_geometry", {})
                recovery = geometry["tracking_recovery"] = {
                    "reset": False,
                    "tracked": False,
                    "status": "translation_interrupted_on_visual_tracking_loss",
                    "frame_index": int(geometry.get("frame_index", -1)),
                }
                action.r = radius - remaining_radius
                event = {
                    "requested_distance_m": radius,
                    "sent_distance_m": float(action.r),
                    "frame_index": recovery["frame_index"],
                }
                self._tracking_loss_translation_stops = (
                    int(
                        getattr(
                            self,
                            "_tracking_loss_translation_stops",
                            0,
                        )
                    )
                    + 1
                )
                if self.vlm_responses:
                    record = self.vlm_responses[-1]
                    record["executed_action"] = self._polar_action_to_dict(action)
                    record["tracking_loss_translation_interruption"] = event
            complete = abs(remaining_radius) <= 1e-6 and abs(remaining_theta) <= 1e-6
            if continue_recovery_turn and recovery is not None:
                if turn_recovery is None:
                    first_interrupted_theta = theta - remaining_theta
                if turn_recovery is None or recovery["reset"]:
                    turn_recovery = dict(recovery)
                if not complete and recovery_turn_budget > 1e-6:
                    # Search in the requested direction without fusing a map
                    # across a tracking reset. Replan at the first clean frame.
                    continue
            if turn_recovery is not None:
                geometry = observation["estimated_geometry"]
                turn_recovery.update(
                    {
                        "tracked": geometry["tracked"],
                        "frame_index": geometry["frame_index"],
                        "status": (
                            "awaiting_features"
                            if not geometry["tracked"]
                            else "restarted"
                            if turn_recovery["reset"]
                            else "reacquired"
                        ),
                        "additional_turn_deg": math.degrees(
                            abs(theta - remaining_theta - first_interrupted_theta)
                        ),
                    }
                )
                geometry["tracking_recovery"] = recovery = turn_recovery
            if recovery is not None:
                # The remaining command belongs to an obsolete visual plan.
                # Record only the portion actually sent to the simulator.
                recovery["executed_action"] = {
                    "r": radius - remaining_radius,
                    "theta": theta - remaining_theta,
                    "type": getattr(action, "type", None),
                }
                break
            if (
                not complete
                and servo_target is not None
                and self._geometry_backend.current_frame_tracked
            ):
                feedback = self._visual_waypoint_servo_feedback(servo_target, observation)
                if feedback["arrived"]:
                    action.r = radius - remaining_radius
                    self._record_visual_waypoint_servo_stop(action, radius, feedback, observation)
                    complete = True
            if not complete and self._geometry_backend.current_frame_tracked:
                state = observation["agent_state"]
                self.mapper.update(
                    observation["color_sensor"],
                    observation.get("map_depth_sensor", observation["depth_sensor"]),
                    state.position,
                    state.sensor_states["color_sensor"].rotation,
                    do_instance_segmentation=False,
                )
            if complete:
                break
        else:
            raise RuntimeError("Estimated geometry action exceeded visual frame budget")
        return observation

    def _handle_tracking_recovery(self, observation: dict) -> None:
        """Abandon the interrupted plan and prepare a fresh visual decision."""
        recovery = observation["estimated_geometry"]["tracking_recovery"]
        recovery["env_step"] = int(self._runtime_env_step_id) + 1
        self.curr_obs = observation
        self._clear_habitat_spf_goal("tracking_recovery")
        preserve_map = (
            getattr(self, "_preserve_map_after_in_place_restart", False)
            and recovery["reset"]
            and recovery["tracked"]
            and recovery.get("known_in_place_restart", False)
        )
        if preserve_map:
            recovery["map_preserved"] = True
            self.mapper.waypoints = np.array([])
        elif recovery["reset"]:
            # Rebuilding geometry does not advance the subtask. Preserve its
            # step/distance budgets, but old poses cannot guide a backtrack.
            self._subtask_timeout_trace_start_env_step = int(self._runtime_env_step_id)
            state = observation["agent_state"]
            self.mapper.reset(state.position, state.rotation)
            self.mapper.waypoints = np.array([])
            self._vlm_path_points = []
            self._target_pose_history = []
            runtime = getattr(self, "_runtime_recovery", None)
            if runtime is not None:
                runtime.restart_geometry(self._current_runtime_pose())
            self._runtime_episode_start_pose = self._current_runtime_pose()

        self.current_path = []
        self._current_path_vertical_tracking = False
        self._need_restore_heading = False
        self.target_world_position = None
        self._unsnapped_target_world_position = None
        self._path_follow_override = None
        self._pending_path_follow_edge = None
        self._failed_path_edge_candidate = None
        self._recovering_from_stuck = False
        self._recovery_target_pose = None
        self._cross_height_stuck_direct_retry = None
        self._stuck_recovery_steps = 0
        self._recovery_no_progress_steps = 0
        self._recovery_last_distance = None
        self._backtrack_controller = None
        self._backtrack_session = None
        self._last_backtrack_command = None
        self._last_committed_normal_plan = None
        self._pending_backtrack_last_step_rule = None
        self._pending_error_backtrack_trigger = None
        self._active_owner_decision_id = None
        self._active_plan_id = None
        self._pending_action_source = "tracking_recovery"
        self._pending_step_is_backtrack_primitive = False
        self._last_step_was_backtrack = False
        self._path_context_frames = []
        self._last_query_path_context = None
        self._subtask_timeout_review_until_step = None
        self._current_panels = []
        self._consecutive_plan_failures = 0
        self._consecutive_direct_moves = 0
        self._control_flow_watchdog_history = []
        self._pending_control_flow_failures = {}
        self._reset_stuck_window()
        self._reset_unproductive_target_loop()
        self._tracking_replan_pending = True
        if recovery.get("status") == "translation_interrupted_on_visual_tracking_loss":
            self._navigation_feedback = (
                "Visual tracking was lost during the previous forward movement. "
                "The previous path was cancelled. Re-evaluate the current images "
                "and choose a new action for the current subtask."
            )
        else:
            self._navigation_feedback = (
                "Visual tracking was interrupted and the previous action was stopped early. "
                "Re-evaluate the current images and choose a new action for the current subtask."
            )
        if recovery["reset"] and not preserve_map:
            self._navigation_feedback += (
                " The local map was rebuilt here; motion during tracking loss is unknown."
            )
        if not recovery["tracked"]:
            self._navigation_feedback += (
                " Tracking still needs visual features. Turn to reveal a textured view "
                "before requesting forward movement."
            )
        logging.warning(
            "Tracking recovery: %s at frame %s; requesting a new VLM decision",
            recovery["status"],
            recovery["frame_index"],
        )

    def _estimated_geometry_forward_limit(self, requested_limit: float) -> float:
        """Bound open-loop translation while SLAM closes the position loop.

        Monocular metric depth can retain a stable relative pose while its
        absolute scale differs from the actuator's metre convention.  Sending
        the whole estimated waypoint distance as one simulator/robot command
        can therefore overshoot the waypoint and cause repeated 180-degree
        corrections.  Small commands let the ordinary path follower observe a
        fresh SLAM pose before deciding whether more translation is needed.
        No commanded-motion odometry is fed into the SLAM estimator.
        """

        limit = max(0.0, float(requested_limit))
        if getattr(self, "_geometry_backend", None) is None:
            return limit
        return min(limit, float(getattr(self, "_slam_control_step_m", 0.25)))

    def _capture_panels(
        self,
        *,
        require_depth: bool = True,
        initial_view: bool = False,
    ) -> List[Dict[str, Any]]:
        """Capture left|front|right panels matching the training stitched view.

        Path context frames are visual history only and can skip depth processing.
        The current VLM decision frame keeps the default depth-enabled path for
        target projection, grounding, and occlusion checks.
        """
        front = self._front_panel(require_depth=require_depth)
        panels = [front]
        try:
            if initial_view:
                pano = self.sim_wrapper.get_panorama_observations(initial_view=True)
            else:
                pano = self.sim_wrapper.get_panorama_observations()
            left = self._side_panel(
                "left",
                pano.get("panorama_left"),
                front,
                require_depth=require_depth,
            )
            right = self._side_panel(
                "right",
                pano.get("panorama_right"),
                front,
                require_depth=require_depth,
            )
            if left is not None and right is not None:
                panels = [left, front, right]
            else:
                raise RuntimeError("missing panorama side observation")
        except Exception:
            logging.warning("panorama capture failed; falling back to front view", exc_info=True)
            panels = [front]

        x_start = 0
        for panel in panels:
            rgb = np.asarray(panel["rgb"])
            height, width = rgb.shape[:2]
            panel["height"] = int(height)
            panel["width"] = int(width)
            panel["x_start"] = int(x_start)
            panel["x_end"] = int(x_start + width)
            x_start += width
        return panels

    def _front_panel(self, *, require_depth: bool = True) -> Dict[str, Any]:
        rgb = np.asarray(self.curr_obs["color_sensor"])[:, :, :3].copy()
        depth = self.curr_obs.get("depth_sensor") if require_depth else None
        if depth is not None:
            depth = np.asarray(depth)
            if depth.ndim == 3:
                depth = depth[:, :, 0]
            depth = depth.copy()
        return {
            "view_name": "front",
            "rgb": rgb,
            "depth": depth,
            "position": np.asarray(self.mapper.current_position, dtype=np.float32).copy(),
            "rotation": self._as_rotation_matrix(self.mapper.current_rotation),
            "camera_intrinsic": np.asarray(self.mapper.camera_intrinsic, dtype=np.float32),
        }

    def _side_panel(
        self,
        view_name: str,
        view_obs: Optional[Dict[str, Any]],
        front_panel: Dict[str, Any],
        *,
        require_depth: bool = True,
    ) -> Optional[Dict[str, Any]]:
        if not isinstance(view_obs, dict) or "color_sensor" not in view_obs:
            return None
        rgb = np.asarray(view_obs["color_sensor"])[:, :, :3].copy()
        depth = None
        if self._geometry_backend is None and require_depth:
            depth = view_obs.get("depth_sensor")
            if depth is not None:
                depth = np.asarray(depth)
                if depth.ndim == 3:
                    depth = depth[:, :, 0]
                depth = depth.copy()
        # Side views are resized to a square matching the front panel height,
        # exactly as the training dataset stitches them.
        front_height = int(np.asarray(front_panel["rgb"]).shape[0])
        if rgb.shape[0] != front_height or rgb.shape[1] != front_height:
            rgb = cv2.resize(rgb, (front_height, front_height), interpolation=cv2.INTER_AREA)
            if depth is not None:
                depth = cv2.resize(
                    depth, (front_height, front_height), interpolation=cv2.INTER_NEAREST
                )
        pose_observation = view_obs
        calibration = view_obs.get("panorama_calibration")
        if calibration is None:
            intrinsic = self._side_camera_intrinsic(view_name, rgb.shape[1], rgb.shape[0])
            side_yaw_rad = np.deg2rad(
                float(getattr(self.sim_wrapper, "panorama_yaw_step_deg", 90.0))
            )
            if view_name == "right":
                side_yaw_rad = -side_yaw_rad
        else:
            side_yaw_rad, fov = calibration
            intrinsic = self.sim_wrapper.camera_intrinsic_for_hfov(rgb.shape[1], rgb.shape[0], fov)
        if self._geometry_backend is not None:
            pose_observation = {
                "agent_state": self._geometry_backend.state_for_view(
                    view_name, yaw_offset_rad=side_yaw_rad
                )
            }
            if require_depth and getattr(self, "_auxiliary_depth_enabled", True):
                adapt_auxiliary = getattr(self._geometry_backend, "adapt_auxiliary_view", None)
                if callable(adapt_auxiliary):
                    # RGB-D providers consume the side sensor's aligned true
                    # depth without inserting a fake temporal SLAM frame.
                    pose_observation = adapt_auxiliary(
                        view_name,
                        view_obs,
                        rgb,
                        intrinsic,
                        yaw_offset_rad=side_yaw_rad,
                    )
                    depth = np.asarray(pose_observation["depth_sensor"], dtype=np.float32)
                else:
                    # Monocular providers estimate depth in the exact resized
                    # panel coordinates used for grounding/projection.
                    calibrated_estimate = getattr(
                        self._geometry_backend, "estimate_depth_for_view", None
                    )
                    depth = (
                        calibrated_estimate(rgb, intrinsic)
                        if callable(calibrated_estimate)
                        else self._geometry_backend.estimate_depth(rgb)
                    )
                    self._geometry_backend.register_auxiliary_view(
                        view_name,
                        rgb,
                        depth,
                        intrinsic,
                        yaw_offset_rad=side_yaw_rad,
                    )
                self._cache_visual_map_view(
                    view_name,
                    rgb,
                    depth,
                    intrinsic,
                    pose_observation["agent_state"],
                )
        position, rotation = self._panorama_pose(pose_observation)
        panel = {
            "view_name": view_name,
            "rgb": rgb[:, :, :3].copy(),
            "depth": depth,
            "position": np.asarray(position, dtype=np.float32),
            "rotation": rotation,
            "camera_intrinsic": np.asarray(intrinsic, dtype=np.float32),
        }
        if calibration is not None:
            panel["panorama_calibration"] = calibration
        return panel

    def _panorama_pose(self, view_obs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """Convert a panorama observation pose into the mapper coordinate frame."""
        state = view_obs.get("agent_state") if isinstance(view_obs, dict) else None
        default_rotation = self._as_rotation_matrix(self.mapper.current_rotation)
        if state is None:
            return np.asarray(self.mapper.current_position, dtype=np.float32), default_rotation
        position = self.mapper.translation_func(state.position) - self.mapper.initial_position
        sensor_states = getattr(state, "sensor_states", {}) or {}
        sensor_state = (
            sensor_states.get("color_sensor") if isinstance(sensor_states, dict) else None
        )
        rotation_obj = getattr(sensor_state, "rotation", None) if sensor_state is not None else None
        if rotation_obj is None:
            rotation_obj = getattr(state, "rotation", None)
        if rotation_obj is None:
            return np.asarray(position, dtype=np.float32), default_rotation
        rotation = self.mapper.rotation_func(rotation_obj)
        return np.asarray(position, dtype=np.float32), self._as_rotation_matrix(rotation)

    def _side_camera_intrinsic(self, view_name: str, width: int, height: int) -> np.ndarray:
        try:
            intrinsic = self.sim_wrapper.get_panorama_camera_intrinsic(f"panorama_{view_name}")
            intrinsic = np.asarray(intrinsic, dtype=np.float32)
            if int(round(float(intrinsic[0, 2]) * 2)) == int(width) and int(
                round(float(intrinsic[1, 2]) * 2)
            ) == int(height):
                return intrinsic
        except Exception:
            pass
        fov = float(getattr(self.sim_wrapper, "panorama_side_fov", 60.0))
        if hasattr(self.sim_wrapper, "camera_intrinsic_for_hfov"):
            return np.asarray(
                self.sim_wrapper.camera_intrinsic_for_hfov(width, height, fov), dtype=np.float32
            )
        safe_hfov = min(fov, 179.0)
        f = (float(width) / 2.0) / np.tan(np.deg2rad(safe_hfov / 2.0))
        return np.array(
            [[f, 0, float(width) / 2.0], [0, f, float(height) / 2.0], [0, 0, 1]],
            dtype=np.float32,
        )

    @staticmethod
    def _as_rotation_matrix(rotation_obj: Any) -> np.ndarray:
        if hasattr(rotation_obj, "as_rotation_matrix"):
            rotation = np.asarray(rotation_obj.as_rotation_matrix(), dtype=np.float32)
        else:
            rotation = np.asarray(rotation_obj, dtype=np.float32)
        if rotation.shape == (4, 4):
            rotation = rotation[:3, :3]
        return rotation

    @staticmethod
    def _stitch_panels(panels: Sequence[Dict[str, Any]]) -> np.ndarray:
        rgbs = [np.asarray(p["rgb"])[:, :, :3] for p in panels]
        if len(rgbs) == 1:
            return rgbs[0].copy()
        return np.concatenate(rgbs, axis=1)

    def _frame_from_panels(
        self, panels: Sequence[Dict[str, Any]], step: Optional[int]
    ) -> Dict[str, Any]:
        return {
            "step_index": int(step) if step is not None else None,
            "agent_position": np.asarray(self.mapper.current_position, dtype=np.float32).copy(),
            "agent_rotation": self._as_rotation_matrix(self.mapper.current_rotation).copy(),
            "panels": self._copy_panels_for_frame(panels),
        }

    def _copy_panels_for_frame(self, panels: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        copied: List[Dict[str, Any]] = []
        for panel in panels:
            depth = panel.get("depth")
            if depth is not None:
                depth = np.asarray(depth).copy()
            copied.append(
                {
                    "view_name": str(panel.get("view_name", "")),
                    "rgb": np.asarray(panel["rgb"])[:, :, :3].copy(),
                    "depth": depth,
                    "position": np.asarray(
                        panel.get("position", self.mapper.current_position), dtype=np.float32
                    ).copy(),
                    "rotation": self._as_rotation_matrix(
                        panel.get("rotation", self.mapper.current_rotation)
                    ).copy(),
                    "camera_intrinsic": np.asarray(
                        panel.get("camera_intrinsic", self.mapper.camera_intrinsic),
                        dtype=np.float32,
                    ).copy(),
                    "width": int(panel.get("width", np.asarray(panel["rgb"]).shape[1])),
                    "height": int(panel.get("height", np.asarray(panel["rgb"]).shape[0])),
                    "x_start": int(panel.get("x_start", 0)),
                    "x_end": int(panel.get("x_end", np.asarray(panel["rgb"]).shape[1])),
                }
            )
        return copied

    def _path_context_view_is_near(self, frame: Dict[str, Any]) -> bool:
        distance = np.linalg.norm(frame["agent_position"] - self.mapper.current_position)
        rotation = self._as_rotation_matrix(self.mapper.current_rotation)
        rotation_trace = float(np.sum(frame["agent_rotation"] * rotation))
        return bool(distance < 0.12 and rotation_trace > 1.0 + 2.0 * math.cos(math.radians(15.0)))

    def _append_path_context_frame(self, step: Optional[int]) -> None:
        if self.max_path_context_images <= 0 or self.curr_obs is None:
            return
        if (
            getattr(self, "_distinct_path_context_enabled", False)
            and self._geometry_backend.current_frame_tracked
            and self._path_context_frames
            and self._path_context_view_is_near(self._path_context_frames[-1])
        ):
            return
        try:
            panels = self._capture_panels(require_depth=False)
            frame = self._frame_from_panels(panels, step)
        except Exception:
            logging.exception("failed to capture Qwen35 path-context frame")
            return
        self._path_context_frames.append(frame)
        self._path_context_frames = self._path_context_frames[-self.max_path_context_images :]

    def _take_path_context_for_query(self, step: int, source: str) -> List[Dict[str, Any]]:
        """Keep the training-time single context slot on a same-step retry."""
        if self.max_path_context_images > 0:
            frames = self._path_context_frames[-self.max_path_context_images :]
        else:
            frames = []
        self._path_context_frames = []
        if (
            frames
            and getattr(self, "_distinct_path_context_enabled", False)
            and self._geometry_backend.current_frame_tracked
        ):
            # Keep the single trained context slot and prefer an earlier
            # viewpoint that adds evidence to the already present current view.
            frames = [
                frame for frame in frames if not self._path_context_view_is_near(frame)
            ] or frames
        # The training collator keeps only the middle path-context image.
        context = [frames[len(frames) // 2]] if frames else []
        if not getattr(self, "_preserve_reselect_path_context", False):
            return context
        previous = self._last_query_path_context
        if source == "vlm_reselect" and previous is not None and previous[0] == step:
            return list(previous[1])
        self._last_query_path_context = (step, context)
        return context

    def _history_path_point_from_frame(
        self,
        frame: Dict[str, Any],
        next_index: int,
        force_visible_current: bool = False,
    ) -> Optional[Dict[str, Any]]:
        try:
            agent_position = np.asarray(frame.get("agent_position"), dtype=np.float32).reshape(-1)
        except Exception:
            return None
        if agent_position.size < 3 or not np.all(np.isfinite(agent_position[:3])):
            return None
        point_3d = agent_position[:3].astype(np.float32).copy()
        point_3d[2] -= self._path_point_height_offset_m
        item = {
            "index": int(next_index),
            "point_3d_world": [float(x) for x in point_3d.tolist()],
            "agent_position_world": [float(x) for x in agent_position[:3].tolist()],
            "step_index": frame.get("step_index"),
        }
        if force_visible_current:
            item["force_visible_current"] = True
            item["is_current_position"] = True
        return item

    def _path_points_for_render(self, frame: Dict[str, Any]) -> List[Dict[str, Any]]:
        rendered = [dict(item) for item in self._vlm_path_points]
        current = self._history_path_point_from_frame(
            frame,
            next_index=len(rendered) + 1,
            force_visible_current=True,
        )
        if current is None:
            return rendered
        if rendered and self._path_points_are_close(rendered[-1], current):
            replacement = dict(rendered[-1])
            point_index = replacement.get("index")
            replacement.update(current)
            replacement["index"] = point_index
            rendered[-1] = replacement
            return rendered
        rendered.append(current)
        return rendered

    def _append_vlm_path_point(self, frame: Dict[str, Any]) -> None:
        point = self._history_path_point_from_frame(
            frame, next_index=len(self._vlm_path_points) + 1
        )
        if point is None:
            return
        if self._vlm_path_points and self._path_points_are_close(self._vlm_path_points[-1], point):
            return
        self._vlm_path_points.append(point)
        max_points = int(self.config.get("qwen35_nav_sft_max_path_points", 64))
        if max_points > 0:
            self._vlm_path_points = self._vlm_path_points[-max_points:]
            for idx, item in enumerate(self._vlm_path_points, start=1):
                item["index"] = idx

    @staticmethod
    def _path_points_are_close(
        a: Dict[str, Any], b: Dict[str, Any], threshold_m: float = 0.05
    ) -> bool:
        try:
            pa = np.asarray(a.get("point_3d_world", []), dtype=np.float32).reshape(-1)
            pb = np.asarray(b.get("point_3d_world", []), dtype=np.float32).reshape(-1)
        except Exception:
            return False
        if pa.size < 2 or pb.size < 2:
            return False
        return float(np.linalg.norm(pa[:2] - pb[:2])) < float(threshold_m)

    def _render_path_history_image(self, frame: Dict[str, Any]) -> PIL.Image.Image:
        panels = frame.get("panels") or []
        image = self._stitch_panels(panels)
        projected = self._project_history_path_points(frame, self._path_points_for_render(frame))
        self._draw_history_path_overlay(image, projected)
        self._last_rendered_wrong_event_ids = self._draw_wrong_memory_overlay(image, frame)
        return Image.fromarray(image, "RGB")

    def _render_query_history_images(
        self,
        context_frames: Sequence[Dict[str, Any]],
        current_frame: Dict[str, Any],
    ) -> Tuple[List[PIL.Image.Image], PIL.Image.Image, List[str]]:
        """Render one query and union wrong-memory IDs across every image."""

        query_wrong_event_ids: List[str] = []

        def remember() -> None:
            for value in self._last_rendered_wrong_event_ids:
                event_id = str(value)
                if event_id and event_id not in query_wrong_event_ids:
                    query_wrong_event_ids.append(event_id)

        context_images: List[PIL.Image.Image] = []
        for frame in context_frames:
            context_images.append(self._render_path_history_image(frame))
            remember()
        current_image = self._render_path_history_image(current_frame)
        remember()
        # One immutable history turn owns every image sent in the query.  Keep
        # the union so a context-only overlay expires with its memory.
        self._last_rendered_wrong_event_ids = list(query_wrong_event_ids)
        return context_images, current_image, query_wrong_event_ids

    def _draw_wrong_memory_overlay(
        self,
        image: np.ndarray,
        frame: Dict[str, Any],
    ) -> List[str]:
        """Draw a bold red X at each visible current-occurrence wrong terminal."""
        memories = self._visible_wrong_memories()
        if not memories:
            return []
        overlay = image.copy()
        drawn_event_ids: List[str] = []
        height, width = image.shape[:2]
        scale = max(0.6, height / 720.0)
        cross_width = max(6, int(round(9 * scale)))
        halo_width = cross_width + max(3, int(round(4 * scale)))
        for memory in memories:
            terminal_habitat = getattr(memory, "terminal_position", None)
            if terminal_habitat is None:
                suffix = tuple(getattr(memory, "visible_branch_suffix", ()))
                terminal_habitat = suffix[-1].habitat_position if suffix else None
            try:
                mapper_point = self._habitat_to_mapper_position(terminal_habitat)
                mapper_point[2] -= self._path_point_height_offset_m
                projection = self._project_world_to_stitched(
                    mapper_point,
                    frame,
                    check_occlusion=True,
                )
            except Exception:
                projection = None
            terminal = (
                tuple(int(value) for value in projection["pixel"][:2])
                if projection is not None
                else None
            )
            if terminal is not None:
                arm = max(14, int(round(20 * scale)))
                x, y = terminal
            else:
                x = y = -1
            if terminal is not None and 0 <= x < width and 0 <= y < height:
                cv2.line(
                    overlay,
                    (x - arm, y - arm),
                    (x + arm, y + arm),
                    (255, 255, 255),
                    halo_width,
                    lineType=cv2.LINE_AA,
                )
                cv2.line(
                    overlay,
                    (x - arm, y + arm),
                    (x + arm, y - arm),
                    (255, 255, 255),
                    halo_width,
                    lineType=cv2.LINE_AA,
                )
                cv2.line(
                    overlay,
                    (x - arm, y - arm),
                    (x + arm, y + arm),
                    (255, 0, 0),
                    cross_width,
                    lineType=cv2.LINE_AA,
                )
                cv2.line(
                    overlay,
                    (x - arm, y + arm),
                    (x + arm, y - arm),
                    (255, 0, 0),
                    cross_width,
                    lineType=cv2.LINE_AA,
                )
                drawn_event_ids.append(str(memory.event_id))
        if drawn_event_ids:
            cv2.addWeighted(overlay, 0.68, image, 0.32, 0.0, image)
        return drawn_event_ids

    def _project_history_path_points(
        self,
        frame: Dict[str, Any],
        path_points: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not path_points:
            return []
        width, height = self._stitched_image_size(frame)
        projected_points: List[Dict[str, Any]] = []
        for offset, raw_item in enumerate(path_points, start=1):
            point = raw_item.get("point_3d_world") if isinstance(raw_item, dict) else raw_item
            try:
                point_arr = np.asarray(point, dtype=np.float32).reshape(-1)
            except Exception:
                continue
            if point_arr.size < 3 or not np.all(np.isfinite(point_arr[:3])):
                continue
            item = {
                "index": int(raw_item.get("index", offset))
                if isinstance(raw_item, dict)
                else int(offset),
                "visible": False,
                "pixel": None,
                "point_2d": None,
                "source_view": None,
            }
            projected = self._project_world_to_stitched(point_arr[:3], frame)
            if projected is not None:
                x, y = projected["pixel"]
                item.update(
                    {
                        "visible": True,
                        "pixel": [int(x), int(y)],
                        "point_2d": self._pixel_to_norm(x, y, width, height),
                        "source_view": projected.get("view_name"),
                    }
                )
            elif isinstance(raw_item, dict) and bool(raw_item.get("force_visible_current")):
                fallback = self._current_history_path_pixel(frame)
                if fallback is not None:
                    x, y = fallback["pixel"]
                    item.update(
                        {
                            "visible": True,
                            "pixel": [int(x), int(y)],
                            "point_2d": self._pixel_to_norm(x, y, width, height),
                            "source_view": fallback.get("view_name"),
                        }
                    )
            projected_points.append(item)
        return projected_points

    @staticmethod
    def _stitched_image_size(frame: Dict[str, Any]) -> Tuple[int, int]:
        panels = frame.get("panels") or []
        width = max((int(p.get("x_end", 0)) for p in panels), default=0)
        height = max(
            (int(p.get("height", np.asarray(p["rgb"]).shape[0])) for p in panels), default=0
        )
        return int(width), int(height)

    @staticmethod
    def _pixel_to_norm(x: float, y: float, width: int, height: int) -> List[int]:
        nx = float(np.clip(x, 0, max(width - 1, 1))) / max(width - 1, 1) * 1000.0
        ny = float(np.clip(y, 0, max(height - 1, 1))) / max(height - 1, 1) * 1000.0
        return [int(round(nx)), int(round(ny))]

    def _project_world_to_stitched(
        self,
        point_3d: np.ndarray,
        frame: Dict[str, Any],
        check_occlusion: bool = True,
    ) -> Optional[Dict[str, Any]]:
        for panel in self._projection_panels_by_priority(frame):
            projected = self._project_world_to_panel(
                point_3d,
                panel,
                check_occlusion=check_occlusion,
            )
            if projected is None:
                continue
            x, y, _ = projected
            return {
                "pixel": [int(x) + int(panel.get("x_start", 0)), int(y)],
                "local_pixel": [int(x), int(y)],
                "view_name": str(panel.get("view_name", "front")),
            }
        return None

    @staticmethod
    def _projection_panels_by_priority(frame: Dict[str, Any]) -> List[Dict[str, Any]]:
        priority = {
            "front": 0,
            "panorama_front": 0,
            "left": 1,
            "panorama_left": 1,
            "right": 2,
            "panorama_right": 2,
        }
        panels = [p for p in (frame.get("panels") or []) if isinstance(p, dict)]
        return sorted(
            panels,
            key=lambda p: (priority.get(str(p.get("view_name", "")), 99), int(p.get("x_start", 0))),
        )

    def _project_world_to_panel(
        self,
        point_3d: np.ndarray,
        panel: Dict[str, Any],
        check_occlusion: bool = True,
    ) -> Optional[Tuple[int, int, float]]:
        rgb = np.asarray(panel["rgb"])
        height, width = rgb.shape[:2]
        position = np.asarray(panel["position"], dtype=np.float32).reshape(3)
        rotation = self._as_rotation_matrix(panel["rotation"])
        intrinsic = np.asarray(panel["camera_intrinsic"], dtype=np.float32)
        relative = np.asarray(point_3d, dtype=np.float32).reshape(3) - position
        local = relative @ rotation
        camera_z = float(-local[2])
        if not np.isfinite(camera_z) or camera_z <= 0.1:
            return None
        fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
        cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
        x = int(round(float(local[0]) * fx / camera_z + cx))
        y = int(round(float(-local[1]) * fy / camera_z + cy))
        if not (0 <= x < width and 0 <= y < height):
            return None
        depth = panel.get("depth")
        if (
            check_occlusion
            and depth is not None
            and self._is_projected_point_occluded(depth, rgb.shape, x, y, camera_z)
        ):
            return None
        return x, y, camera_z

    @staticmethod
    def _is_projected_point_occluded(
        depth_img: np.ndarray,
        image_shape: Sequence[int],
        x: int,
        y: int,
        expected_depth: float,
    ) -> bool:
        depth_img = np.asarray(depth_img)
        if depth_img.ndim == 3:
            depth_img = depth_img[:, :, 0]
        height, width = image_shape[:2]
        depth_h, depth_w = depth_img.shape[:2]
        dx = int(np.clip(round(x * depth_w / float(width)), 0, depth_w - 1))
        dy = int(np.clip(round(y * depth_h / float(height)), 0, depth_h - 1))
        radius = 4
        y1 = int(np.clip(dy - radius, 0, depth_h - 1))
        y2 = int(np.clip(dy + radius, 0, depth_h - 1))
        x1 = int(np.clip(dx - radius, 0, depth_w - 1))
        x2 = int(np.clip(dx + radius, 0, depth_w - 1))
        patch = depth_img[y1 : y2 + 1, x1 : x2 + 1]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if valid.size == 0:
            return True
        foreground_depth = float(np.percentile(valid.astype(float), 25))
        foreground_tolerance = max(0.18, 0.04 * foreground_depth)
        return float(expected_depth) > foreground_depth + foreground_tolerance

    @staticmethod
    def _current_history_path_pixel(frame: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        panels = frame.get("panels") or []
        front = [
            p
            for p in panels
            if str(p.get("view_name", "")).strip().lower() in {"front", "panorama_front"}
        ]
        panel = front[0] if front else (panels[0] if panels else None)
        if panel is None:
            return None
        try:
            panel_width = int(panel.get("width", np.asarray(panel["rgb"]).shape[1]))
            panel_height = int(panel.get("height", np.asarray(panel["rgb"]).shape[0]))
            x = int(panel.get("x_start", 0)) + panel_width // 2
            y = panel_height - max(18, int(round(panel_height * 0.04)))
        except Exception:
            return None
        return {"pixel": [int(x), int(y)], "view_name": str(panel.get("view_name", "front"))}

    @staticmethod
    def _draw_history_path_overlay(
        image: np.ndarray, projected_points: Sequence[Dict[str, Any]]
    ) -> None:
        visible_points = [
            p
            for p in projected_points or []
            if isinstance(p, dict)
            and p.get("visible")
            and isinstance(p.get("pixel"), (list, tuple))
            and len(p.get("pixel")) >= 2
        ]
        if not visible_points:
            return
        visible_points.sort(key=lambda p: int(p.get("index", 0)))
        visible_by_index = {int(p.get("index", 0)): p for p in visible_points}
        height, width = image.shape[:2]
        scale = max(0.6, height / 720.0)
        arrow_color = (255, 220, 0)
        arrow_halo = (0, 0, 0)
        circle_fill = (255, 230, 40)
        circle_border = (255, 255, 255)
        text_color = (0, 0, 0)
        thickness = max(2, int(round(3 * scale)))

        for idx in sorted(visible_by_index):
            prev = visible_by_index.get(idx - 1)
            cur = visible_by_index[idx]
            if prev is None or str(prev.get("source_view") or "") != str(
                cur.get("source_view") or ""
            ):
                continue
            x1, y1 = [int(round(float(v))) for v in prev["pixel"][:2]]
            x2, y2 = [int(round(float(v))) for v in cur["pixel"][:2]]
            if not (0 <= x1 < width and 0 <= x2 < width and 0 <= y1 < height and 0 <= y2 < height):
                continue
            cv2.line(image, (x1, y1), (x2, y2), arrow_halo, thickness + 2, lineType=cv2.LINE_AA)
            cv2.line(image, (x1, y1), (x2, y2), arrow_color, thickness, lineType=cv2.LINE_AA)
            dx = float(x2 - x1)
            dy = float(y2 - y1)
            length = float(np.hypot(dx, dy))
            if length < 8.0:
                continue
            unit_x = dx / length
            unit_y = dy / length
            mid_x = (float(x1) + float(x2)) * 0.5
            mid_y = (float(y1) + float(y2)) * 0.5
            arrow_len = min(max(16.0 * scale, length * 0.12), 26.0 * scale)
            start = (
                int(round(mid_x - unit_x * arrow_len * 0.5)),
                int(round(mid_y - unit_y * arrow_len * 0.5)),
            )
            end = (
                int(round(mid_x + unit_x * arrow_len * 0.5)),
                int(round(mid_y + unit_y * arrow_len * 0.5)),
            )
            cv2.arrowedLine(
                image, start, end, arrow_halo, thickness + 2, line_type=cv2.LINE_AA, tipLength=0.42
            )
            cv2.arrowedLine(
                image, start, end, arrow_color, thickness, line_type=cv2.LINE_AA, tipLength=0.42
            )

        radius = max(9, int(round(12 * scale)))
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.45, 0.58 * scale)
        font_thickness = max(1, int(round(2 * scale)))
        for point in visible_points:
            x, y = [int(round(float(v))) for v in point["pixel"][:2]]
            label = str(int(point.get("index", 0)))
            overlay = image.copy()
            cv2.circle(overlay, (x, y), radius, circle_fill, -1, lineType=cv2.LINE_AA)
            cv2.circle(
                overlay,
                (x, y),
                radius + 2,
                circle_border,
                max(2, int(2 * scale)),
                lineType=cv2.LINE_AA,
            )
            cv2.addWeighted(overlay, 0.78, image, 0.22, 0, image)
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, font_thickness)
            cv2.putText(
                image,
                label,
                (int(x - tw / 2), int(y + th / 2)),
                font,
                font_scale,
                text_color,
                font_thickness,
                cv2.LINE_AA,
            )

    @property
    def last_step_was_backtrack(self) -> bool:
        """Whether the most recently executed simulator action was backtracking."""

        return bool(self._last_step_was_backtrack)

    def _resolve_stitched_point(
        self, point_2d: Any
    ) -> Optional[Tuple[Dict[str, Any], float, float]]:
        """Map a normalized [0,1000] stitched coordinate to (panel, local_x, local_y)."""
        if not isinstance(point_2d, (list, tuple)) or len(point_2d) != 2:
            return None
        panels = self._current_panels
        if not panels:
            return None
        try:
            nx = float(point_2d[0])
            ny = float(point_2d[1])
        except (TypeError, ValueError):
            return None
        total_w, total_h = self._stitched_size
        if total_w <= 0 or total_h <= 0:
            return None
        gx = nx / 1000.0 * float(total_w)
        gy = ny / 1000.0 * float(total_h)
        for idx, panel in enumerate(panels):
            x_end = int(panel["x_end"])
            if gx < x_end or idx == len(panels) - 1:
                width = int(panel["width"])
                height = int(panel["height"])
                local_x = gx - int(panel["x_start"])
                local_y = gy / float(total_h) * float(height)
                local_x = float(np.clip(local_x, 0, max(width - 1, 0)))
                local_y = float(np.clip(local_y, 0, max(height - 1, 0)))
                return panel, local_x, local_y
        return None
