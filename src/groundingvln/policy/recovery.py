from __future__ import annotations

import json
import logging
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import open3d as o3d
import PIL.Image

from groundingvln.habitatsim.simulator import PolarAction

from .rules import _TERMINAL_LOCATIVE_RE


class RecoveryMixin:
    """Track subtask progress, failure handling, and bounded backtracking."""

    def _bind_runtime_decomposition(self) -> None:
        if not self._runtime_extensions_enabled or self._runtime_recovery is not None:
            return
        from groundingvln.execution.recovery.runtime_state import RuntimeRecoveryState

        decomposition = self.instruction_decomposition
        subtasks = decomposition.get("subtasks") if isinstance(decomposition, dict) else None
        if not isinstance(subtasks, list) or not subtasks:
            # A decomposition failure must not make the runtime state unusable.
            # The single pseudo occurrence can only backtrack to episode start.
            subtasks = [{"subtask": self.instruction}]
        self._runtime_recovery = RuntimeRecoveryState(
            subtasks,
            self._runtime_episode_start_pose,
            match_threshold=0.72,
            advance_margin=0.08,
            checkpoint_arrival_m=self._backtrack_arrival_m,
            checkpoint_yaw_deg=self._backtrack_yaw_deg,
            wrong_memory_radius_m=self._wrong_memory_radius_m,
            wrong_memory_escape_margin_m=0.20,
            stall_window_decisions=self._stall_backtrack_window_decisions,
            stall_max_displacement_m=self._stall_backtrack_max_displacement_m,
        )
        self._reset_subtask_timeout_watchdog()

    def _current_runtime_pose(self, trace_index: Optional[int] = None):
        from groundingvln.execution.recovery.runtime_state import PoseSnapshot

        state = self.curr_obs.get("agent_state") if isinstance(self.curr_obs, dict) else None
        if state is None:
            if self._geometry_backend is not None:
                raise RuntimeError("SLAM agent state is unavailable")
            state = self.sim_wrapper.sim.get_agent(0).get_state()
        habitat_position = np.asarray(state.position, dtype=np.float32).reshape(3)
        mapper_position = np.asarray(self.mapper.current_position, dtype=np.float32).reshape(3)
        return PoseSnapshot(
            habitat_position=tuple(float(value) for value in habitat_position),
            mapper_position=tuple(float(value) for value in mapper_position),
            yaw=self._habitat_yaw(getattr(state, "rotation", None)),
            trace_index=(
                int(self._runtime_env_step_id) if trace_index is None else int(trace_index)
            ),
            navmesh_island=self._navmesh_island(habitat_position),
        )

    @staticmethod
    def _habitat_yaw(rotation: Any) -> float:
        if rotation is None:
            return 0.0
        if (
            os.environ.get("GROUNDINGVLN_RUNTIME_HEADING_SOURCE", "projected_forward")
            .strip()
            .lower()
            != "legacy_axis_angle"
        ):
            try:
                import quaternion

                matrix = quaternion.as_rotation_matrix(rotation)
                # Heading follows the horizontal forward vector. The total
                # axis-angle magnitude also contains pitch and roll.
                if np.hypot(matrix[0, 2], matrix[2, 2]) > 1e-8:
                    yaw = float(np.arctan2(matrix[0, 2], matrix[2, 2]))
                    return float((yaw + np.pi) % (2 * np.pi) - np.pi)
            except (TypeError, ValueError, ZeroDivisionError, ImportError):
                pass
        try:
            from habitat_sim.utils.common import quat_to_angle_axis

            angle, axis = quat_to_angle_axis(rotation)
            angle = float(angle)
            axis = np.asarray(axis, dtype=np.float32).reshape(-1)
            if axis.size >= 2 and float(axis[1]) < 0.0:
                angle = 2.0 * np.pi - angle
            return float((angle + np.pi) % (2.0 * np.pi) - np.pi)
        except Exception:
            return 0.0

    def _navmesh_island(self, position: Sequence[float]) -> Optional[int]:
        # SLAM positions live in an episode-local frame and must never be sent
        # to Habitat's global navmesh.  Runtime trace backtracking remains
        # available because it operates entirely in the same local frame.
        if self._geometry_backend is not None:
            return None
        try:
            getter = getattr(self.sim_wrapper.sim.pathfinder, "get_island", None)
            if not callable(getter):
                return None
            return int(getter(np.asarray(position, dtype=np.float32)))
        except Exception:
            return None

    def _habitat_to_mapper_position(self, position: Sequence[float]) -> np.ndarray:
        transformed = self.mapper.translation_func(np.asarray(position, dtype=np.float32))
        return np.asarray(transformed - self.mapper.initial_position, dtype=np.float32)

    def _mapper_to_habitat_position(self, position: Sequence[float]) -> np.ndarray:
        transformed = np.asarray(position, dtype=np.float32).reshape(3) + np.asarray(
            self.mapper.initial_position, dtype=np.float32
        ).reshape(3)
        return np.asarray(
            [transformed[0], transformed[2], transformed[1]],
            dtype=np.float32,
        )

    def _mapper_floor_to_habitat_navmesh(
        self,
        position: Sequence[float],
    ) -> np.ndarray:
        """Convert a mapper floor point to Habitat's agent/navmesh frame."""

        mapper_position = np.asarray(position, dtype=np.float32).reshape(3).copy()
        mapper_position[2] -= float(self.mapper.initial_floor_height)
        return self._mapper_to_habitat_position(mapper_position)

    def _habitat_navmesh_to_mapper_floor(
        self,
        position: Sequence[float],
    ) -> np.ndarray:
        """Convert a Habitat navmesh point to the mapper's floor-point frame."""

        mapper_position = self._habitat_to_mapper_position(position)
        mapper_position = np.asarray(mapper_position, dtype=np.float32).reshape(3)
        mapper_position[2] += float(self.mapper.initial_floor_height)
        return mapper_position

    def _clear_habitat_spf_goal(self, reason: str) -> None:
        planner = getattr(self, "_habitat_spf_planner", None)
        clear_goal = getattr(planner, "clear_goal", None)
        if callable(clear_goal):
            clear_goal(str(reason))

    def _plan_with_habitat_spf(
        self,
        target_world: Sequence[float],
    ) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        planner = getattr(self, "_habitat_spf_planner", None)
        if planner is None:
            return [], {
                "backend": "habitat_spf",
                "success": False,
                "reason": "backend_not_initialized",
            }
        goal_habitat = self._mapper_floor_to_habitat_navmesh(target_world)
        habitat_path, audit = planner.plan_path(goal_habitat)
        mapper_path = [self._habitat_navmesh_to_mapper_floor(point) for point in habitat_path]
        audit = dict(audit)
        audit["requested_target_mapper_floor"] = [
            float(value) for value in np.asarray(target_world, dtype=np.float32).reshape(3)
        ]
        audit["requested_goal_habitat"] = [float(value) for value in goal_habitat]
        audit["mapper_path_point_count"] = len(mapper_path)
        return mapper_path, audit

    def _activate_habitat_spf_goal(
        self,
        target_world: Sequence[float],
    ) -> Dict[str, Any]:
        planner = getattr(self, "_habitat_spf_planner", None)
        if planner is None:
            return {
                "backend": "habitat_spf",
                "success": False,
                "reason": "backend_not_initialized",
            }
        goal_habitat = self._mapper_floor_to_habitat_navmesh(target_world)
        audit = dict(planner.activate_goal(goal_habitat))
        audit["executed_target_mapper_floor"] = [
            float(value) for value in np.asarray(target_world, dtype=np.float32).reshape(3)
        ]
        audit["requested_goal_habitat"] = [float(value) for value in goal_habitat]
        return audit

    def get_path_planner_summary(self) -> Dict[str, Any]:
        """Return planner provenance for per-episode result auditing."""

        planner = getattr(self, "_habitat_spf_planner", None)
        summary = (
            planner.summary()
            if planner is not None
            else {
                "audit_version": 1,
                "backend": "mapper",
                "oracle_navmesh": False,
                "planner_chain": [
                    "naive_straight",
                    "astar",
                    "astar_dense_retry",
                    "astar_dense_clearance_retry",
                ],
            }
        )
        bounds = getattr(getattr(self, "mapper", None), "sensor_depth_range", None)
        if bounds is not None:
            summary["sensor_depth_range_m"] = [
                float(self.sim_wrapper.min_depth),
                float(self.sim_wrapper.max_depth),
            ]
            summary["mapper_depth_range_m"] = list(bounds)
        if getattr(self, "_keep_local_path_corners", False):
            summary["local_path_corners_retained"] = self._local_path_corners_retained
        if getattr(self, "_failed_path_edge_blocking", False):
            summary["failed_path_edge_radius_m"] = self._failed_path_edge_radius_m
        return summary

    def _stage_rollout_decision(
        self,
        record: Dict[str, Any],
        *,
        input_images: Sequence[PIL.Image.Image],
        panels: Sequence[Dict[str, Any]],
        history_turns: Sequence[Dict[str, Any]],
    ) -> None:
        decision_id = int(record["decision_id"])
        if self._runtime_recovery is not None:
            prediction = record.get("prediction_json")
            current_task = (
                prediction.get("current_task", "") if isinstance(prediction, dict) else ""
            )
            runtime_id = self._runtime_recovery.begin_decision(
                current_task,
                self._current_runtime_pose(),
                query_step=record.get("step"),
                source=str(record.get("source") or "vlm"),
            )
            if runtime_id != decision_id:
                raise RuntimeError(
                    f"runtime decision id drift: recorder={decision_id}, runtime={runtime_id}"
                )
            record["runtime_decision_id"] = runtime_id
            record["active_subtask_occurrence_before"] = self._active_subtask_occurrence_id()

    def _commit_runtime_decision(self, record: Dict[str, Any]) -> None:
        if record.get("decision_id") is None:
            return
        prediction = record.get("prediction_json")
        action = prediction.get("action") if isinstance(prediction, dict) else None
        action_type = (
            str(action.get("type", "")).strip().lower() if isinstance(action, dict) else ""
        )
        if not action_type:
            executed = record.get("executed_action")
            action_type = (
                str(executed.get("type", "null")) if isinstance(executed, dict) else "null"
            )

        if self._runtime_recovery is None:
            record["plan_id"] = (
                None if action_type == "stop" else f"plan_{int(record['decision_id']):06d}"
            )
            return

        commit = self._runtime_recovery.commit_decision(
            int(record["runtime_decision_id"]),
            action_type,
        )
        record["plan_id"] = commit.plan_id
        match = commit.subtask_match
        subtask_snapshot = {
            "active_before": commit.occurrence_before,
            "matched": match.matched_index,
            "match_status": match.status,
            "match_reason": match.reason,
            "active_score": float(match.active_score),
            "next_score": float(match.next_score),
            "active_after": commit.occurrence_after,
            "checkpoint_created": (
                commit.checkpoint_created.to_dict()
                if commit.checkpoint_created is not None
                else None
            ),
        }
        record["subtask_snapshot"] = subtask_snapshot
        self._runtime_decision_audit.append(
            {
                "decision_id": int(record["decision_id"]),
                "step": record.get("step"),
                "source": record.get("source"),
                "action_type": action_type,
                "plan_id": commit.plan_id,
                "subtask_snapshot": subtask_snapshot,
            }
        )
        if commit.occurrence_before != commit.occurrence_after:
            self._reset_subtask_timeout_watchdog()

        if action_type not in {"backtrack", "stop", "null", "error"}:
            wrong_target = None
            target_world = record.get("target_world_position")
            if target_world is not None:
                try:
                    wrong_target = self._mapper_to_habitat_position(target_world)
                except Exception:
                    wrong_target = None
            self._last_committed_normal_plan = {
                "decision_id": int(record["decision_id"]),
                "trace_start_index": int(self._runtime_env_step_id),
                "wrong_target_position": (
                    None if wrong_target is None else tuple(float(value) for value in wrong_target)
                ),
            }

    def _active_subtask_occurrence_id(self) -> Optional[str]:
        state = self._runtime_recovery
        if state is None or state.active_occurrence_index is None:
            return None
        return f"subtask_{int(state.active_occurrence_index):04d}"

    def _active_subtask_text(self) -> Optional[str]:
        """Return the online canonical task text, never an offline/oracle label."""

        state = self._runtime_recovery
        if state is None or state.active_occurrence_index is None:
            return None
        index = int(state.active_occurrence_index)
        if index < 0 or index >= len(state.subtasks):
            return None
        value = str(state.subtasks[index]).strip()
        return value or None

    def _visible_wrong_memories(self) -> List[Any]:
        if self._runtime_recovery is None:
            return []
        return list(self._runtime_recovery.active_wrong_events)

    def _visible_wrong_event_ids(self) -> List[str]:
        return [str(event.event_id) for event in self._visible_wrong_memories()]

    def _checkpoint_is_navigable(self, checkpoint: Any) -> bool:
        if self._geometry_backend is not None:
            # A checkpoint came from an actually executed local SLAM trace.
            # Treat it as eligible without leaking the simulator's global pose
            # into the selector; the controller still detects execution stalls.
            return True
        try:
            return bool(
                self.sim_wrapper.sim.pathfinder.is_navigable(
                    np.asarray(checkpoint.pose.habitat_position, dtype=np.float32)
                )
            )
        except Exception:
            return False

    def _reset_subtask_timeout_watchdog(
        self,
        *,
        reset_trace_start: bool = True,
    ) -> None:
        state = self._runtime_recovery
        self._subtask_timeout_occurrence_index = (
            state.active_occurrence_index if state is not None else None
        )
        self._subtask_timeout_anchor_env_step = int(self._runtime_env_step_id)
        self._subtask_timeout_traveled_m = 0.0
        self._subtask_timeout_review_until_step = None
        if reset_trace_start:
            self._subtask_timeout_trace_start_env_step = int(self._runtime_env_step_id)

    def _subtask_timeout_status(self) -> Optional[Dict[str, Any]]:
        """Trigger when either step or traveled-distance budget is exceeded."""

        if not self.subtask_timeout_recovery or self._runtime_recovery is None:
            return None
        if self._backtrack_controller is not None:
            return None
        if getattr(self, "_tracking_replan_pending", False):
            # Give a restarted visual frame its required fresh VLM decision
            # before enforcing the preserved subtask budgets on the next step.
            return None
        active = self._runtime_recovery.active_occurrence_index
        if active is None:
            return None
        if active != self._subtask_timeout_occurrence_index:
            self._reset_subtask_timeout_watchdog()
            return None
        review_until = getattr(self, "_subtask_timeout_review_until_step", None)
        if review_until is not None and self._runtime_env_step_id < review_until:
            return None
        elapsed = max(
            0,
            int(self._runtime_env_step_id) - int(self._subtask_timeout_anchor_env_step),
        )
        traveled_m = float(self._subtask_timeout_traveled_m)
        exceeded = []
        if elapsed > self._subtask_timeout_steps:
            exceeded.append("steps")
        if traveled_m > self._subtask_timeout_distance_m:
            exceeded.append("distance")
        if not exceeded:
            return None
        return {
            "type": "subtask_timeout",
            "exceeded_limits": exceeded,
            "threshold_steps": int(self._subtask_timeout_steps),
            "elapsed_steps": int(elapsed),
            "threshold_distance_m": float(self._subtask_timeout_distance_m),
            "traveled_distance_m": traveled_m,
            "active_occurrence": int(active),
            "active_occurrence_id": self._active_subtask_occurrence_id(),
            "active_subtask": self._active_subtask_text(),
            "anchor_env_step": int(self._subtask_timeout_anchor_env_step),
            "trigger_env_step": int(self._runtime_env_step_id),
        }

    @staticmethod
    def _backtrack_checkpoint_scope(selection: Any) -> str:
        data = selection if isinstance(selection, dict) else {}
        active = data.get("active_occurrence")
        checkpoint = data.get("checkpoint")
        checkpoint_index = (
            checkpoint.get("occurrence_index") if isinstance(checkpoint, dict) else None
        )
        try:
            if int(checkpoint_index) == int(active):
                return "current"
        except (TypeError, ValueError):
            pass
        return "previous"

    @staticmethod
    def _backtrack_reason_clause(trigger: Any, *, automatic: bool) -> str:
        data = trigger if isinstance(trigger, dict) else {}
        nested = data.get("trigger") if isinstance(data.get("trigger"), dict) else {}
        trigger_type = str(data.get("type") or nested.get("type") or "").casefold()
        status = str(data.get("status") or nested.get("status") or "").casefold()
        reason = str(data.get("reason") or nested.get("reason") or "").casefold()
        combined = " ".join((trigger_type, status, reason))
        if "subtask_timeout" in combined:
            limits = data.get("exceeded_limits", nested.get("exceeded_limits", []))
            if "distance" in limits:
                traveled = float(
                    data.get("traveled_distance_m", nested.get("traveled_distance_m", 0.0))
                )
                if "steps" in limits:
                    elapsed = int(data.get("elapsed_steps", nested.get("elapsed_steps", 0)))
                    return (
                        f"I made no subtask progress for {elapsed} consecutive steps "
                        f"while traveling {traveled:.2f} meters"
                    )
                return f"I traveled {traveled:.2f} meters without advancing the subtask"
            threshold = data.get("threshold_steps", nested.get("threshold_steps", 60))
            try:
                elapsed = max(
                    1, int(data.get("elapsed_steps", nested.get("elapsed_steps", threshold)))
                )
            except (TypeError, ValueError):
                elapsed = 60
            return f"I made no subtask progress for {elapsed} consecutive steps"
        if "stall" in combined or "position_stall" in combined:
            return "my recent decisions made essentially no positional progress"
        if (
            "navigation_error" in combined
            or "control_flow_loop" in combined
            or "path_planning_failed" in combined
            or "path_exhausted_without_motion" in combined
        ):
            return "repeated navigation failures made no positional progress"
        if automatic:
            return "I made no progress for a long time"
        return "I determined that the recent route needed to be retraced"

    def _schedule_backtrack_last_step_rule(
        self,
        *,
        selection: Any,
        trigger: Any,
        automatic: bool,
        reason_clause: Optional[str] = None,
    ) -> Dict[str, Any]:
        scope = self._backtrack_checkpoint_scope(selection)
        reason = str(reason_clause or "").strip() or self._backtrack_reason_clause(
            trigger,
            automatic=automatic,
        )
        sentence = (
            f"Because {reason}, I automatically returned to the start of the {scope} subtask."
        )
        rule = {
            "last_step_sentence": sentence,
            "reason_clause": reason,
            "checkpoint_scope": scope,
            "automatic_trigger": bool(automatic),
        }
        self._pending_backtrack_last_step_rule = rule
        return dict(rule)

    def _record_automatic_subtask_backtrack(
        self,
        *,
        step: int,
        planning_status: Dict[str, Any],
        action: PolarAction,
        source: str = "auto_subtask_timeout",
    ) -> Dict[str, Any]:
        record = {
            "step": int(step),
            "source": str(source),
            "prediction_text": None,
            "prediction_json": None,
            "parse_error": None,
            "target_world_position": None,
            "planning_status": dict(planning_status),
            "executed_action": self._polar_action_to_dict(action),
        }
        self.vlm_responses.append(record)
        self.last_vlm_response = json.dumps(record, ensure_ascii=False)
        return record

    def _queue_error_backtrack(
        self,
        *,
        terminal_error_reason: str,
        error_details: Dict[str, Any],
    ) -> bool:
        """Convert a controlled terminal error into one pending backtrack.

        The runner checks ``self.error`` immediately after every environment
        step.  Queueing therefore clears the terminal flags now; the next
        ``step`` call starts the deterministic controller.  A bounded attempt
        count prevents an unreachable checkpoint from creating an infinite
        error/backtrack loop.
        """

        if not bool(getattr(self, "error_backtrack_recovery", False)):
            return False
        if getattr(self, "_runtime_recovery", None) is None:
            return False
        if getattr(self, "_pending_error_backtrack_trigger", None) is not None:
            return True
        attempts = int(getattr(self, "_error_backtrack_recovery_count", 0))
        maximum = int(getattr(self, "_max_error_backtrack_recoveries", 0))
        if attempts >= maximum:
            error_details["error_backtrack_recovery"] = {
                "status": "attempt_limit_exhausted",
                "attempted": attempts,
                "maximum": maximum,
            }
            return False

        attempt = attempts + 1
        trigger = {
            "type": "navigation_error",
            "terminal_error_reason": str(terminal_error_reason),
            "error_details": dict(error_details),
            "attempt": attempt,
            "maximum_attempts": maximum,
            "trigger_env_step": int(getattr(self, "_runtime_env_step_id", 0)),
        }
        self._error_backtrack_recovery_count = attempt
        self._pending_error_backtrack_trigger = trigger
        self.error = False
        self.error_reason = None
        self.error_details = None
        self.first_stop = False
        self.second_stop = False
        self.current_path = []
        self._clear_habitat_spf_goal("error_backtrack_queued")
        self._current_path_vertical_tracking = False
        self._need_restore_heading = False
        self._control_flow_watchdog_history = []
        self._pending_control_flow_failures = {}
        return True

    def _restore_terminal_error_after_backtrack(
        self,
        trigger: Dict[str, Any],
        *,
        recovery_reason: str,
        selection: Optional[Dict[str, Any]] = None,
        result: Optional[Dict[str, Any]] = None,
    ) -> None:
        details = dict(trigger.get("error_details") or {})
        details["error_backtrack_recovery"] = {
            "status": "failed",
            "reason": str(recovery_reason),
            "attempt": int(trigger.get("attempt") or 0),
            "maximum_attempts": int(trigger.get("maximum_attempts") or 0),
            "selection": selection,
            "result": result,
        }
        self.error = True
        self.error_reason = str(trigger.get("terminal_error_reason") or "navigation_error")
        self.error_details = details
        self.first_stop = True
        self.second_stop = True

    def _start_error_backtrack(self, step: int) -> Optional[PolarAction]:
        """Start a queued error recovery or restore the original terminal error."""

        trigger = getattr(self, "_pending_error_backtrack_trigger", None)
        if not isinstance(trigger, dict):
            return None
        self._pending_error_backtrack_trigger = None
        state = getattr(self, "_runtime_recovery", None)
        if state is None:
            self._restore_terminal_error_after_backtrack(
                trigger,
                recovery_reason="runtime_recovery_unavailable",
            )
            return PolarAction.null

        self.current_path = []
        self._clear_habitat_spf_goal("error_backtrack_started")
        self._current_path_vertical_tracking = False
        self._need_restore_heading = False
        self._recovering_from_stuck = False
        self._recovery_target_pose = None
        self._recovery_no_progress_steps = 0
        self._reset_stuck_window()
        self._active_owner_decision_id = None
        self._active_plan_id = None

        current_pose = self._current_runtime_pose()
        selection_obj = state.select_backtrack_checkpoint(
            current_pose,
            is_navigable=self._checkpoint_is_navigable,
        )
        selection = {
            "active_occurrence": state.active_occurrence_index,
            "checkpoint": selection_obj.checkpoint.to_dict(),
            "reason": selection_obj.reason,
            "should_execute": bool(selection_obj.should_execute),
            "position_error_m": float(selection_obj.position_error_m),
            "yaw_error_deg": float(selection_obj.yaw_error_deg),
        }
        if not selection_obj.should_execute:
            reason = str(selection_obj.reason or "no_earlier_checkpoint")
            result = {
                "status": "failed",
                "reason": reason,
                "primitive_count": 0,
                "primitive_budget": 0,
            }
            self._runtime_backtrack_audit.append(
                {
                    "decision_id": None,
                    "automatic": True,
                    "recovery_kind": "navigation_error",
                    "status": "failed",
                    "reason": reason,
                    "selection": selection,
                    "trigger": trigger,
                    "result": result,
                    "wrong_event_id": None,
                }
            )
            self._restore_terminal_error_after_backtrack(
                trigger,
                recovery_reason=reason,
                selection=selection,
                result=result,
            )
            planning_status = {
                "status": "auto_error_backtrack_failed",
                "reason": reason,
                "trigger": trigger,
                "selection": selection,
            }
            self._record_automatic_subtask_backtrack(
                step=step,
                planning_status=planning_status,
                action=PolarAction.null,
                source="auto_error_backtrack",
            )
            return PolarAction.null

        from groundingvln.execution.recovery.backtrack_controller import (
            BacktrackController,
        )

        trigger_trace_index = int(self._runtime_env_step_id)
        try:
            controller = BacktrackController(
                selection_obj.checkpoint,
                state.trace,
                trigger_trace_index=trigger_trace_index,
                **self._backtrack_fallback_options(automatic=True),
                trace_spacing_m=0.4,
                max_forward_m=0.5,
                waypoint_tolerance_m=0.25,
                arrival_m=self._backtrack_arrival_m,
                arrival_yaw_deg=self._backtrack_yaw_deg,
                blocked_move_limit=6,
                blocked_displacement_m=0.03,
                vertical_waypoint_tolerance_m=getattr(
                    self, "_visual_backtrack_vertical_tolerance_m", None
                ),
            )
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            self._runtime_backtrack_audit.append(
                {
                    "decision_id": None,
                    "automatic": True,
                    "recovery_kind": "navigation_error",
                    "status": "failed",
                    "reason": reason,
                    "selection": selection,
                    "trigger": trigger,
                    "result": None,
                    "wrong_event_id": None,
                }
            )
            self._restore_terminal_error_after_backtrack(
                trigger,
                recovery_reason=reason,
                selection=selection,
            )
            self._record_automatic_subtask_backtrack(
                step=step,
                planning_status={
                    "status": "auto_error_backtrack_failed",
                    "reason": reason,
                    "trigger": trigger,
                    "selection": selection,
                },
                action=PolarAction.null,
                source="auto_error_backtrack",
            )
            return PolarAction.null

        self._backtrack_controller = controller
        self._pending_step_is_backtrack_primitive = True
        self._backtrack_session = {
            "decision_id": None,
            "checkpoint": selection_obj.checkpoint,
            "trigger_trace_index": trigger_trace_index,
            "visible_suffix_start_trace_index": trigger_trace_index,
            "wrong_target_position": None,
            "selection": selection,
            "trigger": trigger,
            "automatic": True,
            "create_wrong_memory": False,
            "recovery_kind": "navigation_error",
            "action_source": "auto_error_backtrack",
        }
        planning_status = {
            "status": "auto_error_backtrack_started",
            "primitive_budget": int(controller.primitive_budget),
            "waypoint_count": len(controller.remaining_waypoints),
            "trigger": trigger,
            "selection": selection,
        }
        record = self._record_automatic_subtask_backtrack(
            step=step,
            planning_status=planning_status,
            action=PolarAction.null,
            source="auto_error_backtrack",
        )
        action = self._backtrack_action(step)
        record["executed_action"] = self._polar_action_to_dict(action)
        return action

    def _start_subtask_timeout_backtrack(self, step: int) -> Optional[PolarAction]:
        """Preempt ordinary navigation and return to the current task start."""

        trigger = self._subtask_timeout_status()
        if trigger is None:
            return None
        state = self._runtime_recovery
        assert state is not None
        active = state.active_occurrence_index
        checkpoint = state.checkpoint_for_occurrence(active) if active is not None else None
        if checkpoint is not None and self._defer_timeout_for_progressing_path(trigger, checkpoint):
            return None

        self.current_path = []
        self._clear_habitat_spf_goal("timeout_backtrack_started")
        self._current_path_vertical_tracking = False
        self._need_restore_heading = False
        self._control_flow_watchdog_history = []
        self._pending_control_flow_failures = {}
        self._recovering_from_stuck = False
        self._recovery_target_pose = None
        self._recovery_no_progress_steps = 0
        self._reset_stuck_window()
        self._active_owner_decision_id = None
        self._active_plan_id = None
        self._navigation_feedback = ""

        if checkpoint is not None and (
            self._review_progressing_terminal_timeout(trigger, checkpoint)
            or self._review_repeated_timeout(trigger, checkpoint)
        ):
            # Cancel the stale path and let this same control step reach the
            # ordinary VLM decision with the current observation.
            return None
        # Latch before starting the controller so a failed or no-op return
        # cannot restart at every control step.
        self._reset_subtask_timeout_watchdog(reset_trace_start=False)
        if checkpoint is None:
            planning_status = {
                "status": "auto_subtask_timeout_backtrack_failed",
                "reason": "current_subtask_checkpoint_missing",
                "trigger": trigger,
            }
            audit = {
                "decision_id": None,
                "automatic": True,
                "status": "failed",
                "reason": "current_subtask_checkpoint_missing",
                "selection": None,
                "trigger": trigger,
                "result": None,
                "wrong_event_id": None,
            }
            self._runtime_backtrack_audit.append(audit)
            self._navigation_feedback = (
                "The automatic return could not find the current subtask start. "
                "Re-evaluate the current view before moving."
            )
            self._record_automatic_subtask_backtrack(
                step=step,
                planning_status=planning_status,
                action=PolarAction.null,
            )
            return PolarAction.null

        current_pose = self._current_runtime_pose()
        position_error = float(
            np.linalg.norm(
                np.asarray(current_pose.habitat_position, dtype=np.float32)
                - np.asarray(checkpoint.pose.habitat_position, dtype=np.float32)
            )
        )
        yaw_error_deg = abs(
            math.degrees(
                self._normalize_angle(float(checkpoint.pose.yaw) - float(current_pose.yaw))
            )
        )
        selection = {
            "active_occurrence": active,
            "checkpoint": checkpoint.to_dict(),
            "reason": "current_subtask_start",
            "should_execute": bool(
                position_error > self._backtrack_arrival_m
                or yaw_error_deg > self._backtrack_yaw_deg
            ),
            "position_error_m": position_error,
            "yaw_error_deg": yaw_error_deg,
        }

        if not self._checkpoint_is_navigable(checkpoint):
            planning_status = {
                "status": "auto_subtask_timeout_backtrack_failed",
                "reason": "current_subtask_checkpoint_not_navigable",
                "trigger": trigger,
                "selection": selection,
            }
            self._runtime_backtrack_audit.append(
                {
                    "decision_id": None,
                    "automatic": True,
                    "status": "failed",
                    "reason": "current_subtask_checkpoint_not_navigable",
                    "selection": selection,
                    "trigger": trigger,
                    "result": None,
                    "wrong_event_id": None,
                }
            )
            self._navigation_feedback = (
                "The automatic return to the current subtask start could not be "
                "executed safely. Re-evaluate the current view before moving."
            )
            self._record_automatic_subtask_backtrack(
                step=step,
                planning_status=planning_status,
                action=PolarAction.null,
            )
            return PolarAction.null

        if not selection["should_execute"]:
            planning_status = {
                "status": "auto_subtask_timeout_backtrack_succeeded",
                "reason": "already_at_current_subtask_start",
                "trigger": trigger,
                "selection": selection,
            }
            self._runtime_backtrack_audit.append(
                {
                    "decision_id": None,
                    "automatic": True,
                    "status": "succeeded",
                    "reason": "already_at_current_subtask_start",
                    "selection": selection,
                    "trigger": trigger,
                    "result": {
                        "status": "succeeded",
                        "reason": "already_at_current_subtask_start",
                        "primitive_count": 0,
                        "primitive_budget": 0,
                        "used_geodesic_fallback": False,
                        "final_position_error_m": position_error,
                        "final_yaw_error_deg": yaw_error_deg,
                    },
                    "wrong_event_id": None,
                }
            )
            self._subtask_timeout_trace_start_env_step = int(self._runtime_env_step_id)
            self._schedule_backtrack_last_step_rule(
                selection=selection,
                trigger=trigger,
                automatic=True,
            )
            self._record_automatic_subtask_backtrack(
                step=step,
                planning_status=planning_status,
                action=PolarAction.null,
            )
            return PolarAction.null

        from groundingvln.execution.recovery.backtrack_controller import (
            BacktrackController,
        )

        trigger_trace_index = int(self._runtime_env_step_id)
        try:
            trace_start_index = int(self._subtask_timeout_trace_start_env_step)
            trace = state.trace
            trace_spacing_m = self._timeout_backtrack_trace_spacing(
                trace, trace_start_index, trigger_trace_index
            )
            controller = BacktrackController(
                checkpoint,
                trace,
                trigger_trace_index=trigger_trace_index,
                trace_start_index=trace_start_index,
                **self._backtrack_fallback_options(automatic=True),
                trace_spacing_m=trace_spacing_m,
                max_forward_m=0.5,
                waypoint_tolerance_m=0.25,
                arrival_m=self._backtrack_arrival_m,
                arrival_yaw_deg=self._backtrack_yaw_deg,
                blocked_move_limit=6,
                blocked_displacement_m=0.03,
                vertical_waypoint_tolerance_m=getattr(
                    self, "_visual_backtrack_vertical_tolerance_m", None
                ),
            )
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            planning_status = {
                "status": "auto_subtask_timeout_backtrack_failed",
                "reason": reason,
                "trigger": trigger,
                "selection": selection,
            }
            self._runtime_backtrack_audit.append(
                {
                    "decision_id": None,
                    "automatic": True,
                    "status": "failed",
                    "reason": reason,
                    "selection": selection,
                    "trigger": trigger,
                    "result": None,
                    "wrong_event_id": None,
                }
            )
            self._navigation_feedback = (
                "The automatic return to the current subtask start could not be "
                "started. Re-evaluate the current view before moving."
            )
            self._record_automatic_subtask_backtrack(
                step=step,
                planning_status=planning_status,
                action=PolarAction.null,
            )
            return PolarAction.null

        self._backtrack_controller = controller
        self._pending_step_is_backtrack_primitive = True
        self._backtrack_session = {
            "decision_id": None,
            "checkpoint": checkpoint,
            "trigger_trace_index": trigger_trace_index,
            "visible_suffix_start_trace_index": trigger_trace_index,
            "wrong_target_position": None,
            "selection": selection,
            "trigger": trigger,
            "automatic": True,
            "create_wrong_memory": False,
        }
        planning_status = {
            "status": "auto_subtask_timeout_backtrack_started",
            "primitive_budget": int(controller.primitive_budget),
            "waypoint_count": len(controller.remaining_waypoints),
            "trace_spacing_m": trace_spacing_m,
            "trigger": trigger,
            "selection": selection,
        }
        record = self._record_automatic_subtask_backtrack(
            step=step,
            planning_status=planning_status,
            action=PolarAction.null,
        )
        action = self._backtrack_action(step)
        record["executed_action"] = self._polar_action_to_dict(action)
        return action

    def _timeout_backtrack_trace_spacing(self, trace: Sequence[Any], start: int, end: int) -> float:
        spacing = getattr(self, "_flat_timeout_backtrack_spacing_m", 0.4)
        if spacing == 0.4:
            return spacing
        heights = [
            point.habitat_position[1] for point in trace if start <= point.trace_index <= end
        ]
        # Keep the original interpolation spacing on ramps and stairs.
        return spacing if heights and max(heights) - min(heights) <= 0.15 else 0.4

    def _prior_timeout_events(self, checkpoint_payload: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
        return (
            event
            for event in reversed(self._runtime_backtrack_audit)
            if event.get("automatic")
            and (event.get("trigger") or {}).get("type") == "subtask_timeout"
            and (event.get("selection") or {}).get("checkpoint") == checkpoint_payload
        )

    def _defer_timeout_for_progressing_path(self, trigger: Dict[str, Any], checkpoint: Any) -> bool:
        """Give a still-progressing planned action one bounded review window."""
        if (
            not getattr(self, "_finish_progressing_path_before_timeout", False)
            or not self.current_path
            or self._active_plan_id is None
            or not self._geometry_backend.current_frame_tracked
        ):
            return False
        checkpoint_payload = checkpoint.to_dict()
        if any(self._prior_timeout_events(checkpoint_payload)):
            return False
        recent = self._runtime_recovery.trace[-3:]
        if [point.trace_index for point in recent] != list(
            range(self._runtime_env_step_id - 2, self._runtime_env_step_id + 1)
        ) or recent[0].trace_index < checkpoint.pose.trace_index:
            return False
        if any(
            point.action_source != "path_follow"
            or point.action_type != "move_forward"
            or point.plan_id != self._active_plan_id
            for point in recent[1:]
        ):
            return False
        positions = np.asarray([point.habitat_position for point in recent], dtype=np.float64)
        displacement = float(np.linalg.norm(positions[-1] - positions[0]))
        if displacement < 0.66 or np.min(np.linalg.norm(np.diff(positions, axis=0), axis=1)) < 0.18:
            return False
        self._schedule_timeout_review(
            trigger,
            checkpoint_payload,
            "progressing_path_timeout_review",
            "The previous local path was still making progress. Check the current view to verify "
            "whether you reached the current subtask's landmark before choosing the next action.",
        )
        self._runtime_backtrack_audit[-1]["recent_displacement_m"] = displacement
        return True

    def _review_progressing_terminal_timeout(
        self, trigger: Dict[str, Any], checkpoint: Any
    ) -> bool:
        """Recheck the current view before undoing a progressing terminal approach."""
        if (
            not getattr(self, "_terminal_timeout_replan_enabled", False)
            or not self._geometry_backend.current_frame_tracked
        ):
            return False
        state = self._runtime_recovery
        if state.active_occurrence_index != len(state.subtasks) - 1:
            return False
        if not _TERMINAL_LOCATIVE_RE.search(trigger.get("active_subtask") or ""):
            return False

        checkpoint_payload = checkpoint.to_dict()
        if any(self._prior_timeout_events(checkpoint_payload)):
            return False
        recent = [
            point for point in state.trace[-9:] if point.trace_index >= checkpoint.pose.trace_index
        ]
        if len(recent) < 3 or recent[-1].trace_index != self._runtime_env_step_id:
            return False
        if any(
            "backtrack" in point.action_source
            or point.action_source in {"tracking_recovery", "stuck_recovery"}
            for point in recent[1:]
        ):
            return False
        if sum(point.action_type == "move_forward" for point in recent[1:]) < 2:
            return False
        positions = np.asarray([point.habitat_position for point in recent], dtype=np.float64)
        displacement = float(np.linalg.norm(positions[-1] - positions[0]))
        distance = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
        if displacement < 0.75 or displacement < 0.6 * distance:
            return False

        self._schedule_timeout_review(
            trigger,
            checkpoint_payload,
            "terminal_timeout_review",
            "Before returning to the subtask start, check the required final landmark in the current view "
            "and recent path. If you are already at the requested stopping place, stop. "
            "Otherwise, ground a fresh approach from the visible route.",
        )
        self._runtime_backtrack_audit[-1]["recent_displacement_m"] = displacement
        return True

    def _review_repeated_timeout(self, trigger: Dict[str, Any], checkpoint: Any) -> bool:
        """Give a repeated timeout one short, in-place replan window."""
        if (
            not getattr(self, "_repeat_timeout_replan_enabled", False)
            or not self._geometry_backend.current_frame_tracked
        ):
            return False
        checkpoint_payload = checkpoint.to_dict()
        previous = list(self._prior_timeout_events(checkpoint_payload))
        if any(event.get("status") == "replan_requested" for event in previous):
            return False
        if not any(
            event.get("status") == "succeeded"
            and ((event.get("result") or {}).get("primitive_count") or 0) > 0
            for event in previous
        ):
            return False

        self._schedule_timeout_review(
            trigger,
            checkpoint_payload,
            "repeat_timeout_review",
            "Navigation has stalled again after an earlier return to this subtask's starting position. "
            "Use the current view and recent path to check whether the requested landmark or maneuver "
            "has already been reached. Ground a fresh approach using the visible route if more movement is required.",
        )
        return True

    def _schedule_timeout_review(
        self,
        trigger: Dict[str, Any],
        checkpoint_payload: Dict[str, Any],
        kind: str,
        feedback: str,
    ) -> None:
        self._subtask_timeout_review_until_step = int(self._runtime_env_step_id) + 8
        self._navigation_feedback = feedback
        self._runtime_backtrack_audit.append(
            {
                "automatic": True,
                "recovery_kind": kind,
                "status": "replan_requested",
                "trigger": dict(trigger),
                "selection": {"checkpoint": checkpoint_payload},
                "review_until_env_step": self._subtask_timeout_review_until_step,
            }
        )

    def _start_runtime_backtrack(self, record: Dict[str, Any]) -> PolarAction:
        from groundingvln.execution.recovery.backtrack_controller import (
            BacktrackController,
        )

        trigger_status = record.get("planning_status")
        if self._runtime_recovery is None:
            return self._fallback_after_failure(record, "runtime_recovery_unavailable")
        current_pose = self._current_runtime_pose()
        selection = self._runtime_recovery.select_backtrack_checkpoint(
            current_pose,
            is_navigable=self._checkpoint_is_navigable,
        )
        record["backtrack_selection"] = {
            "active_occurrence": self._runtime_recovery.active_occurrence_index,
            "checkpoint": selection.checkpoint.to_dict(),
            "reason": selection.reason,
            "should_execute": bool(selection.should_execute),
            "position_error_m": float(selection.position_error_m),
            "yaw_error_deg": float(selection.yaw_error_deg),
        }
        self.current_path = []
        self._clear_habitat_spf_goal("model_backtrack_started")
        self._current_path_vertical_tracking = False
        self._need_restore_heading = False
        self._control_flow_watchdog_history = []
        self._pending_control_flow_failures = {}
        self._reset_stuck_window()
        if not selection.should_execute:
            record["planning_status"] = {
                "status": "backtrack_no_earlier_checkpoint",
                "reason": selection.reason,
                "trigger": trigger_status,
            }
            record["executed_action"] = {
                "type": "null",
                "reason": selection.reason,
            }
            self._navigation_feedback = (
                "Backtracking cannot reach a distinct earlier checkpoint from here. "
                "Re-evaluate the current view and choose a different ordinary move or turn."
            )
            return PolarAction.null

        trigger_trace_index = int(self._runtime_env_step_id)
        normal_plan = self._last_committed_normal_plan or {}
        visible_start = int(normal_plan.get("trace_start_index", trigger_trace_index))
        try:
            controller = BacktrackController(
                selection.checkpoint,
                self._runtime_recovery.trace,
                trigger_trace_index=trigger_trace_index,
                **self._backtrack_fallback_options(),
                trace_spacing_m=0.4,
                max_forward_m=0.5,
                waypoint_tolerance_m=0.25,
                arrival_m=self._backtrack_arrival_m,
                arrival_yaw_deg=self._backtrack_yaw_deg,
                blocked_move_limit=6,
                blocked_displacement_m=0.03,
                vertical_waypoint_tolerance_m=getattr(
                    self, "_visual_backtrack_vertical_tolerance_m", None
                ),
            )
        except Exception as exc:
            record["planning_status"] = {
                "status": "backtrack_start_failed",
                "reason": f"{type(exc).__name__}: {exc}",
                "trigger": trigger_status,
            }
            record["executed_action"] = {"type": "null", "reason": "backtrack_start_failed"}
            self._navigation_feedback = (
                "The requested backtrack could not be started. Re-evaluate the scene."
            )
            return PolarAction.null

        self._backtrack_controller = controller
        self._pending_step_is_backtrack_primitive = True
        self._backtrack_session = {
            "decision_id": int(record["decision_id"]),
            "checkpoint": selection.checkpoint,
            "trigger_trace_index": trigger_trace_index,
            "visible_suffix_start_trace_index": visible_start,
            "wrong_target_position": normal_plan.get("wrong_target_position"),
            "selection": dict(record["backtrack_selection"]),
            "trigger": trigger_status,
            "automatic": False,
            "create_wrong_memory": True,
        }
        record["planning_status"] = {
            "status": "backtrack_started",
            "primitive_budget": int(controller.primitive_budget),
            "waypoint_count": len(controller.remaining_waypoints),
            "trigger": trigger_status,
        }
        action = self._backtrack_action(int(record.get("step") or 0))
        record["executed_action"] = self._polar_action_to_dict(action)
        return action

    def _backtrack_action(self, step: int) -> PolarAction:
        controller = self._backtrack_controller
        if controller is None:
            return PolarAction.null
        pose = self._current_runtime_pose()
        command = controller.next_command(pose.habitat_position, pose.yaw)
        self._last_backtrack_command = command
        if command.type in {"done", "failed"}:
            self._finish_runtime_backtrack(command.type == "done", command.reason)
            return PolarAction.null
        if command.type == "move_forward":
            action = PolarAction(
                r=min(
                    float(command.r),
                    self._estimated_geometry_forward_limit(0.5),
                ),
                theta=0.0,
                type="move_forward",
            )
        elif command.type == "turn":
            action = PolarAction(r=0.0, theta=float(command.theta), type="turn")
        else:
            action = PolarAction.null
        record = {
            "step": int(step),
            "source": "backtrack_controller",
            "owner_decision_id": (
                self._backtrack_session.get("decision_id")
                if isinstance(self._backtrack_session, dict)
                else None
            ),
            "prediction_text": None,
            "prediction_json": None,
            "planning_status": {
                "status": "backtracking",
                "command_reason": command.reason,
                "remaining_waypoints": len(controller.remaining_waypoints),
                "primitive_count": int(controller.primitive_count),
                "primitive_budget": int(controller.primitive_budget),
                "used_geodesic_fallback": bool(controller.used_geodesic_fallback),
                "fallback_attempted": getattr(controller, "fallback_attempted", None),
            },
            "executed_action": self._polar_action_to_dict(action),
        }
        self.vlm_responses.append(record)
        self.last_vlm_response = json.dumps(record, ensure_ascii=False)
        return action

    def _finish_runtime_backtrack(self, succeeded: bool, reason: str) -> None:
        controller = self._backtrack_controller
        session = dict(self._backtrack_session or {})
        result = controller.result() if controller is not None else None
        event = None
        automatic = bool(session.get("automatic"))
        create_wrong_memory = bool(session.get("create_wrong_memory", True))
        recovery_kind = str(
            session.get("recovery_kind") or ("subtask_timeout" if automatic else "model_directed")
        )
        returned_checkpoint = session.get("checkpoint")
        resumed_checkpoint = None
        if (
            succeeded
            and automatic
            and recovery_kind == "navigation_error"
            and getattr(self, "_resume_earlier_error_checkpoint", False)
            and self._runtime_recovery is not None
            and returned_checkpoint is not None
            and self._geometry_backend.current_frame_tracked
        ):
            resumed_checkpoint = self._runtime_recovery.resume_earlier_checkpoint(
                returned_checkpoint,
                self._current_runtime_pose(),
            )
            if resumed_checkpoint is not None:
                self._last_committed_normal_plan = None
        if succeeded and create_wrong_memory and self._runtime_recovery is not None and session:
            event = self._runtime_recovery.create_wrong_memory(
                backtrack_succeeded=True,
                checkpoint=session["checkpoint"],
                created_decision_id=int(session["decision_id"]),
                trigger_trace_index=int(session["trigger_trace_index"]),
                visible_suffix_start_trace_index=int(session["visible_suffix_start_trace_index"]),
                wrong_target_position=session.get("wrong_target_position"),
            )
        audit = {
            "decision_id": session.get("decision_id"),
            "automatic": automatic,
            "recovery_kind": recovery_kind,
            "status": "succeeded" if succeeded else "failed",
            "reason": str(reason),
            "selection": session.get("selection"),
            "trigger": session.get("trigger"),
            "result": (
                {
                    "status": result.status,
                    "reason": result.reason,
                    "primitive_count": result.primitive_count,
                    "primitive_budget": result.primitive_budget,
                    "used_geodesic_fallback": result.used_geodesic_fallback,
                    "fallback_attempted": getattr(result, "fallback_attempted", None),
                    "final_position_error_m": result.final_position_error_m,
                    "final_yaw_error_deg": result.final_yaw_error_deg,
                    "vertical_waypoint_tolerance_m": getattr(
                        controller, "vertical_waypoint_tolerance_m", None
                    ),
                    "height_tolerance_skips": int(getattr(controller, "height_tolerance_skips", 0)),
                }
                if result is not None
                else None
            ),
            "wrong_event_id": getattr(event, "event_id", None),
        }
        if resumed_checkpoint is not None:
            audit["resumed_checkpoint"] = resumed_checkpoint.to_dict()
        if result is not None and getattr(controller, "pruned_trace_loops", 0):
            audit["result"].update(
                pruned_trace_loops=controller.pruned_trace_loops,
                pruned_trace_length_m=controller.pruned_trace_length_m,
            )
        if result is not None and getattr(controller, "handle_vertical_waypoint_residuals", False):
            audit["result"].update(
                vertical_waypoint_residual_skips=controller.vertical_waypoint_residual_skips,
                final_waypoint_arrival_used=controller.final_waypoint_arrival_used,
            )
        if result is not None and getattr(controller, "nearby_checkpoint_return", None) is not None:
            audit["result"]["nearby_checkpoint_return"] = dict(controller.nearby_checkpoint_return)
        if (
            succeeded
            and automatic
            and returned_checkpoint is not None
            and getattr(self, "_trim_backtrack_history", False)
        ):
            checkpoint_step = returned_checkpoint.pose.trace_index
            kept = [
                turn
                for turn in self.history_turns
                if turn.get("runtime_trace_index", -1) < checkpoint_step
            ]
            audit["history_trim"] = {
                "checkpoint_trace_index": checkpoint_step,
                "removed_turn_count": len(self.history_turns) - len(kept),
            }
            self.history_turns = kept
        self._runtime_backtrack_audit.append(audit)
        self._backtrack_controller = None
        self._backtrack_session = None
        self._last_backtrack_command = None
        self._reset_stuck_window()
        self._control_flow_watchdog_history = []
        self._pending_control_flow_failures = {}
        if self.subtask_timeout_recovery:
            returned_occurrence = getattr(returned_checkpoint, "occurrence_index", None)
            active_occurrence = (
                self._runtime_recovery.active_occurrence_index
                if self._runtime_recovery is not None
                else None
            )
            self._reset_subtask_timeout_watchdog(
                reset_trace_start=bool(
                    succeeded and (automatic or returned_occurrence == active_occurrence)
                )
            )
        if recovery_kind == "navigation_error":
            if succeeded:
                self.error = False
                self.error_reason = None
                self.error_details = None
                self.first_stop = False
                self.second_stop = False
                self._consecutive_parse_failures = 0
                self._consecutive_plan_failures = 0
                self._consecutive_direct_moves = 0
                self._reset_unproductive_target_loop()
            else:
                result_payload = audit.get("result")
                self._restore_terminal_error_after_backtrack(
                    session.get("trigger") or {},
                    recovery_reason=f"controller_failed: {reason}",
                    selection=session.get("selection"),
                    result=result_payload,
                )
        if succeeded:
            self._schedule_backtrack_last_step_rule(
                selection=session.get("selection"),
                trigger=session.get("trigger"),
                automatic=automatic,
            )
        if resumed_checkpoint is not None:
            self._navigation_feedback = (
                f"The automatic return reached the start of subtask {resumed_checkpoint.occurrence_index + 1}. "
                f'Resume "{resumed_checkpoint.subtask_text}" from the current view before moving on.'
            )
        elif automatic and succeeded:
            self._navigation_feedback = ""
        elif automatic and recovery_kind == "navigation_error":
            self._navigation_feedback = (
                "The automatic return after repeated navigation failures did not "
                "reach its checkpoint."
            )
        elif automatic:
            self._navigation_feedback = (
                "The automatic return did not reach the current subtask start. "
                "Re-evaluate the current view before moving."
            )
        else:
            self._navigation_feedback = (
                "Backtracking reached the selected earlier checkpoint. Re-evaluate the route, "
                "avoid the location marked by the red X, and choose an ordinary move or turn."
                if succeeded
                else "Backtracking did not reach its checkpoint. Re-evaluate the current view before moving."
            )

    def _backtrack_fallback_options(self, *, automatic: bool = False) -> Dict[str, Any]:
        if getattr(self, "_use_local_map_backtrack", False):
            options = {
                "fallback_planner": self._local_map_backtrack_path,
                "fallback_name": "local_map",
            }
        else:
            options = {"fallback_planner": self._geodesic_backtrack_path}
        if (
            automatic
            and getattr(self, "_prune_verified_backtrack_loops", False)
            and self._geometry_backend.current_frame_tracked
        ):
            join_check = self._observed_backtrack_trace_join_check()
            if join_check is not None:
                options["trace_join_check"] = join_check
        if automatic and getattr(self, "_handle_backtrack_vertical_residuals", False):
            options["handle_vertical_waypoint_residuals"] = True
        if (
            automatic
            and getattr(self, "_nearby_checkpoint_return_enabled", False)
            and self._geometry_backend.current_frame_tracked
            and not self.mapper._transition_fresh()
        ):
            options["checkpoint_join_check"] = self._nearby_checkpoint_connection_clear
        return options

    def _nearby_checkpoint_connection_clear(self, start, end) -> bool:
        can_join = self._observed_backtrack_trace_join_check(respect_failed_edges=True)
        return can_join is not None and can_join(start, end)

    def _observed_backtrack_trace_join_check(self, *, respect_failed_edges: bool = False):
        """Validate a short connection using the current floor and obstacle map."""
        navigable = self.mapper.navigable_pcd
        obstacles = self.mapper.obstacle_pcd
        if navigable.is_empty():
            return None
        try:
            navigable_tree = o3d.geometry.KDTreeFlann(navigable.to_legacy())
            obstacle_tree = (
                None if obstacles.is_empty() else o3d.geometry.KDTreeFlann(obstacles.to_legacy())
            )
        except (RuntimeError, ValueError):
            return None

        def can_join(start, end):
            try:
                source = self._habitat_navmesh_to_mapper_floor(start)
                target = self._habitat_navmesh_to_mapper_floor(end)
                if respect_failed_edges and self.mapper.is_path_edge_blocked(source, target):
                    return False
                return self.mapper._is_path_clear(
                    source,
                    target,
                    navigable_tree,
                    obstacle_tree,
                    step_size=0.04,
                )
            except (RuntimeError, ValueError):
                return False

        return can_join

    def _local_map_backtrack_path(
        self,
        start: Sequence[float],
        end: Sequence[float],
    ) -> Optional[List[List[float]]]:
        """Replan a blocked same-floor return using the observed RGB-D map."""
        if not self._geometry_backend.current_frame_tracked:
            return None
        source = self._habitat_navmesh_to_mapper_floor(start)
        target = self._habitat_navmesh_to_mapper_floor(end)
        if not np.isfinite([source, target]).all() or abs(float(target[2] - source[2])) > 0.30:
            return None
        controller = self._backtrack_controller
        if controller is not None and controller.remaining_waypoints:
            blocked = self._habitat_navmesh_to_mapper_floor(controller.remaining_waypoints[0])
            self.mapper.block_failed_path_edge(
                source, blocked, metadata={"reason": "backtrack_motion_clipping"}
            )
        path = self.mapper.plan_path_to_target(
            target,
            use_waypoint_buffer=False,
            max_iterations=400,
            waypoint_grid_resolution=0.25,
        )
        if path is None or len(path) < 2:
            return None
        points = np.asarray(path, dtype=np.float32)
        if not np.isfinite(points).all() or np.any(np.abs(points[:, 2] - source[2]) > 0.30):
            return None
        return [self._mapper_floor_to_habitat_navmesh(point).tolist() for point in points]

    def _geodesic_backtrack_path(
        self,
        start: Sequence[float],
        end: Sequence[float],
    ) -> Optional[List[List[float]]]:
        if self._geometry_backend is not None:
            logging.warning("Skipping Habitat geodesic fallback for episode-local SLAM coordinates")
            return None
        try:
            import habitat_sim

            query = habitat_sim.ShortestPath()
            query.requested_start = np.asarray(start, dtype=np.float32)
            query.requested_end = np.asarray(end, dtype=np.float32)
            if not self.sim_wrapper.sim.pathfinder.find_path(query):
                return None
            return [
                [float(value) for value in np.asarray(point, dtype=np.float32).reshape(3)]
                for point in query.points
            ]
        except Exception:
            logging.exception("Habitat backtrack geodesic fallback failed")
            return None

    def _wrong_memory_target_rejection(
        self,
        mapper_target: Sequence[float],
        *,
        current_task: Any = None,
    ) -> Optional[Dict[str, Any]]:
        if self._runtime_recovery is None:
            return None
        target = self._mapper_to_habitat_position(mapper_target)
        current = np.asarray(self.curr_obs["agent_state"].position, dtype=np.float32)
        result = self._runtime_recovery.check_move_target_for_task(
            target,
            current,
            current_task,
        )
        if result.allowed:
            return None
        return {
            "reason": result.reason,
            "event_id": result.event_id,
            "target_distance_m": result.target_distance_m,
            "current_distance_m": result.current_distance_m,
        }

    def _request_wrong_memory_reselect(
        self,
        record: Dict[str, Any],
        *,
        target_world: Sequence[float],
        rejection: Dict[str, Any],
    ) -> PolarAction:
        self.current_path = []
        self._clear_habitat_spf_goal("wrong_memory_reselect")
        self._current_path_vertical_tracking = False
        self._need_restore_heading = False
        self._navigation_feedback = (
            "The previous move target returned to the active wrong location marked by the red X "
            "for this subtask. Do not repeat it. Choose a target that clearly moves away from "
            "the red X, "
            "or turn to reveal a different route."
        )
        record["planning_status"] = {
            "status": "wrong_memory_target_rejected",
            "reason": rejection.get("reason"),
            "wrong_event_id": rejection.get("event_id"),
            "target_world_position": [float(value) for value in target_world],
            "target_distance_m": rejection.get("target_distance_m"),
            "current_distance_m": rejection.get("current_distance_m"),
            "reselect_vlm": True,
            "recovery": "request_vlm_reselect",
        }
        record["executed_action"] = None
        return PolarAction.null

    def _finalize_rollout_decision(
        self,
        record: Dict[str, Any],
        *,
        committed: bool,
    ) -> None:
        if record.get("decision_id") is None:
            return
        decision_id = int(record["decision_id"])
        record["committed"] = bool(committed)
        if not committed and self._runtime_recovery is not None:
            try:
                self._runtime_recovery.discard_decision(
                    int(record.get("runtime_decision_id", decision_id))
                )
            except ValueError:
                pass
