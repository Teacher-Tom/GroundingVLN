"""Pure online state for multi-step recovery.

This module intentionally has no dependency on Habitat, the Qwen agent, or an
offline reference trajectory.  The caller supplies only observations available
to the online agent: its actual pose, decomposed subtask text, committed model
decisions, and executed runtime trace.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

Vector = Tuple[float, ...]
DEFAULT_STALL_WINDOW_DECISIONS = 8
DEFAULT_STALL_MAX_DISPLACEMENT_M = 0.5


@dataclass
class NavigationStepBudget:
    """Count ordinary simulator steps separately from backtrack primitives.

    ``max_steps`` remains a navigation-policy budget.  A backtrack controller
    has its own bounded primitive budget, so its simulator actions are audited
    here but do not consume another ordinary navigation step.
    """

    limit: int
    navigation_steps: int = 0
    backtrack_steps: int = 0
    total_env_steps: int = 0

    def __post_init__(self) -> None:
        self.limit = int(self.limit)
        if self.limit <= 0:
            raise ValueError("navigation step limit must be positive")
        self.navigation_steps = int(self.navigation_steps)
        self.backtrack_steps = int(self.backtrack_steps)
        self.total_env_steps = int(self.total_env_steps)
        if (
            min(
                self.navigation_steps,
                self.backtrack_steps,
                self.total_env_steps,
            )
            < 0
        ):
            raise ValueError("step counters must be non-negative")
        if self.total_env_steps != self.navigation_steps + self.backtrack_steps:
            raise ValueError("total_env_steps must equal navigation plus backtrack steps")
        if self.navigation_steps > self.limit:
            raise ValueError("navigation steps cannot exceed the configured limit")

    @property
    def exhausted(self) -> bool:
        return self.navigation_steps >= self.limit

    def record(self, *, backtrack: bool) -> None:
        if self.exhausted:
            raise ValueError("navigation step budget is already exhausted")
        self.total_env_steps += 1
        if backtrack:
            self.backtrack_steps += 1
        else:
            self.navigation_steps += 1

    def to_metrics(self) -> Dict[str, int]:
        return {
            "navigation_step_count": int(self.navigation_steps),
            "backtrack_step_count": int(self.backtrack_steps),
            "total_env_step_count": int(self.total_env_steps),
            "max_navigation_steps": int(self.limit),
        }


def _finite_vector(value: Sequence[float], *, name: str, minimum: int = 2) -> Vector:
    try:
        result = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric sequence") from exc
    if len(result) < minimum or not all(math.isfinite(item) for item in result):
        raise ValueError(f"{name} must contain at least {minimum} finite values")
    return result


def _normalize_angle(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    size = min(len(a), len(b))
    if size < 2:
        return math.inf
    return math.sqrt(sum((float(a[index]) - float(b[index])) ** 2 for index in range(size)))


def _normalize_task_text(text: Any) -> str:
    normalized = str(text or "").strip().casefold()
    normalized = re.sub(r"[^\w]+", " ", normalized, flags=re.UNICODE)
    return " ".join(normalized.split())


def _task_similarity(left: str, right: str) -> float:
    left_norm = _normalize_task_text(left)
    right_norm = _normalize_task_text(right)
    if not left_norm or not right_norm:
        return 0.0
    if left_norm == right_norm:
        return 1.0
    return float(SequenceMatcher(None, left_norm, right_norm).ratio())


@dataclass(frozen=True)
class PoseSnapshot:
    """Actual online pose captured before a model decision is executed."""

    habitat_position: Vector
    mapper_position: Vector
    yaw: float
    trace_index: int
    navmesh_island: Optional[Any] = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "habitat_position",
            _finite_vector(self.habitat_position, name="habitat_position", minimum=3),
        )
        object.__setattr__(
            self,
            "mapper_position",
            _finite_vector(self.mapper_position, name="mapper_position", minimum=2),
        )
        yaw = float(self.yaw)
        if not math.isfinite(yaw):
            raise ValueError("yaw must be finite")
        object.__setattr__(self, "yaw", _normalize_angle(yaw))
        if int(self.trace_index) < 0:
            raise ValueError("trace_index must be non-negative")
        object.__setattr__(self, "trace_index", int(self.trace_index))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "habitat_position": list(self.habitat_position),
            "mapper_position": list(self.mapper_position),
            "yaw": float(self.yaw),
            "trace_index": int(self.trace_index),
            "navmesh_island": self.navmesh_island,
        }


@dataclass(frozen=True)
class RuntimeTracePoint:
    trace_index: int
    habitat_position: Vector
    yaw: float
    action_type: str = ""
    action_source: str = ""
    owner_decision_id: Optional[int] = None
    plan_id: Optional[str] = None

    def __post_init__(self) -> None:
        if int(self.trace_index) < 0:
            raise ValueError("trace_index must be non-negative")
        object.__setattr__(self, "trace_index", int(self.trace_index))
        object.__setattr__(
            self,
            "habitat_position",
            _finite_vector(self.habitat_position, name="habitat_position", minimum=3),
        )
        yaw = float(self.yaw)
        if not math.isfinite(yaw):
            raise ValueError("yaw must be finite")
        object.__setattr__(self, "yaw", _normalize_angle(yaw))
        if self.owner_decision_id is not None:
            object.__setattr__(self, "owner_decision_id", int(self.owner_decision_id))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_index": self.trace_index,
            "habitat_position": list(self.habitat_position),
            "yaw": self.yaw,
            "action_type": self.action_type,
            "action_source": self.action_source,
            "owner_decision_id": self.owner_decision_id,
            "plan_id": self.plan_id,
        }


@dataclass(frozen=True)
class RuntimeCheckpoint:
    checkpoint_id: str
    occurrence_index: Optional[int]
    subtask_text: str
    pose: PoseSnapshot
    created_decision_id: Optional[int]
    episode_start: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "occurrence_index": self.occurrence_index,
            "subtask_text": self.subtask_text,
            "pose": self.pose.to_dict(),
            "created_decision_id": self.created_decision_id,
            "episode_start": self.episode_start,
        }


@dataclass(frozen=True)
class SubtaskMatch:
    status: str
    active_index: Optional[int]
    matched_index: Optional[int]
    active_score: float = 0.0
    next_score: float = 0.0
    reason: str = ""

    @property
    def advances(self) -> bool:
        return self.status == "advance"


@dataclass
class _DecisionState:
    decision_id: int
    query_step: Optional[int]
    current_task: str
    input_pose: PoseSnapshot
    source: str
    committed: bool = False
    discarded: bool = False
    action_type: Optional[str] = None
    plan_id: Optional[str] = None
    occurrence_before: Optional[int] = None
    occurrence_after: Optional[int] = None


@dataclass(frozen=True)
class DecisionCommit:
    decision_id: int
    plan_id: Optional[str]
    action_type: str
    occurrence_before: Optional[int]
    occurrence_after: Optional[int]
    subtask_match: SubtaskMatch
    checkpoint_created: Optional[RuntimeCheckpoint] = None

    @property
    def owner_decision_id(self) -> int:
        return self.decision_id

    def ownership(self) -> Dict[str, Any]:
        return {
            "owner_decision_id": self.decision_id,
            "plan_id": self.plan_id,
        }


@dataclass(frozen=True)
class CheckpointSelection:
    checkpoint: RuntimeCheckpoint
    reason: str
    should_execute: bool
    position_error_m: float
    yaw_error_deg: float


@dataclass(frozen=True)
class DecisionStallStatus:
    """Audit for the online decision-window spatial-stall trigger."""

    triggered: bool
    reason: str
    decision_ids: Tuple[int, ...] = ()
    positions: Tuple[Vector, ...] = ()
    max_displacement_m: Optional[float] = None
    window_decisions: int = DEFAULT_STALL_WINDOW_DECISIONS
    threshold_m: float = DEFAULT_STALL_MAX_DISPLACEMENT_M

    def to_dict(self) -> Dict[str, Any]:
        return {
            "triggered": bool(self.triggered),
            "reason": self.reason,
            "decision_ids": list(self.decision_ids),
            "positions": [list(position) for position in self.positions],
            "max_displacement_m": self.max_displacement_m,
            "window_decisions": int(self.window_decisions),
            "threshold_m": float(self.threshold_m),
        }


@dataclass(frozen=True)
class WrongMemoryEvent:
    event_id: str
    occurrence_index: Optional[int]
    checkpoint_id: str
    created_decision_id: int
    trigger_trace_index: int
    full_branch: Tuple[RuntimeTracePoint, ...]
    visible_branch_suffix: Tuple[RuntimeTracePoint, ...]
    wrong_target_position: Optional[Vector]
    terminal_position: Vector
    expired_decision_id: Optional[int] = None

    @property
    def active(self) -> bool:
        return self.expired_decision_id is None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "occurrence_index": self.occurrence_index,
            "checkpoint_id": self.checkpoint_id,
            "created_decision_id": self.created_decision_id,
            "trigger_trace_index": self.trigger_trace_index,
            "full_branch": [point.to_dict() for point in self.full_branch],
            "visible_branch_suffix": [point.to_dict() for point in self.visible_branch_suffix],
            "wrong_target_position": (
                list(self.wrong_target_position) if self.wrong_target_position is not None else None
            ),
            "terminal_position": list(self.terminal_position),
            "expired_decision_id": self.expired_decision_id,
        }


@dataclass(frozen=True)
class TargetVetoResult:
    allowed: bool
    reason: str = ""
    event_id: Optional[str] = None
    target_distance_m: Optional[float] = None
    current_distance_m: Optional[float] = None


class RuntimeRecoveryState:
    """State machine for online checkpoints, ownership, and wrong memory."""

    def __init__(
        self,
        subtasks: Optional[Sequence[Any]],
        episode_start_pose: PoseSnapshot,
        *,
        match_threshold: float = 0.72,
        advance_margin: float = 0.08,
        checkpoint_arrival_m: float = 0.35,
        checkpoint_yaw_deg: float = 15.0,
        wrong_memory_radius_m: float = 0.75,
        wrong_memory_escape_margin_m: float = 0.20,
        same_level_tolerance_m: float = 0.75,
        stall_window_decisions: int = DEFAULT_STALL_WINDOW_DECISIONS,
        stall_max_displacement_m: float = DEFAULT_STALL_MAX_DISPLACEMENT_M,
    ) -> None:
        self.subtasks = tuple(self._coerce_subtask_text(item) for item in (subtasks or ()))
        self.subtasks = tuple(text for text in self.subtasks if text)
        self.match_threshold = float(match_threshold)
        self.advance_margin = float(advance_margin)
        self.checkpoint_arrival_m = float(checkpoint_arrival_m)
        self.checkpoint_yaw_deg = float(checkpoint_yaw_deg)
        self.wrong_memory_radius_m = float(wrong_memory_radius_m)
        self.wrong_memory_escape_margin_m = float(wrong_memory_escape_margin_m)
        self.same_level_tolerance_m = float(same_level_tolerance_m)
        self.stall_window_decisions = int(stall_window_decisions)
        self.stall_max_displacement_m = float(stall_max_displacement_m)
        if not 0.0 <= self.match_threshold <= 1.0:
            raise ValueError("match_threshold must be in [0, 1]")
        if not 0.0 <= self.advance_margin <= 1.0:
            raise ValueError("advance_margin must be in [0, 1]")
        if (
            min(
                self.checkpoint_arrival_m,
                self.checkpoint_yaw_deg,
                self.wrong_memory_radius_m,
                self.wrong_memory_escape_margin_m,
                self.same_level_tolerance_m,
            )
            < 0.0
        ):
            raise ValueError("runtime recovery thresholds must be non-negative")
        if self.stall_window_decisions < 2:
            raise ValueError("stall_window_decisions must be at least two")
        if self.stall_max_displacement_m <= 0.0:
            raise ValueError("stall_max_displacement_m must be positive")

        self.active_occurrence_index: Optional[int] = 0 if self.subtasks else None
        initial_text = self.subtasks[0] if self.subtasks else ""
        self.episode_checkpoint = RuntimeCheckpoint(
            checkpoint_id="checkpoint_0000",
            occurrence_index=self.active_occurrence_index,
            subtask_text=initial_text,
            pose=episode_start_pose,
            created_decision_id=None,
            episode_start=True,
        )
        self._checkpoints: Dict[int, RuntimeCheckpoint] = {}
        if self.active_occurrence_index is not None:
            self._checkpoints[0] = self.episode_checkpoint
        self._decisions: Dict[int, _DecisionState] = {}
        self._next_decision_id = 1
        self._next_wrong_event_id = 1
        self._wrong_events: List[WrongMemoryEvent] = []
        self._stall_latched_position: Optional[Vector] = None
        self._stall_triggered_decision_id: Optional[int] = None
        self._trace: List[RuntimeTracePoint] = [
            RuntimeTracePoint(
                trace_index=episode_start_pose.trace_index,
                habitat_position=episode_start_pose.habitat_position,
                yaw=episode_start_pose.yaw,
                action_type="initial",
                action_source="episode_start",
            )
        ]

    def restart_geometry(self, pose: PoseSnapshot) -> None:
        """Discard spatial memory after odometry resets, retaining task progress."""
        active = self.active_occurrence_index
        checkpoint = RuntimeCheckpoint(
            checkpoint_id=f"tracking_restart_{pose.trace_index}",
            occurrence_index=active,
            subtask_text=self.subtasks[active] if active is not None else "",
            pose=pose,
            created_decision_id=None,
            episode_start=False,
        )
        # Keep decision IDs monotonic; old poses cannot inform recovery or
        # stall detection in the new local map.
        self.episode_checkpoint = checkpoint
        self._checkpoints = {active: checkpoint} if active is not None else {}
        self._decisions.clear()
        self._wrong_events.clear()
        self._trace.clear()
        self._stall_latched_position = None
        self._stall_triggered_decision_id = None

    @staticmethod
    def _coerce_subtask_text(item: Any) -> str:
        if isinstance(item, Mapping):
            item = item.get("subtask", "")
        return str(item or "").strip()

    @property
    def checkpoints(self) -> Tuple[RuntimeCheckpoint, ...]:
        return tuple(self._checkpoints[index] for index in sorted(self._checkpoints))

    @property
    def trace(self) -> Tuple[RuntimeTracePoint, ...]:
        return tuple(self._trace)

    @property
    def wrong_events(self) -> Tuple[WrongMemoryEvent, ...]:
        return tuple(self._wrong_events)

    @property
    def active_wrong_events(self) -> Tuple[WrongMemoryEvent, ...]:
        occurrence = self.active_occurrence_index
        return tuple(
            event
            for event in self._wrong_events
            if event.active and event.occurrence_index == occurrence
        )

    @staticmethod
    def _is_navigation_decision(decision: _DecisionState) -> bool:
        return bool(
            str(decision.source or "").strip().casefold().startswith("vlm")
            and decision.action_type in {"move", "turn"}
        )

    @staticmethod
    def _position_window_diameter(positions: Sequence[Sequence[float]]) -> float:
        maximum = 0.0
        for index, left in enumerate(positions):
            for right in positions[index + 1 :]:
                maximum = max(maximum, _distance(left, right))
        return float(maximum)

    def decision_stall_status(
        self,
        decision_id: int,
        proposed_action_type: Any,
    ) -> DecisionStallStatus:
        """Detect a compact suffix of real navigation decision poses.

        The current, not-yet-committed query is included as the final pose.  A
        prior backtrack/stop, an occurrence change, or a discarded reselect
        breaks the suffix.  Once emitted, the trigger remains latched until a
        later query is more than the configured threshold from the stalled
        terminal pose, preventing a failed/no-op backtrack from firing every
        subsequent decision.
        """

        current = self._require_decision(decision_id)
        action_type = str(proposed_action_type or "").strip().casefold()
        base = {
            "window_decisions": self.stall_window_decisions,
            "threshold_m": self.stall_max_displacement_m,
        }
        if current.committed or current.discarded:
            return DecisionStallStatus(False, "decision_not_pending", **base)
        if not str(current.source or "").strip().casefold().startswith("vlm"):
            return DecisionStallStatus(False, "non_navigation_query", **base)
        if action_type not in {"move", "turn"}:
            return DecisionStallStatus(False, "action_not_move_or_turn", **base)

        current_position = current.input_pose.habitat_position
        if self._stall_latched_position is not None:
            if (
                _distance(current_position, self._stall_latched_position)
                > self.stall_max_displacement_m + 1e-9
            ):
                self._stall_latched_position = None
                self._stall_triggered_decision_id = None
            else:
                return DecisionStallStatus(False, "stall_trigger_latched", **base)

        # Do not turn a legitimate first entry into the next subtask into an
        # automatic backtrack.  The new occurrence starts a fresh window.
        if self.match_subtask(current.current_task).advances:
            return DecisionStallStatus(False, "prospective_subtask_advance", **base)

        occurrence = current.occurrence_before
        suffix: List[_DecisionState] = []
        for candidate in sorted(self._decisions.values(), key=lambda item: item.decision_id):
            if candidate.decision_id >= current.decision_id:
                break
            if not candidate.committed:
                continue
            if self._is_navigation_decision(candidate) and candidate.occurrence_after == occurrence:
                suffix.append(candidate)
            else:
                suffix = []

        needed_prior = self.stall_window_decisions - 1
        if len(suffix) < needed_prior:
            return DecisionStallStatus(False, "insufficient_decisions", **base)
        window = suffix[-needed_prior:] + [current]
        positions = tuple(item.input_pose.habitat_position for item in window)
        diameter = self._position_window_diameter(positions)
        decision_ids = tuple(item.decision_id for item in window)
        if diameter > self.stall_max_displacement_m + 1e-9:
            return DecisionStallStatus(
                False,
                "position_window_exceeds_threshold",
                decision_ids=decision_ids,
                positions=positions,
                max_displacement_m=diameter,
                **base,
            )

        self._stall_latched_position = tuple(current_position)
        self._stall_triggered_decision_id = current.decision_id
        return DecisionStallStatus(
            True,
            f"{self.stall_window_decisions}_decision_position_stall",
            decision_ids=decision_ids,
            positions=positions,
            max_displacement_m=diameter,
            **base,
        )

    def begin_decision(
        self,
        current_task: Any,
        input_pose: PoseSnapshot,
        *,
        query_step: Optional[int] = None,
        source: str = "vlm",
    ) -> int:
        decision_id = self._next_decision_id
        self._next_decision_id += 1
        self._decisions[decision_id] = _DecisionState(
            decision_id=decision_id,
            query_step=int(query_step) if query_step is not None else None,
            current_task=str(current_task or "").strip(),
            input_pose=input_pose,
            source=str(source or "vlm"),
            occurrence_before=self.active_occurrence_index,
        )
        return decision_id

    def discard_decision(self, decision_id: int) -> None:
        decision = self._require_decision(decision_id)
        if decision.committed:
            raise ValueError("a committed decision cannot be discarded")
        decision.discarded = True

    def match_subtask(self, current_task: Any) -> SubtaskMatch:
        active = self.active_occurrence_index
        text = str(current_task or "").strip()
        if active is None or not self.subtasks:
            return SubtaskMatch(
                status="hold",
                active_index=active,
                matched_index=active,
                reason="decomposition_missing",
            )
        if not text:
            return SubtaskMatch(
                status="hold",
                active_index=active,
                matched_index=active,
                reason="current_task_missing",
            )

        active_score = _task_similarity(text, self.subtasks[active])
        next_index = active + 1
        if next_index >= len(self.subtasks):
            status = "active" if active_score >= self.match_threshold else "hold"
            return SubtaskMatch(
                status=status,
                active_index=active,
                matched_index=active,
                active_score=active_score,
                reason="last_subtask" if status == "active" else "unmatched",
            )

        next_score = _task_similarity(text, self.subtasks[next_index])
        duplicate = _normalize_task_text(self.subtasks[active]) == _normalize_task_text(
            self.subtasks[next_index]
        )
        if duplicate:
            return SubtaskMatch(
                status="hold",
                active_index=active,
                matched_index=active,
                active_score=active_score,
                next_score=next_score,
                reason="adjacent_duplicate_text",
            )
        if next_score >= self.match_threshold and next_score >= active_score + self.advance_margin:
            return SubtaskMatch(
                status="advance",
                active_index=active,
                matched_index=next_index,
                active_score=active_score,
                next_score=next_score,
                reason="next_subtask_confident",
            )
        if active_score >= self.match_threshold:
            return SubtaskMatch(
                status="active",
                active_index=active,
                matched_index=active,
                active_score=active_score,
                next_score=next_score,
                reason="active_subtask_match",
            )
        return SubtaskMatch(
            status="hold",
            active_index=active,
            matched_index=active,
            active_score=active_score,
            next_score=next_score,
            reason="ambiguous_or_unmatched",
        )

    def commit_decision(self, decision_id: int, action_type: Any) -> DecisionCommit:
        decision = self._require_decision(decision_id)
        if decision.discarded:
            raise ValueError("a discarded decision cannot be committed")
        if decision.committed:
            raise ValueError("decision is already committed")
        if decision.query_step is not None:
            for other in self._decisions.values():
                if (
                    other.decision_id != decision.decision_id
                    and other.query_step == decision.query_step
                    and other.committed
                ):
                    raise ValueError("only one decision may be committed for a query step")
            for other in self._decisions.values():
                if (
                    other.decision_id != decision.decision_id
                    and other.query_step == decision.query_step
                    and not other.committed
                ):
                    other.discarded = True

        normalized_action = str(action_type or "").strip().casefold()
        match = self.match_subtask(decision.current_task)
        before = self.active_occurrence_index
        checkpoint_created = None
        if normalized_action == "backtrack" and match.advances:
            match = SubtaskMatch(
                status="hold",
                active_index=match.active_index,
                matched_index=match.active_index,
                active_score=match.active_score,
                next_score=match.next_score,
                reason="backtrack_cannot_advance",
            )
        if match.advances:
            assert match.matched_index is not None
            self.active_occurrence_index = match.matched_index
            checkpoint_created = RuntimeCheckpoint(
                checkpoint_id=f"checkpoint_{match.matched_index:04d}",
                occurrence_index=match.matched_index,
                subtask_text=self.subtasks[match.matched_index],
                pose=decision.input_pose,
                created_decision_id=decision.decision_id,
                episode_start=False,
            )
            self._checkpoints[match.matched_index] = checkpoint_created
            self._expire_wrong_memory(decision.decision_id)
            self._stall_latched_position = None
            self._stall_triggered_decision_id = None

        decision.committed = True
        decision.action_type = normalized_action
        decision.occurrence_after = self.active_occurrence_index
        # A plan id is useful for every executable decision, including turn and
        # backtrack; callers may leave it unused for stop.
        decision.plan_id = (
            None if normalized_action == "stop" else f"plan_{decision.decision_id:06d}"
        )
        return DecisionCommit(
            decision_id=decision.decision_id,
            plan_id=decision.plan_id,
            action_type=normalized_action,
            occurrence_before=before,
            occurrence_after=self.active_occurrence_index,
            subtask_match=match,
            checkpoint_created=checkpoint_created,
        )

    def ownership_for_decision(self, decision_id: int) -> Dict[str, Any]:
        decision = self._require_decision(decision_id)
        if not decision.committed:
            raise ValueError("only a committed decision can own low-level primitives")
        return {
            "owner_decision_id": decision.decision_id,
            "plan_id": decision.plan_id,
        }

    def append_trace_point(self, point: RuntimeTracePoint) -> None:
        if self._trace and point.trace_index <= self._trace[-1].trace_index:
            raise ValueError("runtime trace indices must increase monotonically")
        if point.owner_decision_id is not None:
            decision = self._require_decision(point.owner_decision_id)
            if not decision.committed:
                raise ValueError("uncommitted decisions cannot own trace primitives")
            if point.plan_id != decision.plan_id:
                raise ValueError("trace plan_id does not match its owner decision")
        self._trace.append(point)

    def checkpoint_for_occurrence(self, occurrence_index: int) -> Optional[RuntimeCheckpoint]:
        return self._checkpoints.get(int(occurrence_index))

    def reopen_route_near_start(
        self,
        arrival: PoseSnapshot,
        *,
        radius_m: float,
    ) -> Optional[RuntimeCheckpoint]:
        """Reconsider progress from a live pose near the original start, at any yaw."""
        origin = self.episode_checkpoint
        if (
            not origin.episode_start
            or origin.occurrence_index != 0
            or self.active_occurrence_index is None
            or arrival.trace_index <= origin.pose.trace_index
            or (self._trace and arrival.trace_index < self._trace[-1].trace_index)
            or not math.isfinite(radius_m)
            or radius_m <= 0
        ):
            return None
        start = origin.pose.habitat_position
        here = arrival.habitat_position
        if (
            abs(here[1] - start[1]) > self.same_level_tolerance_m
            or _distance(start, here) > radius_m
        ):
            return None
        # Keep the actual episode origin, all physical motion and decision IDs.
        # Only the first subtask's new recovery checkpoint is at this pose.
        checkpoint = replace(
            origin,
            checkpoint_id=f"route_review_{arrival.trace_index}",
            pose=arrival,
            episode_start=False,
        )
        self._resume_checkpoint(checkpoint)
        return checkpoint

    def resume_earlier_checkpoint(
        self,
        checkpoint: RuntimeCheckpoint,
        arrival: PoseSnapshot,
    ) -> Optional[RuntimeCheckpoint]:
        """Resume the returned occurrence and start its new recovery trace at arrival."""
        occurrence = checkpoint.occurrence_index
        active = self.active_occurrence_index
        if (
            occurrence is None
            or active is None
            or occurrence >= active
            or checkpoint not in (self._checkpoints.get(occurrence), self.episode_checkpoint)
        ):
            return None
        position_error = _distance(arrival.habitat_position, checkpoint.pose.habitat_position)
        yaw_error = abs(math.degrees(_normalize_angle(arrival.yaw - checkpoint.pose.yaw)))
        if (
            position_error > self.checkpoint_arrival_m
            or yaw_error > self.checkpoint_yaw_deg
            or arrival.trace_index <= checkpoint.pose.trace_index
            or (self._trace and arrival.trace_index < self._trace[-1].trace_index)
        ):
            return None

        resumed = replace(checkpoint, pose=arrival, created_decision_id=None)
        self._resume_checkpoint(resumed)
        return resumed

    def _resume_checkpoint(self, resumed: RuntimeCheckpoint) -> None:
        occurrence = resumed.occurrence_index
        assert occurrence is not None
        self.active_occurrence_index = occurrence
        self._checkpoints = {
            index: item for index, item in self._checkpoints.items() if index < occurrence
        }
        self._checkpoints[occurrence] = resumed
        self._expire_wrong_memory(self._next_decision_id - 1)
        self._stall_latched_position = None
        self._stall_triggered_decision_id = None

    def select_backtrack_checkpoint(
        self,
        current_pose: PoseSnapshot,
        *,
        is_navigable: Optional[Callable[[RuntimeCheckpoint], bool]] = None,
    ) -> CheckpointSelection:
        active = self.active_occurrence_index
        candidate_index = active
        reason = "current_subtask_start"
        current_checkpoint = self._checkpoints.get(active) if active is not None else None
        if (
            current_checkpoint is not None
            and _distance(current_pose.habitat_position, current_checkpoint.pose.habitat_position)
            <= self.checkpoint_arrival_m
        ):
            candidate_index = active - 1 if active is not None else None
            reason = "already_at_current_start_use_previous"

        chosen: Optional[RuntimeCheckpoint] = None
        if candidate_index is not None:
            for index in range(candidate_index, -1, -1):
                candidate = self._checkpoints.get(index)
                if candidate is None:
                    continue
                if is_navigable is not None:
                    try:
                        if not bool(is_navigable(candidate)):
                            continue
                    except Exception:
                        continue
                chosen = candidate
                if index != candidate_index:
                    reason = "fallback_earlier_checkpoint"
                break
        if chosen is None:
            chosen = self.episode_checkpoint
            reason = "episode_start_fallback"

        position_error = _distance(current_pose.habitat_position, chosen.pose.habitat_position)
        yaw_error_deg = abs(math.degrees(_normalize_angle(chosen.pose.yaw - current_pose.yaw)))
        should_execute = bool(
            position_error > self.checkpoint_arrival_m or yaw_error_deg > self.checkpoint_yaw_deg
        )
        # Episode start is the terminal spatial fallback.  If we are already
        # there, a yaw-only rotation would fabricate a successful backtrack
        # (and consequently a wrong memory) despite having no earlier position.
        if chosen.episode_start and position_error <= self.checkpoint_arrival_m:
            should_execute = False
            reason = "already_at_episode_start"
        return CheckpointSelection(
            checkpoint=chosen,
            reason=reason,
            should_execute=should_execute,
            position_error_m=position_error,
            yaw_error_deg=yaw_error_deg,
        )

    def create_wrong_memory(
        self,
        *,
        backtrack_succeeded: bool,
        checkpoint: RuntimeCheckpoint,
        created_decision_id: int,
        trigger_trace_index: int,
        visible_suffix_start_trace_index: Optional[int] = None,
        wrong_target_position: Optional[Sequence[float]] = None,
    ) -> Optional[WrongMemoryEvent]:
        if not backtrack_succeeded:
            return None
        decision = self._require_decision(created_decision_id)
        if not decision.committed or decision.action_type != "backtrack":
            raise ValueError("wrong memory requires a committed backtrack decision")
        branch = tuple(
            point
            for point in self._trace
            if checkpoint.pose.trace_index <= point.trace_index <= int(trigger_trace_index)
        )
        if not branch:
            raise ValueError("no runtime trace exists between checkpoint and trigger")
        if visible_suffix_start_trace_index is None:
            visible_suffix_start_trace_index = self._last_normal_plan_trace_start(branch)
        visible = tuple(
            point for point in branch if point.trace_index >= int(visible_suffix_start_trace_index)
        )
        if not visible:
            visible = (branch[-1],)
        wrong_target = (
            _finite_vector(wrong_target_position, name="wrong_target_position", minimum=3)
            if wrong_target_position is not None
            else None
        )
        event = WrongMemoryEvent(
            event_id=f"wrong_{self._next_wrong_event_id:06d}",
            occurrence_index=self.active_occurrence_index,
            checkpoint_id=checkpoint.checkpoint_id,
            created_decision_id=created_decision_id,
            trigger_trace_index=int(trigger_trace_index),
            full_branch=branch,
            visible_branch_suffix=visible,
            wrong_target_position=wrong_target,
            terminal_position=branch[-1].habitat_position,
        )
        self._next_wrong_event_id += 1
        self._wrong_events.append(event)
        return event

    def _last_normal_plan_trace_start(
        self,
        branch: Sequence[RuntimeTracePoint],
    ) -> int:
        owner_id: Optional[int] = None
        for point in reversed(branch):
            if point.owner_decision_id is None:
                continue
            decision = self._decisions.get(point.owner_decision_id)
            if (
                decision is not None
                and decision.committed
                and decision.action_type not in {"backtrack", "stop", "null", "error"}
            ):
                owner_id = point.owner_decision_id
                break
        if owner_id is None:
            return branch[-1].trace_index
        owned = [point.trace_index for point in branch if point.owner_decision_id == owner_id]
        return min(owned) if owned else branch[-1].trace_index

    def filter_history_turns(
        self,
        history_turns: Iterable[Mapping[str, Any]],
    ) -> List[Mapping[str, Any]]:
        """Drop immutable history images containing expired/unknown red memory."""

        active_ids = {event.event_id for event in self.active_wrong_events}
        filtered: List[Mapping[str, Any]] = []
        for turn in history_turns:
            ids = tuple(str(item) for item in (turn.get("wrong_event_ids") or ()))
            if ids and any(event_id not in active_ids for event_id in ids):
                continue
            filtered.append(turn)
        return filtered

    def check_move_target(
        self,
        target_position: Sequence[float],
        current_position: Sequence[float],
    ) -> TargetVetoResult:
        target = _finite_vector(target_position, name="target_position", minimum=3)
        current = _finite_vector(current_position, name="current_position", minimum=3)
        for event in reversed(self.active_wrong_events):
            bad_points: List[Vector] = []
            if event.wrong_target_position is not None:
                bad_points.append(event.wrong_target_position)
            if not bad_points or _distance(bad_points[-1], event.terminal_position) > 1e-6:
                bad_points.append(event.terminal_position)
            for bad_point in bad_points:
                # Habitat is Y-up; points on another floor do not share a veto
                # disk even when their horizontal projections overlap.
                if abs(target[1] - bad_point[1]) > self.same_level_tolerance_m:
                    continue
                target_distance = _distance(target, bad_point)
                if target_distance >= self.wrong_memory_radius_m:
                    continue
                current_distance = _distance(current, bad_point)
                if (
                    current_distance < self.wrong_memory_radius_m
                    and target_distance >= current_distance + self.wrong_memory_escape_margin_m
                ):
                    continue
                return TargetVetoResult(
                    allowed=False,
                    reason="target_inside_active_wrong_memory",
                    event_id=event.event_id,
                    target_distance_m=target_distance,
                    current_distance_m=current_distance,
                )
        return TargetVetoResult(allowed=True)

    def check_move_target_for_task(
        self,
        target_position: Sequence[float],
        current_position: Sequence[float],
        current_task: Any,
    ) -> TargetVetoResult:
        """Apply memory veto in the scope that would own a committed decision.

        A confident active-to-next match will expire the current occurrence's
        memory on commit.  This prospective check does not mutate state (so a
        later reselect cannot advance progress), but it avoids applying stale
        memory to the next occurrence's first move target.
        """

        if self.match_subtask(current_task).advances:
            return TargetVetoResult(
                allowed=True,
                reason="prospective_next_occurrence",
            )
        return self.check_move_target(target_position, current_position)

    def _expire_wrong_memory(self, decision_id: int) -> None:
        previous = self.active_occurrence_index
        updated: List[WrongMemoryEvent] = []
        for event in self._wrong_events:
            if event.active and event.occurrence_index != previous:
                # This branch is normally reached immediately after advancing:
                # all events from earlier occurrences become invisible.
                updated.append(replace(event, expired_decision_id=int(decision_id)))
            else:
                updated.append(event)
        self._wrong_events = updated

    def _require_decision(self, decision_id: int) -> _DecisionState:
        try:
            return self._decisions[int(decision_id)]
        except (KeyError, TypeError, ValueError) as exc:
            raise KeyError(f"unknown decision_id: {decision_id}") from exc
