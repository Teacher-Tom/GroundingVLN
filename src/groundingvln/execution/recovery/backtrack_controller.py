"""Framework-neutral execution controller for the high-level backtrack action."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

from .runtime_state import RuntimeCheckpoint, RuntimeTracePoint

Position = Tuple[float, ...]
FallbackPlanner = Callable[[Position, Position], Optional[Sequence[Sequence[float]]]]
TraceJoinCheck = Callable[[Position, Position], bool]


def _position(value: Sequence[float]) -> Position:
    result = tuple(float(item) for item in value)
    if len(result) < 3 or not all(math.isfinite(item) for item in result):
        raise ValueError("backtrack positions must contain at least three finite values")
    return result


def _distance(left: Sequence[float], right: Sequence[float]) -> float:
    size = min(len(left), len(right))
    return math.sqrt(sum((float(left[i]) - float(right[i])) ** 2 for i in range(size)))


def _horizontal_distance(left: Sequence[float], right: Sequence[float]) -> float:
    # Habitat is Y-up, so navigation heading lives in the XZ plane.
    return math.hypot(float(left[0]) - float(right[0]), float(left[2]) - float(right[2]))


def _normalize_angle(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def _densify_forward(points: Sequence[Position], spacing_m: float) -> Tuple[Position, ...]:
    if spacing_m <= 0.0:
        raise ValueError("spacing_m must be positive")
    if not points:
        return ()
    output: List[Position] = [points[0]]
    for endpoint in points[1:]:
        start = output[-1]
        segment_distance = _distance(start, endpoint)
        if segment_distance <= 1e-6:
            continue
        pieces = max(1, int(math.ceil(segment_distance / spacing_m)))
        for piece in range(1, pieces + 1):
            fraction = piece / pieces
            output.append(
                tuple(
                    float(start[index]) + fraction * (float(endpoint[index]) - float(start[index]))
                    for index in range(min(len(start), len(endpoint)))
                )
            )
    return tuple(output)


def _trace_positions(
    trace: Iterable[RuntimeTracePoint],
    checkpoint_trace_index: int,
    trigger_trace_index: Optional[int],
) -> List[Position]:
    upper = math.inf if trigger_trace_index is None else int(trigger_trace_index)
    selected = sorted(
        (point for point in trace if int(checkpoint_trace_index) <= point.trace_index <= upper),
        key=lambda item: item.trace_index,
    )
    if not selected:
        raise ValueError("runtime trace does not cover the selected checkpoint interval")
    deduplicated: List[Position] = []
    for point in selected:
        position = _position(point.habitat_position)
        if not deduplicated or _distance(deduplicated[-1], position) > 1e-6:
            deduplicated.append(position)
    return deduplicated


def densify_reverse_trace(
    trace: Iterable[RuntimeTracePoint],
    *,
    checkpoint_trace_index: int,
    trigger_trace_index: Optional[int] = None,
    spacing_m: float = 0.4,
) -> Tuple[Position, ...]:
    """Interpolate and reverse the executed segments in the checkpoint interval."""
    positions = _trace_positions(trace, checkpoint_trace_index, trigger_trace_index)
    return tuple(reversed(_densify_forward(positions, spacing_m)))


def _erase_verified_trace_loops(
    positions: Sequence[Position],
    can_join: TraceJoinCheck,
) -> Tuple[List[Position], int, float]:
    retained = [positions[0]]
    arc_lengths = [0.0]
    loops = 0
    removed_distance = 0.0
    for point in positions[1:]:
        next_length = arc_lengths[-1] + _distance(retained[-1], point)
        for index in range(len(retained) - 2, -1, -1):
            previous = retained[index]
            closure_gap = _distance(point, previous)
            loop_length = next_length - arc_lengths[index]
            if loop_length < 1.0 or closure_gap > 0.08 or abs(point[1] - previous[1]) > 0.06:
                continue
            heights = [position[1] for position in retained[index:]] + [point[1]]
            if max(heights) - min(heights) > 0.18 or not can_join(point, previous):
                continue
            loops += 1
            removed_distance += loop_length - closure_gap
            del retained[index + 1 :]
            del arc_lengths[index + 1 :]
            next_length = arc_lengths[-1] + closure_gap
            break
        if _distance(retained[-1], point) > 1e-6:
            retained.append(point)
            arc_lengths.append(next_length)
    return retained, loops, removed_distance


@dataclass(frozen=True)
class BacktrackCommand:
    """A primitive directly convertible to ``PolarAction(r, theta, type)``."""

    type: str
    r: float = 0.0
    theta: float = 0.0
    reason: str = ""

    @property
    def is_terminal(self) -> bool:
        return self.type in {"done", "failed"}


@dataclass(frozen=True)
class BacktrackResult:
    status: str
    reason: str
    primitive_count: int
    primitive_budget: int
    used_geodesic_fallback: bool
    final_position_error_m: Optional[float] = None
    final_yaw_error_deg: Optional[float] = None
    fallback_attempted: Optional[str] = None

    @property
    def succeeded(self) -> bool:
        return self.status == "succeeded"


class BacktrackController:
    """Return through the recorded branch or a locally verified connection."""

    def __init__(
        self,
        checkpoint: RuntimeCheckpoint,
        runtime_trace: Sequence[RuntimeTracePoint],
        *,
        trigger_trace_index: Optional[int] = None,
        trace_start_index: Optional[int] = None,
        fallback_planner: Optional[FallbackPlanner] = None,
        fallback_name: str = "geodesic",
        trace_spacing_m: float = 0.4,
        max_forward_m: float = 0.5,
        waypoint_tolerance_m: float = 0.25,
        arrival_m: float = 0.35,
        arrival_yaw_deg: float = 15.0,
        heading_tolerance_deg: float = 5.0,
        max_turn_deg: float = 90.0,
        blocked_move_limit: int = 6,
        blocked_displacement_m: float = 0.03,
        vertical_waypoint_tolerance_m: Optional[float] = None,
        trace_join_check: Optional[TraceJoinCheck] = None,
        handle_vertical_waypoint_residuals: bool = False,
        checkpoint_join_check: Optional[TraceJoinCheck] = None,
    ) -> None:
        self.checkpoint = checkpoint
        self.fallback_planner = fallback_planner
        if fallback_name not in {"geodesic", "local_map"}:
            raise ValueError("unknown backtrack fallback name")
        self._fallback_name = fallback_name
        self.trace_spacing_m = float(trace_spacing_m)
        self.max_forward_m = float(max_forward_m)
        self.waypoint_tolerance_m = float(waypoint_tolerance_m)
        self.arrival_m = float(arrival_m)
        self.arrival_yaw_rad = math.radians(float(arrival_yaw_deg))
        self.heading_tolerance_rad = math.radians(float(heading_tolerance_deg))
        self.max_turn_rad = math.radians(float(max_turn_deg))
        self.blocked_move_limit = int(blocked_move_limit)
        self.blocked_displacement_m = float(blocked_displacement_m)
        self.vertical_waypoint_tolerance_m = (
            None if vertical_waypoint_tolerance_m is None else float(vertical_waypoint_tolerance_m)
        )
        if self.vertical_waypoint_tolerance_m is not None and (
            not math.isfinite(self.vertical_waypoint_tolerance_m)
            or self.vertical_waypoint_tolerance_m < self.waypoint_tolerance_m
        ):
            raise ValueError(
                "vertical waypoint tolerance must be finite and at least the waypoint tolerance"
            )
        self.height_tolerance_skips = 0
        self.handle_vertical_waypoint_residuals = handle_vertical_waypoint_residuals
        self.vertical_waypoint_residual_skips = 0
        self.final_waypoint_arrival_used = False
        if (
            min(
                self.trace_spacing_m,
                self.max_forward_m,
                self.waypoint_tolerance_m,
                self.arrival_m,
                self.max_turn_rad,
                self.blocked_displacement_m,
            )
            <= 0.0
        ):
            raise ValueError("backtrack controller distances and angles must be positive")
        if self.blocked_move_limit <= 0:
            raise ValueError("blocked_move_limit must be positive")

        trace_start = (
            checkpoint.pose.trace_index if trace_start_index is None else int(trace_start_index)
        )
        positions = _trace_positions(runtime_trace, trace_start, trigger_trace_index)
        forward = _densify_forward(positions, self.trace_spacing_m)
        self.primitive_budget = min(200, max(20, 4 * len(forward) + 20))
        self.pruned_trace_loops = 0
        self.pruned_trace_length_m = 0.0
        if trace_join_check is not None:
            pruned, self.pruned_trace_loops, self.pruned_trace_length_m = (
                _erase_verified_trace_loops(
                    positions,
                    trace_join_check,
                )
            )
            if self.pruned_trace_loops:
                forward = _densify_forward(pruned, self.trace_spacing_m)
        self._waypoints = list(reversed(forward))
        self._reverse_trace_backup: Optional[List[Position]] = None
        self.nearby_checkpoint_return = None
        if checkpoint_join_check is not None:
            self._try_nearby_checkpoint_return(positions[-1], checkpoint_join_check)
        self.primitive_count = 0
        self._blocked_moves = 0
        self._used_fallback = False
        self._status = "running"
        self._reason = ""
        self._last_position_error: Optional[float] = None
        self._last_yaw_error: Optional[float] = None
        self._watchdog_reset_required = False

    def _try_nearby_checkpoint_return(self, start: Position, can_join: TraceJoinCheck) -> None:
        checkpoint = self.checkpoint.pose.habitat_position
        direct = _distance(start, checkpoint)
        if direct > 1.10 or abs(start[1] - checkpoint[1]) > 0.15:
            return

        trace_length = sum(_distance(a, b) for a, b in zip(self._waypoints, self._waypoints[1:]))
        trace_length += _distance(self._waypoints[-1], checkpoint)
        if trace_length - direct < 1.25:
            return

        self.nearby_checkpoint_return = {
            "direct_distance_m": direct,
            "reverse_trace_distance_m": trace_length,
            "status": "map_rejected",
        }
        if direct > self.arrival_m and not can_join(start, checkpoint):
            return

        self._reverse_trace_backup = self._waypoints
        self._waypoints = [checkpoint]
        self.nearby_checkpoint_return["status"] = "direct_path_selected"

    def _resume_reverse_trace(self, reason: str) -> None:
        assert self._reverse_trace_backup is not None
        assert self.nearby_checkpoint_return is not None
        self._waypoints = self._reverse_trace_backup
        self._reverse_trace_backup = None
        self._blocked_moves = 0
        self.nearby_checkpoint_return.update(status="reverse_trace_resumed", reason=reason)

    @property
    def status(self) -> str:
        return self._status

    @property
    def watchdogs_suspended(self) -> bool:
        return self._status == "running"

    @property
    def used_geodesic_fallback(self) -> bool:
        return self.fallback_attempted == "geodesic"

    @property
    def fallback_attempted(self) -> Optional[str]:
        return self._fallback_name if self._used_fallback else None

    @property
    def remaining_waypoints(self) -> Tuple[Position, ...]:
        return tuple(self._waypoints)

    def consume_watchdog_reset_required(self) -> bool:
        required = self._watchdog_reset_required
        self._watchdog_reset_required = False
        return required

    def next_command(
        self,
        current_position: Sequence[float],
        current_yaw: float,
    ) -> BacktrackCommand:
        current = _position(current_position)
        yaw = _normalize_angle(float(current_yaw))
        goal = self.checkpoint.pose.habitat_position
        if self._status == "succeeded":
            return BacktrackCommand("done", reason=self._reason)
        if self._status == "failed":
            return BacktrackCommand("failed", reason=self._reason)
        if self.primitive_count >= self.primitive_budget:
            self._finish("failed", "primitive_budget_exhausted", current, yaw)
            return BacktrackCommand("failed", reason=self._reason)
        if (
            self._reverse_trace_backup is not None
            and self.primitive_count >= 8
            and _distance(current, goal) > self.arrival_m
        ):
            self._resume_reverse_trace("direct_path_did_not_finish")

        while self._waypoints:
            target = self._waypoints[0]
            distance = _distance(current, target)
            final_checkpoint = (
                len(self._waypoints) == 1
                and _distance(target, self.checkpoint.pose.habitat_position) < 1e-5
            )
            if final_checkpoint and (
                self.vertical_waypoint_tolerance_m is not None
                or self.handle_vertical_waypoint_residuals
                or self._reverse_trace_backup is not None
            ):
                # Use the same 3-D arrival radius here and at completion.
                reached = (
                    _distance(current, self.checkpoint.pose.habitat_position) <= self.arrival_m
                )
                if (
                    self.handle_vertical_waypoint_residuals
                    and reached
                    and distance > self.waypoint_tolerance_m
                ):
                    self.final_waypoint_arrival_used = True
            elif self.vertical_waypoint_tolerance_m is None:
                reached = distance <= self.waypoint_tolerance_m
            else:
                reached = (
                    _horizontal_distance(current, target) <= self.waypoint_tolerance_m
                    and abs(current[1] - target[1]) <= self.vertical_waypoint_tolerance_m
                )
            if (
                not reached
                and self.handle_vertical_waypoint_residuals
                and len(self._waypoints) > 1
                and self._is_small_vertical_residual(current, target, self._waypoints[1])
            ):
                reached = True
                self.vertical_waypoint_residual_skips += 1
            if not reached:
                break
            if (
                self.vertical_waypoint_tolerance_m is not None
                and not final_checkpoint
                and distance > self.waypoint_tolerance_m
            ):
                self.height_tolerance_skips += 1
            self._waypoints.pop(0)

        if self._waypoints:
            target = self._waypoints[0]
            horizontal_distance = _horizontal_distance(current, target)
            if horizontal_distance <= 1e-6:
                if _distance(current, target) > self.waypoint_tolerance_m:
                    self._finish("failed", "vertical_only_waypoint", current, yaw)
                    return BacktrackCommand("failed", reason=self._reason)
                self._waypoints.pop(0)
                return self.next_command(current, yaw)
            desired_yaw = math.atan2(
                -(float(target[0]) - float(current[0])),
                -(float(target[2]) - float(current[2])),
            )
            yaw_delta = _normalize_angle(desired_yaw - yaw)
            if abs(yaw_delta) > self.heading_tolerance_rad:
                theta = max(-self.max_turn_rad, min(self.max_turn_rad, yaw_delta))
                reason = (
                    "face_nearby_checkpoint"
                    if self._reverse_trace_backup is not None
                    else "face_reverse_trace"
                )
                return self._issue(BacktrackCommand("turn", theta=theta, reason=reason))
            reason = (
                "follow_nearby_checkpoint"
                if self._reverse_trace_backup is not None
                else "follow_reverse_trace"
            )
            return self._issue(
                BacktrackCommand(
                    "move_forward",
                    r=min(horizontal_distance, self.max_forward_m),
                    reason=reason,
                )
            )

        position_error = _distance(current, goal)
        yaw_error = _normalize_angle(self.checkpoint.pose.yaw - yaw)
        if position_error > self.arrival_m:
            # This can happen after a coarse waypoint was consumed at 0.25 m
            # while the stricter final arrival threshold uses full 3-D distance.
            self._waypoints.append(_position(goal))
            return self.next_command(current, yaw)
        if abs(yaw_error) > self.arrival_yaw_rad:
            theta = max(-self.max_turn_rad, min(self.max_turn_rad, yaw_error))
            return self._issue(
                BacktrackCommand("turn", theta=theta, reason="restore_checkpoint_yaw")
            )
        self._finish("succeeded", "checkpoint_reached", current, yaw)
        return BacktrackCommand("done", reason=self._reason)

    def _is_small_vertical_residual(
        self, current: Position, target: Position, next_target: Position
    ) -> bool:
        # A horizontal primitive cannot correct this residual. Continue on
        # the recorded reverse trace when the next node has compatible height.
        height_error = abs(current[1] - target[1])
        next_height_error = abs(current[1] - next_target[1])
        return (
            _horizontal_distance(current, target) <= 0.08
            and self.waypoint_tolerance_m < height_error <= 0.35
            and next_height_error <= min(0.35, height_error + 0.03)
        )

    def observe_transition(
        self,
        command: BacktrackCommand,
        before_position: Sequence[float],
        after_position: Sequence[float],
    ) -> None:
        """Feed actual simulator displacement back into blocked-move handling."""

        if self._status != "running" or command.type != "move_forward" or command.r <= 0.0:
            return
        before = _position(before_position)
        after = _position(after_position)
        actual = _distance(before, after)
        if actual < self.blocked_displacement_m:
            self._blocked_moves += 1
        else:
            self._blocked_moves = 0
        if self._reverse_trace_backup is not None and self._blocked_moves >= 2:
            self._resume_reverse_trace("direct_path_blocked")
            return
        if self._blocked_moves < self.blocked_move_limit:
            return
        if self._used_fallback:
            self._finish("failed", f"blocked_after_{self._fallback_name}_fallback", after, 0.0)
            return
        self._used_fallback = True
        self._blocked_moves = 0
        route = None
        if self.fallback_planner is not None:
            try:
                route = self.fallback_planner(after, self.checkpoint.pose.habitat_position)
            except Exception:
                route = None
        if not route:
            self._finish("failed", f"{self._fallback_name}_fallback_unavailable", after, 0.0)
            return
        fallback_points = [_position(point) for point in route]
        if _distance(fallback_points[0], after) > self.waypoint_tolerance_m:
            fallback_points.insert(0, after)
        if _distance(fallback_points[-1], self.checkpoint.pose.habitat_position) > self.arrival_m:
            reason = f"{self._fallback_name}_fallback_does_not_reach_checkpoint"
            self._finish("failed", reason, after, 0.0)
            return
        dense = _densify_forward(fallback_points, self.trace_spacing_m)
        self._waypoints = list(dense)

    def result(self) -> BacktrackResult:
        return BacktrackResult(
            status=self._status,
            reason=self._reason,
            primitive_count=self.primitive_count,
            primitive_budget=self.primitive_budget,
            used_geodesic_fallback=self.used_geodesic_fallback,
            final_position_error_m=self._last_position_error,
            final_yaw_error_deg=(
                math.degrees(self._last_yaw_error) if self._last_yaw_error is not None else None
            ),
            fallback_attempted=self.fallback_attempted,
        )

    def _issue(self, command: BacktrackCommand) -> BacktrackCommand:
        if self.primitive_count >= self.primitive_budget:
            self._status = "failed"
            self._reason = "primitive_budget_exhausted"
            self._watchdog_reset_required = True
            return BacktrackCommand("failed", reason=self._reason)
        self.primitive_count += 1
        return command

    def _finish(
        self,
        status: str,
        reason: str,
        position: Sequence[float],
        yaw: float,
    ) -> None:
        self._status = status
        self._reason = reason
        self._last_position_error = _distance(position, self.checkpoint.pose.habitat_position)
        self._last_yaw_error = abs(_normalize_angle(self.checkpoint.pose.yaw - float(yaw)))
        self._watchdog_reset_required = True
