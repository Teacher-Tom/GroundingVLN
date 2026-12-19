"""Habitat shortest-path planning backend for GroundingVLN closed-loop evaluation.

This module is deliberately independent from the RGB-D mapper.  It adapts the
raw :class:`habitat_sim.Simulator` owned by :class:`groundingvln.habitatsim.simulator.SimWrapper`
to Habitat-Lab's official ``ShortestPathFollower`` and exposes compact,
JSON-safe audit records to the navigation agent.

The backend is an oracle-navmesh ablation.  It requires the simulator pose and
the Habitat navigation mesh and therefore must not be used to claim a
deployable RGB-only/SLAM result.
"""

from __future__ import annotations

import math
from collections import Counter
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


class _RawSimulatorAdapter:
    """Minimal Habitat-Lab simulator surface used by ShortestPathFollower."""

    def __init__(self, raw_sim: Any, scene: str):
        self._raw_sim = raw_sim
        self.habitat_config = SimpleNamespace(scene=str(scene))

    def make_greedy_follower(self, *args, **kwargs):
        return self._raw_sim.make_greedy_follower(*args, **kwargs)


class HabitatShortestPathPlanner:
    """Plan and follow routes with Habitat's oracle navigation mesh.

    ``ShortestPathFollower`` normally emits 0.25 m forward or 10 degree turn
    primitives.  With ``aggregate_actions=True``, a consecutive run of equal
    primitives is compressed into one GroundingVLN ``PolarAction`` command.  This
    preserves the follower's planned direction while matching the existing
    mapper executor's coarser action cadence for a fair ``max_steps``
    comparison.
    """

    BACKEND_NAME = "habitat_spf"
    AUDIT_VERSION = 1

    def __init__(
        self,
        sim_wrapper: Any,
        *,
        goal_radius_m: float = 0.25,
        aggregate_actions: bool = True,
        max_forward_m: float = 1.0,
        max_turn_deg: float = 180.0,
        follower_cls: Any = None,
        action_ids: Optional[Dict[str, Any]] = None,
        shortest_path_cls: Any = None,
    ):
        if sim_wrapper is None or getattr(sim_wrapper, "sim", None) is None:
            raise ValueError("Habitat SPF requires an active SimWrapper")
        self.sim_wrapper = sim_wrapper
        self.raw_sim = sim_wrapper.sim
        pathfinder = getattr(self.raw_sim, "pathfinder", None)
        if pathfinder is None:
            raise RuntimeError("Habitat SPF requires a simulator PathFinder")
        is_loaded = getattr(pathfinder, "is_loaded", None)
        if is_loaded is not None and not bool(is_loaded):
            raise RuntimeError("Habitat SPF requires the scene benchmark NavMesh to be loaded")
        self.goal_radius_m = float(goal_radius_m)
        self.aggregate_actions = bool(aggregate_actions)
        self.max_forward_m = float(max_forward_m)
        self.max_turn_deg = float(max_turn_deg)
        if not 0.0 < self.goal_radius_m <= 2.0:
            raise ValueError("Habitat SPF goal_radius_m must be in (0, 2]")
        if not 0.0 < self.max_forward_m <= 5.0:
            raise ValueError("Habitat SPF max_forward_m must be in (0, 5]")
        if not 0.0 < self.max_turn_deg <= 180.0:
            raise ValueError("Habitat SPF max_turn_deg must be in (0, 180]")

        if follower_cls is None or action_ids is None or shortest_path_cls is None:
            try:
                import habitat_sim
                from habitat.sims.habitat_simulator.actions import HabitatSimActions
                from habitat.tasks.nav.shortest_path_follower import (
                    ShortestPathFollower,
                )
            except Exception as exc:  # pragma: no cover - environment-specific
                raise RuntimeError(
                    "Habitat SPF backend requires Habitat-Lab and Habitat-Sim "
                    "in the simulator environment"
                ) from exc
            follower_cls = follower_cls or ShortestPathFollower
            shortest_path_cls = shortest_path_cls or habitat_sim.ShortestPath
            action_ids = action_ids or {
                "stop": HabitatSimActions.stop,
                "forward": HabitatSimActions.move_forward,
                "left": HabitatSimActions.turn_left,
                "right": HabitatSimActions.turn_right,
            }

        self._shortest_path_cls = shortest_path_cls
        self._action_ids = dict(action_ids)
        scene = (
            getattr(sim_wrapper, "scene_id", None)
            or getattr(getattr(self.raw_sim, "config", None), "scene_id", None)
            or "groundingvln_scene"
        )
        self._adapter = _RawSimulatorAdapter(self.raw_sim, str(scene))
        self._follower = follower_cls(
            self._adapter,
            goal_radius=self.goal_radius_m,
            return_one_hot=False,
            stop_on_error=False,
        )
        self.forward_step_m, self.turn_step_deg = self._read_action_amounts()
        self._active_goal: Optional[np.ndarray] = None
        self._active_plan_id: Optional[int] = None
        self._next_plan_id = 1
        self._last_plan_audit: Optional[Dict[str, Any]] = None
        self._last_action_audit: Optional[Dict[str, Any]] = None
        self._stats = Counter()

    @property
    def active(self) -> bool:
        return self._active_goal is not None

    @property
    def active_goal(self) -> Optional[np.ndarray]:
        if self._active_goal is None:
            return None
        return self._active_goal.copy()

    @property
    def last_action_audit(self) -> Optional[Dict[str, Any]]:
        return dict(self._last_action_audit) if isinstance(self._last_action_audit, dict) else None

    def _read_action_amounts(self) -> Tuple[float, float]:
        forward = 0.25
        turn = 10.0
        try:
            action_space = self.raw_sim.agents[0].agent_config.action_space
            forward = float(action_space["move_forward"].actuation.amount)
            turn = float(action_space["turn_left"].actuation.amount)
        except Exception:
            pass
        if not np.isfinite(forward) or forward <= 0.0:
            forward = 0.25
        if not np.isfinite(turn) or turn <= 0.0:
            turn = 10.0
        return forward, turn

    @staticmethod
    def _vector(value: Any) -> Optional[List[float]]:
        try:
            array = np.asarray(value, dtype=np.float32).reshape(-1)
        except Exception:
            return None
        if array.size < 3 or not np.all(np.isfinite(array[:3])):
            return None
        return [float(item) for item in array[:3]]

    def _current_position(self) -> np.ndarray:
        state = self.raw_sim.get_agent(0).get_state()
        return np.asarray(state.position, dtype=np.float32).reshape(3)

    def _current_island(self, position: Sequence[float]) -> Optional[int]:
        try:
            getter = getattr(self.raw_sim.pathfinder, "get_island", None)
            if not callable(getter):
                return None
            return int(getter(np.asarray(position, dtype=np.float32)))
        except Exception:
            return None

    def snap_goal(
        self,
        goal_position: Sequence[float],
        *,
        start_position: Optional[Sequence[float]] = None,
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        goal = np.asarray(goal_position, dtype=np.float32).reshape(-1)
        start = (
            self._current_position()
            if start_position is None
            else np.asarray(start_position, dtype=np.float32).reshape(-1)[:3]
        )
        audit: Dict[str, Any] = {
            "requested_goal_habitat": self._vector(goal),
            "start_habitat": self._vector(start),
            "start_island": None,
            "snapped_goal_habitat": None,
            "snap_distance_3d_m": None,
            "snap_distance_horizontal_m": None,
        }
        if goal.size < 3 or not np.all(np.isfinite(goal[:3])):
            audit.update({"success": False, "reason": "invalid_goal"})
            return None, audit
        if start.size < 3 or not np.all(np.isfinite(start[:3])):
            audit.update({"success": False, "reason": "invalid_start"})
            return None, audit
        island = self._current_island(start[:3])
        audit["start_island"] = island
        try:
            island_arg = -1 if island is None else int(island)
            snapped = np.asarray(
                self.raw_sim.pathfinder.snap_point(goal[:3], island_arg),
                dtype=np.float32,
            ).reshape(-1)[:3]
        except Exception as exc:
            audit.update(
                {
                    "success": False,
                    "reason": "snap_exception",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            return None, audit
        if snapped.size < 3 or not np.all(np.isfinite(snapped)):
            audit.update({"success": False, "reason": "snap_failed"})
            return None, audit
        delta = snapped - goal[:3]
        audit.update(
            {
                "success": True,
                "reason": "snapped_to_start_island",
                "snapped_goal_habitat": self._vector(snapped),
                "snap_distance_3d_m": float(np.linalg.norm(delta)),
                "snap_distance_horizontal_m": float(np.linalg.norm(delta[[0, 2]])),
            }
        )
        return snapped.astype(np.float32), audit

    def plan_path(self, goal_position: Sequence[float]) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        """Return the Habitat geodesic as XYZ points and a compact audit."""

        self._stats["plan_requests"] += 1
        start = self._current_position()
        snapped_goal, snap_audit = self.snap_goal(
            goal_position,
            start_position=start,
        )
        plan_id = self._next_plan_id
        self._next_plan_id += 1
        audit: Dict[str, Any] = {
            "audit_version": self.AUDIT_VERSION,
            "backend": self.BACKEND_NAME,
            "oracle_navmesh": True,
            "plan_id": int(plan_id),
            "snap": snap_audit,
            "success": False,
            "path_point_count": 0,
            "geodesic_distance_m": None,
        }
        if snapped_goal is None:
            audit["reason"] = "goal_snap_failed"
            self._stats["plan_failures"] += 1
            self._last_plan_audit = audit
            return [], dict(audit)

        try:
            query = self._shortest_path_cls()
            query.requested_start = start
            query.requested_end = snapped_goal
            found = bool(self.raw_sim.pathfinder.find_path(query))
            points = [
                np.asarray(point, dtype=np.float32).reshape(3)
                for point in (getattr(query, "points", None) or [])
            ]
            geodesic = float(getattr(query, "geodesic_distance", math.inf))
        except Exception as exc:
            audit.update(
                {
                    "reason": "shortest_path_exception",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            self._stats["plan_failures"] += 1
            self._last_plan_audit = audit
            return [], dict(audit)

        success = bool(
            found
            and len(points) >= 2
            and np.isfinite(geodesic)
            and all(np.all(np.isfinite(point)) for point in points)
        )
        audit.update(
            {
                "success": success,
                "reason": "shortest_path_found" if success else "shortest_path_not_found",
                "path_point_count": len(points),
                "geodesic_distance_m": geodesic if np.isfinite(geodesic) else None,
                "path_start_habitat": self._vector(points[0]) if points else None,
                "path_end_habitat": self._vector(points[-1]) if points else None,
            }
        )
        if success:
            self._stats["plan_successes"] += 1
        else:
            self._stats["plan_failures"] += 1
            points = []
        self._last_plan_audit = audit
        return points, dict(audit)

    def activate_goal(self, goal_position: Sequence[float]) -> Dict[str, Any]:
        snapped, audit = self.snap_goal(goal_position)
        activation = {
            "success": snapped is not None,
            "backend": self.BACKEND_NAME,
            "snap": audit,
            "active_goal_habitat": self._vector(snapped),
        }
        if snapped is None:
            activation["reason"] = "goal_snap_failed"
            self.clear_goal("activation_failed")
            return activation
        self._active_goal = snapped
        self._active_plan_id = (
            int(self._last_plan_audit["plan_id"])
            if isinstance(self._last_plan_audit, dict)
            and self._last_plan_audit.get("plan_id") is not None
            else None
        )
        self._last_action_audit = None
        self._stats["goal_activations"] += 1
        activation["reason"] = "goal_activated"
        return activation

    def clear_goal(self, reason: str = "cleared") -> None:
        if self._active_goal is not None:
            self._stats[f"goal_clear_{str(reason)}"] += 1
        self._active_goal = None
        self._active_plan_id = None

    def _follower_action_sequence(self) -> List[Any]:
        if self._active_goal is None:
            return []
        if not self.aggregate_actions:
            return [self._follower.get_next_action(self._active_goal)]

        # ShortestPathFollower intentionally owns and configures this native
        # GreedyGeodesicFollower.  ``find_path`` exposes the same discrete
        # policy sequence without mutating the simulator state, allowing safe
        # compression of only the identical leading primitives.
        self._follower._build_follower()
        native = self._follower._follower
        if native is None:
            return []
        return list(native.find_path(self._active_goal) or [])

    def _decode_sequence(self, actions: Sequence[Any]) -> Dict[str, Any]:
        stop_id = self._action_ids["stop"]
        forward_id = self._action_ids["forward"]
        left_id = self._action_ids["left"]
        right_id = self._action_ids["right"]
        first = actions[0] if actions else stop_id
        if first is None or first == stop_id:
            return {
                "type": "stop",
                "primitive_count": 0,
                "distance_m": 0.0,
                "angle_rad": 0.0,
            }

        run_length = 1
        if self.aggregate_actions:
            for action in actions[1:]:
                if action != first:
                    break
                run_length += 1

        if first == forward_id:
            maximum = max(
                1, int(math.floor(self.max_forward_m / max(self.forward_step_m, 1e-6) + 1e-6))
            )
            count = min(run_length, maximum)
            return {
                "type": "move_forward",
                "primitive_count": int(count),
                "distance_m": float(count * self.forward_step_m),
                "angle_rad": 0.0,
            }
        if first in {left_id, right_id}:
            maximum = max(
                1, int(math.floor(self.max_turn_deg / max(self.turn_step_deg, 1e-6) + 1e-6))
            )
            count = min(run_length, maximum)
            sign = 1.0 if first == left_id else -1.0
            return {
                "type": "turn",
                "direction": "left" if sign > 0 else "right",
                "primitive_count": int(count),
                "distance_m": 0.0,
                "angle_rad": float(sign * math.radians(count * self.turn_step_deg)),
            }
        raise RuntimeError(f"unsupported Habitat follower action: {first!r}")

    def next_command(self) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        """Return the next compressed follower command and its audit record."""

        if self._active_goal is None:
            audit = {
                "backend": self.BACKEND_NAME,
                "status": "inactive",
                "plan_id": self._active_plan_id,
            }
            self._last_action_audit = audit
            return None, dict(audit)
        try:
            actions = self._follower_action_sequence()
            command = self._decode_sequence(actions)
        except Exception as exc:
            self._stats["follower_errors"] += 1
            audit = {
                "backend": self.BACKEND_NAME,
                "status": "follower_error",
                "plan_id": self._active_plan_id,
                "goal_habitat": self._vector(self._active_goal),
                "error": f"{type(exc).__name__}: {exc}",
            }
            self._last_action_audit = audit
            self.clear_goal("follower_error")
            return None, dict(audit)

        audit = {
            "backend": self.BACKEND_NAME,
            "status": "arrived" if command["type"] == "stop" else "following",
            "plan_id": self._active_plan_id,
            "goal_habitat": self._vector(self._active_goal),
            "command": dict(command),
            "aggregate_actions": self.aggregate_actions,
            "native_sequence_length": len(actions),
            "native_sequence_preview": [
                None if action is None else int(action) for action in list(actions)[:16]
            ],
            "native_sequence_preview_truncated": len(actions) > 16,
            "forward_primitive_m": float(self.forward_step_m),
            "turn_primitive_deg": float(self.turn_step_deg),
        }
        self._last_action_audit = audit
        if command["type"] == "stop":
            self._stats["arrivals"] += 1
            self.clear_goal("arrived")
            return None, dict(audit)
        self._stats[f"commands_{command['type']}"] += 1
        self._stats["native_primitives_executed"] += int(command.get("primitive_count") or 0)
        return command, dict(audit)

    def summary(self) -> Dict[str, Any]:
        return {
            "audit_version": self.AUDIT_VERSION,
            "backend": self.BACKEND_NAME,
            "oracle_navmesh": True,
            "official_follower": "habitat.tasks.nav.ShortestPathFollower",
            "goal_radius_m": float(self.goal_radius_m),
            "aggregate_actions": bool(self.aggregate_actions),
            "max_forward_m": float(self.max_forward_m),
            "max_turn_deg": float(self.max_turn_deg),
            "forward_primitive_m": float(self.forward_step_m),
            "turn_primitive_deg": float(self.turn_step_deg),
            "active": bool(self.active),
            "active_goal_habitat": self._vector(self._active_goal),
            "stats": {str(key): int(value) for key, value in self._stats.items()},
            "last_plan": (
                dict(self._last_plan_audit) if isinstance(self._last_plan_audit, dict) else None
            ),
            "last_action": self.last_action_audit,
        }
