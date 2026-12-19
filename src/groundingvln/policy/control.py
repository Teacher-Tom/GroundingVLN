from __future__ import annotations

import json
import logging
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d

from groundingvln.habitatsim.simulator import PolarAction

from .rules import _FLOOR_SURFACE_LABEL_RE


class ControlMixin:
    """Project pixels, plan local paths, follow them, and record executed motion."""

    def _project_point_2d_to_world(
        self,
        point_2d,
        *,
        project_to_floor: bool = True,
        target_label: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        resolved = self._resolve_stitched_point(point_2d)
        if resolved is None:
            return None
        panel, px, py = resolved
        depth = panel.get("depth")
        if depth is None:
            return None
        depth = np.asarray(depth)
        if depth.ndim == 3:
            depth = depth[:, :, 0]
        h, w = depth.shape[:2]
        px_i = int(np.clip(round(px), 0, w - 1))
        py_i = int(np.clip(round(py), 0, h - 1))

        d = self._depth_at(depth, px_i, py_i)
        if d is None:
            return None

        intrinsic = panel["camera_intrinsic"]
        fx, fy = float(intrinsic[0][0]), float(intrinsic[1][1])
        cx, cy = float(intrinsic[0][2]), float(intrinsic[1][2])
        pixel_z = (h - 1 - py_i - cy) * d / fy
        pixel_x = (px_i - cx) * d / fx
        pixel_y = d
        camera_point = np.array([pixel_x, pixel_z, -pixel_y], dtype=np.float32)
        rotation = self._as_rotation_matrix(panel["rotation"])
        position = np.asarray(panel["position"], dtype=np.float32)
        point = rotation @ camera_point + position
        if project_to_floor:
            return self._maybe_project_to_local_floor(point, position, d, target_label=target_label)
        return point

    def _maybe_project_to_local_floor(self, point, camera_origin, depth_m, *, target_label=None):
        if (
            not getattr(self, "_floor_ray_projection_enabled", False)
            or self._geometry_backend is None
        ):
            return point
        counts = getattr(self, "_floor_ray_projection_counts", None)
        if counts is None:
            counts = self._floor_ray_projection_counts = {
                "attempts": 0,
                "accepted": 0,
                "stair_skips": 0,
                "small_offsets_retained": 0,
                "non_ground_labels_retained": 0,
            }
        counts["attempts"] += 1
        fresh = getattr(self.mapper, "_transition_fresh", None)
        try:
            transition_fresh = bool(callable(fresh) and fresh())
        except Exception:
            logging.debug(
                "Floor ray correction skipped for unavailable transition state", exc_info=True
            )
            return point
        if (
            bool(getattr(self.mapper, "stair_instruction_prior", False))
            or bool(getattr(self.mapper, "enable_stair_detection", False))
            or transition_fresh
        ):
            counts["stair_skips"] += 1
            return point
        from groundingvln.execution.floor_projection import bounded_floor_intersection

        origin = np.asarray(camera_origin, dtype=np.float64)
        if not np.isfinite(depth_m) or depth_m <= 0:
            return point
        ray = (np.asarray(point, dtype=np.float64) - origin) / depth_m
        floor_z = float(self.mapper.current_position[2] + self.mapper.initial_floor_height)
        projected = bounded_floor_intersection(
            origin,
            ray,
            depth_m,
            floor_z,
            max_depth_m=float(getattr(self._geometry_backend, "max_depth_m", 5.0)),
        )
        if projected is None:
            return point
        offset_m = abs(float(point[2]) - floor_z)
        if offset_m < getattr(self, "_floor_ray_min_height_offset_m", 0.0):
            counts["small_offsets_retained"] += 1
            return point
        if getattr(
            self, "_floor_ray_requires_ground_label", False
        ) and not _FLOOR_SURFACE_LABEL_RE.search(str(target_label or "")):
            counts["non_ground_labels_retained"] += 1
            return point
        if getattr(self, "_floor_ray_preserve_xy", False):
            projected[:2] = point[:2]
        counts["accepted"] += 1
        return projected

    def _camera_ray_direction_for_panel_pixel(
        self,
        panel: Dict[str, Any],
        px: float,
        py: float,
    ) -> Optional[np.ndarray]:
        height = int(panel["height"])
        intrinsic = panel["camera_intrinsic"]
        fx, fy = float(intrinsic[0][0]), float(intrinsic[1][1])
        cx, cy = float(intrinsic[0][2]), float(intrinsic[1][2])
        pixel_z = (height - 1 - py - cy) / fy
        pixel_x = (px - cx) / fx
        camera_dir = np.array([pixel_x, pixel_z, -1.0], dtype=np.float32)
        norm = float(np.linalg.norm(camera_dir))
        if not np.isfinite(norm) or norm <= 1e-6:
            return None
        camera_dir = camera_dir / norm

        rotation = self._as_rotation_matrix(panel["rotation"])
        world_dir = rotation @ camera_dir
        norm = float(np.linalg.norm(world_dir[:2]))
        if not np.isfinite(norm) or norm <= 1e-6:
            return None
        return world_dir.astype(np.float32)

    def _camera_ray_direction_from_point_2d(
        self,
        point_2d,
        bottom_center: bool = False,
    ) -> Optional[np.ndarray]:
        resolved = self._resolve_stitched_point(point_2d)
        if resolved is None:
            return None
        panel, px, py = resolved
        if bottom_center:
            px = 0.5 * max(float(panel["width"]) - 1.0, 0.0)
            py = float(
                os.environ.get("GROUNDINGVLN_PROJECTION_BOTTOM_CENTER_Y_RATIO", "0.82")
            ) * max(float(panel["height"]) - 1.0, 0.0)
        return self._camera_ray_direction_for_panel_pixel(panel, px, py)

    def _projection_navigation_clouds(self) -> List[Tuple[str, Any]]:
        """Navigation supports ordered from current evidence to global memory."""
        clouds: List[Tuple[str, Any]] = []
        seen = set()
        for name in (
            "current_view_navigable_pcd",
            "transition_support_pcd",
            "navigable_pcd",
        ):
            cloud = getattr(self.mapper, name, None)
            if cloud is None or id(cloud) in seen:
                continue
            try:
                if cloud.is_empty() or cloud.point.positions.shape[0] == 0:
                    continue
            except Exception:
                continue
            if name == "transition_support_pcd":
                fresh_fn = getattr(self.mapper, "_transition_fresh", None)
                try:
                    if not callable(fresh_fn) or not fresh_fn():
                        continue
                except Exception:
                    continue
            seen.add(id(cloud))
            clouds.append((name, cloud))
        return clouds

    def _candidate_has_body_clearance(
        self,
        point: np.ndarray,
        obstacle_tree=None,
    ) -> bool:
        obstacle_pcd = getattr(self.mapper, "obstacle_pcd", None)
        if obstacle_pcd is None or obstacle_pcd.is_empty():
            return True
        try:
            tree = obstacle_tree
            if tree is None:
                tree = o3d.geometry.KDTreeFlann(obstacle_pcd.to_legacy())
            radius = float(
                os.environ.get("GROUNDINGVLN_PROJECTION_FALLBACK_CLEARANCE_RADIUS", "0.12")
            )
            for body_height in (0.35, 0.70):
                query = np.asarray(point, dtype=np.float64).copy()
                query[2] += body_height
                count, _, _ = tree.search_radius_vector_3d(query, radius)
                if count > 0:
                    return False
        except Exception:
            logging.exception("projection fallback body-clearance lookup failed")
            return False
        return True

    def _has_navigable_ground_support(self, point: Any) -> bool:
        """Validate a projected/snapped target against actual walkable support."""
        try:
            target = np.asarray(point, dtype=np.float32).reshape(-1)
            if target.size < 3 or not np.all(np.isfinite(target[:3])):
                return False
            if not self.projection_ground_support_check:
                # Explicit ablation only: keep finite-value validation but
                # bypass point-density, height and body-clearance gates.
                return True
            xy_radius = float(os.environ.get("GROUNDINGVLN_PROJECTION_SUPPORT_XY_RADIUS", "0.28"))
            z_tolerance = float(os.environ.get("GROUNDINGVLN_PROJECTION_SUPPORT_Z_TOL", "0.28"))
            min_points = int(os.environ.get("GROUNDINGVLN_PROJECTION_SUPPORT_MIN_POINTS", "3"))
            for _, cloud in self._projection_navigation_clouds():
                points = cloud.point.positions.cpu().numpy()
                dxy2 = np.sum((points[:, :2] - target[None, :2]) ** 2, axis=1)
                supported = (dxy2 <= xy_radius**2) & (
                    np.abs(points[:, 2] - target[2]) <= z_tolerance
                )
                if np.count_nonzero(supported) >= min_points:
                    return self._candidate_has_body_clearance(target[:3])
        except Exception:
            logging.exception("projected target support validation failed")
        return False

    def _nearest_navigable_point_for_unprojectable_target(
        self,
        point_2d,
        bottom_center: bool = False,
    ) -> Optional[np.ndarray]:
        """Pick supported ground with body clearance along a target-view XY ray."""
        ray = self._camera_ray_direction_from_point_2d(
            point_2d,
            bottom_center=bottom_center,
        )
        if ray is None:
            return None
        ray_xy = np.asarray(ray[:2], dtype=np.float32)
        ray_xy_norm = float(np.linalg.norm(ray_xy))
        if not np.isfinite(ray_xy_norm) or ray_xy_norm <= 1e-6:
            return None
        ray_xy /= ray_xy_norm

        origin_xy = np.asarray(self.mapper.current_position[:2], dtype=np.float32)
        agent_foot_z = float(self.mapper.current_position[2] + self.mapper.initial_floor_height)
        min_forward = max(
            float(self._min_move_target_distance) + 0.12,
            float(os.environ.get("GROUNDINGVLN_PROJECTION_FALLBACK_MIN_FORWARD", "0.55")),
        )
        max_forward = max(
            min_forward + 0.1,
            float(
                os.environ.get(
                    "GROUNDINGVLN_PROJECTION_FALLBACK_MAX_FORWARD",
                    str(max(2.5, float(self._max_vlm_decision_move_distance))),
                )
            ),
        )
        base_corridor = float(os.environ.get("GROUNDINGVLN_PROJECTION_FALLBACK_RAY_WIDTH", "0.38"))
        angular_tolerance = math.radians(
            float(os.environ.get("GROUNDINGVLN_PROJECTION_FALLBACK_RAY_ANGLE_DEG", "18.0"))
        )
        preferred_range = None
        if not bottom_center and getattr(
            getattr(self, "_geometry_backend", None), "prefer_projected_floor_range", False
        ):
            hit = self._project_point_2d_to_world(point_2d)
            if hit is not None and abs(float(hit[2]) - agent_foot_z) <= 0.20:
                distance = float(np.dot(hit[:2] - origin_xy, ray_xy))
                if min_forward <= distance <= max_forward:
                    preferred_range = distance

        low_z = agent_foot_z - float(
            os.environ.get("GROUNDINGVLN_PROJECTION_FALLBACK_DOWN_Z", "0.35")
        )
        high_z = agent_foot_z + float(
            os.environ.get("GROUNDINGVLN_PROJECTION_FALLBACK_UP_Z", "0.35")
        )
        fresh_fn = getattr(self.mapper, "_transition_fresh", None)
        transition_height = getattr(self.mapper, "transition_target_height", None)
        try:
            if callable(fresh_fn) and fresh_fn() and transition_height is not None:
                low_z = min(low_z, float(transition_height) - 0.35)
                high_z = max(high_z, float(transition_height) + 0.35)
        except Exception:
            pass

        obstacle_tree = None
        obstacle_pcd = getattr(self.mapper, "obstacle_pcd", None)
        if obstacle_pcd is not None and not obstacle_pcd.is_empty():
            try:
                obstacle_tree = o3d.geometry.KDTreeFlann(obstacle_pcd.to_legacy())
            except Exception:
                logging.exception("projection fallback obstacle index construction failed")
                return None

        # Prefer current-view support.  Only consult accumulated global points
        # when the current frame has no usable ground on the requested ray.
        for cloud_name, cloud in self._projection_navigation_clouds():
            try:
                points = cloud.point.positions.cpu().numpy()
            except Exception:
                logging.exception("navigable point lookup for projection fallback failed")
                continue
            if points.size == 0:
                continue

            vec_xy = points[:, :2] - origin_xy[None, :]
            forward = vec_xy @ ray_xy
            lateral_vec = vec_xy - forward[:, None] * ray_xy[None, :]
            lateral = np.linalg.norm(lateral_vec, axis=1)
            corridor = np.maximum(
                base_corridor,
                np.maximum(forward, 0.0) * math.tan(angular_tolerance),
            )
            mask = (
                (forward >= min_forward)
                & (forward <= max_forward)
                & (lateral <= corridor)
                & (points[:, 2] >= low_z)
                & (points[:, 2] <= high_z)
            )
            indices = np.where(mask)[0]
            if indices.size == 0:
                continue

            lateral_penalty = 2.5 * lateral[indices]
            max_clearance_checks = int(
                os.environ.get("GROUNDINGVLN_PROJECTION_FALLBACK_CLEARANCE_CANDIDATES", "64")
            )

            def first_clear(cost):
                for idx in indices[np.argsort(cost)[:max_clearance_checks]]:
                    candidate = points[idx, :3].astype(np.float32)
                    if self._candidate_has_body_clearance(candidate, obstacle_tree=obstacle_tree):
                        return candidate
                return None

            if preferred_range is not None:
                # A point with body clearance can still be behind a barrier.
                # Check a bounded set of approach distances before the usual near fallback.
                checked = set()
                for fraction in (1.0, 0.75, 0.50):
                    reach = max(min_forward, fraction * preferred_range)
                    candidate = first_clear(np.abs(forward[indices] - reach) + lateral_penalty)
                    if candidate is None:
                        break
                    key = tuple(candidate)
                    if key in checked:
                        continue
                    checked.add(key)
                    snapped = self._nearest_navigable_point(candidate)
                    if np.linalg.norm(snapped - candidate) > 0.20:
                        continue
                    path = self.mapper.plan_path_to_target_naive(snapped)
                    if path is None or len(path) <= 1:
                        path = self.mapper.plan_path_to_target(snapped, use_waypoint_buffer=False)
                    if path is not None and len(path) > 1:
                        return candidate
            candidate = first_clear(forward[indices] + lateral_penalty)
            if candidate is not None:
                logging.debug("projection fallback selected near ground from %s", cloud_name)
                return candidate
        return None

    @staticmethod
    def _depth_at(depth: np.ndarray, px: int, py: int, radius: int = 3) -> Optional[float]:
        d = float(depth[py, px])
        if np.isfinite(d) and d > 0:
            return d
        y0, y1 = max(0, py - radius), min(depth.shape[0], py + radius + 1)
        x0, x1 = max(0, px - radius), min(depth.shape[1], px + radius + 1)
        patch = depth[y0:y1, x0:x1]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if valid.size == 0:
            return None
        return float(np.median(valid))

    def _target_same_floor_height_tolerance(self) -> float:
        """Return the vertical tolerance used to classify a target as local.

        Simulator geometry has a stable vertical frame, whereas monocular
        depth and visual SLAM can accumulate substantially more scale and
        vertical-pose noise.  Keep the original 10 cm behavior for Habitat
        geometry and use 40 cm while the independent SLAM geometry adapter is
        active.  The existing environment variable remains an explicit
        override for controlled ablations.
        """

        default_tolerance = 0.40 if getattr(self, "estimated_geometry", False) else 0.10
        raw_tolerance = os.environ.get(
            "GROUNDINGVLN_TARGET_SAME_FLOOR_HEIGHT_TOL",
            str(default_tolerance),
        )
        try:
            tolerance = float(raw_tolerance)
        except (TypeError, ValueError):
            tolerance = default_tolerance
        if not np.isfinite(tolerance):
            tolerance = default_tolerance
        return max(0.0, tolerance)

    def _nearest_navigable_point(self, target_world: np.ndarray) -> np.ndarray:
        if (
            getattr(self.mapper, "navigable_pcd", None) is None
            or self.mapper.navigable_pcd.is_empty()
        ):
            return np.asarray(target_world, dtype=np.float32)
        try:
            pts = self.mapper.navigable_pcd.point.positions.cpu().numpy()
            if pts.size == 0:
                return np.asarray(target_world, dtype=np.float32)
            target = np.asarray(target_world, dtype=np.float32)
            max_snap_dz = float(os.environ.get("GROUNDINGVLN_TARGET_SNAP_MAX_DZ", "1.50"))
            transition_target_height = getattr(self.mapper, "transition_target_height", None)
            transition_fresh_fn = getattr(self.mapper, "_transition_fresh", None)
            transition_is_fresh = bool(callable(transition_fresh_fn) and transition_fresh_fn())
            # A depth hit already on the agent's current floor must not be
            # pulled toward a stale/adjacent stair landing merely because its
            # height happens to lie within the broad transition endpoint
            # window.  Episode 929 selected valid bedroom floor 1 m ahead, but
            # the active descending-stair transition excluded that floor and
            # snapped the target back to a landing sample under the agent.
            # Keep all transition-specific target preferences for genuine
            # cross-height points only.
            agent_foot_z = float(self.mapper.current_position[2] + self.mapper.initial_floor_height)
            same_floor_height_tolerance = self._target_same_floor_height_tolerance()
            target_is_same_floor = bool(
                abs(float(target[2]) - agent_foot_z) < same_floor_height_tolerance
            )
            use_transition_target_bias = bool(transition_is_fresh and not target_is_same_floor)
            target_level_tolerance = float(
                os.environ.get("GROUNDINGVLN_TARGET_TRANSITION_LEVEL_TOL", "0.32")
            )

            # A valid depth hit on an already-confirmed tread must remain local
            # to that image ray.  Previously the broad landing preference below
            # could drag such a point more than three metres around a curved
            # flight to an occluded platform behind a wall (ep328 step 13).
            # Preserve the local tread hit first; the wide landing recovery is
            # only for genuinely unsupported depth hits beyond a visible
            # landing boundary.
            transition_support_pcd = getattr(self.mapper, "transition_support_pcd", None)
            if (
                use_transition_target_bias
                and transition_support_pcd is not None
                and not transition_support_pcd.is_empty()
            ):
                support_points = transition_support_pcd.point.positions.cpu().numpy()
                support_dxy2 = np.sum(
                    (support_points[:, :2] - target[None, :2]) ** 2,
                    axis=1,
                )
                support_dz = np.abs(support_points[:, 2] - target[2])
                direct_support_mask = (
                    support_dxy2
                    <= float(os.environ.get("GROUNDINGVLN_TARGET_DIRECT_STAIR_SNAP_XY", "0.35"))
                    ** 2
                ) & (
                    support_dz
                    <= float(os.environ.get("GROUNDINGVLN_TARGET_DIRECT_STAIR_SNAP_Z", "0.30"))
                )
                direct_support_indices = np.where(direct_support_mask)[0]
                if direct_support_indices.size:
                    direct_score = (
                        support_dxy2[direct_support_indices]
                        + 4.0 * support_dz[direct_support_indices] ** 2
                    )
                    for order_index in np.argsort(direct_score)[:64]:
                        support_index = int(direct_support_indices[int(order_index)])
                        candidate = support_points[support_index]
                        if self._candidate_has_body_clearance(candidate):
                            return candidate.astype(np.float32)

            # When the model explicitly selects the opposite landing, prefer
            # confirmed landing points before the denser last tread.  Otherwise
            # a smaller XY distance can pull the target one riser too low.
            landing_pcd = getattr(self.mapper, "landing_pcd", None)
            if (
                use_transition_target_bias
                and transition_target_height is not None
                and abs(float(target[2]) - float(transition_target_height)) <= 0.50
                and landing_pcd is not None
                and not landing_pcd.is_empty()
            ):
                landing_points = landing_pcd.point.positions.cpu().numpy()
                landing_dxy2 = np.sum((landing_points[:, :2] - target[None, :2]) ** 2, axis=1)
                landing_dz = np.abs(landing_points[:, 2] - target[2])
                # Depth at a stair/landing boundary is often read from the
                # floor or wall behind the intended pixel.  A correct semantic
                # target can therefore project 2--3 m beyond the visible top
                # platform (ep1235 steps 23/24).  Once its height matches the
                # fresh transition endpoint, search the already-confirmed
                # landing over a wider XY radius.  This does not relax normal
                # target snapping and cannot select arbitrary high furniture:
                # candidates still have to belong to ``landing_pcd``, match
                # the transition height and pass body-clearance checks below.
                transition_landing_snap_radius = float(
                    os.environ.get("GROUNDINGVLN_TARGET_TRANSITION_LANDING_SNAP_XY", "3.5")
                )
                landing_mask = (landing_dxy2 <= transition_landing_snap_radius**2) & (
                    np.abs(landing_points[:, 2] - float(transition_target_height))
                    <= target_level_tolerance
                )
                # A large landing snap is allowed only along the currently
                # selected image ray and only while the landing sample is
                # depth-visible in one of the current panels.  Persistent map
                # memory may legitimately contain platforms behind walls, but
                # those platforms must never replace a target selected on a
                # different, visible staircase.
                visible_ray_mask = np.zeros(landing_points.shape[0], dtype=bool)
                current_panels = list(getattr(self, "_current_panels", []) or [])
                target_delta = target[:2] - np.asarray(
                    self.mapper.current_position[:2], dtype=np.float32
                )
                target_delta_norm = float(np.linalg.norm(target_delta))
                if current_panels and target_delta_norm > 1e-6:
                    current_frame = {"panels": current_panels}
                    min_ray_cosine = math.cos(
                        math.radians(
                            float(
                                os.environ.get(
                                    "GROUNDINGVLN_TARGET_LANDING_SNAP_RAY_ANGLE_DEG", "30.0"
                                )
                            )
                        )
                    )
                    for candidate_index in np.where(landing_mask)[0]:
                        candidate = landing_points[int(candidate_index)]
                        candidate_delta = candidate[:2] - np.asarray(
                            self.mapper.current_position[:2], dtype=np.float32
                        )
                        candidate_norm = float(np.linalg.norm(candidate_delta))
                        if candidate_norm <= 1e-6:
                            continue
                        ray_cosine = float(
                            np.dot(
                                target_delta / target_delta_norm,
                                candidate_delta / candidate_norm,
                            )
                        )
                        if ray_cosine < min_ray_cosine:
                            continue
                        if (
                            self._project_world_to_stitched(
                                candidate,
                                current_frame,
                                check_occlusion=True,
                            )
                            is None
                        ):
                            continue
                        visible_ray_mask[int(candidate_index)] = True
                landing_mask &= visible_ray_mask
                if np.any(landing_mask):
                    landing_indices = np.where(landing_mask)[0]
                    # Prefer a point with body clearance over the geometrically
                    # closest platform edge.  In ep1235 the old XY/Z score
                    # snapped to a landing sample beside the metal railing;
                    # A* then rejected only its final edge because obstacle
                    # points existed 0.4/0.8 m above that sample.  The landing
                    # remains confirmed walkable support, but the selected
                    # standing point must also be clear at body height.
                    obstacle_pcd = getattr(self.mapper, "obstacle_pcd", None)
                    if obstacle_pcd is not None and not obstacle_pcd.is_empty():
                        try:
                            obstacle_tree = o3d.geometry.KDTreeFlann(obstacle_pcd.to_legacy())
                            clearance_radius = float(
                                os.environ.get("GROUNDINGVLN_TARGET_SNAP_CLEARANCE_RADIUS", "0.10")
                            )
                            clear_indices = []
                            for candidate_index in landing_indices:
                                candidate = landing_points[candidate_index]
                                blocked = False
                                for body_height in (0.4, 0.8):
                                    body_point = candidate.astype(np.float64).copy()
                                    body_point[2] += body_height
                                    count, _, _ = obstacle_tree.search_radius_vector_3d(
                                        body_point, clearance_radius
                                    )
                                    if count > 0:
                                        blocked = True
                                        break
                                if not blocked:
                                    clear_indices.append(int(candidate_index))
                            if clear_indices:
                                landing_indices = np.asarray(clear_indices, dtype=np.int64)
                        except Exception:
                            logging.exception("landing target body-clearance lookup failed")
                    height_weight = float(
                        os.environ.get("GROUNDINGVLN_TARGET_SNAP_Z_WEIGHT", "4.0")
                    )
                    landing_score = (
                        landing_dxy2[landing_indices]
                        + height_weight * landing_dz[landing_indices] ** 2
                    )
                    landing_idx = int(landing_indices[int(np.argmin(landing_score))])
                    if float(landing_dz[landing_idx]) <= max_snap_dz:
                        return landing_points[landing_idx].astype(np.float32)

            # The selected pixel may describe the final landing before that
            # landing has enough visible geometry to be confirmed.  In that
            # case its projected depth can lie far beyond the currently known
            # stair endpoint.  Do not drive directly toward that unsupported
            # point.  Stage the move at the highest/lowest support currently
            # confirmed in the active direction; the next view can then reveal
            # the remaining flight and update ``transition_target_height``.
            transition_direction = int(getattr(self.mapper, "transition_direction", 0))
            if (
                use_transition_target_bias
                and transition_target_height is not None
                and transition_direction != 0
            ):
                foot_z = float(self.mapper.current_position[2] + self.mapper.initial_floor_height)
                target_beyond_endpoint = transition_direction * (
                    float(target[2]) - float(transition_target_height)
                )
                endpoint_ahead = transition_direction * (float(transition_target_height) - foot_z)
                stage_margin = float(
                    os.environ.get("GROUNDINGVLN_TARGET_TRANSITION_STAGE_MARGIN", "0.25")
                )
                if target_beyond_endpoint >= stage_margin and endpoint_ahead >= 0.08:
                    support_pcd = getattr(self.mapper, "transition_support_pcd", None)
                    if support_pcd is not None and not support_pcd.is_empty():
                        support_points = support_pcd.point.positions.cpu().numpy()
                        support_level_error = np.abs(
                            support_points[:, 2] - float(transition_target_height)
                        )
                        support_agent_dxy = np.linalg.norm(
                            support_points[:, :2] - self.mapper.current_position[None, :2],
                            axis=1,
                        )
                        support_mask = (
                            (support_level_error <= target_level_tolerance)
                            & (transition_direction * (support_points[:, 2] - foot_z) >= 0.05)
                            & (
                                support_agent_dxy
                                <= float(
                                    os.environ.get(
                                        "GROUNDINGVLN_TARGET_TRANSITION_STAGE_MAX_XY", "3.5"
                                    )
                                )
                            )
                        )
                        support_indices = np.where(support_mask)[0]
                        if support_indices.size:
                            # Prefer the part of the confirmed endpoint nearest
                            # the intended image ray, then remove railing/wall
                            # samples without weakening the planner's normal
                            # edge collision checks.
                            obstacle_pcd = getattr(self.mapper, "obstacle_pcd", None)
                            if obstacle_pcd is not None and not obstacle_pcd.is_empty():
                                try:
                                    obstacle_tree = o3d.geometry.KDTreeFlann(
                                        obstacle_pcd.to_legacy()
                                    )
                                    clearance_radius = float(
                                        os.environ.get(
                                            "GROUNDINGVLN_TARGET_SNAP_CLEARANCE_RADIUS",
                                            "0.10",
                                        )
                                    )
                                    clear_indices = []
                                    for candidate_index in support_indices:
                                        candidate = support_points[candidate_index]
                                        blocked = False
                                        for body_height in (0.4, 0.8):
                                            body_point = candidate.astype(np.float64).copy()
                                            body_point[2] += body_height
                                            count, _, _ = obstacle_tree.search_radius_vector_3d(
                                                body_point,
                                                clearance_radius,
                                            )
                                            if count > 0:
                                                blocked = True
                                                break
                                        if not blocked:
                                            clear_indices.append(int(candidate_index))
                                    if clear_indices:
                                        support_indices = np.asarray(clear_indices, dtype=np.int64)
                                except Exception:
                                    logging.exception(
                                        "transition stage body-clearance lookup failed"
                                    )
                            support_target_dxy2 = np.sum(
                                (support_points[:, :2] - target[None, :2]) ** 2,
                                axis=1,
                            )
                            stage_score = (
                                support_target_dxy2[support_indices]
                                + 4.0 * support_level_error[support_indices] ** 2
                            )
                            stage_idx = int(support_indices[int(np.argmin(stage_score))])
                            return support_points[stage_idx].astype(np.float32)

            dxy2 = np.sum((pts[:, :2] - target[None, :2]) ** 2, axis=1)
            dz = np.abs(pts[:, 2] - target[2])
            nearby = dxy2 <= (1.5**2)
            if not np.any(nearby):
                return target
            candidate_mask = nearby
            if use_transition_target_bias and transition_target_height is not None:
                if abs(float(target[2]) - float(transition_target_height)) <= 0.50:
                    same_transition_level = nearby & (
                        np.abs(pts[:, 2] - float(transition_target_height))
                        <= target_level_tolerance
                    )
                    if np.any(same_transition_level):
                        candidate_mask = same_transition_level
            indices = np.where(candidate_mask)[0]
            height_weight = float(os.environ.get("GROUNDINGVLN_TARGET_SNAP_Z_WEIGHT", "4.0"))
            score = dxy2[indices] + height_weight * (dz[indices] ** 2)
            idx = int(indices[int(np.argmin(score))])
            nearest = pts[idx].astype(np.float32)
            if float(dz[idx]) <= max_snap_dz:
                return nearest
        except Exception:
            logging.exception("nearest navigable lookup failed")
        return np.asarray(target_world, dtype=np.float32)

    def _fallback_after_failure(self, record: Dict[str, Any], reason: str) -> PolarAction:
        record["planning_status"] = {"status": "fallback", "reason": reason}
        if reason in {"parse_failed", "target_projection_failed", "path_planning_failed"}:
            self._record_control_flow_failure(record, reason)
        self._need_restore_heading = False
        if reason not in {"parse_failed", "target_projection_failed", "path_planning_failed"}:
            self._consecutive_plan_failures += 1
        fail_count = max(self._consecutive_parse_failures, self._consecutive_plan_failures)
        if fail_count >= self._max_consecutive_failures:
            error_details = {
                "type": "controlled_navigation_failure",
                "reason": str(reason),
                "step": record.get("step"),
                "failure_count": int(fail_count),
                "max_consecutive_failures": int(self._max_consecutive_failures),
                "consecutive_parse_failures": int(self._consecutive_parse_failures),
                "consecutive_plan_failures": int(self._consecutive_plan_failures),
                "consecutive_direct_moves": int(self._consecutive_direct_moves),
                "target_world_position": self._debug_vector(self.target_world_position),
            }
            recovery_queued = self._queue_error_backtrack(
                terminal_error_reason=str(reason),
                error_details=error_details,
            )
            if recovery_queued:
                record["planning_status"] = {
                    "status": "error_backtrack_queued",
                    "reason": str(reason),
                    "recovery": "automatic_backtrack",
                    "failure_count": int(fail_count),
                }
                record["executed_action"] = {
                    "type": "null",
                    "reason": "error_backtrack_queued",
                }
                return PolarAction.null
            self.error = True
            self.error_reason = str(reason)
            self.error_details = error_details
            self.first_stop = True
            self.second_stop = True
            record["executed_action"] = {"type": "stop", "reason": reason}
            return PolarAction.stop
        if reason == "path_planning_failed" and self._reselect_failed_local_plan(record):
            return PolarAction.null
        if reason == "path_planning_failed":
            scan = self._alternate_scan_after_reversed_blocked_edge_turn(record)
            if scan is not None:
                return scan
        record["executed_action"] = {"type": "turn", "direction": "right", "reason": reason}
        return PolarAction(r=0, theta=-self.turn_angle_rad, type="turn")

    def _alternate_scan_after_reversed_blocked_edge_turn(
        self, record: Dict[str, Any]
    ) -> Optional[PolarAction]:
        """Break an in-place fallback/reversal loop on a confirmed blocked edge."""
        if (
            not getattr(self, "_scan_after_reversed_blocked_edge_turn", False)
            or not self._geometry_backend.current_frame_tracked
        ):
            return None
        field = "failed_path_edge_direct_fallback_rejection"
        marker = "blocked_edge_recovery_scan"
        veto = record.get(field) or {}
        edge = (veto.get("blocked_by") or {}).get("edge_id")
        if not edge or veto.get("reason") != "runtime_failed_edge_blocked":
            return None
        step = int(record["step"])
        recent = {
            row["step"]: row
            for row in self.vlm_responses[-8:]
            if row.get("source") == "vlm" and row["step"] in (step - 2, step - 1)
        }
        initial = recent.get(step - 2, {})
        previous = initial.get(field) or {}
        initial_action = initial.get("executed_action") or {}
        undo_action = recent.get(step - 1, {}).get("executed_action") or {}
        if (
            (previous.get("blocked_by") or {}).get("edge_id") != edge
            or marker in initial
            or initial_action.get("type") != "turn"
            or initial_action.get("direction") != "right"
            or initial_action.get("reason") != "path_planning_failed"
            or undo_action.get("type") != "turn"
            or undo_action.get("direction") != "left"
            or abs(float(undo_action.get("theta") or 0.0) - self.turn_angle_rad)
            > math.radians(10.0)
        ):
            return None
        start = np.asarray(veto.get("candidate_start"), dtype=np.float64)
        former = np.asarray(previous.get("candidate_start"), dtype=np.float64)
        if (
            start.shape != (3,)
            or former.shape != (3,)
            or not np.isfinite(start).all()
            or not np.isfinite(former).all()
            or np.linalg.norm(start - former) > 0.20
        ):
            return None
        for row in self.vlm_responses:
            scanned = row.get(marker)
            if (
                scanned
                and scanned["edge_id"] == edge
                and np.linalg.norm(start - np.asarray(scanned["position"])) <= 0.20
            ):
                return None

        theta = min(self.turn_angle_rad * 0.5, math.radians(45.0))
        action = PolarAction(r=0.0, theta=theta, type="turn")
        record[marker] = {
            "edge_id": edge,
            "position": start.tolist(),
            "previous_veto_step": step - 2,
            "reversed_turn_step": step - 1,
            "turn_deg": math.degrees(theta),
        }
        record["executed_action"] = {
            **self._polar_action_to_dict(action),
            "direction": "left",
            "reason": "repeated_blocked_edge",
        }
        self._navigation_feedback = (
            "The same route stayed blocked after returning to the prior heading. "
            "Use this new view to choose a different reachable approach."
        )
        return action

    def _reselect_failed_local_plan(self, record: Dict[str, Any]) -> bool:
        """Retry a rejected local route from the current image before turning."""
        if (
            not getattr(self, "_failed_plan_reselect_enabled", False)
            or not self._geometry_backend.current_frame_tracked
        ):
            return False
        recent = self._failed_plan_reselect_positions
        position = np.asarray(self.curr_obs["agent_state"].position, dtype=np.float32)
        if (
            len(recent) >= 4
            or not np.isfinite(position).all()
            or any(
                np.linalg.norm(position[[0, 2]] - old[[0, 2]]) < 0.45
                and abs(float(position[1] - old[1])) < 0.30
                for old in recent
            )
        ):
            return False
        recent.append(position.copy())
        self._navigation_feedback = (
            "The local map could not find a traversable route to your previous move target. "
            "From the current view, choose a different visible patch of reachable floor "
            "that advances the same instruction, or turn to reveal another approach."
        )
        record["planning_status"] = {
            "status": "failed_local_plan_reselect",
            "reason": "path_planning_failed",
            "reselect_vlm": True,
            "recovery": "request_vlm_reselect",
            "recovery_attempt": len(recent),
        }
        record["executed_action"] = None
        return True

    @staticmethod
    def _turn_direction(action: Dict[str, Any], pred: Dict[str, Any]) -> str:
        direction = (
            str(action.get("direction", "")).strip().lower() if isinstance(action, dict) else ""
        )
        if direction in {"left", "right", "around"}:
            return direction
        if direction in {"back", "backward", "backwards"}:
            return "around"

        text = json.dumps(action, ensure_ascii=False).lower()
        text += " " + str((pred.get("target_point") or {}).get("label", "")).lower()
        if "around" in text or "opposite direction" in text or "turn back" in text:
            return "around"
        if "left" in text:
            return "left"
        if "right" in text:
            return "right"
        return "right"

    def _restore_heading_action(self, step: Optional[int] = None) -> Optional[PolarAction]:
        if not self._restore_heading_enabled or not self._need_restore_heading:
            return None

        curr_yaw = self._get_agent_yaw()
        delta = -self._normalize_angle(self._heading_before_nav - curr_yaw)
        threshold = float(self._restore_heading_threshold_rad)
        self._need_restore_heading = False
        if abs(delta) <= threshold:
            return None

        theta = math.copysign(abs(delta) - threshold, delta)
        if abs(theta) >= math.radians(18.0):
            evidence = self._lateral_path_heading_evidence()
            if evidence is not None:
                self.vlm_responses.append(
                    {
                        "step": step,
                        "source": "lateral_path_heading",
                        "planning_status": {
                            "status": "retained_heading_after_lateral_move",
                            "omitted_restore_deg": math.degrees(theta),
                            **evidence,
                        },
                        "executed_action": None,
                    }
                )
                return None
        return PolarAction(r=0, theta=float(theta), type="turn")

    def _lateral_path_heading_evidence(self) -> Optional[Dict[str, float]]:
        if (
            not getattr(self, "_retain_lateral_path_heading", False)
            or not self._geometry_backend.current_frame_tracked
            or not self._target_pose_history
            or self.mapper._transition_fresh()
        ):
            return None
        move_start = self._target_pose_history[-1]
        displacement = self.mapper.current_position - move_start["agent_position"]
        distance = float(np.linalg.norm(displacement[:2]))
        arc = self._motion_since_last_vlm_distance_m
        if (
            not np.isfinite(displacement).all()
            or not np.isfinite(arc)
            or distance < 0.75
            or abs(float(displacement[2])) > 0.22
            or arc <= 0.0
            or distance < 0.82 * arc
        ):
            return None

        direction = displacement[:2] / distance
        start_forward = -move_start["agent_rotation"][:2, 2]
        end_forward = -self.mapper.current_rotation[:2, 2]
        start_length, end_length = np.linalg.norm(start_forward), np.linalg.norm(end_forward)
        if start_length <= 1e-6 or end_length <= 1e-6:
            return None
        start_alignment = float(np.dot(start_forward, direction) / start_length)
        end_alignment = float(np.dot(end_forward, direction) / end_length)
        if not (start_alignment <= 0.5 and end_alignment >= math.cos(math.radians(25.0))):
            return None
        return {
            "displacement_m": distance,
            "path_length_m": arc,
            "start_alignment_cosine": start_alignment,
            "end_alignment_cosine": end_alignment,
        }

    def _get_agent_yaw(self) -> float:
        rotation = np.asarray(self.mapper.current_rotation, dtype=np.float32)
        return float(np.arctan2(rotation[1, 0], rotation[0, 0]))

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        return float((float(angle) + np.pi) % (2 * np.pi) - np.pi)

    def _path_requires_vertical_waypoint_tracking(self) -> bool:
        """Whether path following must enforce each waypoint's height.

        Same-floor RGB-D targets often sit several centimetres below the
        simulator's navmesh surface.  The naive planner linearly interpolates
        that target Z across every path point, so requiring a 10 cm 3-D match
        can leave an already reached waypoint in the queue (ep9/ep38).  Height
        remains essential for a confirmed stair transition or any target on a
        clearly different floor; ordinary same-floor paths are controlled in
        XY and retain all normal collision checks from planning.
        """
        target = getattr(self, "target_world_position", None)
        if target is None:
            return False
        try:
            target = np.asarray(target, dtype=np.float32).reshape(-1)
            if target.size < 3 or not np.all(np.isfinite(target[:3])):
                return False

            transition_goal_fn = getattr(self.mapper, "_is_transition_goal", None)
            if callable(transition_goal_fn) and transition_goal_fn(target[:3]):
                return True

            # The active floor follows the feet on every mapper update.  The
            # committed landing height may intentionally lag during a descent;
            # using it here would misclassify an ordinary lower-floor path as a
            # cross-floor path even after the agent has already arrived there.
            floor_reference = getattr(
                self.mapper,
                "floor_height",
                getattr(self.mapper, "last_floor_height", None),
            )
            if floor_reference is None or not np.isfinite(float(floor_reference)):
                return False
            cross_height = float(os.environ.get("GROUNDINGVLN_WAYPOINT_CROSS_FLOOR_HEIGHT", "0.35"))
            return abs(float(target[2]) - float(floor_reference)) > cross_height
        except Exception:
            return False

    @staticmethod
    def _same_failed_path_edge_attempt(
        previous: Dict[str, Any],
        current: Dict[str, Any],
    ) -> bool:
        try:
            prev_start = np.asarray(previous["start"], dtype=np.float32)[:2]
            prev_end = np.asarray(previous["end"], dtype=np.float32)[:2]
            curr_start = np.asarray(current["start"], dtype=np.float32)[:2]
            curr_end = np.asarray(current["end"], dtype=np.float32)[:2]
            prev_vec = prev_end - prev_start
            curr_vec = curr_end - curr_start
            prev_len = float(np.linalg.norm(prev_vec))
            curr_len = float(np.linalg.norm(curr_vec))
            if prev_len < 0.05 or curr_len < 0.05:
                return False
            direction_cos = float(np.dot(prev_vec, curr_vec) / (prev_len * curr_len))
            return bool(
                direction_cos >= math.cos(math.radians(20.0))
                and float(np.linalg.norm(prev_start - curr_start)) <= 0.25
            )
        except Exception:
            return False

    def _observe_path_edge_execution(
        self,
        *,
        attempt: Optional[Dict[str, Any]],
        action: PolarAction,
        actual_step_distance: float,
        step: Optional[int],
    ) -> Optional[Dict[str, Any]]:
        """Convert repeated simulator clipping into a persistent A* edge veto."""

        if (
            not isinstance(attempt, dict)
            or action.type != "move_forward"
            or not getattr(self, "_failed_path_edge_blocking", True)
        ):
            return None
        commanded = max(0.0, float(getattr(action, "r", 0.0) or 0.0))
        actual = max(0.0, float(actual_step_distance))
        if commanded < self._failed_path_edge_min_command_m:
            self._failed_path_edge_candidate = None
            return None
        progress_limit = max(
            self._failed_path_edge_max_progress_m,
            commanded * self._failed_path_edge_max_progress_ratio,
        )
        if actual > progress_limit:
            self._failed_path_edge_candidate = None
            return None

        candidate = self._failed_path_edge_candidate
        if isinstance(candidate, dict) and self._same_failed_path_edge_attempt(candidate, attempt):
            confirmations = int(candidate.get("confirmations", 1)) + 1
        else:
            candidate = {
                "start": np.asarray(attempt["start"], dtype=np.float32).copy(),
                "end": np.asarray(attempt["end"], dtype=np.float32).copy(),
            }
            confirmations = 1
        candidate.update(
            {
                "confirmations": confirmations,
                "last_step": None if step is None else int(step),
                "last_commanded_distance_m": commanded,
                "last_actual_distance_m": actual,
            }
        )
        self._failed_path_edge_candidate = candidate
        if confirmations < self._failed_path_edge_confirmations:
            return None

        edge = self.mapper.block_failed_path_edge(
            candidate["start"],
            candidate["end"],
            radius=self._failed_path_edge_radius_m,
            max_length=self._failed_path_edge_length_m,
            metadata={
                "reason": "repeated_motion_clipping",
                "step": None if step is None else int(step),
                "confirmations": int(confirmations),
                "commanded_distance_m": commanded,
                "actual_distance_m": actual,
            },
        )
        self._failed_path_edge_candidate = None
        if edge is None:
            return None

        event = {
            "status": "failed_path_edge_blocked",
            "reason": "repeated_motion_clipping",
            "confirmations": int(confirmations),
            "confirmation_threshold": int(self._failed_path_edge_confirmations),
            "commanded_distance_m": commanded,
            "actual_distance_m": actual,
            "progress_ratio": actual / max(commanded, 1e-6),
            "progress_limit_m": float(progress_limit),
            "blocked_edge": edge,
            "blocked_edge_count": int(len(self.mapper.failed_path_edges)),
        }
        if "motion_source" in attempt:
            event["motion_source"] = attempt["motion_source"]
        replan = self._replan_around_failed_path_edge()
        if replan is not None:
            event["endpoint_replan"] = replan
        self._failed_path_edge_events.append(dict(event))
        if not (replan and replan["accepted"]):
            self._clear_failed_local_path()

        for record in reversed(self.vlm_responses):
            if record.get("step") != step:
                continue
            if record.get("source") not in {"vlm", "vlm_reselect", "path_follow"}:
                continue
            record["failed_path_edge_block"] = dict(event)
            break
        audit_record = {
            "step": None if step is None else int(step),
            "source": "path_edge_blocker",
            "prediction_text": None,
            "prediction_json": None,
            "parse_error": None,
            "target_world_position": (
                [float(value) for value in np.asarray(self.target_world_position)[:3]]
                if self.target_world_position is not None
                else None
            ),
            "planning_status": dict(event),
            "executed_action": self._polar_action_to_dict(action),
        }
        self.vlm_responses.append(audit_record)
        self.last_vlm_response = json.dumps(audit_record, ensure_ascii=False)
        return event

    def _clear_failed_local_path(self) -> None:
        self.current_path = []
        self._clear_habitat_spf_goal("failed_path_edge")
        self._current_path_vertical_tracking = False
        self._path_follow_override = None
        self._need_restore_heading = False
        self._active_owner_decision_id = None
        self._active_plan_id = None
        self._navigation_feedback = (
            "The previous planned edge was physically blocked. Choose a "
            "different route around the obstacle and do not retry the same "
            "narrow passage."
        )

    def _replan_around_failed_path_edge(self) -> Optional[Dict[str, Any]]:
        if (
            not getattr(self, "_replan_blocked_path_endpoint", False)
            or self._active_owner_decision_id is None
            or self._blocked_path_replan_owner == self._active_owner_decision_id
            or not self.current_path
            or self._path_follow_override
            or self._current_path_vertical_tracking
            or self.mapper._transition_fresh()
            or not self._geometry_backend.current_frame_tracked
            or self.mapper.navigable_pcd.is_empty()
        ):
            return None

        start = np.asarray(self.mapper.current_position[:3], dtype=np.float32).copy()
        start[2] += self.mapper.initial_floor_height
        endpoint = np.asarray(self.current_path[-1], dtype=np.float32)
        if (
            not np.isfinite(start).all()
            or not np.isfinite(endpoint).all()
            or abs(float(endpoint[2] - start[2])) > 0.25
            or float(np.linalg.norm(endpoint[:2] - start[:2])) < 0.50
        ):
            return None

        self._blocked_path_replan_owner = self._active_owner_decision_id
        remaining = self._path_distance([start, *self.current_path])
        configured_limit = self._max_vlm_decision_move_distance
        distance_limit = min(configured_limit if configured_limit > 0.0 else 3.5, remaining + 1.0)
        route = self.mapper.plan_path_to_target(
            endpoint,
            use_waypoint_buffer=False,
            max_iterations=200,
        )
        audit = {
            "accepted": False,
            "endpoint": endpoint.tolist(),
            "previous_remaining_distance_m": remaining,
            "distance_limit_m": distance_limit,
            "owner_decision_id": self._active_owner_decision_id,
        }
        if len(route) < 2:
            return {**audit, "reason": "no_connected_detour"}
        points = np.asarray(route, dtype=np.float32)
        distance = self._path_distance(route)
        if (
            not np.isfinite(points).all()
            or distance > distance_limit
            or np.max(np.abs(points[:, 2] - start[2])) > 0.25
        ):
            return {**audit, "reason": "detour_exceeds_local_limits"}

        tolerance = float(os.environ.get("GROUNDINGVLN_WAYPOINT_REACHED_XY_TOL", "0.30"))
        departure = next(
            (point for point in points[1:] if np.linalg.norm(point[:2] - start[:2]) >= tolerance),
            None,
        )
        if departure is None or self.mapper.is_path_edge_blocked(start, departure):
            return {**audit, "reason": "departure_crosses_failed_edge"}

        self.current_path = list(route[1:])
        return {
            **audit,
            "accepted": True,
            "detour_distance_m": distance,
            "waypoints": len(self.current_path),
        }

    def _get_habitat_spf_action(self) -> Optional[PolarAction]:
        planner = getattr(self, "_habitat_spf_planner", None)
        if planner is None or not bool(getattr(planner, "active", False)):
            self.current_path = []
            self._current_path_vertical_tracking = False
            return None

        command, audit = planner.next_command()
        self._habitat_spf_last_action_audit = dict(audit)
        if command is None:
            self.current_path = []
            self._current_path_vertical_tracking = False
            if str(audit.get("status") or "") == "follower_error":
                self._navigation_feedback = (
                    "The Habitat shortest-path follower could not continue to "
                    "the selected point. Choose another visible floor target."
                )
            return None

        command_type = str(command.get("type") or "")
        if command_type == "turn":
            return PolarAction(
                r=0.0,
                theta=float(command.get("angle_rad") or 0.0),
                type="turn",
            )
        if command_type != "move_forward":
            self.current_path = []
            self._current_path_vertical_tracking = False
            self._clear_habitat_spf_goal("unsupported_command")
            return None

        distance = float(command.get("distance_m") or 0.0)
        if not np.isfinite(distance) or distance <= 0.0:
            self.current_path = []
            self._current_path_vertical_tracking = False
            self._clear_habitat_spf_goal("invalid_forward_command")
            return None
        agent_pos = np.asarray(self.mapper.current_position, dtype=np.float32)
        agent_rot_matrix = np.asarray(
            self.mapper.current_rotation,
            dtype=np.float32,
        )
        forward_vec_2d = np.asarray(-agent_rot_matrix[:, 2][:2], dtype=np.float32)
        norm = float(np.linalg.norm(forward_vec_2d))
        if norm <= 1e-6:
            self.current_path = []
            self._current_path_vertical_tracking = False
            self._clear_habitat_spf_goal("invalid_mapper_heading")
            return None
        forward_vec_2d /= norm
        agent_foot_z = float(agent_pos[2] + self.mapper.initial_floor_height)
        edge_start = np.asarray(agent_pos[:3], dtype=np.float32).copy()
        edge_start[2] = agent_foot_z
        edge_end = edge_start.copy()
        edge_end[:2] += forward_vec_2d * distance
        self._pending_path_follow_edge = {
            "start": edge_start,
            "end": edge_end,
            "planner": "habitat_spf",
        }
        return PolarAction(r=distance, theta=0.0, type="move_forward")

    def _waypoint_height_reached(self, waypoint_z, foot_z, tolerance):
        if abs(float(waypoint_z) - float(foot_z)) < tolerance:
            return True
        allowance = float(getattr(self, "_stair_waypoint_overshoot_m", 0.0))
        direction = int(getattr(self.mapper, "transition_direction", 0))
        if (
            allowance <= 0.0
            or direction not in {-1, 1}
            or not getattr(self.mapper, "transition_active", False)
        ):
            return False
        # An ascending agent can already have passed a lower waypoint; a
        # descending agent can have passed a higher one. Keep the original
        # strict tolerance when the required height has not yet been reached.
        passed_height = direction * (float(foot_z) - float(waypoint_z))
        return 0.0 < passed_height <= allowance

    def _keep_corner_before_shortcut(self, position, waypoint, foot_z, distance):
        """Retain a nearby bend when the segment to its successor cuts the route."""
        minimum_step = getattr(self, "_failed_path_edge_min_command_m", 0.20)
        if (
            len(self.current_path) < 2
            or distance < minimum_step
            or not self._geometry_backend.current_frame_tracked
            or self.mapper._transition_fresh()
        ):
            return False
        following = np.asarray(self.current_path[1], dtype=np.float32)
        if (
            not np.isfinite(following).all()
            or max(abs(float(waypoint[2]) - foot_z), abs(float(following[2]) - foot_z)) > 0.20
            or np.linalg.norm(following[:2] - waypoint[:2]) > 0.55
        ):
            return False
        chord = following[:2] - position[:2]
        chord_length_squared = float(np.dot(chord, chord))
        if chord_length_squared < 0.01:
            return False
        corner = waypoint[:2] - position[:2]
        fraction = float(np.dot(corner, chord) / chord_length_squared)
        return 0.0 < fraction < 1.0 and float(np.linalg.norm(corner - fraction * chord)) > 0.12

    def _review_vertical_fallback_direction(
        self,
        direction: np.ndarray,
        distance: float,
        rotation: np.ndarray,
        height_error: float,
    ) -> bool:
        """Re-observe before extrapolating a tiny backwards projection on stairs."""
        backend = getattr(self, "_geometry_backend", None)
        if not 0.0 < distance < 0.10 or not getattr(backend, "current_frame_tracked", False):
            return False
        forward = -rotation[:2, 2]
        forward_length = float(np.linalg.norm(forward))
        if not np.isfinite(forward_length) or forward_length <= 1e-6:
            return False
        alignment = float(np.dot(forward, direction) / (forward_length * distance))
        if alignment >= 0.0:
            return False

        self.current_path = []
        self._current_path_vertical_tracking = False
        self._need_restore_heading = False
        self._ambiguous_vertical_projection_reviews += 1
        self._pending_ambiguous_vertical_projection_review = {
            "raw_xy_residual_m": distance,
            "unresolved_height_m": height_error,
            "heading_alignment_cosine": alignment,
        }
        self._navigation_feedback = (
            "The previous route stopped near the target horizontally with a remaining height mismatch. "
            "Recheck the approach from the current view and select the next reachable point for this subtask."
        )
        return True

    def _get_action_for_next_waypoint(
        self,
        *,
        check_failed_edge: bool = False,
        following_path: bool = False,
    ) -> Optional[PolarAction]:
        self._pending_path_follow_edge = None
        if getattr(self, "path_planner_backend", "mapper") == "habitat_spf":
            return self._get_habitat_spf_action()
        path_follow_override = getattr(self, "_path_follow_override", None)
        if isinstance(path_follow_override, dict) and bool(path_follow_override.get("move_issued")):
            # This is deliberately a single simulator move attempt.  If
            # Habitat clips it, the next VLM observation should choose a new
            # target instead of repeatedly accumulating forward commands.
            self.current_path = []
            self._current_path_vertical_tracking = False
            return None

        vertical_tracking = bool(getattr(self, "_current_path_vertical_tracking", False))
        reached_xy_tolerance = float(os.environ.get("GROUNDINGVLN_WAYPOINT_REACHED_XY_TOL", "0.30"))
        final_xy_tolerance = getattr(
            getattr(self, "_geometry_backend", None), "final_waypoint_tolerance_m", None
        )
        reached_z_tolerance = float(os.environ.get("GROUNDINGVLN_WAYPOINT_REACHED_Z_TOL", "0.10"))

        # More than one consecutive interpolated point can already lie inside
        # the arrival radius after a 1 m simulator move.  Consume all of them
        # before choosing the next action instead of turning toward a 6--8 cm
        # lateral residue.
        while self.current_path:
            agent_pos = self.mapper.current_position
            next_waypoint = np.asarray(self.current_path[0], dtype=np.float32)
            vec_to_waypoint_2d = next_waypoint[:2] - agent_pos[:2]
            dist_to_waypoint = float(np.linalg.norm(vec_to_waypoint_2d))
            agent_foot_z = float(agent_pos[2] + self.mapper.initial_floor_height)
            height_to_waypoint = abs(float(next_waypoint[2]) - agent_foot_z)
            xy_tolerance = reached_xy_tolerance
            if len(self.current_path) == 1 and final_xy_tolerance is not None:
                xy_tolerance = min(xy_tolerance, final_xy_tolerance)
                if (
                    getattr(self, "_verify_final_waypoint_clearance", False)
                    and xy_tolerance <= dist_to_waypoint < reached_xy_tolerance
                ):
                    verified = (
                        not vertical_tracking
                        and self._geometry_backend.current_frame_tracked
                        and self.mapper.has_observed_flat_waypoint_clearance(next_waypoint)
                    )
                    if verified:
                        self._final_waypoint_clearance_checks["verified"] += 1
                    else:
                        self._final_waypoint_clearance_checks["kept_default_tolerance"] += 1
                        xy_tolerance = reached_xy_tolerance
            reached = bool(
                dist_to_waypoint < xy_tolerance
                and (
                    not vertical_tracking
                    or self._waypoint_height_reached(
                        next_waypoint[2],
                        agent_foot_z,
                        reached_z_tolerance,
                    )
                )
            )
            if not reached:
                break
            if (
                getattr(self, "_keep_local_path_corners", False)
                and not vertical_tracking
                and self._keep_corner_before_shortcut(
                    agent_pos,
                    next_waypoint,
                    agent_foot_z,
                    dist_to_waypoint,
                )
            ):
                self._local_path_corners_retained += 1
                break
            if vertical_tracking and height_to_waypoint >= reached_z_tolerance:
                self._stair_waypoint_overshoot_skips += 1
            self.current_path.pop(0)

        if not self.current_path:
            return None

        if check_failed_edge:
            start = np.asarray(self.mapper.current_position[:3], dtype=np.float32).copy()
            start[2] += self.mapper.initial_floor_height
            # Arrival tolerance can skip a graph node and introduce a direct
            # segment that was never checked by A*.
            if self.mapper.is_path_edge_blocked(start, self.current_path[0]):
                self._clear_failed_local_path()
                return None

        agent_pos = self.mapper.current_position
        agent_rot_matrix = self.mapper.current_rotation
        next_waypoint = np.asarray(self.current_path[0], dtype=np.float32)
        vec_to_waypoint_2d = next_waypoint[:2] - agent_pos[:2]
        dist_to_waypoint = float(np.linalg.norm(vec_to_waypoint_2d))
        agent_foot_z = float(agent_pos[2] + self.mapper.initial_floor_height)
        height_to_waypoint = abs(float(next_waypoint[2]) - agent_foot_z)
        if (
            vertical_tracking
            and dist_to_waypoint < 0.05
            and height_to_waypoint >= reached_z_tolerance
        ):
            # The snapped stair waypoint has become a vertical-only residual:
            # its XY is reached, but Habitat did not descend/ascend to the
            # mapper point's expected height.  Do not report normal path
            # completion (which would clear the path and restore the old
            # heading).  Instead, make one collision-safe straight attempt in
            # the direction of the original, unsnapped depth projection.
            unsnapped = getattr(
                self,
                "_unsnapped_target_world_position",
                None,
            )
            if unsnapped is None:
                return None
            unsnapped = np.asarray(unsnapped, dtype=np.float32).reshape(-1)
            if unsnapped.size < 3 or not np.all(np.isfinite(unsnapped[:3])):
                return None
            raw_direction = unsnapped[:2] - agent_pos[:2]
            raw_direction_norm = float(np.linalg.norm(raw_direction))
            if raw_direction_norm <= 1e-6:
                return None
            if (
                following_path
                and getattr(self, "_review_ambiguous_vertical_projection", False)
                and self._review_vertical_fallback_direction(
                    raw_direction,
                    raw_direction_norm,
                    agent_rot_matrix,
                    height_to_waypoint,
                )
            ):
                return None

            fallback_distance = float(
                getattr(
                    self,
                    "_vertical_mismatch_fallback_distance",
                    1.0,
                )
            )
            fallback_direction = raw_direction / raw_direction_norm
            fallback_waypoint = np.asarray(agent_pos[:3], dtype=np.float32).copy()
            fallback_waypoint[:2] += fallback_direction * fallback_distance
            fallback_waypoint[2] = agent_foot_z
            self.current_path = [tuple(float(x) for x in fallback_waypoint)]
            self._current_path_vertical_tracking = False
            self._need_restore_heading = False
            self._path_follow_override = {
                "reason": "snapped_waypoint_xy_reached_height_mismatch",
                "unsnapped_target_world_position": [float(x) for x in unsnapped[:3]],
                "failed_snapped_waypoint": [float(x) for x in next_waypoint[:3]],
                "xy_error_m": float(dist_to_waypoint),
                "height_error_m": float(height_to_waypoint),
                "requested_distance_m": float(fallback_distance),
                "fallback_waypoint": [float(x) for x in fallback_waypoint],
                "move_issued": False,
            }
            return self._get_action_for_next_waypoint()

        forward_vec_3d = -agent_rot_matrix[:, 2]
        forward_vec_2d = forward_vec_3d[:2]
        agent_angle = np.arctan2(forward_vec_2d[1], forward_vec_2d[0])
        waypoint_angle = np.arctan2(vec_to_waypoint_2d[1], vec_to_waypoint_2d[0])
        angle_diff = (waypoint_angle - agent_angle + np.pi) % (2 * np.pi) - np.pi
        if abs(angle_diff) > np.deg2rad(5):
            if (
                abs(angle_diff) > np.deg2rad(150)
                and getattr(self, "_geometry_backend", None) is not None
            ):
                # Retain the unresolved node before deciding whether to turn
                # or optionally cancel a stale local path.
                events = list(getattr(self, "_recent_waypoint_reverse_turns", []))
                events.append(
                    {
                        "env_step": getattr(self, "_runtime_env_step_id", None),
                        "estimated_position": [float(value) for value in agent_pos[:3]],
                        "waypoint": [float(value) for value in next_waypoint[:3]],
                        "foot_height_m": agent_foot_z,
                        "xy_error_m": dist_to_waypoint,
                        "height_error_m": height_to_waypoint,
                        "vertical_tracking": vertical_tracking,
                        "transition_active": bool(getattr(self.mapper, "transition_active", False)),
                        "transition_direction": int(
                            getattr(self.mapper, "transition_direction", 0)
                        ),
                        "theta": float(-angle_diff),
                    }
                )
                self._recent_waypoint_reverse_turns = events[-16:]
                last_record = (getattr(self, "vlm_responses", []) or [{}])[-1]
                uncommitted_decision = bool(
                    str(last_record.get("source", "")).startswith("vlm")
                    and last_record.get("executed_action") is None
                )
                if (
                    getattr(self, "_replan_stale_vertical_path_enabled", False)
                    and not uncommitted_decision
                    and vertical_tracking
                    and dist_to_waypoint < xy_tolerance
                    and height_to_waypoint >= reached_z_tolerance
                ):
                    # This node cannot be certified as reached. Cancel the
                    # stale local path rather than turning around to chase a
                    # height residual or claiming arrival on another floor.
                    self._pending_stale_vertical_path_replan = dict(events[-1])
                    self._stale_vertical_path_replans = (
                        int(
                            getattr(
                                self,
                                "_stale_vertical_path_replans",
                                0,
                            )
                        )
                        + 1
                    )
                    self.current_path = []
                    self._current_path_vertical_tracking = False
                    self._need_restore_heading = False
                    self._path_follow_override = None
                    notice = (
                        "The previous local stair path was cancelled because its "
                        "waypoint was horizontally close but its height could not "
                        "be verified. Arrival at the requested destination was "
                        "not verified. Choose the next action from the current view."
                    )
                    feedback = str(getattr(self, "_navigation_feedback", "") or "")
                    self._navigation_feedback = (feedback + "\n" + notice).strip()
                    return PolarAction.null
            return PolarAction(r=0, theta=-angle_diff, type="turn")
        path_control_limit = (
            max(1.0, float(getattr(self, "_slam_control_step_m", 1.0)))
            if getattr(self, "_geometry_backend", None) is not None
            else 1.0
        )
        action = PolarAction(
            r=min(
                dist_to_waypoint,
                self._estimated_geometry_forward_limit(path_control_limit),
            ),
            theta=0,
            type="move_forward",
        )
        edge_start = np.asarray(agent_pos[:3], dtype=np.float32).copy()
        # Planner nodes live at foot height, whereas mapper.current_position
        # carries the agent-origin vertical coordinate.  Store both endpoints
        # in the planner frame so the floor gate can match this edge later.
        edge_start[2] = agent_foot_z
        self._pending_path_follow_edge = {
            "start": edge_start,
            "end": np.asarray(next_waypoint[:3], dtype=np.float32).copy(),
        }
        path_follow_override = getattr(self, "_path_follow_override", None)
        if isinstance(path_follow_override, dict):
            path_follow_override["move_issued"] = True
        return action

    def _execute_and_track(self, action: PolarAction, step: Optional[int] = None) -> None:
        path_edge_attempt = getattr(self, "_pending_path_follow_edge", None)
        self._pending_path_follow_edge = None
        habitat_state_before = self.curr_obs["agent_state"]
        prev_pos = np.asarray(habitat_state_before.position, dtype=np.float32).copy()
        executing_backtrack = bool(self._pending_step_is_backtrack_primitive)
        count_timeout_distance = not executing_backtrack
        self._last_step_was_backtrack = bool(executing_backtrack)
        if self._geometry_backend is None:
            obs = self.sim_wrapper.step(action, include_side_views=False)
        else:
            obs = self._step_with_estimated_geometry(action)
        tracking_recovery = obs.get("estimated_geometry", {}).get("tracking_recovery")
        if tracking_recovery is not None:
            action = PolarAction(**tracking_recovery["executed_action"])
            self._handle_tracking_recovery(obs)
            path_edge_attempt = None
            executing_backtrack = False
        self.instances = self.update_map(obs)
        self.curr_obs = obs
        self.last_action = action
        curr_pos = np.asarray(obs["agent_state"].position, dtype=np.float32)
        actual_3d_step_distance = float(np.linalg.norm(curr_pos - prev_pos))
        self.traveled_distance += actual_3d_step_distance
        if (
            getattr(self, "subtask_timeout_recovery", False)
            and self._runtime_recovery is not None
            and count_timeout_distance
            and not (tracking_recovery and tracking_recovery["reset"])
            and np.isfinite(actual_3d_step_distance)
        ):
            # Sum observed motion, including revisits, rather than target or
            # commanded distances. A SLAM reset has no reliable motion delta.
            self._subtask_timeout_traveled_m += actual_3d_step_distance
        self.prev_agent_position = curr_pos.copy()
        actual_step_distance = self._horizontal_sim_distance(prev_pos, curr_pos)
        self._accumulate_recent_motion(action, actual_step_distance)
        blocked_path_edge = self._observe_path_edge_execution(
            attempt=path_edge_attempt,
            action=action,
            actual_step_distance=actual_step_distance,
            step=step,
        )
        if not executing_backtrack and tracking_recovery is None:
            if blocked_path_edge is None:
                self._update_stuck_detector(
                    action,
                    curr_pos,
                    step,
                    actual_step_distance,
                )
            else:
                # The precise failed edge has already been handled; do not also
                # enter the coarse 10-step stuck recovery for the same event.
                self._reset_stuck_window()
            self._update_control_flow_watchdog(step, actual_3d_step_distance)
        self._runtime_env_step_id += 1
        if self._runtime_recovery is not None:
            from groundingvln.execution.recovery.runtime_state import RuntimeTracePoint

            self._runtime_recovery.append_trace_point(
                RuntimeTracePoint(
                    trace_index=int(self._runtime_env_step_id),
                    habitat_position=tuple(float(value) for value in curr_pos),
                    yaw=self._habitat_yaw(obs["agent_state"].rotation),
                    action_type=str(action.type or ""),
                    action_source=str(self._pending_action_source or "unknown"),
                    owner_decision_id=self._active_owner_decision_id,
                    plan_id=self._active_plan_id,
                )
            )
        if (
            executing_backtrack
            and self._backtrack_controller is not None
            and self._last_backtrack_command is not None
        ):
            self._backtrack_controller.observe_transition(
                self._last_backtrack_command,
                prev_pos,
                curr_pos,
            )
        try:
            self._capture_error_debug_step_state(
                step,
                action,
                prev_pos,
                curr_pos,
                actual_3d_step_distance,
                actual_step_distance,
            )
        except Exception:
            # Debug collection must never turn a navigable episode into an
            # error episode of its own.
            logging.exception("Failed to capture Qwen35 intermediate debug state")
        if action.type != "stop":
            self._append_path_context_frame(step)

    @staticmethod
    def _horizontal_sim_distance(pos_a: np.ndarray, pos_b: np.ndarray) -> float:
        a = np.asarray(pos_a, dtype=np.float32)
        b = np.asarray(pos_b, dtype=np.float32)
        if a.shape[0] >= 3 and b.shape[0] >= 3:
            return float(np.linalg.norm((b - a)[[0, 2]]))
        return float(np.linalg.norm(b[:2] - a[:2]))

    def _update_stuck_detector(
        self,
        action: PolarAction,
        curr_pos: np.ndarray,
        step: Optional[int],
        actual_step_distance: float,
    ) -> None:
        commanded_distance = max(0.0, float(getattr(action, "r", 0.0)))
        forward_action = 1 if action.type == "move_forward" and commanded_distance > 0.05 else 0
        self._stuck_positions.append(np.asarray(curr_pos, dtype=np.float32).copy())
        self._stuck_commanded_distances.append(commanded_distance)
        self._stuck_forward_actions.append(forward_action)
        self._stuck_actual_distances.append(max(0.0, float(actual_step_distance)))
        keep = self._stuck_window_steps + 1
        self._stuck_positions = self._stuck_positions[-keep:]
        self._stuck_commanded_distances = self._stuck_commanded_distances[-keep:]
        self._stuck_forward_actions = self._stuck_forward_actions[-keep:]
        self._stuck_actual_distances = self._stuck_actual_distances[-keep:]

        if self._recovering_from_stuck:
            return
        if not forward_action:
            return
        if len(self._stuck_positions) < keep:
            return

        commanded_window = float(sum(self._stuck_commanded_distances[-self._stuck_window_steps :]))
        forward_actions = int(sum(self._stuck_forward_actions[-self._stuck_window_steps :]))
        actual_window = float(sum(self._stuck_actual_distances[-self._stuck_window_steps :]))
        if commanded_window < self._stuck_commanded_distance_threshold:
            return
        if forward_actions < self._stuck_min_forward_actions:
            return
        if actual_window >= self._stuck_actual_distance_threshold:
            return
        displacement = float(
            np.linalg.norm((self._stuck_positions[-1] - self._stuck_positions[0])[[0, 2]])
        )
        if displacement < self._stuck_displacement_threshold:
            self._start_stuck_recovery(step, displacement, commanded_window, actual_window)

    def _reset_stuck_window(self) -> None:
        curr_pos = np.asarray(self.curr_obs["agent_state"].position, dtype=np.float32).copy()
        self._stuck_positions = [curr_pos]
        self._stuck_commanded_distances = [0.0]
        self._stuck_forward_actions = [0]
        self._stuck_actual_distances = [0.0]

    @staticmethod
    def _polar_action_to_dict(action: PolarAction) -> Dict[str, Any]:
        return {"type": action.type, "r": float(action.r), "theta": float(action.theta)}
