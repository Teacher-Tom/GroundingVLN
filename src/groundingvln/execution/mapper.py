import gc
import heapq
import logging
import math
import os
import time

import numpy as np
import open3d as o3d

from groundingvln.execution.mapping.geometry import (
    get_pointcloud_from_depth,
    gpu_merge_pointcloud,
    gpu_pointcloud_from_array,
    pointcloud_2d_distance,
    translate_to_world,
)
from groundingvln.execution.mapping.obstacle_evidence import TemporalObstacleEvidence
from groundingvln.execution.mapping.preprocess import preprocess_depth, preprocess_image
from groundingvln.execution.mapping.transform import (
    habitat_rotation,
    habitat_translation,
)


class PointCloudMapper:
    def __init__(
        self,
        camera_intrinsic,
        pcd_resolution=0.05,
        grid_resolution=0.1,
        grid_size=5,
        floor_height=-1.2,
        ceiling_height=0.6,
        translation_func=habitat_translation,
        rotation_func=habitat_rotation,
        rotate_axis=[0, 1, 0],
        resolution=(480, 640),
        device="cuda:0",
        temporal_obstacle_filter=False,
        sensor_depth_range=None,
    ):
        self.device = device
        # The interpreter can collect cycles during map updates. Keep explicit
        # collection when closing a mapper or leaving its context.
        self._force_periodic_cycle_collection = os.environ.get(
            "GROUNDINGVLN_MAPPER_AUTOMATIC_GC", ""
        ).strip().lower() not in {"1", "true", "yes", "on"}
        # None retains legacy preprocessing. SPF and sensor-noise experiments
        # supply the sensor range shared by mapping, projection and occlusion.
        self.sensor_depth_range = sensor_depth_range
        self.camera_intrinsic = camera_intrinsic
        self.pcd_resolution = pcd_resolution
        self.grid_resolution = grid_resolution
        self.grid_size = grid_size
        self.initial_floor_height = floor_height
        self.initial_ceiling_height = ceiling_height
        self.floor_height = floor_height
        self.last_floor_height = self.initial_floor_height
        self.ceiling_height = ceiling_height
        self.last_ceiling_height = self.initial_ceiling_height
        self.translation_func = translation_func
        self.rotation_func = rotation_func
        self.rotate_axis = np.array(rotate_axis)
        self.pcd_device = o3d.core.Device(device.upper())
        self.current_view_navigable_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        self.stair_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        # Stair edges are only proposal/debug geometry.  Confirmed horizontal
        # treads live in ``stair_pcd``; connected landings deliberately live in
        # a separate cloud so transition state and collision filtering retain
        # their distinct semantics.
        self.stair_edge_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        self.platform_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        self.landing_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        self.transition_stair_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        self.transition_support_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        self.sensor_height = max(0.1, -float(self.initial_floor_height))

        self.update_iterations = 0
        self.floor_level = 0
        self.floor_height_difference = None
        self.last_stable_z = None
        self.last_z = None
        self.transition_active = False
        self.transition_direction = 0
        self.transition_target_height = None
        self.transition_last_seen_iteration = -1
        self._stair_track_center = None
        self._stair_track_axis = None
        self._stair_track_streak = 0
        self._stair_track_misses = 0
        self.resolution = resolution
        # Estimated visual poses inevitably contain small inter-frame errors.
        # In that mode, keep obstacle history only after temporal confirmation
        # and clear stale voxels when the current depth observes free space.
        # Simulator-depth/pose inference keeps the legacy map exactly.
        self.temporal_obstacle_filter = bool(temporal_obstacle_filter)
        self.naive_support_audit = {
            "required": self.temporal_obstacle_filter
            and os.environ.get("GROUNDINGVLN_REQUIRE_NAIVE_NAVIGABLE_SUPPORT") == "1",
            "empty_navigable_cloud": 0,
            "empty_obstacle_cloud": 0,
            "rejected_with_empty_obstacle_cloud": 0,
        }
        self.obstacle_evidence = None
        self.last_obstacle_evidence_audit = {
            "enabled": self.temporal_obstacle_filter,
        }

        self.pcds_per_floor = {}
        self._switch_to_floor(0, 0)

        self.local_stair_radius = 2.5
        # The detector now returns filled tread support rather than every
        # slanted edge point, so its confirmed cloud is intentionally sparser.
        self.local_stair_min_points = max(
            40, int(os.environ.get("GROUNDINGVLN_LOCAL_STAIR_MIN_POINTS", "70"))
        )
        self.enable_stair_detection = True
        # Agents may set this persistent semantic prior before ``reset``.  It
        # does not itself accept a staircase; it only enables a stricter
        # geometry-recovery path when a noisy proposal gives the flight a bad
        # initial axis (common when a railing is connected to a landing/wall).
        self.stair_instruction_prior = False
        self.trajectory_position = []

        self.waypoints = np.array([])
        self.last_path_debug_records = []
        # Runtime collision feedback is more authoritative than the RGB-D
        # point cloud for a specific attempted edge.  Keep a compact,
        # episode-local set of short failed segments so every planner retry
        # (including relaxed-clearance retries) must route around them.
        self.failed_path_edges = []
        self._next_failed_path_edge_id = 1

    @staticmethod
    def _new_obstacle_evidence():
        return TemporalObstacleEvidence(
            max_age_frames=int(os.environ.get("GROUNDINGVLN_VISUAL_OBSTACLE_MAX_AGE_FRAMES", "30")),
            free_space_margin_m=float(
                os.environ.get("GROUNDINGVLN_VISUAL_FREE_SPACE_MARGIN_M", "0.25")
            ),
        )

    def _preprocess_sensor_depth(self, depth):
        bounds = getattr(self, "sensor_depth_range", None)
        if bounds is None:
            return preprocess_depth(depth)
        processed = np.array(depth, dtype=np.float32, copy=True)
        valid = np.isfinite(processed) & (processed > bounds[0]) & (processed < bounds[1])
        processed[~valid] = 0.0
        return processed

    def _sync_floor_height_to_agent_foot(self):
        """Keep the active mapping window anchored to the agent's feet.

        ``floor_height`` is a per-frame geometric reference used to classify
        current RGB-D points as ground or obstacles.  It must therefore follow
        the agent continuously, including while the agent is on a stair tread.
        ``last_floor_height`` remains the committed landing height used for
        logical floor switching and transition-direction bookkeeping.
        """
        if not hasattr(self, "current_position"):
            return None
        position = np.asarray(self.current_position, dtype=np.float64).reshape(-1)
        if position.size < 3 or not np.isfinite(position[2]):
            return None
        foot_z = float(position[2] + self.initial_floor_height)
        room_height = float(self.initial_ceiling_height - self.initial_floor_height)
        self.floor_height = foot_z
        self.ceiling_height = foot_z + room_height
        return foot_z

    def _planner_debug_enabled(self):
        return str(os.environ.get("GROUNDINGVLN_PLANNER_DEBUG", "")).strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

    def _append_path_debug(self, record):
        if not self._planner_debug_enabled():
            return
        try:
            records = getattr(self, "last_path_debug_records", None)
            if records is None:
                records = []
                self.last_path_debug_records = records
            records.append(record)
            max_records = int(os.environ.get("GROUNDINGVLN_PLANNER_DEBUG_MAX_RECORDS", "16"))
            if max_records > 0 and len(records) > max_records:
                del records[:-max_records]
        except Exception:
            pass

    @staticmethod
    def _point_debug(point):
        try:
            return [float(x) for x in np.asarray(point, dtype=np.float32).tolist()]
        except Exception:
            return None

    def _planner_height_policy(self, target_point):
        """Return the height gate used by both straight-line and A* planning.

        The normal limit protects the 2-D planner from connecting unrelated
        floors.  During a freshly confirmed ascent, however, an upper landing
        can legitimately be more than that limit above the agent's current
        foot height.  Relax only for upward goals while the confirmed stair
        bridge is fresh; descending and ordinary-floor planning keep the
        original threshold.
        """
        target = np.asarray(target_point, dtype=np.float32)[:3]
        foot_z = float(self.current_position[2] + self.initial_floor_height)
        height_diff = float(target[2] - foot_z)
        base_limit = float(os.environ.get("GROUNDINGVLN_PLANNER_MAX_HEIGHT_DIFF", "1.5"))

        confirmed_ascent = bool(
            self._transition_fresh()
            and int(getattr(self, "transition_direction", 0)) > 0
            and height_diff > 0.0
            and not self.transition_stair_pcd.is_empty()
        )
        effective_limit = base_limit
        stair_limit = None
        if confirmed_ascent and base_limit >= 0.0:
            stair_limit = float(
                os.environ.get(
                    "GROUNDINGVLN_PLANNER_STAIR_ASCENT_MAX_HEIGHT_DIFF",
                    os.environ.get("GROUNDINGVLN_TRANSITION_MAX_HEIGHT", "4.0"),
                )
            )
            # A negative stair-specific value explicitly removes the total
            # height gate for confirmed ascents, matching the global option's
            # existing negative-value convention.
            effective_limit = -1.0 if stair_limit < 0.0 else max(base_limit, stair_limit)

        transition_goal = self._is_transition_goal(target)
        allowed = bool(
            effective_limit < 0.0 or abs(height_diff) <= effective_limit or transition_goal
        )
        return {
            "allowed": allowed,
            "height_diff": height_diff,
            "base_limit": base_limit,
            "effective_limit": effective_limit,
            "stair_ascent_relaxed": confirmed_ascent,
            "stair_ascent_limit": stair_limit,
            "transition_goal": bool(transition_goal),
        }

    def _switch_to_floor(
        self, floor_level, height_diff=0, last_stable_z=0, explicit_floor_height=None
    ):

        if self.floor_level in self.pcds_per_floor:
            logging.debug(f"Saving data for floor level: {self.floor_level}")
            self.pcds_per_floor[self.floor_level]["scene_pcd"] = self.scene_pcd
            self.pcds_per_floor[self.floor_level]["navigable_pcd"] = self.navigable_pcd
            self.pcds_per_floor[self.floor_level]["obstacle_pcd"] = self.obstacle_pcd
            self.pcds_per_floor[self.floor_level]["obstacle_evidence"] = self.obstacle_evidence
            self.pcds_per_floor[self.floor_level]["trajectory_position"] = self.trajectory_position
            self.pcds_per_floor[self.floor_level]["object_entities"] = self.object_entities

        if floor_level not in self.pcds_per_floor:
            self.pcds_per_floor[floor_level] = {
                "scene_pcd": o3d.t.geometry.PointCloud(self.pcd_device),
                "navigable_pcd": o3d.t.geometry.PointCloud(self.pcd_device),
                "obstacle_pcd": o3d.t.geometry.PointCloud(self.pcd_device),
                "obstacle_evidence": (
                    self._new_obstacle_evidence() if self.temporal_obstacle_filter else None
                ),
                "trajectory_position": [],
                "object_entities": [],
            }
            logging.debug(f"Initialized data for new floor level: {floor_level}")

        logging.debug("Switching point clouds to floor level %s", floor_level)
        current_floor_data = self.pcds_per_floor[floor_level]
        self.scene_pcd = current_floor_data["scene_pcd"]
        self.navigable_pcd = current_floor_data["navigable_pcd"]
        self.obstacle_pcd = current_floor_data["obstacle_pcd"]
        self.obstacle_evidence = current_floor_data.get("obstacle_evidence")
        if self.temporal_obstacle_filter and self.obstacle_evidence is None:
            self.obstacle_evidence = self._new_obstacle_evidence()
            current_floor_data["obstacle_evidence"] = self.obstacle_evidence
        self.trajectory_position = current_floor_data["trajectory_position"]
        self.object_entities = current_floor_data["object_entities"]
        self.floor_level = floor_level

        if explicit_floor_height is not None:
            self.floor_height = float(explicit_floor_height)
            self.ceiling_height = self.floor_height + (
                self.initial_ceiling_height - self.initial_floor_height
            )
            self.last_floor_height = self.floor_height
            self.last_ceiling_height = self.ceiling_height
        elif self.floor_height_difference is not None:
            self.floor_height = last_stable_z + height_diff + self.initial_floor_height
            self.ceiling_height = last_stable_z + self.initial_ceiling_height + height_diff
            self.last_floor_height = self.floor_height
            self.last_ceiling_height = self.ceiling_height

    def _calculate_floor_height_difference(self):
        if self.scene_pcd.is_empty():
            return None
        points_z = self.scene_pcd.point.positions[:, 2].cpu().numpy()

        floor_z = np.percentile(points_z, 5)
        ceiling_z = np.percentile(points_z, 95)

        height_diff = ceiling_z - floor_z

        if 2.0 < height_diff < 5.0:
            self.floor_height_difference = height_diff
            logging.debug(
                f"Calculated floor height difference: {self.floor_height_difference:.2f}m"
            )
        return self.floor_height_difference

    def _detect_and_update_floor(self):
        current_z = float(self.current_position[2])
        agent_foot_z = current_z + self.initial_floor_height

        if self.last_stable_z is None:
            self.last_stable_z = current_z
        if self.last_z is None:
            self.last_z = current_z

        # Keep the rough room-height estimate for legacy reporting, but do not
        # gate transition detection on it.  A landing connected to a confirmed
        # staircase gives a much better adjacent-floor estimate.
        if self.floor_height_difference is None:
            self._calculate_floor_height_difference()

        min_switch_height = float(os.environ.get("GROUNDINGVLN_FLOOR_MIN_SWITCH_HEIGHT", "0.45"))
        height_diff = agent_foot_z - self.last_floor_height
        transition_fresh = self._transition_fresh()
        if not transition_fresh or abs(height_diff) < min_switch_height:
            self.last_z = current_z
            return False

        # Validate the confirmed endpoint cloud itself.  The accumulated scene
        # can contain many old tread/floor height bands; on a winder a sparse
        # band a few centimetres closer to the agent foot can win the generic
        # plane selection and hide the real landing.  ``landing_pcd`` has
        # already passed the connected-endpoint geometry checks, and the
        # under-foot/area checks below still prevent a nearby landing from
        # committing before the agent actually stands on it.
        if self.landing_pcd.is_empty():
            self.last_z = current_z
            return False
        flag, metrics = self.is_on_platform(self.landing_pcd)
        target_height_match = bool(
            flag
            and self.transition_target_height is not None
            and abs(
                float(metrics.get("plane_height_mean", np.inf))
                - float(self.transition_target_height)
            )
            <= float(os.environ.get("GROUNDINGVLN_FLOOR_TARGET_HEIGHT_TOL", "0.18"))
        )
        direction_match = bool(
            abs(height_diff) > 1e-6 and int(np.sign(height_diff)) == int(self.transition_direction)
        )
        # Floor commitment is stricter than cross-height path planning.  A
        # wide final tread may satisfy ``is_on_platform`` and is valid bridge
        # support, but it is not the destination landing.  Commit immediately
        # only when the detected under-foot plane also matches the persisted
        # landing cloud itself; this removes the need for a multi-frame delay
        # without switching one or two treads too early.
        agent_on_target_landing = False
        if flag and self.transition_target_height is not None and not self.landing_pcd.is_empty():
            landing_points = self.landing_pcd.point.positions.cpu().numpy()
            plane_height = float(metrics.get("plane_height_mean", agent_foot_z))
            landing_dxy = np.linalg.norm(
                landing_points[:, :2] - self.current_position[None, :2], axis=1
            )
            landing_height_tol = float(
                os.environ.get("GROUNDINGVLN_FLOOR_LANDING_HEIGHT_TOL", "0.15")
            )
            landing_dz = np.abs(landing_points[:, 2] - plane_height)
            target_dz = np.abs(landing_points[:, 2] - float(self.transition_target_height))
            # Reaching the vicinity of a landing is not the same as standing
            # on it.  This distinction matters on winders: from a broad
            # turning tread the opposite endpoint can already be less than a
            # metre away.  Require the persisted landing surface itself to
            # have enough points immediately under the agent.  This is a
            # single-frame geometric test, so a valid landing still commits
            # the floor without any temporal stabilization delay.
            landing_underfoot_radius = float(
                os.environ.get("GROUNDINGVLN_FLOOR_LANDING_UNDERFOOT_RADIUS", "0.30")
            )
            landing_underfoot_min_points = int(
                os.environ.get("GROUNDINGVLN_FLOOR_LANDING_UNDERFOOT_MIN_POINTS", "8")
            )
            landing_underfoot = (
                (landing_dxy <= landing_underfoot_radius)
                & (landing_dz <= landing_height_tol)
                & (target_dz <= landing_height_tol)
            )
            agent_on_target_landing = bool(
                np.count_nonzero(landing_underfoot) >= landing_underfoot_min_points
            )
        if not (flag and target_height_match and direction_match and agent_on_target_landing):
            # A tread pause or an intermediate platform cannot commit a floor.
            self.last_z = current_z
            return False

        floor_change = 1 if height_diff > 0 else -1
        new_floor_level = int(self.floor_level + floor_change)
        logging.debug(
            f"---!Floor change detected immediately. "
            f"From level {self.floor_level} to {new_floor_level}."
        )
        bridge_support = self.transition_support_pcd
        new_floor_height = float(metrics["plane_height_mean"])
        self._switch_to_floor(
            new_floor_level,
            explicit_floor_height=new_floor_height,
        )
        if not bridge_support.is_empty():
            self.navigable_pcd = gpu_merge_pointcloud(
                self.navigable_pcd, bridge_support
            ).voxel_down_sample(self.pcd_resolution)
        self._clear_transition_state()

        self.last_stable_z = current_z
        self.last_z = current_z
        logging.debug(f"!Switched to floor level: {self.floor_level}")
        logging.debug(
            f"Updated floor height: {self.floor_height:.2f}, "
            f"ceiling height: {self.ceiling_height:.2f}, "
            f"height diff: {height_diff:.2f}"
        )
        # The landing plane determines the committed floor anchor, while the
        # active geometric window remains exactly at the simulator foot height.
        self._sync_floor_height_to_agent_foot()
        return True

    def reset(self, position, rotation):
        self.update_iterations = 0
        self.initial_position = self.translation_func(position)
        self.current_position = self.translation_func(position) - self.initial_position
        self.current_rotation = self.rotation_func(rotation)

        self.pcds_per_floor.clear()
        self.floor_level = 0
        self.floor_height_difference = None
        self.floor_height = self.initial_floor_height
        self.ceiling_height = self.initial_ceiling_height
        self.last_floor_height = self.initial_floor_height
        self.last_ceiling_height = self.initial_ceiling_height
        self.last_stable_z = None
        self.last_z = None
        self.current_view_navigable_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        self.stair_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        self.stair_edge_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        self.platform_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        self.landing_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        self.transition_stair_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        self.transition_support_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        self.transition_active = False
        self.transition_direction = 0
        self.transition_target_height = None
        self.transition_last_seen_iteration = -1
        self._stair_track_center = None
        self._stair_track_axis = None
        self._stair_track_streak = 0
        self._stair_track_misses = 0
        self.last_path_debug_records = []
        self.failed_path_edges = []
        self._next_failed_path_edge_id = 1
        self._current_free_space_observations = []
        self.last_obstacle_evidence_audit = {
            "enabled": self.temporal_obstacle_filter,
        }

        self._switch_to_floor(0, 0)

    @staticmethod
    def _failed_edge_point(value):
        point = np.asarray(value, dtype=np.float32).reshape(-1)
        if point.size < 3 or not np.all(np.isfinite(point[:3])):
            return None
        return point[:3].copy()

    def block_failed_path_edge(
        self,
        start,
        end,
        *,
        radius=0.20,
        max_length=0.50,
        metadata=None,
    ):
        """Remember a collision-confirmed local edge for the current episode.

        Only the leading part of the attempted edge is stored.  The simulator
        clipped movement at ``start``, so this local segment captures the
        blocked passage without turning the remote waypoint into a circular
        forbidden region that could not be approached from another side.
        """

        p1 = self._failed_edge_point(start)
        p2 = self._failed_edge_point(end)
        if p1 is None or p2 is None:
            return None
        vec = p2[:2] - p1[:2]
        length = float(np.linalg.norm(vec))
        if length < 0.05:
            return None
        safe_radius = float(np.clip(radius, 0.05, 1.0))
        safe_length = float(np.clip(max_length, 0.10, 2.0))
        if length > safe_length:
            original_end = p2.copy()
            p2 = p1.copy()
            ratio = safe_length / length
            p2[:2] = p1[:2] + vec * ratio
            p2[2] = p1[2] + (original_end[2] - p1[2]) * ratio
            length = safe_length

        edge = {
            "edge_id": f"failed_edge_{self._next_failed_path_edge_id:04d}",
            "start": p1,
            "end": p2,
            "radius": safe_radius,
            "length": length,
            "metadata": dict(metadata or {}),
        }
        self._next_failed_path_edge_id += 1
        self.failed_path_edges.append(edge)
        # A long episode should not accumulate an unbounded planning cost.
        self.failed_path_edges = self.failed_path_edges[-64:]
        return self._serialize_failed_path_edge(edge)

    @staticmethod
    def _serialize_failed_path_edge(edge):
        return {
            "edge_id": str(edge.get("edge_id") or ""),
            "start": [float(value) for value in np.asarray(edge["start"])[:3]],
            "end": [float(value) for value in np.asarray(edge["end"])[:3]],
            "radius": float(edge.get("radius", 0.0)),
            "length": float(edge.get("length", 0.0)),
            "metadata": dict(edge.get("metadata") or {}),
        }

    def failed_path_edges_snapshot(self):
        return [self._serialize_failed_path_edge(edge) for edge in self.failed_path_edges]

    def failed_path_edge_for_segment(self, start, end):
        """Return the first failed edge whose interior overlaps a segment.

        Sampling ignores the failed segment's first 5 cm.  A route leaving the
        collision point backwards or sideways therefore remains legal, while
        forward, crossing, and reverse traversal through its interior are
        rejected symmetrically.
        """

        p1 = self._failed_edge_point(start)
        p2 = self._failed_edge_point(end)
        if p1 is None or p2 is None:
            return None
        candidate_vec = p2[:2] - p1[:2]
        candidate_length = float(np.linalg.norm(candidate_vec))
        if candidate_length < 1e-6:
            return None
        sample_step = 0.05
        sample_count = max(1, int(math.ceil(candidate_length / sample_step)))

        for edge in self.failed_path_edges:
            blocked_start = np.asarray(edge["start"], dtype=np.float32)
            blocked_end = np.asarray(edge["end"], dtype=np.float32)
            # Do not carry a furniture collision across floors or stair levels.
            candidate_z = 0.5 * float(p1[2] + p2[2])
            blocked_z = 0.5 * float(blocked_start[2] + blocked_end[2])
            if abs(candidate_z - blocked_z) > 0.35:
                continue
            blocked_vec = blocked_end[:2] - blocked_start[:2]
            blocked_len_sq = float(np.dot(blocked_vec, blocked_vec))
            if blocked_len_sq < 1e-8:
                continue
            blocked_length = math.sqrt(blocked_len_sq)
            interior_margin_t = min(0.49, 0.05 / blocked_length)
            radius = float(edge.get("radius", 0.20))

            for sample_idx in range(1, sample_count + 1):
                frac = float(sample_idx) / float(sample_count)
                point = p1[:2] + candidate_vec * frac
                raw_t = float(np.dot(point - blocked_start[:2], blocked_vec) / blocked_len_sq)
                if raw_t < interior_margin_t or raw_t > 1.0:
                    continue
                closest = blocked_start[:2] + blocked_vec * raw_t
                if float(np.linalg.norm(point - closest)) <= radius:
                    return self._serialize_failed_path_edge(edge)
        return None

    def is_path_edge_blocked(self, start, end):
        return self.failed_path_edge_for_segment(start, end) is not None

    def get_candidate_waypoints(
        self,
        waypoint_grid_resolution=1.0,
        min_distance=0.0,
        max_distance=5.0,
        cylinder_radius=0.2,
        cylinder_height=1.0,
        use_distance_filter=False,
    ):
        if self.navigable_pcd.is_empty():
            self.waypoints = np.array([])
            return np.array([])

        if self.obstacle_pcd.is_empty():
            try:
                cand = self.navigable_pcd.voxel_down_sample(waypoint_grid_resolution)
                self.waypoints = cand.point.positions.cpu().numpy()
                return self.waypoints
            except Exception:
                self.waypoints = np.array([])
                return np.array([])

        try:
            candidate_waypoints_pcd = self.navigable_pcd.voxel_down_sample(waypoint_grid_resolution)
            if candidate_waypoints_pcd.is_empty():
                self.waypoints = np.array([])
                return np.array([])

            cand_pts = candidate_waypoints_pcd.point.positions.cpu().numpy()

            obs_legacy = self.obstacle_pcd.to_legacy()
            obs_kdtree = o3d.geometry.KDTreeFlann(obs_legacy)

            obstacle_pts = self.obstacle_pcd.point.positions.cpu().numpy()

            valid_flags = np.zeros(cand_pts.shape[0], dtype=bool)

            for i, p in enumerate(cand_pts):
                base_z = p[2] + 0.2
                top_z = base_z + cylinder_height
                p2 = p + [0, 0, 0.8]
                p = p + [0, 0, 0.5]

                k_obs, idx_obs, _ = obs_kdtree.search_radius_vector_3d(
                    o3d.utility.Vector3dVector([p]).__getitem__(0), cylinder_radius
                )
                has_obs = False
                if k_obs > 0:
                    sel = obstacle_pts[idx_obs, :]

                    has_obs = np.any((sel[:, 2] >= base_z) & (sel[:, 2] <= top_z))
                else:
                    k_obs2, idx_obs2, _ = obs_kdtree.search_radius_vector_3d(
                        o3d.utility.Vector3dVector([p2]).__getitem__(0), cylinder_radius
                    )
                    if k_obs2 > 0:
                        sel2 = obstacle_pts[idx_obs2, :]
                        has_obs = np.any((sel2[:, 2] >= base_z) & (sel2[:, 2] <= top_z))

                if not has_obs:
                    valid_flags[i] = True

            if not np.any(valid_flags):
                self.waypoints = np.array([])
                return np.array([])

            if use_distance_filter:
                distance_to_obstacle = pointcloud_2d_distance(
                    candidate_waypoints_pcd, self.obstacle_pcd
                )
                dist_np = distance_to_obstacle.cpu().numpy()
                dist_mask = (dist_np >= min_distance) & (dist_np < max_distance)
                valid_flags = valid_flags & dist_mask
                if not np.any(valid_flags):
                    self.waypoints = np.array([])
                    return np.array([])

            indices_np = np.where(valid_flags)[0]
            indices_tensor = o3d.core.Tensor(indices_np, device=self.pcd_device)
            final_pcd = candidate_waypoints_pcd.select_by_index(indices_tensor)
            self.waypoints = final_pcd.point.positions.cpu().numpy()
            return self.waypoints

        except Exception as e:
            logging.debug(f"[get_candidate_waypoints] Error: {e}")
            self.waypoints = np.array([])
            return np.array([])

    def _is_path_clear(
        self,
        p1,
        p2,
        navigable_kdtree,
        obstacle_kdtree,
        stair_kdtree=None,
        check_radius=0.1,
        obstacle_radius=0.1,
        step_size=0.1,
        debug_info=None,
    ):
        """Sample an edge against 3-D navigable support and body clearance."""
        vec_2d = np.array([p2[0] - p1[0], p2[1] - p1[1]])
        dist_2d = np.linalg.norm(vec_2d)
        if dist_2d < 1e-6:
            return True
        num_steps = int(math.ceil(dist_2d / max(float(step_size), 1e-6)))
        ground_z = self.floor_height
        z_mode = (
            str(os.environ.get("GROUNDINGVLN_PLANNER_CLEARANCE_Z_MODE", "segment")).strip().lower()
        )

        for i in range(1, num_steps + 1):
            frac_for_z = float(i) / float(num_steps)
            inter_point_2d = np.asarray(p1[:2], dtype=np.float32) + vec_2d * frac_for_z
            if z_mode != "floor":
                sample_ground_z = float(p1[2] + (p2[2] - p1[2]) * frac_for_z)
            else:
                sample_ground_z = ground_z
            check_point = np.array([inter_point_2d[0], inter_point_2d[1], sample_ground_z])
            check_point_2 = np.array([inter_point_2d[0], inter_point_2d[1], sample_ground_z + 0.4])
            check_point_3 = np.array([inter_point_2d[0], inter_point_2d[1], sample_ground_z + 0.8])

            k_nav, _, _ = navigable_kdtree.search_radius_vector_3d(check_point, check_radius)
            # Filled stair treads are intentionally lower-density than the
            # interpolated room floor.  Relax only the support-density count on
            # a confirmed tread; obstacle checks below remain fully active.
            k_stair_ground = 0
            if stair_kdtree is not None:
                k_stair_ground, _, _ = stair_kdtree.search_radius_vector_3d(
                    check_point, max(float(check_radius), 0.18)
                )
            required_nav_points = 3 if k_stair_ground > 0 else 10
            if k_nav < required_nav_points:
                if debug_info is not None and "first_fail" not in debug_info:
                    alt_nav_counts = {}
                    try:
                        interp_z = float(p1[2] + (p2[2] - p1[2]) * frac_for_z)
                        for label, z_value in (
                            ("p1_z", float(p1[2])),
                            ("p2_z", float(p2[2])),
                            ("interp_z", interp_z),
                        ):
                            alt_point = np.array([inter_point_2d[0], inter_point_2d[1], z_value])
                            k_alt, _, _ = navigable_kdtree.search_radius_vector_3d(
                                alt_point, check_radius
                            )
                            alt_nav_counts[label] = {
                                "z": float(z_value),
                                "k_nav": int(k_alt),
                            }
                    except Exception:
                        alt_nav_counts = {"error": "alt_nav_count_failed"}
                    debug_info["first_fail"] = {
                        "reason": "insufficient_navigable_points",
                        "sample_index": int(i),
                        "num_steps": int(num_steps),
                        "check_point": self._point_debug(check_point),
                        "check_radius": float(check_radius),
                        "k_nav": int(k_nav),
                        "required_nav_points": int(required_nav_points),
                        "k_stair_ground": int(k_stair_ground),
                        "alt_nav_counts_same_xy": alt_nav_counts,
                    }
                return False

            k_obs = 0
            k_obs_2 = 0
            if obstacle_kdtree is not None:
                k_obs, _, _ = obstacle_kdtree.search_radius_vector_3d(
                    check_point_2, obstacle_radius
                )
                k_obs_2, _, _ = obstacle_kdtree.search_radius_vector_3d(
                    check_point_3, obstacle_radius
                )

            if k_obs + k_obs_2 > 0:
                if debug_info is not None and "first_fail" not in debug_info:
                    debug_info["first_fail"] = {
                        "reason": "obstacle_points_on_path",
                        "sample_index": int(i),
                        "num_steps": int(num_steps),
                        "check_point_ground": self._point_debug(check_point),
                        "check_point_mid": self._point_debug(check_point_2),
                        "check_point_high": self._point_debug(check_point_3),
                        "obstacle_radius": float(obstacle_radius),
                        "k_obs_mid": int(k_obs),
                        "k_obs_high": int(k_obs_2),
                        "k_stair_ground": int(k_stair_ground),
                    }
                return False

        return True

    def plan_path_to_target(
        self,
        target_point,
        max_distance_to_neighbor=1.0,
        max_iterations=100,
        use_waypoint_buffer=True,
        waypoint_grid_resolution=0.5,
        waypoint_cylinder_radius=0.2,
        edge_obstacle_radius=0.1,
        *,
        reachable_prefix=None,
        search_status=None,
    ):
        if reachable_prefix is not None:
            reachable_prefix.clear()
        if search_status is not None:
            search_status["budget_exhausted"] = False
        t1 = time.time()
        debug_enabled = self._planner_debug_enabled()
        debug_record = None
        if debug_enabled:
            debug_record = {
                "planner": "astar",
                "max_iterations": int(max_iterations),
                "max_distance_to_neighbor": float(max_distance_to_neighbor),
                "use_waypoint_buffer": bool(use_waypoint_buffer),
                "waypoint_grid_resolution": float(waypoint_grid_resolution),
                "waypoint_cylinder_radius": float(waypoint_cylinder_radius),
                "edge_obstacle_radius": float(edge_obstacle_radius),
                "target": self._point_debug(target_point),
                "current_position": self._point_debug(getattr(self, "current_position", None)),
                "floor_height": float(getattr(self, "floor_height", np.nan)),
                "failed_path_edge_count": int(len(self.failed_path_edges)),
            }

        goal_point = np.asarray(target_point[:3], dtype=np.float32)
        start_point = np.asarray(self.current_position[:3], dtype=np.float32).copy()
        start_point[2] += float(self.initial_floor_height)
        if reachable_prefix is not None and abs(float(goal_point[2] - start_point[2])) >= 0.30:
            reachable_prefix = None

        # Keep the normal cross-floor guard, but allow the full adjacent-floor
        # rise while a confirmed upward stair transition is active.
        height_policy = self._planner_height_policy(goal_point)
        height_diff = float(height_policy["height_diff"])
        transition_goal = bool(height_policy["transition_goal"])
        if not height_policy["allowed"]:
            logging.debug("Target is outside the supported height range.")
            if debug_record is not None:
                debug_record.update(
                    {
                        "status": "failed",
                        "failure_reason": "height_diff_too_large",
                        "height_diff": height_diff,
                        "max_height_diff": float(height_policy["base_limit"]),
                        "effective_max_height_diff": float(height_policy["effective_limit"]),
                        "stair_ascent_relaxed": bool(height_policy["stair_ascent_relaxed"]),
                        "elapsed_sec": float(time.time() - t1),
                    }
                )
                self._append_path_debug(debug_record)
            return []

        if not use_waypoint_buffer:
            self.waypoints = self.get_candidate_waypoints(
                min_distance=0.3,
                max_distance=2.5,
                waypoint_grid_resolution=float(waypoint_grid_resolution),
                cylinder_radius=float(waypoint_cylinder_radius),
            )

        buffered_waypoints = np.asarray(self.waypoints, dtype=np.float32)
        if buffered_waypoints.ndim != 2 or buffered_waypoints.shape[1] < 3:
            buffered_waypoints = np.empty((0, 3), dtype=np.float32)
        else:
            buffered_waypoints = buffered_waypoints[:, :3]

        bridge_waypoints = np.empty((0, 3), dtype=np.float32)
        if self._transition_fresh() and not self.transition_support_pcd.is_empty():
            bridge_waypoints = (
                self.transition_support_pcd.voxel_down_sample(
                    float(os.environ.get("GROUNDINGVLN_TRANSITION_NODE_RESOLUTION", "0.18"))
                )
                .point.positions.cpu()
                .numpy()[:, :3]
                .astype(np.float32, copy=False)
            )
        planner_waypoints = (
            np.vstack([buffered_waypoints, bridge_waypoints])
            if bridge_waypoints.size
            else buffered_waypoints
        )

        if planner_waypoints.shape[0] == 0:
            logging.debug("No reachable waypoint.")
            if debug_record is not None:
                debug_record.update(
                    {
                        "status": "failed",
                        "failure_reason": "no_waypoints",
                        "elapsed_sec": float(time.time() - t1),
                    }
                )
                self._append_path_debug(debug_record)
            return []

        navigable_kdtree = (
            None
            if self.navigable_pcd.is_empty()
            else o3d.geometry.KDTreeFlann(self.navigable_pcd.to_legacy())
        )
        if navigable_kdtree is None:
            reachable_prefix = None
        obstacle_kdtree = (
            None
            if self.obstacle_pcd.is_empty()
            else o3d.geometry.KDTreeFlann(self.obstacle_pcd.to_legacy())
        )
        stair_kdtree = (
            None
            if self.stair_pcd.is_empty()
            else o3d.geometry.KDTreeFlann(self.stair_pcd.to_legacy())
        )

        if debug_record is not None:
            debug_record.update(
                {
                    "start": self._point_debug(start_point),
                    "goal": self._point_debug(goal_point),
                    "waypoint_count": int(buffered_waypoints.shape[0]),
                    "transition_waypoint_count": int(bridge_waypoints.shape[0]),
                    "transition_goal": bool(transition_goal),
                    "height_diff": float(height_diff),
                    "max_height_diff": float(height_policy["base_limit"]),
                    "effective_max_height_diff": float(height_policy["effective_limit"]),
                    "stair_ascent_relaxed": bool(height_policy["stair_ascent_relaxed"]),
                }
            )

        nodes = np.vstack([planner_waypoints, start_point[None, :], goal_point[None, :]]).astype(
            np.float32
        )

        nodes_unique, unique_idx = np.unique(nodes, axis=0, return_index=True)
        nodes = nodes_unique[np.argsort(unique_idx)]

        def _find_idx(arr, p):
            m = np.where(np.all(arr == p, axis=1))[0]
            if m.size > 0:
                return int(m[0])

            d2 = np.sum((arr - p[None, :]) ** 2, axis=1)
            return int(np.argmin(d2))

        start_node_idx = _find_idx(nodes, start_point)
        goal_node_idx = _find_idx(nodes, goal_point)

        n_nodes = nodes.shape[0]
        if n_nodes == 0:
            if debug_record is not None:
                debug_record.update(
                    {
                        "status": "failed",
                        "failure_reason": "no_nodes",
                        "elapsed_sec": float(time.time() - t1),
                    }
                )
                self._append_path_debug(debug_record)
            return []

        # Radius queries preserve the graph but only enumerate neighbors of
        # expanded nodes. Dense floor maps may contain thousands of others.
        node_pcd = o3d.geometry.PointCloud()
        query_points = nodes.astype(np.float64)
        node_pcd.points = o3d.utility.Vector3dVector(query_points)
        node_kdtree = o3d.geometry.KDTreeFlann(node_pcd)
        neighbor_radius = float(max_distance_to_neighbor) + 1e-6

        def graph_neighbors(i):
            k, idxs, _ = node_kdtree.search_radius_vector_3d(query_points[i], neighbor_radius)
            if k <= 1:
                return []
            pz = nodes[i, 2]
            # Skip self, constrain step height, and reject vertical-only links
            # between overlapping floors.  Real adjacent treads have a
            # non-zero horizontal run.
            cand = []
            for j in idxs:
                if j == i:
                    continue
                dz = abs(float(pz - nodes[j, 2]))
                dxy = float(np.linalg.norm(nodes[i, :2] - nodes[j, :2]))
                if dz <= 0.3 and not (dz > 0.05 and dxy < 0.05):
                    cand.append(j)
            return cand

        neighbors = None
        if debug_record is not None:
            neighbors = [graph_neighbors(i) for i in range(n_nodes)]
            degrees = np.asarray([len(item) for item in neighbors], dtype=np.int32)
            wp_nodes = planner_waypoints
            if wp_nodes.size:
                start_nearest = float(
                    np.min(np.linalg.norm(wp_nodes - start_point[None, :], axis=1))
                )
                goal_nearest = float(np.min(np.linalg.norm(wp_nodes - goal_point[None, :], axis=1)))
            else:
                start_nearest = None
                goal_nearest = None
            debug_record.update(
                {
                    "n_nodes": int(n_nodes),
                    "start_node_idx": int(start_node_idx),
                    "goal_node_idx": int(goal_node_idx),
                    "start_degree": int(len(neighbors[start_node_idx])),
                    "goal_degree": int(len(neighbors[goal_node_idx])),
                    "zero_degree_nodes": int(np.sum(degrees == 0)),
                    "avg_degree": float(np.mean(degrees)) if degrees.size else 0.0,
                    "start_nearest_waypoint_dist": start_nearest,
                    "goal_nearest_waypoint_dist": goal_nearest,
                }
            )

        goal_xyz = nodes[goal_node_idx]

        def heuristic_idx(i: int) -> float:
            d = nodes[i] - goal_xyz
            return float(np.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]))

        open_heap = []
        came_from = np.full((n_nodes,), -1, dtype=np.int32)

        g_score = np.full((n_nodes,), np.inf, dtype=np.float64)
        f_score = np.full((n_nodes,), np.inf, dtype=np.float64)

        g_score[start_node_idx] = 0.0
        f0 = heuristic_idx(start_node_idx)
        f_score[start_node_idx] = f0
        heapq.heappush(open_heap, (f0, start_node_idx))

        def trace_path(index):
            path = []
            while index != -1:
                path.append(tuple(nodes[index].tolist()))
                index = came_from[index]
            return list(reversed(path))

        prefix_endpoint = start_node_idx
        prefix_distance = f0

        def save_reachable_prefix():
            if (
                reachable_prefix is None
                or prefix_endpoint == start_node_idx
                or f0 - prefix_distance < 0.65
            ):
                return
            path = trace_path(prefix_endpoint)
            if np.ptp(np.asarray(path)[:, 2]) < 0.35:
                reachable_prefix.extend(path)

        iterations = 0
        stale_heap_entries = 0
        edges_skipped_no_improvement = 0
        edges_considered = 0
        edges_rejected_clearance = 0
        edges_rejected_failed = 0
        first_edge_clear_fail = None
        first_failed_edge = None

        effective_max_iterations = int(max_iterations)
        if bridge_waypoints.size:
            effective_max_iterations = max(effective_max_iterations, 250)

        while open_heap:
            current_f, current_idx = heapq.heappop(open_heap)

            # Superseded costs do not expand a node or consume search budget.
            if current_f > f_score[current_idx]:
                stale_heap_entries += 1
                continue

            if current_idx == goal_node_idx:
                path = trace_path(current_idx)

                if debug_record is not None:
                    debug_record.update(
                        {
                            "status": "success",
                            "path_length": int(len(path)),
                            "iterations": int(iterations),
                            "stale_heap_entries": stale_heap_entries,
                            "edges_skipped_no_improvement": edges_skipped_no_improvement,
                            "edges_considered": int(edges_considered),
                            "edges_rejected_clearance": int(edges_rejected_clearance),
                            "edges_rejected_failed": int(edges_rejected_failed),
                            "first_failed_edge": first_failed_edge,
                            "first_edge_clear_fail": first_edge_clear_fail,
                            "elapsed_sec": float(time.time() - t1),
                        }
                    )
                    self._append_path_debug(debug_record)
                return path

            if reachable_prefix is not None and g_score[current_idx] <= 2.5:
                distance_to_goal = heuristic_idx(current_idx)
                if distance_to_goal < prefix_distance:
                    prefix_endpoint = current_idx
                    prefix_distance = distance_to_goal
            if iterations >= effective_max_iterations:
                logging.debug(
                    f"[plan_path_to_target] Node expansion limit reached ({effective_max_iterations})."
                )
                if search_status is not None:
                    search_status["budget_exhausted"] = True
                if debug_record is not None:
                    debug_record.update(
                        {
                            "status": "failed",
                            "failure_reason": "max_iterations",
                            "iterations": int(iterations),
                            "stale_heap_entries": stale_heap_entries,
                            "edges_skipped_no_improvement": edges_skipped_no_improvement,
                            "open_heap_size": len(open_heap) + 1,
                            "edges_considered": int(edges_considered),
                            "edges_rejected_clearance": int(edges_rejected_clearance),
                            "edges_rejected_failed": int(edges_rejected_failed),
                            "first_failed_edge": first_failed_edge,
                            "first_edge_clear_fail": first_edge_clear_fail,
                            "elapsed_sec": float(time.time() - t1),
                        }
                    )
                    self._append_path_debug(debug_record)
                save_reachable_prefix()
                return []
            iterations += 1
            p_cur = nodes[current_idx]

            adjacent = graph_neighbors(current_idx) if neighbors is None else neighbors[current_idx]
            for neighbor_idx in adjacent:
                p_nei = nodes[neighbor_idx]
                edges_considered += 1
                d = p_cur - p_nei
                edge_cost = float(np.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]))
                tentative_g = g_score[current_idx] + edge_cost
                if not (tentative_g < g_score[neighbor_idx]):
                    edges_skipped_no_improvement += 1
                    continue

                failed_edge = self.failed_path_edge_for_segment(p_cur, p_nei)
                if failed_edge is not None:
                    edges_rejected_failed += 1
                    if first_failed_edge is None:
                        first_failed_edge = {
                            "from": self._point_debug(p_cur),
                            "to": self._point_debug(p_nei),
                            "blocked_by": failed_edge,
                        }
                    continue

                if navigable_kdtree is not None:
                    clear_debug = {} if debug_record is not None else None
                    if not self._is_path_clear(
                        p_cur,
                        p_nei,
                        navigable_kdtree,
                        obstacle_kdtree,
                        stair_kdtree,
                        check_radius=0.2,
                        obstacle_radius=float(edge_obstacle_radius),
                        step_size=0.2,
                        debug_info=clear_debug,
                    ):
                        edges_rejected_clearance += 1
                        if first_edge_clear_fail is None and clear_debug is not None:
                            first_edge_clear_fail = {
                                "from": self._point_debug(p_cur),
                                "to": self._point_debug(p_nei),
                                **clear_debug,
                            }
                        continue

                came_from[neighbor_idx] = current_idx
                g_score[neighbor_idx] = tentative_g
                new_f = tentative_g + heuristic_idx(neighbor_idx)
                f_score[neighbor_idx] = new_f
                heapq.heappush(open_heap, (new_f, neighbor_idx))

        if debug_record is not None:
            debug_record.update(
                {
                    "status": "failed",
                    "failure_reason": "open_heap_exhausted",
                    "iterations": int(iterations),
                    "stale_heap_entries": stale_heap_entries,
                    "edges_skipped_no_improvement": edges_skipped_no_improvement,
                    "edges_considered": int(edges_considered),
                    "edges_rejected_clearance": int(edges_rejected_clearance),
                    "edges_rejected_failed": int(edges_rejected_failed),
                    "first_failed_edge": first_failed_edge,
                    "first_edge_clear_fail": first_edge_clear_fail,
                    "elapsed_sec": float(time.time() - t1),
                }
            )
            self._append_path_debug(debug_record)
        save_reachable_prefix()
        return []

    def has_observed_flat_waypoint_clearance(self, target):
        """Check the straight segment to a same-floor waypoint on the current map."""
        if self.navigable_pcd.is_empty() or self._transition_fresh():
            return False
        start = np.asarray(self.current_position, dtype=np.float32).copy()
        start[2] += self.initial_floor_height
        end = np.asarray(target, dtype=np.float32)
        if (
            end.shape != (3,)
            or not np.isfinite(start).all()
            or not np.isfinite(end).all()
            or abs(float(end[2] - start[2])) > 0.15
            or self.is_path_edge_blocked(start, end)
        ):
            return False
        floor = o3d.geometry.KDTreeFlann(self.navigable_pcd.to_legacy())
        obstacles = (
            None
            if self.obstacle_pcd.is_empty()
            else o3d.geometry.KDTreeFlann(self.obstacle_pcd.to_legacy())
        )
        return self._is_path_clear(
            start,
            end,
            floor,
            obstacles,
            check_radius=0.20,
            obstacle_radius=0.14,
            step_size=0.12,
        )

    def plan_visible_floor_approach(self, direction_xy):
        """Find a short, checked same-floor segment in the requested view direction."""
        visible_floor = self.current_view_navigable_pcd
        if visible_floor.is_empty() or self._transition_fresh():
            return []
        direction = np.asarray(direction_xy, dtype=np.float64)
        length = np.linalg.norm(direction)
        if direction.shape != (2,) or not np.isfinite(length) or length < 1e-6:
            return []
        direction = direction / length
        start = np.asarray(self.current_position, dtype=np.float32).copy()
        start[2] += float(self.initial_floor_height)
        if not np.isfinite(start).all():
            return []
        floor_tree = o3d.geometry.KDTreeFlann(visible_floor.to_legacy())
        obstacle_tree = (
            None
            if self.obstacle_pcd.is_empty()
            else o3d.geometry.KDTreeFlann(self.obstacle_pcd.to_legacy())
        )
        normal = np.array([-direction[1], direction[0]])
        for distance in (1.10, 0.80, 0.55, 0.45):
            for offset in (0, -12, 12, -24, 24):
                angle = math.radians(offset)
                end = start.copy()
                end[:2] += distance * (math.cos(angle) * direction + math.sin(angle) * normal)
                if self.failed_path_edge_for_segment(start, end) is None and self._is_path_clear(
                    start,
                    end,
                    floor_tree,
                    obstacle_tree,
                    check_radius=0.20,
                    obstacle_radius=0.14,
                    step_size=0.12,
                ):
                    return [tuple(start.tolist()), tuple(end.tolist())]
        return []

    def plan_path_to_target_naive(self, target_point, step_length=1.0, clearance_step=0.2):
        try:
            t1 = time.time()
            debug_enabled = self._planner_debug_enabled()
            debug_record = None
            tp = np.asarray(target_point, dtype=np.float32)
            if debug_enabled:
                debug_record = {
                    "planner": "naive_straight",
                    "target": self._point_debug(tp),
                    "current_position": self._point_debug(getattr(self, "current_position", None)),
                    "floor_height": float(getattr(self, "floor_height", np.nan)),
                    "step_length": float(step_length),
                    "clearance_step": float(clearance_step),
                    "failed_path_edge_count": int(len(self.failed_path_edges)),
                }

            height_policy = self._planner_height_policy(tp)
            foot_z = float(self.current_position[2] + self.initial_floor_height)
            height_diff = float(height_policy["height_diff"])
            if not height_policy["allowed"]:
                if debug_record is not None:
                    debug_record.update(
                        {
                            "status": "failed",
                            "failure_reason": "height_diff_too_large",
                            "height_diff": height_diff,
                            "max_height_diff": float(height_policy["base_limit"]),
                            "effective_max_height_diff": float(height_policy["effective_limit"]),
                            "stair_ascent_relaxed": bool(height_policy["stair_ascent_relaxed"]),
                            "elapsed_sec": float(time.time() - t1),
                        }
                    )
                    self._append_path_debug(debug_record)
                return []

            start_point = np.asarray(self.current_position, dtype=np.float32).copy()
            start_point[2] = foot_z
            vec2d = tp[:2] - start_point[:2]
            dist2d = float(np.linalg.norm(vec2d))
            if debug_record is not None:
                debug_record.update(
                    {
                        "start": self._point_debug(start_point),
                        "goal": self._point_debug(tp),
                        "dist2d": float(dist2d),
                        "height_diff": float(height_diff),
                        "max_height_diff": float(height_policy["base_limit"]),
                        "effective_max_height_diff": float(height_policy["effective_limit"]),
                        "stair_ascent_relaxed": bool(height_policy["stair_ascent_relaxed"]),
                    }
                )
            max_height_delta = float(
                os.environ.get("GROUNDINGVLN_PLANNER_NAIVE_MAX_HEIGHT_DELTA", "0.3")
            )
            height_delta = float(abs(float(tp[2]) - float(start_point[2])))
            effective_height_delta = max_height_delta
            if max_height_delta >= 0.0 and height_policy["stair_ascent_relaxed"]:
                ascent_limit = float(height_policy["effective_limit"])
                effective_height_delta = (
                    -1.0 if ascent_limit < 0.0 else max(max_height_delta, ascent_limit)
                )
            if effective_height_delta >= 0 and height_delta > effective_height_delta:
                if debug_record is not None:
                    debug_record.update(
                        {
                            "status": "failed",
                            "failure_reason": "height_delta_too_large_for_naive",
                            "height_delta": height_delta,
                            "max_height_delta": float(max_height_delta),
                            "effective_max_height_delta": float(effective_height_delta),
                            "stair_ascent_relaxed": bool(height_policy["stair_ascent_relaxed"]),
                            "elapsed_sec": float(time.time() - t1),
                        }
                    )
                    self._append_path_debug(debug_record)
                return []
            if dist2d < 1e-6:
                if debug_record is not None:
                    debug_record.update(
                        {
                            "status": "success",
                            "path_length": 2,
                            "elapsed_sec": float(time.time() - t1),
                        }
                    )
                    self._append_path_debug(debug_record)
                return [tuple(start_point.tolist()), tuple(tp.tolist())]

            failed_edge = self.failed_path_edge_for_segment(start_point, tp)
            if failed_edge is not None:
                if debug_record is not None:
                    debug_record.update(
                        {
                            "status": "failed",
                            "failure_reason": "runtime_failed_edge_blocked",
                            "blocked_by": failed_edge,
                            "elapsed_sec": float(time.time() - t1),
                        }
                    )
                    self._append_path_debug(debug_record)
                return []

            dir2d = vec2d / dist2d
            n_steps = int(dist2d // step_length)

            if self.navigable_pcd.is_empty():
                navigable_kdtree = None
            else:
                navigable_kdtree = o3d.geometry.KDTreeFlann(self.navigable_pcd.to_legacy())

            if self.obstacle_pcd.is_empty():
                obstacle_kdtree = None
            else:
                obstacle_kdtree = o3d.geometry.KDTreeFlann(self.obstacle_pcd.to_legacy())

            if self.stair_pcd.is_empty():
                stair_kdtree = None
            else:
                stair_kdtree = o3d.geometry.KDTreeFlann(self.stair_pcd.to_legacy())

            audit = getattr(self, "naive_support_audit", None)
            require_support = audit is not None and audit["required"]
            if audit is not None:
                audit["empty_navigable_cloud"] += int(navigable_kdtree is None)
                audit["empty_obstacle_cloud"] += int(obstacle_kdtree is None)
            if require_support and navigable_kdtree is None:
                if debug_record is not None:
                    debug_record.update(
                        status="failed", failure_reason="no_navigable_support_cloud"
                    )
                    self._append_path_debug(debug_record)
                return []

            if not require_support and (navigable_kdtree is None or obstacle_kdtree is None):
                path = [tuple(start_point.tolist())]
                for i in range(1, n_steps + 1):
                    seg_len = min(step_length * i, dist2d)
                    p2 = start_point.copy()
                    p2[0] += dir2d[0] * seg_len
                    p2[1] += dir2d[1] * seg_len

                    p2[2] = start_point[2] + (tp[2] - start_point[2]) * (seg_len / (dist2d + 1e-6))
                    path.append(tuple(p2.tolist()))
                path.append(tuple(tp.tolist()))
                if debug_record is not None:
                    debug_record.update(
                        {
                            "status": "success",
                            "path_length": int(len(path)),
                            "fallback_no_kdtree": True,
                            "elapsed_sec": float(time.time() - t1),
                        }
                    )
                    self._append_path_debug(debug_record)
                return path

            clear_debug = {} if debug_record is not None else None
            clear = self._is_path_clear(
                start_point,
                tp,
                navigable_kdtree,
                obstacle_kdtree,
                stair_kdtree=stair_kdtree,
                check_radius=0.3,
                obstacle_radius=0.2,
                step_size=clearance_step,
                debug_info=clear_debug,
            )
            if not clear:
                if require_support and obstacle_kdtree is None:
                    audit["rejected_with_empty_obstacle_cloud"] += 1
                if debug_record is not None:
                    debug_record.update(
                        {
                            "status": "failed",
                            "failure_reason": "path_not_clear",
                            "clearance": clear_debug,
                            "elapsed_sec": float(time.time() - t1),
                        }
                    )
                    self._append_path_debug(debug_record)
                return []

            path = [tuple(start_point.tolist())]
            for i in range(1, n_steps + 1):
                seg_len = min(step_length * i, dist2d)
                p2 = start_point.copy()
                p2[0] += dir2d[0] * seg_len
                p2[1] += dir2d[1] * seg_len
                p2[2] = start_point[2] + (tp[2] - start_point[2]) * (seg_len / (dist2d + 1e-6))
                path.append(tuple(p2.tolist()))

            if path[-1] != tuple(tp.tolist()):
                path.append(tuple(tp.tolist()))
            if debug_record is not None:
                debug_record.update(
                    {
                        "status": "success",
                        "path_length": int(len(path)),
                        "elapsed_sec": float(time.time() - t1),
                    }
                )
                self._append_path_debug(debug_record)
            return path
        except Exception as e:
            logging.debug(f"[plan_path_to_target_naive] Error: {e}")
            return []

    def _identify_and_process_stairs(
        self,
        scene_pcd,
        normal_radius=0.16,
        normal_max_nn=30,
        stair_min_abs_z=0.15,
        stair_max_abs_z=0.78,
        stair_cluster_eps=0.12,
        stair_cluster_min_points=60,
        stair_min_height_span=0.36,
        platform_abs_z_thresh=0.85,
        platform_z_delta=0.08,
        platform_cluster_eps=0.12,
        platform_cluster_min_points=20,
        platform_min_points_total=30,
        bbox_xy_expand=0.25,
        stair_min_xy_extent=0.45,
        stair_min_height_bins=2,
        stair_min_axis_z_corr=0.45,
        enable_tread_detection=True,
        tread_abs_z_thresh=0.82,
        tread_z_delta=0.060,
        tread_axis_expand=0.30,
        tread_side_expand=0.22,
        tread_cluster_min_points=10,
        _profile=True,
    ):
        """Detect confirmed stair treads and their connected landings.

        Non-horizontal points are proposal seeds only.  A proposal is accepted
        only when horizontal points inside its oriented corridor form a regular,
        monotonic sequence of at least two tread levels.  The returned cloud is
        made from the recovered tread surfaces (plus a conservative support
        grid), not from the hollow edge frame that produced the proposal.
        """

        def empty():
            return o3d.t.geometry.PointCloud(self.pcd_device)

        def _register_miss():
            self._stair_track_misses += 1
            if self._stair_track_misses > 4:
                self._stair_track_streak = 0
                self._stair_track_center = None
                self._stair_track_axis = None

        self.platform_pcd = empty()
        if (
            not enable_tread_detection
            or scene_pcd.is_empty()
            or len(scene_pcd.point.positions) < 100
        ):
            _register_miss()
            return empty()

        t0 = time.perf_counter()

        def _voxel_cc_cluster(points_np, voxel, min_points, neighbor_range=1):
            from groundingvln.execution.mapping.voxel_components import (
                voxel_connected_components,
            )

            if points_np is None or points_np.shape[0] == 0:
                return []
            voxel = max(float(voxel), float(self.pcd_resolution), 1e-3)
            return voxel_connected_components(points_np, voxel, min_points, neighbor_range)

        def _fit_seed_model(seed_pts):
            if seed_pts.shape[0] < int(stair_cluster_min_points):
                return None
            xy = seed_pts[:, :2].astype(np.float64, copy=False)
            z = seed_pts[:, 2].astype(np.float64, copy=False)
            height_span = float(np.percentile(z, 95) - np.percentile(z, 5))
            if height_span < float(stair_min_height_span):
                return None
            design = np.column_stack([xy, np.ones(xy.shape[0])])
            try:
                coeff, _, _, _ = np.linalg.lstsq(design, z, rcond=None)
            except np.linalg.LinAlgError:
                return None
            gradient = coeff[:2]
            slope = float(np.linalg.norm(gradient))
            # Roughly 9--60 degrees.  The regular tread sequence below is the
            # stronger test; this merely removes walls and nearly-flat clutter.
            if not 0.14 <= slope <= 1.75:
                return None
            axis = gradient / max(slope, 1e-6)  # points toward increasing z
            side_axis = np.array([-axis[1], axis[0]], dtype=np.float64)
            along = xy @ axis
            side = xy @ side_axis
            along_span = float(np.percentile(along, 95) - np.percentile(along, 5))
            if along_span < float(stair_min_xy_extent):
                return None
            corr = np.corrcoef(along, z)[0, 1]
            if not np.isfinite(corr) or float(corr) < float(stair_min_axis_z_corr):
                return None
            predicted = design @ coeff
            residual_std = float(np.std(z - predicted))
            # A straight flight is nearly planar, but a quarter-turn winder is
            # deliberately not: its elevation follows an arc and the best
            # single z=f(x,y) chord fit has a much larger residual (ep3 reaches
            # about 0.58 m after several accumulated views).  The fitted model
            # is only a proposal axis; regular tread spacing, smooth centreline,
            # head clearance and a connected landing remain the acceptance
            # tests below.
            if residual_std > 0.65:
                return None
            return {
                "axis": axis,
                "side_axis": side_axis,
                "center": np.median(xy, axis=0),
                "along_min": float(np.percentile(along, 3)),
                "along_max": float(np.percentile(along, 97)),
                "side_center": float(np.median(side)),
                "side_seed_span": float(np.percentile(side, 95) - np.percentile(side, 5)),
                "z_min": float(np.percentile(z, 3)),
                "z_max": float(np.percentile(z, 97)),
                "slope": slope,
                "corr": float(corr),
            }

        def _level_records(candidate_pts, candidate_global_indices, model):
            if candidate_pts.shape[0] < int(tread_cluster_min_points * 4):
                return []
            order = np.argsort(candidate_pts[:, 2])
            sorted_z = candidate_pts[order, 2]
            split_at = np.where(np.diff(sorted_z) > float(tread_z_delta))[0] + 1
            groups = [
                part.astype(np.int64, copy=False) for part in np.split(order, split_at) if part.size
            ]

            levels = []
            rejected_level_components = []
            axis = model["axis"]
            side_axis = model["side_axis"]
            instruction_relaxed = bool(getattr(self, "stair_instruction_prior", False))
            min_observed_tread_width = 0.05 if instruction_relaxed else 0.36
            for group in groups:
                group_pts = candidate_pts[group]
                # A z slice may contain a tread, a shelf and a distant floor
                # patch.  Split it spatially before measuring its extent; using
                # all points at the same height would create a synthetic surface
                # across the empty gap between unrelated objects.
                components = _voxel_cc_cluster(
                    group_pts,
                    voxel=max(float(self.grid_resolution), 0.08),
                    min_points=tread_cluster_min_points,
                    neighbor_range=1,
                )
                for component in components:
                    pts = group_pts[component]
                    z_std = float(np.std(pts[:, 2]))
                    max_tread_z_std = 0.075 if instruction_relaxed else 0.05
                    if z_std > max_tread_z_std:
                        if stair_debug:
                            rejected_level_components.append(
                                (int(pts.shape[0]), z_std, 0.0, 0.0, "z_std")
                            )
                        continue
                    along = pts[:, :2] @ axis
                    side = pts[:, :2] @ side_axis
                    side_lo, side_hi = np.percentile(side, [10, 90])
                    along_lo, along_hi = np.percentile(along, [8, 92])
                    if float(side_hi - side_lo) < min_observed_tread_width:
                        if stair_debug:
                            rejected_level_components.append(
                                (
                                    int(pts.shape[0]),
                                    z_std,
                                    float(side_hi - side_lo),
                                    float(along_hi - along_lo),
                                    "width",
                                )
                            )
                        continue
                    if float(along_hi - along_lo) < 0.020:
                        if stair_debug:
                            rejected_level_components.append(
                                (
                                    int(pts.shape[0]),
                                    z_std,
                                    float(side_hi - side_lo),
                                    float(along_hi - along_lo),
                                    "depth",
                                )
                            )
                        continue
                    component_in_group = group[component]
                    levels.append(
                        {
                            "z": float(np.median(pts[:, 2])),
                            "along": float(np.median(along)),
                            "center_xy": np.median(pts[:, :2], axis=0),
                            "along_lo": float(along_lo),
                            "along_hi": float(along_hi),
                            "side_lo": float(side_lo),
                            "side_hi": float(side_hi),
                            "indices": candidate_global_indices[component_in_group],
                            "points": pts,
                        }
                    )
            if stair_debug and not levels:
                logging.debug(
                    "[StairDetectDebug] no tread levels "
                    f"height_groups={[int(group.size) for group in groups]}, "
                    "rejected_components="
                    + str(
                        [
                            {
                                "points": item[0],
                                "z_std": round(item[1], 3),
                                "width": round(item[2], 3),
                                "depth": round(item[3], 3),
                                "reason": item[4],
                            }
                            for item in rejected_level_components
                        ]
                    )
                )
            return sorted(levels, key=lambda item: item["z"])

        min_tread_levels = max(2, int(stair_min_height_bins))

        def _best_regular_chain(levels):
            # Two regular horizontal tread levels are sufficient.  Landing,
            # headroom, run, anchoring and furniture checks still apply below.
            min_chain_levels = min_tread_levels
            instruction_relaxed = bool(getattr(self, "stair_instruction_prior", False))
            if len(levels) < min_chain_levels:
                return []

            def _validate_chain(chain, curved=False):
                if len(chain) < min_chain_levels:
                    return []
                rises = np.diff([item["z"] for item in chain])
                centers_xy = np.asarray([item["center_xy"] for item in chain], dtype=np.float64)
                step_lengths = np.linalg.norm(np.diff(centers_xy, axis=0), axis=1)
                if len(chain) == 2:
                    min_height_span, min_path_run = (
                        (0.08, 0.08) if instruction_relaxed else (0.10, 0.10)
                    )
                elif len(chain) == 3:
                    min_height_span, min_path_run = 0.30, 0.30
                else:
                    min_height_span = float(stair_min_height_span)
                    min_path_run = 0.45
                if (
                    float(chain[-1]["z"] - chain[0]["z"]) < min_height_span
                    or float(np.sum(step_lengths)) < min_path_run
                ):
                    return []
                rise_median = float(np.median(rises))
                rise_mad = float(np.median(np.abs(rises - rise_median)))
                min_regular_rise = 0.05 if instruction_relaxed else 0.08
                max_regular_rise = 0.50 if instruction_relaxed else 0.29
                max_rise_mad = 0.20 if instruction_relaxed else 0.075
                if (
                    not min_regular_rise <= rise_median <= max_regular_rise
                    or rise_mad > max_rise_mad
                ):
                    return []

                if curved:
                    # A missing/occluded winder tread appears as one larger
                    # rise and chord.  Normalize each XY jump by the inferred
                    # number of risers before checking run regularity.
                    inferred_rise = min(rise_median, 0.18) if instruction_relaxed else rise_median
                    inferred_steps = np.maximum(
                        1, np.rint(rises / max(inferred_rise, 1e-6)).astype(np.int32)
                    )
                    normalized_runs = step_lengths / inferred_steps
                    run_median = float(np.median(normalized_runs))
                    run_mad = float(np.median(np.abs(normalized_runs - run_median)))
                    max_normalized_run = 0.90 if instruction_relaxed else 0.58
                    max_run_mad = 0.35 if instruction_relaxed else 0.18
                    if not 0.05 <= run_median <= max_normalized_run or run_mad > max_run_mad:
                        return []
                else:
                    runs = np.diff([item["along"] for item in chain])
                    if np.any(runs <= 0):
                        return []
                    run_median = float(np.median(runs))
                    run_mad = float(np.median(np.abs(runs - run_median)))
                    max_straight_run = 1.25 if instruction_relaxed else 0.58
                    max_straight_run_mad = 0.35 if instruction_relaxed else 0.16
                    if not 0.04 <= run_median <= max_straight_run or run_mad > max_straight_run_mad:
                        return []
                tagged = [dict(item) for item in chain]
                for item in tagged:
                    item["chain_kind"] = "curved" if curved else "straight"
                return tagged

            # First prefer the stricter straight-flight dynamic program.
            paths = [[i] for i in range(len(levels))]
            for j in range(len(levels)):
                for i in range(j):
                    rise = levels[j]["z"] - levels[i]["z"]
                    run = levels[j]["along"] - levels[i]["along"]
                    width_i = levels[i]["side_hi"] - levels[i]["side_lo"]
                    width_j = levels[j]["side_hi"] - levels[j]["side_lo"]
                    overlap = max(
                        0.0,
                        min(levels[i]["side_hi"], levels[j]["side_hi"])
                        - max(levels[i]["side_lo"], levels[j]["side_lo"]),
                    )
                    overlap_ratio = overlap / max(min(width_i, width_j), 1e-6)
                    min_overlap = 0.05 if instruction_relaxed else 0.22
                    max_pair_rise = 0.55 if instruction_relaxed else 0.36
                    max_pair_run = 1.35 if instruction_relaxed else 0.78
                    if (
                        0.05 <= rise <= max_pair_rise
                        and 0.04 <= run <= max_pair_run
                        and overlap_ratio >= min_overlap
                        and len(paths[i]) + 1 > len(paths[j])
                    ):
                        paths[j] = paths[i] + [j]
            straight_chains = []
            seen_paths = set()
            for path in sorted(paths, key=len, reverse=True):
                path_key = tuple(path)
                if path_key in seen_paths:
                    continue
                seen_paths.add(path_key)
                candidate = _validate_chain([levels[i] for i in path], curved=False)
                if candidate:
                    straight_chains.append(candidate)

            # In some MP3D stair views (ep1235), the edge connected component
            # includes the railing, adjacent wall and upper landing.  The seed
            # plane still proposes the correct area, but its gradient points
            # diagonally across the flight.  Real tread surfaces then have
            # regular heights and an almost straight sequence of XY centres,
            # yet appear not to overlap in that incorrect lateral frame.
            #
            # When the route instruction explicitly mentions stairs, recover
            # such a flight by fitting a new axis to the tread centres.  This
            # remains geometry-gated by regular rises, a coherent centreline,
            # sufficient tread width, headroom,
            # a connected landing/anchored endpoint and the furniture veto all
            # still have to pass below.
            if (
                bool(getattr(self, "stair_instruction_prior", False))
                and len(levels) >= min_tread_levels
            ):
                paths_by_end = [[(index,)] for index in range(len(levels))]
                for end in range(len(levels)):
                    candidates_for_end = list(paths_by_end[end])
                    for start in range(end):
                        rise = float(levels[end]["z"] - levels[start]["z"])
                        xy_run = float(
                            np.linalg.norm(levels[end]["center_xy"] - levels[start]["center_xy"])
                        )
                        if not (0.05 <= rise <= 0.55 and 0.04 <= xy_run <= 1.50):
                            continue
                        for path in paths_by_end[start]:
                            extended = path + (end,)
                            if len(extended) >= 3:
                                path_rises = np.diff([levels[item]["z"] for item in extended])
                                median_rise = float(np.median(path_rises))
                                if (
                                    not 0.05 <= median_rise <= 0.50
                                    or float(np.median(np.abs(path_rises - median_rise))) > 0.20
                                ):
                                    continue
                            candidates_for_end.append(extended)
                    # Prevent combinatorial growth in cluttered rooms while
                    # retaining alternatives that skip a spurious height band.
                    candidates_for_end = sorted(set(candidates_for_end), key=len, reverse=True)[:16]
                    paths_by_end[end] = candidates_for_end

                refit_paths = sorted(
                    {
                        path
                        for paths in paths_by_end
                        for path in paths
                        if len(path) >= min_tread_levels
                    },
                    key=len,
                    reverse=True,
                )
                for path in refit_paths:
                    raw_chain = [levels[index] for index in path]
                    centers_xy = np.asarray(
                        [item["center_xy"] for item in raw_chain], dtype=np.float64
                    )
                    heights = np.asarray([item["z"] for item in raw_chain], dtype=np.float64)
                    centered = centers_xy - np.mean(centers_xy, axis=0, keepdims=True)
                    try:
                        _, _, vh = np.linalg.svd(centered, full_matrices=False)
                    except np.linalg.LinAlgError:
                        continue
                    refit_axis = vh[0]
                    refit_along = centers_xy @ refit_axis
                    corr = np.corrcoef(refit_along, heights)[0, 1]
                    if not np.isfinite(corr):
                        continue
                    if corr < 0.0:
                        refit_axis = -refit_axis
                        refit_along = -refit_along
                        corr = -corr
                    refit_side_axis = np.array([-refit_axis[1], refit_axis[0]], dtype=np.float64)
                    cross_track = centers_xy @ refit_side_axis
                    cross_residual = np.abs(cross_track - np.median(cross_track))
                    if (
                        corr < 0.65
                        or bool(np.any(np.diff(refit_along) <= 0.02))
                        or float(np.median(cross_residual)) > 0.30
                        or float(np.max(cross_residual)) > 0.70
                    ):
                        continue

                    refit_chain = []
                    widths = []
                    for item in raw_chain:
                        tagged = dict(item)
                        item_points = item["points"]
                        item_along = item_points[:, :2] @ refit_axis
                        item_side = item_points[:, :2] @ refit_side_axis
                        tagged["along"] = float(np.median(item_along))
                        tagged["along_lo"], tagged["along_hi"] = map(
                            float, np.percentile(item_along, [8, 92])
                        )
                        tagged["side_lo"], tagged["side_hi"] = map(
                            float, np.percentile(item_side, [10, 90])
                        )
                        tagged["refit_axis"] = refit_axis
                        tagged["refit_side_axis"] = refit_side_axis
                        widths.append(tagged["side_hi"] - tagged["side_lo"])
                        refit_chain.append(tagged)
                    if float(np.median(widths)) < 0.10 or float(np.min(widths)) < 0.05:
                        continue
                    candidate = _validate_chain(refit_chain, curved=False)
                    if candidate and _corridor_profile(candidate) is not None:
                        straight_chains.append(candidate)

            # A real 90-degree winder is not monotonic along one global fitted
            # axis.  Build a second graph in world XY: consecutive levels may
            # turn around the central railing and one occluded tread may be
            # skipped, while z must remain regular and monotonic.
            # Keep a small beam of alternatives per endpoint.  A single best
            # predecessor is too brittle for open/slatted MP3D stairs: several
            # disconnected boards can share nearly the same height and the
            # first one selected may point across the flight.  The beam lets
            # the later corridor validator choose a coherent subset.
            curved_paths = [[(i,)] for i in range(len(levels))]
            for j in range(len(levels)):
                candidates_for_end = list(curved_paths[j])
                for i in range(j):
                    rise = float(levels[j]["z"] - levels[i]["z"])
                    xy_run = float(np.linalg.norm(levels[j]["center_xy"] - levels[i]["center_xy"]))
                    max_xy_run = 0.98 if rise > 0.28 else 0.68
                    width_i = levels[i]["side_hi"] - levels[i]["side_lo"]
                    width_j = levels[j]["side_hi"] - levels[j]["side_lo"]
                    overlap = max(
                        0.0,
                        min(levels[i]["side_hi"], levels[j]["side_hi"])
                        - max(levels[i]["side_lo"], levels[j]["side_lo"]),
                    )
                    overlap_ratio = overlap / max(min(width_i, width_j), 1e-6)
                    locally_connected = bool(
                        instruction_relaxed
                        or overlap_ratio >= 0.08
                        or xy_run <= 0.60
                        or rise > 0.28
                    )
                    max_curved_rise = 0.55 if instruction_relaxed else 0.44
                    min_curved_run = 0.04 if instruction_relaxed else 0.045
                    max_curved_run = 1.50 if instruction_relaxed else max_xy_run + 0.08
                    if (
                        0.05 <= rise <= max_curved_rise
                        and min_curved_run <= xy_run <= max_curved_run
                        and locally_connected
                    ):
                        for path in curved_paths[i]:
                            candidates_for_end.append(path + (j,))
                curved_paths[j] = sorted(set(candidates_for_end), key=len, reverse=True)[:64]
            curved_chains = []
            seen_paths = set()
            all_curved_paths = sorted(
                {path for paths in curved_paths for path in paths if len(path) >= min_tread_levels},
                key=len,
                reverse=True,
            )
            for path in all_curved_paths:
                path_key = tuple(path)
                if path_key in seen_paths:
                    continue
                seen_paths.add(path_key)
                candidate = _validate_chain([levels[i] for i in path], curved=True)
                if candidate:
                    curved_chains.append(candidate)

            # The corridor validator is defined later in source order but is
            # available when this closure is called.  Trying every endpoint's
            # best path avoids a contaminated longest chain suppressing a
            # shorter valid staircase beside it.
            candidates = [
                candidate
                for candidate in straight_chains + curved_chains
                if _corridor_profile(candidate) is not None
            ]
            if not candidates:
                return []

            # During a multi-flight ascent the accumulated local cloud can
            # contain both the already traversed (longer) flight and the new
            # flight in front of the agent.  Purely sorting by chain length
            # made the old flight win indefinitely in ep1235: its highest
            # tread was at 0.30 m while the agent had already climbed to
            # 0.61 m, so the 0.79--1.49 m upper flight was never exported as
            # navigation support.
            #
            # Once the agent has moved beyond the persisted transition target,
            # prefer a regular chain that is vertically close to the feet and
            # continues in the active travel direction.  This is an immediate
            # geometric decision (no temporal voting), and is only enabled for
            # an instruction-confirmed, fresh stair transition.  If no such
            # chain exists, retain the conservative longest-chain ordering.
            direction = int(getattr(self, "transition_direction", 0))
            target_height = getattr(self, "transition_target_height", None)
            agent_foot_z = float(self.current_position[2] + self.initial_floor_height)
            progress_margin = float(
                os.environ.get("GROUNDINGVLN_STAIR_CHAIN_PROGRESS_MARGIN", "0.20")
            )
            progressed_past_target = bool(
                bool(getattr(self, "stair_instruction_prior", False))
                and direction != 0
                and target_height is not None
                and self._transition_fresh()
                and direction * (agent_foot_z - float(target_height)) >= progress_margin
            )

            if progressed_past_target:
                height_tolerance = float(
                    os.environ.get("GROUNDINGVLN_STAIR_CHAIN_CURRENT_HEIGHT_TOL", "0.32")
                )
                ahead_margin = float(
                    os.environ.get("GROUNDINGVLN_STAIR_CHAIN_AHEAD_MARGIN", "0.10")
                )
                forward_candidates = []
                for candidate in candidates:
                    heights = np.asarray([item["z"] for item in candidate], dtype=np.float64)
                    low_z = float(np.min(heights))
                    high_z = float(np.max(heights))
                    height_gap = max(0.0, low_z - agent_foot_z, agent_foot_z - high_z)
                    if direction > 0:
                        ahead_reach = high_z - agent_foot_z
                    else:
                        ahead_reach = agent_foot_z - low_z
                    if height_gap <= height_tolerance and ahead_reach >= ahead_margin:
                        forward_candidates.append(
                            (candidate, float(ahead_reach), float(height_gap))
                        )

                if forward_candidates:
                    forward_candidates.sort(
                        key=lambda item: (
                            item[1],
                            -item[2],
                            len(item[0]),
                            int(item[0][0].get("chain_kind") == "straight"),
                        ),
                        reverse=True,
                    )
                    return forward_candidates[0][0]

            candidates.sort(
                key=lambda candidate: (
                    len(candidate),
                    int(candidate[0].get("chain_kind") == "straight"),
                ),
                reverse=True,
            )
            return candidates[0]

        def _corridor_profile(chain):
            """Return conservative per-tread lateral bands.

            Straight flights retain the old common-band test.  Winder stairs
            are different: every tread overlaps its neighbours, but no single
            lateral strip crosses the whole quarter turn.  Their centreline is
            therefore validated as one smooth, consistently turning path and
            each tread receives its own (shrunk) observed band.
            """
            if len(chain) < min_tread_levels:
                return None
            instruction_relaxed = bool(getattr(self, "stair_instruction_prior", False))
            centers_xy = np.asarray([item["center_xy"] for item in chain], dtype=np.float64)
            side_centers = np.asarray(
                [0.5 * (item["side_lo"] + item["side_hi"]) for item in chain], dtype=np.float64
            )
            widths = np.asarray(
                [item["side_hi"] - item["side_lo"] for item in chain], dtype=np.float64
            )
            common_lo = float(max(item["side_lo"] for item in chain))
            common_hi = float(min(item["side_hi"] for item in chain))
            side_mad = float(np.median(np.abs(side_centers - np.median(side_centers))))
            force_winder = any(item.get("chain_kind") == "curved" for item in chain)
            if instruction_relaxed:
                min_common_width = 0.20 if len(chain) <= 3 else 0.28
            else:
                min_common_width = 0.32 if len(chain) <= 3 else 0.44
            if not force_winder and common_hi - common_lo >= min_common_width and side_mad <= 0.10:
                return {
                    "kind": "straight",
                    "bands": [(common_lo, common_hi) for _ in chain],
                    "side_lo": common_lo,
                    "side_hi": common_hi,
                    "path_run": float(np.sum(np.linalg.norm(np.diff(centers_xy, axis=0), axis=1))),
                }

            step_vectors = np.diff(centers_xy, axis=0)
            step_lengths = np.linalg.norm(step_vectors, axis=1)
            rises = np.diff([item["z"] for item in chain])
            side_steps = np.diff(side_centers)
            allowed_step_lengths = (
                np.full_like(rises, 1.55, dtype=np.float64)
                if instruction_relaxed
                else np.where(rises > 0.28, 0.98, 0.72)
            )
            if len(chain) == 2:
                min_profile_run = 0.12
            elif len(chain) == 3:
                min_profile_run = 0.30
            else:
                min_profile_run = 0.72
            if (
                step_lengths.size == 0
                or float(np.min(step_lengths)) < 0.055
                or bool(np.any(step_lengths > allowed_step_lengths))
                or float(np.sum(step_lengths)) < min_profile_run
                or float(np.median(widths)) < (0.10 if instruction_relaxed else 0.38)
                or float(np.min(widths)) < (0.05 if instruction_relaxed else 0.30)
                or float(np.max(np.abs(side_steps))) > (1.50 if instruction_relaxed else 0.95)
                or float(np.ptp(side_centers)) < (0.03 if instruction_relaxed else 0.05)
            ):
                return None

            # Relative to the chord axis, a real quarter-circle first moves
            # away from the chord and then returns to it.  Therefore requiring
            # all lateral deltas to have one sign rejects exactly the winder
            # geometry we need to preserve.  It may change sign once; repeated
            # alternation is still rejected as disconnected furniture clutter.
            significant_side = side_steps[np.abs(side_steps) >= 0.025]
            if significant_side.size >= 2:
                side_signs = np.sign(significant_side)
                side_sign_changes = int(np.count_nonzero(side_signs[1:] != side_signs[:-1]))
                if side_sign_changes > (3 if instruction_relaxed else 1):
                    return None

            unit = step_vectors / np.maximum(step_lengths[:, None], 1e-6)
            turns = []
            for prev, nxt in zip(unit[:-1], unit[1:]):
                turns.append(
                    math.atan2(
                        prev[0] * nxt[1] - prev[1] * nxt[0],
                        float(np.dot(prev, nxt)),
                    )
                )
            if turns:
                turns = np.asarray(turns, dtype=np.float64)
                if float(np.max(np.abs(turns))) > math.radians(
                    150.0 if instruction_relaxed else 100.0
                ) or float(np.sum(np.abs(turns))) > math.radians(
                    360.0 if instruction_relaxed else 170.0
                ):
                    return None
                significant_turns = turns[np.abs(turns) >= math.radians(18.0)]
                if significant_turns.size >= 2:
                    turn_consistency = max(
                        np.count_nonzero(significant_turns > 0),
                        np.count_nonzero(significant_turns < 0),
                    ) / float(significant_turns.size)
                    if turn_consistency < (0.50 if instruction_relaxed else 0.60):
                        return None

            bands = []
            for index, item in enumerate(chain):
                item_lo = float(item["side_lo"])
                item_hi = float(item["side_hi"])
                neighbours = side_centers[max(0, index - 1) : min(len(chain), index + 2)]
                band_center = float(np.median(neighbours))
                band_width = min(
                    0.76,
                    max(
                        0.14 if instruction_relaxed else 0.34,
                        0.72 * (item_hi - item_lo),
                    ),
                )
                band_lo = max(item_lo, band_center - 0.5 * band_width)
                band_hi = min(item_hi, band_center + 0.5 * band_width)
                fallback_band_width = 0.10 if instruction_relaxed else 0.30
                if band_hi - band_lo < fallback_band_width:
                    # Preserve a narrow observed core rather than inventing a
                    # common rectangle across the inside of the turn.
                    observed_width = max(0.0, item_hi - item_lo)
                    half_core = min(
                        0.15,
                        0.5 * observed_width,
                    )
                    band_center = float(side_centers[index])
                    band_lo = max(item_lo, band_center - half_core)
                    band_hi = min(item_hi, band_center + half_core)
                min_band_width = 0.05 if instruction_relaxed else 0.24
                if band_hi - band_lo < min_band_width:
                    return None
                bands.append((float(band_lo), float(band_hi)))
            return {
                "kind": "winder",
                "bands": bands,
                "side_lo": float(min(lo for lo, _ in bands)),
                "side_hi": float(max(hi for _, hi in bands)),
                "path_run": float(np.sum(step_lengths)),
            }

        def _filled_tread_support(chain, axis, side_axis, corridor_profile):
            if corridor_profile is None:
                return np.empty((0, 3), dtype=np.float32)
            # Keep the synthesized support dense enough for the 2.5 cm/px BEV
            # renderer: 5 cm samples plus its dilation form a solid tread.
            resolution = max(float(self.pcd_resolution), 0.05)

            if corridor_profile["kind"] == "winder":
                centers_xy = np.asarray([item["center_xy"] for item in chain], dtype=np.float64)
                heights = np.asarray([item["z"] for item in chain], dtype=np.float64)
                step_vectors = np.diff(centers_xy, axis=0)
                step_lengths = np.linalg.norm(step_vectors, axis=1)
                rises = np.diff(heights)
                median_rise = float(np.median(rises))
                inferred_steps = np.maximum(
                    1, np.rint(rises / max(median_rise, 1e-6)).astype(np.int32)
                )
                normalized_runs = step_lengths / inferred_steps
                tread_depth = float(np.clip(0.82 * np.median(normalized_runs), 0.18, 0.38))

                tangents = []
                lateral_ranges = []
                for index, item in enumerate(chain):
                    if index == 0:
                        tangent = centers_xy[1] - centers_xy[0]
                    elif index + 1 == len(chain):
                        tangent = centers_xy[-1] - centers_xy[-2]
                    else:
                        tangent = centers_xy[index + 1] - centers_xy[index - 1]
                    tangent /= max(float(np.linalg.norm(tangent)), 1e-6)
                    local_side_axis = np.array([-tangent[1], tangent[0]], dtype=np.float64)
                    side_values = (
                        item["points"][:, :2] - centers_xy[index][None, :]
                    ) @ local_side_axis
                    side_lo, side_hi = np.percentile(side_values, [12, 88])
                    local_width = float(side_hi - side_lo)
                    if local_width < 0.30:
                        fallback_width = float(
                            np.clip(
                                corridor_profile["bands"][index][1]
                                - corridor_profile["bands"][index][0],
                                0.30,
                                0.72,
                            )
                        )
                        side_lo, side_hi = -0.5 * fallback_width, 0.5 * fallback_width
                    elif local_width > 0.76:
                        side_center = 0.5 * float(side_lo + side_hi)
                        side_lo = side_center - 0.38
                        side_hi = side_center + 0.38
                    tangents.append((tangent, local_side_axis))
                    lateral_ranges.append((float(side_lo), float(side_hi)))

                def _local_patch(
                    center, z, tangent, local_side_axis, lateral_range, depth=tread_depth
                ):
                    half_depth = 0.5 * float(depth)
                    along_grid = np.arange(-half_depth, half_depth + resolution * 0.5, resolution)
                    side_grid = np.arange(
                        lateral_range[0],
                        lateral_range[1] + resolution * 0.5,
                        resolution,
                    )
                    aa, ss = np.meshgrid(along_grid, side_grid, indexing="ij")
                    xy = (
                        center[None, :]
                        + aa.reshape(-1, 1) * tangent[None, :]
                        + ss.reshape(-1, 1) * local_side_axis[None, :]
                    )
                    zz = np.full((xy.shape[0], 1), float(z), dtype=np.float64)
                    return np.concatenate([xy, zz], axis=1)

                pieces = []
                valid_level_indices = set()
                for index, item in enumerate(chain):
                    tangent, local_side_axis = tangents[index]
                    relative_xy = item["points"][:, :2] - centers_xy[index][None, :]
                    local_along = relative_xy @ tangent
                    local_side = relative_xy @ local_side_axis
                    half_depth = 0.5 * tread_depth
                    local_mask = (
                        (np.abs(local_along) <= half_depth + 0.04)
                        & (local_side >= lateral_ranges[index][0])
                        & (local_side <= lateral_ranges[index][1])
                    )
                    local_points = item["points"][local_mask]
                    local_along = local_along[local_mask]
                    local_side = local_side[local_mask]
                    if local_points.shape[0] < max(5, int(tread_cluster_min_points // 3)):
                        continue
                    cells = np.stack(
                        [
                            np.floor(local_along / resolution),
                            np.floor(local_side / resolution),
                        ],
                        axis=1,
                    ).astype(np.int32)
                    occupied = np.unique(cells, axis=0).shape[0]
                    patch_area = tread_depth * max(
                        0.0,
                        lateral_ranges[index][1] - lateral_ranges[index][0],
                    )
                    expected = max(1, int(patch_area / (resolution * resolution)))
                    if occupied / expected < 0.08:
                        continue
                    valid_level_indices.add(index)
                    pieces.append(local_points)
                    pieces.append(
                        _local_patch(
                            centers_xy[index],
                            item["z"],
                            tangent,
                            local_side_axis,
                            lateral_ranges[index],
                        )
                    )

                required_valid_levels = max(2, int(math.ceil(0.60 * len(chain))))
                if len(valid_level_indices) < required_valid_levels:
                    return np.empty((0, 3), dtype=np.float32)

                # If one tread nose is occluded, interpolate a conservative
                # local patch along the centreline.  This keeps the planner's
                # support bridge connected without extrapolating a rectangle
                # through the inside of the whole turn.
                for index, (vector, distance, rise) in enumerate(
                    zip(step_vectors, step_lengths, rises)
                ):
                    segments = max(
                        int(inferred_steps[index]),
                        int(math.ceil(float(distance) / 0.48)),
                    )
                    if segments <= 1:
                        continue
                    if index not in valid_level_indices or index + 1 not in valid_level_indices:
                        continue
                    tangent = vector / max(float(distance), 1e-6)
                    local_side_axis = np.array([-tangent[1], tangent[0]], dtype=np.float64)
                    width = min(
                        lateral_ranges[index][1] - lateral_ranges[index][0],
                        lateral_ranges[index + 1][1] - lateral_ranges[index + 1][0],
                        0.62,
                    )
                    lateral_range = (-0.5 * width, 0.5 * width)
                    for substep in range(1, segments):
                        ratio = substep / float(segments)
                        pieces.append(
                            _local_patch(
                                centers_xy[index] + ratio * vector,
                                heights[index] + ratio * rise,
                                tangent,
                                local_side_axis,
                                lateral_range,
                                depth=min(tread_depth, float(distance) / segments),
                            )
                        )
                return np.concatenate(pieces, axis=0).astype(np.float32, copy=False)

            centers = np.asarray([item["along"] for item in chain], dtype=np.float64)
            median_run = float(np.median(np.diff(centers)))
            observed = []
            generated = []
            valid_levels = 0
            for index, item in enumerate(chain):
                side_lo, side_hi = corridor_profile["bands"][index]
                # RGB-D often observes only the tread nose.  Infer a conservative
                # cell from adjacent tread centers so the BEV contains a solid,
                # connected support strip rather than a sequence of outlines.
                inferred_lo = (
                    0.5 * (centers[index - 1] + centers[index])
                    if index > 0
                    else centers[index] - 0.45 * median_run
                )
                inferred_hi = (
                    0.5 * (centers[index] + centers[index + 1])
                    if index + 1 < len(chain)
                    else centers[index] + 0.45 * median_run
                )
                # Never let an observed landing extension enlarge a tread cell.
                # Adjacent level midpoints are the strict longitudinal bounds.
                along_lo = float(inferred_lo)
                along_hi = float(inferred_hi)
                area = max(0.0, along_hi - along_lo) * max(0.0, side_hi - side_lo)
                if area <= 0.01:
                    continue
                local_pts = item["points"]
                local_along = local_pts[:, :2] @ axis
                local_side = local_pts[:, :2] @ side_axis
                tread_mask = (
                    (local_along >= along_lo)
                    & (local_along <= along_hi)
                    & (local_side >= side_lo)
                    & (local_side <= side_hi)
                )
                local_pts = local_pts[tread_mask]
                local_along = local_along[tread_mask]
                local_side = local_side[tread_mask]
                if local_pts.shape[0] < max(5, int(tread_cluster_min_points // 3)):
                    continue
                cells = np.stack(
                    [
                        np.floor(local_along / resolution),
                        np.floor(local_side / resolution),
                    ],
                    axis=1,
                ).astype(np.int32)
                occupied = np.unique(cells, axis=0).shape[0]
                expected = max(1, int(area / (resolution * resolution)))
                if occupied / expected < 0.12:
                    continue
                valid_levels += 1
                observed.append(local_pts)
                along_grid = np.arange(along_lo, along_hi + resolution * 0.5, resolution)
                side_grid = np.arange(side_lo, side_hi + resolution * 0.5, resolution)
                aa, ss = np.meshgrid(along_grid, side_grid, indexing="ij")
                xy = aa.reshape(-1, 1) * axis[None, :] + ss.reshape(-1, 1) * side_axis[None, :]
                zz = np.full((xy.shape[0], 1), item["z"], dtype=np.float64)
                generated.append(np.concatenate([xy, zz], axis=1))
            if valid_levels < max(2, int(math.ceil(0.60 * len(chain)))):
                return np.empty((0, 3), dtype=np.float32)
            pieces = observed + generated
            if pieces:
                return np.concatenate(pieces, axis=0)
            return np.empty((0, 3), dtype=np.float32)

        def _connected_landing_indices(points, horizontal_indices, model, chain):
            if not chain:
                return np.empty((0,), dtype=np.int64)
            hpts = points[horizontal_indices]
            centers_xy = np.asarray([item["center_xy"] for item in chain], dtype=np.float64)
            rises = np.diff([item["z"] for item in chain])
            median_rise = float(np.median(rises))
            center_runs = np.linalg.norm(np.diff(centers_xy, axis=0), axis=1)
            inferred_steps = np.maximum(1, np.rint(rises / max(median_rise, 1e-6)).astype(np.int32))
            median_run = float(np.median(center_runs / inferred_steps))
            min_landing_outward = max(0.48, 1.6 * max(median_run, 0.0))
            selected = []
            endpoint_specs = ((0, -1), (len(chain) - 1, 1))
            for end_index, outward_sign in endpoint_specs:
                if end_index == 0:
                    tangent = centers_xy[1] - centers_xy[0]
                else:
                    tangent = centers_xy[-1] - centers_xy[-2]
                tangent /= max(float(np.linalg.norm(tangent)), 1e-6)
                local_side_axis = np.array([-tangent[1], tangent[0]], dtype=np.float64)
                origin = centers_xy[end_index]
                relative = hpts[:, :2] - origin[None, :]
                along = relative @ tangent
                side = relative @ local_side_axis
                end_points = chain[end_index]["points"][:, :2] - origin[None, :]
                end_side = end_points @ local_side_axis
                side_lo, side_hi = np.percentile(end_side, [8, 92])
                side_lo = float(side_lo) - 0.20
                side_hi = float(side_hi) + 0.20
                if outward_sign < 0:
                    along_lo, along_hi = -1.10, 0.18
                    expected_heights = (
                        chain[end_index]["z"],
                        chain[end_index]["z"] - median_rise,
                    )
                else:
                    along_lo, along_hi = -0.18, 1.10
                    expected_heights = (
                        chain[end_index]["z"],
                        chain[end_index]["z"] + median_rise,
                    )
                base_mask = (
                    (along >= along_lo)
                    & (along <= along_hi)
                    & (side >= side_lo)
                    & (side <= side_hi)
                )
                best = None
                best_score = -np.inf
                for expected_z in expected_heights:
                    mask = base_mask & (np.abs(hpts[:, 2] - expected_z) <= float(platform_z_delta))
                    local = np.where(mask)[0]
                    if local.size < int(platform_min_points_total):
                        continue
                    candidate_pts = hpts[local]
                    components = _voxel_cc_cluster(
                        candidate_pts,
                        voxel=max(float(platform_cluster_eps), 0.08),
                        min_points=platform_cluster_min_points,
                        neighbor_range=1,
                    )
                    for component in components:
                        comp_pts = candidate_pts[component]
                        comp_relative = comp_pts[:, :2] - origin[None, :]
                        comp_along = comp_relative @ tangent
                        comp_side = comp_relative @ local_side_axis
                        grid = np.floor(comp_pts[:, :2] / 0.10).astype(np.int32)
                        area = np.unique(grid, axis=0).shape[0] * 0.01
                        width = float(np.percentile(comp_side, 90) - np.percentile(comp_side, 10))
                        gap = float(np.min(np.abs(comp_along)))
                        outward_extent = (
                            -float(np.percentile(comp_along, 10))
                            if outward_sign < 0
                            else float(np.percentile(comp_along, 90))
                        )
                        if (
                            area < 0.30
                            or width < 0.35
                            or gap > 0.32
                            or outward_extent < min_landing_outward
                        ):
                            continue
                        score = area + 0.2 * width + 0.2 * outward_extent - gap
                        if score > best_score:
                            best_score = score
                            best = local[component]
                if best is not None:
                    selected.append(horizontal_indices[best])
            if not selected:
                return np.empty((0,), dtype=np.int64)
            return np.unique(np.concatenate(selected).astype(np.int64))

        def _overlaps_known_furniture(support_points):
            """Use instance geometry as a conservative furniture veto.

            Geometry remains the primary stair test because segmentation may be
            absent.  When an already-associated cabinet/table/etc. encloses most
            of the synthesized walking support, however, accepting it as stairs
            is much more damaging than waiting for another view.  An explicit
            stair/step instance takes precedence over the furniture veto.
            """
            entities = getattr(self, "object_entities", None)
            if not entities or support_points is None or support_points.shape[0] == 0:
                return False

            stair_names = ("stair", "staircase", "steps", "step ladder")
            furniture_names = (
                "bed",
                "bench",
                "bookcase",
                "bookshelf",
                "cabinet",
                "chair",
                "chest",
                "counter",
                "cupboard",
                "desk",
                "drawer",
                "dresser",
                "ironing board",
                "nightstand",
                "piano",
                "rack",
                "shelf",
                "shoe",
                "sofa",
                "stool",
                "table",
                "wardrobe",
                "workbench",
            )

            overlaps = []
            for entity in entities:
                if not isinstance(entity, dict):
                    continue
                name = str(entity.get("class_name", "")).strip().lower().replace("_", " ")
                if not name:
                    continue
                entity_pcd = entity.get("pcd")
                try:
                    if entity_pcd is None or entity_pcd.is_empty():
                        continue
                    entity_points = entity_pcd.point.positions.cpu().numpy()
                except Exception:
                    continue
                if entity_points.shape[0] < 10:
                    continue
                lo = np.percentile(entity_points, 2, axis=0) - np.array([0.10, 0.10, 0.10])
                hi = np.percentile(entity_points, 98, axis=0) + np.array([0.10, 0.10, 0.10])
                inside = np.all(
                    (support_points >= lo[None, :]) & (support_points <= hi[None, :]),
                    axis=1,
                )
                overlap = float(np.count_nonzero(inside)) / float(support_points.shape[0])
                overlaps.append((name, overlap))

            if any(
                any(label in name for label in stair_names) and overlap >= 0.20
                for name, overlap in overlaps
            ):
                return False
            return any(
                any(label in name for label in furniture_names) and overlap >= 0.45
                for name, overlap in overlaps
            )

        try:
            stair_debug = str(os.environ.get("GROUNDINGVLN_STAIR_DEBUG", "")).strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
            debug_counts = {
                "proposals": 0,
                "fit": 0,
                "corridor": 0,
                "levels_max": 0,
                "chain": 0,
                "profile": 0,
                "headroom": 0,
                "anchored": 0,
                "credible": 0,
                "filled": 0,
            }
            # A stable detection resolution makes the physical thresholds above
            # independent of the mapping cloud's configured resolution.
            detection_resolution = max(float(self.pcd_resolution), 0.04)
            work_pcd = scene_pcd.voxel_down_sample(detection_resolution)
            # Coarse normals reliably expose the slanted nose/riser band used
            # to estimate the flight axis.  A second, smaller neighborhood is
            # needed for narrow visible tread strips: the coarse neighborhood
            # otherwise mixes the horizontal tread with the vertical riser and
            # leaves the characteristic hollow purple outline in BEV.
            work_pcd.estimate_normals(radius=normal_radius, max_nn=normal_max_nn)
            points = work_pcd.point.positions.cpu().numpy()
            coarse_abs_z = np.abs(work_pcd.point.normals.cpu().numpy()[:, 2])
            fine_normal_radius = max(
                detection_resolution * 1.25,
                min(float(normal_radius) * 0.40, 0.07),
            )
            work_pcd.estimate_normals(
                radius=fine_normal_radius,
                max_nn=max(16, int(normal_max_nn * 2 // 3)),
            )
            fine_abs_z = np.abs(work_pcd.point.normals.cpu().numpy()[:, 2])
            edge_mask = ((coarse_abs_z > stair_min_abs_z) & (coarse_abs_z < stair_max_abs_z)) | (
                (fine_abs_z > stair_min_abs_z) & (fine_abs_z < stair_max_abs_z)
            )
            edge_indices = np.where(edge_mask)[0]
            horizontal_indices = np.where(fine_abs_z >= tread_abs_z_thresh)[0]
            platform_indices = np.where(fine_abs_z >= platform_abs_z_thresh)[0]
            if (
                edge_indices.size < stair_cluster_min_points
                or horizontal_indices.size < tread_cluster_min_points * 4
            ):
                if stair_debug:
                    logging.debug(
                        "[StairDetectDebug] insufficient seeds "
                        f"edges={edge_indices.size}/{stair_cluster_min_points}, "
                        f"horizontal={horizontal_indices.size}/{tread_cluster_min_points * 4}"
                    )
                _register_miss()
                return empty()

            edge_points = points[edge_indices]
            proposals = _voxel_cc_cluster(
                edge_points,
                voxel=max(float(stair_cluster_eps), detection_resolution),
                min_points=stair_cluster_min_points,
                neighbor_range=2,
            )
            debug_counts["proposals"] = len(proposals)
            detections = []

            hpts = points[horizontal_indices]
            for proposal in proposals:
                seed_global = edge_indices[proposal]
                seed_pts = points[seed_global]
                model = _fit_seed_model(seed_pts)
                if model is None:
                    continue
                debug_counts["fit"] += 1
                h_along = hpts[:, :2] @ model["axis"]
                h_side = hpts[:, :2] @ model["side_axis"]
                half_width = min(
                    1.35, max(0.55, model["side_seed_span"] * 0.65 + tread_side_expand)
                )
                corridor = (
                    (h_along >= model["along_min"] - tread_axis_expand)
                    & (h_along <= model["along_max"] + tread_axis_expand)
                    & (np.abs(h_side - model["side_center"]) <= half_width)
                    & (hpts[:, 2] >= model["z_min"] - 0.24)
                    & (hpts[:, 2] <= model["z_max"] + 0.24)
                )
                local_h = np.where(corridor)[0]
                if local_h.size < tread_cluster_min_points * 4:
                    continue
                debug_counts["corridor"] += 1
                candidate_global = horizontal_indices[local_h]
                levels = _level_records(points[candidate_global], candidate_global, model)
                debug_counts["levels_max"] = max(debug_counts["levels_max"], len(levels))
                chain = _best_regular_chain(levels)
                if not chain:
                    if stair_debug and len(levels) >= min_tread_levels:
                        logging.debug(
                            "[StairDetectDebug] chain rejected levels="
                            + str(
                                [
                                    {
                                        "z": round(float(item["z"]), 3),
                                        "along": round(float(item["along"]), 3),
                                        "xy": [
                                            round(float(value), 3) for value in item["center_xy"]
                                        ],
                                        "width": round(
                                            float(item["side_hi"] - item["side_lo"]),
                                            3,
                                        ),
                                    }
                                    for item in levels
                                ]
                            )
                        )
                    continue
                debug_counts["chain"] += 1

                # A recovered chain owns a more reliable local coordinate
                # frame than the contaminated seed plane.  All downstream
                # checks and support filling must use that same frame.
                if "refit_axis" in chain[0]:
                    model = dict(model)
                    model["axis"] = np.asarray(chain[0]["refit_axis"], dtype=np.float64)
                    model["side_axis"] = np.asarray(chain[0]["refit_side_axis"], dtype=np.float64)

                corridor_profile = _corridor_profile(chain)
                if corridor_profile is None:
                    continue
                debug_counts["profile"] += 1

                # Reject shelves/chairs that happen to have several horizontal
                # levels but no clear walking corridor.  Three lateral columns
                # are sampled so an open shelf cannot pass through an empty
                # centerline alone.
                clear_levels = 0
                all_along = points[:, :2] @ model["axis"]
                all_side = points[:, :2] @ model["side_axis"]
                for item, (level_side_lo, level_side_hi) in zip(chain, corridor_profile["bands"]):
                    side_margin = min(0.08, 0.20 * (level_side_hi - level_side_lo))
                    side_samples = np.linspace(
                        level_side_lo + side_margin,
                        level_side_hi - side_margin,
                        3,
                    )
                    clear_columns = 0
                    for sample_side in side_samples:
                        over = (
                            (all_along >= item["along_lo"])
                            & (all_along <= item["along_hi"])
                            & (np.abs(all_side - sample_side) <= 0.08)
                            & (points[:, 2] >= item["z"] + 0.25)
                            & (points[:, 2] <= item["z"] + 1.10)
                        )
                        if np.count_nonzero(over) <= 2:
                            clear_columns += 1
                    if clear_columns >= 2:
                        clear_levels += 1
                if clear_levels / len(chain) < 0.50:
                    continue
                debug_counts["headroom"] += 1

                landing_idx = _connected_landing_indices(points, platform_indices, model, chain)
                landing_heights = self._cluster_surface_heights(
                    points[landing_idx] if landing_idx.size else None,
                    bin_size=max(float(platform_z_delta), 0.08),
                    min_points=max(8, int(platform_cluster_min_points // 2)),
                )
                min_switch_height = float(
                    os.environ.get("GROUNDINGVLN_FLOOR_MIN_SWITCH_HEIGHT", "0.45")
                )
                # Stair acceptance is measured from the last committed landing,
                # not from the per-frame foot-following mapping window.
                committed_floor_height = float(self.last_floor_height)
                far_landing_heights = [
                    height
                    for height in landing_heights
                    if abs(float(height) - committed_floor_height) >= min_switch_height
                ]
                has_far_landing = bool(far_landing_heights)
                far_landing_rise = max(
                    (abs(float(height) - committed_floor_height) for height in far_landing_heights),
                    default=0.0,
                )
                endpoint_anchored = (
                    min(
                        abs(chain[0]["z"] - committed_floor_height),
                        abs(chain[-1]["z"] - committed_floor_height),
                    )
                    <= 0.35
                )
                matches_confirmed_track = bool(
                    self._transition_fresh()
                    and self._stair_track_center is not None
                    and self._stair_track_axis is not None
                    and np.linalg.norm(model["center"] - self._stair_track_center) <= 0.90
                    and float(np.dot(model["axis"], self._stair_track_axis))
                    >= math.cos(math.radians(25.0))
                )
                if (
                    landing_idx.size == 0
                    and not endpoint_anchored
                    and not matches_confirmed_track
                    and not (
                        bool(getattr(self, "stair_instruction_prior", False)) and len(chain) >= 4
                    )
                ):
                    continue
                debug_counts["anchored"] += 1

                # A broad landing at the same height is not another tread.
                # Remove matching chain endpoints before filling the staircase;
                # the landing itself is retained separately in platform_pcd.
                trim_start = int(
                    any(abs(chain[0]["z"] - h) <= float(platform_z_delta) for h in landing_heights)
                )
                trim_end = int(
                    any(abs(chain[-1]["z"] - h) <= float(platform_z_delta) for h in landing_heights)
                )
                end_index = len(chain) - trim_end
                support_chain = list(chain[trim_start:end_index])
                if len(support_chain) < min_tread_levels:
                    continue
                support_profile = _corridor_profile(support_chain)
                if support_profile is None:
                    continue

                chain_rise = float(support_chain[-1]["z"] - support_chain[0]["z"])
                chain_run = (
                    float(support_profile["path_run"])
                    if support_profile["kind"] == "winder"
                    else float(support_chain[-1]["along"] - support_chain[0]["along"])
                )
                if len(support_chain) == 2:
                    min_support_rise = 0.10
                elif len(support_chain) == 3:
                    min_support_rise = 0.30
                else:
                    min_support_rise = float(stair_min_height_span)
                if chain_rise < min_support_rise:
                    continue
                min_new_landing_rise = float(
                    os.environ.get("GROUNDINGVLN_STAIR_MIN_NEW_LANDING_RISE", "0.80")
                )
                if bool(getattr(self, "stair_instruction_prior", False)):
                    # A flight observed from below can expose the top platform
                    # at ~0.7--0.8 m while its uppermost tread is still hidden
                    # (ep1235 measures about 0.77 m).  The explicit route prior
                    # permits that connected landing to bootstrap immediately;
                    # the tread/run/headroom/furniture gates remain intact.
                    min_new_landing_rise = min(
                        min_new_landing_rise,
                        float(
                            os.environ.get(
                                "GROUNDINGVLN_STAIR_INSTRUCTION_MIN_NEW_LANDING_RISE",
                                "0.65",
                            )
                        ),
                    )
                min_new_treads = max(
                    min_tread_levels, int(os.environ.get("GROUNDINGVLN_STAIR_MIN_NEW_TREADS", "2"))
                )
                min_new_run = float(os.environ.get("GROUNDINGVLN_STAIR_MIN_NEW_RUN", "0.12"))
                full_flight_credible = bool(
                    has_far_landing
                    and far_landing_rise >= min_new_landing_rise
                    and len(support_chain) >= min_new_treads
                    and chain_run >= min_new_run
                )

                # Some R2R episodes begin halfway up a staircase (ep45 is a
                # representative case), so the remaining landing can be only
                # ~0.6 m above the mapper's initial floor.  Bootstrap such a
                # partial flight only when the agent is physically standing on
                # one of the regular tread levels and there is no broad floor
                # plane at that height.  A stepped cabinet beside an ordinary
                # floor therefore cannot use this relaxed height threshold.
                agent_foot = np.array(
                    [
                        self.current_position[0],
                        self.current_position[1],
                        self.current_position[2] + self.initial_floor_height,
                    ],
                    dtype=np.float64,
                )
                level_distances = [
                    (
                        float(np.linalg.norm(item["center_xy"] - agent_foot[:2])),
                        abs(float(item["z"] - agent_foot[2])),
                    )
                    for item in support_chain
                ]
                near_tread_xy_radius = 0.58
                near_tread_z_tolerance = 0.20
                if bool(getattr(self, "stair_instruction_prior", False)):
                    # The depth camera's 0.5 m near plane can hide the tread
                    # directly under the feet, leaving the first visible tread
                    # two risers above.  Only the explicit stair-route path gets
                    # this vertical allowance; connected-landing, headroom and
                    # narrow under-foot checks still gate acceptance.
                    near_tread_xy_radius = max(
                        near_tread_xy_radius,
                        float(
                            os.environ.get("GROUNDINGVLN_STAIR_INSTRUCTION_NEAR_TREAD_XY", "0.90")
                        ),
                    )
                    near_tread_z_tolerance = max(
                        near_tread_z_tolerance,
                        float(
                            os.environ.get("GROUNDINGVLN_STAIR_INSTRUCTION_NEAR_TREAD_Z", "0.55")
                        ),
                    )
                near_tread_level = any(
                    dxy <= near_tread_xy_radius and dz <= near_tread_z_tolerance
                    for dxy, dz in level_distances
                )
                standing_dxy = np.linalg.norm(hpts[:, :2] - agent_foot[None, :2], axis=1)
                standing_mask = (standing_dxy <= 0.95) & (
                    np.abs(hpts[:, 2] - agent_foot[2]) <= 0.08
                )
                standing_points = hpts[standing_mask]
                if standing_points.shape[0]:
                    standing_cells = np.floor(standing_points[:, :2] / 0.12).astype(np.int32)
                    standing_area = float(np.unique(standing_cells, axis=0).shape[0] * 0.12 * 0.12)
                else:
                    standing_area = 0.0
                standing_on_tread = bool(near_tread_level and standing_area < 0.55)
                nearest_far_landing_rise = min(
                    (abs(float(height) - committed_floor_height) for height in far_landing_heights),
                    default=0.0,
                )
                partial_flight_credible = bool(
                    has_far_landing
                    and nearest_far_landing_rise >= min_switch_height
                    and len(support_chain) >= 2
                    and chain_rise >= 0.10
                    and chain_run >= 0.12
                    and endpoint_anchored
                    and standing_on_tread
                    and (
                        support_profile["kind"] == "straight"
                        or (
                            bool(getattr(self, "stair_instruction_prior", False))
                            and len(support_chain) >= 2
                        )
                        or len(support_chain) >= 4
                    )
                )
                # The opposite landing is often occluded until the camera is
                # already halfway up a straight flight (ep59).  Do not discard
                # a long, regular tread sequence in that situation: when the
                # agent has measurably changed height from the committed floor
                # and is physically supported by one of those narrow tread
                # levels, the flight itself is sufficient provisional bridge
                # evidence.  No landing points are invented here, so floor
                # commitment remains impossible until a real connected
                # landing is observed under foot.
                vertical_progress = abs(float(agent_foot[2] - committed_floor_height))
                instruction_stair_prior = bool(getattr(self, "stair_instruction_prior", False))
                support_widths = np.asarray(
                    [float(item["side_hi"] - item["side_lo"]) for item in support_chain],
                    dtype=np.float64,
                )
                nearest_tread_xy = min(
                    (dxy for dxy, _ in level_distances),
                    default=float("inf"),
                )
                # At an episode start the camera may see a staircase clearly
                # while the agent is still one or two metres from its first
                # visible tread (ep131).  Under an explicit stair instruction,
                # allow that remote bootstrap when the flight is tied to the
                # committed floor and its observed surfaces are substantial.
                # For a two-level chain the width requirement stays strong so
                # thin shelves/rail slats cannot use this exception.
                robust_remote_geometry = bool(
                    len(support_chain) >= 3
                    or (
                        len(support_chain) == 2
                        and float(np.median(support_widths)) >= 0.30
                        and float(np.min(support_widths)) >= 0.20
                    )
                )
                instruction_remote_credible = bool(
                    instruction_stair_prior
                    and not has_far_landing
                    and endpoint_anchored
                    and robust_remote_geometry
                    and chain_rise >= 0.10
                    and chain_run >= 0.12
                    and nearest_tread_xy
                    <= float(os.environ.get("GROUNDINGVLN_STAIR_INSTRUCTION_REMOTE_XY", "2.25"))
                )
                # Open wooden flights can expose four or more regularly
                # rising tread fragments while hiding the bottom tread behind
                # the camera near plane (ep316).  In that case neither chain
                # endpoint reaches the committed-floor height.  The long
                # geometry chain plus headroom check above is sufficient under
                # the explicit route prior; two/three-level candidates still
                # require the stronger endpoint rule.
                instruction_sparse_remote_credible = bool(
                    instruction_stair_prior
                    and not has_far_landing
                    and len(support_chain) >= 4
                    and chain_rise >= 0.40
                    and chain_run >= 0.45
                    and nearest_tread_xy
                    <= float(
                        os.environ.get("GROUNDINGVLN_STAIR_INSTRUCTION_SPARSE_REMOTE_XY", "2.60")
                    )
                )
                provisional_min_levels = 4 if instruction_stair_prior else 6
                provisional_min_rise = 0.40 if instruction_stair_prior else 0.75
                provisional_min_run = 0.45 if instruction_stair_prior else 0.75
                provisional_min_progress = 0.0 if instruction_stair_prior else 0.25
                provisional_flight_credible = bool(
                    not has_far_landing
                    and len(support_chain) >= max(provisional_min_levels, min_new_treads)
                    and chain_rise >= provisional_min_rise
                    and chain_run >= provisional_min_run
                    and (endpoint_anchored or instruction_stair_prior)
                    and standing_on_tread
                    and standing_area < 1.10
                    and vertical_progress >= provisional_min_progress
                    and (
                        support_profile["kind"] == "straight"
                        or len(support_chain) >= provisional_min_levels
                    )
                )
                new_flight_credible = bool(
                    full_flight_credible
                    or partial_flight_credible
                    or provisional_flight_credible
                    or instruction_remote_credible
                    or instruction_sparse_remote_credible
                )
                if stair_debug and not new_flight_credible:
                    logging.debug(
                        "[StairDetectDebug] credibility rejected "
                        f"levels={len(support_chain)}, kind={support_profile['kind']}, "
                        f"rise={chain_rise:.3f}, run={chain_run:.3f}, "
                        f"far_landing={has_far_landing}, "
                        f"far_rise={far_landing_rise:.3f}, "
                        f"endpoint_anchored={endpoint_anchored}, "
                        f"near_tread={near_tread_level}, "
                        f"near_tread_radius={near_tread_xy_radius:.3f}, "
                        f"near_tread_z={near_tread_z_tolerance:.3f}, "
                        f"nearest_tread_xy={nearest_tread_xy:.3f}, "
                        f"standing_area={standing_area:.3f}, "
                        f"standing_on_tread={standing_on_tread}, "
                        f"full={full_flight_credible}, "
                        f"partial={partial_flight_credible}, "
                        f"provisional={provisional_flight_credible}, "
                        f"remote={instruction_remote_credible}, "
                        f"sparse_remote={instruction_sparse_remote_credible}"
                    )
                # Repeated observations alone must not promote a shelf or
                # stepped cabinet.  A new flight needs enough treads plus a
                # genuinely elevated opposite landing.  Once that flight has
                # activated a transition, a partial tread view can keep
                # the bridge fresh while the agent climbs and the lower half
                # leaves the camera frustum.
                if not new_flight_credible and not matches_confirmed_track:
                    continue
                debug_counts["credible"] += 1
                support = _filled_tread_support(
                    support_chain,
                    model["axis"],
                    model["side_axis"],
                    support_profile,
                )
                if support.shape[0] < int(self.local_stair_min_points // 2):
                    continue
                if _overlaps_known_furniture(support):
                    continue
                debug_counts["filled"] += 1

                if support_profile["kind"] == "winder":
                    chain_centers = np.asarray(
                        [item["center_xy"] for item in support_chain], dtype=np.float64
                    )
                    edge_center_distance = np.min(
                        np.linalg.norm(
                            seed_pts[:, None, :2] - chain_centers[None, :, :],
                            axis=2,
                        ),
                        axis=1,
                    )
                    edge_keep = (
                        (edge_center_distance <= 1.00)
                        & (seed_pts[:, 2] >= support_chain[0]["z"] - 0.12)
                        & (seed_pts[:, 2] <= support_chain[-1]["z"] + 0.12)
                    )
                else:
                    seed_along = seed_pts[:, :2] @ model["axis"]
                    seed_side = seed_pts[:, :2] @ model["side_axis"]
                    edge_keep = (
                        (seed_along >= support_chain[0]["along"] - 0.20)
                        & (seed_along <= support_chain[-1]["along"] + 0.20)
                        & (seed_side >= support_profile["side_lo"] - 0.12)
                        & (seed_side <= support_profile["side_hi"] + 0.12)
                        & (seed_pts[:, 2] >= support_chain[0]["z"] - 0.12)
                        & (seed_pts[:, 2] <= support_chain[-1]["z"] + 0.12)
                    )
                cropped_edges = seed_global[edge_keep]
                if cropped_edges.size < max(20, int(stair_cluster_min_points // 3)):
                    continue
                if stair_debug:
                    debug_centers = np.asarray(
                        [item["center_xy"] for item in support_chain], dtype=np.float64
                    )
                    debug_steps = np.linalg.norm(np.diff(debug_centers, axis=0), axis=1)
                    debug_turns = []
                    if debug_steps.size >= 2:
                        debug_unit = np.diff(debug_centers, axis=0) / np.maximum(
                            debug_steps[:, None], 1e-6
                        )
                        for previous, following in zip(debug_unit[:-1], debug_unit[1:]):
                            debug_turns.append(
                                math.degrees(
                                    math.atan2(
                                        previous[0] * following[1] - previous[1] * following[0],
                                        float(np.dot(previous, following)),
                                    )
                                )
                            )
                    logging.debug(
                        "[StairDetectDebug] accepted candidate "
                        f"levels={len(support_chain)}, "
                        f"kind={support_profile['kind']}, "
                        f"z={[round(float(item['z']), 3) for item in support_chain]}, "
                        f"centers={np.round(debug_centers, 3).tolist()}, "
                        f"steps={np.round(debug_steps, 3).tolist()}, "
                        f"turns={[round(value, 1) for value in debug_turns]}"
                    )
                detections.append(
                    {
                        "support": support,
                        "edges": cropped_edges,
                        "landing": landing_idx,
                        "model": model,
                        "chain_length": len(support_chain),
                        "chain_rise": chain_rise,
                        "chain_run": chain_run,
                        "corridor_kind": support_profile["kind"],
                        "has_far_landing": has_far_landing,
                        "far_landing_rise": far_landing_rise,
                        "partial_flight_credible": partial_flight_credible,
                        "provisional_flight_credible": provisional_flight_credible,
                        "instruction_remote_credible": instruction_remote_credible,
                        "instruction_sparse_remote_credible": (instruction_sparse_remote_credible),
                        "new_flight_credible": new_flight_credible,
                        "matches_confirmed_track": matches_confirmed_track,
                    }
                )

            if not detections:
                if stair_debug:
                    logging.debug(
                        "[StairDetectDebug] rejected "
                        + ", ".join(f"{name}={value}" for name, value in debug_counts.items())
                    )
                _register_miss()
                return empty()

            # Confirm one coherent physical flight at a time.  Aggregating
            # unrelated proposals allowed a real staircase and a shelf in the
            # same frame to validate each other.
            best = max(
                detections,
                key=lambda item: (
                    # A connected landing is valuable, but must not let a
                    # weak two-level fragment replace a simultaneously visible
                    # full flight.  In ep328 that ordering selected a spurious
                    # 2-level candidate plus a broad platform behind the wall
                    # over the coherent 12-level staircase and persisted the
                    # wrong purple support region.  Two/three-level detection
                    # remains available when no four-level flight exists.
                    int(item["chain_length"] >= 4),
                    int(item["has_far_landing"]),
                    int(item["chain_length"]),
                    float(item["chain_rise"]),
                    int(item["support"].shape[0]),
                ),
            )
            center = best["model"]["center"]
            axis = best["model"]["axis"]
            same_track = False
            if self._stair_track_center is not None and self._stair_track_axis is not None:
                same_track = np.linalg.norm(center - self._stair_track_center) <= 0.65 and float(
                    np.dot(axis, self._stair_track_axis)
                ) >= math.cos(math.radians(18.0))
            self._stair_track_streak = self._stair_track_streak + 1 if same_track else 1
            self._stair_track_center = center
            self._stair_track_axis = axis
            self._stair_track_misses = 0
            strong_single_frame = bool(best["new_flight_credible"])
            confirmed_continuation = bool(best["matches_confirmed_track"])
            if not strong_single_frame and not confirmed_continuation:
                return empty()

            support_points = best["support"].astype(np.float32, copy=False)
            support_colors = np.full_like(support_points, 100.0, dtype=np.float32)
            stair_pcd = gpu_pointcloud_from_array(
                support_points, support_colors, self.pcd_device
            ).voxel_down_sample(max(self.pcd_resolution, 0.04))

            edge_global = np.unique(best["edges"].astype(np.int64))
            edge_tensor = o3d.core.Tensor(
                edge_global, dtype=o3d.core.Dtype.Int64, device=work_pcd.device
            )
            current_edges = work_pcd.select_by_index(edge_tensor)
            self.stair_edge_pcd = gpu_merge_pointcloud(
                self.stair_edge_pcd, current_edges
            ).voxel_down_sample(max(self.pcd_resolution, 0.04))

            if best["landing"].size:
                landing_global = np.unique(best["landing"].astype(np.int64))
                # ``work_pcd`` has normals because stair detection estimates
                # them in place, while synthesized treads/floor support only
                # have positions+colors.  Tensor PointCloud addition requires
                # identical attribute maps and otherwise raises `_Map_base::at`.
                # Rebuild the landing as navigation support with a uniform
                # schema before any merge.
                landing_points = points[landing_global].astype(np.float32, copy=False)
                landing_colors = np.full_like(landing_points, 100.0, dtype=np.float32)
                self.platform_pcd = gpu_pointcloud_from_array(
                    landing_points, landing_colors, self.pcd_device
                ).voxel_down_sample(max(self.grid_resolution, 0.04))

            if _profile:
                logging.debug(
                    "[StairDetect] "
                    f"proposals={len(proposals)}, accepted={len(detections)}, "
                    f"levels={[item['chain_length'] for item in detections]}, "
                    f"corridors={[item['corridor_kind'] for item in detections]}, landings="
                    f"{0 if self.platform_pcd.is_empty() else int(self.platform_pcd.point.positions.shape[0])}, "
                    f"track={self._stair_track_streak}, total={time.perf_counter() - t0:.4f}s"
                )
            return stair_pcd
        except Exception as e:
            logging.debug(f"[StairDetect] Error: {e}")
            self.platform_pcd = empty()
            _register_miss()
            return empty()

    def _transition_fresh(self, max_age=None):
        """Return whether the most recently confirmed stair transition is fresh."""
        if max_age is None:
            max_age = int(os.environ.get("GROUNDINGVLN_TRANSITION_MAX_AGE", "20"))
        return bool(
            self.transition_active
            and self.transition_last_seen_iteration >= 0
            and self.update_iterations - self.transition_last_seen_iteration <= int(max_age)
        )

    def _clear_transition_state(self):
        """Drop the local bridge after commit/expiry without touching global stairs."""
        self.transition_active = False
        self.transition_direction = 0
        self.transition_target_height = None
        self.transition_last_seen_iteration = -1
        self.platform_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        self.transition_stair_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        self.landing_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        self.transition_support_pcd = o3d.t.geometry.PointCloud(self.pcd_device)

    @staticmethod
    def _cluster_surface_heights(points, bin_size=0.10, min_points=8):
        """Robustly summarize horizontal support as a small set of z levels."""
        if points is None or len(points) == 0:
            return []
        z = np.asarray(points, dtype=np.float32)[:, 2]
        z = z[np.isfinite(z)]
        if z.size == 0:
            return []
        keys = np.rint(z / max(float(bin_size), 1e-3)).astype(np.int32)
        heights = []
        for key in np.unique(keys):
            values = z[keys == key]
            if values.size >= int(min_points):
                heights.append(float(np.median(values)))
        return sorted(heights)

    def _active_vertical_bounds(self):
        """Vertical map window, widened toward a currently confirmed landing."""
        lower = float(self.floor_height - 1.0)
        upper = float(self.ceiling_height)
        if self._transition_fresh() and self.transition_target_height is not None:
            target_z = float(self.transition_target_height)
            lower = min(lower, target_z - 0.55)
            upper = max(upper, target_z + self.sensor_height + 0.35)
        return lower, upper

    def _local_stair_detection_cloud(self, raw_scene_pcd):
        """Select an uncommitted-floor local ROI for bidirectional stair detection.

        Stair/landing geometry must be selected before the normal per-floor
        clipping step; otherwise an upper landing is discarded while ascending
        (and a lower landing while descending).
        """
        empty = o3d.t.geometry.PointCloud(self.pcd_device)
        if raw_scene_pcd.is_empty():
            return empty
        try:
            points = raw_scene_pcd.point.positions.cpu().numpy()
            agent_xy = np.asarray(self.current_position[:2], dtype=np.float32)
            agent_foot_z = float(self.current_position[2] + self.initial_floor_height)
            radius = float(self.local_stair_radius + 1.0)
            lower, upper = self._active_vertical_bounds()
            # Before a transition is active, the detector must still see the
            # opposite landing.  The old asymmetric [-1.65, sensor+1.0] window
            # clipped ep59's +2.45 m landing and made activation circularly
            # impossible.  XY locality and the strict tread/landing geometry
            # gates keep this wider vertical proposal ROI bounded.
            vertical_reach = float(
                os.environ.get(
                    "GROUNDINGVLN_STAIR_VERTICAL_ROI",
                    os.environ.get("GROUNDINGVLN_TRANSITION_MAX_HEIGHT", "4.0"),
                )
            )
            lower = min(lower, agent_foot_z - vertical_reach)
            upper = max(upper, agent_foot_z + vertical_reach)
            dxy = points[:, :2] - agent_xy[None, :]
            mask = (
                (np.sum(dxy * dxy, axis=1) <= radius * radius)
                & (points[:, 2] >= lower)
                & (points[:, 2] <= upper)
            )
            indices = np.where(mask)[0]
            if indices.size < 100:
                return empty
            index_tensor = o3d.core.Tensor(
                indices, dtype=o3d.core.Dtype.Int64, device=raw_scene_pcd.device
            )
            return raw_scene_pcd.select_by_index(index_tensor)
        except Exception as e:
            logging.debug(f"[StairDetect] Failed to build local ROI: {e}")
            return empty

    def _detect_local_stair_transition(self, raw_scene_pcd):
        """Run detection on the raw local ROI and return frame-local supports."""

        def empty():
            return o3d.t.geometry.PointCloud(self.pcd_device)

        self.platform_pcd = empty()
        if not self.enable_stair_detection or raw_scene_pcd.is_empty():
            return empty(), empty()
        local_pcd = self._local_stair_detection_cloud(raw_scene_pcd)
        if local_pcd.is_empty():
            return empty(), empty()
        try:
            current_stair_pcd = self._identify_and_process_stairs(local_pcd)
            current_platform_pcd = self.platform_pcd
            return current_stair_pcd, current_platform_pcd
        except Exception as e:
            logging.debug(f"[StairDetect] Local detection failed: {e}")
            self.platform_pcd = empty()
            return empty(), empty()
        finally:
            try:
                local_pcd.clear()
            except Exception:
                pass

    def _append_transition_entry_bridge(self):
        """Bridge one occluded tread between the feet and a confirmed flight.

        Mid-flight RGB-D commonly loses the tread directly under the camera.
        If the next visible tread is nevertheless part of a fresh, confirmed
        staircase, leaving that small hole in ``transition_support_pcd`` makes
        every A* edge out of the agent fail the navigable-support test.  Build
        a narrow local strip only when the agent is physically supported, the
        next tread is one normal riser away, and the persisted landing remains
        ahead in the active stair direction.
        """
        if (
            not bool(getattr(self, "stair_instruction_prior", False))
            or not self._transition_fresh()
            or self.transition_target_height is None
            or int(self.transition_direction) == 0
            or self.transition_stair_pcd.is_empty()
        ):
            return False

        try:
            direction = int(self.transition_direction)
            foot = np.asarray(self.current_position, dtype=np.float32).copy()
            foot[2] += float(self.initial_floor_height)
            target_progress = direction * (float(self.transition_target_height) - float(foot[2]))
            if target_progress < float(
                os.environ.get("GROUNDINGVLN_STAIR_ENTRY_TARGET_AHEAD", "0.10")
            ):
                return False

            # Never synthesize support from an agent pose suspended beside the
            # stairs.  This single-frame under-foot test is deliberately used
            # instead of a temporal stability counter.
            standing, standing_metrics = self.is_on_platform(self.scene_pcd)
            if (
                not standing
                or not bool(standing_metrics.get("has_underfoot_support", False))
                or float(standing_metrics.get("vertical_diff", np.inf))
                > float(os.environ.get("GROUNDINGVLN_STAIR_ENTRY_UNDERFOOT_HEIGHT_TOL", "0.12"))
            ):
                return False

            stair_points = self.transition_stair_pcd.point.positions.cpu().numpy()
            dxy = np.linalg.norm(stair_points[:, :2] - foot[None, :2], axis=1)
            dz = stair_points[:, 2] - float(foot[2])
            signed_dz = direction * dz

            # If the current tread is already represented, the normal filled
            # support owns this connection and no extrapolation is necessary.
            current_support = (
                dxy <= float(os.environ.get("GROUNDINGVLN_STAIR_ENTRY_CURRENT_XY_TOL", "0.25"))
            ) & (
                np.abs(dz)
                <= float(os.environ.get("GROUNDINGVLN_STAIR_ENTRY_CURRENT_Z_TOL", "0.12"))
            )
            if np.count_nonzero(current_support) >= int(
                os.environ.get("GROUNDINGVLN_STAIR_ENTRY_CURRENT_MIN_POINTS", "6")
            ):
                return False

            min_rise = float(os.environ.get("GROUNDINGVLN_STAIR_ENTRY_MIN_RISE", "0.06"))
            max_rise = float(os.environ.get("GROUNDINGVLN_STAIR_ENTRY_MAX_RISE", "0.32"))
            max_gap = float(os.environ.get("GROUNDINGVLN_STAIR_ENTRY_MAX_XY_GAP", "0.85"))
            candidate_mask = (
                (signed_dz >= min_rise) & (signed_dz <= max_rise) & (dxy >= 0.10) & (dxy <= max_gap)
            )
            candidate_ids = np.where(candidate_mask)[0]
            if candidate_ids.size == 0:
                return False

            # Prefer the nearest point on the next tread.  Demand a local
            # surface patch around it so one noisy stair point cannot create a
            # bridge through clutter.
            scores = dxy[candidate_ids] + 0.35 * signed_dz[candidate_ids]
            endpoint_index = int(candidate_ids[int(np.argmin(scores))])
            endpoint = stair_points[endpoint_index].astype(np.float32, copy=False)
            endpoint_neighbours = (
                np.linalg.norm(stair_points[:, :2] - endpoint[None, :2], axis=1) <= 0.16
            ) & (np.abs(stair_points[:, 2] - endpoint[2]) <= 0.07)
            if np.count_nonzero(endpoint_neighbours) < int(
                os.environ.get("GROUNDINGVLN_STAIR_ENTRY_ENDPOINT_MIN_POINTS", "8")
            ):
                return False

            connector_xy = endpoint[:2] - foot[:2]
            connector_length = float(np.linalg.norm(connector_xy))
            if not 0.10 <= connector_length <= max_gap:
                return False
            tangent = connector_xy / connector_length
            side_axis = np.array([-tangent[1], tangent[0]], dtype=np.float32)
            sample_resolution = max(
                float(self.pcd_resolution),
                float(os.environ.get("GROUNDINGVLN_STAIR_ENTRY_SAMPLE_RESOLUTION", "0.04")),
            )
            half_width = float(os.environ.get("GROUNDINGVLN_STAIR_ENTRY_HALF_WIDTH", "0.12"))
            along = np.arange(
                0.0, connector_length + sample_resolution * 0.5, sample_resolution, dtype=np.float32
            )
            side = np.arange(
                -half_width,
                half_width + sample_resolution * 0.5,
                sample_resolution,
                dtype=np.float32,
            )
            aa, ss = np.meshgrid(along, side, indexing="ij")
            ratios = np.clip(aa.reshape(-1, 1) / max(connector_length, 1e-6), 0.0, 1.0)
            bridge_xy = (
                foot[None, :2]
                + aa.reshape(-1, 1) * tangent[None, :]
                + ss.reshape(-1, 1) * side_axis[None, :]
            )
            bridge_z = foot[2] + ratios * (float(endpoint[2]) - float(foot[2]))
            bridge_points = np.column_stack([bridge_xy, bridge_z.reshape(-1)]).astype(
                np.float32, copy=False
            )
            bridge_colors = np.full_like(bridge_points, 100.0, dtype=np.float32)
            bridge_pcd = gpu_pointcloud_from_array(bridge_points, bridge_colors, self.pcd_device)
            self.transition_support_pcd = gpu_merge_pointcloud(
                self.transition_support_pcd, bridge_pcd
            ).voxel_down_sample(max(self.pcd_resolution, 0.04))
            return True
        except Exception as exc:
            logging.debug(f"[StairTransition] entry bridge failed: {exc}")
            return False

    def _update_transition_support(self, current_stair_pcd, current_platform_pcd):
        """Persist confirmed treads/landings and update the transition state."""
        had_fresh_transition = self._transition_fresh()
        confirmed = False
        if current_stair_pcd is not None and not current_stair_pcd.is_empty():
            points = current_stair_pcd.point.positions.cpu().numpy()
            dxy = points[:, :2] - np.asarray(self.current_position[:2])[None, :]
            confirmation_radius = float(self.local_stair_radius)
            if bool(getattr(self, "stair_instruction_prior", False)):
                # A staircase first observed from its base can be mostly
                # outside the ordinary 2.5 m local-support disk even though
                # its connected landing and tread geometry are valid (ep316).
                confirmation_radius = max(
                    confirmation_radius,
                    float(os.environ.get("GROUNDINGVLN_STAIR_INSTRUCTION_CONFIRM_RADIUS", "3.25")),
                )
            local_count = int(np.count_nonzero(np.sum(dxy * dxy, axis=1) <= confirmation_radius**2))
            required_local_points = int(self.local_stair_min_points)
            if local_count >= required_local_points:
                confirmed = True
                self.stair_pcd = gpu_merge_pointcloud(
                    self.stair_pcd, current_stair_pcd
                ).voxel_down_sample(max(self.pcd_resolution, 0.04))
                if had_fresh_transition:
                    self.transition_stair_pcd = gpu_merge_pointcloud(
                        self.transition_stair_pcd, current_stair_pcd
                    ).voxel_down_sample(max(self.pcd_resolution, 0.04))
                else:
                    # Downsampling creates an owned copy; frame-local clouds are
                    # cleared after update and must never alias persistent state.
                    self.transition_stair_pcd = current_stair_pcd.voxel_down_sample(
                        max(self.pcd_resolution, 0.04)
                    )
                logging.debug(
                    "Merging support points for confirmed stairs. "
                    f"Point count: {local_count}, confirmation threshold: {required_local_points}"
                )
            elif str(os.environ.get("GROUNDINGVLN_STAIR_DEBUG", "")).strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }:
                logging.debug(
                    "[StairDetectDebug] support rejected "
                    f"local_points={local_count}/{required_local_points}, "
                    f"radius={confirmation_radius:.2f}m"
                )

        if confirmed and current_platform_pcd is not None and not current_platform_pcd.is_empty():
            if had_fresh_transition:
                self.landing_pcd = gpu_merge_pointcloud(
                    self.landing_pcd, current_platform_pcd
                ).voxel_down_sample(max(self.grid_resolution, 0.05))
            else:
                self.landing_pcd = current_platform_pcd.voxel_down_sample(
                    max(self.grid_resolution, 0.05)
                )
        elif confirmed and not had_fresh_transition:
            self.landing_pcd = o3d.t.geometry.PointCloud(self.pcd_device)

        if not confirmed and not had_fresh_transition:
            self._clear_transition_state()
            return False

        # The planner bridge contains only walkable support.  Proposal edges are
        # kept out deliberately; they are useful for visualization/diagnostics,
        # but are not evidence of free space.
        self.transition_support_pcd = gpu_merge_pointcloud(
            self.transition_stair_pcd, self.landing_pcd
        ).voxel_down_sample(max(self.pcd_resolution, 0.04))

        if not confirmed:
            self._append_transition_entry_bridge()
            return False

        floor_z = float(self.last_floor_height)
        min_height = float(os.environ.get("GROUNDINGVLN_FLOOR_MIN_SWITCH_HEIGHT", "0.45"))
        max_height = float(os.environ.get("GROUNDINGVLN_TRANSITION_MAX_HEIGHT", "4.0"))
        # Use the persistent landing cloud, not only this frame's platform.
        # Once the opposite landing has been observed, a partial view halfway
        # up the stairs must not downgrade the target to its highest visible
        # tread; doing so can make an intermediate wide step trigger an early
        # floor switch.  A newly observed landing is merged above and therefore
        # still updates this set immediately.
        landing_points = (
            None if self.landing_pcd.is_empty() else self.landing_pcd.point.positions.cpu().numpy()
        )
        landing_heights = self._cluster_surface_heights(landing_points)
        persistent_landing_candidates = [
            z for z in landing_heights if min_height <= abs(z - floor_z) <= max_height
        ]
        current_landing_points = (
            None
            if current_platform_pcd is None or current_platform_pcd.is_empty()
            else current_platform_pcd.point.positions.cpu().numpy()
        )
        current_landing_heights = self._cluster_surface_heights(current_landing_points)
        current_landing_candidates = [
            z for z in current_landing_heights if min_height <= abs(z - floor_z) <= max_height
        ]
        # Infer travel direction before selecting a landing endpoint.  A
        # winder can expose its lower/return-side platform much more clearly
        # than its upper platform.  Treating either connected endpoint as an
        # adjacent-floor target caused an ascent to commit on the lower
        # turning tread (ep3).  Actual vertical motion is strongest evidence,
        # followed by an established transition and then camera heading.
        agent_foot_z = float(self.current_position[2] + self.initial_floor_height)
        vertical_motion = agent_foot_z - floor_z
        direction_hint = 0
        if abs(vertical_motion) >= 0.10:
            direction_hint = int(np.sign(vertical_motion))
        elif had_fresh_transition:
            direction_hint = int(self.transition_direction)
        elif self._stair_track_axis is not None:
            try:
                forward = np.asarray(self.current_rotation, dtype=np.float64) @ np.array(
                    [0.0, 0.0, -1.0], dtype=np.float64
                )
                forward_xy = forward[:2]
                forward_norm = float(np.linalg.norm(forward_xy))
                if forward_norm > 1e-6:
                    heading_alignment = float(
                        np.dot(
                            forward_xy / forward_norm,
                            self._stair_track_axis,
                        )
                    )
                    if abs(heading_alignment) >= 0.25:
                        direction_hint = 1 if heading_alignment > 0 else -1
            except Exception:
                direction_hint = 0

        # A landing used as an ascent target must belong to the high end of the
        # confirmed treads; for descent it must belong to the low end.  Allow
        # roughly one riser because the synthesized support deliberately stops
        # before a broad landing.  Apply the rule separately to current and
        # persistent candidates so a wrong current endpoint cannot hide a
        # previously observed correct one.
        endpoint_tolerance = float(
            os.environ.get("GROUNDINGVLN_TRANSITION_ENDPOINT_HEIGHT_TOL", "0.28")
        )
        stair_endpoint_points = (
            self.transition_stair_pcd.point.positions.cpu().numpy()
            if not self.transition_stair_pcd.is_empty()
            else (
                None
                if current_stair_pcd is None or current_stair_pcd.is_empty()
                else current_stair_pcd.point.positions.cpu().numpy()
            )
        )
        if direction_hint != 0 and stair_endpoint_points is not None:
            stair_low = float(np.percentile(stair_endpoint_points[:, 2], 2))
            stair_high = float(np.percentile(stair_endpoint_points[:, 2], 98))

            def _matches_travel_endpoint(height):
                if direction_hint > 0:
                    return float(height) >= stair_high - endpoint_tolerance
                return float(height) <= stair_low + endpoint_tolerance

            current_landing_candidates = [
                z for z in current_landing_candidates if _matches_travel_endpoint(z)
            ]
            persistent_landing_candidates = [
                z for z in persistent_landing_candidates if _matches_travel_endpoint(z)
            ]

            # Never let a partial view behind the agent replace the endpoint
            # already reached by the ascent/descent.  A true arrival landing
            # can sit a few centimetres below the estimated foot height, hence
            # the symmetric tolerance; an intermediate platform left far
            # behind cannot.  Filter current and persistent sets separately so
            # an unsuitable current component falls back to the accumulated
            # correct endpoint.
            behind_tolerance = float(os.environ.get("GROUNDINGVLN_TRANSITION_BEHIND_TOL", "0.18"))

            def _not_behind_agent(height):
                if direction_hint > 0:
                    return float(height) >= agent_foot_z - behind_tolerance
                return float(height) <= agent_foot_z + behind_tolerance

            current_landing_candidates = [
                z for z in current_landing_candidates if _not_behind_agent(z)
            ]
            persistent_landing_candidates = [
                z for z in persistent_landing_candidates if _not_behind_agent(z)
            ]

        # A newly confirmed correct endpoint set supersedes stale candidates;
        # when this frame sees no suitable landing, fall back to the persistent
        # cloud so the target never degrades to an intermediate tread.
        landing_candidates = current_landing_candidates or persistent_landing_candidates
        candidates = list(landing_candidates)
        target_from_landing = bool(candidates)
        # A partially visible staircase may not yet expose a full landing.  Its
        # confirmed end tread is still enough to keep a provisional bridge
        # alive; the actual floor switch remains gated by under-foot platform
        # validation in ``_detect_and_update_floor``.
        if not candidates:
            # Use the accumulated flight support.  Turning the camera can hide
            # the upper few treads for one frame; deriving the provisional
            # target from only that frame made it jump backwards and could
            # invalidate an otherwise valid cross-height goal.  Spatially
            # persisted support preserves the farthest tread already observed
            # without introducing any temporal confirmation delay.
            stair_source = (
                self.transition_stair_pcd
                if not self.transition_stair_pcd.is_empty()
                else current_stair_pcd
            )
            stair_points = stair_source.point.positions.cpu().numpy()
            stair_heights = self._cluster_surface_heights(stair_points, bin_size=0.08, min_points=5)
            candidates = [z for z in stair_heights if min_height <= abs(z - floor_z) <= max_height]
        if not candidates:
            # The geometry is still a confirmed walkable stair support even if
            # its opposite landing is not visible yet.  Keep it navigable, but
            # do not activate floor switching without a target height.
            if direction_hint != 0 and abs(vertical_motion) >= 0.10:
                self.transition_active = True
                self.transition_direction = int(direction_hint)
                self.transition_target_height = None
                self.transition_last_seen_iteration = int(self.update_iterations)
            self._append_transition_entry_bridge()
            return True

        # A real landing observation overrides a provisional tread target.
        directional_candidates = [
            z
            for z in candidates
            if direction_hint == 0 or int(np.sign(z - floor_z)) == direction_hint
        ]
        if directional_candidates:
            candidates = directional_candidates
        elif direction_hint != 0 and abs(vertical_motion) >= 0.10:
            # Actual simulator height change outranks a stale target inferred
            # from camera heading before motion began.  ep183 initially saw an
            # upper endpoint while facing a descending flight; retaining that
            # +1 transition after the feet moved downward kept the lower floor
            # window and transition goal inconsistent.  Preserve confirmed
            # tread support, but wait for an endpoint in the measured direction.
            self.transition_active = True
            self.transition_direction = int(direction_hint)
            self.transition_target_height = None
            self.transition_last_seen_iteration = int(self.update_iterations)
            self._append_transition_entry_bridge()
            return True
        if direction_hint != 0:
            progress_margin = float(os.environ.get("GROUNDINGVLN_TRANSITION_AHEAD_MARGIN", "0.12"))
            ahead_candidates = [
                z
                for z in candidates
                if (
                    z >= agent_foot_z + progress_margin
                    if direction_hint > 0
                    else z <= agent_foot_z - progress_margin
                )
            ]
            if ahead_candidates:
                candidates = ahead_candidates
        if target_from_landing:
            # Connected landing detection returns physical flight endpoints.
            # The nearest non-current endpoint is the adjacent landing for a
            # mid-stair start; choosing the farthest one can lock onto the floor
            # behind the agent.
            target_z = min(candidates, key=lambda z: abs(z - agent_foot_z))
        else:
            # A provisional target derived only from treads should reach as far
            # along the visible flight as possible, not stop at the first level
            # that happens to exceed the minimum floor-height threshold.
            target_z = max(candidates, key=lambda z: abs(z - floor_z))
        direction = 1 if target_z > floor_z else -1
        self.transition_active = True
        self.transition_direction = direction
        self.transition_target_height = float(target_z)
        self.transition_last_seen_iteration = int(self.update_iterations)
        self._append_transition_entry_bridge()
        return True

    def _is_transition_goal(self, target_point, xy_radius=0.85, z_tolerance=0.32):
        """Whether a cross-height target is supported by the active stair bridge."""
        if not self._transition_fresh() or self.transition_target_height is None:
            return False
        target = np.asarray(target_point, dtype=np.float32)[:3]
        floor_z = float(self.last_floor_height)
        dz = float(target[2] - floor_z)
        if abs(dz) < float(os.environ.get("GROUNDINGVLN_FLOOR_MIN_SWITCH_HEIGHT", "0.45")):
            return False
        if np.sign(dz) != int(self.transition_direction):
            return False
        if abs(float(target[2]) - float(self.transition_target_height)) > 0.50:
            return False

        if self.transition_stair_pcd.is_empty():
            return False
        goal_matches_support = False
        for goal_support in (self.landing_pcd, self.transition_stair_pcd):
            if goal_support.is_empty():
                continue
            goal_points = goal_support.point.positions.cpu().numpy()
            goal_dxy = np.linalg.norm(goal_points[:, :2] - target[None, :2], axis=1)
            goal_dz = np.abs(goal_points[:, 2] - target[2])
            if np.any((goal_dxy <= float(xy_radius)) & (goal_dz <= float(z_tolerance))):
                goal_matches_support = True
                break
        if not goal_matches_support:
            return False

        foot = np.asarray(self.current_position, dtype=np.float32).copy()
        foot[2] += float(self.initial_floor_height)
        for start_support in (self.transition_stair_pcd, self.landing_pcd):
            if start_support.is_empty():
                continue
            support_points = start_support.point.positions.cpu().numpy()
            start_dxy = np.linalg.norm(support_points[:, :2] - foot[None, :2], axis=1)
            start_dz = np.abs(support_points[:, 2] - foot[2])
            if np.any((start_dxy <= 1.10) & (start_dz <= 0.55)):
                return True
        return False

    def _filter_confirmed_support_from_obstacles(self, radius=0.11):
        """Remove only surface points backed by confirmed stair/landing support.

        This replaces the former blanket rule that ignored every obstacle near
        any purple stair point.  Furniture above a landing remains an obstacle;
        only points within a small 3-D band of a confirmed walkable surface are
        removed.
        """
        if self.obstacle_pcd.is_empty() or self.transition_support_pcd.is_empty():
            return
        try:
            support = self.transition_support_pcd.voxel_down_sample(max(float(radius), 0.08))
            support_points = support.point.positions.cpu().numpy()
            obstacle_points = self.obstacle_pcd.point.positions.cpu().numpy()
            obstacle_tree = o3d.geometry.KDTreeFlann(self.obstacle_pcd.to_legacy())
            keep = np.ones(obstacle_points.shape[0], dtype=bool)
            for point in support_points:
                count, indices, _ = obstacle_tree.search_radius_vector_3d(
                    point.astype(np.float64), float(radius)
                )
                if count > 0:
                    keep[np.asarray(indices, dtype=np.int64)] = False
            if np.all(keep):
                return
            remaining = np.where(keep)[0]
            if remaining.size == 0:
                self.obstacle_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
            else:
                index_tensor = o3d.core.Tensor(
                    remaining, dtype=o3d.core.Dtype.Int64, device=self.obstacle_pcd.device
                )
                self.obstacle_pcd = self.obstacle_pcd.select_by_index(index_tensor)
        except Exception as e:
            logging.debug(f"[StairTransition] obstacle support filtering failed: {e}")

    def _estimated_geometry_obstacle_cloud(self, floor_top_margin, empty):
        """Fuse current obstacles with confirmed, visibility-cleared history."""

        if self.obstacle_evidence is None:
            self.obstacle_evidence = self._new_obstacle_evidence()
            if self.floor_level in self.pcds_per_floor:
                self.pcds_per_floor[self.floor_level]["obstacle_evidence"] = self.obstacle_evidence

        current_obstacles = empty()
        if not self.current_pcd.is_empty():
            z = self.current_pcd.point.positions[:, 2]
            _, upper_bound = self._active_vertical_bounds()
            mask = (z > self.floor_height + float(floor_top_margin)) & (z < float(upper_bound))
            current_obstacles = self.current_pcd.select_by_index(mask.nonzero()[0])

        if current_obstacles.is_empty():
            current_points = np.empty((0, 3), dtype=np.float32)
            current_colors = np.empty((0, 3), dtype=np.float32)
        else:
            current_points = (
                current_obstacles.point.positions.cpu().numpy().astype(np.float32, copy=False)
            )
            try:
                current_colors = (
                    current_obstacles.point.colors.cpu().numpy().astype(np.float32, copy=False)
                )
            except Exception:
                current_colors = np.zeros_like(current_points, dtype=np.float32)

        confirmed_points, confirmed_colors, audit = self.obstacle_evidence.update(
            current_points,
            current_colors,
            frame_index=self.update_iterations,
            free_space_observations=getattr(self, "_current_free_space_observations", ()),
        )
        confirmed_cloud = empty()
        if confirmed_points.size:
            # gpu_pointcloud_from_array consumes byte-range colours.
            confirmed_cloud = gpu_pointcloud_from_array(
                confirmed_points,
                confirmed_colors * 255.0,
                self.pcd_device,
            )

        if current_obstacles.is_empty():
            obstacle_cloud = confirmed_cloud
        elif confirmed_cloud.is_empty():
            obstacle_cloud = current_obstacles
        else:
            obstacle_cloud = gpu_merge_pointcloud(
                current_obstacles, confirmed_cloud
            ).voxel_down_sample(self.pcd_resolution)

        audit["active_current_points"] = int(current_points.shape[0])
        audit["active_total_points"] = (
            0 if obstacle_cloud.is_empty() else int(obstacle_cloud.point.positions.shape[0])
        )
        self.last_obstacle_evidence_audit = audit
        return obstacle_cloud

    def _integrate_frame_navigation(
        self,
        current_stair_pcd,
        current_platform_pcd,
        interpolation_steps=30,
        floor_top_margin=0.15,
        transition_already_updated=False,
        frame_support_confirmed=None,
    ):
        """Fuse committed-floor free space and provisional transition support."""
        if self.temporal_obstacle_filter:
            override = os.environ.get("GROUNDINGVLN_VISUAL_FLOOR_TOP_MARGIN_M", "").strip()
            if override:
                floor_top_margin = float(override)
                if not np.isfinite(floor_top_margin) or not 0.0 < floor_top_margin <= 0.35:
                    raise ValueError("Visual floor top margin must be in (0, 0.35] metres")
        self.last_navigation_floor_margin_m = float(floor_top_margin)
        if not transition_already_updated:
            frame_support_confirmed = self._update_transition_support(
                current_stair_pcd, current_platform_pcd
            )
        frame_support_confirmed = bool(frame_support_confirmed)

        def empty():
            return o3d.t.geometry.PointCloud(self.pcd_device)

        if self.current_pcd.is_empty():
            original_floor_pcd = empty()
        else:
            z = self.current_pcd.point.positions[:, 2]
            floor_mask = (z >= self.floor_height - 0.25) & (
                z <= self.floor_height + float(floor_top_margin)
            )
            original_floor_pcd = self.current_pcd.select_by_index(floor_mask.nonzero()[0])

        floor_view = empty()
        if not original_floor_pcd.is_empty():
            floor_points = original_floor_pcd.point.positions.cpu().numpy()
            standing = np.array(
                [
                    self.current_position[0],
                    self.current_position[1],
                    self.current_position[2] + self.initial_floor_height,
                ],
                dtype=np.float32,
            )
            interpolated = np.linspace(
                np.broadcast_to(standing, floor_points.shape),
                floor_points,
                max(2, int(interpolation_steps)),
            ).reshape(-1, 3)
            mask = (interpolated[:, 2] >= self.floor_height - 0.25) & (
                interpolated[:, 2] <= self.floor_height + 0.25
            )
            interpolated = interpolated[mask]
            if interpolated.size:
                colors = np.full_like(interpolated, 100.0, dtype=np.float32)
                floor_view = gpu_pointcloud_from_array(
                    interpolated, colors, self.pcd_device
                ).voxel_down_sample(self.grid_resolution)

        frame_support = (
            gpu_merge_pointcloud(current_stair_pcd, current_platform_pcd)
            if frame_support_confirmed
            else empty()
        )

        def _merge_navigation_support(first, second, resolution):
            # Open3D tensor point clouds with no point attributes are valid
            # empties, but voxel_down_sample() on such a cloud raises
            # ``IndexError: _Map_base::at`` while looking up ``positions``.
            # This occurs naturally when a mid-stair frame contains neither
            # committed-floor points nor a newly confirmed support surface.
            if first.is_empty() and second.is_empty():
                return empty()
            return gpu_merge_pointcloud(first, second).voxel_down_sample(resolution)

        self.current_view_navigable_pcd = _merge_navigation_support(
            floor_view, frame_support, self.grid_resolution
        )
        self.navigable_pcd = _merge_navigation_support(
            self.navigable_pcd,
            self.current_view_navigable_pcd,
            self.pcd_resolution,
        )
        if not self.transition_support_pcd.is_empty():
            self.navigable_pcd = gpu_merge_pointcloud(
                self.navigable_pcd, self.transition_support_pcd
            ).voxel_down_sample(self.pcd_resolution)

        if self.temporal_obstacle_filter:
            self.obstacle_pcd = self._estimated_geometry_obstacle_cloud(floor_top_margin, empty)
            self._filter_confirmed_support_from_obstacles()
        elif not self.useful_pcd.is_empty():
            self.obstacle_pcd = self.useful_pcd.select_by_index(
                (
                    self.useful_pcd.point.positions[:, 2]
                    > self.floor_height + float(floor_top_margin)
                ).nonzero()[0]
            )
            self._filter_confirmed_support_from_obstacles()
        else:
            self.obstacle_pcd = empty()

        if self.navigable_pcd.is_empty() and not original_floor_pcd.is_empty():
            self.navigable_pcd = original_floor_pcd.voxel_down_sample(self.pcd_resolution)

    def is_on_platform(
        self,
        scene_pcd,
        search_radius=1.5,
        plane_distance=0.05,
        min_area=0.5,
        min_support_ratio=0.35,
        min_radius=0.35,
        max_height_diff=0.4,
        bottom_height_tolerance=0.1,
        area_grid_resolution=0.12,
        underfoot_radius=0.28,
        min_underfoot_points=8,
    ):
        metrics = {}
        try:
            if scene_pcd.is_empty() or scene_pcd.point.positions.shape[0] < 50:
                return False, metrics

            pts_np = scene_pcd.point.positions.cpu().numpy()
            agent_xy = self.current_position[:2]
            dx = pts_np[:, 0] - agent_xy[0]
            dy = pts_np[:, 1] - agent_xy[1]
            dist2 = dx * dx + dy * dy
            local_mask = dist2 <= (search_radius**2)
            if not np.any(local_mask):
                return False, metrics

            local_pts = pts_np[local_mask]
            local_count = local_pts.shape[0]
            if local_count < 30:
                return False, metrics

            agent_z = float(self.current_position[2] + self.initial_floor_height)
            local_z = local_pts[:, 2]
            finite_mask = np.isfinite(local_z)
            if not np.any(finite_mask):
                return False, metrics
            local_pts = local_pts[finite_mask]
            local_z = local_z[finite_mask]
            local_count = local_pts.shape[0]
            if local_count < 30:
                return False, metrics

            z_min = float(local_z.min())

            bin_size = max(float(plane_distance), 1e-3)
            z_bins = np.floor((local_z - z_min) / bin_size).astype(np.int32)
            bin_ids, counts = np.unique(z_bins, return_counts=True)
            if bin_ids.size == 0:
                return False, metrics

            bin_heights = z_min + (bin_ids.astype(np.float64) + 0.5) * bin_size
            close_bins = np.where(
                (np.abs(bin_heights - agent_z) < float(bottom_height_tolerance)) & (counts >= 20)
            )[0]
            if close_bins.size > 0:
                candidate_bins = close_bins
            else:
                near_bottom = np.abs(bin_heights - agent_z) <= max(
                    float(max_height_diff), float(bottom_height_tolerance)
                )
                candidate_bins = np.where(near_bottom)[0]
            if candidate_bins.size == 0:
                candidate_bins = np.arange(bin_ids.size)

            if close_bins.size > 0:
                best_rel = candidate_bins[np.argmin(np.abs(bin_heights[candidate_bins] - agent_z))]
            else:
                best_rel = candidate_bins[np.argmax(counts[candidate_bins])]
            plane_z_seed = bin_heights[best_rel]
            height_band = max(float(plane_distance) * 1.5, 0.06)
            inlier_mask = np.abs(local_z - plane_z_seed) <= height_band
            inlier_count = int(np.count_nonzero(inlier_mask))
            if inlier_count < 20:
                return False, metrics

            inlier_pts = local_pts[inlier_mask]
            plane_z_mean = float(np.median(inlier_pts[:, 2]))
            z_std = float(inlier_pts[:, 2].std())
            support_ratio = inlier_count / (local_count + 1e-6)

            pts_xy = inlier_pts[:, :2]
            grid_resolution = max(float(area_grid_resolution), float(self.pcd_resolution), 1e-3)
            grid_xy = np.floor(pts_xy / grid_resolution).astype(np.int32)
            grid_view = (
                np.ascontiguousarray(grid_xy).view([("x", np.int32), ("y", np.int32)]).reshape(-1)
            )
            occupied_cells = int(np.unique(grid_view).shape[0])
            area_xy = occupied_cells * grid_resolution * grid_resolution

            radius_est = math.sqrt(area_xy / math.pi) if area_xy > 0 else 0.0
            vertical_diff = abs(agent_z - plane_z_mean)
            vertical_score = 1.0 if z_std < 0.08 else max(0.0, 1.0 - z_std / 0.4)

            close_to_agent_bottom = vertical_diff < float(bottom_height_tolerance)
            underfoot_dist2 = np.sum(
                (inlier_pts[:, :2] - agent_xy[None, :]) ** 2,
                axis=1,
            )
            underfoot_count = int(np.count_nonzero(underfoot_dist2 <= float(underfoot_radius) ** 2))
            has_underfoot_support = underfoot_count >= int(min_underfoot_points)

            flag = (
                has_underfoot_support
                and vertical_score >= 0.95
                and support_ratio >= min_support_ratio
                and area_xy >= min_area
                and radius_est >= min_radius
                and vertical_diff <= max_height_diff
                and z_std < 0.08
            )

            if (
                not flag
                and has_underfoot_support
                and close_to_agent_bottom
                and vertical_score >= 0.95
                and area_xy >= (min_area * 0.8)
                and radius_est >= (min_radius * 0.8)
            ):
                flag = True

            metrics = {
                "inlier_count": int(inlier_count),
                "local_count": int(local_count),
                "support_ratio": float(support_ratio),
                "vertical_score": float(vertical_score),
                "plane_height_mean": float(plane_z_mean),
                "agent_z": float(agent_z),
                "vertical_diff": float(vertical_diff),
                "area_xy": float(area_xy),
                "radius_est": float(radius_est),
                "z_std": float(z_std),
                "occupied_cells": int(occupied_cells),
                "bottom_height_tolerance": float(bottom_height_tolerance),
                "underfoot_count": int(underfoot_count),
                "underfoot_radius": float(underfoot_radius),
                "has_underfoot_support": bool(has_underfoot_support),
            }
            return bool(flag), metrics
        except Exception as e:
            logging.debug(f"[is_on_platform] error: {e}")
            return False, metrics

    def _safe_clear_tpcd(self, pcd):
        try:
            if isinstance(pcd, o3d.t.geometry.PointCloud):
                pcd.clear()
        except Exception:
            pass
        return o3d.t.geometry.PointCloud(self.pcd_device)

    def release_vram(self, *, collect_cycles=True):
        try:
            if hasattr(o3d.core, "cuda") and hasattr(o3d.core.cuda, "release_cache"):
                o3d.core.cuda.release_cache()
        except Exception:
            pass
        if collect_cycles:
            gc.collect()

    def translate_2d_coordinate_to_3d_world(
        self, x, y, depth, camera_intrinsic=None, agent_position=None, agent_rotation=None
    ):
        """Unproject a valid pixel into the same world frame as the fused cloud."""
        if depth is None:
            return None
        if depth.ndim == 3:
            depth = depth[:, :, 0]
        height, width = depth.shape
        u, v = int(round(x)), int(round(y))
        if not (0 <= u < width and 0 <= v < height):
            return None
        distance = float(depth[v, u])
        if not np.isfinite(distance) or distance <= 0:
            return None
        intrinsic = self.camera_intrinsic if camera_intrinsic is None else camera_intrinsic
        camera_point = np.array(
            [
                (u - intrinsic[0][2]) * distance / intrinsic[0][0],
                (height - 1 - v - intrinsic[1][2]) * distance / intrinsic[1][1],
                -distance,
            ],
            dtype=np.float32,
        )
        position = self.current_position if agent_position is None else agent_position
        rotation = self.current_rotation if agent_rotation is None else agent_rotation
        if hasattr(rotation, "as_rotation_matrix"):
            rotation = rotation.as_rotation_matrix()
        return np.asarray(rotation)[:3, :3] @ camera_point + position

    def update_multiview(
        self,
        views,
        primary_index=None,
        do_instance_segmentation=False,
        interpolation_steps=20,
        floor_top_margin=0.20,
    ):
        t0 = time.time()
        if not views:
            return []

        if primary_index is None:
            primary_index = len(views) - 1
        primary_index = max(0, min(primary_index, len(views) - 1))
        primary_view = views[primary_index]

        self.current_position = (
            self.translation_func(primary_view["position"]) - self.initial_position
        )
        self.current_rotation = self.rotation_func(primary_view["rotation"])
        self._sync_floor_height_to_agent_foot()
        self._detect_and_update_floor()
        self._sync_floor_height_to_agent_foot()

        if len(self.trajectory_position) == 0 or not np.allclose(
            self.trajectory_position[-1], self.current_position, atol=1e-1
        ):
            if isinstance(self.current_position, np.ndarray):
                self.trajectory_position.append(self.current_position.copy())
            else:
                self.trajectory_position.append(np.array(self.current_position))

        merged_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        primary_processed = None
        free_space_observations = []

        for idx, view in enumerate(views):
            current_depth = self._preprocess_sensor_depth(view["depth"])
            current_rgb = preprocess_image(view["rgb"])[:, :, :3]
            if np.sum(current_depth) <= 0:
                if idx == primary_index:
                    primary_processed = {
                        "rgb": current_rgb,
                        "depth": current_depth,
                        "position": self.translation_func(view["position"]) - self.initial_position,
                        "rotation": self.rotation_func(view["rotation"]),
                        "camera_intrinsic": view.get("camera_intrinsic", self.camera_intrinsic),
                        "pcd": o3d.t.geometry.PointCloud(self.pcd_device),
                    }
                continue

            view_position = self.translation_func(view["position"]) - self.initial_position
            view_rotation = self.rotation_func(view["rotation"])
            view_intrinsic = view.get("camera_intrinsic", self.camera_intrinsic)
            camera_points, camera_colors = get_pointcloud_from_depth(
                current_rgb, current_depth, view_intrinsic
            )
            world_points = translate_to_world(camera_points, view_position, view_rotation)
            view_pcd = gpu_pointcloud_from_array(
                world_points, camera_colors, self.pcd_device
            ).voxel_down_sample(self.pcd_resolution)
            processed = {
                "rgb": current_rgb,
                "depth": current_depth,
                "position": view_position,
                "rotation": view_rotation,
                "camera_intrinsic": view_intrinsic,
                "pcd": view_pcd,
            }
            free_space_observations.append(
                {
                    "depth": current_depth,
                    "position": view_position,
                    "rotation": view_rotation,
                    "intrinsic": view_intrinsic,
                }
            )
            if idx == primary_index:
                primary_processed = processed
            merged_pcd = gpu_merge_pointcloud(merged_pcd, view_pcd)

        if primary_processed is None:
            primary_processed = {
                "rgb": preprocess_image(primary_view["rgb"])[:, :, :3],
                "depth": self._preprocess_sensor_depth(primary_view["depth"]),
                "position": self.current_position,
                "rotation": self.current_rotation,
                "camera_intrinsic": primary_view.get("camera_intrinsic", self.camera_intrinsic),
                "pcd": o3d.t.geometry.PointCloud(self.pcd_device),
            }

        self.current_rgb = primary_processed["rgb"]
        self.current_depth = primary_processed["depth"]
        self.current_position = primary_processed["position"]
        self.current_rotation = primary_processed["rotation"]
        self._current_free_space_observations = free_space_observations

        if merged_pcd.is_empty():
            self.current_view_navigable_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
            logging.debug(f"Elapsed time: {time.time() - t0:.3f}s")
            return []

        self.current_pcd = merged_pcd.voxel_down_sample(self.pcd_resolution)

        instances = []
        # Detect from the uncommitted raw scene before applying the active
        # floor's vertical window.  This preserves the opposite landing during
        # both ascent and descent.
        self.scene_pcd = gpu_merge_pointcloud(self.current_pcd, self.scene_pcd).voxel_down_sample(
            self.pcd_resolution
        )
        current_stair_pcd, current_platform_pcd = self._detect_local_stair_transition(
            self.scene_pcd
        )
        frame_support_confirmed = self._update_transition_support(
            current_stair_pcd, current_platform_pcd
        )

        lower_bound, upper_bound = self._active_vertical_bounds()
        if not self.scene_pcd.is_empty():
            self.scene_pcd = self.scene_pcd.select_by_index(
                (self.scene_pcd.point.positions[:, 2] > lower_bound).nonzero()[0]
            )
        if not self.scene_pcd.is_empty():
            self.useful_pcd = self.scene_pcd.select_by_index(
                (self.scene_pcd.point.positions[:, 2] < upper_bound).nonzero()[0]
            )
        else:
            self.useful_pcd = o3d.t.geometry.PointCloud(self.pcd_device)

        self._integrate_frame_navigation(
            current_stair_pcd,
            current_platform_pcd,
            interpolation_steps=interpolation_steps,
            floor_top_margin=floor_top_margin,
            transition_already_updated=True,
            frame_support_confirmed=frame_support_confirmed,
        )

        self.trajectory_pcd = gpu_pointcloud_from_array(
            np.array(self.trajectory_position),
            np.zeros((len(self.trajectory_position), 3)),
            self.pcd_device,
        )
        self.update_iterations += 1

        try:
            if "current_stair_pcd" in locals():
                current_stair_pcd.clear()
                del current_stair_pcd

            if isinstance(self.current_pcd, o3d.t.geometry.PointCloud):
                self.current_pcd.clear()
                self.current_pcd = o3d.t.geometry.PointCloud(self.pcd_device)

            if isinstance(self.useful_pcd, o3d.t.geometry.PointCloud):
                self.useful_pcd.clear()
                self.useful_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        except Exception:
            pass

        if (self.update_iterations % 5) == 0:
            self.release_vram(
                collect_cycles=getattr(self, "_force_periodic_cycle_collection", True)
            )

        return instances

    def update(self, rgb, depth, position, rotation, do_instance_segmentation=False):

        t0 = time.time()

        self.current_position = self.translation_func(position) - self.initial_position
        self.current_rotation = self.rotation_func(rotation)
        self._sync_floor_height_to_agent_foot()
        self._detect_and_update_floor()
        self._sync_floor_height_to_agent_foot()
        t1 = time.time()

        self.current_depth = self._preprocess_sensor_depth(depth)
        self.current_rgb = preprocess_image(rgb)[:, :, :3]
        self._current_free_space_observations = []

        if len(self.trajectory_position) == 0 or not np.allclose(
            self.trajectory_position[-1], self.current_position, atol=1e-1
        ):
            if isinstance(self.current_position, np.ndarray):
                self.trajectory_position.append(self.current_position.copy())
            else:
                self.trajectory_position.append(np.array(self.current_position))

        if np.sum(self.current_depth) > 0:
            self._current_free_space_observations = [
                {
                    "depth": self.current_depth,
                    "position": self.current_position,
                    "rotation": self.current_rotation,
                    "intrinsic": self.camera_intrinsic,
                }
            ]
            camera_points, camera_colors = get_pointcloud_from_depth(
                self.current_rgb, self.current_depth, self.camera_intrinsic
            )
            world_points = translate_to_world(
                camera_points, self.current_position, self.current_rotation
            )
            self.current_pcd = gpu_pointcloud_from_array(
                world_points, camera_colors, self.pcd_device
            ).voxel_down_sample(self.pcd_resolution)
        else:
            self.current_view_navigable_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
            logging.debug(f"Elapsed time: {time.time() - t0:.3f}s")
            # ``update`` is consumed as an instance list by every agent.  A
            # depth-less frame contains no usable instances, but returning
            # bare None breaks that contract and later crashes visualization.
            return []
        t2 = time.time()

        instances = []
        t3 = t4 = t5 = t6 = time.time()

        # Keep an uncommitted local scene for stair recognition.  The confirmed
        # transition is updated before applying vertical clipping so the same
        # frame can include the opposite landing and its obstacles.
        self.scene_pcd = gpu_merge_pointcloud(self.current_pcd, self.scene_pcd).voxel_down_sample(
            self.pcd_resolution
        )
        current_stair_pcd, current_platform_pcd = self._detect_local_stair_transition(
            self.scene_pcd
        )
        frame_support_confirmed = self._update_transition_support(
            current_stair_pcd, current_platform_pcd
        )

        lower_bound, upper_bound = self._active_vertical_bounds()
        if not self.scene_pcd.is_empty():
            self.scene_pcd = self.scene_pcd.select_by_index(
                (self.scene_pcd.point.positions[:, 2] > lower_bound).nonzero()[0]
            )
        if not self.scene_pcd.is_empty():
            self.useful_pcd = self.scene_pcd.select_by_index(
                (self.scene_pcd.point.positions[:, 2] < upper_bound).nonzero()[0]
            )
        else:
            self.useful_pcd = o3d.t.geometry.PointCloud(self.pcd_device)

        self._integrate_frame_navigation(
            current_stair_pcd,
            current_platform_pcd,
            interpolation_steps=50,
            floor_top_margin=0.10,
            transition_already_updated=True,
            frame_support_confirmed=frame_support_confirmed,
        )

        self.trajectory_pcd = gpu_pointcloud_from_array(
            np.array(self.trajectory_position),
            np.zeros((len(self.trajectory_position), 3)),
            self.pcd_device,
        )

        self.update_iterations += 1
        t7 = time.time()

        # ========================

        # ========================
        try:
            if "current_stair_pcd" in locals():
                current_stair_pcd.clear()
                del current_stair_pcd

            if isinstance(self.current_pcd, o3d.t.geometry.PointCloud):
                self.current_pcd.clear()
                self.current_pcd = o3d.t.geometry.PointCloud(self.pcd_device)

            if isinstance(self.useful_pcd, o3d.t.geometry.PointCloud):
                self.useful_pcd.clear()
                self.useful_pcd = o3d.t.geometry.PointCloud(self.pcd_device)
        except Exception:
            pass

        if (self.update_iterations % 5) == 0:
            self.release_vram(
                collect_cycles=getattr(self, "_force_periodic_cycle_collection", True)
            )

        return instances

    def release_all_vram(self):

        pcd_attr_names = [
            "scene_pcd",
            "navigable_pcd",
            "obstacle_pcd",
            "trajectory_pcd",
            "current_pcd",
            "useful_pcd",
            "frontier_pcd",
            "current_view_navigable_pcd",
            "stair_pcd",
            "stair_edge_pcd",
            "platform_pcd",
            "landing_pcd",
            "transition_stair_pcd",
            "transition_support_pcd",
        ]
        for name in pcd_attr_names:
            self._safe_clear_tpcd(getattr(self, name, None))

        try:
            if hasattr(self, "pcds_per_floor") and isinstance(self.pcds_per_floor, dict):
                for _, data in list(self.pcds_per_floor.items()):
                    for k in ["scene_pcd", "navigable_pcd", "obstacle_pcd"]:
                        self._safe_clear_tpcd(data.get(k))

                    for ent in data.get("object_entities", []):
                        self._safe_clear_tpcd(ent.get("pcd"))
                    data["object_entities"] = []
                    data["trajectory_position"] = []
                self.pcds_per_floor.clear()
        except Exception:
            pass

        try:
            if hasattr(self, "object_entities") and isinstance(self.object_entities, list):
                for ent in self.object_entities:
                    try:
                        self._safe_clear_tpcd(ent.get("pcd"))
                    except Exception:
                        pass
                self.object_entities.clear()
        except Exception:
            pass

        for name in ["current_depth", "current_rgb", "trajectory_position", "frontier_pcd"]:
            try:
                setattr(self, name, None)
            except Exception:
                pass

        try:
            import torch

            if (
                hasattr(self, "device")
                and isinstance(self.device, str)
                and self.device.lower().startswith("cuda")
            ):
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception:
            pass

        try:
            gc.collect()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.release_vram()
        except Exception:
            pass

        return False

    def __del__(self):
        try:
            self.release_vram()
        except Exception:
            pass
