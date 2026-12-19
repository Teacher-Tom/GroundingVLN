"""Temporal obstacle evidence for a mapper with estimated camera poses.

Estimated-pose point clouds cannot safely be accumulated forever: a small
rotation or translation error can leave an old wall floating in free space.
This module keeps only voxelised obstacle observations that were confirmed in
multiple frames and removes history that the current depth image observes as
free space.  It is deliberately NumPy-only so its geometry can be tested
without Habitat or Open3D.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

VoxelKey = Tuple[int, int, int]


def _as_depth_2d(depth: np.ndarray) -> np.ndarray:
    values = np.asarray(depth, dtype=np.float32)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[:, :, 0]
    if values.ndim != 2:
        raise ValueError(f"Depth must be HxW or HxWx1, got {values.shape}")
    return values


def points_observed_as_free(
    world_points: np.ndarray,
    depth: np.ndarray,
    intrinsic: np.ndarray,
    camera_position: np.ndarray,
    camera_rotation: np.ndarray,
    *,
    margin_m: float = 0.25,
) -> np.ndarray:
    """Return which old world points lie before the measured visible surface.

    Mapper camera coordinates use ``-Z`` as forward.  A 3x3 minimum valid
    depth is sampled around each projection: at object boundaries this keeps
    the nearest foreground measurement and avoids erasing a real obstacle due
    to a neighbouring background pixel.
    """

    points = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
    result = np.zeros(points.shape[0], dtype=bool)
    if points.size == 0:
        return result

    depth_2d = _as_depth_2d(depth)
    height, width = depth_2d.shape
    intrinsic = np.asarray(intrinsic, dtype=np.float64).reshape(3, 3)
    position = np.asarray(camera_position, dtype=np.float64).reshape(3)
    rotation = np.asarray(camera_rotation, dtype=np.float64).reshape(3, 3)

    # ``world = rotation @ camera + position`` in mapper.py.
    camera_points = (points - position[None, :]) @ rotation
    point_depth = -camera_points[:, 2]
    finite = np.all(np.isfinite(camera_points), axis=1) & (point_depth > 1e-4)
    if not np.any(finite):
        return result

    finite_indices = np.flatnonzero(finite)
    safe_depth = point_depth[finite_indices]
    pixel_x = np.full(points.shape[0], -1, dtype=np.int64)
    pixel_y = np.full(points.shape[0], -1, dtype=np.int64)
    pixel_x[finite_indices] = np.rint(
        camera_points[finite_indices, 0] * intrinsic[0, 0] / safe_depth + intrinsic[0, 2]
    ).astype(np.int64)
    pixel_y[finite_indices] = np.rint(
        -camera_points[finite_indices, 1] * intrinsic[1, 1] / safe_depth
        - intrinsic[1, 2]
        + 2.0 * intrinsic[1, 2]
        - 1.0
    ).astype(np.int64)
    inside = finite & (pixel_x >= 0) & (pixel_x < width) & (pixel_y >= 0) & (pixel_y < height)
    indices = np.flatnonzero(inside)
    if indices.size == 0:
        return result

    sampled = np.full(indices.size, np.inf, dtype=np.float64)
    base_x = pixel_x[indices]
    base_y = pixel_y[indices]
    for offset_y in (-1, 0, 1):
        sample_y = np.clip(base_y + offset_y, 0, height - 1)
        for offset_x in (-1, 0, 1):
            sample_x = np.clip(base_x + offset_x, 0, width - 1)
            values = depth_2d[sample_y, sample_x]
            valid = np.isfinite(values) & (values > 0.0)
            sampled[valid] = np.minimum(sampled[valid], values[valid])

    # The fixed component handles pose/depth noise; the proportional component
    # avoids overly aggressive clearing farther from the camera.
    required_margin = np.maximum(float(margin_m), 0.05 * point_depth[indices])
    result[indices] = np.isfinite(sampled) & (sampled > point_depth[indices] + required_margin)
    return result


@dataclass
class _VoxelEvidence:
    point: np.ndarray
    color: np.ndarray
    confirmations: int
    last_seen_frame: int


class TemporalObstacleEvidence:
    """Compact multi-frame obstacle history in a fixed mapper coordinate frame."""

    def __init__(
        self,
        *,
        voxel_size_m: float = 0.08,
        min_confirmations: int = 2,
        max_confirmation_gap_frames: int = 4,
        max_age_frames: int = 30,
        free_space_margin_m: float = 0.25,
        max_voxels: int = 200_000,
    ) -> None:
        self.voxel_size_m = float(voxel_size_m)
        self.min_confirmations = max(1, int(min_confirmations))
        self.max_confirmation_gap_frames = max(1, int(max_confirmation_gap_frames))
        self.max_age_frames = max(self.max_confirmation_gap_frames, int(max_age_frames))
        self.free_space_margin_m = float(free_space_margin_m)
        self.max_voxels = max(1, int(max_voxels))
        if not np.isfinite(self.voxel_size_m) or self.voxel_size_m <= 0.0:
            raise ValueError("voxel_size_m must be positive")
        if not np.isfinite(self.free_space_margin_m) or self.free_space_margin_m < 0.0:
            raise ValueError("free_space_margin_m must be non-negative")
        self._voxels: Dict[VoxelKey, _VoxelEvidence] = {}
        self._last_audit: Dict[str, object] = self.summary()

    def _keys(self, points: np.ndarray) -> np.ndarray:
        return np.floor(points / self.voxel_size_m).astype(np.int64)

    @staticmethod
    def _normalise_colors(colors: np.ndarray, count: int) -> np.ndarray:
        values = np.asarray(colors, dtype=np.float32)
        if values.shape != (count, 3):
            return np.zeros((count, 3), dtype=np.float32)
        if values.size and float(np.nanmax(values)) > 1.0:
            values = values / 255.0
        return np.nan_to_num(values, nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)

    def update(
        self,
        obstacle_points: np.ndarray,
        obstacle_colors: np.ndarray,
        *,
        frame_index: int,
        free_space_observations: Sequence[Mapping[str, np.ndarray]] = (),
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
        """Fuse one frame and return the confirmed historical obstacle cloud."""

        frame_index = int(frame_index)
        points = np.asarray(obstacle_points, dtype=np.float32).reshape(-1, 3)
        finite = np.all(np.isfinite(points), axis=1)
        points = points[finite]
        colors = self._normalise_colors(obstacle_colors, finite.size)[finite]

        cleared = 0
        if self._voxels and free_space_observations:
            existing_keys = list(self._voxels)
            existing_points = np.stack([self._voxels[key].point for key in existing_keys], axis=0)
            clear_mask = np.zeros(len(existing_keys), dtype=bool)
            for observation in free_space_observations:
                clear_mask |= points_observed_as_free(
                    existing_points,
                    observation["depth"],
                    observation["intrinsic"],
                    observation["position"],
                    observation["rotation"],
                    margin_m=self.free_space_margin_m,
                )
            for key, should_clear in zip(existing_keys, clear_mask):
                if should_clear:
                    del self._voxels[key]
                    cleared += 1

        observed_voxels = 0
        if points.size:
            keys = self._keys(points)
            _, unique_indices = np.unique(keys, axis=0, return_index=True)
            for index in unique_indices:
                key_array = keys[index]
                key = tuple(int(value) for value in key_array)
                point = points[index].copy()
                color = colors[index].copy()
                previous = self._voxels.get(key)
                if previous is None:
                    evidence = _VoxelEvidence(point, color, 1, frame_index)
                else:
                    consecutive = (
                        frame_index - previous.last_seen_frame <= self.max_confirmation_gap_frames
                    )
                    count = previous.confirmations + 1 if consecutive else 1
                    # Keep the voxel representative stable while allowing slow
                    # correction of estimated-pose/depth noise.
                    alpha = 0.35
                    evidence = _VoxelEvidence(
                        point=(1.0 - alpha) * previous.point + alpha * point,
                        color=(1.0 - alpha) * previous.color + alpha * color,
                        confirmations=count,
                        last_seen_frame=frame_index,
                    )
                self._voxels[key] = evidence
                observed_voxels += 1

        expired = 0
        for key, evidence in list(self._voxels.items()):
            age = frame_index - evidence.last_seen_frame
            age_limit = (
                self.max_age_frames
                if evidence.confirmations >= self.min_confirmations
                else self.max_confirmation_gap_frames
            )
            if age > age_limit:
                del self._voxels[key]
                expired += 1

        evicted = 0
        if len(self._voxels) > self.max_voxels:
            ordered = sorted(
                self._voxels,
                key=lambda key: (
                    self._voxels[key].last_seen_frame,
                    self._voxels[key].confirmations,
                ),
            )
            for key in ordered[: len(self._voxels) - self.max_voxels]:
                del self._voxels[key]
                evicted += 1

        confirmed = [
            evidence
            for evidence in self._voxels.values()
            if evidence.confirmations >= self.min_confirmations
        ]
        if confirmed:
            confirmed_points = np.stack([evidence.point for evidence in confirmed], axis=0).astype(
                np.float32
            )
            confirmed_colors = np.stack([evidence.color for evidence in confirmed], axis=0).astype(
                np.float32
            )
        else:
            confirmed_points = np.empty((0, 3), dtype=np.float32)
            confirmed_colors = np.empty((0, 3), dtype=np.float32)

        audit = self.summary()
        audit.update(
            {
                "frame_index": frame_index,
                "current_obstacle_points": int(points.shape[0]),
                "observed_voxels": int(observed_voxels),
                "cleared_free_space_voxels": int(cleared),
                "expired_voxels": int(expired),
                "evicted_voxels": int(evicted),
            }
        )
        self._last_audit = audit
        return confirmed_points, confirmed_colors, dict(audit)

    def summary(self) -> Dict[str, object]:
        confirmed_count = sum(
            evidence.confirmations >= self.min_confirmations for evidence in self._voxels.values()
        )
        return {
            "enabled": True,
            "voxel_size_m": self.voxel_size_m,
            "min_confirmations": self.min_confirmations,
            "max_age_frames": self.max_age_frames,
            "free_space_margin_m": self.free_space_margin_m,
            "voxel_count": int(len(self._voxels)),
            "confirmed_voxel_count": int(confirmed_count),
        }

    def last_audit(self) -> Dict[str, object]:
        return dict(self._last_audit)
