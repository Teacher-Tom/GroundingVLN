"""RTAB-Map RGB-D odometry backed by simulator/physical metric depth.

Only aligned RGB and depth are consumed from the source observation.  The
source ``agent_state`` is deliberately ignored and replaced with RTAB-Map's
local 6DoF odometry pose.  The graph-corrected RTAB-Map map frame is not used:
the existing navigation mapper cannot retroactively deform fused point clouds.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import cv2
import numpy as np

from .rtabmap_client import RtabmapRgbdRpcClient
from .runtime import _estimated_agent_state, _yaw_matrix_habitat
from .slam import SlamPose

RTABMAP_RGBD_GEOMETRY_VERSION = 1

# RTAB-Map's conventional robot frame is x-forward, y-left, z-up.  Habitat's
# local agent frame is x-right, y-up, z-backward.
_HABITAT_FROM_RTAB = np.asarray(
    [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]],
    dtype=np.float64,
)


def rtab_pose_to_habitat(
    position: np.ndarray,
    rotation_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert an RTAB-Map base pose into the local Habitat agent frame."""

    rotation = np.asarray(rotation_matrix, dtype=np.float64).reshape(3, 3)
    position_array = np.asarray(position, dtype=np.float64).reshape(3)
    habitat_position = _HABITAT_FROM_RTAB @ position_array
    habitat_rotation = _HABITAT_FROM_RTAB @ rotation @ _HABITAT_FROM_RTAB.T
    return habitat_position.astype(np.float32), habitat_rotation


class RtabmapRgbdGeometryBackend:
    """Use true registered depth and RTAB-Map F2M odometry for navigation."""

    supports_control_motion_hint = True

    def __init__(
        self,
        intrinsic: np.ndarray,
        *,
        endpoint: str = "127.0.0.1:18993",
        timeout_s: float = 10.0,
        jpeg_quality: int = 95,
        camera_height_m: float = 1.2,
        sensor_pitch_deg: float = 0.0,
        min_depth_m: float = 0.05,
        max_depth_m: float = 10.0,
        max_tracking_failures: int = 3,
        upright_base_pose: bool = False,
        weak_corners_after_tracking_loss: bool = False,
        relax_pnp_after_tracking_loss: bool = False,
        correct_tracked_turn_yaw: bool = False,
        reuse_identical_forward_rgbd: bool = False,
        final_waypoint_tolerance_m: float | None = None,
        parameters: Mapping[str, Any] | None = None,
        rpc_client: RtabmapRgbdRpcClient | None = None,
    ) -> None:
        self.intrinsic = np.asarray(intrinsic, dtype=np.float64).reshape(3, 3).copy()
        self.camera_height_m = float(camera_height_m)
        self.sensor_pitch_deg = float(sensor_pitch_deg)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.max_tracking_failures = max(1, int(max_tracking_failures))
        self.upright_base_pose = bool(upright_base_pose)
        self.weak_corners_after_tracking_loss = bool(weak_corners_after_tracking_loss)
        self.relax_pnp_after_tracking_loss = bool(relax_pnp_after_tracking_loss)
        self.correct_tracked_turn_yaw = bool(correct_tracked_turn_yaw)
        self.reuse_identical_forward_rgbd = bool(reuse_identical_forward_rgbd)
        self._last_rgbd = None
        self._identical_forward_rgbd_reuses = 0
        self.final_waypoint_tolerance_m = (
            None if final_waypoint_tolerance_m is None else float(final_waypoint_tolerance_m)
        )
        if (
            self.final_waypoint_tolerance_m is not None
            and not 0.0 < self.final_waypoint_tolerance_m < np.inf
        ):
            raise ValueError("RTAB-Map RGB-D final waypoint tolerance must be positive and finite")
        if not np.isfinite(self.camera_height_m) or self.camera_height_m <= 0.0:
            raise ValueError("RTAB-Map RGB-D requires a positive camera height")
        if not 0.0 < self.min_depth_m < self.max_depth_m:
            raise ValueError("RTAB-Map RGB-D depth range is invalid")
        self.rpc = rpc_client or RtabmapRgbdRpcClient(
            endpoint=endpoint,
            timeout_s=timeout_s,
            jpeg_quality=jpeg_quality,
        )
        self.parameters = {
            "Odom/Strategy": "0",
            "Reg/Strategy": "0",
            "Reg/Force3DoF": "false",
            "Odom/GuessMotion": "false",
            "Odom/ResetCountdown": "0",
            "Odom/ImageDecimation": "1",
            "OdomF2M/MaxSize": "2000",
            "Vis/EstimationType": "1",
            "Vis/MinInliers": "20",
            "Vis/MaxFeatures": "1500",
            "Vis/MinDepth": str(self.min_depth_m),
            "Vis/MaxDepth": str(self.max_depth_m),
            "Rtabmap/ImagesAlreadyRectified": "true",
        }
        self.parameters.update(
            {str(key): str(value) for key, value in dict(parameters or {}).items()}
        )
        self.parameters.update(
            {
                "Odom/Strategy": "0",
                "Reg/Force3DoF": "false",
                "Odom/GuessMotion": "false",
                "Odom/ResetCountdown": "0",
                "Rtabmap/ImagesAlreadyRectified": "true",
            }
        )

        pitch = np.deg2rad(self.sensor_pitch_deg)
        self.sensor_rotation_agent_from_camera = np.asarray(
            [
                [1.0, 0.0, 0.0],
                [0.0, np.cos(pitch), -np.sin(pitch)],
                [0.0, np.sin(pitch), np.cos(pitch)],
            ],
            dtype=np.float64,
        )
        self.sensor_offset_agent = np.asarray([0.0, self.camera_height_m, 0.0], dtype=np.float32)
        self._initialized = False
        self._frame_index = -1
        self._pose: SlamPose | None = None
        self._frame_count = 0
        self._tracking_failure_count = 0
        self._auxiliary_depth_count = 0
        self._last_frame_diagnostics: dict[str, Any] = {}
        self._recent_frames = []
        self._origin_position = np.zeros(3, dtype=np.float64)
        self._origin_rotation = np.eye(3, dtype=np.float64)
        self._last_tracked_pose: SlamPose | None = None
        self._tracking_restart_count = 0
        self._tracking_recovery_events: list[dict[str, Any]] = []
        self._untracked_turn_rad = 0.0
        self._untracked_translation_unknown = False
        self._tracked_turn_yaw_updates = 0
        self._tracked_turn_yaw_abs_rad = 0.0

    @staticmethod
    def _rgb_from_observation(observation: dict[str, Any]) -> np.ndarray:
        if not isinstance(observation, dict) or "color_sensor" not in observation:
            raise ValueError("RTAB-Map RGB-D requires color_sensor")
        rgb = np.asarray(observation["color_sensor"])
        if rgb.ndim != 3 or rgb.shape[2] < 3:
            raise ValueError(f"Invalid color_sensor shape: {rgb.shape}")
        return rgb[:, :, :3]

    @staticmethod
    def _raw_depth(observation: dict[str, Any]) -> np.ndarray:
        if not isinstance(observation, dict) or "depth_sensor" not in observation:
            raise ValueError("RTAB-Map RGB-D requires aligned depth_sensor")
        depth = np.asarray(observation["depth_sensor"], dtype=np.float32)
        if depth.ndim == 3 and depth.shape[2] == 1:
            depth = depth[:, :, 0]
        if depth.ndim != 2:
            raise ValueError(f"Invalid depth_sensor shape: {depth.shape}")
        return depth

    def _depth_for_slam(self, depth_m: np.ndarray) -> np.ndarray:
        depth = np.asarray(depth_m, dtype=np.float32).copy()
        valid = np.isfinite(depth) & (depth >= self.min_depth_m) & (depth <= self.max_depth_m)
        depth[~valid] = 0.0
        return depth

    def _intrinsic_for_shape(self, shape: tuple[int, int]) -> np.ndarray:
        height, width = (int(value) for value in shape)
        base_width = max(1.0, 2.0 * float(self.intrinsic[0, 2]))
        base_height = max(1.0, 2.0 * float(self.intrinsic[1, 2]))
        scaled = self.intrinsic.copy()
        scaled[0, :] *= float(width) / base_width
        scaled[1, :] *= float(height) / base_height
        scaled[2, :] = [0.0, 0.0, 1.0]
        return scaled

    def _pose_from_response(self, response: dict[str, Any]) -> SlamPose:
        payload = response.get("pose")
        if not isinstance(payload, dict):
            raise TypeError("RTAB-Map response did not include an odometry pose")
        coordinate_frame = str(response.get("coordinate_frame", "rtab_base_x_forward_y_left_z_up"))
        if coordinate_frame != "rtab_base_x_forward_y_left_z_up":
            raise RuntimeError(f"Unsupported RTAB-Map coordinate frame: {coordinate_frame}")
        position, rotation = rtab_pose_to_habitat(
            np.asarray(payload["position"], dtype=np.float64),
            np.asarray(payload["rotation_matrix"], dtype=np.float64),
        )
        position = self._origin_position + self._origin_rotation @ position
        rotation = self._origin_rotation @ rotation
        tracked = bool(response.get("tracked", False))
        diagnostics = dict(response.get("diagnostics") or {})
        diagnostics.update(
            {
                "status": "tracked" if tracked else "tracking_lost",
                "provider": "rtabmap_rgbd",
            }
        )
        return SlamPose(
            position=position,
            rotation_matrix=rotation,
            tracked=tracked,
            frame_index=int(payload.get("frame_index", self._frame_index)),
            diagnostics=diagnostics,
        )

    def adapt_observation(
        self,
        observation: dict[str, Any],
        *,
        initialize: bool = False,
        commanded_translation_m: float | None = None,
        commanded_turn_rad: float = 0.0,
    ) -> dict[str, Any]:
        rgb = self._rgb_from_observation(observation)
        true_depth = self._raw_depth(observation)
        if true_depth.shape != rgb.shape[:2]:
            raise RuntimeError(
                f"RTAB-Map RGB/depth dimensions differ: {rgb.shape[:2]} vs {true_depth.shape}"
            )
        if initialize and self._initialized:
            raise RuntimeError("RTAB-Map RGB-D backend was initialized twice")
        if not initialize and not self._initialized:
            raise RuntimeError("RTAB-Map RGB-D backend must be initialized first")

        previous_pose = self._last_tracked_pose
        previous_frame_tracked = self.current_frame_tracked
        if (
            self.reuse_identical_forward_rgbd
            and not initialize
            and self._last_rgbd is not None
            and self._frame_count > 1
            and previous_pose is not None
            and previous_frame_tracked
            and not self.low_tracking_margin
            and commanded_translation_m is not None
            and commanded_translation_m > 1e-6
            and abs(commanded_turn_rad) <= 1e-6
            and np.array_equal(rgb, self._last_rgbd[0])
            and np.array_equal(true_depth, self._last_rgbd[1])
        ):
            self._identical_forward_rgbd_reuses += 1
            adapted = self._adapted_rgbd_observation(observation, true_depth, previous_pose)
            adapted["estimated_geometry"]["reused_identical_rgbd"] = True
            return adapted
        pose = self._process_frame(rgb, true_depth, reset=initialize)
        if (
            self.correct_tracked_turn_yaw
            and not initialize
            and previous_pose is not None
            and previous_frame_tracked
            and pose.tracked
            and commanded_translation_m is not None
            and abs(commanded_translation_m) <= 1e-6
            and np.isfinite(commanded_turn_rad)
            and abs(commanded_turn_rad) > 1e-6
        ):
            pose = self._correct_tracked_turn(pose, previous_pose, commanded_turn_rad)
        if (
            not initialize
            and previous_pose is not None
            and previous_frame_tracked
            and pose.tracked
            and commanded_translation_m is not None
            and abs(commanded_turn_rad) < 1e-6
            and abs(commanded_translation_m) > 1e-6
            and int(pose.diagnostics.get("inliers", 0)) < 120
        ):
            estimated_step = float(
                np.linalg.norm(np.asarray(pose.position) - np.asarray(previous_pose.position))
            )
            step_limit = max(0.03, 1.5 * abs(commanded_translation_m) + 0.01)
            if estimated_step > step_limit:
                diagnostics = dict(pose.diagnostics)
                diagnostics.update(
                    {
                        "status": "motion_outlier",
                        "estimated_step_m": estimated_step,
                        "commanded_step_m": abs(commanded_translation_m),
                        "step_limit_m": step_limit,
                    }
                )
                pose = SlamPose(
                    position=previous_pose.position.copy(),
                    rotation_matrix=previous_pose.rotation_matrix.copy(),
                    tracked=False,
                    frame_index=pose.frame_index,
                    diagnostics=diagnostics,
                )
                self._pose = pose
                self._last_tracked_pose = previous_pose
                self._last_frame_diagnostics = diagnostics
                self._tracking_failure_count = self.max_tracking_failures
                self._recent_frames[-1]["tracked"] = False
                self._recent_frames[-1]["rtabmap"] = dict(diagnostics)
        recovery = None
        if not pose.tracked:
            self._untracked_turn_rad += float(commanded_turn_rad)
            self._untracked_translation_unknown |= (
                commanded_translation_m is None
                or not np.isfinite(commanded_translation_m)
                or abs(commanded_translation_m) > 1e-6
            )
            recovery = {
                "frame_index": int(pose.frame_index),
                "reason": str(pose.diagnostics.get("status", "tracking_lost")),
                "failure_diagnostics": dict(pose.diagnostics),
                "reset": False,
                "stationary_retries": 0,
            }
            # Retry the same physical observation. The controller must not
            # continue moving while waiting for the failure threshold.
            while not pose.tracked and self._tracking_failure_count < self.max_tracking_failures:
                pose = self._process_frame(rgb, true_depth)
                recovery["stationary_retries"] += 1
            if not pose.tracked:
                anchor = self._last_tracked_pose
                if anchor is not None:
                    self._origin_position = anchor.position.copy()
                    # A turn segment has already been executed in Habitat.
                    # Carry only that known control increment across a visual
                    # tracking gap; no simulator pose is read here.
                    self._origin_rotation = anchor.rotation_matrix @ _yaw_matrix_habitat(
                        self._untracked_turn_rad
                    )
                self._tracking_restart_count += 1
                self._tracking_failure_count = 0
                recovery.update(
                    {
                        "reset": True,
                        "restart_index": self._tracking_restart_count,
                        "anchor_position": self._origin_position.tolist(),
                        "anchor_rotation": self._origin_rotation.tolist(),
                        # The turn command preserves approximate orientation;
                        # actual translation and turn slippage remain unknown.
                        # The old map cannot be fused across this reset.
                        "anchor_source": "last_tracked_estimate_plus_turn_command",
                        "commanded_turn_prior_rad": float(self._untracked_turn_rad),
                        "lost_motion_unknown": True,
                    }
                )
                corner_update = self._relax_corners_for_sparse_restart(pose.diagnostics)
                if corner_update is not None:
                    recovery["weak_corner_restart"] = corner_update
                pnp_update = self._relax_pnp_for_restart(pose.diagnostics)
                if pnp_update is not None:
                    recovery["pnp_reprojection_backoff"] = pnp_update
                pose = self._process_frame(rgb, true_depth, reset=True)
                if (
                    anchor is not None
                    and pose.tracked
                    and not self._untracked_translation_unknown
                    and np.linalg.norm(pose.position - self._origin_position) <= 0.02
                ):
                    rotation_delta = self._origin_rotation.T @ pose.rotation_matrix
                    cos_delta = float(np.clip((np.trace(rotation_delta) - 1.0) / 2.0, -1.0, 1.0))
                    if cos_delta >= np.cos(np.deg2rad(2.0)):
                        recovery["known_in_place_restart"] = True
            if pose.tracked:
                self._untracked_turn_rad = 0.0
                self._untracked_translation_unknown = False
            recovery["tracked"] = bool(pose.tracked)
            recovery["status"] = (
                "restarted"
                if recovery["reset"] and pose.tracked
                else "reacquired"
                if pose.tracked
                else "awaiting_features"
            )
            self._tracking_recovery_events.append(recovery)
        else:
            self._untracked_turn_rad = 0.0
            self._untracked_translation_unknown = False

        if self.reuse_identical_forward_rgbd:
            self._last_rgbd = (rgb.copy(), true_depth.copy())
        return self._adapted_rgbd_observation(observation, true_depth, pose, recovery)

    def _adapted_rgbd_observation(
        self,
        observation: dict[str, Any],
        true_depth: np.ndarray,
        pose: SlamPose,
        recovery: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        adapted = dict(observation)
        adapted["depth_sensor"] = true_depth.copy()
        adapted["agent_state"] = self._navigation_agent_state(pose)
        adapted["estimated_geometry"] = {
            "version": RTABMAP_RGBD_GEOMETRY_VERSION,
            "tracked": bool(pose.tracked),
            "frame_index": int(pose.frame_index),
            "depth_backend": "simulator_ground_truth",
            "pose_backend": "rtabmap_f2m_odometry",
        }
        if recovery is not None:
            adapted["estimated_geometry"]["tracking_recovery"] = recovery
        return adapted

    def _correct_tracked_turn(
        self,
        pose: SlamPose,
        previous_pose: SlamPose,
        commanded_turn_rad: float,
    ) -> SlamPose:
        current_rotation = pose.rotation_matrix
        previous_rotation = previous_pose.rotation_matrix
        current_yaw = np.arctan2(current_rotation[0, 2], current_rotation[2, 2])
        previous_yaw = np.arctan2(previous_rotation[0, 2], previous_rotation[2, 2])
        error = commanded_turn_rad - (current_yaw - previous_yaw)
        wrapped_error = np.arctan2(np.sin(error), np.cos(error))
        limit = np.deg2rad(1.0)
        correction = float(np.clip(0.5 * wrapped_error, -limit, limit))
        rotation = _yaw_matrix_habitat(correction)
        # Rotate the odometry origin about the current estimated position.
        # This keeps the current point fixed and rotates future displacements.
        self._origin_position = pose.position + rotation @ (self._origin_position - pose.position)
        self._origin_rotation = rotation @ self._origin_rotation
        pose = replace(pose, rotation_matrix=rotation @ current_rotation)
        self._pose = self._last_tracked_pose = pose
        self._tracked_turn_yaw_updates += 1
        self._tracked_turn_yaw_abs_rad += abs(correction)
        return pose

    def _relax_corners_for_sparse_restart(
        self, diagnostics: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        """Add weaker corners only when a feature-starved session is already restarting."""
        if (
            not self.weak_corners_after_tracking_loss
            or diagnostics.get("status") != "tracking_lost"
        ):
            return None
        features = diagnostics.get("features")
        minimum = int(self.parameters["Vis/MinInliers"])
        if not isinstance(features, int) or not 0 <= features < 4 * minimum:
            return None
        previous = float(self.parameters.get("GFTT/QualityLevel", "0.001"))
        if previous <= 0.0002:
            return None
        self.parameters["GFTT/QualityLevel"] = "0.0002"
        return {
            "feature_count": features,
            "previous_quality_level": previous,
            "quality_level": 0.0002,
        }

    def _relax_pnp_for_restart(self, diagnostics: Mapping[str, Any]) -> dict[str, float] | None:
        """Restore the usual 2 px PnP tolerance during a tracking-loss restart."""
        if (
            not self.relax_pnp_after_tracking_loss
            or diagnostics.get("status") != "tracking_lost"
            or self.parameters.get("Vis/EstimationType") != "1"
        ):
            return None
        try:
            previous = float(self.parameters.get("Vis/PnPReprojError", "2.0"))
        except ValueError:
            return None
        if not 0.0 < previous < 2.0:
            return None
        self.parameters["Vis/PnPReprojError"] = "2.0"
        return {"previous_threshold_px": previous, "threshold_px": 2.0}

    def _process_frame(
        self,
        rgb: np.ndarray,
        true_depth: np.ndarray,
        *,
        reset: bool = False,
    ) -> SlamPose:
        self._frame_index += 1
        response = self.rpc.frame(
            rgb,
            self._depth_for_slam(true_depth),
            self._intrinsic_for_shape(rgb.shape[:2]),
            self._frame_index,
            reset=reset,
            timestamp_s=time.monotonic(),
            camera_height_m=self.camera_height_m,
            sensor_pitch_deg=self.sensor_pitch_deg,
            parameters=self.parameters,
        )
        pose = self._pose_from_response(response)
        self._pose = pose
        self._initialized = True
        self._frame_count += 1
        self._last_frame_diagnostics = dict(pose.diagnostics)
        if pose.tracked:
            self._tracking_failure_count = 0
            self._last_tracked_pose = pose
        else:
            self._tracking_failure_count += 1

        finite = np.isfinite(true_depth) & (true_depth > 0.0)
        self._recent_frames.append(
            {
                "frame_index": int(pose.frame_index),
                "tracked": bool(pose.tracked),
                "valid_depth_fraction": float(np.count_nonzero(finite) / max(1, finite.size)),
                "median_depth_m": (
                    float(np.median(true_depth[finite])) if np.any(finite) else None
                ),
                "rtabmap": dict(pose.diagnostics),
            }
        )
        self._recent_frames = self._recent_frames[-32:]

        return pose

    def adapt_auxiliary_view(
        self,
        view_name: str,
        observation: dict[str, Any],
        rgb: np.ndarray,
        intrinsic: np.ndarray,
        *,
        yaw_offset_rad: float | None = None,
    ) -> dict[str, Any]:
        """Use a side sensor's true depth without advancing SLAM time."""

        del intrinsic
        depth = self._raw_depth(observation)
        target_height, target_width = np.asarray(rgb).shape[:2]
        if depth.shape != (target_height, target_width):
            depth = cv2.resize(
                depth,
                (int(target_width), int(target_height)),
                interpolation=cv2.INTER_NEAREST,
            )
        self._auxiliary_depth_count += 1
        return {
            "depth_sensor": np.asarray(depth, dtype=np.float32).copy(),
            "agent_state": self.state_for_view(
                view_name,
                yaw_offset_rad=yaw_offset_rad,
            ),
        }

    def state_for_view(
        self,
        view_name: str,
        yaw_offset_rad: float | None = None,
    ) -> Any:
        if self._pose is None:
            raise RuntimeError("RTAB-Map RGB-D pose is unavailable")
        offsets = {"front": 0.0, "left": np.pi / 2.0, "right": -np.pi / 2.0}
        if view_name not in offsets:
            raise ValueError(f"Unsupported RTAB-Map view {view_name!r}")
        yaw_offset = offsets[view_name] if yaw_offset_rad is None else float(yaw_offset_rad)
        return self._navigation_agent_state(self._pose, yaw_offset)

    def _navigation_agent_state(self, pose: SlamPose, yaw_offset_rad: float = 0.0) -> Any:
        rotation = pose.rotation_matrix
        if self.upright_base_pose:
            # The mobile base is upright and the camera tilt is a calibrated
            # extrinsic. Its pitch is applied below after retaining visual yaw.
            yaw = np.arctan2(rotation[0, 2], rotation[2, 2])
            rotation = _yaw_matrix_habitat(float(yaw))
        if yaw_offset_rad:
            rotation = rotation @ _yaw_matrix_habitat(yaw_offset_rad)
        return _estimated_agent_state(
            pose.position,
            rotation,
            sensor_rotation_matrix=(rotation @ self.sensor_rotation_agent_from_camera),
            sensor_offset=self.sensor_offset_agent,
        )

    @property
    def current_frame_tracked(self) -> bool:
        return bool(self._pose is not None and self._pose.tracked)

    @property
    def low_tracking_margin(self) -> bool:
        """Flag sparse depth, weak visual matches, or temporary tracking loss."""
        if self._recent_frames:
            valid_depth = self._recent_frames[-1]["valid_depth_fraction"]
            if valid_depth < 0.45:
                return True
        if self._frame_count <= 1:
            return False
        if not self.current_frame_tracked:
            return True
        minimum = int(self.parameters["Vis/MinInliers"])
        inliers = int(self._last_frame_diagnostics.get("inliers", 0))
        return inliers < 4 * minimum

    def summary(self) -> dict[str, Any]:
        summary = {
            "estimated_geometry_version": RTABMAP_RGBD_GEOMETRY_VERSION,
            "enabled": True,
            "provider": "rtabmap_rgbd",
            "pose_source": "rtabmap_f2m_odometry",
            "final_waypoint_tolerance_m": self.final_waypoint_tolerance_m,
            "upright_base_pose": self.upright_base_pose,
            "weak_corners_after_tracking_loss": self.weak_corners_after_tracking_loss,
            "relax_pnp_after_tracking_loss": self.relax_pnp_after_tracking_loss,
            "correct_tracked_turn_yaw": self.correct_tracked_turn_yaw,
            "tracked_turn_yaw_updates": self._tracked_turn_yaw_updates,
            "tracked_turn_yaw_total_abs_deg": float(np.degrees(self._tracked_turn_yaw_abs_rad)),
            "depth_source": "simulator_ground_truth",
            "simulator_pose_consumed": False,
            "simulator_depth_consumed": True,
            "graph_pose_consumed": False,
            "turn_recovery_prior": "executed_control_increment",
            "frame_count": int(self._frame_count),
            "tracking_failure_count": int(self._tracking_failure_count),
            "max_tracking_failures": int(self.max_tracking_failures),
            "tracking_restart_count": int(self._tracking_restart_count),
            "tracking_recovery_events": list(self._tracking_recovery_events),
            "auxiliary_depth_count": int(self._auxiliary_depth_count),
            "camera_height_m": float(self.camera_height_m),
            "sensor_pitch_deg": float(self.sensor_pitch_deg),
            "endpoint": str(self.rpc.endpoint),
            "parameters": dict(self.parameters),
            "last_frame": dict(self._last_frame_diagnostics),
            "recent_frames": list(self._recent_frames),
        }
        if self.reuse_identical_forward_rgbd:
            summary["identical_forward_rgbd_reuses"] = self._identical_forward_rgbd_reuses
        return summary

    def close(self) -> None:
        self.rpc.close()
