from __future__ import annotations

import configparser
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

import numpy as np

ESTIMATED_GEOMETRY_VERSION = 1


def _load_rtabmap_parameters(path_value: Any) -> Dict[str, str]:
    """Read an optional JSON or RTAB-Map-style INI parameter override."""

    text = str(path_value or "").strip()
    if not text:
        return {}
    path = Path(text).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"RTAB-Map parameter file does not exist: {path}")
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("RTAB-Map JSON parameter file must contain an object")
        return {str(key): str(value) for key, value in payload.items()}

    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str
    parser.read(path, encoding="utf-8")
    parameters: Dict[str, str] = {}
    for section in parser.sections():
        for key, value in parser.items(section):
            if "/" in key:
                parameters[str(key)] = str(value)
    if not parameters:
        raise ValueError("RTAB-Map INI parameter file contained no slash-delimited keys")
    return parameters


def _quaternion_from_matrix(rotation_matrix: np.ndarray) -> Any:
    try:
        import quaternion
    except Exception as exc:  # pragma: no cover - Habitat dependency
        raise RuntimeError(
            "Estimated geometry requires numpy-quaternion in the Habitat environment"
        ) from exc
    return quaternion.from_rotation_matrix(
        np.asarray(rotation_matrix, dtype=np.float64),
        nonorthogonal=False,
    )


def _yaw_matrix_habitat(yaw_rad: float) -> np.ndarray:
    cosine, sine = np.cos(float(yaw_rad)), np.sin(float(yaw_rad))
    return np.asarray(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
        dtype=np.float64,
    )


def _estimated_agent_state(
    position: np.ndarray,
    rotation_matrix: np.ndarray,
    *,
    sensor_rotation_matrix: Optional[np.ndarray] = None,
    sensor_offset: Optional[np.ndarray] = None,
) -> Any:
    position = np.asarray(position, dtype=np.float32).reshape(3).copy()
    rotation = _quaternion_from_matrix(rotation_matrix)
    sensor_rotation_matrix = np.asarray(
        rotation_matrix if sensor_rotation_matrix is None else sensor_rotation_matrix,
        dtype=np.float64,
    ).reshape(3, 3)
    sensor_rotation = _quaternion_from_matrix(sensor_rotation_matrix)
    offset = (
        np.zeros(3, dtype=np.float32)
        if sensor_offset is None
        else np.asarray(
            sensor_offset,
            dtype=np.float32,
        ).reshape(3)
    )
    sensor_position = position + np.asarray(rotation_matrix, dtype=np.float64) @ offset
    sensor_state = SimpleNamespace(
        position=np.asarray(sensor_position, dtype=np.float32),
        rotation=sensor_rotation,
    )
    return SimpleNamespace(
        position=position,
        rotation=rotation,
        sensor_states={"color_sensor": sensor_state, "depth_sensor": sensor_state},
    )


def create_estimated_geometry_backend(config: Dict[str, Any], intrinsic: np.ndarray):
    """Build an online RGB-D odometry session from the selected camera profile."""
    from .rtabmap_rgbd import RtabmapRgbdGeometryBackend

    sensor_config = config.get("sensor_cfg") or {}
    reg_strategy = str(config.get("qwen35_rtabmap_reg_strategy", "visual")).strip().lower()
    reg_values = {"visual": "0", "icp": "1", "visual_icp": "2"}
    if reg_strategy not in reg_values:
        raise ValueError("qwen35_rtabmap_reg_strategy must be visual, icp or visual_icp")
    parameters = {
        "Reg/Strategy": reg_values[reg_strategy],
        "Odom/ImageDecimation": str(int(config.get("qwen35_rtabmap_image_decimation", 1))),
        "Vis/MinInliers": str(int(config.get("qwen35_rtabmap_min_inliers", 20))),
        "Vis/MaxFeatures": str(int(config.get("qwen35_rtabmap_max_features", 1500))),
        "OdomF2M/MaxSize": str(int(config.get("qwen35_rtabmap_max_local_map_size", 2000))),
    }
    parameters.update(_load_rtabmap_parameters(config.get("qwen35_rtabmap_parameter_file")))
    final_waypoint_tolerance = os.environ.get(
        "GROUNDINGVLN_RTABMAP_FINAL_WAYPOINT_TOL_M", ""
    ).strip()
    return RtabmapRgbdGeometryBackend(
        intrinsic,
        endpoint=str(config.get("qwen35_rtabmap_endpoint", "127.0.0.1:18993")),
        timeout_s=float(config.get("qwen35_rtabmap_timeout_s", 10.0)),
        jpeg_quality=int(config.get("qwen35_rtabmap_jpeg_quality", 95)),
        camera_height_m=float(sensor_config.get("height", 1.2)),
        sensor_pitch_deg=float(sensor_config.get("pitch", 0.0)),
        min_depth_m=float(config.get("qwen35_depth_min_m", 0.05)),
        max_depth_m=float(config.get("qwen35_depth_max_m", 5.0)),
        max_tracking_failures=int(config.get("qwen35_slam_max_tracking_failures", 3)),
        upright_base_pose=os.environ.get("GROUNDINGVLN_RTABMAP_UPRIGHT_BASE_POSE") == "1",
        weak_corners_after_tracking_loss=os.environ.get(
            "GROUNDINGVLN_RTABMAP_WEAK_CORNERS_AFTER_LOSS"
        )
        == "1",
        relax_pnp_after_tracking_loss=os.environ.get("GROUNDINGVLN_RTABMAP_RELAX_PNP_AFTER_LOSS")
        == "1",
        correct_tracked_turn_yaw=os.environ.get("GROUNDINGVLN_RTABMAP_CORRECT_TRACKED_TURN_YAW")
        == "1",
        reuse_identical_forward_rgbd=os.environ.get(
            "GROUNDINGVLN_RTABMAP_REUSE_IDENTICAL_FORWARD_RGBD"
        )
        == "1",
        final_waypoint_tolerance_m=float(final_waypoint_tolerance)
        if final_waypoint_tolerance
        else None,
        parameters=parameters,
    )
