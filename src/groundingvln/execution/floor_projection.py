"""Bounded local ground-plane intersection from calibrated camera geometry."""

from typing import Optional

import numpy as np


def bounded_floor_intersection(
    origin,
    optical_ray,
    estimated_depth_m: float,
    floor_z: float,
    *,
    max_depth_m: float = 5.0,
    plane_tolerance_m: float = 0.20,
    max_relative_correction: float = 0.25,
) -> Optional[np.ndarray]:
    """Correct only an existing floor-like depth hit, retaining its pixel ray.

    ``optical_ray`` is world displacement per metre of optical-axis depth.
    The plane and camera origin must share the estimated mapper frame.
    Unsupported rays return None so the caller retains its original hit.
    """
    origin = np.asarray(origin, dtype=np.float64).reshape(-1)
    ray = np.asarray(optical_ray, dtype=np.float64).reshape(-1)
    if origin.size != 3 or ray.size != 3:
        return None
    values = np.r_[origin, ray, estimated_depth_m, floor_z, max_depth_m]
    if not np.isfinite(values).all() or estimated_depth_m < 0.05 or max_depth_m <= 0.05:
        return None
    if ray[2] >= -1e-6:
        return None
    height = float(origin[2] - floor_z)
    if not 0.2 <= height <= 2.5:
        return None
    hit = origin + float(estimated_depth_m) * ray
    if abs(float(hit[2]) - floor_z) > plane_tolerance_m:
        return None
    corrected_depth = float((floor_z - origin[2]) / ray[2])
    if not 0.05 <= corrected_depth <= max_depth_m:
        return None
    if abs(corrected_depth / float(estimated_depth_m) - 1.0) > max_relative_correction:
        return None
    result = origin + corrected_depth * ray
    result[2] = floor_z
    return result.astype(np.float32)
