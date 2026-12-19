from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np


@dataclass(frozen=True)
class SlamPose:
    """Camera pose in a local Habitat-compatible metric frame."""

    position: np.ndarray
    rotation_matrix: np.ndarray
    tracked: bool
    frame_index: int
    diagnostics: Dict[str, Any]
