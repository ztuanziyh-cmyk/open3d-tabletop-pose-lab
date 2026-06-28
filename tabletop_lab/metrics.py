from __future__ import annotations

import math

import numpy as np


def translation_error_m(estimated: np.ndarray, ground_truth: np.ndarray) -> float:
    return float(np.linalg.norm(estimated[:3, 3] - ground_truth[:3, 3]))


def rotation_error_deg(estimated: np.ndarray, ground_truth: np.ndarray) -> float:
    relative_rotation = estimated[:3, :3] @ ground_truth[:3, :3].T
    trace_value = np.trace(relative_rotation)
    cos_angle = (trace_value - 1.0) / 2.0
    cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
    return float(math.degrees(math.acos(cos_angle)))


def pose_errors(estimated: np.ndarray, ground_truth: np.ndarray) -> dict[str, float]:
    return {
        "translation_error_m": translation_error_m(estimated, ground_truth),
        "rotation_error_deg": rotation_error_deg(estimated, ground_truth),
    }
