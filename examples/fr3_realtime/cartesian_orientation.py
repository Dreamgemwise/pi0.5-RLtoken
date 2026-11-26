"""Quaternion normalization and geometric policy-output checks, without IO.

Angles are physical SO(3) distances, invariant to q/-q and raw quaternion scale.
These are output-quality checks; continuous OTG still owns motion constraints.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

QUATERNION_NORM_EPS = 1e-8


def normalize_quaternions(values):
    q = np.asarray(values, dtype=np.float64)
    if q.shape[-1:] != (4,) or not np.isfinite(q).all():
        raise ValueError("Expected finite quaternion xyzw values")
    # Scale first so even a finite 1e200 vector does not overflow its norm.
    scale = np.max(np.abs(q), axis=-1)
    safe_scale = np.where(scale > 0, scale, 1.)
    scaled = q / safe_scale[..., None]
    length = np.linalg.norm(scaled, axis=-1)
    safe_length = np.where(length > 0, length, 1.)
    if np.any((scale == 0) | (scale <= QUATERNION_NORM_EPS / safe_length)):
        raise ValueError(f"Near-zero quaternion norm (must exceed {QUATERNION_NORM_EPS:g})")
    unit = scaled / safe_length[..., None]
    with np.errstate(over="ignore"):
        norms = scale * length
    return unit, norms


def quaternion_angles_deg(first, second):
    a, _ = normalize_quaternions(first)
    b, _ = normalize_quaternions(second)
    dot = np.clip(np.abs(np.sum(a * b, axis=-1)), 0., 1.)
    return np.degrees(2. * np.arccos(dot))


def flange_quaternion_from_state(state):
    """Convert measured EE orientation to flange using the actual tool frame."""
    from scipy.spatial.transform import Rotation

    tool = np.asarray((state.execution_status or {}).get("F_T_EE"), dtype=np.float64)
    if tool.shape != (16,) or not np.isfinite(tool).all():
        raise ValueError("Current flange orientation requires finite F_T_EE feedback")
    matrix = tool.reshape(4, 4, order="F")
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], [0, 0, 0, 1], rtol=0, atol=1e-8)
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-6)
            or abs(np.linalg.det(rotation) - 1.) > 1e-6):
        raise ValueError("Current flange orientation requires a rigid F_T_EE transform")
    ee, _ = normalize_quaternions(state.eef_quat_xyzw)
    if ee.shape != (4,):
        raise ValueError("Expected one measured EE quaternion")
    return (Rotation.from_quat(ee) * Rotation.from_matrix(rotation).inv()).as_quat()


@dataclass(frozen=True)
class OrientationLimits:
    max_start_angle_deg: float = 5.
    max_step_angle_deg: float = 5.
    max_replan_angle_deg: float = 5.
    replan_window_sec: float = .5

    def __post_init__(self):
        for name in ["max_start_angle_deg", "max_step_angle_deg", "max_replan_angle_deg"]:
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or not 0 < value <= 180:
                raise ValueError(f"{name} must be finite and in (0,180] degrees")
        if isinstance(self.replan_window_sec, (bool, np.bool_)) or not np.isfinite(self.replan_window_sec) or not 0 < self.replan_window_sec <= 50 / 15:
            raise ValueError("replan_window_sec must be in (0,50/15] seconds")


class OrientationValidationError(ValueError):
    def __init__(self, message, metrics):
        super().__init__(message)
        self.metrics = metrics


def _unit_action_quaternions(actions):
    array = np.asarray(actions, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 8 or len(array) < 2 or not np.isfinite(array).all():
        raise ValueError("Expected finite [N,8] normalized Cartesian actions")
    unit, norms = normalize_quaternions(array[:, 3:7])
    if not np.allclose(norms, 1., rtol=0, atol=1e-5):
        raise ValueError("Orientation geometry checks require normalized quaternions")
    return unit


def _slerp_at(knots, times, query):
    # Caller clips comparison to the previous plan's actual known time range.
    index = np.clip(np.searchsorted(times, query, side="right") - 1, 0, len(times) - 2)
    alpha = (query - times[index]) / (times[index + 1] - times[index])
    left, right = knots[index], knots[index + 1].copy()
    dot = np.sum(left * right, axis=-1)
    right[dot < 0] *= -1
    dot = np.clip(np.abs(dot), 0., 1.)
    result = left * (1 - alpha[:, None]) + right * alpha[:, None]
    curved = dot < .9995
    if np.any(curved):
        theta = np.arccos(dot[curved])
        result[curved] = ((np.sin((1 - alpha[curved]) * theta) / np.sin(theta))[:, None] * left[curved]
                         + (np.sin(alpha[curved] * theta) / np.sin(theta))[:, None] * right[curved])
    return normalize_quaternions(result)[0]


def validate_orientation_plan(actions, *, reference_quaternion, capture_ts, now_ts, policy_dt=1 / 15,
                              previous_actions=None, previous_capture_ts=None, limits=None):
    limits = OrientationLimits() if limits is None else limits
    unit = _unit_action_quaternions(actions)
    if not np.isfinite([capture_ts, now_ts, policy_dt]).all() or not np.isclose(policy_dt, 1 / 15, rtol=0, atol=1e-8):
        raise ValueError("Invalid Cartesian orientation clock; expected 15Hz")
    age = now_ts - capture_ts
    if age < -.1:
        raise ValueError("Cartesian orientation clock is in the future")
    first = max(0, int(np.floor(age / policy_dt)))
    if first >= len(unit):
        raise ValueError("Cartesian orientation horizon expired")
    reference, _ = normalize_quaternions(reference_quaternion)
    if reference.shape != (4,):
        raise ValueError("Expected one current flange quaternion")
    start_angle = float(quaternion_angles_deg(reference, unit[first]))
    steps = quaternion_angles_deg(unit[first:-1], unit[first + 1:]) if first + 1 < len(unit) else np.array([])
    step_index = int(np.argmax(steps)) if len(steps) else None
    metrics = {"version": "cartesian_orientation_geometry_v1", "first_unexpired_row": first,
        "start_angle_deg": start_angle, "max_step_angle_deg": float(steps.max()) if len(steps) else 0.,
        "max_step_from_row": first + step_index if step_index is not None else None,
        "max_step_to_row": first + step_index + 1 if step_index is not None else None,
        "max_replan_angle_deg": None, "replan_compared_rows": 0,
        "replan_first_row": None, "replan_last_row": None,
        "limits": {"max_start_angle_deg": limits.max_start_angle_deg, "max_step_angle_deg": limits.max_step_angle_deg,
                   "max_replan_angle_deg": limits.max_replan_angle_deg, "replan_window_sec": limits.replan_window_sec}}
    if previous_actions is not None:
        old = _unit_action_quaternions(previous_actions)
        if previous_capture_ts is None or not np.isfinite(previous_capture_ts):
            raise ValueError("Previous Cartesian plan requires its original capture timestamp")
        old_times = previous_capture_ts + (np.arange(len(old)) + 1) * policy_dt
        rows = np.arange(first, len(unit))
        times = capture_ts + (rows + 1) * policy_dt
        overlap = (times >= old_times[0]) & (times <= old_times[-1]) & (times <= now_ts + limits.replan_window_sec)
        if np.any(overlap):
            compared = rows[overlap]
            expected = _slerp_at(old, old_times, times[overlap])
            angles = quaternion_angles_deg(unit[compared], expected)
            worst = int(np.argmax(angles))
            metrics.update(max_replan_angle_deg=float(angles[worst]), replan_compared_rows=int(len(compared)),
                           replan_first_row=int(compared[0]), replan_last_row=int(compared[-1]),
                           max_replan_row=int(compared[worst]))
    failures = []
    for label, value, limit in [("start", start_angle, limits.max_start_angle_deg),
                                ("step", metrics["max_step_angle_deg"], limits.max_step_angle_deg),
                                ("replan", metrics["max_replan_angle_deg"], limits.max_replan_angle_deg)]:
        if value is not None and value > limit + 1e-6:
            failures.append(f"{label}={value:.3f}deg > {limit:g}deg")
    if failures:
        metrics["accepted"] = False
        raise OrientationValidationError("Cartesian orientation " + "; ".join(failures), metrics)
    metrics["accepted"] = True
    return metrics
