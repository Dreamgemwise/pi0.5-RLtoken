"""Validate measured gripper freshness independently of the arm-message clock."""
from __future__ import annotations

import math
import numbers


class GripperFeedbackUnavailable(RuntimeError):
    """No fresh measured gripper sample; only startup may wait for recovery."""


def check_gripper_feedback(state, timeout: float, current_ts: float) -> dict:
    if not math.isfinite(timeout) or not 0 < timeout <= 1:
        raise ValueError("Gripper state timeout must be in (0,1] seconds")
    feedback = (state.execution_status or {}).get("gripper_feedback")
    if not isinstance(feedback, dict) or feedback.get("version") != "gripper_feedback_v1":
        raise RuntimeError("Rebuild/restart the robot server: gripper_feedback_v1 is required")
    for key in ("available", "valid", "fresh", "is_grasped", "command_pending", "close_latched", "fault_latched"):
        if type(feedback.get(key)) is not bool:
            raise RuntimeError(f"Malformed gripper feedback flag: {key}")
    if not feedback["available"]:
        raise RuntimeError("Measured gripper feedback is required by the position policy")
    if feedback["fault_latched"]:
        raise RuntimeError("Controller latched a gripper feedback failure and is braking/holding; restart after recovery")
    if not feedback["valid"]:
        raise GripperFeedbackUnavailable("Gripper feedback is invalid or has not arrived")
    device_ms = feedback.get("device_time_ms")
    if isinstance(device_ms, bool) or not isinstance(device_ms, numbers.Integral) or not 0 <= device_ms < 2**64:
        raise RuntimeError("Malformed gripper device timestamp")
    try:
        stamp = float(feedback["state_ts"])
        age = float(feedback["age_sec"])
        width = float(state.gripper_width)
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise RuntimeError("Malformed measured gripper feedback") from exc
    if not all(math.isfinite(v) for v in (stamp, age, width, current_ts, state.capture_ts)):
        raise RuntimeError("Nonfinite measured gripper feedback")
    if stamp <= 0 or stamp > state.capture_ts+.01 or not -1e-6 <= width <= .0801:
        raise RuntimeError("Invalid measured gripper clock or width")
    # C++ age is measured with a monotonic clock. Add arm-message transport
    # age; refreshing that arm timestamp must never refresh the gripper age.
    effective_age = max(age + max(0., current_ts-state.capture_ts), current_ts-stamp)
    if age < 0 or not feedback["fresh"] or effective_age > timeout:
        raise GripperFeedbackUnavailable(f"Gripper feedback is stale: age={effective_age:.3f}s, limit={timeout:.3f}s")
    return dict(gripper_width_m=width, gripper_state_ts=stamp,
                gripper_feedback_age_ms=effective_age*1000,
                gripper_device_time_ms=int(device_ms), gripper_is_grasped=feedback["is_grasped"],
                gripper_command_pending=feedback["command_pending"],
                gripper_close_latched=feedback["close_latched"])
