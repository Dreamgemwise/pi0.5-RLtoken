"""Wait for controller feedback, rather than estimating chunk duration.

Completion concerns the arm's *rate-limited* reference. It does not promise
that an unclipped model integral was reached, or that a grasp succeeded.
The ``consumed`` mode completes as soon as the selected rows are consumed.
The ``settled`` mode tolerates bounded impedance-controller static error;
the ``reached`` mode additionally requires the requested position tolerance.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise RuntimeError(f"Invalid execution feedback {name}: {value!r}")
    return int(value)


class ExecutionCompletionTracker:
    """Pure feedback evaluation; clocks are supplied explicitly for testing."""

    def __init__(self, *, action_id: int, total_rows: int, timeout: float,
                 state_timeout: float, position_tolerance: float,
                 velocity_tolerance: float, settle_time: float, start_time: float,
                 completion_mode: str = "reached", max_tracking_error: float = 0.03,
                 stability_tolerance: float = 0.0005):
        self.action_id = _integer(action_id, "requested action_id")
        self.total_rows = _integer(total_rows, "requested total_rows")
        if not self.action_id or not self.total_rows:
            raise ValueError("Synchronous action_id and total_rows must be positive")
        for name, value in (("timeout", timeout), ("state_timeout", state_timeout),
                            ("position_tolerance", position_tolerance),
                            ("velocity_tolerance", velocity_tolerance),
                            ("max_tracking_error", max_tracking_error),
                            ("stability_tolerance", stability_tolerance)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(settle_time) or settle_time < 0:
            raise ValueError("settle_time must be finite and nonnegative")
        if completion_mode not in {"consumed", "reached", "settled"}:
            raise ValueError("completion_mode must be 'consumed', 'reached' or 'settled'")
        self.timeout = timeout
        self.state_timeout = state_timeout
        self.position_tolerance = position_tolerance
        self.velocity_tolerance = velocity_tolerance
        self.settle_time = settle_time
        self.completion_mode = completion_mode
        self.max_tracking_error = max_tracking_error
        self.stability_tolerance = stability_tolerance
        self.start_time = start_time
        self.seen_action = False
        self.last_capture_ts = None
        self.stable_since_stamp = None
        self.stable_since_monotonic = None
        self.stable_measured_anchor = None
        self.stable_commanded_anchor = None
        self.last_detail = (f"completion_mode={completion_mode}, "
                            f"max_tracking_error={max_tracking_error:g}rad; "
                            "no execution feedback received")

    def _reset_stability(self) -> None:
        self.stable_since_stamp = None
        self.stable_since_monotonic = None
        self.stable_measured_anchor = None
        self.stable_commanded_anchor = None

    def check_deadline(self, monotonic_time: float) -> None:
        if monotonic_time - self.start_time >= self.timeout:
            raise TimeoutError(
                f"Timed out waiting for action_id={self.action_id}: {self.last_detail}"
            )

    def observe(self, state: Any, *, wall_time: float, monotonic_time: float) -> bool:
        self.check_deadline(monotonic_time)
        if state is None:
            if monotonic_time - self.start_time > self.state_timeout:
                raise TimeoutError("Robot state unavailable during synchronous execution")
            return False
        capture_ts = float(state.capture_ts)
        age = wall_time - capture_ts
        if not math.isfinite(capture_ts) or capture_ts <= 0 or not -0.1 <= age <= self.state_timeout:
            raise TimeoutError(f"Robot state stale or invalid during synchronous execution: age={age:g}s")
        status = getattr(state, "execution_status", None)
        if not isinstance(status, dict):
            raise RuntimeError(
                "Robot server lacks execution_status feedback; rebuild and restart the C++ robot_server"
            )
        required = ("action_id", "action_seq", "completed_rows", "total_rows", "trajectory_active",
                    "control_error", "commanded_joint_position", "joint_velocity")
        missing = [name for name in required if name not in status]
        if missing:
            raise RuntimeError(f"Incomplete execution_status feedback: missing {missing}")
        action_id = _integer(status["action_id"], "action_id")
        _integer(status["action_seq"], "action_seq")
        completed = _integer(status["completed_rows"], "completed_rows")
        total = _integer(status["total_rows"], "total_rows")
        if completed > total:
            raise RuntimeError(f"Invalid execution row progress: {completed}/{total}")
        if not isinstance(status["trajectory_active"], bool) or not isinstance(status["control_error"], bool):
            raise RuntimeError("Invalid execution feedback control/trajectory flags")
        if status["control_error"]:
            raise RuntimeError("Robot control error during synchronous execution")
        vectors = []
        for name, value in (("measured joints", state.joint_position),
                            ("commanded_joint_position", status["commanded_joint_position"]),
                            ("joint_velocity", status["joint_velocity"])):
            try:
                vector = np.asarray(value, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"Invalid execution feedback {name}") from exc
            if vector.shape != (7,) or not np.isfinite(vector).all():
                raise RuntimeError(f"Invalid execution feedback {name}: expected seven finite values")
            vectors.append(vector)
        measured, commanded, velocity = vectors
        position_error = float(np.max(np.abs(measured - commanded)))
        speed = float(np.max(np.abs(velocity)))
        self.last_detail = (f"feedback action_id={action_id}, rows={completed}/{total}, "
                            f"active={status['trajectory_active']}, "
                            f"completion_mode={self.completion_mode}, "
                            f"max_q_error={position_error:g}rad, "
                            f"max_tracking_error={self.max_tracking_error:g}rad, "
                            f"max_dq={speed:g}rad/s")
        if self.seen_action and action_id != self.action_id:
            raise RuntimeError(f"Synchronous action was replaced: {self.last_detail}")
        if self.last_capture_ts is not None:
            if capture_ts < self.last_capture_ts:
                raise RuntimeError("Robot state timestamp moved backwards during synchronous execution")
            if capture_ts == self.last_capture_ts:
                return False
        self.last_capture_ts = capture_ts
        if action_id != self.action_id:
            return False
        self.seen_action = True
        if total != self.total_rows:
            raise RuntimeError(f"Synchronous action row count mismatch: {self.last_detail}")
        if self.completion_mode == "consumed":
            # This is a controller-progress acknowledgement, not a physical
            # settling condition. Keep position/velocity values diagnostic.
            return completed == self.total_rows and not status["trajectory_active"]
        ready = (completed == self.total_rows and not status["trajectory_active"]
                 and position_error <= self.max_tracking_error
                 and (self.completion_mode == "settled" or position_error <= self.position_tolerance)
                 and speed <= self.velocity_tolerance)
        if not ready:
            # Tracking error may briefly grow while executing/decelerating.
            # Keep waiting, without letting that interval count as settling.
            self._reset_stability()
            return False
        if self.stable_since_stamp is not None:
            measured_drift = float(np.max(np.abs(measured - self.stable_measured_anchor)))
            commanded_drift = float(np.max(np.abs(commanded - self.stable_commanded_anchor)))
            if max(measured_drift, commanded_drift) > self.stability_tolerance:
                self._reset_stability()
        if self.stable_since_stamp is None:
            self.stable_since_stamp = capture_ts
            self.stable_since_monotonic = monotonic_time
            # Compare against a fixed window anchor, not just the previous
            # sample: individually tiny increments can otherwise hide drift.
            self.stable_measured_anchor = measured.copy()
            self.stable_commanded_anchor = commanded.copy()
        return (min(capture_ts - self.stable_since_stamp,
                    monotonic_time - self.stable_since_monotonic) + 1e-9 >= self.settle_time)


def wait_for_execution(subscriber, *, action_id: int, total_rows: int, timeout: float,
                       state_timeout: float, position_tolerance: float,
                       velocity_tolerance: float, settle_time: float, quit_event,
                       on_poll=None, completion_mode: str = "reached",
                       max_tracking_error: float = 0.03, stability_tolerance: float = 0.0005):
    """Return fresh feedback under the selected completion criterion.

    ``consumed`` only acknowledges the selected rows; it does not wait for
    settling. ``settled`` and ``reached`` also enforce the tracking-error
    guard and stable measured/reference joint positions.
    """
    tracker = ExecutionCompletionTracker(
        action_id=action_id, total_rows=total_rows, timeout=timeout,
        state_timeout=state_timeout, position_tolerance=position_tolerance,
        velocity_tolerance=velocity_tolerance, settle_time=settle_time,
        start_time=time.monotonic(),
        completion_mode=completion_mode, max_tracking_error=max_tracking_error,
        stability_tolerance=stability_tolerance,
    )
    while True:
        if quit_event.is_set():
            raise InterruptedError("Synchronous execution interrupted")
        if on_poll is not None:
            on_poll()
        if quit_event.is_set():
            raise InterruptedError("Synchronous execution interrupted")
        state = subscriber.latest()
        if tracker.observe(state, wall_time=time.time(), monotonic_time=time.monotonic()):
            return state
        # A short interruptible poll keeps display/hotkey handling responsive.
        quit_event.wait(timeout=0.005)
