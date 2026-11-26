"""Pure position-action planning helpers, shared by the client and offline tests."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from common import JOINT_LIMITS_HIGH, JOINT_LIMITS_LOW


def validate_actions(actions, horizon: int = 50) -> np.ndarray:
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("Position action horizon must be a positive integer")
    array = np.asarray(actions, dtype=np.float32)
    if array.shape != (horizon, 8) or not np.isfinite(array).all():
        raise ValueError(f"Expected finite [{horizon},8] absolute joint-position actions, got {array.shape}")
    if np.any(array[:, :7] < JOINT_LIMITS_LOW - 1e-6) or np.any(array[:, :7] > JOINT_LIMITS_HIGH + 1e-6):
        raise ValueError("Position policy predicted a target outside FR3 joint limits")
    array = array.copy()
    array[:, 7] = np.clip(array[:, 7], 0.0, 1.0)
    return array


def validate_policy_metadata(metadata: dict) -> tuple[int, float]:
    if metadata.get("action_space") != "joint_position":
        raise ValueError("This client requires a joint_position checkpoint; a velocity policy is incompatible")
    horizon = metadata.get("action_horizon")
    if type(horizon) is not int or horizon not in (15, 50):
        raise ValueError(f"Position policy metadata mismatch action_horizon: {horizon!r}, expected 15 or 50")

    # Legacy H50 servers omitted some coordinate fields. H15 checkpoints must
    # declare their complete physical action contract; explicit mismatches are
    # rejected for both horizons. Internal padded model dimensions are unused.
    expected = {
        "action_dim": 8, "wire_action_dim": 8,
        "gripper_convention": "closed_fraction", "joint_action_units": "raw_hardware_radians",
    }
    for key, value in expected.items():
        actual = metadata.get(key, value) if horizon == 50 else metadata.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"Position policy metadata mismatch {key}: {actual!r}, expected {value!r}")

    for key, expected_value, tolerance in [
        ("policy_dt", 1 / 15, 1e-8), ("action_dt", 1 / 15, 1e-8),
        ("joint7_input_offset_rad", math.pi / 4, 1e-7), ("joint7_output_offset_rad", 0.0, 0.0),
    ]:
        default = expected_value if horizon == 50 and key != "policy_dt" else None
        value = metadata.get(key, default)
        if type(value) not in (int, float) or not math.isfinite(value) or not math.isclose(
            value, expected_value, rel_tol=0, abs_tol=tolerance
        ):
            raise ValueError(f"Position policy metadata mismatch {key}")
    return horizon, float(metadata["policy_dt"])


def bidirectional_ema(actions: np.ndarray, alpha: float = 0.35, blend: float = 0.35) -> np.ndarray:
    """Same within-chunk smoothing formula as tea_mem, applied to all 8 values."""
    if not 0 < alpha <= 1 or not 0 <= blend <= 1:
        raise ValueError("EMA alpha must be in (0,1], blend in [0,1]")
    array = np.asarray(actions, dtype=np.float32)
    if len(array) < 3 or blend == 0 or alpha == 1:
        return array.copy()
    forward = array.copy()
    backward = array.copy()
    for index in range(1, len(array)):
        forward[index] = alpha * array[index] + (1 - alpha) * forward[index - 1]
    for index in range(len(array) - 2, -1, -1):
        backward[index] = alpha * array[index] + (1 - alpha) * backward[index + 1]
    return ((1 - blend) * array + blend * 0.5 * (forward + backward)).astype(np.float32)


def scale_joint_position_actions(actions, observation_joints, scale: float = 1.0) -> np.ndarray:
    """Shrink each joint target's displacement from one observed raw-q anchor.

    Absolute joint angles must never be multiplied directly by the scale.
    The gripper column and row clock are unchanged. The anchor is fixed for
    this whole chunk, not accumulated from one target row to the next.
    """
    if isinstance(scale, (bool, np.bool_)) or not np.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError("Position action scale must be finite and in (0,1]")
    array = np.asarray(actions, dtype=np.float32)
    anchor = np.asarray(observation_joints, dtype=np.float64)
    if array.ndim != 2 or len(array) == 0 or array.shape[1] != 8:
        raise ValueError("Expected nonempty [N,8] position actions")
    array = validate_actions(array, len(array))
    if anchor.shape != (7,) or not np.isfinite(anchor).all():
        raise ValueError("Position scale anchor must contain seven finite raw joint angles")
    if np.any(anchor < JOINT_LIMITS_LOW) or np.any(anchor > JOINT_LIMITS_HIGH):
        raise ValueError("Position scale anchor exceeds FR3 joint limits")
    # Preserve the exact legacy target values at the default setting.
    if scale == 1.0:
        return array.copy()
    result = array.copy()
    result[:, :7] = anchor + float(scale) * (array[:, :7].astype(np.float64) - anchor)
    return validate_actions(result, len(result))


@dataclass(frozen=True)
class PositionPlan:
    """Origin at t=0; row i is a position target at (i+1)*policy_dt."""

    start_ts: float
    policy_dt: float
    origin: np.ndarray
    actions: np.ndarray

    def __post_init__(self) -> None:
        if not np.isfinite(self.start_ts) or not 0 < self.policy_dt <= 1:
            raise ValueError("Invalid position-plan clock")
        origin = np.asarray(self.origin, dtype=np.float32)
        actions = np.asarray(self.actions, dtype=np.float32)
        if origin.shape != (8,) or actions.ndim != 2 or actions.shape[1] != 8 or len(actions) == 0:
            raise ValueError("Expected origin [8] and nonempty actions [N,8]")
        if not np.isfinite(origin).all() or not np.isfinite(actions).all():
            raise ValueError("Plan contains non-finite values")
        object.__setattr__(self, "origin", origin.copy())
        object.__setattr__(self, "actions", actions.copy())

    def sample(self, timestamps) -> np.ndarray:
        query = np.atleast_1d(np.asarray(timestamps, dtype=np.float64)) - self.start_ts
        knots = np.arange(len(self.actions) + 1, dtype=np.float64) * self.policy_dt
        positions = np.concatenate((self.origin[None], self.actions), axis=0)
        return np.stack([np.interp(query, knots, positions[:, dim]) for dim in range(8)], axis=-1).astype(np.float32)

    def prefix_at(self, observation_ts: float, horizon: int) -> np.ndarray:
        future_times = observation_ts + (np.arange(horizon) + 1) * self.policy_dt
        return self.sample(future_times)


def delay_budget_seconds(
    latencies: list[float], *, capture_to_send_ages: list[float] | None = None,
    observation_age_seconds: float = 0.0, adoption_margin_seconds: float = 0.0,
) -> float:
    """Forecast delay on the observation clock, without claiming adoption feedback.

    Legacy calls estimate the policy RTT only. A suffix-switching client also
    supplies completed capture-to-send ages and the current observation age
    immediately before inference. Use the larger of the recent end-to-end P90
    and current age + policy RTT P90, then reserve transport/adoption margin.
    The latter is an explicit budget, not a measurement of servo adoption.
    Results over two seconds (e.g. JIT warmup) never enter either P90.
    """
    if not math.isfinite(observation_age_seconds) or observation_age_seconds < 0:
        raise ValueError("Observation age must be finite and nonnegative")
    if not math.isfinite(adoption_margin_seconds) or adoption_margin_seconds < 0:
        raise ValueError("Adoption margin must be finite and nonnegative")

    def percentile(values: list[float], default: float) -> float:
        valid = [value for value in values if np.isfinite(value) and 0 <= value <= 2]
        return float(np.percentile(valid, 90)) if valid else default

    seconds = observation_age_seconds + percentile(latencies, 0.1)
    if capture_to_send_ages is not None:
        seconds = max(seconds, percentile(capture_to_send_ages, 0.0))
    return seconds + adoption_margin_seconds


def delay_steps(latencies: list[float], policy_dt: float, horizon: int, **budget_kwargs) -> int:
    """Convert a delay budget into model rows, independent of servo frequency."""
    if not math.isfinite(policy_dt) or policy_dt <= 0 or horizon < 2:
        raise ValueError("Delay conversion needs a positive policy period and at least two rows")
    seconds = delay_budget_seconds(latencies, **budget_kwargs)
    return min(horizon - 1, max(0, int(math.ceil(seconds / policy_dt))))


@dataclass(frozen=True)
class ExecutedPositionPlan:
    """Legacy/native controller's fused curve, before its final rate limit.

    Linear queue interpolation matches the Piper-style C++ evaluator. Gripper
    commands keep their original action-row clock. This is intentionally not
    used as a fallback when an OTG controller's constrained prediction is absent.
    """

    start_ts: float
    policy_dt: float
    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    gripper_targets: np.ndarray
    gripper_origin: float
    blend_duration: float

    @classmethod
    def from_status(cls, status: dict) -> "ExecutedPositionPlan":
        plan = status.get("position_plan") or {}
        if plan.get("version") != "time_aligned_queue_v1":
            raise ValueError("Rebuild/restart the position server: fused position-plan feedback is required")
        if int(plan.get("action_id", -1)) != int(status.get("action_id", 0)):
            raise ValueError("Position-plan feedback does not match the active action ID")
        start, dt = float(plan["start_ts"]), float(plan["policy_dt"])
        times = np.asarray(plan["times"], dtype=np.float64)
        q = np.asarray(plan["positions"], dtype=np.float64)
        dq = np.asarray(plan["velocities"], dtype=np.float64)
        gripper = np.asarray(plan["gripper_targets"], dtype=np.float64)
        origin, duration = float(plan["gripper_origin"]), float(plan["blend_duration"])
        if times.ndim != 1 or not 2 <= len(times) <= 64 or q.shape != (len(times), 7) or dq.shape != q.shape:
            raise ValueError("Malformed fused position-plan knots")
        if not np.all(np.diff(times) > 0) or times[0] < 0 or gripper.ndim != 1 or len(gripper) > 50:
            raise ValueError("Invalid fused position-plan time or gripper schedule")
        if not 0 < dt <= 1 or duration < 0 or not all(
            np.isfinite(value).all() for value in (start, dt, times, q, dq, gripper, origin, duration)
        ):
            raise ValueError("Fused position-plan feedback contains invalid numeric values")
        return cls(start, dt, times.copy(), q.copy(), dq.copy(), gripper.copy(), origin, duration)

    def sample(self, timestamps) -> np.ndarray:
        query = np.atleast_1d(np.asarray(timestamps, dtype=np.float64)) - self.start_ts
        left = np.clip(np.searchsorted(self.times, query, side="right") - 1, 0, len(self.times) - 2)
        h = self.times[left + 1] - self.times[left]
        s = np.clip((query - self.times[left]) / h, 0, 1)[:, None]
        q = (1 - s)*self.positions[left] + s*self.positions[left + 1]
        q = np.where((query <= self.times[0])[:, None], self.positions[0], q)
        q = np.where((query >= self.times[-1])[:, None], self.positions[-1], q)
        q = np.clip(q, JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH)
        if len(self.gripper_targets):
            grip = np.interp(query, np.arange(len(self.gripper_targets) + 1)*self.policy_dt,
                             np.r_[self.gripper_origin, self.gripper_targets])
        else:
            grip = np.full(len(query), self.gripper_origin)
        return np.column_stack((q, np.clip(grip, 0, 1))).astype(np.float32)

    def prefix_at(self, observation_ts: float, horizon: int) -> np.ndarray:
        return self.sample(observation_ts + (np.arange(horizon) + 1)*self.policy_dt)


class ReferenceUnavailable(ValueError):
    """A fresh, matching prediction is temporarily unavailable; retry a state.

    This is distinct from malformed or unsupported feedback, which is a regular
    ValueError and should not be hidden by falling back to raw/fused targets.
    """


@dataclass(frozen=True)
class ConstrainedPositionPlan:
    """Sampled outgoing-reference prediction assuming no future plan changes.

    The seed and future positions belong to the controller's *commanded*
    trajectory. Measured joint positions remain the model observation and are
    not substituted here. Linear interpolation is for RTC resampling only;
    these sparse feedback samples must never be replayed as certified commands.
    """

    start_ts: float
    policy_dt: float
    times: np.ndarray
    positions: np.ndarray
    gripper: np.ndarray
    tail_hold: bool
    valid_until_ts: float
    action_id: int
    action_seq: int

    @classmethod
    def from_status(
        cls, status: dict, observation_ts: float | None = None, *, max_age: float = 0.25
    ) -> "ConstrainedPositionPlan":
        if status.get("position_reference_backend") != "otg":
            raise ValueError("Constrained feedback requires the OTG position-reference backend")
        plan = status.get("position_reference")
        if plan is None:
            raise ReferenceUnavailable("Waiting for the controller's constrained reference prediction")
        if not isinstance(plan, dict):
            raise ValueError("Malformed constrained position-reference feedback")
        if plan.get("version") != "constrained_reference_v1":
            raise ValueError("Rebuild/restart the position server: constrained_reference_v1 is required")
        if plan.get("prediction_kind") != "no_future_replans":
            raise ValueError("Unsupported constrained reference prediction semantics")

        def identifier(mapping: dict, key: str) -> int:
            value = mapping.get(key)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 0 <= value < 2**64:
                raise ValueError(f"Reference {key} must be an exact unsigned 64-bit integer")
            return int(value)

        action_id, action_seq = identifier(plan, "action_id"), identifier(plan, "action_seq")
        if action_id != identifier(status, "action_id") or action_seq != identifier(status, "action_seq"):
            raise ReferenceUnavailable("Constrained prediction does not match the active action ID/sequence")
        try:
            start, dt = float(plan["start_ts"]), float(plan["policy_dt"])
            times = np.asarray(plan["times"], dtype=np.float64)
            q = np.asarray(plan["positions"], dtype=np.float64)
            gripper = np.asarray(plan["gripper"], dtype=np.float64)
            until = float(plan["valid_until_ts"])
            tail_hold = plan["tail_hold"]
        except (KeyError, TypeError, OverflowError, ValueError) as exc:
            raise ValueError("Malformed constrained position-reference fields") from exc
        if times.ndim != 1 or not 2 <= len(times) <= 64 or q.shape != (len(times), 7) or gripper.shape != times.shape:
            raise ValueError("Malformed constrained position-reference sample shapes")
        if not isinstance(tail_hold, (bool, np.bool_)):
            raise ValueError("Constrained reference tail_hold must be boolean")
        if not all(np.isfinite(value).all() for value in (start, dt, times, q, gripper, until)):
            raise ValueError("Constrained position-reference feedback contains nonfinite data")
        if not 0 < dt <= 1 or abs(times[0]) > 1e-10 or not np.all(np.diff(times) > 0):
            raise ValueError("Invalid constrained position-reference clock")
        if not np.isclose(until, start + times[-1], rtol=0, atol=2e-6):
            raise ValueError("Constrained reference validity clock differs from its last sample")
        if np.any(gripper < 0) or np.any(gripper > 1):
            raise ValueError("Constrained reference gripper samples must use closed fraction in [0,1]")
        if not math.isfinite(max_age) or max_age <= 0:
            raise ValueError("Reference maximum age must be positive and finite")
        if observation_ts is not None:
            if not math.isfinite(observation_ts):
                raise ValueError("Reference observation timestamp must be finite")
            age = observation_ts - start
            if age < -1e-6 or age > max_age:
                raise ReferenceUnavailable(f"Constrained reference seed is stale or ahead of observation: age={age:.3f}s")
        return cls(start, dt, times.copy(), q.copy(), gripper.copy(), bool(tail_hold), until, action_id, action_seq)

    def sample(self, timestamps) -> np.ndarray:
        absolute = np.atleast_1d(np.asarray(timestamps, dtype=np.float64))
        if absolute.ndim != 1 or not np.isfinite(absolute).all():
            raise ValueError("Constrained reference query timestamps must be a finite vector")
        if np.any(absolute < self.start_ts - 1e-6):
            raise ReferenceUnavailable("Constrained reference query precedes its outgoing-state seed")
        if not self.tail_hold and np.any(absolute > self.valid_until_ts + 1e-6):
            raise ReferenceUnavailable("Constrained reference prediction does not cover the requested future")
        query = absolute - self.start_ts
        q = np.stack([np.interp(query, self.times, self.positions[:, joint]) for joint in range(7)], axis=-1)
        grip = np.interp(query, self.times, self.gripper)
        return np.column_stack((q, grip)).astype(np.float32)

    def prefix_at(self, observation_ts: float, horizon: int) -> np.ndarray:
        if isinstance(horizon, (bool, np.bool_)) or not isinstance(horizon, (int, np.integer)) or horizon <= 0:
            raise ValueError("Constrained reference horizon must be a positive integer")
        return self.sample(observation_ts + (np.arange(horizon) + 1) * self.policy_dt)


def blend_boundary(
    candidate: PositionPlan, previous: PositionPlan | None, now_ts: float, steps: int = 0
) -> PositionPlan:
    """Optional short cross-fade, limited to the next requested unexpired rows."""
    if steps < 0:
        raise ValueError("Boundary steps cannot be negative")
    if previous is None or steps == 0:
        return candidate
    times = candidate.start_ts + (np.arange(len(candidate.actions)) + 1) * candidate.policy_dt
    first = int(np.searchsorted(times, now_ts, side="right"))
    end = min(first + steps, len(candidate.actions))
    if end - first < 2:
        return candidate
    actions = candidate.actions.copy()
    old = previous.sample(times[first:end])
    weight = np.linspace(0, 1, end - first, dtype=np.float32)[:, None]
    actions[first:end] = (1 - weight) * old + weight * actions[first:end]
    return PositionPlan(candidate.start_ts, candidate.policy_dt, candidate.origin, actions)
