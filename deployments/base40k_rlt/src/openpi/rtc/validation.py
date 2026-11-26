"""Host-side physical-prefix validation, before normalization and JAX tracing."""

from typing import Any

import numpy as np


def _integer(value: Any, *, default: int, name: str, minimum: int, maximum: int) -> int:
    if value is None:
        return default
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be an integer")
    number = float(value)
    if not np.isfinite(number) or not number.is_integer() or not minimum <= number <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum},{maximum}]")
    return int(number)


def validate_rtc_request(
    previous_chunk: Any | None,
    *,
    action_horizon: int,
    physical_action_dim: int,
    inference_delay: Any = None,
    execute_horizon: Any = None,
) -> tuple[np.ndarray | None, int, int]:
    """Return an H x physical_dim chunk in the caller's original physical units.

    A short remaining plan is extended by holding its final target. Normalization
    and model-dimension zero padding are performed by Policy, in that order.
    """
    delay = _integer(inference_delay, default=0, name="inference_delay", minimum=0, maximum=action_horizon)
    horizon = _integer(
        execute_horizon,
        default=action_horizon,
        name="execute_horizon",
        minimum=1,
        maximum=action_horizon,
    )
    if previous_chunk is None:
        return None, delay, horizon
    chunk = np.asarray(previous_chunk, dtype=np.float32)
    if chunk.ndim == 3 and chunk.shape[0] == 1:
        chunk = chunk[0]
    if chunk.ndim != 2 or chunk.shape[0] < 1 or chunk.shape[1] != physical_action_dim:
        raise ValueError(f"Expected nonempty physical prev_action_chunk [T,{physical_action_dim}], got {chunk.shape}")
    if not np.isfinite(chunk).all():
        raise ValueError("prev_action_chunk contains NaN or Inf")
    chunk = chunk[:action_horizon]
    if len(chunk) < action_horizon:
        chunk = np.concatenate([chunk, np.repeat(chunk[-1:], action_horizon - len(chunk), axis=0)])
    return np.ascontiguousarray(chunk), delay, horizon
