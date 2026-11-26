"""Sequential batching adapter for FIRe's vectorized simulator requests.

OpenPI's ordinary Policy adds its own batch axis. FIRe simulator observations
already have one, so this wrapper splits B observations, calls that Policy once
per environment and stacks arm/gripper actions with one zero padding channel. It prioritizes contract correctness,
not throughput: latency grows approximately with the number of environments.
"""

from __future__ import annotations

import copy
import time

import numpy as np
from openpi_client import base_policy

FIRE_ACTION_CONTRACT = {
    "action_space": "fire_eef_relative_pose_delta_gripper",
    "action_dim": 7,
    "wire_action_dim": 8,
    "action_anchor": "single_request_observation_pose_for_entire_chunk",
    "translation_frame": "observation_eef_local",
    "translation_scale_m": 0.05,
    "rotation_representation": "relative_euler_xyz_rad",
    "state_dim": 9,
    "gripper_action_included": True,
    "gripper_convention": "closed_fraction",
    "last_output_padding_zero": True,
}

_IMAGE_FIELDS = (
    "observation/images/left_view",
    "observation/wrist_view",
    "observation/images/right_view",
)
_REQUIRED_IMAGES = _IMAGE_FIELDS[:2]


class FireBatchPolicy(base_policy.BasePolicy):
    """Preserve single requests and adapt FIRe Bx9 requests without double batching."""

    def __init__(self, policy: base_policy.BasePolicy):
        self._policy = policy
        metadata = getattr(policy, "metadata", None)
        if metadata is None and hasattr(policy, "get_server_metadata"):
            metadata = policy.get_server_metadata()
        if not isinstance(metadata, dict):
            raise ValueError("Underlying FIRe policy must declare its action metadata")
        self._metadata = copy.deepcopy(metadata)
        for key, expected in FIRE_ACTION_CONTRACT.items():
            actual = self._metadata.get(key)
            if type(actual) is not type(expected) or actual != expected:
                raise ValueError(f"Underlying policy has a different FIRe action contract: {key}")
        horizon = self._metadata.get("action_horizon")
        if type(horizon) is not int or horizon < 1:
            raise ValueError("Underlying FIRe policy must declare a positive integer action horizon")
        self._metadata.update(
            fire_batch_mode="sequential_unbatched_policy",
            fire_batch_latency_scales_with_environments=True,
            fire_batch_output_layout="single:H,8; batched:B,H,8",
        )

    @property
    def metadata(self) -> dict:
        return copy.deepcopy(self._metadata)

    def get_metadata(self) -> dict:
        return self.metadata

    def get_server_metadata(self) -> dict:
        return self.metadata

    def reset(self) -> None:
        self._policy.reset()

    def _split_observations(self, obs: dict) -> tuple[list[dict], bool]:
        if not isinstance(obs, dict):
            raise ValueError("FIRe request must be a dictionary")
        if "observation/state" not in obs:
            raise ValueError("FIRe request needs observation/state")
        state = np.asarray(obs["observation/state"])
        if state.ndim not in (1, 2) or state.shape[-1] != 9 or not np.isfinite(state).all():
            raise ValueError("FIRe observation/state must have finite shape (9,) or (B,9)")
        batched = state.ndim == 2
        size = len(state) if batched else 1
        if size == 0:
            raise ValueError("FIRe batch must not be empty")
        for key in _REQUIRED_IMAGES:
            if key not in obs:
                raise ValueError(f"Missing required FIRe camera: {key}")
        for key in _IMAGE_FIELDS:
            if key not in obs:
                continue
            image = np.asarray(obs[key])
            expected_ndim = 4 if batched else 3
            if image.ndim != expected_ndim:
                raise ValueError(f"FIRe image {key} needs {'BxHxWx3' if batched else 'HxWx3'}")
            if batched and image.shape[0] != size:
                raise ValueError(f"FIRe image batch dimension mismatch: {key}")
            if image.shape[-1] != 3 or min(image.shape[-3:-1]) <= 0:
                raise ValueError(f"FIRe image must be nonempty RGB HxWx3: {key}")
        prompt = obs.get("prompt")
        if isinstance(prompt, (list, tuple, np.ndarray)):
            if isinstance(prompt, np.ndarray) and prompt.ndim == 0:
                prompts = [prompt.item()] * size
            else:
                if len(prompt) != size or (isinstance(prompt, np.ndarray) and prompt.ndim != 1):
                    raise ValueError("FIRe prompt batch dimension mismatch")
                prompts = list(prompt)
            if any(not isinstance(item, (str, bytes, np.str_, np.bytes_)) for item in prompts):
                raise ValueError("Each FIRe prompt must be text")
        elif prompt is None or isinstance(prompt, (str, bytes)):
            prompts = [prompt] * size
        else:
            raise ValueError("FIRe prompt must be text or a batch of text")
        result = []
        for index in range(size):
            # Ordinary scalar/dictionary metadata is broadcast unchanged. Only
            # explicitly documented state, camera and prompt axes are split.
            item = dict(obs)
            item["observation/state"] = state[index].copy() if batched else state.copy()
            for key in _IMAGE_FIELDS:
                if key in obs:
                    item[key] = np.asarray(obs[key])[index].copy() if batched else np.asarray(obs[key]).copy()
            if prompt is not None:
                item["prompt"] = prompts[index]
            result.append(item)
        return result, batched

    def _validate_actions(self, output: dict) -> np.ndarray:
        if not isinstance(output, dict) or "actions" not in output:
            raise ValueError("Underlying FIRe policy did not return actions")
        actions = np.asarray(output["actions"])
        if actions.ndim != 2 or actions.shape[1] != 8 or not len(actions) or not np.isfinite(actions).all():
            raise ValueError("Underlying FIRe policy must return finite Hx8 arm/gripper/padding actions")
        if not np.array_equal(actions[:, 7], np.zeros(len(actions), dtype=actions.dtype)):
            raise ValueError("FIRe wire padding channel 8 must be exactly zero")
        if np.any((actions[:, 6] < 0) | (actions[:, 6] > 1)):
            raise ValueError("FIRe gripper output must be a closed fraction in [0,1]")
        horizon = self._metadata.get("action_horizon")
        if horizon is not None and actions.shape[0] != horizon:
            raise ValueError("Underlying FIRe output horizon differs from metadata")
        return actions

    def infer(self, obs: dict) -> dict:
        items, batched = self._split_observations(obs)
        if not batched:
            output = dict(self._policy.infer(items[0]))
            output["actions"] = self._validate_actions(output).copy()
            return output
        started = time.monotonic()
        outputs = [self._policy.infer(item) for item in items]
        actions = [self._validate_actions(output) for output in outputs]
        if len({value.shape for value in actions}) != 1:
            raise ValueError("Underlying FIRe output horizons differ across the batch")
        return {
            "actions": np.stack(actions),
            "policy_timing": {
                "sequential_batch_total_ms": (time.monotonic() - started) * 1000,
                "batch_size": len(items),
                "per_sample": [output.get("policy_timing", {}) for output in outputs],
            },
        }
