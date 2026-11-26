from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.models.pi0_rtc import Pi0RTC
from openpi.rtc.validation import validate_rtc_request
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device
        self._is_rtc_model = isinstance(model, Pi0RTC) and not is_pytorch
        self._rtc_action_normalizer = None
        if self._is_rtc_model:
            for transform in transforms:
                if isinstance(transform, _transforms.Normalize) and transform.norm_stats is not None:
                    if "actions" in transform.norm_stats:
                        # Apply the exact checkpoint action transform to physical
                        # prefixes. State transforms (including J7's input offset)
                        # must not be applied to raw hardware position targets.
                        self._rtc_action_normalizer = _transforms.Normalize(
                            {"actions": transform.norm_stats["actions"]},
                            use_quantiles=transform.use_quantiles,
                            strict=True,
                        )
            if self._rtc_action_normalizer is None:
                raise ValueError("RTC requires checkpoint action normalization statistics")

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(
                model.sample_actions,
                **({"static_argnames": ("prefix_attention_schedule",)} if self._is_rtc_model else {}),
            )
            self._rng = rng or jax.random.key(0)

    def _prepare_rtc_kwargs(self, obs: dict) -> tuple[dict, dict]:
        rtc_keys = {
            "prev_action_chunk", "inference_delay", "execute_horizon", "enable_rtc",
            "mask_prefix_delay", "max_guidance_weight",
        }
        request = {key: value for key, value in obs.items() if key in rtc_keys}
        inputs = {key: value for key, value in obs.items() if key not in rtc_keys}
        if request and not self._is_rtc_model:
            raise ValueError("RTC fields require an RTC inference config")
        if not self._is_rtc_model:
            return inputs, {}
        physical_dim = int(self._metadata.get("action_dim", 8))
        if not 1 <= physical_dim <= self._model.action_dim:
            raise ValueError("Invalid physical action_dim in RTC policy metadata")
        previous, delay, horizon = validate_rtc_request(
            request.pop("prev_action_chunk", None),
            action_horizon=self._model.action_horizon,
            physical_action_dim=physical_dim,
            inference_delay=request.pop("inference_delay", None),
            execute_horizon=request.pop("execute_horizon", self._sample_kwargs.get("execute_horizon")),
        )
        for key in ("enable_rtc", "mask_prefix_delay"):
            if key in request and not isinstance(request[key], (bool, np.bool_)):
                raise ValueError(f"{key} must be boolean")
        if "max_guidance_weight" in request:
            weight = float(request["max_guidance_weight"])
            if not np.isfinite(weight) or not 0 <= weight <= 1:
                raise ValueError("max_guidance_weight must be finite and in [0,1]")
            request["max_guidance_weight"] = weight
        if previous is not None:
            previous = self._rtc_action_normalizer({"actions": previous})["actions"]
            previous = _transforms.pad_to_dim(previous, self._model.action_dim, axis=-1)
            previous = np.asarray(previous, dtype=np.float32)
            if not np.isfinite(previous).all():
                raise ValueError("Action prefix became nonfinite after normalization")
        return inputs, {
            **request,
            "prev_action_chunk": previous,
            "inference_delay": delay,
            "execute_horizon": horizon,
            "rtc_action_dims": physical_dim,
        }

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        expected_space = self._metadata.get("action_space")
        if "action_space" in obs and expected_space is not None and obs["action_space"] != expected_space:
            raise ValueError(f"Requested action_space={obs['action_space']!r}; policy provides {expected_space!r}")
        raw_inputs, rtc_kwargs = self._prepare_rtc_kwargs(obs)
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, raw_inputs)
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        sample_kwargs.update(rtc_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
