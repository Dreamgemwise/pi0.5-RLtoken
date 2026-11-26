"""Additive frozen-VLA feature extraction; ordinary action sampling is untouched."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import einops
import jax
import jax.numpy as jnp
from flax import nnx
from flax import serialization
from flax.traverse_util import flatten_dict, unflatten_dict
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from examples.fr3_rlt_base40k.contract import CONFIG_NAME, owned_path, validate_saved_contract, source_fingerprint
from openpi.models import model as model_lib
from openpi.models.pi0 import make_attn_mask
from openpi.policies import policy_config
from openpi.shared import nnx_utils
from openpi.training import config as train_config
from examples.fr3_rlt_base40k.rl_token import RLTokenConfig, RLTokenModel

DEFAULT_CHECKPOINT = ROOT / "checkpoints/base40k/39999"
DEFAULT_DATASET = ROOT / "datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
TOKEN_FORMAT = "fr3_base40k_h50_rlt_token_v1"



class PrefixExtractor(nnx.Module):
    """Post-transformer image-prefix output, matching main-reference RLT hook."""

    def __init__(self, vla):
        self.vla = vla

    def __call__(self, observation):
        observation = model_lib.preprocess_observation(None, observation, train=False)
        tokens, mask, ar_mask = self.vla.embed_prefix(observation)
        positions = jnp.cumsum(mask, axis=1) - 1
        (out, _), _ = self.vla.PaliGemma.llm([tokens, None], mask=make_attn_mask(mask, ar_mask), positions=positions)
        language_len = observation.tokenized_prompt.shape[1] if observation.tokenized_prompt is not None else 0
        image_len = tokens.shape[1] - language_len
        return jax.lax.stop_gradient(out[:, :image_len].astype(jnp.float32)), mask[:, :image_len]


class SharedPrefixSampler(nnx.Module):
    """Current Pi0.sample_actions plus its already-computed image prefix.

    The sampling equations, random draw, masks, positions and loop are copied
    from this checkout's ordinary Pi0 sampler, not a different RLT backbone.
    Capturing the prefix output avoids a second complete transformer prefill.
    """

    def __init__(self, vla):
        self.vla = vla

    def __call__(self, rng, observation, *, num_steps=10, noise=None):
        observation = model_lib.preprocess_observation(None, observation, train=False)
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.vla.action_horizon, self.vla.action_dim))
        prefix_tokens, prefix_mask, prefix_ar_mask = self.vla.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        (prefix_out, _), kv_cache = self.vla.PaliGemma.llm(
            [prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.vla.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size))
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (batch_size, suffix_tokens.shape[1],
                                            prefix_tokens.shape[1] + suffix_tokens.shape[1])
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
            (unused_prefix, suffix_out), _ = self.vla.PaliGemma.llm(
                [None, suffix_tokens], mask=full_attn_mask, positions=positions,
                kv_cache=kv_cache, adarms_cond=[None, adarms_cond])
            assert unused_prefix is None
            v_t = self.vla.action_out_proj(suffix_out[:, -self.vla.action_horizon:])
            return x_t + dt * v_t, time + dt

        def cond(carry):
            _, time = carry
            return time >= -dt / 2

        actions, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        language_len = observation.tokenized_prompt.shape[1] if observation.tokenized_prompt is not None else 0
        image_len = prefix_tokens.shape[1] - language_len
        return actions, jax.lax.stop_gradient(prefix_out[:, :image_len].astype(jnp.float32)), prefix_mask[:, :image_len]


def save_token(path: Path, params, config: RLTokenConfig, *, source: dict, steps: int, metrics: dict) -> None:
    if type(steps) is not int or steps < 1:
        raise ValueError("Only a token with at least one training update may be saved as ready")
    from dataclasses import asdict
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"/".join(k): np.asarray(v) for k, v in flatten_dict(serialization.to_state_dict(params)).items()}
    if not arrays or any(not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Nonfinite or empty token parameters")
    meta = {"format": TOKEN_FORMAT, "config": asdict(config), "source": source, "steps": steps,
            "metrics": metrics, "sft_frozen": True, "rlt_alpha": 0.0,
            "feature_kind": "post_transformer_image_prefix", "image_only": True}
    arrays["__metadata__"] = np.asarray(json.dumps(meta, sort_keys=True))
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        # Random FP32 parameter matrices compress poorly. Uncompressed NPZ keeps
        # checkpoints portable without minutes of control-independent CPU I/O.
        np.savez(stream, **arrays)
    temporary.replace(path)


def load_token(path: Path, expected_source: dict):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["__metadata__"]))
        if (meta.get("format") != TOKEN_FORMAT or meta.get("source") != expected_source
                or meta.get("sft_frozen") is not True or meta.get("rlt_alpha") != 0.0
                or type(meta.get("steps")) is not int or meta["steps"] < 1):
            raise ValueError("Token source/frozen-training contract does not match current SFT")
        cfg = RLTokenConfig(**meta["config"])
        if cfg.num_rl_tokens != 1 or cfg.embed_dim != 2048 or cfg.input_dim != 2048:
            raise ValueError("Deployment token must produce one 2048-dimensional feature")
        tree = unflatten_dict({tuple(k.split("/")): jnp.asarray(archive[k]) for k in archive.files if k != "__metadata__"})
    if any(not np.isfinite(v).all() for v in jax.tree.leaves(tree)):
        raise ValueError("Nonfinite token weights")
    module = RLTokenModel(cfg)
    try:
        seq = tree["encoder"]["y_pos_enc"].shape[0]
        if seq != 768:
            raise ValueError("Current Base40k padded image-prefix length must be 768")
        expected = jax.eval_shape(lambda: module.init(jax.random.key(0),
            jnp.zeros((1, seq, cfg.input_dim)), jnp.ones((1, seq), dtype=bool), train=False))["params"]
        actual_flat, expected_flat = flatten_dict(tree), flatten_dict(expected)
        if actual_flat.keys() != expected_flat.keys() or any(actual_flat[k].shape != v.shape for k, v in expected_flat.items()):
            raise ValueError("Token parameter tree/shape mismatch")
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Invalid token parameter structure") from error
    return module, tree, meta


def physical_proprio(obs: dict) -> np.ndarray:
    result = np.concatenate([np.asarray(obs["observation/joint_position"]).reshape(-1),
                             np.asarray(obs["observation/gripper_position"]).reshape(-1)]).astype(np.float32)
    if result.shape != (8,) or not np.isfinite(result).all():
        raise ValueError("Expected physical model-input joints[7]+gripper[1]")
    return result


class FeaturePolicy:
    def __init__(self, base_policy, *, source: dict, token_checkpoint: Path | None = None,
                 shared_prefix_inference: bool = True):
        if base_policy._is_pytorch_model or base_policy._is_rtc_model:
            raise ValueError("RLT adapter requires the ordinary current JAX Base40k SFT")
        if (base_policy.metadata.get("initialization_model") != "pi05_base"
                or base_policy.metadata.get("action_horizon") != 50
                or base_policy.metadata.get("action_dim") != 8):
            raise ValueError("Base40k RLT requires the Base initializer and H50 x 8 contract")
        self.base = base_policy
        self.source = source
        self._extract = nnx_utils.module_jit(PrefixExtractor(base_policy._model).__call__)
        self.shared_prefix_inference = shared_prefix_inference
        self._sample_shared = nnx_utils.module_jit(SharedPrefixSampler(base_policy._model).__call__)
        self.token = self.params = self.token_metadata = None
        self.token_id = ""
        self._encode = None
        if token_checkpoint is not None:
            self.token, self.params, self.token_metadata = load_token(token_checkpoint, source)
            # Decoder is a Stage1 reconstruction aid. Deployment only needs
            # the encoder subtree; do not retain its unused GPU allocation.
            self.params = {"encoder": self.params["encoder"]}
            self.token_id = hashlib.sha256(Path(token_checkpoint).read_bytes()).hexdigest()
            self._encode = jax.jit(lambda p, x, m: self.token.apply({"params": p}, x, m, method="encode", train=False))
        self.metadata = {**base_policy.metadata, "rlt_features_ready": self.token is not None,
                         "rlt_feature_dim": 2048 if self.token is not None else 0,
                         "rlt_feature_kind": "post_transformer_image_prefix",
                         "rlt_source_id": source["id"], "rlt_protocol": "fr3_base40k_rlt_v1",
                         "rlt_config_name": CONFIG_NAME, "rlt_policy_family": "base40k_h50",
                         "rlt_token_id": self.token_id,
                         "rlt_shared_prefix_inference": self.token is not None and shared_prefix_inference,
                         "rlt_proprio_layout": "physical_model_joints7_j7_offset_applied_plus_measured_closed_fraction"}

    def observation(self, obs):
        raw, kwargs = self.base._prepare_rtc_kwargs(obs)
        if kwargs:
            raise ValueError("RTC is disabled for this integration")
        inputs = self.base._input_transform(jax.tree.map(lambda x: x, raw))
        batched = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], inputs)
        return model_lib.Observation.from_dict(batched)

    def extract(self, obs) -> tuple[np.ndarray, np.ndarray]:
        prefix, mask = self._extract(self.observation(obs))
        prefix, mask = np.asarray(prefix), np.asarray(mask)
        if prefix.ndim != 3 or prefix.shape[0] != 1 or prefix.shape[-1] != 2048 or not np.isfinite(prefix).all():
            raise ValueError("Invalid frozen-VLA image features")
        if mask.shape != prefix.shape[:2] or not mask.any():
            raise ValueError("Invalid image-prefix mask")
        return prefix, mask

    def infer(self, obs: dict, *, noise=None) -> dict:
        prefix = mask = None
        if self.token is not None and self.shared_prefix_inference:
            result, prefix, mask = self.infer_shared(obs, noise=noise)
        else:
            # Base-only and explicit legacy mode delegate the ordinary sampler.
            result = self.base.infer(obs, noise=noise)
        if np.asarray(result["actions"]).shape != (50, 8):
            raise ValueError("Current baseline must return H50 x 8")
        result["rlt_source_id"] = self.source["id"]
        result["rlt_token_id"] = self.token_id
        result["rlt_features_ready"] = self.token is not None
        result["proprio_raw"] = physical_proprio(obs)
        if self.token is not None:
            start = time.monotonic()
            if prefix is None:
                prefix, mask = self.extract(obs)
            z = np.asarray(self._encode(self.params, prefix, mask))[0].reshape(-1).astype(np.float32)
            if z.shape != (2048,) or not np.isfinite(z).all():
                raise ValueError("Invalid RLT feature")
            result["z_rl"] = z
            result["rlt_timing"] = {"feature_ms": (time.monotonic()-start)*1000}
        return result

    def infer_shared(self, obs: dict, *, noise=None):
        expected_space = self.base.metadata.get("action_space")
        if "action_space" in obs and expected_space is not None and obs["action_space"] != expected_space:
            raise ValueError("Observation action space differs from frozen SFT")
        raw, kwargs = self.base._prepare_rtc_kwargs(obs)
        if kwargs:
            raise ValueError("RTC is disabled for this integration")
        inputs = self.base._input_transform(jax.tree.map(lambda x: x, raw))
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], inputs)
        self.base._rng, sample_rng = jax.random.split(self.base._rng)
        sample_kwargs = dict(self.base._sample_kwargs)
        if noise is not None:
            noise = jnp.asarray(noise)
            if noise.ndim == 2:
                noise = noise[None, ...]
            sample_kwargs["noise"] = noise
        observation = model_lib.Observation.from_dict(inputs)
        started = time.monotonic()
        actions, prefix, mask = self._sample_shared(sample_rng, observation, **sample_kwargs)
        # Match the ordinary output transform exactly; the prefix remains on GPU.
        output = {"state": np.asarray(inputs["state"][0]), "actions": np.asarray(actions[0])}
        output = self.base._output_transform(output)
        output["policy_timing"] = {"infer_ms": (time.monotonic()-started)*1000}
        return output, prefix, mask


def load_feature_policy(checkpoint=DEFAULT_CHECKPOINT, dataset=DEFAULT_DATASET, token_checkpoint=None,
                        shared_prefix_inference=True):
    checkpoint, dataset = Path(checkpoint).resolve(strict=True), Path(dataset).resolve(strict=True)
    if checkpoint != DEFAULT_CHECKPOINT.resolve(strict=True):
        raise ValueError("Base40k RLT checkpoint must be the deployment-owned checkpoints/base40k/39999")
    if dataset != DEFAULT_DATASET.resolve(strict=True):
        raise ValueError("Base40k RLT dataset must be the deployment-owned converted dataset")
    if token_checkpoint is not None:
        token_checkpoint = owned_path(token_checkpoint, root=ROOT, must_exist=True)
    cfg = train_config.get_config(CONFIG_NAME)
    validate_saved_contract(checkpoint, dataset, cfg)
    base = policy_config.create_trained_policy(cfg, checkpoint)
    return FeaturePolicy(base, source=source_fingerprint(checkpoint), token_checkpoint=token_checkpoint,
                         shared_prefix_inference=shared_prefix_inference)
