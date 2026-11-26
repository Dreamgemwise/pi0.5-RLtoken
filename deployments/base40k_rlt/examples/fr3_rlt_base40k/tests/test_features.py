from __future__ import annotations
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.fr3_rlt_base40k.feature_policy import FeaturePolicy, load_token, physical_proprio, save_token, source_fingerprint
from examples.fr3_rlt_base40k.rl_token import RLTokenConfig, RLTokenModel
from examples.fr3_rlt_base40k.stage1 import checked_cache


class FakeBase:
    _is_pytorch_model = False
    _is_rtc_model = False
    _model = None
    metadata = {"action_horizon": 50, "action_dim": 8, "initialization_model": "pi05_base"}

    def infer(self, obs, noise=None):
        return {"actions": np.asarray(noise[:, :8], dtype=np.float32)}


def observation():
    return {"observation/joint_position": np.arange(7, dtype=np.float32),
            "observation/gripper_position": np.array([.2], dtype=np.float32)}


def test_base_only_is_exact_and_does_not_fake_features():
    policy = FeaturePolicy(FakeBase(), source={"id": "test"})
    noise = np.random.default_rng(1).normal(size=(50, 32)).astype(np.float32)
    result = policy.infer(observation(), noise=noise)
    np.testing.assert_array_equal(result["actions"], noise[:, :8])
    assert not policy.metadata["rlt_features_ready"]
    assert not result["rlt_features_ready"] and "z_rl" not in result
    np.testing.assert_array_equal(result["proprio_raw"], np.r_[np.arange(7), np.float32(.2)])


def test_physical_proprio_rejects_missing_or_bad_state():
    with pytest.raises(ValueError):
        physical_proprio({"observation/joint_position": [1, 2], "observation/gripper_position": [0]})
    obs = observation()
    obs["observation/joint_position"][1] = np.nan
    with pytest.raises(ValueError):
        physical_proprio(obs)


def test_token_gradients_mask_and_loss_decrease(tmp_path):
    cfg = RLTokenConfig(input_dim=16, embed_dim=16, num_heads=4, num_layers=1, mlp_ratio=2)
    model = RLTokenModel(cfg)
    x = jax.random.normal(jax.random.key(8), (2, 8, 16))
    mask = jnp.array([[True]*6+[False]*2]*2)
    params = model.init(jax.random.key(1), x, mask, train=False)["params"]
    loss_fn = lambda p, values: model.apply({"params": p}, values, mask, train=False)[0]
    before = float(loss_fn(params, x))
    changed = x.at[:, 6:].set(1e4)
    assert np.isclose(before, float(loss_fn(params, changed)), atol=1e-5)
    optimizer = optax.adam(1e-3)
    state = optimizer.init(params)

    @jax.jit
    def update(p, s):
        value, grads = jax.value_and_grad(loss_fn)(p, x)
        changes, s = optimizer.update(grads, s, p)
        return optax.apply_updates(p, changes), s, value, optax.global_norm(grads)

    for _ in range(8):
        params, state, loss, grad = update(params, state)
    assert np.isfinite(float(grad)) and float(grad) > 0
    assert float(loss_fn(params, x)) < before
    path = tmp_path / "token.npz"
    save_token(path, params, cfg, source={"id": "sft"}, steps=8, metrics={"loss": float(loss)})
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["__metadata__"]))
        assert meta["sft_frozen"] and meta["steps"] == 8
        assert all(not key.startswith("vla/") for key in archive.files)
    with pytest.raises(ValueError, match="source"):
        load_token(path, {"id": "different"})
    with pytest.raises(ValueError, match="2048"):
        load_token(path, {"id": "sft"})


def test_untrained_bundle_cannot_claim_ready(tmp_path):
    with pytest.raises(ValueError, match="training update"):
        save_token(tmp_path / "token.npz", {"a": jnp.zeros(1)}, RLTokenConfig(), source={}, steps=0, metrics={})


def test_wrong_parameter_structure_is_rejected_before_service(tmp_path):
    path = tmp_path / "invalid.npz"
    save_token(path, {"encoder": {"y_pos_enc": jnp.zeros((768, 2048))}},
               RLTokenConfig(input_dim=2048, embed_dim=2048), source={"id": "correct"}, steps=1, metrics={})
    with pytest.raises(ValueError, match="tree/shape"):
        load_token(path, {"id": "correct"})


def test_cache_requires_episode_disjoint_holdout(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"format": "fr3_base40k_h50_feature_cache_v1", "source": {"config": "pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k", "id": "test"}, "records": [
        {"episode": 1, "split": "train"}, {"episode": 1, "split": "validation"}]}))
    with pytest.raises(ValueError, match="disjoint"):
        checked_cache(path)


def test_source_binds_checkpoint_manifest_and_stats(tmp_path):
    files = ["params/manifest.ocdbt", "assets/conversion_policy_metadata.json",
             "assets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange/norm_stats.json"]
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    first = source_fingerprint(tmp_path)
    (tmp_path / files[-1]).write_text("changed norm")
    assert source_fingerprint(tmp_path)["id"] != first["id"]
