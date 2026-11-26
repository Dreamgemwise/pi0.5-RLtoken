"""Small CPU checks for optional, checkpoint-compatible visual LoRA."""

import dataclasses

import flax.linen as nn
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import model as model_lib
from openpi.models import pi0_config
from openpi.models import siglip
from openpi.training import weight_loaders


class _OriginalMlp(nn.Module):
    @nn.compact
    def __call__(self, x):
        inits = {
            "kernel_init": nn.initializers.xavier_uniform(),
            "bias_init": nn.initializers.normal(stddev=1e-6),
        }
        x = nn.Dense(32, **inits)(x)
        x = nn.gelu(x)
        x = nn.Dropout(0.0)(x, deterministic=True)
        return nn.Dense(8, **inits)(x)


class _OriginalBlock(nn.Module):
    """The pre-adapter block's exact layer names and operations."""

    @nn.compact
    def __call__(self, x):
        y = nn.LayerNorm()(x)
        y = nn.MultiHeadDotProductAttention(
            num_heads=2, kernel_init=nn.initializers.xavier_uniform(), deterministic=True
        )(y, y)
        y = nn.Dropout(0.0)(y, deterministic=True)
        x = x + y
        y = nn.LayerNorm()(x)
        y = _OriginalMlp(name="MlpBlock_0")(y)
        y = nn.Dropout(0.0)(y, deterministic=True)
        return x + y


def _tiny_model(*, rank=0, scan=False, dtype="float32"):
    return siglip.Module(
        num_classes=8,
        width=16,
        depth=2,
        mlp_dim=32,
        num_heads=4,
        patch_size=(4, 4),
        pool_type="none",
        head_zeroinit=False,
        scan=scan,
        dtype_mm=dtype,
        image_lora_rank=rank,
        image_lora_alpha=16.0,
    )


def _flatten(tree):
    return flax.traverse_util.flatten_dict(tree, sep="/")


def test_disabled_visual_lora_preserves_original_block():
    x = jax.random.normal(jax.random.key(0), (2, 3, 8))
    key = jax.random.key(1)
    original = _OriginalBlock()
    disabled = siglip.Encoder1DBlock(mlp_dim=32, num_heads=2)
    old_params = original.init(key, x)["params"]
    new_params = disabled.init(key, x)["params"]
    old_flat, new_flat = _flatten(old_params), _flatten(new_params)
    assert old_flat.keys() == new_flat.keys()
    for name in old_flat:
        np.testing.assert_array_equal(old_flat[name], new_flat[name])
    np.testing.assert_array_equal(
        original.apply({"params": old_params}, x), disabled.apply({"params": new_params}, x)[0]
    )


@pytest.mark.parametrize("scan", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_visual_lora_retains_base_keys_shapes_and_initial_output(scan, dtype, monkeypatch):
    images = jax.random.normal(jax.random.key(2), (1, 8, 8, 3))
    key = jax.random.key(3)
    base = _tiny_model(scan=scan, dtype=dtype)
    adapted = _tiny_model(rank=2, scan=scan, dtype=dtype)
    base_params = base.init(key, images)["params"]
    adapted_params = adapted.init(key, images)["params"]
    base_flat, adapted_flat = _flatten(base_params), _flatten(adapted_params)
    extra = set(adapted_flat) - set(base_flat)
    assert extra
    assert all("/lora/" in name for name in extra)
    # six projections (q/k/v/out + two MLPs), each with A and B per block.
    assert len(extra) == 12 * (1 if scan else 2)
    for name, value in base_flat.items():
        np.testing.assert_array_equal(value, adapted_flat[name])
    for name in extra:
        if name.endswith("lora_b"):
            np.testing.assert_array_equal(adapted_flat[name], jnp.zeros_like(adapted_flat[name]))
    # Exercise the official-base loader's missing-adapter merge without I/O.
    monkeypatch.setattr(model_lib, "restore_params", lambda path, restore_type: base_params)
    monkeypatch.setattr(weight_loaders.download, "maybe_download", lambda path: path)
    merged = weight_loaders.CheckpointWeightLoader("unused-test-base").load(adapted_params)
    assert set(_flatten(merged)) == set(adapted_flat)
    for name, value in base_flat.items():
        np.testing.assert_array_equal(value, _flatten(merged)[name])
    base_output = base.apply({"params": base_params}, images)[0]
    adapted_output = adapted.apply({"params": merged}, images)[0]
    np.testing.assert_allclose(
        np.asarray(base_output, dtype=np.float32), np.asarray(adapted_output, dtype=np.float32), rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize("scan", [False, True])
def test_visual_adapters_receive_gradients_and_can_update_without_base_changes(scan):
    images = jax.random.normal(jax.random.key(4), (1, 8, 8, 3))
    model = _tiny_model(rank=2, scan=scan)
    params = model.init(jax.random.key(5), images)["params"]
    target = jax.random.normal(jax.random.key(6), (1, 4, 8))

    def loss(p):
        return jnp.mean(jnp.square(model.apply({"params": p}, images)[0] - target))

    grads = _flatten(jax.grad(loss)(params))
    flat = _flatten(params)
    b_grads = {name: value for name, value in grads.items() if name.endswith("/lora/lora_b")}
    assert len(b_grads) == 6 * (1 if scan else 2)
    assert all(
        np.isfinite(np.asarray(value)).all() and np.linalg.norm(np.asarray(value)) > 0 for value in b_grads.values()
    )
    updated = {name: value - 0.01 * grads[name] if "/lora/" in name else value for name, value in flat.items()}
    for name in flat:
        if "/lora/" not in name:
            np.testing.assert_array_equal(flat[name], updated[name])
    updated_params = flax.traverse_util.unflatten_dict(updated, sep="/")
    before = model.apply({"params": params}, images)[0]
    after = model.apply({"params": updated_params}, images)[0]
    assert np.max(np.abs(np.asarray(after - before))) > 1e-7
    # A's first gradient is zero with zero B, but becomes trainable once B moves.
    next_grads = _flatten(jax.grad(loss)(updated_params))
    assert any(
        np.linalg.norm(np.asarray(value)) > 0 for name, value in next_grads.items() if name.endswith("/lora/lora_a")
    )


@pytest.mark.parametrize(
    "kwargs",
    [{"image_lora_rank": -1}, {"image_lora_rank": 1.5}, {"image_lora_alpha": 0}, {"image_lora_alpha": float("nan")}],
)
def test_visual_adapter_configuration_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError, match="image_lora_"):
        pi0_config.Pi0Config(**kwargs)


def test_visual_adapter_configuration_round_trip_and_legacy_defaults():
    original = pi0_config.Pi0Config(pi05=True)
    assert original.image_lora_rank == 0
    adapted = dataclasses.replace(original, image_lora_rank=16, image_lora_alpha=16.0)
    assert adapted.image_lora_rank == 16
    assert adapted.image_lora_alpha == 16.0
