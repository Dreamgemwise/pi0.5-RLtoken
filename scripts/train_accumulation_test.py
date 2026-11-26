"""CPU checks for optimizer-update semantics of gradient accumulation."""

import dataclasses
import functools

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import model as model_lib
from openpi.training import config as config_lib
from openpi.training import optimizer as optimizer_lib
from openpi.training import utils as training_utils

from scripts import train


class TinyPolicy(model_lib.BaseModel):
    def __init__(self):
        super().__init__(action_dim=1, action_horizon=1, max_token_len=1)
        self.kernel = nnx.Param(jnp.array([[0.2], [-0.3]], dtype=jnp.float32))

    def compute_loss(self, rng, observation, actions, *, train=False):
        prediction = observation.state @ self.kernel.value
        return jnp.square(prediction - actions[..., 0])

    def sample_actions(self, rng, observation, **kwargs):
        return (observation.state @ self.kernel.value)[..., None]


def _state(config):
    model = TinyPolicy()
    graphdef, params = nnx.split(model)
    tx = train.create_training_optimizer(config)
    return training_utils.TrainState(
        step=jnp.asarray(0, dtype=jnp.int32),
        params=params,
        model_def=graphdef,
        opt_state=tx.init(params.filter(config.trainable_filter)),
        tx=tx,
        ema_decay=config.ema_decay,
        ema_params=params if config.ema_decay is not None else None,
    )


def _batch(x, y):
    observation = model_lib.Observation(images={}, image_masks={}, state=jnp.asarray(x, dtype=jnp.float32))
    return observation, jnp.asarray(y, dtype=jnp.float32)[:, None, None]


@pytest.mark.parametrize("ema_decay", [None, 0.8])
def test_accumulated_microbatches_equal_one_average_gradient_adam_update(ema_decay):
    config = dataclasses.replace(
        config_lib.get_config("debug"),
        freeze_filter=nnx.Nothing,
        gradient_accumulation_steps=16,
        optimizer=optimizer_lib.AdamW(clip_gradient_norm=0.2),
        ema_decay=ema_decay,
    )
    generator = np.random.default_rng(7)
    x = generator.normal(size=(16, 2)).astype(np.float32)
    y = generator.normal(size=16).astype(np.float32)
    accumulated = _state(config)
    original = accumulated.params.to_pure_dict()
    original_ema = None if ema_decay is None else accumulated.ema_params.to_pure_dict()
    rng = jax.random.key(3)
    for index in range(16):
        accumulated, accumulated_info = train.train_step(config, rng, accumulated, _batch(x[index:index + 1], y[index:index + 1]))
        if index < 15:
            assert int(accumulated.step) == 0
            np.testing.assert_array_equal(accumulated.params.to_pure_dict()["kernel"], original["kernel"])
            if ema_decay is not None:
                np.testing.assert_array_equal(
                    accumulated.ema_params.to_pure_dict()["kernel"], original_ema["kernel"]
                )
    assert int(accumulated.step) == 1
    assert int(accumulated.opt_state.mini_step) == 0
    assert int(accumulated.opt_state.gradient_step) == 1
    single_config = dataclasses.replace(config, gradient_accumulation_steps=1)
    reference, reference_info = train.train_step(single_config, rng, _state(single_config), _batch(x, y))
    np.testing.assert_allclose(
        accumulated.params.to_pure_dict()["kernel"], reference.params.to_pure_dict()["kernel"], atol=1e-7, rtol=1e-6
    )
    np.testing.assert_allclose(accumulated_info["grad_norm"], reference_info["grad_norm"], rtol=1e-6)
    # Adam moments and counters must match too; matching first-step parameter
    # signs alone would not prove that gradients were averaged before Adam.
    for actual, expected in zip(
        jax.tree.leaves(accumulated.opt_state.inner_opt_state), jax.tree.leaves(reference.opt_state), strict=True
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
    if ema_decay is not None:
        np.testing.assert_allclose(
            accumulated.ema_params.to_pure_dict()["kernel"],
            reference.ema_params.to_pure_dict()["kernel"],
            atol=1e-7,
        )


def test_default_configs_keep_single_batch_optimizer_path():
    old = config_lib.get_config("pi05_fr3_red_block_123eps_vlm_lora_action_full")
    assert old.gradient_accumulation_steps == 1
    assert old.checkpoint_max_to_keep == 100
    assert not hasattr(train.create_training_optimizer(old).init({"x": jnp.ones(1)}), "mini_step")


def test_jitted_accumulation_advances_optimizer_step_only_at_boundary():
    config = dataclasses.replace(
        config_lib.get_config("debug"), freeze_filter=nnx.Nothing, gradient_accumulation_steps=2, ema_decay=None
    )
    step = jax.jit(functools.partial(train.train_step, config))
    state = _state(config)
    rng = jax.random.key(4)
    batch = _batch(np.array([[1.0, 2.0]]), np.array([0.4]))
    state, _ = step(rng, state, batch)
    assert int(state.step) == 0
    state, _ = step(rng, state, batch)
    assert int(state.step) == 1


@pytest.mark.parametrize("kwargs", [{"gradient_accumulation_steps": 0}, {"checkpoint_max_to_keep": 0}])
def test_invalid_update_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        dataclasses.replace(config_lib.get_config("debug"), **kwargs)
