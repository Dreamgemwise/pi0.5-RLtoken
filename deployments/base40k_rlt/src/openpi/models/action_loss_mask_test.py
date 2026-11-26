from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi import transforms
from openpi.models import model as model_lib
from openpi.models.pi0 import Pi0
from openpi.models.pi0 import masked_action_mse


@pytest.mark.parametrize("physical_dim", [8, 14])
def test_padding_dimensions_do_not_dilute_action_error(physical_dim):
    target = jnp.zeros((1, 3, 32))
    prediction = target.at[:, :, :physical_dim].set(2.0)
    mask = np.zeros((1, 3, 32), dtype=np.bool_)
    mask[:, :, :physical_dim] = True
    np.testing.assert_array_equal(masked_action_mse(prediction, target, mask), 4.0)
    np.testing.assert_allclose(masked_action_mse(prediction, target), 4 * physical_dim / 32)


def test_episode_padding_has_zero_loss_and_zero_gradient():
    target = jnp.zeros((1, 3, 32))
    prediction = jnp.ones((1, 3, 32))
    mask = np.zeros((1, 3, 32), dtype=np.bool_)
    mask[:, :2, :8] = True
    loss = masked_action_mse(prediction, target, mask)
    np.testing.assert_array_equal(loss, [[1, 1, 0]])
    valid_rows = np.any(mask, axis=-1)
    average = jnp.sum(loss * valid_rows) / jnp.maximum(jnp.sum(valid_rows), 1)
    assert float(average) == 1.0
    gradient = jax.grad(lambda value: masked_action_mse(value, target, mask).sum())(prediction)
    np.testing.assert_array_equal(np.asarray(gradient)[:, 2, :], 0)
    np.testing.assert_array_equal(np.asarray(gradient)[:, :, 8:], 0)
    assert np.all(np.asarray(gradient)[:, :2, :8] != 0)


def test_observation_keeps_mask_through_mapping_and_image_preprocessing():
    mask = np.zeros((1, 3, 32), dtype=np.bool_)
    mask[:, :2, :8] = True
    data = {
        "image": {key: np.zeros((1, 224, 224, 3), dtype=np.uint8) for key in model_lib.IMAGE_KEYS},
        "image_mask": {key: np.ones(1, dtype=np.bool_) for key in model_lib.IMAGE_KEYS},
        "state": np.zeros((1, 32), dtype=np.float32),
        "action_loss_mask": mask,
    }
    observation = model_lib.Observation.from_dict(data)
    np.testing.assert_array_equal(observation.action_loss_mask, mask)
    np.testing.assert_array_equal(observation.to_dict()["action_loss_mask"], mask)
    prepared = model_lib.preprocess_observation(None, observation, train=False)
    np.testing.assert_array_equal(prepared.action_loss_mask, mask)
    data.pop("action_loss_mask")
    assert model_lib.Observation.from_dict(data).action_loss_mask is None


def test_flow_compute_loss_consumes_transform_mask():
    # Exercise the real Pi0.compute_loss path with an inexpensive zero-output
    # action network, retaining its actual noise generation and preprocessing.
    steps, dimensions = 3, 32
    transformed = transforms.MakeActionLossMask(dimensions)(
        {"actions": np.zeros((steps, 8), dtype=np.float32), "action_is_pad": np.array([False, False, True])}
    )
    mask = transformed["action_loss_mask"][None]
    observation = model_lib.Observation(
        images={key: jnp.zeros((1, 224, 224, 3)) for key in model_lib.IMAGE_KEYS},
        image_masks={key: jnp.ones(1, dtype=jnp.bool_) for key in model_lib.IMAGE_KEYS},
        state=jnp.zeros((1, dimensions)),
        action_loss_mask=jnp.asarray(mask),
    )
    fake = SimpleNamespace(
        action_horizon=steps,
        embed_prefix=lambda _obs: (jnp.zeros((1, 1, 2)), jnp.ones((1, 1), dtype=jnp.bool_), jnp.zeros(1, dtype=jnp.bool_)),
        embed_suffix=lambda _obs, _actions, _time: (
            jnp.zeros((1, steps, 2)), jnp.ones((1, steps), dtype=jnp.bool_), jnp.zeros(steps, dtype=jnp.bool_), None
        ),
        PaliGemma=SimpleNamespace(llm=lambda *_args, **_kwargs: ((None, jnp.zeros((1, steps, dimensions))), None)),
        action_out_proj=lambda value: value,
    )
    actions = jnp.zeros((1, steps, dimensions)).at[:, :, 8:].set(10000.0)
    key = jax.random.key(7)
    actual = Pi0.compute_loss(fake, key, observation, actions)
    _, noise_key, _ = jax.random.split(key, 3)
    noise = jax.random.normal(noise_key, actions.shape)
    expected = np.zeros((1, steps))
    expected[:, :2] = np.mean(np.asarray(noise[:, :2, :8]) ** 2, axis=-1)
    np.testing.assert_allclose(actual, expected, rtol=1e-6)


def test_horizon_change_does_not_change_parameter_shapes():
    import flax.nnx as nnx

    from openpi.models.pi0_config import Pi0Config

    options = dict(pi05=True, action_dim=32, paligemma_variant="dummy", action_expert_variant="dummy")
    parameters = []
    for horizon in (16, 50):
        abstract = nnx.eval_shape(Pi0Config(action_horizon=horizon, **options).create, jax.random.key(0))
        parameters.append({key: value.value.shape for key, value in nnx.state(abstract, nnx.Param).flat_state().items()})
    assert parameters[0] == parameters[1]
