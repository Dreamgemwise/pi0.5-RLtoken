"""CPU-only checks for action-space and RTC continuation contracts."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi import transforms
from openpi.policies.policy import Policy
from openpi.rtc import sampler
from openpi.rtc.validation import validate_rtc_request
from openpi.shared.normalize import NormStats


def test_physical_prefix_uses_action_stats_then_zero_padding():
    low = np.arange(8, dtype=np.float32) * 10 + 1
    high = low + 2
    stats = NormStats(mean=low + 1, std=np.ones(8), q01=low, q99=high)
    policy = object.__new__(Policy)
    policy._is_rtc_model = True
    policy._model = SimpleNamespace(action_horizon=50, action_dim=32)
    policy._metadata = {"action_dim": 8}
    policy._sample_kwargs = {"execute_horizon": 15}
    policy._rtc_action_normalizer = transforms.Normalize({"actions": stats}, use_quantiles=True)
    physical = np.stack([low, high])
    inputs, kwargs = policy._prepare_rtc_kwargs(
        {"state": np.zeros(8), "prev_action_chunk": physical, "inference_delay": 2}
    )
    assert set(inputs) == {"state"}
    normalized = kwargs["prev_action_chunk"]
    assert normalized.shape == (50, 32)
    np.testing.assert_array_equal(normalized[:, 8:], 0)
    np.testing.assert_allclose(normalized[0, :8], -1, atol=2e-6)
    np.testing.assert_allclose(normalized[1:, :8], 1, atol=2e-6)
    restored = transforms.Unnormalize({"actions": stats}, use_quantiles=True)({"actions": normalized})["actions"]
    np.testing.assert_allclose(restored[0, :8], physical[0], atol=3e-6)
    np.testing.assert_allclose(restored[1:, :8], np.repeat(physical[1:], 49, axis=0), atol=3e-6)
    assert kwargs["rtc_action_dims"] == 8
    assert kwargs["inference_delay"] == 2
    assert kwargs["execute_horizon"] == 15


@pytest.mark.parametrize(
    "chunk,delay",
    [(np.zeros((50, 32)), 0), (np.zeros((0, 8)), 0), (np.full((50, 8), np.nan), 0),
     (np.zeros((50, 8)), 1.5), (np.zeros((50, 8)), -1)],
)
def test_invalid_prefix_or_time_request_is_rejected(chunk, delay):
    with pytest.raises(ValueError):
        validate_rtc_request(
            chunk, action_horizon=50, physical_action_dim=8, inference_delay=delay, execute_horizon=15
        )


def test_disabled_guidance_matches_plain_flow():
    noise = jnp.ones((1, 5, 10))
    velocity = lambda x, _time: 0.5 * x
    plain = sampler.integrate_flow(velocity, noise, num_steps=10)
    disabled = sampler.integrate_flow(
        velocity, noise, num_steps=10, previous=jnp.zeros_like(noise), enable_rtc=False
    )
    np.testing.assert_array_equal(disabled, plain)


def test_guidance_compiles_with_static_schedule_and_dynamic_delay():
    zero_velocity = lambda x, _time: jnp.zeros_like(x)
    sample = jax.jit(
        lambda noise, previous, delay, schedule: sampler.integrate_flow(
            zero_velocity, noise, previous=previous, inference_delay=delay,
            execute_horizon=3, prefix_attention_schedule=schedule,
        ),
        static_argnames=("schedule",),
    )
    result = sample(jnp.zeros((1, 5, 32)), jnp.ones((1, 5, 32)), jnp.asarray(1), "exp")
    assert np.isfinite(result).all()
    assert np.any(np.asarray(result)[:, :3, :8] != 0)
    np.testing.assert_array_equal(np.asarray(result)[:, :, 8:], 0)


def test_guidance_changes_only_prefix_and_physical_dimensions():
    noise = jnp.zeros((1, 5, 10))
    previous = jnp.ones_like(noise)
    zero_velocity = lambda x, _time: jnp.zeros_like(x)
    actual = sampler.integrate_flow(
        zero_velocity,
        noise,
        previous=previous,
        num_steps=10,
        inference_delay=1,
        execute_horizon=3,
        rtc_action_dims=8,
        max_guidance_weight=0.3,
    )
    actual = np.asarray(actual)
    assert np.all(actual[:, :3, :8] > 0)
    assert np.all(actual[:, :3, :8] < 1)
    np.testing.assert_array_equal(actual[:, 3:, :], 0)
    np.testing.assert_array_equal(actual[:, :, 8:], 0)


def test_prefix_schedule_is_front_weighted_and_finite():
    weights = np.asarray(sampler.get_prefix_weights(2, 15, 50, "exp"))
    assert np.isfinite(weights).all()
    assert np.all(np.diff(weights) <= 0)
    np.testing.assert_array_equal(weights[:2], 1)
    np.testing.assert_array_equal(weights[15:], 0)


def test_rtc_config_preserves_parameter_shapes():
    import flax.nnx as nnx

    from openpi.models.pi0_config import Pi0Config
    from openpi.models.rtc_config import Pi0RTCConfig

    options = dict(pi05=True, action_horizon=50, action_dim=32,
                   paligemma_variant="dummy", action_expert_variant="dummy")
    base = nnx.eval_shape(Pi0Config(**options).create, jax.random.key(0))
    rtc = nnx.eval_shape(Pi0RTCConfig(**options).create, jax.random.key(0))
    base_params = nnx.state(base, nnx.Param).flat_state()
    rtc_params = nnx.state(rtc, nnx.Param).flat_state()
    assert base_params.keys() == rtc_params.keys()
    assert {key: value.value.shape for key, value in base_params.items()} == {
        key: value.value.shape for key, value in rtc_params.items()
    }
