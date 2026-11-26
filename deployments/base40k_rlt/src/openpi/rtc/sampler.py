"""RTC-guided flow sampling, adapted from tea_mem for the local FR3 Pi0 model."""

import einops
import jax
import jax.numpy as jnp

from openpi.models import model as _model
from openpi.models.pi0 import make_attn_mask


def get_prefix_weights(start, end, total: int, schedule: str = "exp"):
    start = jnp.minimum(jnp.asarray(start), jnp.asarray(end))
    end = jnp.asarray(end)
    indices = jnp.arange(total)
    if schedule == "ones":
        weights = jnp.ones(total)
    elif schedule == "zeros":
        weights = (indices < start).astype(jnp.float32)
    elif schedule in {"linear", "exp"}:
        weights = jnp.clip((start - 1 - indices) / jnp.maximum(end - start + 1, 1) + 1, 0, 1)
        if schedule == "exp":
            weights = weights * jnp.expm1(weights) / jnp.expm1(jnp.asarray(1.0))
    else:
        raise ValueError(f"Unsupported prefix schedule: {schedule}")
    return jnp.where(indices >= end, 0.0, weights)


def integrate_flow(
    velocity,
    noise,
    *,
    num_steps=10,
    previous=None,
    inference_delay=0,
    execute_horizon=15,
    enable_rtc=True,
    mask_prefix_delay=False,
    prefix_attention_schedule="exp",
    max_guidance_weight=0.3,
    rtc_action_dims=8,
):
    """Integrate a denoising field; previous is already normalized and padded."""
    dt = -1.0 / num_steps

    def keep_sampling(carry):
        return carry[1] >= -dt / 2

    def base_step(carry):
        x_t, time = carry
        return x_t + dt * velocity(x_t, time), time + dt

    def run_base(initial_noise):
        return jax.lax.while_loop(keep_sampling, base_step, (initial_noise, jnp.asarray(1.0)))[0]

    if previous is None:
        return run_base(noise)

    previous = jnp.asarray(previous)
    if previous.ndim == 2:
        previous = previous[None]
    previous = jnp.broadcast_to(previous, noise.shape)
    horizon = noise.shape[-2]
    delay = jnp.clip(jnp.asarray(inference_delay, dtype=jnp.int32), 0, horizon)
    execute_horizon = jnp.clip(jnp.asarray(execute_horizon, dtype=jnp.int32), 1, horizon)
    dim_mask = (jnp.arange(noise.shape[-1]) < rtc_action_dims)[None, None, :]
    prefix_weights = get_prefix_weights(delay, execute_horizon, horizon, prefix_attention_schedule)[None, :, None]

    def rtc_step(carry):
        x_t, time = carry
        replace_mask = (jnp.arange(horizon) < delay)[None, :, None] & dim_mask
        x_input = jnp.where(jnp.asarray(mask_prefix_delay) & replace_mask, previous, x_t)

        def denoiser(x_local):
            local_velocity = velocity(x_local, time)
            return x_local - time * local_velocity, local_velocity

        x_target, vjp_fun, local_velocity = jax.vjp(denoiser, x_input, has_aux=True)
        error = (previous - x_target) * prefix_weights * dim_mask
        correction = vjp_fun(error)[0]
        tau = jnp.clip(1.0 - time, 1e-3, 1.0)
        one_minus_tau = jnp.maximum(1.0 - tau, 1e-3)
        inv_r2 = (one_minus_tau**2 + tau**2) / one_minus_tau**2
        coefficient = jnp.nan_to_num(one_minus_tau / tau, posinf=max_guidance_weight)
        weight = jnp.minimum(coefficient * inv_r2, max_guidance_weight)
        guided_velocity = jnp.nan_to_num(local_velocity - weight * correction * dim_mask)
        return x_input + dt * guided_velocity, time + dt

    def run_rtc(initial_noise):
        return jax.lax.while_loop(keep_sampling, rtc_step, (initial_noise, jnp.asarray(1.0)))[0]

    return jax.lax.cond(jnp.asarray(enable_rtc), run_rtc, run_base, noise)


def sample_actions(model, rng, observation, *, noise=None, **kwargs):
    observation = _model.preprocess_observation(None, observation, train=False)
    batch_size = observation.state.shape[0]
    if noise is None:
        noise = jax.random.normal(rng, (batch_size, model.action_horizon, model.action_dim))
    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(observation)
    prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = model.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

    def velocity(x_t, time):
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(
            observation, x_t, jnp.broadcast_to(time, batch_size)
        )
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_to_suffix = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([prefix_to_suffix, suffix_attn_mask], axis=-1)
        suffix_positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        (_, suffix_out), _ = model.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attn_mask,
            positions=suffix_positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )
        return model.action_out_proj(suffix_out[:, -model.action_horizon :])

    previous = kwargs.pop("prev_action_chunk", None)
    return integrate_flow(velocity, noise, previous=previous, **kwargs)
