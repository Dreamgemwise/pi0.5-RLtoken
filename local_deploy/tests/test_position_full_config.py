"""Verify the full-parameter experiment without allocating model tensors."""

import flax.nnx as nnx
import jax.numpy as jnp
import numpy as np

from openpi.training import config


def test_full_training_is_not_the_existing_lora_experiment():
    full = config.get_config("pi05_fr3_insert_joint_position_full_server")
    existing = config.get_config("pi05_fr3_insert_joint_position_server")
    assert existing.model.paligemma_variant == "gemma_2b_lora"
    assert existing.num_train_steps == 20_000
    assert full.model.pi05 and full.model.paligemma_variant == "gemma_2b"
    assert full.model.action_expert_variant == "gemma_300m"
    assert full.freeze_filter is nnx.Nothing
    assert full.num_train_steps == 40_000
    assert full.batch_size * full.gradient_accumulation_steps == 16
    assert full.ema_decay is None
    # The entire model, including image and both language/action branches,
    # must pass the real optimizer's trainable filter.
    trainable = nnx.filterlib.to_predicate(full.trainable_filter)
    frozen = nnx.filterlib.to_predicate(full.freeze_filter)
    leaf = nnx.Param(jnp.zeros((), dtype=jnp.float32))
    for path in [("PaliGemma", "img", "embedding"),
                 ("PaliGemma", "llm", "layers", "attn", "q_einsum"),
                 ("PaliGemma", "llm", "layers_1", "attn", "q_einsum"),
                 ("action_in_proj", "kernel")]:
        assert trainable(path, leaf)
        assert not frozen(path, leaf)


def test_full_training_preserves_position_dataset_and_coordinates():
    full = config.get_config("pi05_fr3_insert_joint_position_full_server")
    existing = config.get_config("pi05_fr3_insert_joint_position_server")
    assert full.data == existing.data
    assert full.weight_loader.params_path == "models/pi05_base/params"
    assert full.model.action_horizon == 50 and full.model.action_dim == 32
    metadata = full.policy_metadata
    assert metadata["action_space"] == "joint_position"
    assert metadata["action_dim"] == 8 and metadata["action_horizon"] == 50
    assert metadata["policy_dt"] == 1 / 15
    assert metadata["joint7_input_offset_rad"] == existing.policy_metadata["joint7_input_offset_rad"]
    assert metadata["joint7_output_offset_rad"] == 0
    assert metadata["initialization_model"] == "pi05_base"
    assert metadata["training_uses_lora"] is False


def test_full_training_lr_reaches_end_at_40k_total_updates():
    full = config.get_config("pi05_fr3_insert_joint_position_full_server")
    schedule = full.lr_schedule.create()
    np.testing.assert_allclose(float(schedule(2_000)), 5e-5, rtol=1e-6)
    np.testing.assert_allclose(float(schedule(40_000)), 5e-6, rtol=1e-6)
    assert float(schedule(20_000)) > 5e-6


def test_full_rtc_has_the_same_non_lora_parameter_configuration():
    full = config.get_config("pi05_fr3_insert_joint_position_full_server")
    rtc = config.get_config("pi05_fr3_insert_joint_position_full_rtc")
    assert rtc.model.paligemma_variant == full.model.paligemma_variant == "gemma_2b"
    assert rtc.model.action_expert_variant == full.model.action_expert_variant
    assert rtc.model.action_horizon == full.model.action_horizon
    assert rtc.data == full.data
    assert rtc.policy_metadata == {**full.policy_metadata, "rtc_enabled": True}
