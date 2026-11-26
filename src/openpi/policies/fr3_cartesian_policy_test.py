"""Keep Cartesian-state and joint-state observations separate end to end."""

import flax.nnx as nnx
import numpy as np
import pytest

from openpi import transforms
from openpi.models import model as model_lib
from openpi.models import tokenizer as tokenizer_lib
from openpi.policies import fr3_cartesian_policy
from openpi.training import config

POSE_CONFIG = "pi05_fr3_insert_cartesian_pose_state_droid_vision_full_action_full_language_lora_40k"
JOINT_CONFIG = "pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k"


def _sample():
    state = np.array([0.4, -0.1, 0.3, 0, 0, np.sin(0.2), np.cos(0.2), 0.9375], dtype=np.float32)
    actions = np.tile(state, (15, 1))
    actions[:, 0] += np.linspace(0.001, 0.015, 15, dtype=np.float32)
    return {
        "observation.state": state,
        "observation.joint_state": np.array([0.2, -0.3, 0.4, -2.1, 0.1, 2.2, 1.3, 0.9375], dtype=np.float32),
        "observation.images.exterior_image_1_left": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation.images.wrist_image_left": np.ones((224, 224, 3), dtype=np.uint8),
        "action": actions,
        "action_is_pad": np.array([False] * 13 + [True] * 2),
        "prompt": "Insert the red block into the green block",
    }


def test_pose_state_uses_exported_pose_without_joint_seven_offset():
    sample = _sample()
    original = sample["observation.state"].copy()
    # A pose-state dataset does not need the retained joint observation column.
    del sample["observation.joint_state"]
    repacked = fr3_cartesian_policy.FR3CartesianPoseStateRepack()(sample)
    assert "observation/joint_position" not in repacked
    inputs = fr3_cartesian_policy.FR3CartesianPoseStateInputs(model_lib.ModelType.PI05)(repacked)
    np.testing.assert_array_equal(inputs["state"], original)
    np.testing.assert_array_equal(inputs["actions"], sample["action"])
    np.testing.assert_array_equal(inputs["action_is_pad"], sample["action_is_pad"])
    np.testing.assert_array_equal(sample["observation.state"], original)
    assert inputs["state"].dtype == np.float32
    assert inputs["image_mask"] == {
        "base_0_rgb": True,
        "left_wrist_0_rgb": True,
        "right_wrist_0_rgb": False,
    }
    np.testing.assert_array_equal(inputs["image"]["left_wrist_0_rgb"], 1)
    np.testing.assert_array_equal(inputs["image"]["right_wrist_0_rgb"], 0)


@pytest.mark.parametrize("mutation", ["short", "long", "nan", "zero_quaternion", "quaternion_norm", "gripper"])
def test_pose_state_rejects_invalid_observation_layout(mutation):
    sample = _sample()
    state = sample["observation.state"]
    if mutation == "short":
        sample["observation.state"] = state[:7]
    elif mutation == "long":
        sample["observation.state"] = np.append(state, 0)
    elif mutation == "nan":
        state[0] = np.nan
    elif mutation == "zero_quaternion":
        state[3:7] = 0
    elif mutation == "quaternion_norm":
        state[3:7] *= 0.5
    else:
        state[7] = 80
    with pytest.raises(ValueError, match="Cartesian"):
        fr3_cartesian_policy.FR3CartesianPoseStateRepack()(sample)


def test_pose_serving_inputs_require_explicit_cartesian_pose_key():
    joint_inputs = fr3_cartesian_policy.FR3CartesianRepack()(_sample())
    with pytest.raises(KeyError, match="observation/cartesian_pose"):
        fr3_cartesian_policy.FR3CartesianPoseStateInputs(model_lib.ModelType.PI05)(joint_inputs)


def test_old_joint_state_configuration_and_offset_remain_unchanged():
    sample = _sample()
    raw_joints = sample["observation.joint_state"].copy()
    repacked = fr3_cartesian_policy.FR3CartesianRepack()(sample)
    np.testing.assert_array_equal(repacked["observation/joint_position"][:6], raw_joints[:6])
    assert repacked["observation/joint_position"][6] == (raw_joints[6] - fr3_cartesian_policy.JOINT7_INPUT_OFFSET_RAD)
    np.testing.assert_array_equal(sample["observation.joint_state"], raw_joints)
    old = config.get_config(JOINT_CONFIG)
    new = config.get_config(POSE_CONFIG)
    assert isinstance(old.data, config.LeRobotFR3CartesianDataConfig)
    assert old.policy_metadata["observation_state"] == "joint_position_plus_gripper"
    assert old.policy_metadata["dataset_observation_column"] == "observation.joint_state"
    assert old.policy_metadata["joint7_input_offset_rad"] == float(fr3_cartesian_policy.JOINT7_INPUT_OFFSET_RAD)
    assert old.data.assets.assets_dir == "assets/pi05_fr3_cartesian_droid_h15"
    assert old.data.assets.assets_dir != new.data.assets.assets_dir


def test_pose_training_pipeline_preserves_eight_physical_channels_and_padding_mask(monkeypatch, tmp_path):
    observed_tokenizer_states = []

    class OfflineTokenizer:
        def __init__(self, max_len):
            self.max_len = max_len

        def tokenize(self, _prompt, state):
            observed_tokenizer_states.append(state.copy())
            return np.zeros(self.max_len, dtype=np.int32), np.ones(self.max_len, dtype=np.bool_)

    # Exercise the real factory, image transforms, state tokenization, loss mask,
    # and padding without fetching a tokenizer or normalization file.
    monkeypatch.setattr(tokenizer_lib, "PaligemmaTokenizer", OfflineTokenizer)
    monkeypatch.setattr(config.DataConfigFactory, "_load_norm_stats", lambda *_args: None)
    cfg = config.get_config(POSE_CONFIG)
    data = cfg.data.create(tmp_path, cfg.model)
    sample = _sample()
    result = transforms.compose(
        [
            *data.repack_transforms.inputs,
            *data.data_transforms.inputs,
            *data.model_transforms.inputs,
        ]
    )(sample)
    assert data.action_sequence_keys == ("action",)
    assert data.prompt_from_task is True
    np.testing.assert_array_equal(observed_tokenizer_states, [sample["observation.state"]])
    np.testing.assert_array_equal(result["state"][:8], sample["observation.state"])
    np.testing.assert_array_equal(result["state"][8:], 0)
    assert result["actions"].shape == (15, 32)
    np.testing.assert_array_equal(result["actions"][:, :8], sample["action"])
    np.testing.assert_array_equal(result["actions"][:, 8:], 0)
    assert np.all(result["action_loss_mask"][:13, :8])
    assert not np.any(result["action_loss_mask"][13:])
    assert not np.any(result["action_loss_mask"][:, 8:])
    output = transforms.compose(data.data_transforms.outputs)(result)
    assert output["actions"].shape == (15, 8)
    np.testing.assert_array_equal(output["actions"], sample["action"])


def test_pose_training_is_independent_droid_40k_with_full_vision_and_action():
    cfg = config.get_config(POSE_CONFIG)
    assert isinstance(cfg.data, config.LeRobotFR3CartesianPoseStateDataConfig)
    assert cfg.data.repo_id == "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
    assert cfg.data.assets.assets_dir == "assets/pi05_fr3_cartesian_pose_state_droid_h15"
    assert cfg.weight_loader.params_path == "models/pi05_droid/params"
    assert cfg.num_train_steps == cfg.lr_schedule.decay_steps == 40_000
    assert cfg.model.pi05 is True
    assert (cfg.model.action_horizon, cfg.model.action_dim) == (15, 32)
    assert cfg.model.paligemma_variant == "gemma_2b_lora"
    assert cfg.model.action_expert_variant == "gemma_300m"
    assert cfg.model.image_lora_rank == 0
    meta = cfg.policy_metadata
    assert meta["observation_state"] == "cartesian_pose_plus_gripper"
    assert meta["dataset_observation_column"] == "observation.state"
    assert meta["state_base_frame"] == "fr3_link0"
    assert meta["state_target_frame"] == "fr3_link8"
    assert meta["state_position_units"] == "m"
    assert meta["state_orientation"] == "quaternion_xyzw"
    assert meta["state_gripper_convention"] == "closed_fraction"
    assert meta["state_dim"] == meta["wire_action_dim"] == meta["action_dim"] == 8
    assert meta["model_action_dim"] == 32
    assert meta["action_horizon"] == 15
    assert meta["joint7_input_offset_rad"] == meta["joint7_output_offset_rad"] == 0
    assert meta["training_image_encoder_full"] is True
    assert meta["training_language_backbone_frozen"] is True
    assert meta["training_action_expert_full"] is True

    frozen = nnx.filterlib.to_predicate(cfg.freeze_filter)
    expected = {
        "PaliGemma/img/Transformer/encoderblock/Dense_0/kernel": False,
        "PaliGemma/llm/layers/attn/q_einsum/w": True,
        "PaliGemma/llm/layers/attn/q_einsum/lora_a": False,
        "PaliGemma/llm/layers/attn/q_einsum_1/w": False,
        "action_out_proj/kernel": False,
    }
    for path, is_frozen in expected.items():
        assert frozen(tuple(path.split("/")), None) is is_frozen, path
