import numpy as np

from openpi.policies.fr3_cartesian_policy import FR3CartesianRepack, JOINT7_INPUT_OFFSET_RAD
from openpi.training import config


def test_cartesian_export_uses_retained_joints_as_observation():
    joints = np.array([0.2, -0.3, 0.4, -2.1, 0.1, 2.2, 1.3, 0.9375], dtype=np.float32)
    pose = np.array([0.5, 0.1, 0.3, 0.8, -0.5, 0.1, 0.3, 0.9375], dtype=np.float32)
    action = np.tile(pose, (50, 1))
    padding = np.zeros(50, dtype=bool)
    padding[-2:] = True
    sample = {
        "observation.joint_state": joints,
        "observation.state": pose,
        "observation.images.exterior_image_1_left": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation.images.wrist_image_left": np.zeros((224, 224, 3), dtype=np.uint8),
        "action": action,
        "action_is_pad": padding,
        "prompt": "Insert the red block into the green block",
    }
    result = FR3CartesianRepack()(sample)
    np.testing.assert_array_equal(result["observation/joint_position"][:6], joints[:6])
    assert result["observation/joint_position"][6] == joints[6] - JOINT7_INPUT_OFFSET_RAD
    np.testing.assert_array_equal(result["actions"], action)
    np.testing.assert_array_equal(result["action_is_pad"], padding)
    # The repack must not mutate the retained raw measurements.
    assert joints[6] == np.float32(1.3)


def test_server_cartesian_recipe_is_separate_from_joint_position():
    cfg = config.get_config("pi05_fr3_insert_cartesian_flange_server")
    assert cfg.batch_size == 8
    assert cfg.gradient_accumulation_steps == 1
    assert cfg.num_train_steps == 20_000
    assert cfg.model.action_horizon == 50 and cfg.model.action_dim == 32
    assert cfg.model.paligemma_variant == "gemma_2b_lora"
    assert cfg.model.action_expert_variant == "gemma_300m"
    assert isinstance(cfg.data, config.LeRobotFR3CartesianDataConfig)
    assert "cartesian_flange" in cfg.data.assets.assets_dir
    assert cfg.policy_metadata["action_space"] == "absolute_cartesian_pose"
    assert cfg.policy_metadata["dataset_observation_column"] == "observation.joint_state"
    assert cfg.policy_metadata["training_image_encoder_frozen"] is False
