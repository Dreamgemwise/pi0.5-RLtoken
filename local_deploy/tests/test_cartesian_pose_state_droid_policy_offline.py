"""Offline pose-state contracts: no JAX/model/GPU/network/robot allocation."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "cartesian_pose_state_checker",
    Path(__file__).resolve().parents[1] / "check_cartesian_pose_state_droid_policy_offline.py",
)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


@pytest.fixture
def contract(tmp_path):
    dataset = tmp_path / "datasets" / checker.DATASET_ID
    checkpoint = tmp_path / "checkpoint/1"
    assets = tmp_path / checker.ASSETS_ROOT / checker.DATASET_ID
    metadata = {
        "action_space": "absolute_cartesian_pose",
        "initialization_model": "pi05_droid",
        "rtc_enabled": False,
        "base_frame": "fr3_link0",
        "target_frame": "fr3_link8",
        "orientation": "quaternion_xyzw",
        "action_horizon": 15,
        "action_dim": 8,
        "wire_action_dim": 8,
        "model_action_dim": 32,
        "state_dim": 8,
        "observation_state": "cartesian_pose_plus_gripper",
        "dataset_observation_column": "observation.state",
        "state_layout": "xyz_quaternion_xyzw_gripper_closed_fraction",
        "state_base_frame": "fr3_link0",
        "state_target_frame": "fr3_link8",
        "state_position_units": "m",
        "state_orientation": "quaternion_xyzw",
        "state_pose_kind": "nominal_model_base_to_flange_fk",
        "state_gripper_convention": "closed_fraction",
        "policy_observation_pose_key": "observation/cartesian_pose",
        "policy_observation_gripper_key": "observation/gripper_position",
        "joint7_input_offset_rad": 0.0,
        "joint7_output_offset_rad": 0.0,
        "gripper_convention": "closed_fraction",
        "tool_transform_applied": False,
        "training_recipe": "cartesian_pose_state_droid_vision_full_action_full_language_lora_40k",
        "training_image_encoder_full": True,
        "training_action_expert_full": True,
        "training_language_backbone_frozen": True,
        "image_lora_rank": 0,
    }
    stats = {
        "norm_stats": {
            key: {field: [float(i) for i in range(8)] for field in ("mean", "std", "q01", "q99")}
            for key in ("state", "actions")
        }
    }
    conversion = {
        "action_space": "absolute_cartesian_pose",
        "base_frame": "fr3_link0",
        "target_frame": "fr3_link8",
        "position_units": "m",
        "tool_transform_applied": False,
        "orientation": "normalized quaternion xyzw with within-episode sign continuity",
        "action_rule": "action[t]=Cartesian state[t+1]; final action holds final state",
        "pose_kind": "nominal FK from raw hardware joints; not measured historical TCP",
    }
    write_json(dataset / "meta/info.json", {"total_episodes": 123, "total_frames": 43210, "fps": 15})
    write_json(dataset / "meta/episodes.jsonl", {"episode_index": 109})
    write_json(dataset / "conversion_report.json", conversion)
    write_json(assets / "norm_stats.json", stats)
    write_json(
        assets / "norm_stats_provenance.json",
        {
            "config_name": checker.CONFIG_NAME,
            "action_space": "absolute_cartesian_pose",
            "observation_state": "cartesian_pose_plus_gripper",
            "dataset_observation_column": "observation.state",
            "state_layout": "xyz_quaternion_xyzw_gripper_closed_fraction",
            "state_dim": 8,
            "state_base_frame": "fr3_link0",
            "state_target_frame": "fr3_link8",
            "state_position_units": "m",
            "state_orientation": "quaternion_xyzw",
            "state_pose_kind": "nominal_model_base_to_flange_fk",
            "state_gripper_convention": "closed_fraction",
            "pose_kind": "nominal_model_base_to_flange_fk",
            "conversion_pose_kind": conversion["pose_kind"],
            "base_frame": "fr3_link0",
            "target_frame": "fr3_link8",
            "tool_transform_applied": False,
            "state_components": checker.POSE_NAMES,
            "state_units": checker.POSE_UNITS,
            "action_components": checker.POSE_NAMES,
            "action_units": checker.POSE_UNITS,
            "joint7_input_offset_rad": 0.0,
            "joint7_output_offset_rad": 0.0,
            "action_horizon": 15,
            "fps": 15,
            "episodes": 123,
            "state_vectors": 43210,
            "action_vectors_including_horizon_padding": 648150,
            "stat_dimensions": 8,
            "model_action_dimensions_after_padding": 32,
            "norm_stats_sha256": checker.sha256(assets / "norm_stats.json"),
            "source_info_sha256": checker.sha256(dataset / "meta/info.json"),
            "source_episodes_sha256": checker.sha256(dataset / "meta/episodes.jsonl"),
            "conversion_report_sha256": checker.sha256(dataset / "conversion_report.json"),
        },
    )
    write_json(checkpoint / "assets" / checker.DATASET_ID / "norm_stats.json", stats)
    write_json(checkpoint / "assets/conversion_policy_metadata.json", metadata)
    write_json(checkpoint / "_CHECKPOINT_METADATA", {"commit_timestamp_nsecs": 123})
    manifest = checkpoint / "params/manifest.ocdbt"
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes(b"committed parameters")
    cfg = SimpleNamespace(
        policy_metadata=metadata,
        data=SimpleNamespace(
            repo_id=checker.DATASET_ID,
            assets=SimpleNamespace(asset_id=checker.DATASET_ID, assets_dir=checker.ASSETS_ROOT),
        ),
    )
    return checkpoint, dataset, cfg, tmp_path


def validate(contract):
    checkpoint, dataset, cfg, repo = contract
    return checker.validate_saved_contract(checkpoint, dataset, cfg, repo=repo)


def test_accepts_only_matching_ordinary_pose_state_saved_contract(contract):
    report = validate(contract)
    assert report["all_training_metadata_fields_match"]
    assert report["normalization_arrays_match_configured_asset"]
    assert report["training_metadata_rtc_enabled"] is False


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("rtc_enabled", True),
        ("dataset_observation_column", "observation.joint_state"),
        ("joint7_input_offset_rad", np.pi / 4),
        ("state_orientation", "quaternion_wxyz"),
        ("state_target_frame", "tool_tcp"),
        ("initialization_model", "pi05_base"),
        ("wire_action_dim", 32),
        ("action_horizon", 50),
    ],
)
def test_rejects_wrong_config_even_when_saved_metadata_matches(contract, key, value):
    checkpoint, _dataset, cfg, _repo = contract
    cfg.policy_metadata = {**cfg.policy_metadata, key: value}
    write_json(checkpoint / "assets/conversion_policy_metadata.json", cfg.policy_metadata)
    with pytest.raises(ValueError, match="Wrong ordinary pose-state training contract"):
        validate(contract)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("dataset_observation_column", "observation.joint_state"),
        ("training_image_encoder_full", False),
        ("training_action_expert_full", False),
        ("image_lora_rank", 16),
    ],
)
def test_rejects_old_or_differently_trained_saved_checkpoint(contract, key, value):
    path = contract[0] / "assets/conversion_policy_metadata.json"
    metadata = json.loads(path.read_text())
    metadata[key] = value
    write_json(path, metadata)
    with pytest.raises(ValueError, match="Checkpoint training metadata mismatch"):
        validate(contract)


def test_rejects_joint_statistics_with_the_same_eight_channel_shape(contract):
    path = contract[0] / "assets" / checker.DATASET_ID / "norm_stats.json"
    stats = json.loads(path.read_text())
    stats["norm_stats"]["state"]["mean"][6] -= np.pi / 4
    write_json(path, stats)
    with pytest.raises(ValueError, match=r"normalization differs: state\.mean"):
        validate(contract)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("dataset_observation_column", "observation.joint_state"),
        ("joint7_input_offset_rad", np.pi / 4),
        ("config_name", "old_joint_observation_recipe"),
        ("action_horizon", 50),
        ("state_pose_kind", "measured_tcp"),
        ("state_orientation", "quaternion_wxyz"),
    ],
)
def test_rejects_incompatible_norm_provenance(contract, key, value):
    path = contract[3] / checker.ASSETS_ROOT / checker.DATASET_ID / "norm_stats_provenance.json"
    provenance = json.loads(path.read_text())
    provenance[key] = value
    write_json(path, provenance)
    with pytest.raises(ValueError, match=f"Normalization convention mismatch: {key}"):
        validate(contract)


def test_rejects_dataset_mutation_or_uncommitted_checkpoint(contract):
    checkpoint, dataset, _cfg, _repo = contract
    write_json(checkpoint / "_CHECKPOINT_METADATA", {"commit_timestamp_nsecs": None})
    with pytest.raises(ValueError, match="not committed"):
        validate(contract)
    write_json(checkpoint / "_CHECKPOINT_METADATA", {"commit_timestamp_nsecs": 123})
    write_json(dataset / "meta/episodes.jsonl", {"episode_index": 0})
    with pytest.raises(ValueError, match="Dataset differs"):
        validate(contract)


def test_public_observation_preserves_cartesian_pose_without_joint7_offset():
    pose = np.array([0.5, 0.1, 0.2, 0, 0, 0, 1, 0.9375], np.float32)
    original = pose.copy()
    image = np.zeros((16, 16, 3), np.uint8)
    observation = checker.pose_observation(pose, image, image, "insert red into green")
    np.testing.assert_array_equal(observation["observation/cartesian_pose"], pose[:7])
    np.testing.assert_array_equal(observation["observation/gripper_position"], pose[7:])
    np.testing.assert_array_equal(pose, original)
    assert "observation/joint_position" not in observation
    assert observation["observation/cartesian_pose"][6] == 1.0
    observation["observation/cartesian_pose"][0] = -1
    np.testing.assert_array_equal(pose, original)


def test_next_frame_supervision_is_distinct_from_current_pose_input():
    poses = np.array([[0.5, 0.1, 0.2 + 0.001 * i, 0, 0, 0, 1, g] for i, g in enumerate([0, 0.5, 0.9375])], np.float32)
    checker.validate_recorded_labels(poses, poses[[1, 2, 2]].copy())
    with pytest.raises(ValueError, match="next-frame poses"):
        checker.validate_recorded_labels(poses, poses.copy())


@pytest.mark.parametrize("bad", [np.zeros((15, 32)), np.zeros((50, 8)), np.full((15, 8), np.nan)])
def test_requires_finite_h15_wire8_inference(bad):
    with pytest.raises(ValueError, match=r"output (must be|contains)"):
        checker.validate_inference_output(bad)


def test_smoke_preserves_raw_predictions_and_reports_quaternion_quality():
    actions = np.zeros((15, 8), np.float32)
    actions[:, 6] = 2
    actions[:, 7] = np.linspace(0, 0.9375, 15)
    original = actions.copy()
    checker.validate_inference_output(actions)
    assert checker.quaternion_metrics(actions)["norm_mean"] == 2
    np.testing.assert_array_equal(actions, original)
