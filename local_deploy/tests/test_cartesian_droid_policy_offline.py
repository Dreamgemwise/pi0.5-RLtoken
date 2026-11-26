"""Strict saved-contract checks without a GPU, network, robot or full model."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "cartesian_droid_checker", Path(__file__).resolve().parents[1] / "check_cartesian_droid_policy_offline.py"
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
    assets = tmp_path / "assets/pi05_fr3_cartesian_droid_h15" / checker.DATASET_ID
    metadata = {
        "action_space": "absolute_cartesian_pose",
        "base_frame": "fr3_link0",
        "target_frame": "fr3_link8",
        "orientation": "quaternion_xyzw",
        "dataset_observation_column": "observation.joint_state",
        "rtc_enabled": False,
        "initialization_model": "pi05_droid",
        "action_horizon": 15,
        "action_dim": 8,
        "gripper_convention": "closed_fraction",
        "training_recipe": "cartesian_droid_vision_full_action_full_language_lora40k",
        "image_lora_rank": 0,
        "image_lora_alpha": 16.0,
        "training_action_expert_full": True,
        "training_image_backbone_frozen": False,
        "training_image_encoder_full": True,
        "training_language_backbone_frozen": True,
        "joint7_input_offset_rad": float(checker.JOINT7_INPUT_OFFSET_RAD),
        "joint7_output_offset_rad": 0.0,
    }
    stats = {
        "norm_stats": {
            key: {field: [float(i + 1) for i in range(8)] for field in ["mean", "std", "q01", "q99"]}
            for key in ["state", "actions"]
        }
    }
    write_json(dataset / "meta/info.json", {"total_episodes": 123, "total_frames": 43210, "fps": 15})
    write_json(
        dataset / "conversion_report.json",
        {
            "action_space": "absolute_cartesian_pose",
            "base_frame": "fr3_link0",
            "target_frame": "fr3_link8",
            "position_units": "m",
            "original_joint_state_column": "observation.joint_state",
            "tool_transform_applied": False,
            "orientation": "normalized quaternion xyzw with within-episode sign continuity",
        },
    )
    write_json(assets / "norm_stats.json", stats)
    write_json(
        assets / "norm_stats_provenance.json",
        {
            "config_name": checker.CONFIG_NAME,
            "action_space": "absolute_cartesian_pose",
        "base_frame": "fr3_link0",
        "target_frame": "fr3_link8",
        "orientation": "quaternion_xyzw",
        "dataset_observation_column": "observation.joint_state",
            "action_units": ["m"] * 3 + ["quaternion_xyzw"] * 4 + ["closed_fraction"],
            "joint7_input_offset_rad": float(checker.JOINT7_INPUT_OFFSET_RAD),
            "joint7_output_offset_rad": 0.0,
            "action_horizon": 15,
            "action_vectors_including_horizon_padding": 43210 * 15,
            "fps": 15.0,
            "episodes": 123,
            "state_vectors": 43210,
            "stat_dimensions": 8,
            "model_action_dimensions_after_padding": 32,
            "norm_stats_sha256": checker.sha256(assets / "norm_stats.json"),
            "source_info_sha256": checker.sha256(dataset / "meta/info.json"),
            "conversion_report_sha256": checker.sha256(dataset / "conversion_report.json"),
        },
    )
    write_json(checkpoint / "assets" / checker.DATASET_ID / "norm_stats.json", stats)
    write_json(checkpoint / "assets/conversion_policy_metadata.json", metadata)
    write_json(checkpoint / "_CHECKPOINT_METADATA", {"commit_timestamp_nsecs": 123})
    manifest = checkpoint / "params/manifest.ocdbt"
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes(b"committed params")
    cfg = SimpleNamespace(
        policy_metadata=metadata,
        data=SimpleNamespace(
            repo_id=checker.DATASET_ID,
            assets=SimpleNamespace(asset_id=checker.DATASET_ID, assets_dir="assets/pi05_fr3_cartesian_droid_h15"),
        ),
    )
    return checkpoint, dataset, cfg, tmp_path


def validate(contract):
    checkpoint, dataset, cfg, repo = contract
    return checker.validate_saved_contract(checkpoint, dataset, cfg, repo=repo)


def test_joint_training_contract_accepts_saved_false_rtc_metadata(contract):
    report = validate(contract)
    assert report["all_training_metadata_fields_match"]
    assert report["normalization_arrays_match_configured_asset"]
    assert report["training_metadata_rtc_enabled"] is False


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("training_action_expert_full", False),
        ("training_image_backbone_frozen", True),
        ("training_recipe", "old_full_finetune"),
        ("image_lora_rank", 16),
        ("rtc_enabled", True),
        ("joint7_output_offset_rad", float(np.pi / 4)),
    ],
)
def test_rejects_mismatched_saved_training_metadata(contract, key, value):
    checkpoint = contract[0]
    p = checkpoint / "assets/conversion_policy_metadata.json"
    metadata = json.loads(p.read_text())
    metadata[key] = value
    write_json(p, metadata)
    with pytest.raises(ValueError, match="training metadata mismatch"):
        validate(contract)


def test_rejects_rtc_config_as_saved_training_contract(contract):
    contract[2].policy_metadata = {**contract[2].policy_metadata, "rtc_enabled": True}
    with pytest.raises(ValueError, match="ordinary training config"):
        validate(contract)


def test_rejects_cartesian_normalization_even_with_same_shape(contract):
    path = contract[0] / "assets" / checker.DATASET_ID / "norm_stats.json"
    stats = json.loads(path.read_text())
    stats["norm_stats"]["actions"]["mean"][0] = 0.45
    write_json(path, stats)
    with pytest.raises(ValueError, match="normalization differs"):
        validate(contract)


def test_rejects_changed_source_metadata_and_wrong_action_coordinates(contract):
    _checkpoint, dataset, cfg, repo = contract
    conversion = dataset / "conversion_report.json"
    value = json.loads(conversion.read_text())
    value["target_frame"] = "tool_tcp"
    write_json(conversion, value)
    with pytest.raises(ValueError, match="conversion report differs"):
        validate(contract)
    provenance_path = repo / cfg.data.assets.assets_dir / checker.DATASET_ID / "norm_stats_provenance.json"
    provenance = json.loads(provenance_path.read_text())
    provenance["conversion_report_sha256"] = checker.sha256(conversion)
    write_json(provenance_path, provenance)
    with pytest.raises(ValueError, match="absolute base-to-flange"):
        validate(contract)
    value["target_frame"] = "fr3_link8"
    write_json(conversion, value)
    provenance["conversion_report_sha256"] = checker.sha256(conversion)
    write_json(provenance_path, provenance)
    write_json(dataset / "meta/info.json", {"total_episodes": 1})
    with pytest.raises(ValueError, match="metadata differs"):
        validate(contract)


def test_joint_input_offset_does_not_modify_raw_hardware_targets():
    raw = np.array([0.1, 0.2, 0.3, -2.0, 0.1, 2.2, 1.3, 0.9375], np.float32)
    original = raw.copy()
    observed = checker.observed_joint_state(raw)
    np.testing.assert_array_equal(raw, original)
    np.testing.assert_array_equal(observed[:6], raw[:6])
    assert observed[6] == raw[6] - checker.JOINT7_INPUT_OFFSET_RAD
    assert observed[7] == raw[7]


@pytest.mark.parametrize("bad", [np.zeros((15, 32)), np.full((15, 8), np.nan)])
def test_both_sampling_modes_must_return_finite_15x8_targets(bad):
    with pytest.raises(ValueError, match=r"output (must be|contains)"):
        checker.validate_inference_outputs(np.zeros((15, 8)), bad)


def test_eighth_channel_is_an_active_gripper_target():
    ordinary = np.zeros((15, 8), np.float32)
    ordinary[:, 7] = np.linspace(0, 0.9375, 15)
    guided = ordinary.copy()
    guided[:, 7] = 0.9375
    checker.validate_inference_outputs(ordinary, guided)


def test_rejects_pi05_base_even_when_saved_metadata_matches_config(contract):
    checkpoint, _dataset, cfg, _repo = contract
    cfg.policy_metadata = {**cfg.policy_metadata, "initialization_model": "pi05_base"}
    write_json(checkpoint / "assets/conversion_policy_metadata.json", cfg.policy_metadata)
    with pytest.raises(ValueError, match="DROID initializer"):
        validate(contract)


def test_rejects_old_h50_norm_provenance(contract):
    _checkpoint, _dataset, cfg, repo = contract
    path = repo / cfg.data.assets.assets_dir / checker.DATASET_ID / "norm_stats_provenance.json"
    value = json.loads(path.read_text())
    value["action_horizon"] = 50
    write_json(path, value)
    with pytest.raises(ValueError, match="action_horizon"):
        validate(contract)


def test_rejects_filled_padding_convention_in_place_of_gripper(contract):
    checkpoint, _dataset, cfg, _repo = contract
    cfg.policy_metadata = {**cfg.policy_metadata, "gripper_convention": "zero_padding"}
    write_json(checkpoint / "assets/conversion_policy_metadata.json", cfg.policy_metadata)
    with pytest.raises(ValueError, match="raw joint inputs"):
        validate(contract)


def test_rejects_old_h50_policy_even_when_saved_metadata_matches_config(contract):
    checkpoint, _dataset, cfg, _repo = contract
    cfg.policy_metadata = {**cfg.policy_metadata, "action_horizon": 50}
    write_json(checkpoint / "assets/conversion_policy_metadata.json", cfg.policy_metadata)
    with pytest.raises(ValueError, match="15x8 absolute Cartesian targets"):
        validate(contract)


@pytest.mark.parametrize("key,value", [("config_name", "old_joint_run"), ("stat_dimensions", 7)])
def test_rejects_wrong_normalization_recipe_and_physical_dimensions(contract, key, value):
    _checkpoint, _dataset, cfg, repo = contract
    path = repo / cfg.data.assets.assets_dir / checker.DATASET_ID / "norm_stats_provenance.json"
    provenance = json.loads(path.read_text())
    provenance[key] = value
    write_json(path, provenance)
    with pytest.raises(ValueError, match=key):
        validate(contract)


def test_rejects_uncommitted_checkpoint_and_missing_parameter_manifest(contract):
    checkpoint = contract[0]
    commit = checkpoint / "_CHECKPOINT_METADATA"
    write_json(commit, {"commit_timestamp_nsecs": None})
    with pytest.raises(ValueError, match="not committed"):
        validate(contract)
    write_json(commit, {"commit_timestamp_nsecs": 123})
    (checkpoint / "params/manifest.ocdbt").unlink()
    with pytest.raises(ValueError, match="parameters are incomplete"):
        validate(contract)


@pytest.fixture
def recorded_labels():
    joints = np.array([[0, 0, 0, -2, 0, 2, 1.3, g] for g in [0, 0.9375, 0.9375]], np.float32)
    poses = np.array([[0.5, 0.1, 0.2 + i * 0.001, 0, 0, 0, 1, g]
                      for i, g in enumerate(joints[:, 7])], np.float32)
    actions = poses[[1, 2, 2]].copy()
    return joints, poses, actions


def test_recorded_inputs_are_joints_but_supervision_is_next_cartesian_pose(recorded_labels):
    checker.validate_recorded_labels(*recorded_labels)
    assert not np.array_equal(recorded_labels[0], recorded_labels[1])


@pytest.mark.parametrize("change", ["same_frame", "non_unit", "sign_flip", "wrong_gripper", "nonfinite"])
def test_rejects_invalid_recorded_cartesian_semantics(recorded_labels, change):
    joints, poses, actions = recorded_labels
    if change == "same_frame":
        actions = poses.copy()
    elif change == "non_unit":
        poses[:, 6] = 0.5
        actions = poses[[1, 2, 2]].copy()
    elif change == "sign_flip":
        poses[1, 3:7] *= -1
        actions = poses[[1, 2, 2]].copy()
    elif change == "wrong_gripper":
        joints[0, 7] = 0.5
    elif change == "nonfinite":
        actions[1, 0] = np.inf
    with pytest.raises(ValueError):
        checker.validate_recorded_labels(joints, poses, actions)


def test_predicted_quaternions_are_reported_without_silently_altering_model_targets():
    actions = np.zeros((15, 8), np.float32)
    actions[:, 6] = 2
    actions[8:, 6] = -2
    original = actions.copy()
    report = checker.quaternion_metrics(actions)
    assert report["norm_mean"] == 2
    assert report["max_abs_norm_deviation_from_one"] == 1
    assert report["minimum_adjacent_normalized_dot"] == -1
    assert report["adjacent_negative_dot_count"] == 1
    np.testing.assert_array_equal(actions, original)


def test_zero_quaternion_smoke_outputs_remain_finite_but_are_visible_in_report():
    actions = np.zeros((15, 8), np.float32)
    report = checker.quaternion_metrics(actions)
    assert report["near_zero_quaternions"] == 15
    assert report["minimum_adjacent_normalized_dot"] is None
    checker.validate_inference_outputs(actions, actions)
