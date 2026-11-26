"""Strict saved-contract checks without a GPU, network, robot or full model."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "position_lora40k_checker", Path(__file__).resolve().parents[1] / "check_position_lora40k_policy_offline.py"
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
    assets = tmp_path / "assets/position" / checker.DATASET_ID
    metadata = {
        "action_space": "joint_position",
        "rtc_enabled": False,
        "initialization_model": "pi05_base",
        "training_recipe": "joint_language_image_lora40k",
        "image_lora_rank": 16,
        "image_lora_alpha": 16.0,
        "training_action_expert_full": True,
        "training_image_backbone_frozen": True,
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
            "action_space": "absolute_joint_position",
            "joint_coordinate_convention": "raw_hardware_joints_rad",
            "joint7_output_offset_rad": 0.0,
        },
    )
    write_json(assets / "norm_stats.json", stats)
    write_json(
        assets / "norm_stats_provenance.json",
        {
            "action_space": "joint_position",
            "action_units": ["rad"] * 7 + ["closed_fraction"],
            "joint7_input_offset_rad": float(checker.JOINT7_INPUT_OFFSET_RAD),
            "joint7_output_offset_rad": 0.0,
            "action_horizon": 50,
            "fps": 15.0,
            "episodes": 123,
            "state_vectors": 43210,
            "norm_stats_sha256": checker.sha256(assets / "norm_stats.json"),
            "source_info_sha256": checker.sha256(dataset / "meta/info.json"),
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
            assets=SimpleNamespace(asset_id=checker.DATASET_ID, assets_dir="assets/position"),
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
        ("training_image_backbone_frozen", False),
        ("training_recipe", "old_full_finetune"),
        ("image_lora_rank", 0),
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
    _checkpoint, dataset, _cfg, _repo = contract
    conversion = dataset / "conversion_report.json"
    value = json.loads(conversion.read_text())
    value["joint_coordinate_convention"] = "model_j7_offset"
    write_json(conversion, value)
    with pytest.raises(ValueError, match="raw hardware joint targets"):
        validate(contract)
    value["joint_coordinate_convention"] = "raw_hardware_joints_rad"
    write_json(conversion, value)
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


@pytest.mark.parametrize("bad", [np.zeros((50, 32)), np.full((50, 8), np.nan)])
def test_both_sampling_modes_must_return_finite_50x8_targets(bad):
    with pytest.raises(ValueError, match=r"output (must be|contains)"):
        checker.validate_inference_outputs(np.zeros((50, 8)), bad)
