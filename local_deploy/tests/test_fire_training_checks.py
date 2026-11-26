# ruff: noqa: PLC0415
"""Reject incompatible FIRe geometry, labels, wire padding and saved contracts."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

DEPLOY = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, DEPLOY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


checker = load("check_fire_policy_offline")


def anchor():
    return np.array([0.5, 0.1, 0.3, 1.0, 0.0, 0.0, 0.0])


def wire_actions():
    actions = np.zeros((15, 8))
    actions[:, 6] = 0.9375
    return actions


def test_native_prediction_decodes_against_one_anchor_without_accumulation():
    native = wire_actions()
    native[:, 0] = 1
    decoded = checker.validate_prediction(native, anchor())
    np.testing.assert_allclose(decoded[:, 0], 0.55)
    np.testing.assert_allclose(decoded[:, 1:3], np.tile(anchor()[1:3], (15, 1)))


def test_local_translation_rotates_with_the_anchor_and_crosses_euler_wrap():
    pose = anchor()
    pose[3:] = Rotation.from_euler("z", 179, degrees=True).as_quat()[[3, 0, 1, 2]]
    native = wire_actions()
    native[:, 0] = 1
    native[:, 5] = np.deg2rad(5)
    decoded = checker.validate_prediction(native, pose)
    expected = pose[:3] + Rotation.from_quat(pose[[4, 5, 6, 3]]).apply([0.05, 0, 0])
    np.testing.assert_allclose(decoded[:, :3], np.tile(expected, (15, 1)), atol=1e-8)


@pytest.mark.parametrize("shape", [(15, 6), (15, 7), (16, 8), (50, 8), (15, 32), (8,)])
def test_wrong_action_contract_cannot_pass_reload(shape):
    with pytest.raises(ValueError, match="15x8"):
        checker.validate_prediction(np.zeros(shape), anchor())


@pytest.mark.parametrize("channel", [0, 5, 6, 7])
def test_nonfinite_prediction_cannot_pass_reload(channel):
    actions = wire_actions()
    actions[2, channel] = np.nan
    with pytest.raises(ValueError, match="finite"):
        checker.validate_prediction(actions, anchor())


def test_wire_zero_padding_is_checked_independently_of_finiteness():
    actions = wire_actions()
    actions[4, 7] = 1e-12
    with pytest.raises(ValueError, match="zero padding"):
        checker.validate_prediction(actions, anchor())


@pytest.mark.parametrize("gripper", [-0.1, 1.1])
def test_out_of_range_served_gripper_is_rejected(gripper):
    actions = wire_actions()
    actions[0, 6] = gripper
    with pytest.raises(ValueError, match="closed fraction"):
        checker.validate_prediction(actions, anchor())


def test_metadata_comparison_does_not_treat_bool_as_numeric():
    assert checker.equal_metadata(0.05, 0.05)
    assert not checker.equal_metadata(True, 1.0)  # noqa: FBT003
    assert not checker.equal_metadata(1, True)  # noqa: FBT003


def test_labels_reject_world_delta_and_incorrect_future_offset():
    sys.path.insert(0, str(DEPLOY))
    verifier = load("verify_fire_training_inputs")
    from openpi.policies.fr3_fire_policy import relative_pose_si

    state = np.zeros((3, 9), np.float32)
    state[:, 3:7] = Rotation.from_euler("z", 90, degrees=True).as_quat()[[3, 0, 1, 2]]
    state[:, 0] = [0.1, 0.2, 0.3]
    target = np.concatenate([state[1:, :7], state[-1:, :7]])
    target_gripper = np.array([[0], [0.9375], [0.9375]], np.float32)
    action = np.concatenate([relative_pose_si(state[:, :7], target), target_gripper, np.zeros((3, 1))], axis=1).astype(
        np.float32
    )
    verifier.validate_labels(state, target, target_gripper, action)
    with pytest.raises(ValueError, match="not next absolute pose"):
        verifier.validate_labels(state, state[:, :7], target_gripper, action)
    wrong = action.copy()
    wrong[:, :3] = target[:, :3] - state[:, :3]
    with pytest.raises(ValueError, match="SI audit delta"):
        verifier.validate_labels(state, target, target_gripper, wrong)
    for channel in [6, 7]:
        wrong = action.copy()
        wrong[0, channel] += 0.01
        with pytest.raises(ValueError, match="gripper/zero padding"):
            verifier.validate_labels(state, target, target_gripper, wrong)


def contract_fixture(tmp_path):
    repo = tmp_path / "repo"
    dataset = repo / "datasets" / checker.DATASET_ID
    configured = repo / "assets" / "fire" / checker.DATASET_ID
    checkpoint = repo / "checkpoints" / "smoke" / "1"
    saved = checkpoint / "assets" / checker.DATASET_ID
    for p in [dataset / "meta", configured, saved, checkpoint / "params"]:
        p.mkdir(parents=True, exist_ok=True)
    metadata = {
        "action_space": "fire_eef_relative_pose_delta_gripper",
        "action_dim": 7,
        "wire_action_dim": 8,
        "model_action_dim": 32,
        "action_horizon": 15,
        "gripper_action_included": True,
        "last_output_padding_zero": True,
        "padding_dimensions_excluded_from_loss": True,
        "initialization_model": "pi05_droid",
    }

    def write(p, v):
        return p.write_text(json.dumps(v))

    write(checkpoint / "assets/conversion_policy_metadata.json", metadata)
    write(checkpoint / "_CHECKPOINT_METADATA", {"commit_timestamp_nsecs": 42})
    (checkpoint / "params/manifest.ocdbt").write_bytes(b"manifest")
    write(dataset / "meta/info.json", {"total_episodes": 123})
    write(dataset / "conversion_report.json", {"phase": "all"})
    norms = {
        "norm_stats": {
            name: {field: [0.0] * dimension for field in ["mean", "std", "q01", "q99"]}
            for name, dimension in [("state", 9), ("actions", 7)]
        }
    }
    for p in [configured, saved]:
        write(p / "norm_stats.json", norms)
    provenance = {
        "config_name": checker.CONFIG_NAME,
        "action_horizon": 15,
        "action_dimensions": 7,
        "observation_dimensions": 9,
        "native_translation_scale_m": 0.05,
        "action_sequence_key": "target.eef_pose",
        "action_sequence_keys": ["target.eef_pose", "target.gripper_position"],
        "gripper_sequence_key": "target.gripper_position",
        "zero_padding_column": 7,
        "padding_dimensions_excluded_from_norm": True,
        "wire_action_dimensions": 8,
        "gripper_action_trained": True,
        "norm_stats_sha256": checker.sha256(configured / "norm_stats.json"),
        "source_info_sha256": checker.sha256(dataset / "meta/info.json"),
        "conversion_report_sha256": checker.sha256(dataset / "conversion_report.json"),
    }
    write(configured / "norm_stats_provenance.json", provenance)
    cfg = SimpleNamespace(
        policy_metadata=metadata,
        data=SimpleNamespace(assets=SimpleNamespace(asset_id=checker.DATASET_ID, assets_dir="assets/fire")),
    )
    return repo, dataset, checkpoint, cfg


def test_saved_contract_requires_seven_dimensional_norm_and_both_future_columns(tmp_path):
    repo, dataset, checkpoint, cfg = contract_fixture(tmp_path)
    result = checker.validate_saved_contract(checkpoint, dataset, cfg, repo=repo)
    assert result["all_config_metadata_fields_match"]
    norm = checkpoint / "assets" / checker.DATASET_ID / "norm_stats.json"
    value = json.loads(norm.read_text())
    value["norm_stats"]["actions"]["mean"] = [0.0] * 6
    norm.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="normalization"):
        checker.validate_saved_contract(checkpoint, dataset, cfg, repo=repo)


def test_old_six_dimensional_metadata_cannot_load_as_seven_dimensional(tmp_path):
    repo, dataset, checkpoint, cfg = contract_fixture(tmp_path)
    path = checkpoint / "assets/conversion_policy_metadata.json"
    value = json.loads(path.read_text())
    value["action_dim"] = 6
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="metadata mismatch"):
        checker.validate_saved_contract(checkpoint, dataset, cfg, repo=repo)
