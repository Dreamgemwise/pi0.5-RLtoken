"""Guard the pose-state contract against accidental reuse of joint statistics."""

import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compute_cartesian_pose_state_norm_stats as norm_script
import verify_cartesian_pose_state_droid_training_inputs as verifier


def poses():
    return np.array(
        [[0.4, 0.1, 0.3, 0, 0, 0, 1, 0], [0.5, 0.2, 0.4, 0, 0, 0, 1, 0.9375], [0.6, 0.3, 0.5, 0, 0, 0, 1, 0.9375]],
        np.float32,
    )


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "data").mkdir()
    feature = {"dtype": "float32", "shape": [8], "names": list(norm_script.POSE_NAMES)}
    info = {
        "features": {"observation.state": feature, "action": feature},
        "fps": 15,
        "total_episodes": 1,
        "total_frames": 3,
        "chunks_size": 1000,
        "data_path": "data/episode_{episode_index:06d}.parquet",
    }
    conversion = {
        "action_space": "absolute_cartesian_pose",
        "base_frame": "fr3_link0",
        "target_frame": "fr3_link8",
        "position_units": "m",
        "orientation": "normalized quaternion xyzw with within-episode sign continuity",
        "tool_transform_applied": False,
        "input_joint_convention": "raw hardware radians; no model joint7 offset",
        "action_rule": "action[t]=Cartesian state[t+1]; final action holds final state",
        "original_joint_state_column": "observation.joint_state",
        "episodes": 1,
        "frames": 3,
        "fps": 15,
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "conversion_report.json").write_text(json.dumps(conversion))
    (root / "meta/episodes.jsonl").write_text(json.dumps({"episode_index": 0, "length": 3}) + "\n")
    pose = poses()
    action = np.concatenate([pose[1:], pose[-1:]])
    # No joint column exists. Computing pose statistics must still work.
    pq.write_table(
        pa.table({"observation.state": pose.tolist(), "action": action.tolist()}), root / "data/episode_000000.parquet"
    )
    return root


def test_statistics_use_recorded_pose8_and_every_padded_h15_target(dataset, tmp_path):
    output = tmp_path / "norm"
    report = norm_script.compute(dataset, output)
    saved = json.loads((output / "norm_stats.json").read_text())["norm_stats"]
    pose = poses().astype(np.float64)
    action = np.concatenate([pose[1:], pose[-1:]])
    # Enumerated reference: row0 has target1 once + target2 fourteen times;
    # rows1/2 have target2 fifteen times each. Never cross episode boundaries.
    target_reference = np.concatenate([action[:1], np.repeat(action[1:2], 44, axis=0)])
    np.testing.assert_allclose(saved["state"]["mean"], pose.mean(axis=0), atol=1e-15)
    np.testing.assert_allclose(saved["state"]["std"], pose.std(axis=0), atol=1e-14)
    np.testing.assert_allclose(saved["actions"]["mean"], target_reference.mean(axis=0), atol=1e-15)
    np.testing.assert_allclose(saved["actions"]["std"], target_reference.std(axis=0), atol=1e-14)
    assert saved["state"]["mean"][6] == 1  # quaternion W; must never lose pi/4.
    assert report["dataset_observation_column"] == "observation.state"
    assert report["joint7_input_offset_rad"] == report["joint7_output_offset_rad"] == 0
    assert report["state_vectors"] == 3
    assert report["action_vectors_including_horizon_padding"] == 45
    provenance = json.loads((output / "norm_stats_provenance.json").read_text())
    assert report["norm_stats_sha256"] == norm_script.sha256(output / "norm_stats.json")
    assert provenance["source_episodes_sha256"] == norm_script.sha256(dataset / "meta/episodes.jsonl")
    assert len(provenance["source_parquet_sha256"]) == 1


def test_h15_padding_repeats_final_absolute_target():
    action = np.arange(24).reshape(3, 8)
    actual = norm_script.future_actions(action, 15)
    assert actual.shape == (3, 15, 8)
    np.testing.assert_array_equal(actual[0, :3], action)
    np.testing.assert_array_equal(actual[0, 3:], np.tile(action[-1], (12, 1)))
    np.testing.assert_array_equal(actual[-1], np.tile(action[-1], (15, 1)))


@pytest.mark.parametrize("horizon", [0, -1])
def test_nonpositive_horizons_are_rejected(dataset, tmp_path, horizon):
    with pytest.raises(ValueError, match="positive"):
        norm_script.compute(dataset, tmp_path / "out", horizon)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "mutation",
    ["current_pose", "joint_values", "terminal_motion", "nan", "quaternion_norm", "quaternion_sign", "gripper_width"],
)
def test_invalid_pose_targets_are_rejected(mutation):
    pose = poses()
    action = np.concatenate([pose[1:], pose[-1:]])
    if mutation == "current_pose":
        action = pose.copy()
    elif mutation == "joint_values":
        pose[:, :7] = 2
        action = np.concatenate([pose[1:], pose[-1:]])
    elif mutation == "terminal_motion":
        action[-1, 0] += 0.1
    elif mutation == "nan":
        pose[0, 0] = np.nan
    elif mutation == "quaternion_norm":
        pose[:, 6] = 0.5
        action = np.concatenate([pose[1:], pose[-1:]])
    elif mutation == "quaternion_sign":
        pose[1, 3:7] *= -1
        action = np.concatenate([pose[1:], pose[-1:]])
    else:
        pose[:, 7] = 80
        action = np.concatenate([pose[1:], pose[-1:]])
    with pytest.raises(ValueError, match=r"Actions|Final|nonfinite|quaternion|Gripper"):
        norm_script.validate_pose_targets(pose, action, len(pose))


@pytest.mark.parametrize("mutation", ["joint_names", "wrong_frame", "tool_transform", "wrong_fps", "current_labels"])
def test_wrong_metadata_prevents_statistics(dataset, tmp_path, mutation):
    info_path = dataset / "meta/info.json"
    conversion_path = dataset / "conversion_report.json"
    info = json.loads(info_path.read_text())
    conversion = json.loads(conversion_path.read_text())
    if mutation == "joint_names":
        info["features"]["observation.state"]["names"] = [f"joint_{i}" for i in range(8)]
    elif mutation == "wrong_frame":
        conversion["target_frame"] = "tcp"
    elif mutation == "tool_transform":
        conversion["tool_transform_applied"] = True
    elif mutation == "wrong_fps":
        info["fps"] = 30
    else:
        conversion["action_rule"] = "action[t]=state[t]"
    info_path.write_text(json.dumps(info))
    conversion_path.write_text(json.dumps(conversion))
    with pytest.raises(ValueError, match=r"Unexpected|Expected|Conversion"):
        norm_script.compute(dataset, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_verifier_rejects_joint_statistics_and_modified_quantiles(dataset):
    expected, _ = norm_script.compute_statistics(dataset)
    valid = {
        name: {field: getattr(stats, field).tolist() for field in ("mean", "std", "q01", "q99")}
        for name, stats in expected.items()
    }
    verifier.validate_normalization(valid, expected)
    for name, field in (("state", "mean"), ("actions", "q99")):
        changed = json.loads(json.dumps(valid))
        changed[name][field][6] -= np.pi / 4
        with pytest.raises(ValueError, match="pose8/H15"):
            verifier.validate_normalization(changed, expected)


def test_repack_audit_catches_j7_offset_or_joint_key():
    pose = poses()[0]
    action = poses()[1:]
    result = {
        "observation/cartesian_pose": pose[:7].copy(),
        "observation/gripper_position": pose[7:].copy(),
        "actions": action,
    }
    verifier.validate_pose_repack(pose, action, result)
    result["observation/cartesian_pose"][6] -= np.pi / 4
    with pytest.raises(ValueError, match="J7"):
        verifier.validate_pose_repack(pose, action, result)
    result["observation/cartesian_pose"] = pose[:7].copy()
    result["observation/joint_position"] = pose[:7].copy()
    with pytest.raises(ValueError, match="explicit Cartesian key"):
        verifier.validate_pose_repack(pose, action, result)


def test_batch_state_requires_exact_float32_rounding():
    expected = np.array([0.123456789, -0.6988823609078616], np.float64)
    actual = expected.astype(np.float32)
    assert verifier.validate_batch_state(actual, expected) < 3e-8
    changed = actual.copy()
    changed[0] = np.nextafter(changed[0], np.float32(1))
    with pytest.raises(ValueError, match="float32 normalized"):
        verifier.validate_batch_state(changed, expected)
    with pytest.raises(ValueError, match="must be float32"):
        verifier.validate_batch_state(expected, expected)
