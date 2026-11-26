"""Verify controlled quantization inputs and physical error metrics on CPU."""

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

DEPLOY = Path(__file__).resolve().parents[1] / "base40k_quant"


def module(name):
    spec = importlib.util.spec_from_file_location("base40k_quant_" + name, DEPLOY / (name + ".py"))
    value = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = value
    spec.loader.exec_module(value)
    return value


fixtures = module("fixtures")
metrics = module("metrics")


def sample():
    raw = np.asarray([.1, -.2, .3, -2.1, .4, 2.2, 1.3, .25], np.float32)
    pose = np.asarray([.5, .1, .15, 0., 0., 0., 1., .25], np.float32)
    return dict(front_rgb=np.arange(224 * 224 * 3, dtype=np.uint8).reshape(224, 224, 3),
                wrist_rgb=np.full((224, 224, 3), 173, np.uint8), raw_joint_state=raw,
                model_joint_state=fixtures.model_joint_state(raw), prompt=np.asarray("Insert red into green"),
                noise=fixtures.fixed_noise(7, 109, 0), recorded_cartesian_state=pose, recorded_action=pose.copy())


def manifest(tmp_path, value=None):
    value = sample() if value is None else value
    path = tmp_path / "calibration" / "one.npz"
    path.parent.mkdir()
    np.savez_compressed(path, **value)
    record = dict(format="base40k_quant_fixtures_v1", config_name=fixtures.CONFIG_NAME,
                  action_horizon=50, model_action_dim=32, physical_action_dim=8,
                  samples=[dict(id="calibration_episode109_frame0", episode=109, frame=0,
                                split="calibration", file="calibration/one.npz", file_sha256=fixtures.sha256(path),
                                **{key + "_sha256": fixtures.array_sha256(value[key])
                                   for key in ["noise", "front_rgb", "wrist_rgb"]})])
    (tmp_path / "manifest.json").write_text(json.dumps(record))
    return record, path


def predictions():
    values = np.zeros((2, 50, 8), np.float32)
    values[..., :3] = [.4, .1, .2]
    values[..., 6] = 1
    values[..., 7] = .4
    return values


def test_fixture_noise_is_shared_reproducible_and_fp16_exact():
    a = fixtures.fixed_noise(42, 7, 20)
    assert a.shape == (50, 32) and a.dtype == np.float32
    assert np.array_equal(a, fixtures.fixed_noise(42, 7, 20))
    assert not np.array_equal(a, fixtures.fixed_noise(42, 7, 21))
    assert np.array_equal(a, a.astype(np.float16).astype(np.float32))


def test_joint_offset_is_only_applied_to_observation_once():
    value = sample()
    result = fixtures.observation_from_fixture(value)
    assert np.array_equal(result["observation/joint_position"], value["model_joint_state"][:7])
    assert result["observation/joint_position"][6] == np.float32(value["raw_joint_state"][6] - np.float32(np.pi / 4))
    assert np.array_equal(result["observation/gripper_position"], [.25])
    assert np.array_equal(value["recorded_action"], value["recorded_cartesian_state"])
    bad = sample(); bad["model_joint_state"][6] -= np.float32(np.pi / 4)
    with pytest.raises(ValueError, match="exactly once"):
        fixtures.observation_from_fixture(bad)


def test_lossless_recorded_rgb_roundtrip_no_pickle(tmp_path):
    value = sample(); _, path = manifest(tmp_path, value)
    loaded = fixtures.load_fixture(path)
    assert np.array_equal(loaded["front_rgb"], value["front_rgb"])
    assert np.array_equal(loaded["wrist_rgb"], value["wrist_rgb"])
    assert str(loaded["prompt"].item()) == "Insert red into green"
    entries = list(fixtures.iter_fixtures(tmp_path))
    assert len(entries) == 1 and entries[0][0]["episode"] == 109


@pytest.mark.parametrize("field,value", [
    ("noise", np.zeros((15, 32), np.float32)),
    ("noise", np.full((50, 32), .1, np.float32)),
    ("front_rgb", np.zeros((224, 224, 3), np.float32)),
    ("wrist_rgb", np.zeros((720, 1280, 3), np.uint8)),
    ("raw_joint_state", np.zeros((9,), np.float32)),
    ("prompt", np.asarray("")),
])
def test_wrong_model_or_image_inputs_are_not_silently_fixed(field, value):
    current = sample(); current[field] = value
    with pytest.raises(ValueError):
        fixtures.validate_fixture(current)


def test_temporal_sampling_deduplicates_and_preserves_last_frame():
    assert fixtures.frame_indices(3, (0, .1, .5, .9, 1)) == [0, 1, 2]
    assert fixtures.frame_indices(1, (0, .2, 1)) == [0]
    with pytest.raises(ValueError):
        fixtures.frame_indices(2, (1.1,))


@pytest.mark.parametrize("calibration,evaluation", [((0, 1), (1, 2)), ((0, 0), (2,)), ((), (1,)), ((-1,), (2,))])
def test_episode_split_leakage_and_invalid_sets_are_rejected(calibration, evaluation):
    with pytest.raises(ValueError):
        fixtures.validate_splits(calibration, evaluation)


def test_fixture_tampering_is_detected_before_quantization(tmp_path):
    record, path = manifest(tmp_path)
    value = sample(); value["front_rgb"][0, 0, 0] ^= np.uint8(1)
    np.savez_compressed(path, **value)
    with pytest.raises(ValueError, match="SHA256"):
        list(fixtures.iter_fixtures(tmp_path))
    record["samples"][0]["file_sha256"] = fixtures.sha256(path)
    (tmp_path / "manifest.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="decoded content"):
        list(fixtures.iter_fixtures(tmp_path))


def test_fixture_manifest_prevents_h15_or_split_or_path_confusion(tmp_path):
    record, _ = manifest(tmp_path)
    record["action_horizon"] = 15
    (tmp_path / "manifest.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="H50"):
        list(fixtures.iter_fixtures(tmp_path))
    record["action_horizon"] = 50
    record["samples"].append({**record["samples"][0], "id": "evaluation_copy", "split": "evaluation"})
    (tmp_path / "manifest.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="leakage"):
        list(fixtures.iter_fixtures(tmp_path))
    record["samples"].pop()
    outside = tmp_path.parent / (tmp_path.name + "_outside.npz")
    np.savez_compressed(outside, **sample())
    record["samples"][0]["file"] = str(outside)
    (tmp_path / "manifest.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="escapes"):
        list(fixtures.iter_fixtures(tmp_path))


def test_identity_metrics_do_not_claim_task_success():
    x = predictions(); report = metrics.compare_predictions(x, x)
    assert report["translation_l2_mm"]["maximum"] == 0
    assert report["rotation_geodesic_degrees"]["maximum"] == 0
    assert report["gripper"]["threshold_flip_count"] == 0
    assert report["cosine_similarity"]["mean"] == pytest.approx(1)
    assert "no insertion-success" in report["quality_assessment"]


def test_translation_reports_euclidean_mm_separately_from_component_rmse():
    ref = predictions(); candidate = ref.copy(); candidate[..., 0] += .003; candidate[..., 1] += .004
    report = metrics.compare_predictions(ref, candidate)["translation_l2_mm"]
    assert report["maximum"] == pytest.approx(5, abs=3e-5)
    assert report["rms"] == pytest.approx(5, abs=3e-5)
    assert report["component_rmse_mm"] == pytest.approx([3, 4, 0], abs=3e-5)


def test_quaternion_sign_and_scale_do_not_create_rotation_error():
    ref = predictions(); candidate = ref.copy(); candidate[..., 3:7] *= -2
    report = metrics.compare_predictions(ref, candidate)["rotation_geodesic_degrees"]
    assert report["maximum"] == 0 and report["candidate_norm_max"] == 2
    candidate[..., 3:7] = [0, 0, np.sqrt(.5), np.sqrt(.5)]
    report = metrics.compare_predictions(ref, candidate)["rotation_geodesic_degrees"]
    assert report["maximum"] == pytest.approx(90, abs=1e-5)


def test_zero_quaternion_and_nonfinite_candidate_remain_visible():
    ref = predictions(); candidate = ref.copy(); candidate[0, 0, 3:7] = 0; candidate[1, 2, 0] = np.nan
    report = metrics.compare_predictions(ref, candidate)
    assert not report["candidate_all_finite"] and report["candidate_nonfinite_elements"] == 1
    assert report["rotation_geodesic_degrees"]["invalid_candidate_quaternions"] == 1
    assert report["translation_l2_mm"]["invalid_rows"] == 1
    assert report["cosine_similarity"]["valid_samples"] == 1
    json.dumps(report, allow_nan=False)


def test_gripper_threshold_flip_and_clipping_are_explicit():
    ref = predictions(); candidate = ref.copy(); candidate[0, :10, 7] = .6; candidate[1, :3, 7] = -.1
    report = metrics.compare_predictions(ref, candidate)["gripper"]
    assert report["threshold_flip_count"] == 10
    assert report["threshold_flip_fraction"] == .1
    assert report["candidate_outside_closed_fraction_range"] == 3
    assert report["raw_absolute_error"]["maximum"] == pytest.approx(.5)
    assert report["clipped_absolute_error"]["maximum"] == pytest.approx(.4)


@pytest.mark.parametrize("shape", [(15, 8), (50, 32), (50,), (1, 49, 8)])
def test_metrics_reject_nonphysical_or_wrong_horizon_predictions(shape):
    with pytest.raises(ValueError, match="physical"):
        metrics.compare_predictions(np.zeros(shape), np.zeros(shape))


def test_prediction_archives_must_match_fixture_and_noise_identity(tmp_path):
    ref = predictions(); ids = np.asarray(["a", "b"]); hashes = np.asarray(["a" * 64, "b" * 64])
    p = tmp_path / "reference.npz"; q = tmp_path / "candidate.npz"
    np.savez(p, actions=ref, fixture_ids=ids, noise_sha256=hashes)
    np.savez(q, actions=ref, fixture_ids=ids, noise_sha256=hashes)
    result = metrics.compare_archives(p, q, comparison_label="torch_fp16_to_fp8")
    assert result["same_noise_hashes_verified"] and result["comparison_label"] == "torch_fp16_to_fp8"
    np.savez(q, actions=ref, fixture_ids=ids, noise_sha256=hashes[::-1])
    with pytest.raises(ValueError, match="noise hashes"):
        metrics.compare_archives(p, q, comparison_label="jax_to_fp8")
    np.savez(q, actions=ref, fixture_ids=ids[::-1], noise_sha256=hashes)
    with pytest.raises(ValueError, match="fixtures/order"):
        metrics.compare_archives(p, q, comparison_label="jax_to_fp8")
