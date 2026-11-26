"""Verify joint DROID checkpoint identity and corruption guards without SSH/GPU."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys

import pytest


DEPLOY = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fetch_joint_droid", DEPLOY / "fetch_joint_droid_checkpoint.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def assets(repo):
    dataset = repo / "datasets" / fetch.ASSET_ID
    stats = repo / fetch.ASSETS_ROOT / fetch.ASSET_ID / "norm_stats.json"
    values = {"norm_stats": {name: {field: [1.] * 8 if field == "std" else [0.] * 8
                                   for field in ("mean", "std", "q01", "q99")}
                              for name in ("state", "actions")}}
    write_json(stats, values)
    write_json(dataset / "meta/info.json", {"fps": 15., "total_episodes": 123, "total_frames": 43210})
    hashes = {}
    for i in range(123):
        relative = f"data/chunk-000/episode_{i:06d}.parquet"
        p = dataset / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"offline test source {i}".encode())
        hashes[relative] = fetch.sha256(p)
    provenance = {
        "config_name": fetch.CONFIG, "action_space": "joint_position", "action_horizon": 15,
        "stat_dimensions": 8, "model_action_dimensions_after_padding": 32,
        "joint7_input_offset_rad": fetch.EXPECTED_POLICY["joint7_input_offset_rad"],
        "joint7_output_offset_rad": 0., "fps": 15., "episodes": 123,
        "state_vectors": 43210, "action_vectors_including_horizon_padding": 648150,
        "action_units": ["rad"] * 7 + ["closed_fraction"],
        "norm_stats_sha256": fetch.sha256(stats),
        "source_info_sha256": fetch.sha256(dataset / "meta/info.json"),
        "source_parquet_sha256": hashes,
    }
    write_json(stats.with_name("norm_stats_provenance.json"), provenance)
    conversion = {
        "action_space": "absolute_joint_position", "joint_coordinate_convention": "raw_hardware_joints_rad",
        "joint7_output_offset_rad": 0., "episodes": 123, "frames": 43210, "fps": 15.,
        "all_action_rows_verified_against_next_recorded_state": True, "all_final_actions_verified_as_hold": True,
    }
    write_json(dataset / "conversion_report.json", conversion)
    return stats


def checkpoint(repo):
    stats = assets(repo)
    cp = repo / "checkpoint" / "39999"
    content = {
        "params/manifest.ocdbt": b"params manifest test",
        "params/_METADATA": b"params metadata test",
        "_CHECKPOINT_METADATA": json.dumps({"commit_timestamp_nsecs": 1234}).encode(),
        "assets/conversion_policy_metadata.json": json.dumps(fetch.EXPECTED_POLICY).encode(),
        f"assets/{fetch.ASSET_ID}/norm_stats.json": stats.read_bytes(),
    }
    for name, data in content.items():
        p = cp / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    manifest = {
        "checkpoint": "/server/joint_droid/39999", "checkpoint_commit_timestamp_nsecs": 1234,
        "policy_metadata": copy.deepcopy(fetch.EXPECTED_POLICY),
        "files": {name: {"size": len(data), "sha256": digest(data)} for name, data in content.items()},
        "total_bytes": sum(map(len, content.values())),
    }
    return cp, manifest


def minimal_manifest():
    files = {p: {"size": 1, "sha256": "0" * 64} for p in fetch.REQUIRED_FILES}
    return {"checkpoint": "/server/39999", "checkpoint_commit_timestamp_nsecs": 123,
            "policy_metadata": copy.deepcopy(fetch.EXPECTED_POLICY), "files": files,
            "total_bytes": len(files)}


def test_correct_joint_droid_full_vision_policy_is_distinct_from_other_models():
    fetch.validate_manifest(minimal_manifest())
    assert fetch.CONFIG in str(fetch.LOCAL_CHECKPOINT)
    assert str(fetch.LOCAL_CHECKPOINT).endswith("/39999")
    assert "joint_position" in str(fetch.LOCAL_CHECKPOINT)


@pytest.mark.parametrize("key,value", [
    ("action_space", "absolute_cartesian_pose"), ("initialization_model", "pi05_base"),
    ("action_horizon", 50), ("action_dim", 7), ("wire_action_dim", 7), ("model_action_dim", 8),
    ("joint_action_units", "normalized_delta"), ("joint7_input_offset_rad", 0.),
    ("joint7_output_offset_rad", .785398), ("gripper_convention", "open_fraction"),
    ("rtc_enabled", True), ("policy_dt", 1 / 50), ("action_dt", 1 / 50),
    ("training_recipe", "cartesian_flange_droid_vision_full_action_full_language_lora_40k"),
    ("training_image_encoder_full", False), ("training_action_expert_full", False),
    ("training_language_backbone_frozen", False), ("image_lora_rank", 16),
    ("language_lora_rank", 8), ("optimizer_updates", 20000),
    ("wire_action_dim", True), ("training_image_encoder_full", 1), ("image_lora_rank", False),
    ("policy_dt", True), ("joint7_output_offset_rad", False),
])
def test_other_action_space_horizon_initializer_scope_and_types_are_rejected(key, value):
    data = minimal_manifest()
    data["policy_metadata"][key] = value
    with pytest.raises(ValueError, match=key):
        fetch.validate_manifest(data)


@pytest.mark.parametrize("key", list(fetch.EXPECTED_POLICY))
def test_all_policy_contract_fields_are_required(key):
    data = minimal_manifest()
    del data["policy_metadata"][key]
    with pytest.raises(ValueError, match=key):
        fetch.validate_manifest(data)


@pytest.mark.parametrize("name", ["../params/escape", "/tmp/params/escape", "train_state/optimizer",
                                  "params/../escape", "params//duplicate", "params/line\nbreak"])
def test_manifest_only_contains_safe_inference_paths(name):
    data = minimal_manifest()
    data["files"][name] = {"size": 1, "sha256": "0" * 64}
    data["total_bytes"] += 1
    with pytest.raises(ValueError, match="manifest path"):
        fetch.validate_manifest(data)


@pytest.mark.parametrize("stamp", [None, False, True, 0, -1, "123"])
def test_uncommitted_or_mistyped_checkpoint_stamp_is_rejected(stamp):
    data = minimal_manifest()
    data["checkpoint_commit_timestamp_nsecs"] = stamp
    with pytest.raises(ValueError, match="committed"):
        fetch.validate_manifest(data)


def test_wrong_step_missing_params_and_bad_entry_are_rejected():
    data = minimal_manifest()
    data["checkpoint"] = "/server/19999"
    with pytest.raises(ValueError): fetch.validate_manifest(data)
    data = minimal_manifest()
    del data["files"]["params/manifest.ocdbt"]
    with pytest.raises(ValueError): fetch.validate_manifest(data)
    data = minimal_manifest()
    data["files"]["params/manifest.ocdbt"]["sha256"] = "z" * 64
    with pytest.raises(ValueError): fetch.validate_manifest(data)
    data = minimal_manifest()
    data["files"]["params/manifest.ocdbt"]["size"] = True
    with pytest.raises(ValueError): fetch.validate_manifest(data)
    data = minimal_manifest()
    data["total_bytes"] += 1
    with pytest.raises(ValueError, match="byte count"): fetch.validate_manifest(data)


def test_complete_download_and_dedicated_h15_assets_pass(tmp_path):
    cp, manifest = checkpoint(tmp_path)
    fetch.verify(cp, manifest, repo=tmp_path)


def test_same_length_parameter_corruption_is_rejected_by_sha256(tmp_path):
    cp, manifest = checkpoint(tmp_path)
    p = cp / "params/manifest.ocdbt"
    b = p.read_bytes();p.write_bytes(bytes([b[0] ^ 1]) + b[1:])
    with pytest.raises(ValueError, match="SHA256"):
        fetch.verify(cp, manifest, repo=tmp_path)


def test_different_saved_norm_cannot_pass_even_with_consistent_source_hash(tmp_path):
    cp, manifest = checkpoint(tmp_path)
    name = f"assets/{fetch.ASSET_ID}/norm_stats.json"
    p = cp / name
    v = json.loads(p.read_text());v["norm_stats"]["actions"]["mean"][6] = .25;write_json(p, v)
    manifest["total_bytes"] -= manifest["files"][name]["size"]
    manifest["files"][name] = {"size": p.stat().st_size, "sha256": fetch.sha256(p)}
    manifest["total_bytes"] += p.stat().st_size
    with pytest.raises(ValueError, match="dedicated joint H15"):
        fetch.verify(cp, manifest, repo=tmp_path)


@pytest.mark.parametrize("key,value", [("action_horizon", 50), ("config_name", "old_h50"),
    ("action_units", ["m"] * 8), ("stat_dimensions", 7), ("joint7_output_offset_rad", .5),
    ("action_vectors_including_horizon_padding", 2160500), ("model_action_dimensions_after_padding", 8)])
def test_old_h50_or_different_stats_semantics_are_rejected(tmp_path, key, value):
    stats = assets(tmp_path);p = stats.with_name("norm_stats_provenance.json")
    v = json.loads(p.read_text());v[key] = value;write_json(p, v)
    with pytest.raises(ValueError, match=key): fetch.validate_training_assets(tmp_path)


@pytest.mark.parametrize("source", ["meta/info.json", "data/chunk-000/episode_000073.parquet"])
def test_changed_dataset_source_cannot_reuse_original_stats(tmp_path, source):
    assets(tmp_path);p = tmp_path / "datasets" / fetch.ASSET_ID / source;p.write_bytes(b"changed source")
    with pytest.raises(ValueError, match="checksum|differs"):
        fetch.validate_training_assets(tmp_path)


def test_joint_conversion_cannot_be_relabelled_as_cartesian_or_offset_actions(tmp_path):
    assets(tmp_path);p = tmp_path / "datasets" / fetch.ASSET_ID / "conversion_report.json"
    v = json.loads(p.read_text());v["joint_coordinate_convention"] = "model_offset_joints";write_json(p, v)
    with pytest.raises(ValueError, match="conversion semantics"):
        fetch.validate_training_assets(tmp_path)


def test_nonfinite_stats_rejected_even_when_provenance_checksum_matches(tmp_path):
    stats = assets(tmp_path);v = json.loads(stats.read_text());v["norm_stats"]["actions"]["std"][0] = float("nan");write_json(stats, v)
    p = stats.with_name("norm_stats_provenance.json");v = json.loads(p.read_text());v["norm_stats_sha256"] = fetch.sha256(stats);write_json(p, v)
    with pytest.raises(ValueError, match="dimension or values"):
        fetch.validate_training_assets(tmp_path)


def test_checkpoint_symlink_cannot_escape_the_download_directory(tmp_path):
    cp, manifest = checkpoint(tmp_path);p = cp / "params/manifest.ocdbt";outside = tmp_path / "outside"
    outside.write_bytes(p.read_bytes());p.unlink();p.symlink_to(outside)
    with pytest.raises(ValueError, match="incomplete"):
        fetch.verify(cp, manifest, repo=tmp_path)


def test_remote_manifest_excludes_optimizer_and_rejects_wrong_model(tmp_path):
    cp, _ = checkpoint(tmp_path);p = cp / "train_state/optimizer";p.parent.mkdir();p.write_bytes(b"not inference")
    command = [sys.executable, "-c", fetch.REMOTE_MANIFEST, str(cp), json.dumps(fetch.EXPECTED_POLICY)]
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert result.returncode == 0, result.stderr
    manifest = json.loads(result.stdout)
    fetch.validate_manifest(manifest)
    assert not any(n.startswith("train_state/") for n in manifest["files"])
    policy = cp / "assets/conversion_policy_metadata.json"
    v = json.loads(policy.read_text());v["action_space"] = "absolute_cartesian_pose";write_json(policy, v)
    bad = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert bad.returncode != 0 and "action_space" in bad.stderr


def test_existing_ssh_master_is_used_without_storing_credentials():
    socket = "/tmp/control socket with spaces.sock"
    ssh = fetch.build_ssh(socket)
    assert ssh[ssh.index("-S") + 1] == socket
    assert shlex.split(shlex.join(ssh)) == ssh
    assert "BatchMode=yes" in ssh
    assert not any("password" in arg.lower() for arg in ssh)
