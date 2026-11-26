"""Exercise the standalone joint DROID launcher without loading a model."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


DEPLOY = Path(__file__).resolve().parents[1]
CONFIG = "pi05_fr3_insert_joint_position_droid_vision_full_action_full_language_lora_40k"
EXPERIMENT = "insert_joint_position_pi05_droid_vision_full_action_full_language_lora_40k_v1"
ASSET = "fr3_insert_red_block_into_green_block_clean_123eps_joint_position"


def setup(tmp_path):
    root = tmp_path / "checkout with spaces"
    deploy = root / "local_deploy"
    deploy.mkdir(parents=True)
    shutil.copy2(DEPLOY / "start_joint_droid40k_policy_local.sh", deploy)
    (deploy / "env_local.sh").write_text('LOCAL_REPO_ROOT="$PWD"\n')
    (deploy / "deploy_logging.sh").write_text(
        'DEPLOY_COMPONENT_LOG_DIR="$PWD/test logs"\n'
        'deploy_log_wrap() { :; }\ndeploy_log_command() { :; }\n'
    )
    (deploy / "check_policy_port.py").write_text('import sys\nassert sys.argv[1:]==["--port","8012"]\n')
    commands = root / "commands"
    commands.mkdir()
    conda = commands / "conda"
    conda.write_text(f"#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n")
    conda.chmod(0o755)
    cp = root / "checkpoint with spaces"
    (cp / "params").mkdir(parents=True)
    for name in ["manifest.ocdbt", "_METADATA"]:
        (cp / "params" / name).write_text("fixture")
    (cp / "_CHECKPOINT_METADATA").write_text(json.dumps({"commit_timestamp_nsecs": 123}))
    metadata = {
        "action_space": "joint_position", "policy_dt": 1/15, "action_dt": 1/15,
        "action_horizon": 15, "action_dim": 8, "wire_action_dim": 8, "model_action_dim": 32,
        "joint7_input_offset_rad": 0.7853981852531433, "joint7_output_offset_rad": 0.0,
        "gripper_convention": "closed_fraction", "rtc_enabled": False,
        "joint_action_units": "raw_hardware_radians", "initialization_model": "pi05_droid",
        "training_recipe": "joint_droid_vision_full_action_full_language_lora_40k",
        "training_image_encoder_full": True, "training_action_expert_full": True,
        "training_language_backbone_frozen": True, "image_lora_rank": 0,
        "language_lora_rank": 16, "optimizer_updates": 40000,
    }
    (cp / "assets" / ASSET).mkdir(parents=True)
    (cp / "assets/conversion_policy_metadata.json").write_text(json.dumps(metadata))
    stats = {"norm_stats": {key: {field: [0.0] * 8 for field in ["mean", "std", "q01", "q99"]}
                            for key in ["state", "actions"]}}
    asset_dir = root / "assets/pi05_fr3_joint_droid_h15" / ASSET
    asset_dir.mkdir(parents=True)
    for p in [asset_dir / "norm_stats.json", cp / "assets" / ASSET / "norm_stats.json"]:
        p.write_text(json.dumps(stats))
    dataset = root / "datasets" / ASSET
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text("{}")
    (dataset / "conversion_report.json").write_text(json.dumps({
        "action_space": "absolute_joint_position", "joint_coordinate_convention": "raw_hardware_joints_rad",
        "joint7_output_offset_rad": 0.0,
    }))
    provenance = {
        "config_name": CONFIG, "action_space": "joint_position",
        "joint7_input_offset_rad": 0.7853981852531433, "joint7_output_offset_rad": 0.0,
        "action_horizon": 15, "fps": 15.0, "episodes": 123, "state_vectors": 43210,
        "action_vectors_including_horizon_padding": 648150, "stat_dimensions": 8,
        "model_action_dimensions_after_padding": 32, "action_units": ["rad"] * 7 + ["closed_fraction"],
        "norm_stats_sha256": hashlib.sha256((asset_dir / "norm_stats.json").read_bytes()).hexdigest(),
        "source_info_sha256": hashlib.sha256((dataset / "meta/info.json").read_bytes()).hexdigest(),
    }
    (asset_dir / "norm_stats_provenance.json").write_text(json.dumps(provenance))
    env = dict(os.environ, PATH=str(commands) + ":" + os.environ.get("PATH", ""), JOINT_DROID_POLICY_DIR=str(cp))
    return root, cp, asset_dir, dataset, env


def launch(root, env, *args):
    return subprocess.run(["bash", str(root / "local_deploy/start_joint_droid40k_policy_local.sh"), *args],
                          cwd=root, env=env, text=True, capture_output=True)


def test_ordinary_policy_server_uses_matching_config_and_h15_directory(tmp_path):
    root, cp, _, _, env = setup(tmp_path)
    env.update(POSITION_CONFIG="unrelated_old_rtc_config", RTC_EXECUTE_HORIZON="15")
    result = launch(root, env)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout.splitlines()[-1])
    assert args[:4] == ["run", "--no-capture-output", "-n", "openpi-dev"]
    assert args[args.index("--port") + 1] == "8012"
    assert args[args.index("--policy.config") + 1] == CONFIG
    assert args[args.index("--policy.dir") + 1] == str(cp)
    assert not any(x.startswith("--rtc") for x in args)
    assert "H15/15Hz" in result.stdout and "RTC disabled" in result.stdout


def test_default_checkpoint_is_exact_final_droid_experiment(tmp_path):
    root, cp, _, _, env = setup(tmp_path)
    expected = root / "checkpoints" / CONFIG / EXPERIMENT / "39999"
    expected.parent.mkdir(parents=True)
    shutil.copytree(cp, expected)
    del env["JOINT_DROID_POLICY_DIR"]
    result = launch(root, env)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout.splitlines()[-1])
    assert args[args.index("--policy.dir") + 1] == str(expected)


def test_assets_only_never_probes_a_port_or_launches_model(tmp_path):
    root, _, _, _, env = setup(tmp_path)
    (root / "local_deploy/check_policy_port.py").write_text('raise RuntimeError("must not probe port")')
    (root / "commands/conda").write_text('#!/bin/sh\nexit 91\n')
    result = launch(root, env, "--check-assets-only")
    assert result.returncode == 0, result.stderr
    assert "no model, GPU, port or robot initialized" in result.stdout
    assert "serve_policy.py" not in result.stdout


@pytest.mark.parametrize("key,value", [
    ("action_space", "absolute_cartesian_pose"), ("initialization_model", "pi05_base"),
    ("action_horizon", 50), ("joint_action_units", "delta_radians"),
    ("joint7_input_offset_rad", 0.0), ("joint7_output_offset_rad", 0.7853981852531433),
    ("gripper_convention", "open_fraction"), ("training_image_encoder_full", False),
    ("training_action_expert_full", False), ("training_language_backbone_frozen", False),
    ("image_lora_rank", 16), ("language_lora_rank", 8), ("wire_action_dim", 7),
    ("model_action_dim", 8), ("optimizer_updates", 20000), ("rtc_enabled", True),
    ("training_image_encoder_full", 1), ("policy_dt", True),
])
def test_wrong_weights_or_action_convention_fail_before_model_loading(tmp_path, key, value):
    root, cp, _, _, env = setup(tmp_path)
    marker = cp / "assets/conversion_policy_metadata.json"
    metadata = json.loads(marker.read_text())
    metadata[key] = value
    marker.write_text(json.dumps(metadata))
    result = launch(root, env)
    assert result.returncode != 0
    assert f"metadata mismatch {key}" in result.stderr and "before model loading" in result.stderr


@pytest.mark.parametrize("key,value", [
    ("config_name", "old_h50_config"), ("action_horizon", 50),
    ("action_vectors_including_horizon_padding", 2160500), ("stat_dimensions", 7),
    ("model_action_dimensions_after_padding", 8), ("action_space", "absolute_cartesian_pose"),
])
def test_h50_or_cartesian_normalization_cannot_be_used(tmp_path, key, value):
    root, _, asset_dir, _, env = setup(tmp_path)
    path = asset_dir / "norm_stats_provenance.json"
    value_dict = json.loads(path.read_text())
    value_dict[key] = value
    path.write_text(json.dumps(value_dict))
    result = launch(root, env)
    assert result.returncode != 0 and f"provenance mismatch: {key}" in result.stderr


def test_saved_normalization_and_source_metadata_are_verified(tmp_path):
    root, cp, _, dataset, env = setup(tmp_path)
    path = cp / "assets" / ASSET / "norm_stats.json"
    original = path.read_text()
    changed = json.loads(original)
    changed["norm_stats"]["actions"]["mean"][0] = 0.1
    path.write_text(json.dumps(changed))
    result = launch(root, env)
    assert result.returncode != 0 and "normalization differs" in result.stderr
    path.write_text(original)
    (dataset / "meta/info.json").write_text('{"changed": true}')
    result = launch(root, env)
    assert result.returncode != 0 and "metadata differs from normalization source" in result.stderr


def test_dataset_must_contain_raw_hardware_joints(tmp_path):
    root, _, _, dataset, env = setup(tmp_path)
    path = dataset / "conversion_report.json"
    value = json.loads(path.read_text())
    value["joint_coordinate_convention"] = "q7_offset_applied"
    path.write_text(json.dumps(value))
    result = launch(root, env)
    assert result.returncode != 0 and "conversion mismatch: joint_coordinate_convention" in result.stderr


@pytest.mark.parametrize("missing", ["params/manifest.ocdbt", "params/_METADATA", "_CHECKPOINT_METADATA"])
def test_partial_checkpoint_is_rejected(tmp_path, missing):
    root, cp, _, _, env = setup(tmp_path)
    (cp / missing).unlink()
    result = launch(root, env)
    assert result.returncode != 0 and "Missing completed joint DROID checkpoint" in result.stderr


def test_uncommitted_checkpoint_and_unrecognized_arguments_are_rejected(tmp_path):
    root, cp, _, _, env = setup(tmp_path)
    (cp / "_CHECKPOINT_METADATA").write_text("{}")
    result = launch(root, env)
    assert result.returncode != 0 and "not committed" in result.stderr
    result = launch(root, env, "--unrecognized")
    assert result.returncode == 2 and "Usage:" in result.stderr
