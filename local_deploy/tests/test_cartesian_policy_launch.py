"""Exercise the actual Cartesian launcher with fake checkpoint files and conda.

Only the port probe and process launcher are stubbed. Its metadata and source
normalization guard uses the real Python interpreter; no model or robot starts.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

DEPLOY = Path(__file__).resolve().parents[1]
ASSET = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"


def setup(tmp_path):
    checkout = tmp_path / "checkout with spaces"
    deploy = checkout / "local_deploy"
    deploy.mkdir(parents=True)
    shutil.copy2(DEPLOY / "start_cartesian_policy_local.sh", deploy)
    shutil.copy2(DEPLOY / "start_cartesian_lora40k_policy_local.sh", deploy)
    shutil.copy2(DEPLOY / "start_cartesian_vision_full40k_policy_local.sh", deploy)
    shutil.copy2(DEPLOY / "start_cartesian_droid40k_policy_local.sh", deploy)
    (deploy / "env_local.sh").write_text('LOCAL_REPO_ROOT="$PWD"\n')
    (deploy / "deploy_logging.sh").write_text('DEPLOY_COMPONENT_LOG_DIR="$PWD/test logs"\n'
        'deploy_log_wrap() { :; }\ndeploy_log_command() { :; }\n')
    (deploy / "check_policy_port.py").write_text('import sys\nassert sys.argv[1:]==["--port","8013"]\n')
    commands = checkout / "commands"
    commands.mkdir()
    conda = commands / "conda"
    conda.write_text(f"#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n")
    conda.chmod(0o755)
    cp = checkout / "checkpoint with spaces"
    (cp / "params").mkdir(parents=True)
    for name in ["manifest.ocdbt", "_METADATA"]:
        (cp / "params" / name).write_text("test fixture")
    (cp / "_CHECKPOINT_METADATA").write_text(json.dumps({"commit_timestamp_nsecs": 123}))
    metadata = {
        "action_space":"absolute_cartesian_pose", "pose_kind":"nominal_model_base_to_flange_fk",
        "base_frame":"fr3_link0", "target_frame":"fr3_link8", "position_units":"m", "orientation":"quaternion_xyzw",
        "observation_state":"joint_position_plus_gripper", "dataset_observation_column":"observation.joint_state",
        "policy_dt":1/15, "action_dt":1/15, "action_horizon":50, "action_dim":8,
        "joint7_input_offset_rad":math.pi/4, "joint7_output_offset_rad":0., "gripper_convention":"closed_fraction",
        "rtc_enabled":False, "initialization_model":"pi05_base", "training_recipe":"cartesian_flange_vlm_lora_action_full_server",
        "training_image_encoder_frozen":False,
    }
    (cp / "assets" / ASSET).mkdir(parents=True)
    (cp / "assets/conversion_policy_metadata.json").write_text(json.dumps(metadata))
    stats = {"norm_stats":{name:{field:[0.] * 8 for field in ["mean","std","q01","q99"]} for name in ["state","actions"]}}
    asset_dir = checkout / "assets/pi05_fr3_insert_cartesian_flange" / ASSET
    asset_dir.mkdir(parents=True)
    for p in [asset_dir / "norm_stats.json", cp / "assets" / ASSET / "norm_stats.json"]:
        p.write_text(json.dumps(stats))
    dataset = checkout / "datasets" / ASSET
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text('{}')
    digest = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    (asset_dir / "norm_stats_provenance.json").write_text(json.dumps({
        "norm_stats_sha256":digest(asset_dir / "norm_stats.json"), "source_info_sha256":digest(dataset / "meta/info.json"),
        "action_space":"absolute_cartesian_pose", "base_frame":"fr3_link0", "target_frame":"fr3_link8",
        "dataset_observation_column":"observation.joint_state", "action_horizon":50,
    }))
    env = dict(os.environ, PATH=f"{commands}:{os.environ['PATH']}", CARTESIAN_POLICY_DIR=str(cp), CARTESIAN_POLICY_PORT="8013")
    return checkout, cp, asset_dir, env


def launch(checkout, env, *args):
    return subprocess.run(["bash", str(checkout / "local_deploy/start_cartesian_policy_local.sh"), *args],
                          cwd=checkout, env=env, capture_output=True, text=True)


def test_cartesian_launcher_isolated_port_and_plain_sampler(tmp_path):
    checkout, cp, _, env = setup(tmp_path)
    result = launch(checkout, env)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout.splitlines()[-1])
    assert args[:4] == ["run", "--no-capture-output", "-n", "openpi-dev"]
    assert args[args.index("--port")+1] == "8013"
    assert args[args.index("--policy.config")+1] == "pi05_fr3_insert_cartesian_flange_server"
    assert args[args.index("--policy.dir")+1] == str(cp)
    assert not any(x.startswith("--rtc") for x in args)
    assert "RTC disabled" in result.stdout


def test_assets_only_never_starts_policy_or_checks_a_network_port(tmp_path):
    checkout, _, _, env = setup(tmp_path)
    (checkout / "local_deploy/check_policy_port.py").write_text('raise RuntimeError("network must not be touched")')
    result = launch(checkout, env, "--check-assets-only")
    assert result.returncode == 0, result.stderr
    assert "no model, GPU or robot initialized" in result.stdout
    assert "serve_policy.py" not in result.stdout


@pytest.mark.parametrize("field,value", [
    ("action_space","joint_position"), ("pose_kind","measured_ee_pose"), ("target_frame","fr3_hand_tcp"),
    ("orientation","quaternion_wxyz"), ("rtc_enabled",True), ("action_horizon",15),
])
def test_wrong_action_contract_fails_before_model_loading(tmp_path, field, value):
    checkout, cp, _, env = setup(tmp_path)
    p = cp / "assets/conversion_policy_metadata.json"
    metadata = json.loads(p.read_text());metadata[field] = value;p.write_text(json.dumps(metadata))
    result = launch(checkout, env)
    assert result.returncode != 0
    assert "metadata mismatch" in result.stderr and "before model loading" in result.stderr
    assert not result.stdout.strip()


def test_checkpoint_normalization_mismatch_is_not_silently_used(tmp_path):
    checkout, cp, _, env = setup(tmp_path)
    p = cp / "assets" / ASSET / "norm_stats.json"
    s = json.loads(p.read_text());s["norm_stats"]["actions"]["mean"][0] = .1;p.write_text(json.dumps(s))
    result = launch(checkout, env)
    assert result.returncode != 0 and "normalization differs" in result.stderr


def test_dataset_provenance_and_incomplete_checkpoint_are_checked(tmp_path):
    checkout, cp, _, env = setup(tmp_path)
    p = checkout / "datasets" / ASSET / "meta/info.json"
    p.write_text('{"changed":true}')
    result = launch(checkout, env)
    assert result.returncode != 0 and "dataset metadata differs" in result.stderr
    p.write_text('{}')
    (cp / "params/manifest.ocdbt").unlink()
    result = launch(checkout, env)
    assert result.returncode != 0 and "Missing completed Cartesian checkpoint" in result.stderr


LORA40K_CONFIG = "pi05_fr3_insert_cartesian_flange_vlm_lora_action_full_40k"


def set_lora40k_metadata(cp):
    p = cp / "assets/conversion_policy_metadata.json"
    metadata = json.loads(p.read_text())
    metadata.update({
        "training_recipe": "cartesian_flange_language_image_lora_action_full_40k",
        "training_image_backbone_frozen": True,
        "training_language_backbone_frozen": True,
        "training_action_expert_full": True,
        "image_lora_rank": 16, "image_lora_alpha": 16.0,
        "language_lora_rank": 16, "optimizer_updates": 40000,
    })
    p.write_text(json.dumps(metadata))


def test_lora40k_uses_adapter_model_config_and_checkpoint_path(tmp_path):
    checkout, cp, _, env = setup(tmp_path)
    set_lora40k_metadata(cp)
    default = checkout / "checkpoints" / LORA40K_CONFIG / "insert_cartesian_flange_pi05_base_vlm_lora_action_full_40k_v1/39999"
    default.parent.mkdir(parents=True)
    cp.rename(default)
    env.pop("CARTESIAN_POLICY_DIR")
    result = subprocess.run(["bash", str(checkout / "local_deploy/start_cartesian_lora40k_policy_local.sh")],
                            cwd=checkout, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout.splitlines()[-1])
    assert args[args.index("--policy.config") + 1] == LORA40K_CONFIG
    assert args[args.index("--policy.dir") + 1] == str(default)
    assert args[args.index("--port") + 1] == "8013"


@pytest.mark.parametrize("selected_config,checkpoint_lora40k", [
    (LORA40K_CONFIG, False), ("pi05_fr3_insert_cartesian_flange_server", True),
])
def test_cartesian_recipe_cannot_silently_drop_or_invent_image_adapters(tmp_path, selected_config, checkpoint_lora40k):
    checkout, cp, _, env = setup(tmp_path)
    if checkpoint_lora40k:
        set_lora40k_metadata(cp)
    env["CARTESIAN_POLICY_CONFIG"] = selected_config
    result = launch(checkout, env)
    assert result.returncode != 0
    assert "metadata mismatch training_recipe" in result.stderr
    assert not result.stdout.strip()


@pytest.mark.parametrize("field,value", [
    ("image_lora_rank", 8), ("image_lora_alpha", 32.),
    ("training_image_backbone_frozen", False), ("training_language_backbone_frozen", False),
    ("training_action_expert_full", False), ("language_lora_rank", 8), ("optimizer_updates", 20000),
])
def test_lora40k_recipe_mismatch_fails_before_model_loading(tmp_path, field, value):
    checkout, cp, _, env = setup(tmp_path)
    set_lora40k_metadata(cp)
    metadata_path = cp / "assets/conversion_policy_metadata.json"
    metadata = json.loads(metadata_path.read_text());metadata[field] = value
    metadata_path.write_text(json.dumps(metadata))
    env["CARTESIAN_POLICY_CONFIG"] = LORA40K_CONFIG
    result = launch(checkout, env)
    assert result.returncode != 0
    assert f"metadata mismatch {field}" in result.stderr
    assert not result.stdout.strip()


def test_cartesian_config_allowlist_rejects_other_model_before_port_or_loading(tmp_path):
    checkout, _, _, env = setup(tmp_path)
    env["CARTESIAN_POLICY_CONFIG"] = "pi05_fr3_insert_joint_position_server"
    (checkout / "local_deploy/check_policy_port.py").write_text('raise RuntimeError("network must not be touched")')
    result = launch(checkout, env)
    assert result.returncode == 2
    assert "Unsupported Cartesian policy config" in result.stderr
    assert not result.stdout.strip()


def test_lora40k_assets_only_validates_without_model_or_port(tmp_path):
    checkout, cp, _, env = setup(tmp_path)
    set_lora40k_metadata(cp)
    (checkout / "local_deploy/check_policy_port.py").write_text('raise RuntimeError("network must not be touched")')
    result = subprocess.run(["bash", str(checkout / "local_deploy/start_cartesian_lora40k_policy_local.sh"), "--check-assets-only"],
                            cwd=checkout, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert LORA40K_CONFIG in result.stdout
    assert "no model, GPU or robot initialized" in result.stdout


VISION_FULL40K_CONFIG = "pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k"


def set_vision_full40k_metadata(cp):
    p = cp / "assets/conversion_policy_metadata.json"
    metadata = json.loads(p.read_text())
    metadata.update({
        "training_recipe": "cartesian_flange_vision_full_action_full_language_lora_40k",
        "training_image_encoder_frozen": False,
        "training_image_backbone_frozen": False,
        "training_image_encoder_full": True,
        "training_language_backbone_frozen": True,
        "training_action_expert_full": True,
        "image_lora_rank": 0,
        "language_lora_rank": 16,
        "optimizer_updates": 40000,
    })
    p.write_text(json.dumps(metadata))


def test_vision_full40k_selects_full_encoder_config_and_its_own_checkpoint(tmp_path):
    checkout, cp, _, env = setup(tmp_path)
    set_vision_full40k_metadata(cp)
    default = checkout / "checkpoints" / VISION_FULL40K_CONFIG / "insert_cartesian_flange_pi05_base_vision_full_action_full_language_lora_40k_v1/39999"
    default.parent.mkdir(parents=True)
    cp.rename(default)
    env.pop("CARTESIAN_POLICY_DIR")
    result = subprocess.run(["bash", str(checkout / "local_deploy/start_cartesian_vision_full40k_policy_local.sh")],
                            cwd=checkout, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout.splitlines()[-1])
    assert args[args.index("--policy.config") + 1] == VISION_FULL40K_CONFIG
    assert args[args.index("--policy.dir") + 1] == str(default)
    assert args[args.index("--port") + 1] == "8013"
    assert not any(x.startswith("--rtc") for x in args)


@pytest.mark.parametrize("selected_config,checkpoint_recipe", [
    (VISION_FULL40K_CONFIG, "lora"),
    (LORA40K_CONFIG, "vision_full"),
    ("pi05_fr3_insert_cartesian_flange_server", "vision_full"),
])
def test_vision_full40k_cannot_be_mixed_with_old_parameter_trees(tmp_path, selected_config, checkpoint_recipe):
    checkout, cp, _, env = setup(tmp_path)
    if checkpoint_recipe == "lora":
        set_lora40k_metadata(cp)
    else:
        set_vision_full40k_metadata(cp)
    env["CARTESIAN_POLICY_CONFIG"] = selected_config
    result = launch(checkout, env)
    assert result.returncode != 0
    assert "metadata mismatch training_recipe" in result.stderr
    assert not result.stdout.strip()


@pytest.mark.parametrize("field,value", [
    ("training_image_encoder_frozen", True), ("training_image_backbone_frozen", True),
    ("training_image_encoder_full", False), ("image_lora_rank", 16),
    ("training_language_backbone_frozen", False), ("training_action_expert_full", False),
    ("language_lora_rank", 8), ("optimizer_updates", 20000),
])
def test_vision_full40k_rejects_falsely_labeled_training_scope(tmp_path, field, value):
    checkout, cp, _, env = setup(tmp_path)
    set_vision_full40k_metadata(cp)
    path = cp / "assets/conversion_policy_metadata.json"
    metadata = json.loads(path.read_text())
    metadata[field] = value
    path.write_text(json.dumps(metadata))
    env["CARTESIAN_POLICY_CONFIG"] = VISION_FULL40K_CONFIG
    result = launch(checkout, env)
    assert result.returncode != 0
    assert f"metadata mismatch {field}" in result.stderr
    assert not result.stdout.strip()


def test_vision_full40k_assets_only_avoids_port_and_model_initialization(tmp_path):
    checkout, cp, _, env = setup(tmp_path)
    set_vision_full40k_metadata(cp)
    (checkout / "local_deploy/check_policy_port.py").write_text('raise RuntimeError("network must not be touched")')
    result = subprocess.run(["bash", str(checkout / "local_deploy/start_cartesian_vision_full40k_policy_local.sh"), "--check-assets-only"],
                            cwd=checkout, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert VISION_FULL40K_CONFIG in result.stdout
    assert "no model, GPU or robot initialized" in result.stdout
    assert "serve_policy.py" not in result.stdout


DROID40K_CONFIG = "pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k"


def set_droid40k_assets(checkout, cp, base_assets):
    set_vision_full40k_metadata(cp)
    path = cp / "assets/conversion_policy_metadata.json"
    metadata = json.loads(path.read_text())
    metadata.update({
        "initialization_model": "pi05_droid", "action_horizon": 15,
        "wire_action_dim": 8, "model_action_dim": 32,
        "training_recipe": "cartesian_flange_droid_vision_full_action_full_language_lora_40k",
    })
    path.write_text(json.dumps(metadata))
    assets = checkout / "assets/pi05_fr3_cartesian_droid_h15" / ASSET
    assets.mkdir(parents=True)
    stats = json.loads((base_assets / "norm_stats.json").read_text())
    stats["norm_stats"]["actions"]["mean"][0] = .125
    for p in [assets / "norm_stats.json", cp / "assets" / ASSET / "norm_stats.json"]:
        p.write_text(json.dumps(stats))
    dataset = checkout / "datasets" / ASSET
    (dataset / "conversion_report.json").write_text('{"action_space":"absolute_cartesian_pose"}')
    provenance = json.loads((base_assets / "norm_stats_provenance.json").read_text())
    provenance.update({
        "config_name": DROID40K_CONFIG, "action_horizon": 15, "stat_dimensions": 8,
        "model_action_dimensions_after_padding": 32,
        "norm_stats_sha256": hashlib.sha256((assets / "norm_stats.json").read_bytes()).hexdigest(),
        "conversion_report_sha256": hashlib.sha256((dataset / "conversion_report.json").read_bytes()).hexdigest(),
    })
    (assets / "norm_stats_provenance.json").write_text(json.dumps(provenance))
    return assets


def test_droid40k_selects_droid_h15_config_checkpoint_and_normalization(tmp_path):
    checkout, cp, base_assets, env = setup(tmp_path)
    set_droid40k_assets(checkout, cp, base_assets)
    default = checkout / "checkpoints" / DROID40K_CONFIG / "insert_cartesian_flange_pi05_droid_vision_full_action_full_language_lora_40k_v1/39999"
    default.parent.mkdir(parents=True)
    cp.rename(default)
    env.pop("CARTESIAN_POLICY_DIR")
    result = subprocess.run(["bash", str(checkout / "local_deploy/start_cartesian_droid40k_policy_local.sh")],
                            cwd=checkout, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout.splitlines()[-1])
    assert args[args.index("--policy.config") + 1] == DROID40K_CONFIG
    assert args[args.index("--policy.dir") + 1] == str(default)
    assert args[args.index("--port") + 1] == "8013"
    assert "H15/15Hz" in result.stdout and "H50/15Hz" not in result.stdout
    assert not any(x.startswith("--rtc") for x in args)


@pytest.mark.parametrize("field,value", [
    ("initialization_model", "pi05_base"), ("action_horizon", 50),
    ("wire_action_dim", 7), ("model_action_dim", 8),
    ("training_image_encoder_full", False), ("training_image_encoder_frozen", True),
    ("training_image_backbone_frozen", True), ("training_language_backbone_frozen", False),
    ("training_action_expert_full", False), ("image_lora_rank", 16),
    ("language_lora_rank", 8), ("optimizer_updates", 20000),
    ("training_recipe", "cartesian_flange_vision_full_action_full_language_lora_40k"),
])
def test_droid40k_rejects_wrong_initializer_horizon_or_scope_before_loading(tmp_path, field, value):
    checkout, cp, base_assets, env = setup(tmp_path)
    set_droid40k_assets(checkout, cp, base_assets)
    path = cp / "assets/conversion_policy_metadata.json"
    metadata = json.loads(path.read_text());metadata[field] = value
    path.write_text(json.dumps(metadata))
    env["CARTESIAN_POLICY_CONFIG"] = DROID40K_CONFIG
    result = launch(checkout, env)
    assert result.returncode != 0
    assert f"metadata mismatch {field}" in result.stderr
    assert not result.stdout.strip()


@pytest.mark.parametrize("field,value", [
    ("config_name", VISION_FULL40K_CONFIG), ("action_horizon", 50),
    ("stat_dimensions", 7), ("model_action_dimensions_after_padding", 8),
])
def test_droid40k_rejects_wrong_normalization_recipe(tmp_path, field, value):
    checkout, cp, base_assets, env = setup(tmp_path)
    assets = set_droid40k_assets(checkout, cp, base_assets)
    path = assets / "norm_stats_provenance.json"
    provenance = json.loads(path.read_text());provenance[field] = value
    path.write_text(json.dumps(provenance))
    env["CARTESIAN_POLICY_CONFIG"] = DROID40K_CONFIG
    result = launch(checkout, env, "--check-assets-only")
    assert result.returncode != 0
    assert f"provenance mismatch {field}" in result.stderr


def test_droid40k_rejects_checkpoint_carrying_old_h50_normalization(tmp_path):
    checkout, cp, base_assets, env = setup(tmp_path)
    set_droid40k_assets(checkout, cp, base_assets)
    shutil.copy2(base_assets / "norm_stats.json", cp / "assets" / ASSET / "norm_stats.json")
    env["CARTESIAN_POLICY_CONFIG"] = DROID40K_CONFIG
    result = launch(checkout, env, "--check-assets-only")
    assert result.returncode != 0 and "normalization differs" in result.stderr


def test_droid40k_rejects_changed_dataset_conversion_source(tmp_path):
    checkout, cp, base_assets, env = setup(tmp_path)
    set_droid40k_assets(checkout, cp, base_assets)
    (checkout / "datasets" / ASSET / "conversion_report.json").write_text('{"changed":true}')
    env["CARTESIAN_POLICY_CONFIG"] = DROID40K_CONFIG
    result = launch(checkout, env, "--check-assets-only")
    assert result.returncode != 0 and "conversion report differs" in result.stderr


def test_droid40k_assets_only_avoids_model_port_and_robot(tmp_path):
    checkout, cp, base_assets, env = setup(tmp_path)
    set_droid40k_assets(checkout, cp, base_assets)
    (checkout / "local_deploy/check_policy_port.py").write_text('raise RuntimeError("network must not be touched")')
    result = subprocess.run(["bash", str(checkout / "local_deploy/start_cartesian_droid40k_policy_local.sh"), "--check-assets-only"],
                            cwd=checkout, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert DROID40K_CONFIG in result.stdout and "H15/15Hz" in result.stdout
    assert "no model, GPU or robot initialized" in result.stdout
    assert "serve_policy.py" not in result.stdout
