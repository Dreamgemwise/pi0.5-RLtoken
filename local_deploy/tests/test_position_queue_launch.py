"""Capture launch arguments with stubs; never execute a robot/model client."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


DEPLOY = Path(__file__).resolve().parents[1]


def launch(tmp_path, filename, *, overrides=None, args=()):
    checkout = tmp_path / "checkout with spaces"
    deploy = checkout / "local_deploy"
    deploy.mkdir(parents=True)
    shutil.copy2(DEPLOY / filename, deploy / filename)
    (deploy / "env_local.sh").write_text('LOCAL_REPO_ROOT="$PWD"\n')
    (deploy / "deploy_logging.sh").write_text(
        'DEPLOY_COMPONENT_LOG_DIR="$PWD/test logs"\n'
        'deploy_log_wrap() { :; }\n'
        'deploy_log_command() { :; }\n'
    )
    commands = checkout / "stub commands"
    commands.mkdir()
    conda = commands / "conda"
    conda.write_text(f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
    conda.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith((
        "POSITION_", "RTC_", "GRIPPER_", "CONTROLLER_", "DYNAMICS_", "REQUEST_", "BOUNDARY_", "NO_",
    ))}
    env.update(PATH=f"{commands}:{env.get('PATH', '')}", DISPLAY_IMAGES="0")
    env.update(overrides or {})
    return subprocess.run(["bash", str(deploy / filename), *args], cwd=tmp_path,
                          env=env, text=True, capture_output=True)


def arguments(result):
    assert result.returncode == 0, result.stderr
    argv = json.loads(result.stdout.splitlines()[-1])
    assert argv[:3] == ["run", "--no-capture-output", "-n"]
    return argv


def value(argv, option):
    return argv[argv.index(option) + 1]


def test_position_server_defaults_use_rtc_suffix_joint_otg(tmp_path):
    argv = arguments(launch(tmp_path, "start_robot_position_server_local.sh"))
    assert value(argv, "--position-queue-mode") == "rtc_suffix"
    assert value(argv, "--controller-mode") == "joint"
    assert value(argv, "--position-reference-mode") == "otg"
    assert value(argv, "--ema-alpha") == "1.0"


def test_position_client_defaults_disable_post_rtc_ema(tmp_path):
    argv = arguments(launch(tmp_path, "start_position_inference_local.sh"))
    assert value(argv, "--position-queue-mode") == "rtc_suffix"
    assert value(argv, "--ema-blend") == "0"
    assert value(argv, "--boundary-blend-steps") == "0"
    assert value(argv, "--request-hz") == "3.0"
    assert value(argv, "--rtc-execute-horizon") == "15"
    assert value(argv, "--rtc-guidance") == "0.3"


@pytest.mark.parametrize("overrides", [
    {"CONTROLLER_MODE": "cartesian"},
    {"POSITION_REFERENCE_MODE": "native"},
    {"POSITION_QUEUE_MODE": "disabled"},
])
def test_position_server_rejects_incompatible_suffix_configuration(tmp_path, overrides):
    result = launch(tmp_path, "start_robot_position_server_local.sh", overrides=overrides)
    assert result.returncode == 2
    assert not result.stdout.strip()
    assert "rtc_suffix" in result.stderr


def test_legacy_blend_server_remains_explicitly_selectable(tmp_path):
    argv = arguments(launch(tmp_path, "start_robot_position_server_local.sh", overrides={
        "POSITION_QUEUE_MODE": "blend", "POSITION_OVERLAP_STEPS": "5",
        "POSITION_MIN_OVERLAP_STEPS": "4", "CONTROLLER_MODE": "joint",
    }, args=["--check-config"]))
    assert value(argv, "--position-queue-mode") == "blend"
    assert value(argv, "--position-overlap-steps") == "5"
    assert argv[-1] == "--check-config"


def test_legacy_blend_client_preserves_explicit_ema_and_preview(tmp_path):
    argv = arguments(launch(tmp_path, "start_position_inference_local.sh", overrides={
        "POSITION_QUEUE_MODE": "blend", "POSITION_EMA_ALPHA": "0.35",
        "POSITION_EMA_BLEND": "0.35", "NO_SEND": "1",
        "FRONT_CAMERA": "/dev/a front camera", "WRIST_CAMERA": "/dev/a wrist camera",
    }))
    assert value(argv, "--position-queue-mode") == "blend"
    assert value(argv, "--ema-alpha") == "0.35"
    assert value(argv, "--ema-blend") == "0.35"
    assert value(argv, "--front-camera") == "/dev/a front camera"
    assert value(argv, "--wrist-camera") == "/dev/a wrist camera"
    assert "--no-send" in argv
