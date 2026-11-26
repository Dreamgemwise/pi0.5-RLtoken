"""Exercise the explicit launch profile using harmless delegates only."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


DEPLOY = Path(__file__).resolve().parents[1]
EXPECTED = {
    "POSITION_DEPLOY_PROFILE": "position_1p5hz_overlap5",
    "CONTROLLER_MODE": "joint",
    "POSITION_REFERENCE_MODE": "otg",
    "POSITION_QUEUE_MODE": "blend",
    "POSITION_LOOKAHEAD_SEC": "0.08",
    "DYNAMICS_FACTOR": "0.2",
    "POSITION_ACCELERATION_FACTOR": "0.1",
    "POSITION_JERK_FACTOR": "0.04",
    "POSITION_OVERLAP_STEPS": "5",
    "POSITION_MIN_OVERLAP_STEPS": "4",
    "REQUEST_HZ": "1.5",
    "POSITION_EMA_ALPHA": "0.35",
    "POSITION_EMA_BLEND": "0.35",
    "BOUNDARY_BLEND_STEPS": "0",
    "RTC_EXECUTE_HORIZON": "15",
    "RTC_GUIDANCE": "0.3",
    "GRIPPER_STATE_TIMEOUT": "0.25",
}
PRESERVED = {
    "ROBOT_FCI_IP": "192.0.2.2",
    "ROBOT_HOST": "192.0.2.3",
    "FRONT_CAMERA": "/dev/test front camera",
    "WRIST_CAMERA": "/dev/test wrist camera",
    "POSITION_POLICY_DIR": "/tmp/model path with spaces",
    "POSITION_POLICY_PORT": "18012",
    "NO_SEND": "1",
}
CAPTURE = (
    "import json, os, sys\n"
    f"keys={list(EXPECTED) + list(PRESERVED)!r}\n"
    "print(json.dumps({'argv':sys.argv[1:],'env':{key:os.environ.get(key) for key in keys}}))\n"
)


def environment():
    return dict(os.environ, **PRESERVED, CONTROLLER_MODE="cartesian", REQUEST_HZ="3.0",
                POSITION_OVERLAP_STEPS="0", DYNAMICS_FACTOR="0.02")


def verify(result):
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout.splitlines()[-1])
    assert data["env"] == EXPECTED | PRESERVED
    return data


def test_profile_overrides_only_agreed_tuning_values():
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; exec "$2" -c "$3"', "profile-test",
         str(DEPLOY / "profiles/position_1p5hz_overlap5.sh"), sys.executable, CAPTURE],
        env=environment(), capture_output=True, text=True,
    )
    verify(result)


@pytest.mark.parametrize("wrapper,delegate,args", [
    ("start_robot_position_1p5hz_local.sh", "start_robot_position_server_local.sh",
     ["--check-config", "--bind", "127.0.0.1"]),
    ("start_position_inference_1p5hz_local.sh", "start_position_inference_local.sh",
     ["--no-send", "--prompt", "Insert the red block; literal $(text) and spaces"]),
])
def test_wrapper_preserves_args_and_runs_from_any_directory(tmp_path, wrapper, delegate, args):
    # Stubs replace the base launchers, so neither installed environments nor
    # a camera, model, network socket or robot can be accessed by this test.
    deploy = tmp_path / "deployment with spaces"
    (deploy / "profiles").mkdir(parents=True)
    shutil.copy2(DEPLOY / wrapper, deploy / wrapper)
    shutil.copy2(DEPLOY / "profiles/position_1p5hz_overlap5.sh",
                 deploy / "profiles/position_1p5hz_overlap5.sh")
    stub = deploy / delegate
    stub.write_text(f"#!{sys.executable}\n" + CAPTURE)
    stub.chmod(0o755)
    result = subprocess.run(["bash", str(deploy / wrapper), *args], cwd=tmp_path,
                            env=environment(), capture_output=True, text=True)
    data = verify(result)
    assert data["argv"] == args
    assert "approximate 5+5, not fixed 10-step dwell" in result.stdout
