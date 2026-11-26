"""Exercise the real lift binary's offline branch; no robot or gripper access."""

import json
import subprocess
import sys

binary = sys.argv[1]
for duration in (3, 8, 60):
    result = subprocess.run(
        [binary, "--robot-ip", "192.0.2.1", "--time-to-go", str(duration), "--check-config"],
        capture_output=True, text=True, timeout=3,
    )
    assert result.returncode == 0, result.stderr
    config = json.loads(result.stdout)
    assert config["robot_connection_created"] is False
    assert config["gripper_connected"] is False and config["gripper_commands"] is False
    assert config["delta_z_m"] == .05 and config["coordinate_frame"] == "robot_base"
    assert config["controller_mode"] == "joint" and config["time_to_go"] == duration
    assert config["explicit_elbow"] is False

for invalid in ("0", "-1", "2.9", "60.1", "nan", "inf", "8seconds"):
    result = subprocess.run(
        [binary, "--time-to-go", invalid, "--check-config"], capture_output=True, text=True, timeout=3,
    )
    assert result.returncode != 0 and "stage=parse_arguments" in result.stderr

for options in (["--preview", "--check-config"], ["--no-gripper", "--check-config"]):
    result = subprocess.run([binary, *options], capture_output=True, text=True, timeout=3)
    assert result.returncode != 0

print("Lift offline CLI: fixed base-Z 5cm, Joint, gripper untouched, invalid arguments rejected")
