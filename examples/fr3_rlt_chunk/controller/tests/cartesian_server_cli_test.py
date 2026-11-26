"""Exercise the production CLI without creating a robot connection."""
import json
import subprocess
import sys

binary=sys.argv[1]
good=subprocess.run([binary,"--robot-ip","not-a-network-address","--check-config"],text=True,capture_output=True,check=True)
config=json.loads(good.stdout)
assert config["robot_connection_created"] is False
assert config["motion_generator"]=="CartesianPose" and config["controller_mode"]=="cartesian"
assert config["local_ik"] is False and config["joint_targets"] is False
assert config["sdk_rate_limiting"] is True and config["sdk_default_lowpass"] is True
assert config["max_translation_velocity"]==.05
assert config["controller_supported_horizons"]==[15,50]
for flags in [["--max-translation-velocity","nan"],["--max-translation-jerk","0"],
              ["--max-rotation-velocity","2"],["--lookahead-sec","-1"],
              ["--action-space","joint_position"],["--controller-mode","joint"]]:
    bad=subprocess.run([binary,"--robot-ip","not-a-network-address","--check-config",*flags],text=True,capture_output=True)
    assert bad.returncode!=0,(flags,bad.stdout,bad.stderr)
print("Native Cartesian offline CLI checks passed")
