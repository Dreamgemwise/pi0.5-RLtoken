"""Exercise the real CLI's effective limits without constructing Robot."""
import json
import subprocess
import sys

binary=sys.argv[1]
base=[binary,"--robot-ip","127.0.0.1","--check-config"]
position=["--action-space","joint_position","--controller-mode","joint"]

def inspect(*args):
    data=json.loads(subprocess.check_output(base+list(args),text=True))
    assert data["robot_connection_created"] is False
    return data

default=inspect(*position,"--dynamics-factor","0.2")
assert default["position_acceleration_factor"]==.2 and default["position_jerk_factor"]==.2
custom=inspect(*position,"--dynamics-factor","0.2","--position-acceleration-factor","0.1", "--position-jerk-factor","0.02")
assert custom["controller_mode"]=="joint"
assert custom["dynamics_factor"]==.2 and custom["position_acceleration_factor"]==.1 and custom["position_jerk_factor"]==.02
jerk_only=inspect(*position,"--dynamics-factor","0.3","--position-jerk-factor","0.01")
assert jerk_only["position_acceleration_factor"]==.3 and jerk_only["position_jerk_factor"]==.01
legacy=inspect("--dynamics-factor","0.2")
assert legacy["action_space"]=="joint_velocity"
suffix=inspect(*position,"--position-queue-mode","rtc_suffix")
assert suffix["position_queue_mode"]=="rtc_suffix" and suffix["position_reference_mode"]=="otg"
direct_suffix=inspect(*position,"--position-queue-mode","direct_suffix")
assert direct_suffix["position_queue_mode"]=="direct_suffix" and direct_suffix["position_reference_mode"]=="otg"
blend=inspect(*position,"--position-queue-mode","blend","--position-reference-mode","native")
assert blend["position_queue_mode"]=="blend" and blend["position_reference_mode"]=="native"
for invalid in (
    position+["--position-queue-mode","rtc_suffix","--position-reference-mode","native"],
    position+["--position-queue-mode","rtc_suffix","--controller-mode","cartesian"],
    ["--position-queue-mode","rtc_suffix"],
    position+["--position-queue-mode","unknown"],
):
    result=subprocess.run(base+invalid,capture_output=True,text=True)
    assert result.returncode!=0
    assert "Connecting to Franka" not in result.stdout and "Phase: construct/connect" not in result.stdout
    assert "rtc_suffix" in result.stderr
for option in ("--position-acceleration-factor","--position-jerk-factor"):
    for invalid in ("0","-1","1.1","nan","inf"):
        result=subprocess.run(base+position+[option,invalid],capture_output=True,text=True)
        assert result.returncode!=0 and "factors must be in" in result.stderr
        assert "Connecting to Franka" not in result.stdout
    # Position overrides must not silently alter the old velocity chain.
    result=subprocess.run(base+[option,"0.1"],capture_output=True,text=True)
    assert result.returncode!=0 and "require --action-space" in result.stderr
print("Position derivative CLI, queue-mode/backend contracts and invalid settings passed; no robot connections")
