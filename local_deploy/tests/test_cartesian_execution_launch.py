"""Verify the Cartesian adapter launchers without GPU or robot I/O."""
import pytest

from test_position_queue_launch import arguments, launch, value


def test_cartesian_execution_server_uses_native_pose_and_distinct_units(tmp_path):
    argv = arguments(launch(tmp_path, "start_robot_cartesian_policy_local.sh", args=["--check-config"]))
    assert any(arg.endswith("/cartesian_robot_server") for arg in argv)
    assert value(argv, "--max-translation-velocity") == "0.05"
    assert value(argv, "--max-translation-acceleration") == "0.15"
    assert value(argv, "--max-translation-jerk") == "1.0"
    assert value(argv, "--max-rotation-velocity") == "0.3"
    assert value(argv, "--lookahead-sec") == "0.08"
    assert not any(arg in argv for arg in ["--dynamics-factor", "--ema-alpha", "--action-space", "--controller-mode"])
    assert argv[-1] == "--check-config"


def test_cartesian_client_is_plain_sampling_on_its_own_port(tmp_path,monkeypatch):
    monkeypatch.delenv("CAMERA_FRAME_TIMEOUT",raising=False)
    argv = arguments(launch(tmp_path, "start_cartesian_inference_local.sh"))
    assert "examples/fr3_realtime/inference_cartesian_client.py" in argv
    assert value(argv, "--policy-port") == "8013"
    assert value(argv, "--request-hz") == "3.0"
    assert not any(x.startswith("--ik") for x in argv)
    assert value(argv, "--camera-frame-timeout") == "0.25"
    assert not any(x.startswith("--rtc") or x.startswith("--ema") for x in argv)


def test_cartesian_client_preview_and_space_paths_are_preserved(tmp_path):
    argv = arguments(launch(tmp_path, "start_cartesian_inference_local.sh", overrides={
        "NO_SEND": "1", "FRONT_CAMERA": "/dev/front camera", "CARTESIAN_POLICY_PORT": "8093",
        "CARTESIAN_DATASET": "/tmp/cartesian dataset",
        "CAMERA_FRAME_TIMEOUT": "0.12",
    }))
    assert "--no-send" in argv
    assert value(argv, "--front-camera") == "/dev/front camera"
    assert value(argv, "--dataset") == "/tmp/cartesian dataset"
    assert value(argv, "--policy-port") == "8093"
    assert not any(x.startswith("--ik") for x in argv)
    assert value(argv, "--camera-frame-timeout") == "0.12"


def test_remote_options_reach_cartesian_client_without_changing_action_clock(tmp_path):
    argv = arguments(launch(tmp_path, "start_cartesian_inference_local.sh", overrides={
        "POLICY_HOST": "10.10.30.187", "CARTESIAN_POLICY_PORT": "8010",
        "POLICY_EXPECTED_PRECISION": "bf16", "POLICY_FORCE_REFRESH": "1",
        "REQUEST_HZ": "1.5",
    }))
    assert value(argv, "--policy-host") == "10.10.30.187"
    assert value(argv, "--policy-port") == "8010"
    assert value(argv, "--policy-expected-precision") == "bf16"
    assert "--policy-force-refresh" in argv
    assert value(argv, "--request-hz") == "1.5"
    assert value(argv, "--max-chunk-age") == "0.5"


@pytest.mark.parametrize("filename", [
    "start_cartesian_inference_local.sh", "start_cartesian_ik_inference_local.sh",
])
@pytest.mark.parametrize("overrides", [{}, {
    "CARTESIAN_MAX_ORIENTATION_START_DEG": "0.1",
    "CARTESIAN_MAX_ORIENTATION_STEP_DEG": "0.1",
    "CARTESIAN_MAX_ORIENTATION_REPLAN_DEG": "0.1",
    "CARTESIAN_ORIENTATION_REPLAN_WINDOW_SEC": "0.01",
}])
def test_cartesian_launchers_pass_angle_limits_and_replan_window(tmp_path, filename, overrides, monkeypatch):
    for name in ["CARTESIAN_MAX_ORIENTATION_START_DEG", "CARTESIAN_MAX_ORIENTATION_STEP_DEG",
                 "CARTESIAN_MAX_ORIENTATION_REPLAN_DEG", "CARTESIAN_ORIENTATION_REPLAN_WINDOW_SEC"]:
        monkeypatch.delenv(name, raising=False)
    argv = arguments(launch(tmp_path, filename, overrides=overrides))
    assert value(argv, "--max-orientation-start-deg") == overrides.get("CARTESIAN_MAX_ORIENTATION_START_DEG", "5.0")
    assert value(argv, "--max-orientation-step-deg") == overrides.get("CARTESIAN_MAX_ORIENTATION_STEP_DEG", "5.0")
    assert value(argv, "--max-orientation-replan-deg") == overrides.get("CARTESIAN_MAX_ORIENTATION_REPLAN_DEG", "5.0")
    assert value(argv, "--orientation-replan-window-sec") == overrides.get("CARTESIAN_ORIENTATION_REPLAN_WINDOW_SEC", "0.5")
    assert value(argv, "--max-chunk-age") == "0.5"
    assert value(argv, "--state-timeout") == "0.25"
    if filename == "start_cartesian_ik_inference_local.sh":
        assert value(argv, "--max-ik-joint-jump") == "0.15"
