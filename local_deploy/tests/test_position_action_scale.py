"""Exercise scale units and the actual no-RTC send lifecycle without hardware."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/fr3_realtime"))
import inference_position_client as client
from common import RobotState
from position_action_plan import bidirectional_ema, scale_joint_position_actions
from test_position_action_plan import ORIGIN, actions, constrained_status, metadata
from test_position_queue_launch import arguments, launch, value


def test_scale_uses_one_raw_joint_anchor_and_preserves_gripper_and_signs():
    source = actions()
    source[:, 3] -= np.arange(50, dtype=np.float32) * .001
    source[:, 6] += .02
    source[:, 7] = np.linspace(0, 1, 50)
    original = source.copy()
    scaled = scale_joint_position_actions(source, ORIGIN[:7], .7)
    np.testing.assert_allclose(scaled[:, :7] - ORIGIN[:7],
                               .7 * (source[:, :7] - ORIGIN[:7]), atol=2e-7)
    np.testing.assert_array_equal(scaled[:, 7], source[:, 7])
    np.testing.assert_array_equal(source, original)
    assert scaled[0, 3] == ORIGIN[3]  # Never multiplies an absolute -2.2rad by .7.
    assert scaled[0, 6] == pytest.approx(ORIGIN[6] + .014)  # Raw q7, no offset.


def test_default_scale_preserves_every_float32_target_exactly():
    source = actions()
    scaled = scale_joint_position_actions(source, ORIGIN[:7], 1.)
    assert scaled.tobytes() == source.tobytes()
    assert not np.shares_memory(source, scaled)


@pytest.mark.parametrize("scale", [0., -.1, 1.01, np.nan, np.inf, True])
def test_invalid_or_amplifying_scale_is_rejected(scale):
    with pytest.raises(ValueError, match="scale"):
        scale_joint_position_actions(actions(), ORIGIN[:7], scale)


@pytest.mark.parametrize("anchor", [np.zeros(8), np.full(7, np.nan), np.full(7, 10.)])
def test_invalid_anchor_cannot_generate_a_wire_target(anchor):
    with pytest.raises(ValueError, match="anchor"):
        scale_joint_position_actions(actions(), anchor, .7)


@pytest.mark.parametrize("mode,no_rtc", [("rtc_suffix", True), ("blend", False)])
def test_scaling_refuses_to_modify_the_rtc_comparison(mode, no_rtc):
    args = SimpleNamespace(position_queue_mode=mode, position_reference_mode="otg",
                           action_scale=.7, no_rtc=no_rtc)
    with pytest.raises(ValueError, match="blend.*--no-rtc"):
        client.run(args)


def test_launcher_preserves_scale_and_no_rtc_arguments(tmp_path):
    argv = arguments(launch(tmp_path, "start_position_inference_local.sh", overrides={
        "POSITION_ACTION_SCALE": ".7", "POSITION_QUEUE_MODE": "blend", "REQUEST_HZ": "2.0",
    }, args=["--no-rtc"]))
    assert value(argv, "--action-scale") == ".7"
    assert value(argv, "--request-hz") == "2.0"
    assert argv[-1] == "--no-rtc"


def test_launcher_default_keeps_original_amplitude(tmp_path):
    argv = arguments(launch(tmp_path, "start_position_inference_local.sh"))
    assert value(argv, "--action-scale") == "1.0"


def test_shrinking_cannot_hide_an_out_of_limits_prediction():
    predicted = actions()
    predicted[10, 3] = 0.  # FR3 J4 cannot reach zero radians in this chain.
    with pytest.raises(ValueError, match="outside FR3 joint limits"):
        scale_joint_position_actions(predicted, ORIGIN[:7], .1)


def test_actual_client_sends_scaled_post_ema_targets_and_untouched_exit_hold(monkeypatch):
    status = constrained_status(0, 0)
    status["position_queue_mode"] = "blend"
    status["gripper_feedback"] = dict(version="gripper_feedback_v1", available=True, valid=True,
        fresh=True, state_ts=100.2, age_sec=0., device_time_ms=1, is_grasped=False,
        command_pending=False, close_latched=False, fault_latched=False)
    observation = RobotState(np.zeros(3), np.array([0, 0, 0, 1]), .08, ORIGIN[:7], 100.2, status)
    sent, requests, journal = [], [], []
    predicted = actions()
    predicted[:, 6] += .02
    predicted[:, 7] = np.linspace(0, 1, 50)
    class Policy:
        _ws = SimpleNamespace(close=lambda: None)
        def get_server_metadata(self): return metadata()
        def infer(self, request):
            requests.append(request)
            if len(requests) > 1: raise KeyboardInterrupt
            return {"actions": predicted.copy()}
    class Pusher:
        def bound_send(self, timeout): pass
        def send(self, chunk):
            sent.append(chunk)
            status["action_id"] = chunk.action_id
            status["action_seq"] += 1
            status["position_reference"].update(action_id=chunk.action_id, action_seq=status["action_seq"])
        def close(self): pass
    class Diagnostic:
        def __init__(self, *args): pass
        def emit(self, event, **fields): journal.append(dict(event=event, **fields))
        def save_inputs(self, *args): return {}
        def close(self): pass
    stream = SimpleNamespace(latest=lambda: np.zeros((32, 32, 3), np.uint8), close=lambda: None)
    monkeypatch.setattr(client, "now", lambda: 100.21)
    monkeypatch.setattr(client, "validate_camera_pair", lambda *args: {})
    monkeypatch.setattr(client.websocket_client_policy, "WebsocketClientPolicy", lambda *args: Policy())
    monkeypatch.setattr(client, "RobotStateSubscriber", lambda *args: SimpleNamespace(latest=lambda: observation, close=lambda: None))
    monkeypatch.setattr(client, "ActionPusher", lambda *args: Pusher())
    monkeypatch.setattr(client, "ZedStream", lambda *args: stream)
    monkeypatch.setattr(client, "DiagnosticLog", Diagnostic)
    args = SimpleNamespace(action_scale=.7, no_rtc=True, position_queue_mode="blend", position_reference_mode="otg",
        request_hz=1000, max_chunk_age=.5, state_timeout=.25, gripper_state_timeout=.25,
        ema_alpha=.35, ema_blend=.35, boundary_blend_steps=0, diagnostic_log=None, diagnostic_image_every=0,
        policy_host="fake", policy_port=8012, robot_ip="fake", front_camera="fake", wrist_camera="fake",
        camera_mode="HD720", camera_eye="LEFT", camera_fourcc="YUYV", front_transform="none", wrist_transform="none",
        rtc_execute_horizon=15, prompt="Insert", rtc_guidance=.3, no_send=False, display=False)
    client.run(args)
    assert len(sent) == 2 and not sent[0].stop_requested and sent[1].stop_requested
    assert not any(k in requests[0] for k in ["prev_action_chunk", "enable_rtc", "execute_horizon"])
    post_ema = bidirectional_ema(predicted, .35, .35)
    expected = scale_joint_position_actions(post_ema, ORIGIN[:7], .7)
    np.testing.assert_array_equal(sent[0].actions, expected)
    np.testing.assert_array_equal(sent[0].actions[:, 7], post_ema[:, 7])
    np.testing.assert_array_equal(sent[0].origin_joint_position, ORIGIN[:7])
    assert sent[0].trajectory_start_ts == 100.2 and sent[0].policy_dt == 1 / 15
    np.testing.assert_array_equal(sent[1].actions, np.repeat(ORIGIN[None], 50, axis=0))
    record = next(e for e in journal if e["event"] == "position_chunk_sent")
    np.testing.assert_array_equal(record["post_ema_actions"], post_ema)
    np.testing.assert_array_equal(record["sent_actions"], expected)
    np.testing.assert_array_equal(record["action_scale_anchor_joints_rad"], ORIGIN[:7])
    assert record["action_scale"] == .7
