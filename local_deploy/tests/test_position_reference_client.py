"""OTG feedback wait/ownership checks, with no robot or camera connection."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from test_position_action_plan import ORIGIN, constrained_status, fused_status
from common import RobotState
import inference_position_client as client


def state(status):
    return RobotState(np.zeros(3), np.array([0, 0, 0, 1]), .08, ORIGIN[:7], 100.2, status)


def test_waits_for_matching_prediction_after_adoption(monkeypatch):
    valid = constrained_status()
    pending = deepcopy(valid)
    pending.pop("position_reference")
    old = deepcopy(valid)
    old["position_reference"]["action_seq"] -= 1
    states = iter([state(pending), state(old), state(valid)])
    monkeypatch.setattr(client, "now", lambda: 100.21)
    monkeypatch.setattr(client.time, "sleep", lambda _: None)
    observation, status, plan, prefix = client.wait_for_position_reference(
        SimpleNamespace(latest=lambda: next(states)), reference_mode="otg",
        state_timeout=.25, horizon=50, owned_plans={77: object()},
    )
    assert plan.action_seq == status["action_seq"]
    np.testing.assert_array_equal(prefix, plan.prefix_at(observation.capture_ts, 50))
    assert prefix[-1, 0] > ORIGIN[0]+.1  # Never uses the fused goal fallback.


def test_missing_prediction_times_out_without_raw_fallback(monkeypatch):
    pending = constrained_status(0, 0)
    pending.pop("position_reference")
    monkeypatch.setattr(client, "now", lambda: 100.21)
    clock = iter([0., 2.])
    monkeypatch.setattr(client.time, "monotonic", lambda: next(clock))
    with pytest.raises(TimeoutError, match="matching OTG reference"):
        client.wait_for_position_reference(SimpleNamespace(latest=lambda: state(pending)),
            reference_mode="otg", state_timeout=.25, horizon=50, owned_plans={})


def test_pending_prediction_does_not_hide_stale_live_state(monkeypatch):
    pending = constrained_status()
    pending.pop("position_reference")
    monkeypatch.setattr(client, "now", lambda: 101.)
    with pytest.raises(RuntimeError, match="stale"):
        client.wait_for_position_reference(SimpleNamespace(latest=lambda: state(pending)),
            reference_mode="otg", state_timeout=.25, horizon=50, owned_plans={77: object()})


def test_checks_backend_and_action_ownership(monkeypatch):
    monkeypatch.setattr(client, "now", lambda: 100.21)
    with pytest.raises(RuntimeError, match="mode mismatch"):
        client.check_robot_state(state(fused_status()), .25, "otg")
    missing = constrained_status()
    missing.pop("position_reference_backend")
    with pytest.raises(RuntimeError, match="Rebuild"):
        client.check_robot_state(state(missing), .25, "otg")
    with pytest.raises(RuntimeError, match="not owned"):
        client.wait_for_position_reference(SimpleNamespace(latest=lambda: state(constrained_status())),
            reference_mode="otg", state_timeout=.25, horizon=50, owned_plans={})


def test_initial_hold_uses_controller_prediction(monkeypatch):
    monkeypatch.setattr(client, "now", lambda: 100.21)
    _, _, plan, prefix = client.wait_for_position_reference(
        SimpleNamespace(latest=lambda: state(constrained_status(0, 0))), reference_mode="otg",
        state_timeout=.25, horizon=50, owned_plans={})
    assert plan.action_id == 0 and prefix[-1, 0] > ORIGIN[0]+.1


def test_rtc_suffix_refuses_ema_and_other_chain_changes():
    assert not client.validate_execution_mode("rtc_suffix", "otg", ema_alpha=.35, ema_blend=0, no_rtc=False)
    assert not client.validate_execution_mode("rtc_suffix", "otg", ema_alpha=1, ema_blend=.8, no_rtc=False)
    assert client.validate_execution_mode("blend", "otg", ema_alpha=.35, ema_blend=.35, no_rtc=False)
    with pytest.raises(ValueError, match="post-generation EMA"):
        client.validate_execution_mode("rtc_suffix", "otg", ema_alpha=.35, ema_blend=.35, no_rtc=False)
    with pytest.raises(ValueError, match="continuous OTG"):
        client.validate_execution_mode("rtc_suffix", "native", ema_alpha=1, ema_blend=0, no_rtc=False)
    with pytest.raises(ValueError, match="RTC generation"):
        client.validate_execution_mode("rtc_suffix", "otg", ema_alpha=1, ema_blend=0, no_rtc=True)


def test_queue_mode_feedback_cannot_silently_enable_legacy_blending(monkeypatch):
    monkeypatch.setattr(client, "now", lambda: 100.21)
    status = constrained_status()
    with pytest.raises(RuntimeError, match="position_queue_mode feedback"):
        client.check_robot_state(state(status), .25, "otg", queue_mode="rtc_suffix")
    # Old binaries may still serve the explicitly selected baseline only.
    client.check_robot_state(state(status), .25, "otg", queue_mode="blend")
    status["position_queue_mode"] = "blend"
    with pytest.raises(RuntimeError, match="queue mode mismatch"):
        client.check_robot_state(state(status), .25, "otg", queue_mode="rtc_suffix")
    status["position_queue_mode"] = "rtc_suffix"
    client.check_robot_state(state(status), .25, "otg", queue_mode="rtc_suffix")
    native = fused_status()
    native["position_queue_mode"] = "rtc_suffix"
    with pytest.raises(RuntimeError, match="continuous OTG"):
        client.check_robot_state(state(native), .25, "native", queue_mode="rtc_suffix")


def test_suffix_client_sends_raw_actions_and_logs_chain(monkeypatch):
    from test_position_action_plan import actions, metadata
    frames = np.zeros((32, 32, 3), np.uint8)
    status = constrained_status(0, 0)
    status["position_queue_mode"] = "rtc_suffix"
    status["gripper_feedback"] = {
        "version": "gripper_feedback_v1", "available": True, "valid": True, "fresh": True,
        "state_ts": 100.2, "age_sec": 0., "device_time_ms": 1, "is_grasped": False,
        "command_pending": False, "close_latched": False, "fault_latched": False,
    }
    observation = state(status)
    events, sent, requests = [], [], []

    class Policy:
        _ws = SimpleNamespace(close=lambda: None)
        def get_server_metadata(self): return metadata()
        def infer(self, value):
            requests.append(value)
            if len(requests) > 1: raise KeyboardInterrupt
            return {"actions": actions()}

    class Pusher:
        def bound_send(self, timeout): pass
        def send(self, chunk):
            sent.append(chunk)
            observation.execution_status["action_id"] = chunk.action_id
            observation.execution_status["action_seq"] += 1
            reference = observation.execution_status["position_reference"]
            reference["action_id"] = chunk.action_id
            reference["action_seq"] = observation.execution_status["action_seq"]
        def close(self): pass

    class Diagnostic:
        def __init__(self, *args): pass
        def emit(self, event, **fields): events.append(dict(event=event, **fields))
        def save_inputs(self, *args): return {}
        def close(self): pass

    subscriber = SimpleNamespace(latest=lambda: observation, close=lambda: None)
    stream = SimpleNamespace(latest=lambda: frames.copy(), close=lambda: None)
    monkeypatch.setattr(client, "now", lambda: 100.21)
    monkeypatch.setattr(client, "validate_camera_pair", lambda *args: {})
    monkeypatch.setattr(client.websocket_client_policy, "WebsocketClientPolicy", lambda *args: Policy())
    monkeypatch.setattr(client, "RobotStateSubscriber", lambda *args: subscriber)
    monkeypatch.setattr(client, "ActionPusher", lambda *args: Pusher())
    monkeypatch.setattr(client, "ZedStream", lambda *args: stream)
    monkeypatch.setattr(client, "DiagnosticLog", Diagnostic)
    args = SimpleNamespace(
        request_hz=1000, max_chunk_age=.5, state_timeout=.25, ema_alpha=.35, ema_blend=0,
        boundary_blend_steps=0, diagnostic_log=None, diagnostic_image_every=0,
        policy_host="fake", policy_port=8012, no_rtc=False, robot_ip="fake",
        front_camera="fake", wrist_camera="fake", camera_mode="HD720", camera_eye="LEFT",
        camera_fourcc="YUYV", front_transform="none", wrist_transform="none",
        rtc_execute_horizon=15, prompt="Insert", rtc_guidance=.3, no_send=False, display=False,
        position_reference_mode="otg", position_queue_mode="rtc_suffix",
    )
    client.run(args)
    assert len(sent) == 2 and sent[-1].stop_requested
    np.testing.assert_array_equal(sent[0].actions, actions())
    request = next(e for e in events if e["event"] == "position_request_start")
    result = next(e for e in events if e["event"] == "position_chunk_sent")
    session = next(e for e in events if e["event"] == "position_session_start")
    for e in (session, request, result):
        assert e["queue_mode"] == "rtc_suffix" and not e["ema_applied"]
    assert request["inference_delay_basis"] == "capture_to_send_age_plus_margin"
    assert request["adoption_margin_ms"] == 10
    assert result["capture_to_send_ms"] == pytest.approx(10)
    assert result["fusion_location"] == "none_rtc_suffix"
    np.testing.assert_array_equal(requests[0]["prev_action_chunk"],
                                  client.ConstrainedPositionPlan.from_status(constrained_status(0, 0)).prefix_at(100.2, 50))
