"""Inference journals must observe commands without changing hardware payloads.

All cameras, state subscriptions, policy connections, and action sockets below
are fake. Running these tests never opens a device or a network connection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "fr3_realtime"))

from common import RobotState
from diagnostic_log import DiagnosticLog
import inference_client as client


def _read_events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def inference_harness(monkeypatch, tmp_path):
    state = RobotState(
        eef_pos=np.zeros(3, np.float32),
        eef_quat_xyzw=np.array([0, 0, 0, 1], np.float32),
        gripper_width=0.03,
        joint_position=np.arange(7, dtype=np.float32),
        capture_ts=time.time(),
    )
    frame = np.full((40, 60, 3), [80, 30, 170], np.uint8)
    actions = np.arange(128, dtype=np.float32).reshape(16, 8) / 1000
    args = argparse.Namespace(
        robot_ip="unused",
        front_camera="fake-front",
        wrist_camera="fake-wrist",
        camera_width=60,
        camera_height=40,
        camera_fps=30,
        camera_eye="LEFT",
        camera_fourcc="YUYV",
        policy_host="unused",
        policy_port=8011,
        resize_size=224,
        flip_front=False,
        flip_wrist=False,
        front_transform="none",
        wrist_transform="none",
        record_dir=None,
        prompt="test insert",
        request_hz=1e6,
        display=False,
        record_fps=15,
        diagnostic_log=str(tmp_path / "inference.jsonl"),
        diagnostic_image_every=0,
    )
    harness = SimpleNamespace(
        state=state,
        frame=frame,
        actions=actions,
        args=args,
        observations=[],
        sent=[],
        interrupt_send=False,
        before_send=None,
        policy_calls=0,
        closed=set(),
    )

    class FakeSubscriber:
        def __init__(self, *_):
            pass

        def latest(self):
            return state

        def close(self):
            harness.closed.add("subscriber")

    class FakeCamera:
        def __init__(self, *_args, **_kwargs):
            pass

        def latest(self):
            return frame.copy()

        def close(self):
            harness.closed.add("camera")

    class FakePolicy:
        def __init__(self, *_):
            self.calls = 0

        def get_server_metadata(self):
            return {}

        def infer(self, observation):
            self.calls += 1
            harness.policy_calls += 1
            if self.calls > 1:
                raise KeyboardInterrupt
            harness.observations.append(observation)
            return {"actions": actions.copy(), "server_timing": {"infer_ms": 2.0}}

    class FakePusher:
        def __init__(self, *_):
            pass

        def send(self, chunk):
            if harness.before_send is not None:
                harness.before_send()
            if harness.interrupt_send:
                raise KeyboardInterrupt
            harness.sent.append(chunk)

        def bound_send(self, timeout_ms):
            assert timeout_ms > 0

        def close(self):
            harness.closed.add("pusher")

    monkeypatch.setattr(client, "RobotStateSubscriber", FakeSubscriber)
    monkeypatch.setattr(client, "ZedStream", FakeCamera)
    monkeypatch.setattr("inference_client._wsclient.WebsocketClientPolicy", FakePolicy)
    monkeypatch.setattr(client, "ActionPusher", FakePusher)
    return harness


def test_journal_preserves_full_actions_and_model_joint_offset(inference_harness):
    harness = inference_harness
    hardware_q_before = harness.state.joint_position.copy()
    harness.args.diagnostic_image_every = 1

    with pytest.raises(KeyboardInterrupt):
        client.run(harness.args)

    assert len(harness.sent) == 1
    sent = harness.sent[0]
    np.testing.assert_array_equal(sent.actions, harness.actions)
    assert sent.actions.shape == (16, 8)
    assert sent.capture_ts == harness.state.capture_ts
    assert sent.policy_dt == 1 / 15.0
    np.testing.assert_array_equal(harness.state.joint_position, hardware_q_before)
    expected_model_q = hardware_q_before.copy()
    expected_model_q[6] -= np.float32(np.pi / 4)
    np.testing.assert_array_equal(harness.observations[0]["observation/joint_position"], expected_model_q)

    log_path = Path(harness.args.diagnostic_log)
    records = _read_events(log_path)
    events = [row["event"] for row in records]
    assert events.index("request_start") < events.index("policy_result") < events.index("send_start")
    assert events.index("send_start") < events.index("send_complete") < events.index("loop_complete")
    assert events[-2:] == ["session_interrupted", "session_end"]
    prediction = next(row for row in records if row["event"] == "policy_result")
    np.testing.assert_array_equal(np.asarray(prediction["actions"], dtype=np.float32), harness.actions)
    inputs = next(row for row in records if row["event"] == "request_start")
    assert inputs["gripper_width_m"] == harness.state.gripper_width
    assert inputs["capture_ts"] == harness.state.capture_ts
    completion = next(row for row in records if row["event"] == "loop_complete")
    assert len(completion["images"]) == 2
    for relative_path in completion["images"].values():
        assert (log_path.parent / relative_path).is_file()


def test_send_start_is_flushed_before_interrupted_send(inference_harness):
    harness = inference_harness
    log_path = Path(harness.args.diagnostic_log)
    harness.interrupt_send = True

    def check_pre_send_flush():
        assert _read_events(log_path)[-1]["event"] == "send_start"

    harness.before_send = check_pre_send_flush
    with pytest.raises(KeyboardInterrupt):
        client.run(harness.args)

    records = _read_events(log_path)
    events = [row["event"] for row in records]
    assert "send_start" in events
    assert "send_error" in events
    assert "send_complete" not in events
    assert not harness.sent
    error = next(row for row in records if row["event"] == "send_error")
    assert error["exception_type"] == "KeyboardInterrupt"
    assert events[-1] == "session_end"


def test_disabled_journal_never_writes_images(monkeypatch):
    def forbidden_write(*_args, **_kwargs):
        pytest.fail("disabled diagnostics attempted an image write")

    monkeypatch.setattr("diagnostic_log.cv2.imwrite", forbidden_write)
    diagnostic = DiagnosticLog(None, image_every=3)
    diagnostic.emit("unused", actions=np.ones((16, 8), np.float32))
    assert not diagnostic.enabled
    assert diagnostic.save_inputs(1, {}) == {}
    diagnostic.close()


def test_nonfinite_diagnostics_are_strict_json(tmp_path):
    path = tmp_path / "nonfinite.jsonl"
    diagnostic = DiagnosticLog(str(path))
    diagnostic.emit("values", values=np.array([np.nan, np.inf, -np.inf]), scalar=np.float32(np.nan))
    diagnostic.close()

    def reject_nonstandard_number(value):
        raise AssertionError(f"Non-standard JSON number: {value}")

    record = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_nonstandard_number)
    assert record["values"] == ["nan", "inf", "-inf"]
    assert record["scalar"] == "nan"
    assert isinstance(record["unix_s"], float)
    assert isinstance(record["monotonic_s"], float)


def _enable_sync(harness):
    harness.args.synchronous = True
    harness.args.sync_action_steps = 0
    harness.args.sync_timeout = 8.0
    harness.args.sync_state_timeout = 0.25
    harness.args.sync_position_tolerance = 0.01
    harness.args.sync_velocity_tolerance = 0.02
    harness.args.sync_settle_time = 0.1
    harness.args.sync_completion = "consumed"
    harness.args.sync_max_tracking_error = 0.03
    harness.args.sync_stability_tolerance = 0.0005
    harness.state.execution_status = {
        "action_id": 0, "trajectory_active": False,
        "commanded_joint_position": harness.state.joint_position.tolist(),
    }


def test_sync_wait_finishes_before_next_inference(inference_harness, monkeypatch):
    harness = inference_harness
    _enable_sync(harness)
    waited = []

    def fake_wait(subscriber, **kwargs):
        assert harness.policy_calls == 1
        assert len(harness.sent) == 1
        assert kwargs["action_id"] == harness.sent[0].action_id != 0
        assert kwargs["total_rows"] == 16
        assert kwargs["settle_time"] == 0.1
        assert kwargs["completion_mode"] == "consumed"
        assert kwargs["max_tracking_error"] == 0.03
        waited.append(kwargs["action_id"])
        return subscriber.latest()

    monkeypatch.setattr(client, "wait_for_execution", fake_wait)
    with pytest.raises(KeyboardInterrupt):
        client.run(harness.args)
    assert len(waited) == 1
    events = _read_events(Path(harness.args.diagnostic_log))
    completion = next(i for i, row in enumerate(events) if row["event"] == "sync_execution_complete")
    second_request = next(i for i, row in enumerate(events)
                          if row["event"] == "request_start" and row["request_id"] == 2)
    assert completion < second_request
    np.testing.assert_array_equal(harness.sent[0].actions, harness.actions)


def test_sync_timeout_exits_without_next_prediction(inference_harness, monkeypatch):
    harness = inference_harness
    _enable_sync(harness)

    def timeout(*_args, **_kwargs):
        raise TimeoutError("state stopped advancing")

    monkeypatch.setattr(client, "wait_for_execution", timeout)
    with pytest.raises(TimeoutError, match="state stopped advancing"):
        client.run(harness.args)
    assert harness.policy_calls == 1
    assert len(harness.sent) == 1
    assert harness.closed == {"camera", "subscriber", "pusher"}


@pytest.mark.parametrize("status, message", [
    (None, "execution_status"),
    ({"trajectory_active": True}, "仍在执行"),
])
def test_sync_requires_idle_feedback_before_sending(inference_harness, status, message):
    harness = inference_harness
    _enable_sync(harness)
    harness.state.execution_status = status
    with pytest.raises(RuntimeError, match=message):
        client.run(harness.args)
    assert not harness.sent
    assert harness.policy_calls == 0
    assert harness.closed == {"camera", "subscriber", "pusher"}


def test_sync_optional_prefix_waits_for_exact_sent_rows(inference_harness, monkeypatch):
    harness = inference_harness
    _enable_sync(harness)
    harness.args.sync_action_steps = 6

    def fake_wait(subscriber, **kwargs):
        assert kwargs["total_rows"] == 6
        assert kwargs["completion_mode"] == "consumed"
        np.testing.assert_array_equal(harness.sent[0].actions, harness.actions[:6])
        # No physical settling/position gate may be reintroduced after waiting.
        harness.state.execution_status["commanded_joint_position"] = (
            harness.state.joint_position + 0.04
        ).tolist()
        return subscriber.latest()

    monkeypatch.setattr(client, "wait_for_execution", fake_wait)
    with pytest.raises(KeyboardInterrupt):
        client.run(harness.args)
    assert len(harness.sent) == 1
    completed = next(row for row in _read_events(Path(harness.args.diagnostic_log))
                     if row["event"] == "sync_execution_complete")
    assert completed["completion_reason"] == "action_rows_consumed"
    assert completed["stopping_checks_enabled"] is False
    assert completed["max_joint_tracking_error_rad"] > 0.03


def test_sync_discards_slow_warmup_without_sending(inference_harness, monkeypatch):
    harness = inference_harness
    _enable_sync(harness)
    # Only the post-inference age is expired; no action may reach the pusher.
    ages = iter([harness.state.capture_ts] * 6 + [harness.state.capture_ts + 1.0])
    monkeypatch.setattr(client, "now", lambda: next(ages, harness.state.capture_ts))
    with pytest.raises(KeyboardInterrupt):
        client.run(harness.args)
    assert not harness.sent
    assert any(row["event"] == "sync_prediction_discarded"
               for row in _read_events(Path(harness.args.diagnostic_log)))
