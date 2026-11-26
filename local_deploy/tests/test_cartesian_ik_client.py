"""IK adapter contracts and lifecycle checks without policy/camera/robot IO."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/fr3_realtime"))
import inference_cartesian_ik_client as client
from cartesian_action_plan import load_cartesian_contract
from cartesian_kinematics import NominalFr3Kinematics
from common import RobotState

DATASET = ROOT / "datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
Q = np.array([.09255766123533249, .01652565412223339, .23077096045017242,
              -2.3538546562194824, -.030089683830738068, 2.2036571502685547,
              1.3130764961242676], dtype=np.float32)


def status(**changes):
    return {"action_space": "joint_position", "position_reference_backend": "otg",
            "position_queue_mode": "direct_suffix", "action_id": 0, "control_error": False,
            "gripper_feedback": {"version": "gripper_feedback_v1", "available": True,
                "valid": True, "fresh": True, "is_grasped": False, "command_pending": False,
                "close_latched": False, "fault_latched": False, "state_ts": 100.09,
                "age_sec": 0., "device_time_ms": 1}, **changes}


def robot_state(**changes):
    return RobotState(np.array([.5, .1, .2]), np.array([0., 0., 0., 1.]),
                      .08, Q.copy(), 100.09, status(**changes))


def test_prepare_ik_preserves_raw_joint_convention_gripper_and_unexpired_rows():
    contract = load_cartesian_contract(DATASET)
    solver = NominalFr3Kinematics(contract["urdf"], contract["urdf_sha256"])
    joints = np.repeat(Q[None], 50, axis=0).astype(np.float64)
    joints[:, 0] += np.linspace(0, .015, 50)
    poses = np.array([solver.pose(q) for q in joints])
    raw = np.column_stack([poses, np.linspace(.1, .9, 50)])
    before = raw.copy()
    normalized, solved, _, details = client.prepare_ik_actions(raw, contract, solver, Q, .14)
    np.testing.assert_array_equal(raw, before)
    np.testing.assert_array_equal(solved[:, 7], normalized[:, 7])
    np.testing.assert_array_equal(solved[:2, :7], np.repeat(Q[None], 2, axis=0))
    assert details["first_solved_row"] == 2
    assert details["expired_prefix_kind"] == "seed_placeholder_not_for_execution"
    assert solved.dtype == np.float32 and solved.shape == (50, 8)
    for row in [2, 17, 49]:
        actual = solver.pose(solved[row, :7])
        np.testing.assert_allclose(actual[:3], poses[row, :3], atol=1e-5, rtol=0)
        assert (Rotation.from_quat(actual[3:]).inv() * Rotation.from_quat(poses[row, 3:])).magnitude() < 1e-4
    # IK receives and returns hardware-angle q7, not the pi0.5 observation offset.
    assert abs(solved[2, 6] - Q[6]) < .02


def test_joint_message_keeps_original_capture_clock_and_all_rows():
    state = robot_state()
    actions = np.column_stack([np.repeat(Q[None], 50, axis=0), np.linspace(0, 1, 50)]).astype(np.float32)
    chunk = client.make_joint_chunk(actions, state, 1 / 15, 42)
    wire = chunk.to_msg()
    assert wire["action_space"] == "joint_position"
    assert wire["capture_ts"] == wire["trajectory_start_ts"] == state.capture_ts
    assert wire["actions_shape"] == [50, 8]
    assert wire["policy_dt"] == 1 / 15 and wire["action_id"] == 42
    np.testing.assert_array_equal(np.frombuffer(wire["actions"], np.float32).reshape(50, 8), actions)
    np.testing.assert_array_equal(wire["origin_joint_position"], Q)


def test_reachable_ik_rotation_above_default_angle_threshold_is_rejected():
    from cartesian_orientation import OrientationLimits, OrientationValidationError

    contract = load_cartesian_contract(DATASET)
    solver = NominalFr3Kinematics(contract["urdf"], contract["urdf_sha256"])
    target_q = Q.astype(np.float64).copy()
    target_q[0] += .12  # About6.9degrees, within the existing .15rad IK joint bound.
    target = solver.pose(target_q)
    raw = np.repeat(np.r_[target, .8][None], 50, axis=0)
    with pytest.raises(OrientationValidationError, match="orientation start"):
        client.prepare_ik_actions(raw, contract, solver, Q, .1)
    _, solved, _, details = client.prepare_ik_actions(raw, contract, solver, Q, .1,
        orientation_limits=OrientationLimits(max_start_angle_deg=8.))
    angles = details["orientation_validation"]
    assert angles["start_angle_deg"] > 5.
    assert angles["accepted"] is True
    actual = solver.pose(solved[1, :7])
    np.testing.assert_allclose(actual[:3], target[:3], atol=1e-5, rtol=0)
    assert (Rotation.from_quat(actual[3:]).inv() * Rotation.from_quat(target[3:])).magnitude() < 1e-4


@pytest.mark.parametrize("change", [
    {"action_space": "absolute_cartesian_pose"},
    {"position_reference_backend": "native"},
    {"position_queue_mode": "blend"},
    {"controller_mode": "cartesian"},
    {"action_id": 12345},
    {"control_error": True},
])
def test_incompatible_server_or_foreign_trajectory_is_refused(monkeypatch, change):
    monkeypatch.setattr(client, "now", lambda: 100.1)
    with pytest.raises(RuntimeError):
        client.check_ik_robot_state(robot_state(**change), .25, .25, set())


def test_real_legacy_direct_suffix_feedback_without_controller_field_is_accepted(monkeypatch):
    monkeypatch.setattr(client, "now", lambda: 100.1)
    actual = client.check_ik_robot_state(robot_state(), .25, .25, set())
    assert actual["position_queue_mode"] == "direct_suffix"


def test_stale_feedback_does_not_prevent_freshly_timestamped_exit_brake(monkeypatch):
    monkeypatch.setattr(client, "now", lambda: 102.1)
    state = robot_state()
    sent = []
    events = []
    actions = np.column_stack([np.repeat(Q[None], 50, axis=0), np.zeros(50)]).astype(np.float32)

    class Pusher:
        def send(self, chunk):
            sent.append(chunk)
            state.execution_status["action_id"] = chunk.action_id

    diagnostic = SimpleNamespace(emit=lambda event, **fields: events.append((event, fields)))
    client._shutdown_brake(SimpleNamespace(latest=lambda: state), Pusher(), actions, state, 1 / 15, diagnostic)
    assert len(sent) == 1 and sent[0].stop_requested
    assert sent[0].capture_ts == sent[0].trajectory_start_ts == 102.1
    assert sent[0].action_space == "joint_position"
    np.testing.assert_array_equal(sent[0].actions, actions)


def lifecycle(monkeypatch, *, preview=False, bad_second=False, warmup_stale=False, ik_stale_second=False):
    """Real FK/IK + fake transport/cameras/clock; no possible hardware access."""
    from test_cartesian_client import metadata

    contract = load_cartesian_contract(DATASET)
    solver = NominalFr3Kinematics(contract["urdf"], contract["urdf_sha256"])
    poses = np.repeat(np.r_[solver.pose(Q), .8][None], 50, axis=0)
    poses[:, 0] += .001
    clock = {"now": 100.1}
    active = status()
    requests, sends, creates, events, seeds = [], [], [], [], []

    def state():
        stamp = clock["now"] - .01
        active["gripper_feedback"]["state_ts"] = stamp
        return RobotState(np.array([.5, .1, .2]), np.array([0, 0, 0, 1]), .08,
                          Q.copy(), stamp, active)

    class Policy:
        _ws = SimpleNamespace(close=lambda: None)
        def get_server_metadata(self):
            return metadata()
        def infer(self, element):
            requests.append(element)
            if len(requests) > 1 and not bad_second and not ik_stale_second:
                raise KeyboardInterrupt
            clock["now"] += .8 if warmup_stale else .11
            result = poses.copy()
            if bad_second and len(requests) == 2:
                result[10, 3:7] = 0
            return {"actions": result}

    class Pusher:
        def __init__(self, *args):
            creates.append(args)
        def bound_send(self, *args):
            pass
        def send(self, chunk):
            sends.append(chunk)
            active["action_id"] = chunk.action_id
        def close(self):
            pass

    class Stream:
        def __init__(self, *args):
            pass
        def latest(self):
            return np.zeros((32, 32, 3), np.uint8)
        def latest_with_timestamp(self):
            return self.latest(), clock["now"] - .02
        def close(self):
            pass

    class Journal:
        def __init__(self, *args):
            pass
        def emit(self, event, **fields):
            events.append({"event": event, **fields})
        def save_inputs(self, *args):
            return {}
        def close(self):
            pass

    def solve(actions, seed, *, first_row):
        seeds.append(np.asarray(seed).copy())
        result = solver.solve_chunk(actions, seed, first_row=first_row)
        if ik_stale_second and len(requests) == 2:
            clock["now"] += .6
        return result

    monkeypatch.setattr(client, "load_cartesian_contract", lambda *args: contract)
    monkeypatch.setattr(client, "NominalFr3Kinematics", lambda *args, **kwargs: SimpleNamespace(solve_chunk=solve, pose=solver.pose))
    monkeypatch.setattr(client, "validate_camera_pair", lambda *args: {})
    monkeypatch.setattr(client.websocket_client_policy, "WebsocketClientPolicy", lambda *args: Policy())
    monkeypatch.setattr(client, "RobotStateSubscriber", lambda *args: SimpleNamespace(latest=state, close=lambda: None))
    monkeypatch.setattr(client, "ActionPusher", Pusher)
    monkeypatch.setattr(client, "ZedStream", Stream)
    monkeypatch.setattr(client, "DiagnosticLog", Journal)
    monkeypatch.setattr(client, "now", lambda: clock["now"])
    monkeypatch.setattr(client.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(client.time, "sleep", lambda *args: None)
    args = SimpleNamespace(dataset=DATASET, urdf=None, max_ik_joint_jump=.15, request_hz=1000.,
        max_chunk_age=.5, state_timeout=.25, gripper_state_timeout=.25, camera_frame_timeout=.25,
        diagnostic_log=None, diagnostic_image_every=0, front_camera="fake-front", wrist_camera="fake-wrist",
        policy_host="fake-policy", policy_port=8013, robot_ip="fake-robot", no_send=preview,
        camera_mode="HD720", camera_eye="LEFT", camera_fourcc="YUYV", front_transform="none",
        wrist_transform="none", prompt="Insert", display=False)
    return args, requests, sends, creates, events, seeds


def test_full_adapter_sends_joint_targets_with_plain_model_sampling_and_raw_ik_seed(monkeypatch):
    args, requests, sends, creates, events, seeds = lifecycle(monkeypatch)
    client.run(args)
    assert len(creates) == 1 and len(sends) == 2
    assert not sends[0].stop_requested and sends[1].stop_requested
    assert sends[0].action_space == "joint_position"
    assert sends[0].capture_ts == sends[0].trajectory_start_ts == pytest.approx(100.09)
    np.testing.assert_array_equal(seeds[0], Q)
    np.testing.assert_allclose(requests[0]["observation/joint_position"][6], Q[6] - np.pi / 4, atol=1e-7)
    assert requests[0]["action_space"] == "absolute_cartesian_pose"
    assert not any(k in requests[0] for k in ["enable_rtc", "prev_action_chunk", "inference_delay"])
    np.testing.assert_array_equal(sends[0].actions[:, 7], np.full(50, .8, dtype=np.float32))
    assert any(e["event"] == "cartesian_ik_chunk_sent" for e in events)


@pytest.mark.parametrize("preview", [False, True])
def test_h15_metadata_is_rejected_before_robot_camera_stream_or_inference_io(monkeypatch, preview):
    from test_cartesian_client import metadata

    args, requests, sends, creates, events, seeds = lifecycle(monkeypatch, preview=preview)
    closed = []
    def forbidden_io(*args, **kwargs):
        pytest.fail("H15 must be rejected before opening robot or camera streams or requesting inference")
    policy = SimpleNamespace(get_server_metadata=lambda: metadata(action_horizon=15), infer=forbidden_io,
                             _ws=SimpleNamespace(close=lambda: closed.append(True)))
    monkeypatch.setattr(client.websocket_client_policy, "WebsocketClientPolicy", lambda *args: policy)
    for resource in ["RobotStateSubscriber", "ActionPusher", "ZedStream"]:
        monkeypatch.setattr(client, resource, forbidden_io)

    with pytest.raises(ValueError, match="IK comparison requires H50 policy metadata; received H15"):
        client.run(args)
    assert not requests and not sends and not creates and not seeds
    assert closed == [True]
    assert not any(e["event"] == "cartesian_ik_policy_connected" for e in events)


def test_preview_converts_with_ik_but_never_constructs_sender_or_sends_exit(monkeypatch):
    args, requests, sends, creates, events, seeds = lifecycle(monkeypatch, preview=True)
    client.run(args)
    assert requests and seeds
    assert not sends and not creates
    assert any(e["event"] == "cartesian_ik_chunk_preview" for e in events)


def test_stale_warmup_does_not_invoke_ik_or_send_any_chunk(monkeypatch):
    args, _, sends, _, events, seeds = lifecycle(monkeypatch, warmup_stale=True)
    client.run(args)
    assert not seeds and not sends
    assert any(e["event"] == "cartesian_ik_stale_chunk_dropped" for e in events)


def test_invalid_runtime_chunk_is_not_sent_and_requests_continuous_brake(monkeypatch):
    args, requests, sends, _, events, _ = lifecycle(monkeypatch, bad_second=True)
    with pytest.raises(ValueError, match="quaternion"):
        client.run(args)
    assert len(requests) == 2 and len(sends) == 2
    assert not sends[0].stop_requested and sends[1].stop_requested
    assert any(e["event"] == "cartesian_ik_output_rejected" for e in events)


def test_result_becoming_stale_during_ik_is_rejected_and_brakes(monkeypatch):
    args, requests, sends, _, events, _ = lifecycle(monkeypatch, ik_stale_second=True)
    with pytest.raises(RuntimeError, match="IK conversion became stale"):
        client.run(args)
    assert len(requests) == 2 and len(sends) == 2
    assert not sends[0].stop_requested and sends[1].stop_requested
    rejection = [e for e in events if e["event"] == "cartesian_ik_stale_chunk_dropped"]
    assert rejection[-1]["stage"] == "after_ik"
