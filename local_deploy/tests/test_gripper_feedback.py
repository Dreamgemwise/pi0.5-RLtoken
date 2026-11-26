"""Measured gripper input freshness; all tests use synthetic state, no hardware."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"examples/fr3_realtime"))
from common import RobotState
from gripper_feedback import check_gripper_feedback
import inference_position_client as client


def state(*, stamp=100., age=.02, width=.04, **changes):
    feedback = dict(version="gripper_feedback_v1", available=True, valid=True, fresh=True,
                    state_ts=stamp, age_sec=age, device_time_ms=1000, is_grasped=False,
                    command_pending=False, close_latched=True, fault_latched=False)
    feedback.update(changes)
    status = dict(action_space="joint_position", action_id=0, action_seq=0, control_error=False,
                  position_reference_backend="native",
                  position_plan=dict(version="time_aligned_queue_v1"), gripper_feedback=feedback)
    return RobotState(np.zeros(3),np.array([0,0,0,1]),width,
        np.array([.1,.2,.3,-2.2,.1,2.2,1.1]),100.02,status)


def test_real_width_updates_during_pending_grasp():
    # A pending command is not permission to use its desired binary state.
    for width in (.08,.065,.04):
        observation=state(width=width, command_pending=True)
        detail=check_gripper_feedback(observation,.25,100.03)
        assert detail["gripper_width_m"]==width and detail["gripper_command_pending"]
        assert observation.gripper_position_normalized==pytest.approx(1-width/.08)


def test_fresh_arm_message_does_not_hide_old_gripper():
    observation=state(stamp=97.6,age=2.42,width=.08)
    with pytest.raises(RuntimeError,match="Gripper feedback is stale"):
        check_gripper_feedback(observation,.25,100.03)
    # Also reject a bad/mislabelled age if the gripper receipt clock is old.
    observation.execution_status["gripper_feedback"]["age_sec"]=0.
    with pytest.raises(RuntimeError,match="stale"):
        check_gripper_feedback(observation,.25,100.03)


def test_transport_age_counts_and_pending_does_not_bypass_expiry():
    with pytest.raises(RuntimeError,match="stale"):
        check_gripper_feedback(state(command_pending=True),.25,100.31)
    with pytest.raises(RuntimeError,match="stale"):
        check_gripper_feedback(state(fresh=False),.25,100.03)


@pytest.mark.parametrize("changes,match", [
    ({"available":False},"required"), ({"valid":False},"invalid"),
    ({"fault_latched":True},"latched"), ({"state_ts":101.},"clock"),
    ({"age_sec":float('nan')},"Nonfinite"), ({"device_time_ms":True},"timestamp"),
    ({"is_grasped":1},"flag"), ({"version":"legacy"},"Rebuild"),
])
def test_invalid_or_latched_feedback_is_rejected(changes,match):
    with pytest.raises(RuntimeError,match=match):
        check_gripper_feedback(state(**changes),.25,100.03)


def test_protocol_required_and_nonfinite_width_rejected():
    observation=state();observation.execution_status.pop("gripper_feedback")
    with pytest.raises(RuntimeError,match="Rebuild"):
        check_gripper_feedback(observation,.25,100.03)
    with pytest.raises(RuntimeError,match="Nonfinite"):
        check_gripper_feedback(state(width=float('nan')),.25,100.03)


def test_position_client_checks_feedback_with_fresh_arm(monkeypatch):
    monkeypatch.setattr(client,"now",lambda:100.03)
    with pytest.raises(RuntimeError,match="Gripper feedback is stale"):
        client.check_robot_state(state(stamp=97.6,age=2.42),.25,"native",gripper_timeout=.25)


def test_stale_gripper_still_allows_explicit_exit_stop(monkeypatch):
    observation=state(stamp=97.6,age=2.42)
    monkeypatch.setattr(client,"now",lambda:100.03)
    sent=[]
    def send(chunk):
        sent.append(chunk)
        observation.execution_status["action_id"]=chunk.action_id
    sub=SimpleNamespace(latest=lambda:observation)
    client._shutdown_hold(sub,SimpleNamespace(send=send),50,1/15,.25)
    assert len(sent)==1 and sent[0].stop_requested


@pytest.mark.parametrize("initial_feedback_pending", [False, True])
def test_run_rejects_result_when_gripper_expires_during_inference(monkeypatch, initial_feedback_pending):
    """An in-flight result must not turn a sensor failure into another motion.

    The optional first poll has no valid gripper data yet; startup must wait
    for a measured packet before issuing the first request. Once running,
    expiry raises immediately and still permits the explicit exit stop.
    """
    observation=state()
    frames=np.zeros((32,32,3),np.uint8)
    requests,sent=[],[]
    polls=0
    restored_startup=False

    def latest():
        nonlocal polls,restored_startup
        polls+=1
        if initial_feedback_pending and not restored_startup:
            if polls==1:
                observation.execution_status["gripper_feedback"]["valid"]=False
            else:
                observation.execution_status["gripper_feedback"]["valid"]=True
                restored_startup=True
        return observation

    values=np.repeat(np.r_[observation.joint_position,.5][None],50,axis=0).astype(np.float32)

    class FakePolicy:
        _ws=SimpleNamespace(close=lambda:None)

        def get_server_metadata(self):
            return dict(action_space="joint_position", action_horizon=50, action_dim=8,
                        policy_dt=1/15, joint7_output_offset_rad=0., rtc_enabled=True)

        def infer(self,element):
            assert observation.execution_status["gripper_feedback"]["valid"]
            requests.append(element)
            if len(requests)==2:
                # Arm capture time remains recent. Only the independent
                # measured gripper receipt becomes old while inference runs.
                observation.execution_status["gripper_feedback"].update(
                    state_ts=97.6,age_sec=2.42,fresh=True)
            elif len(requests)>2:
                pytest.fail("Client kept requesting actions with stale gripper feedback")
            return {"actions":values.copy()}

    class FakePusher:
        def bound_send(self,timeout):
            assert timeout==1000

        def send(self,chunk):
            sent.append(chunk)
            status=observation.execution_status
            status["action_id"]=chunk.action_id
            status["action_seq"]=len(sent)
            status["position_plan"]={
                "version":"time_aligned_queue_v1", "action_id":chunk.action_id,
                "start_ts":observation.capture_ts, "policy_dt":1/15, "blend_duration":.2,
                "times":[0.,4.], "positions":[observation.joint_position.tolist()]*2,
                "velocities":np.zeros((2,7)).tolist(),
                "gripper_targets":[.5]*50, "gripper_origin":.5,
            }

        def close(self):
            pass

    subscriber=SimpleNamespace(latest=latest,close=lambda:None)
    stream=SimpleNamespace(latest=lambda:frames.copy(),close=lambda:None)
    monkeypatch.setattr(client,"now",lambda:100.03)
    monkeypatch.setattr(client.time,"sleep",lambda _:None)
    monkeypatch.setattr(client.websocket_client_policy,"WebsocketClientPolicy",lambda *args:FakePolicy())
    monkeypatch.setattr(client,"RobotStateSubscriber",lambda *args:subscriber)
    monkeypatch.setattr(client,"ActionPusher",lambda *args:FakePusher())
    monkeypatch.setattr(client,"ZedStream",lambda *args:stream)
    monkeypatch.setattr(client,"validate_camera_pair",lambda *args:{})
    args=SimpleNamespace(
        gripper_state_timeout=.25,position_reference_mode="native",request_hz=1000.,
        max_chunk_age=.5,state_timeout=.25,ema_alpha=.35,ema_blend=.35,boundary_blend_steps=0,
        diagnostic_log=None,diagnostic_image_every=0,policy_host="fake",policy_port=8012,
        robot_ip="fake",front_camera="fake",wrist_camera="fake",camera_mode="HD720",
        camera_eye="LEFT",camera_fourcc="YUYV",front_transform="none",wrist_transform="none",
        no_rtc=False,rtc_execute_horizon=15,rtc_guidance=.3,prompt="Insert red block",
        no_send=False,display=False,
    )
    with pytest.raises(RuntimeError,match="Gripper feedback is stale"):
        client.run(args)
    assert len(requests)==2
    assert len(sent)==2
    assert not sent[0].stop_requested
    assert sent[1].stop_requested
    assert observation.execution_status["action_id"]==sent[1].action_id
    if initial_feedback_pending:
        assert restored_startup
