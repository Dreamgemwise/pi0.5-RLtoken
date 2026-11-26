import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"examples/fr3_realtime"))
from examples.fr3_rlt_base40k.control import ControlSession, flange_from_ee, integrate_twist
from examples.fr3_rlt_base40k.xbox import AxisFilter


def feedback(session,**changes):
    return {"rlt_control":dict(version="fr3_base40k_rlt_v1",session_id=session.session_id,
                               epoch=session.epoch,owner=session.owner,**changes)}


def test_ownership_epochs_and_command_ids():
    session = ControlSession(123)
    packets = [session.packet("handoff",owner="hold",lease_sec=.25),session.packet("heartbeat"),
               session.packet("handoff",owner="policy",lease_sec=.25),
               session.packet("handoff",owner="human",lease_sec=.25)]
    assert [p["command_id"] for p in packets] == [1,2,3,4]
    assert [p["epoch"] for p in packets] == [1,1,2,3]
    assert len({p["session_id"] for p in packets}) == 1
    assert all(p["planner_recovery_ack"]==0 for p in packets if p["kind"]=="handoff")


def test_expired_epoch_cannot_silently_resume():
    session = ControlSession(123)
    session.packet("handoff",owner="policy",lease_sec=.25)
    state = feedback(session)
    state["rlt_control"]["epoch"] += 1
    state["rlt_control"]["owner"] = "hold"
    with pytest.raises(RuntimeError,match="lease expired"):
        session.observe(state)
    assert session.owner == "hold"


def planner_feedback(session, *, count=1, epoch=None):
    state=feedback(session,planner_recovery_count=count,planner_last_error_code=-111,
                   planner_recovery_hold=True,lease_fresh=True)
    state["rlt_control"].update(owner="hold",epoch=session.epoch+1 if epoch is None else epoch)
    return state


def test_planner_recovery_preserves_session_and_requires_explicit_motion_handoff():
    session=ControlSession(123)
    session.packet("handoff",owner="policy",lease_sec=.25)
    recovered=planner_feedback(session)
    assert session.observe(recovered)==recovered["rlt_control"]
    assert session.owner=="hold" and session.epoch==2
    assert session.take_recovery()["planner_recovery_count"]==1
    assert session.take_recovery() is None
    session.observe(recovered)
    assert session.take_recovery() is None
    assert session.packet("heartbeat")["owner"]=="hold"
    resumed=session.packet("handoff",owner="human",lease_sec=.25)
    assert resumed["epoch"]==3 and resumed["planner_recovery_ack"]==1


@pytest.mark.parametrize("pending_count",[1,2,3])
def test_planner_recovery_discards_unadopted_reserved_handoffs(pending_count):
    session=ControlSession(123)
    session.packet("handoff",owner="policy",lease_sec=.25)
    pending=[session.packet("handoff",owner="human",lease_sec=.25) for _ in range(pending_count)]
    # The server failed before adopting these handoffs. Their epochs may
    # even exceed its recovery epoch, but their acknowledgement stays stale.
    session.observe(planner_feedback(session,epoch=2))
    assert session.owner=="hold" and session.take_recovery() is not None
    assert session.epoch==2 and all(p["planner_recovery_ack"]==0 for p in pending)
    assert session.packet("handoff",owner="human",lease_sec=.25)["planner_recovery_ack"]==1


@pytest.mark.parametrize("change",[dict(lease_fresh=False),dict(owner="human"),
                                   dict(planner_recovery_hold=False),dict(planner_last_error_code=-100)])
def test_recovery_cannot_disguise_expired_or_unconfirmed_control(change):
    session=ControlSession(123)
    session.packet("handoff",owner="policy",lease_sec=.25)
    state=planner_feedback(session)
    state["rlt_control"].update(change)
    with pytest.raises(RuntimeError,match="fresh confirmed hold"):
        session.observe(state)


def test_later_lease_expiration_is_not_hidden_by_old_recovery_count():
    session=ControlSession(123)
    session.packet("handoff",owner="policy",lease_sec=.25)
    state=planner_feedback(session)
    session.observe(state)
    session.take_recovery()
    state["rlt_control"].update(epoch=session.epoch+1,lease_fresh=False,planner_recovery_hold=False)
    with pytest.raises(RuntimeError,match="lease expired"):
        session.observe(state)


@pytest.mark.parametrize("change,match",[(dict(session_id=456),"another session"),
                                       (dict(stop_latched=True),"stop remains latched"),
                                       (dict(version="legacy"),"dedicated")])
def test_wrong_owner_or_stop_refused(change,match):
    session = ControlSession(123)
    state = feedback(session)
    state["rlt_control"].update(change)
    with pytest.raises(RuntimeError,match=match):
        session.observe(state)


def test_old_controller_without_recovery_feedback_is_refused_before_motion():
    from types import SimpleNamespace
    from examples.fr3_rlt_base40k.rollout import check_state
    status=dict(action_space="absolute_cartesian_pose",controller_mode="cartesian",
                cartesian_reference_backend="cartesian_otg",controller_supported_horizons=[50],
                rlt_control=dict(version="fr3_base40k_rlt_v1"))
    with pytest.raises(RuntimeError,match="重启终端2"):
        check_state(SimpleNamespace(capture_ts=time.time(),execution_status=status))


def test_flange_conversion_keeps_tool_rotation_and_translation():
    flange,tool = np.eye(4),np.eye(4)
    flange[:3,3] = [.5,.2,.1]
    flange[:3,:3] = Rotation.from_euler("xyz",[.1,.2,.3]).as_matrix()
    tool[:3,3] = [0,0,.1034]
    tool[:3,:3] = Rotation.from_euler("z",-45,degrees=True).as_matrix()
    result = flange_from_ee((flange@tool).flatten(order="F"),tool.flatten(order="F"))
    np.testing.assert_allclose(result[:3],flange[:3,3],atol=1e-12)
    np.testing.assert_allclose(Rotation.from_quat(result[3:]).as_matrix(),flange[:3,:3],atol=1e-12)


def test_teleop_bounds_lead_and_does_not_euler_add_quaternion():
    pose = np.array([.5,.2,.1,0,0,0,1.])
    result = integrate_twist(pose,[1,1,1,1,2,3],.1,pose)
    assert np.linalg.norm(result[:3]-pose[:3]) <= .005000001
    assert Rotation.from_quat(result[3:]).magnitude() <= .04000001
    assert abs(np.linalg.norm(result[3:])-1) < 1e-12
    with pytest.raises(ValueError):
        integrate_twist(pose,np.zeros(6),1.,pose)


def test_tested_gamepad_directions_and_speed_bound():
    filt = AxisFilter()
    twist = filt.twist(dict(dpad_y=-1,dpad_x=-1,right_y=-1),1/15)
    assert twist[0]>0 and twist[1]>0 and twist[2]>0
    assert np.linalg.norm(twist[:3]) <= .030000001
    filt.reset()
    assert not filt.filtered.any()
    assert filt.twist(dict(left_x=1.),1/15)[3] < 0


def test_legacy_evdev_constants_are_supported(monkeypatch):
    from types import SimpleNamespace
    from examples.fr3_rlt_base40k.xbox import Xbox
    names = ["ABS_X","ABS_Y","ABS_RX","ABS_RY","ABS_Z","ABS_RZ","ABS_HAT0X","ABS_HAT0Y",
             "BTN_A","BTN_B","BTN_X","BTN_Y","BTN_TL","BTN_TR","BTN_SELECT","BTN_START","EV_ABS","EV_KEY"]
    codes = SimpleNamespace(**{name:index for index,name in enumerate(names)})
    class Device:
        name = "simulated legacy XInput"
        path = "/not/a/hardware/device"
        def __init__(self,path): pass
        def capabilities(self): return {codes.EV_ABS:[codes.ABS_X],codes.EV_KEY:[codes.BTN_TR]}
        def active_keys(self): return []
        def absinfo(self,code): return SimpleNamespace(min=-1,max=1,value=0)
        def read(self): raise BlockingIOError()
        def close(self): pass
    monkeypatch.setitem(sys.modules,"evdev",SimpleNamespace(InputDevice=Device,ecodes=codes,list_devices=lambda:["fake"]))
    reader = Xbox()
    try:
        for _ in range(20):
            if reader.state.receipt_monotonic:
                break
            time.sleep(.005)
        assert reader.latest().buttons==frozenset()
        assert reader.keys["x"]==codes.BTN_X and reader.keys["y"]==codes.BTN_Y
    finally:
        reader.close()


def test_replay_files_are_finalized_one_episode_at_a_time(tmp_path):
    from examples.fr3_rlt_base40k.rollout import Journal
    journal = Journal(tmp_path)
    metadata = dict(rlt_source_id="sft-hash",rlt_token_id="token-hash")
    journal.emit("session_start",metadata=metadata)
    for i in range(2):
        journal.emit("episode_start",timestamp=100.+i)
        pending = list((tmp_path/"episodes").glob("*.pending"))
        assert len(pending)==1
        journal.emit("episode_end",timestamp=100.+i+.1,success=False,done=True)
    journal.close()
    episodes = sorted((tmp_path/"episodes").glob("*.jsonl"))
    assert len(episodes)==2 and not list((tmp_path/"episodes").glob("*.pending"))
    for episode in episodes:
        records = [json.loads(row) for row in episode.read_text().splitlines()]
        assert [row["event"] for row in records] == ["episode_start","episode_end"]
        assert records[0]["contract"] == metadata


def test_replay_disk_failure_is_not_silently_ignored(tmp_path,monkeypatch):
    from examples.fr3_rlt_base40k.rollout import Journal
    journal = Journal(tmp_path)
    monkeypatch.setattr(journal.master,"emit",lambda *args,**kwargs:journal.master.close())
    with pytest.raises(OSError,match="journal failed"):
        journal.emit("test_event")
    journal.close()


def test_base_worker_normalizes_quaternions_before_actor(monkeypatch):
    import examples.fr3_rlt_base40k.rollout as rollout
    from openpi_client import websocket_client_policy
    metadata = dict(action_space="absolute_cartesian_pose",pose_kind="nominal_model_base_to_flange_fk",
                    base_frame="fr3_link0",target_frame="fr3_link8",position_units="m",
                    orientation="quaternion_xyzw",observation_state="joint_position_plus_gripper",
                    dataset_observation_column="observation.joint_state",action_dim=8,rtc_enabled=False,
                    gripper_convention="closed_fraction",action_horizon=50,policy_dt=1/15,action_dt=1/15,
                    joint7_input_offset_rad=float(np.pi/4),joint7_output_offset_rad=0.,
                    initialization_model="pi05_base",rlt_protocol="fr3_base40k_rlt_v1",rlt_config_name="pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k",rlt_source_id="base-only-source")
    raw = np.tile([.5,.2,.1,0,0,0,.2,1.],(50,1))
    class FakePolicy:
        def __init__(self,*args): pass
        def get_server_metadata(self): return metadata
        def infer(self,obs): return dict(actions=raw.copy())
    monkeypatch.setattr(websocket_client_policy,"WebsocketClientPolicy",FakePolicy)
    monkeypatch.setattr(rollout,"source_fingerprint",lambda path:{"id":"base-only-source"})
    worker = rollout.PolicyWorker("unused",0,None,dict(xyz_min_m=np.zeros(3),xyz_max_m=np.ones(3)))
    worker.requests.put(dict(obs={},critical=False,owner="policy"))
    result = worker.results.get(timeout=2)
    worker.stop.set()
    worker.thread.join(timeout=1)
    assert result["source"]=="BASE" and worker.error is None
    np.testing.assert_allclose(np.linalg.norm(result["actions"][:,3:7],axis=1),1.)
    np.testing.assert_allclose(result["result"]["raw_actions"],raw)


@pytest.mark.parametrize("change", [
    {"action_horizon": 15}, {"initialization_model": "pi05_droid"},
    {"rlt_protocol": "fr3_rlt_v1"}, {"rlt_config_name": "another_config"},
    {"rlt_source_id": ""},
])
def test_another_model_or_old_service_is_refused(change):
    from examples.fr3_rlt_base40k.rollout import validate_base_policy_metadata, CONFIG_NAME, PROTOCOL
    metadata = dict(action_space="absolute_cartesian_pose",pose_kind="nominal_model_base_to_flange_fk",
                    base_frame="fr3_link0",target_frame="fr3_link8",position_units="m",
                    orientation="quaternion_xyzw",observation_state="joint_position_plus_gripper",
                    dataset_observation_column="observation.joint_state",action_dim=8,rtc_enabled=False,
                    gripper_convention="closed_fraction",action_horizon=50,policy_dt=1/15,action_dt=1/15,
                    joint7_input_offset_rad=float(np.pi/4),joint7_output_offset_rad=0.,
                    initialization_model="pi05_base",rlt_protocol=PROTOCOL,
                    rlt_config_name=CONFIG_NAME,rlt_source_id="base40k-source")
    assert validate_base_policy_metadata(metadata) == (50, 1/15)
    with pytest.raises((ValueError, RuntimeError)):
        validate_base_policy_metadata({**metadata, **change})


def test_h50_execution_after_one_second_remains_anchored(monkeypatch):
    from types import SimpleNamespace
    import examples.fr3_rlt_base40k.rollout as rollout
    events = []
    log = SimpleNamespace(emit=lambda event, **fields: events.append((event,fields)))
    state = SimpleNamespace(capture_ts=102., execution_status={
        "rlt_control": {"target_source":"policy", "epoch":1, "owner":"policy",
                        "target_pose_flange":[.5,.2,.2,0,0,0,1,0], "target_timestamp":102.08,
                        "reference_pose_ee":np.eye(4).flatten(order="F").tolist()},
        "action_id":7, "completed_rows":30, "cartesian_braking":False,
        "gripper_feedback":{}},)
    monkeypatch.setattr(rollout, "measured_flange", lambda state: np.zeros(7))
    monkeypatch.setattr(rollout, "proprio", lambda state: np.zeros(30))
    rollout.emit_execution(log,state,{7:{"capture_ts":100.,"source":"BASE"}})
    assert events[0][0] == "execution"
    state.capture_ts = 104.
    rollout.emit_execution(log,state,{7:{"capture_ts":100.,"source":"BASE"}})
    assert events[-1][0] == "execution_unanchored"
