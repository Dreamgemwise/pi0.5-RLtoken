"""Direct Cartesian protocol and full client lifecycle with fake IO."""
from pathlib import Path
import sys
from types import SimpleNamespace

import msgpack
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"examples/fr3_realtime"))
import inference_cartesian_client as client
from cartesian_action_plan import CartesianActionChunk, normalize_cartesian_actions, validate_cartesian_metadata
from common import RobotState

Q = np.array([.1,.2,.3,-2.2,.1,2.2,1.3],np.float32)
CONTRACT = {"urdf":"fake.urdf", "urdf_sha256":"fake_hash", "xyz_min_m":np.array([.3,0.,.1]),
            "xyz_max_m":np.array([.6,.3,.5]), "workspace_margin_m":.05}


def metadata(**changes):
    return {"action_space":"absolute_cartesian_pose", "pose_kind":"nominal_model_base_to_flange_fk",
        "base_frame":"fr3_link0", "target_frame":"fr3_link8", "position_units":"m",
        "orientation":"quaternion_xyzw", "observation_state":"joint_position_plus_gripper",
        "dataset_observation_column":"observation.joint_state", "action_horizon":50, "action_dim":8,
        "rtc_enabled":False, "gripper_convention":"closed_fraction", "policy_dt":1/15, "action_dt":1/15,
        "joint7_input_offset_rad":np.pi/4, "joint7_output_offset_rad":0., **changes}


def poses(horizon=50):
    x=np.repeat(np.array([[.45,.1,.3,0.,0.,0.,1.,.9375]]),horizon,axis=0)
    x[:,0]+=np.arange(horizon)*.0001
    return x


@pytest.mark.parametrize("changes",[
    {"action_space":"joint_position"}, {"target_frame":"fr3_hand_tcp"}, {"pose_kind":"measured_tcp"},
    {"base_frame":"world"}, {"orientation":"quaternion_wxyz"}, {"rtc_enabled":True}, {"action_dt":1/30},
    {"joint7_output_offset_rad":np.pi/4}, {"observation_state":"cartesian_pose"},
    {"action_horizon":True}, {"action_horizon":15.}, {"action_horizon":16},
    {"action_horizon":"15"}, {"action_horizon":None}, {"action_dim":32},
    {"policy_dt":1/30}, {"position_units":"mm"},
])
def test_metadata_disallows_wrong_model_frame_or_sampling(changes):
    with pytest.raises(ValueError,match="metadata mismatch"):
        validate_cartesian_metadata(metadata(**changes))


@pytest.mark.parametrize("horizon",[15,50])
def test_metadata_and_3d_quaternion_contract(horizon):
    assert validate_cartesian_metadata(metadata(action_horizon=horizon))==(horizon,1/15)
    a=poses(horizon);q=Rotation.from_euler("z",90,degrees=True).as_quat()
    a[:,3:7]=q*1.1;a[1::2,3:7]*=-1;a[0,7]=-1;a[-1,7]=2
    normalized,info=normalize_cartesian_actions(a,CONTRACT,horizon)
    np.testing.assert_allclose(np.linalg.norm(normalized[:,3:7],axis=1),1,atol=1e-7)
    np.testing.assert_allclose(Rotation.from_quat(normalized[0,3:7]).apply([1,0,0]),[0,1,0],atol=1e-7)
    assert info["quaternion_sign_flips"]==horizon//2 and info["gripper_values_clipped"]==2
    np.testing.assert_array_equal(normalized[:,:3],a[:,:3].astype(np.float32))
    assert normalized[0,7]==0 and normalized[-1,7]==1


@pytest.mark.parametrize("damage",["zero_quat","far_xyz","nan","wrong_shape"])
def test_illegal_model_poses_are_rejected(damage):
    a=poses()
    if damage=="zero_quat":a[4,3:7]=0
    elif damage=="far_xyz":a[20,0]=1.2
    elif damage=="nan":a[5,1]=np.nan
    else:a=a[:49]
    with pytest.raises(ValueError):normalize_cartesian_actions(a,CONTRACT)


@pytest.mark.parametrize("horizon,output_horizon",[(15,50),(50,15)])
def test_model_output_must_match_declared_horizon_without_padding(horizon,output_horizon):
    with pytest.raises(ValueError,match=f"Expected finite \\[{horizon},8\\]"):
        normalize_cartesian_actions(poses(output_horizon),CONTRACT,horizon)


@pytest.mark.parametrize("horizon",[15,50])
@pytest.mark.parametrize("stop_requested",[False,True])
def test_cartesian_wire_preserves_all_pose_rows_and_original_clock(horizon,stop_requested):
    actions=poses(horizon).astype(np.float32)
    chunk=CartesianActionChunk(actions,123.,1/15,42,stop_requested=stop_requested)
    wire=msgpack.unpackb(msgpack.packb(chunk.to_msg(),use_bin_type=True),raw=False)
    assert wire["actions_shape"]==[horizon,8]
    assert len(wire["actions"])==horizon*8*4
    np.testing.assert_array_equal(np.frombuffer(wire["actions"],np.float32).reshape(horizon,8),actions)
    assert wire["action_space"]=="absolute_cartesian_pose"
    assert wire["base_frame"]=="fr3_link0" and wire["target_frame"]=="fr3_link8"
    assert wire["pose_kind"]=="nominal_model_base_to_flange_fk"
    assert wire["orientation"]=="quaternion_xyzw" and wire["position_units"]=="m"
    assert wire["capture_ts"]==wire["trajectory_start_ts"]==123.
    assert wire["policy_dt"]==1/15 and wire["action_id"]==42
    assert wire["stop_requested"] is stop_requested
    assert not any("joint" in key for key in wire)


@pytest.mark.parametrize("damage",["shape","nan","nonunit","gripper","clock","timestamp","id","action_space"])
def test_invalid_direct_wire_payload_is_rejected(damage):
    c=CartesianActionChunk(poses(),123.,1/15,42)
    if damage=="shape":c.actions=c.actions[:49]
    elif damage=="nan":c.actions[0,0]=np.nan
    elif damage=="nonunit":c.actions[0,3:7]*=1.3
    elif damage=="gripper":c.actions[0,7]=2
    elif damage=="clock":c.policy_dt=1/30
    elif damage=="timestamp":c.capture_ts=np.nan
    elif damage=="id":c.action_id=True
    else:c.action_space="joint_position"
    with pytest.raises(ValueError):c.to_msg()


def harness(monkeypatch,*,preview=False,stale_infer=False,invalid_second=False,stale_second=False,
            stale_camera=None,camera_stalls_after_send=False,server_changes=None,horizon=50,lifecycle=None):
    clock={"now":100.1};events=[];requests=[];sent=[];pusher_creations=[]
    lifecycle=[] if lifecycle is None else lifecycle
    received_at={"front":clock["now"]-(.02 if camera_stalls_after_send else .3),
                 "wrist":clock["now"]-(.02 if camera_stalls_after_send else .3)}
    status={"action_space":"absolute_cartesian_pose","action_id":0,"action_seq":0,
            "cartesian_reference_backend":"cartesian_otg","cartesian_queue_mode":"direct_suffix",
            "controller_mode":"cartesian","control_error":False,
            "trajectory_active":False,"cartesian_braking":False,
            "controller_supported_horizons":[15,50],**(server_changes or {})}
    status["F_T_EE"] = np.eye(4).reshape(16, order="F").tolist()
    def state():
        stamp=clock["now"]-.01
        status["gripper_feedback"]={"version":"gripper_feedback_v1","available":True,"valid":True,"fresh":True,
            "is_grasped":False,"command_pending":False,"close_latched":False,"fault_latched":False,
            "state_ts":stamp,"age_sec":0.,"device_time_ms":1}
        return RobotState(np.array([.5,.1,.2]),np.array([0,0,0,1]),.08,Q.copy(),stamp,status)
    class Policy:
        def __init__(self):
            lifecycle.append("policy_connect")
            self._ws=SimpleNamespace(close=lambda:lifecycle.append("policy_close"))
        def get_server_metadata(self):
            lifecycle.append("policy_metadata")
            return metadata(action_horizon=horizon)
        def infer(self,element):
            lifecycle.append("policy_infer")
            requests.append(element)
            if len(requests)>1 and not invalid_second and not stale_second:raise KeyboardInterrupt
            clock["now"]+=.8 if stale_infer or (stale_second and len(requests)==2) else .11
            a=poses(horizon)
            if invalid_second and len(requests)==2:a[3,3:7]=0
            return {"actions":a}
    class Pusher:
        def __init__(self,*args):
            lifecycle.append("sender_create")
            pusher_creations.append(args)
        def bound_send(self,*args):pass
        def send(self,chunk):
            sent.append(chunk);status["action_id"]=chunk.action_id;status["action_seq"]+=1
            if camera_stalls_after_send and not chunk.stop_requested:clock["now"]+=.3
        def close(self):pass
    class Journal:
        def __init__(self,*args):pass
        def emit(self,event,**fields):events.append(dict(event=event,**fields))
        def save_inputs(self,*args):return {}
        def close(self):pass
    class Stream:
        def __init__(self,source,*args):
            self.name="front" if source=="fake-front" else "wrist"
            lifecycle.append(f"camera_create_{self.name}")
        def latest(self):return np.zeros((32,32,3),np.uint8)
        def latest_with_timestamp(self):
            if self.name!=stale_camera:received_at[self.name]=clock["now"]-.02
            return self.latest(),received_at[self.name]
        def close(self):pass
    def camera_preflight(*args):
        lifecycle.append("camera_preflight")
        return {}
    def subscribe(*args):
        lifecycle.append("controller_subscribe")
        return SimpleNamespace(latest=state,close=lambda:lifecycle.append("controller_close"))
    monkeypatch.setattr(client,"load_cartesian_contract",lambda *args:CONTRACT)
    monkeypatch.setattr(client,"validate_camera_pair",camera_preflight)
    monkeypatch.setattr(client.websocket_client_policy,"WebsocketClientPolicy",lambda *args:Policy())
    monkeypatch.setattr(client,"RobotStateSubscriber",subscribe)
    monkeypatch.setattr(client,"ActionPusher",Pusher)
    monkeypatch.setattr(client,"ZedStream",Stream)
    monkeypatch.setattr(client,"DiagnosticLog",Journal)
    monkeypatch.setattr(client,"now",lambda:clock["now"])
    monkeypatch.setattr(client.time,"monotonic",lambda:clock["now"])
    monkeypatch.setattr(client.time,"sleep",lambda *args:None)
    args=SimpleNamespace(dataset=Path("fake"),request_hz=1000.,max_chunk_age=.5,state_timeout=.25,
        gripper_state_timeout=.25,camera_frame_timeout=.25,diagnostic_log=None,diagnostic_image_every=0,
        front_camera="fake-front",wrist_camera="fake-wrist",policy_host="fake",policy_port=8013,robot_ip="fake",
        no_send=preview,camera_mode="HD720",camera_eye="LEFT",camera_fourcc="YUYV",front_transform="none",
        wrist_transform="none",prompt="Insert",display=False)
    return args,events,requests,sent,pusher_creations,status,state,clock


@pytest.mark.parametrize("horizon",[15,50])
def test_client_sends_direct_poses_and_keeps_joint_input_only(monkeypatch,horizon):
    args,events,requests,sent,_,_,_,_=harness(monkeypatch,horizon=horizon)
    client.run(args)
    assert len(sent)==2 and not sent[0].stop_requested and sent[1].stop_requested
    assert sent[0].action_space=="absolute_cartesian_pose" and sent[0].actions.shape==(horizon,8)
    assert sent[1].actions.shape==(horizon,8)
    assert sent[1].to_msg()["actions_shape"]==[horizon,8]
    np.testing.assert_allclose(requests[0]["observation/joint_position"][6],Q[6]-np.pi/4,atol=1e-7)
    assert requests[0]["action_space"]=="absolute_cartesian_pose"
    assert not any(k in requests[0] for k in ["prev_action_chunk","inference_delay","enable_rtc",
        "execute_horizon","mask_prefix_delay","max_guidance_weight"])
    np.testing.assert_array_equal(sent[0].actions,poses(horizon).astype(np.float32))
    assert sent[0].trajectory_start_ts==pytest.approx(100.09)
    e=next(e for e in events if e["event"]=="cartesian_chunk_sent")
    assert e["execution_action_space"]==e["model_action_space"]=="absolute_cartesian_pose"
    assert e["reference_backend"]=="cartesian_otg" and e["controller_mode"]=="cartesian"
    assert not e["rtc_enabled"] and not e["ema_applied"]
    assert not any(k.startswith("ik_") for k in e)
    request=next(e for e in events if e["event"]=="cartesian_request_start")
    assert request["front_image_age_ms"]==pytest.approx(20.)
    assert request["wrist_image_age_ms"]==pytest.approx(20.)


@pytest.mark.parametrize("horizon",[15,50])
@pytest.mark.parametrize("preview",[False,True])
def test_controller_readiness_precedes_sender_and_camera_initialization(monkeypatch,horizon,preview):
    lifecycle=[]
    args,_,_,_,_,_,_,_=harness(monkeypatch,horizon=horizon,preview=preview,lifecycle=lifecycle)
    check=client.check_cartesian_robot_state
    def checked(*args,**kwargs):
        status=check(*args,**kwargs)
        lifecycle.append("controller_ready")
        return status
    monkeypatch.setattr(client,"check_cartesian_robot_state",checked)
    client.run(args)
    expected=["policy_connect","policy_metadata","controller_subscribe","controller_ready",
              "camera_preflight"]
    if not preview:expected.append("sender_create")
    expected.extend(["camera_create_front","camera_create_wrist"])
    assert lifecycle[:len(expected)]==expected
    assert lifecycle.index("policy_infer")>lifecycle.index("camera_create_wrist")
    if preview:assert "sender_create" not in lifecycle


@pytest.mark.parametrize("preview",[False,True])
@pytest.mark.parametrize("braking,active",[(False,True),(True,False)])
def test_foreign_action_rejects_before_sender_or_camera_initialization(monkeypatch,preview,braking,active):
    lifecycle=[]
    args,events,requests,sent,created,_,_,_=harness(monkeypatch,preview=preview,lifecycle=lifecycle,
        server_changes={"action_id":123,"action_seq":7,"cartesian_braking":braking,"trajectory_active":active})
    with pytest.raises(RuntimeError,match="not owned") as error:
        client.run(args)
    message=str(error.value)
    assert "控制端仍保留上一轮动作/停止状态，必须先重启终端2，仅重启终端4无效" in message
    for detail in ["action_id=123","seq=7",f"braking={braking}",f"trajectory_active={active}"]:
        assert detail in message
    assert not requests and not sent and not created
    assert not any(event.startswith(("camera_","sender_")) for event in lifecycle)
    assert lifecycle[-2:]==["controller_close","policy_close"]
    assert next(e for e in events if e["event"]=="cartesian_session_error")["error"]==message


@pytest.mark.parametrize("preview",[False,True])
@pytest.mark.parametrize("missing",["controller_state","fresh_gripper_feedback"])
def test_controller_readiness_timeout_does_not_open_sender_or_cameras(monkeypatch,preview,missing):
    lifecycle=[]
    args,_,requests,sent,created,_,state,clock=harness(monkeypatch,preview=preview,lifecycle=lifecycle)
    def latest():
        if missing=="controller_state":return None
        actual=state()
        actual.execution_status["gripper_feedback"]["fresh"]=False
        return actual
    monkeypatch.setattr(client,"RobotStateSubscriber",lambda *args:SimpleNamespace(
        latest=latest,close=lambda:lifecycle.append("controller_close")))
    monkeypatch.setattr(client.time,"sleep",lambda duration:clock.__setitem__("now",clock["now"]+duration))
    with pytest.raises(TimeoutError,match="请先启动或检查终端2"):
        client.run(args)
    assert clock["now"]>=110.1
    assert not requests and not sent and not created
    assert not any(event.startswith(("camera_","sender_")) for event in lifecycle)
    assert lifecycle[-2:]==["controller_close","policy_close"]


def test_client_has_no_application_side_ik_or_joint_target_imports():
    source=Path(client.__file__).read_text()
    assert "from cartesian_kinematics" not in source
    assert "from inference_position_client" not in source
    assert "PositionPlan" not in source and "solve_chunk" not in source


@pytest.mark.parametrize("horizon",[15,50])
def test_preview_has_zero_sends_including_exit(monkeypatch,horizon):
    args,events,requests,sent,created,status,_,_=harness(monkeypatch,preview=True,horizon=horizon)
    status.pop("controller_supported_horizons")
    client.run(args)
    assert len(requests)==2 and not sent and not created
    assert any(e["event"]=="cartesian_chunk_preview" for e in events)


@pytest.mark.parametrize("supported",[None,[],[50],[True,15],[15.],["15"],(15,50),[15,"50"]])
def test_h15_rejects_missing_or_malformed_controller_capability_before_inference(monkeypatch,supported):
    lifecycle=[]
    args,_,requests,sent,created,status,_,_=harness(monkeypatch,horizon=15,lifecycle=lifecycle)
    if supported is None:
        status.pop("controller_supported_horizons")
    else:
        status["controller_supported_horizons"]=supported
    with pytest.raises(RuntimeError,match="requires controller_supported_horizons"):
        client.run(args)
    assert not requests and not sent and not created
    assert not any(event.startswith(("camera_","sender_")) for event in lifecycle)


def test_h50_accepts_legacy_controller_without_horizon_capability(monkeypatch):
    args,_,requests,sent,_,status,_,_=harness(monkeypatch)
    status.pop("controller_supported_horizons")
    client.run(args)
    assert len(requests)==2 and len(sent)==2


def test_h15_rechecks_controller_capability_after_inference(monkeypatch):
    args,_,requests,sent,_,status,_,clock=harness(monkeypatch,horizon=15)
    def infer(element):
        requests.append(element)
        clock["now"]+=.11
        status.pop("controller_supported_horizons")
        return {"actions":poses(15)}
    policy=SimpleNamespace(get_server_metadata=lambda:metadata(action_horizon=15),infer=infer,
                           _ws=SimpleNamespace(close=lambda:None))
    monkeypatch.setattr(client.websocket_client_policy,"WebsocketClientPolicy",lambda *args:policy)
    with pytest.raises(RuntimeError,match="requires controller_supported_horizons"):
        client.run(args)
    assert len(requests)==1 and not sent


@pytest.mark.parametrize("damage",["missing_state","stale_state","joint_observation","gripper_feedback"])
def test_h15_preview_requires_fresh_actual_robot_inputs_without_horizon_capability(monkeypatch,damage):
    args,_,requests,sent,created,status,state,clock=harness(monkeypatch,preview=True,horizon=15)
    status.pop("controller_supported_horizons")
    def latest():
        if damage=="missing_state":return None
        actual=state()
        if damage=="stale_state":actual.capture_ts-=1
        elif damage=="joint_observation":actual.joint_position[2]=np.nan
        else:actual.execution_status.pop("gripper_feedback")
        return actual
    monkeypatch.setattr(client,"RobotStateSubscriber",lambda *args:SimpleNamespace(latest=latest,close=lambda:None))
    monkeypatch.setattr(client.time,"sleep",lambda duration:clock.__setitem__("now",clock["now"]+duration))
    with pytest.raises((RuntimeError,TimeoutError)):
        client.run(args)
    assert not requests and not sent and not created


def test_warmup_stale_results_are_not_sent(monkeypatch):
    args,events,_,sent,_,_,_,_=harness(monkeypatch,stale_infer=True)
    client.run(args)
    assert not sent
    e=next(e for e in events if e["event"]=="cartesian_stale_chunk_dropped")
    assert e["stage"]=="after_inference"


def test_invalid_second_pose_rejects_entire_chunk_and_requests_brake(monkeypatch):
    args,events,requests,sent,_,_,_,_=harness(monkeypatch,invalid_second=True)
    with pytest.raises(ValueError,match="quaternion norm"):
        client.run(args)
    assert len(requests)==2 and len(sent)==2
    assert not sent[0].stop_requested and sent[1].stop_requested
    assert any(e["event"]=="cartesian_output_rejected" for e in events)


def test_runtime_stale_result_brakes_instead_of_continuing_old_plan(monkeypatch):
    args,events,requests,sent,_,_,_,_=harness(monkeypatch,stale_second=True)
    with pytest.raises(RuntimeError,match="became stale"):
        client.run(args)
    assert len(requests)==2 and len(sent)==2
    assert not sent[0].stop_requested and sent[1].stop_requested
    assert any(e["event"]=="cartesian_stale_chunk_dropped" for e in events)


@pytest.mark.parametrize("camera",["front","wrist"])
@pytest.mark.parametrize("horizon",[15,50])
def test_stalled_camera_at_first_capture_rejects_before_inference_or_send(monkeypatch,camera,horizon):
    args,events,requests,sent,_,_,_,_=harness(monkeypatch,stale_camera=camera,horizon=horizon)
    with pytest.raises(RuntimeError,match=f"Stale or missing camera input: {camera}"):
        client.run(args)
    assert not sent and not requests
    rejection=next(e for e in events if e["event"]=="cartesian_camera_input_rejected")
    assert rejection["invalid_cameras"]==[camera]
    assert rejection[f"{camera}_image_age_ms"]==pytest.approx(300.)


@pytest.mark.parametrize("camera",["front","wrist"])
def test_camera_stall_after_action_rejects_next_capture_and_requests_brake(monkeypatch,camera):
    args,events,requests,sent,_,_,_,_=harness(monkeypatch,stale_camera=camera,camera_stalls_after_send=True)
    with pytest.raises(RuntimeError,match=f"Stale or missing camera input: {camera}"):
        client.run(args)
    assert len(requests)==1
    assert len(sent)==2 and not sent[0].stop_requested and sent[1].stop_requested
    rejection=next(e for e in events if e["event"]=="cartesian_camera_input_rejected")
    assert rejection["request_id"]==2 and rejection["invalid_cameras"]==[camera]
    assert rejection[f"{camera}_image_age_ms"]>args.camera_frame_timeout*1000


@pytest.mark.parametrize("changes",[
    {"action_space":"joint_position"},{"cartesian_reference_backend":"otg"},
    {"cartesian_queue_mode":"blend"},{"controller_mode":"joint"},{"control_error":True},
])
def test_cartesian_client_rejects_other_control_backends(monkeypatch,changes):
    args,_,requests,sent,_,_,_,_=harness(monkeypatch,server_changes=changes)
    with pytest.raises(RuntimeError):client.run(args)
    assert not sent and not requests


def test_state_freshness_and_foreign_action_ownership(monkeypatch):
    _,_,_,_,_,status,state,clock=harness(monkeypatch)
    s=state();clock["now"]+=.3
    with pytest.raises(RuntimeError,match="state is stale"):
        client.check_cartesian_robot_state(s,.25,.25,set())
    s=state();status["action_id"]=123
    with pytest.raises(RuntimeError,match="not owned"):
        client.check_cartesian_robot_state(s,.25,.25,set())


@pytest.mark.parametrize("horizon",[15,50])
def test_exit_brake_can_be_sent_with_stale_robot_feedback(monkeypatch,horizon):
    _,events,_,sent,_,_,state,clock=harness(monkeypatch,horizon=horizon)
    stale=state();clock["now"]+=2
    class Pusher:
        def send(self,chunk):
            sent.append(chunk)
            stale.execution_status["action_id"]=chunk.action_id
    journal=SimpleNamespace(emit=lambda event,**fields:events.append(dict(event=event,**fields)))
    client._shutdown_brake(SimpleNamespace(latest=lambda:stale),Pusher(),poses(horizon),1/15,journal)
    assert len(sent)==1 and sent[0].stop_requested
    assert sent[0].capture_ts==clock["now"]
    assert sent[0].to_msg()["actions_shape"]==[horizon,8]
    assert any(e["event"]=="cartesian_exit_brake_acknowledged" for e in events)
