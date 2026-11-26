"""Real rollout state machine with simulated devices; never connects FCI."""
from pathlib import Path
import json
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"examples/fr3_realtime"))


def test_exit_stop_uses_confirmed_epoch_and_retries(tmp_path):
    from examples.fr3_rlt_base40k.control import ControlSession
    from examples.fr3_rlt_base40k.rollout import shutdown_stop, Journal
    session = ControlSession(123)
    session.packet("handoff",owner="hold",lease_sec=.25)
    session.packet("handoff",owner="human",lease_sec=.25)  # Not adopted yet.
    control = dict(session_id=123,epoch=1,owner="hold",stop_latched=False)
    state = SimpleNamespace(execution_status={"rlt_control":control},capture_ts=time.time())
    packets = []
    class Sender:
        def send(self,packet):
            packets.append(packet)
            if len(packets)==1:
                # The pending handoff wins between state read and stop arrival.
                control.update(epoch=2,owner="human")
            elif packet["epoch"]==2 and packet["owner"]=="human":
                control["stop_latched"] = True
    log = Journal(tmp_path)
    assert shutdown_stop(Sender(),SimpleNamespace(latest=lambda:state),session,log)
    log.close()
    assert packets[0]["epoch"]==1 and packets[1]["epoch"]==2
    assert packets[1]["command_id"]>packets[0]["command_id"]


def test_old_inference_cannot_reuse_epoch_after_planner_recovery():
    from examples.fr3_rlt_base40k.control import ControlSession
    from examples.fr3_rlt_base40k.rollout import request_is_current
    session=ControlSession(123)
    session.epoch=3
    session.owner="policy"
    session.planner_recovery_count=1
    # An earlier inference may carry the same numeric ownership values after
    # locally reserved future epochs have been discarded. Only its recovery
    # generation distinguishes the old computation from a fresh request.
    old=dict(epoch=3,owner="policy",planner_recovery_count=0)
    assert not request_is_current(old,session,episode=True,pending=None)
    fresh={**old,"planner_recovery_count":1}
    assert request_is_current(fresh,session,episode=True,pending=None)
    assert not request_is_current(fresh,session,episode=False,pending=None)
    assert not request_is_current(fresh,session,episode=True,pending={"kind":"handoff"})
    assert not request_is_current({**fresh,"owner":"human"},session,episode=True,pending=None)
    assert not request_is_current({**fresh,"epoch":2},session,episode=True,pending=None)


@pytest.mark.parametrize("display,recovery_resume,reset_mode",[
    (False,None,None),(True,None,None),(False,"human",None),(False,"auto",None),
    (False,None,"complete"),(True,None,"cancel"),
])
def test_rollout_start_gate_rb_resume_and_success_without_robot(monkeypatch,tmp_path,display,recovery_resume,reset_mode):
    import examples.fr3_rlt_base40k.rollout as rollout
    from common import RobotState
    from examples.fr3_rlt_base40k.xbox import Snapshot
    from examples.fr3_rlt_base40k.reset_control import local_command
    from openpi_client import websocket_client_policy

    pose = np.array([.5,.2,.2,0,0,0,1.,0.],np.float32)
    packets = []
    ipc_results=[]
    ipc_threads=[]
    context = dict(start=None,session=0,epoch=0,owner="hold",ack=0,action=0,braking=True,stop=False,
                   capture=0.,target=pose.copy(),recovery_count=0,recovery_hold=False,teleop_count=0,
                   reset_state="idle",reset_id=0,reset_start=None,reset_cancel=None)
    def elapsed():
        return 0. if context["start"] is None else time.monotonic()-context["start"]
    class Sub:
        def __init__(self,host): pass
        def latest(self):
            stamp = time.time()
            if context["reset_start"] is not None:
                age=elapsed()-context["reset_start"]
                if context["reset_cancel"] is not None:
                    context["reset_state"]="cancelled" if elapsed()-context["reset_cancel"]>.04 else "braking"
                else:
                    context["reset_state"]=("braking" if age<.03 else "opening" if age<.06
                        else "lifting" if age<.09 else "returning" if age<.12
                        else "settling" if age<.15 else "complete")
            if recovery_resume and context["teleop_count"]>=2 and context["recovery_count"]==0:
                context.update(epoch=context["epoch"]+1,owner="hold",action=0,braking=True,
                               recovery_count=1,recovery_hold=True,recovery_elapsed=elapsed())
            ee = np.eye(4)
            ee[:3,3] = pose[:3]
            control = dict(version="fr3_base40k_rlt_v1",session_id=context["session"],epoch=context["epoch"],
                           owner=context["owner"],last_command_id=context["ack"],stop_latched=context["stop"],
                           reference_pose_ee=ee.flatten(order="F").tolist(),reference_chart_velocity=[0.]*6,
                           reference_chart_acceleration=[0.]*6,phase_sec=max(0.,stamp-context["capture"]),
                           adoption_elapsed_sec=0.,target_pose_flange=context["target"].tolist(),
                           gripper_intent="hold",
                           lease_fresh=True,planner_recovery_count=context["recovery_count"],
                           planner_recovery_hold=context["recovery_hold"],
                           planner_last_error_code=-111 if context["recovery_count"] else 0,
                           target_timestamp=stamp+.08,target_source="hold" if context["braking"] else context["owner"])
            control.update(reset_supported=True,reset_state=context["reset_state"],
                           reset_command_id=context["reset_id"],reset_error="")
            grip = dict(version="gripper_feedback_v1",available=True,valid=True,fresh=True,is_grasped=False,
                        command_pending=False,close_latched=False,fault_latched=False,
                        state_ts=stamp,age_sec=0.,device_time_ms=int(stamp*1000))
            status = dict(action_space="absolute_cartesian_pose",controller_mode="cartesian",
                          cartesian_reference_backend="cartesian_otg",controller_supported_horizons=[50],
                          rlt_control=control,gripper_feedback=grip,F_T_EE=np.eye(4).flatten(order="F").tolist(),
                          action_id=context["action"],completed_rows=2,cartesian_braking=context["braking"])
            return RobotState(pose[:3].copy(),pose[3:7].copy(),.08,np.zeros(7),stamp,status)
        def close(self): pass
    class Sender:
        def __init__(self,host): pass
        def send(self,packet):
            packets.append(packet)
            if packet["kind"]=="handoff":
                assert packet["planner_recovery_ack"]==context["recovery_count"]
                if context["recovery_hold"]:
                    if packet["owner"]=="human":
                        assert recovery_resume=="human" and elapsed()>=.9
                    elif packet["owner"]=="policy":
                        assert recovery_resume=="auto" and elapsed()>=.95
                assert packet["epoch"]>context["epoch"]
                if context["reset_start"] is not None and context["reset_state"] not in {"idle","complete","cancelled"}:
                    assert packet["owner"]=="hold"  # No START/RB may interrupt reset.
                    context["reset_cancel"]=elapsed()
                context.update(session=packet["session_id"],epoch=packet["epoch"],owner=packet["owner"],
                               ack=packet["command_id"],action=0,braking=True,recovery_hold=False)
            else:
                assert packet["epoch"]==context["epoch"] and packet["owner"]==context["owner"]
                context["ack"] = packet["command_id"]
                if packet["kind"]=="policy":
                    chunk = packet["chunk"]
                    context.update(action=packet["command_id"],capture=chunk["capture_ts"],braking=False)
                    context["target"] = np.frombuffer(chunk["actions"],np.float32).reshape(50,8)[2].copy()
                elif packet["kind"]=="teleop":
                    context["teleop_count"]+=1
                    context.update(action=packet["command_id"],capture=packet["sent_ts"],braking=False,
                                   target=np.asarray(packet["pose"]))
                elif packet["kind"]=="stop":
                    context.update(stop=True,braking=True)
                elif packet["kind"]=="reset":
                    assert packet["owner"]=="hold" and reset_mode
                    assert packet["target_id"]=="insert_123eps_episode109_start_v1"
                    assert elapsed()>1.65  # First episode already succeeded.
                    context.update(reset_start=elapsed(),reset_state="braking",reset_id=packet["command_id"])
        def close(self): pass
    class Camera:
        def __init__(self,*args): pass
        def latest(self): return np.full((224,224,3),100,np.uint8)
        def latest_with_timestamp(self): return self.latest(),time.monotonic()
        def close(self): pass
    class Gamepad:
        name = "simulated Xbox"
        def __init__(self,device): context["start"] = time.monotonic()
        def latest(self):
            rb_down=.35<elapsed()<.7 or (recovery_resume=="human" and .9<elapsed()<1.2)
            return Snapshot(dict(dpad_y=-.1 if rb_down else 0.,dpad_x=0.,lt=0.,rt=0.),
                            frozenset({"rb"}) if rb_down else frozenset(),time.monotonic())
        def close(self): pass
    class Keyboard:
        def __init__(self): self.sent=set()
        def drain(self):
            result=set()
            schedule=[(.05,"o"),(.10,"c"),(1.6,"s"),(1.8,"q")]
            if reset_mode:
                schedule=[(.05,"o"),(.10,"c"),(1.43,"c"),(1.50,"r"),
                          (1.6,"s"),(1.66,"_ipc" if reset_mode=="complete" else "r"),(1.70,"o"),
                          (2.05,"o"),(2.22,"s"),(2.32,"q")]
                if reset_mode=="cancel":schedule.insert(7,(1.75,"p"))
            if recovery_resume=="auto":
                schedule.insert(2,(.95,"o"))
            for threshold,key in schedule:
                event=(threshold,key)
                if elapsed()>threshold and event not in self.sent:
                    if key=="_ipc":
                        import threading
                        client=threading.Thread(target=lambda:ipc_results.append(local_command(tmp_path/"control.sock","reset")))
                        client.start();ipc_threads.append(client)
                    else:result.add(key)
                    self.sent.add(event)
            return result
    metadata = dict(action_space="absolute_cartesian_pose",pose_kind="nominal_model_base_to_flange_fk",
                    base_frame="fr3_link0",target_frame="fr3_link8",position_units="m",
                    orientation="quaternion_xyzw",observation_state="joint_position_plus_gripper",
                    dataset_observation_column="observation.joint_state",action_dim=8,rtc_enabled=False,
                    gripper_convention="closed_fraction",action_horizon=50,policy_dt=1/15,action_dt=1/15,
                    joint7_input_offset_rad=float(np.pi/4),joint7_output_offset_rad=0.,
                    initialization_model="pi05_base",rlt_protocol="fr3_base40k_rlt_v1",rlt_config_name="pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k",rlt_source_id="test-only",rlt_token_id="test-token")
    class Policy:
        def __init__(self,*args): pass
        def get_server_metadata(self): return metadata
        def infer(self,obs):
            seen=context.get("preview_count",0)
            # Keep one pre-fault manual feature request in flight across the
            # recovery. Its eventual return must not restart any old motion.
            delay=.3 if recovery_resume and context["owner"]=="human" and context["recovery_count"]==0 else .12
            if reset_mode and elapsed()>1.3 and context["reset_start"] is None:
                delay=.35  # Old model result crosses success/reset; it must be discarded.
            time.sleep(delay)  # RB/gate polling must continue during inference.
            if display:
                assert context["preview_count"]>seen
            return dict(actions=np.tile(pose,(50,1)),z_rl=np.ones(2048,np.float32))
    class Preview:
        def __init__(self):
            assert context["session"]==0  # GUI initializes before the lease.
            context["preview_count"]=0
        def poll(self,*args):
            context["preview_count"]+=1
            return set()
        def close(self): pass
    monkeypatch.setattr(rollout,"RobotStateSubscriber",Sub)
    monkeypatch.setattr(rollout,"Sender",Sender)
    monkeypatch.setattr(rollout,"ZedStream",Camera)
    monkeypatch.setattr(rollout,"Xbox",Gamepad)
    monkeypatch.setattr(rollout,"Keyboard",Keyboard)
    monkeypatch.setattr(rollout,"CameraPreview",Preview)
    monkeypatch.setattr(rollout,"validate_camera_pair",lambda *args:None)
    monkeypatch.setattr(websocket_client_policy,"WebsocketClientPolicy",Policy)
    monkeypatch.setattr(rollout,"source_fingerprint",lambda path:{"id":"test-only"})
    args = rollout.parser().parse_args(["--run-dir",str(tmp_path/"run"),"--control-socket",str(tmp_path/"control.sock"),
                                      "--display" if display else "--no-display"])
    rollout.run(args)
    assert context["stop"]
    assert any(p["kind"]=="teleop" for p in packets)
    assert any(p["kind"]=="policy" for p in packets)
    events = [json.loads(row) for row in (tmp_path/"run/rollout.jsonl").read_text().splitlines()]
    assert any(e["event"]=="inference_discarded" and e["reason"]=="ownership_changed" for e in events)
    assert any(e["event"]=="exit_stop_acknowledged" for e in events)
    episodes = sorted((tmp_path/"run/episodes").glob("*.jsonl"))
    assert len(episodes)==(2 if reset_mode else 1) and not list((tmp_path/"run/episodes").glob("*.pending"))
    assert json.loads(episodes[0].read_text().splitlines()[-1])["success"] is True
    from examples.fr3_rlt_base40k.replay import build_transitions
    episode_events = [json.loads(row) for row in episodes[0].read_text().splitlines()]
    transitions,report = build_transitions(episode_events)
    if recovery_resume!="auto":
        assert sum(t["source"]=="HUMAN" for t in transitions) >= 1,report
    else:
        # The fault intentionally cuts the first short manual fragment before
        # a pair of feature-anchored samples exists; do not fabricate one.
        assert any(t["source"]=="BASE" for t in transitions),report
    assert any(e["event"]=="manual_observation" for e in episode_events)
    if reset_mode:
        for client in ipc_threads:client.join(timeout=1.)
        if reset_mode=="complete":
            assert len(ipc_results)==1 and ipc_results[0]["accepted"] is True
        resets=[e for e in events if e["event"]=="reset_command_sent"]
        assert len(resets)==1
        rejected=[e for e in events if e["event"]=="reset_request_rejected"]
        assert rejected and "Y/X" in rejected[0]["error"]
        assert all(e["event"] not in {"reset_requested","reset_command_sent","reset_progress"}
                   for e in episode_events)
        assert sum(e["event"]=="episode_start" for e in events)==2  # Busy START was ignored.
        done="reset_cancelled" if reset_mode=="cancel" else "reset_progress"
        finished=[e for e in events if e["event"]==done and
                  (reset_mode=="cancel" or e.get("state")=="complete")]
        assert finished
        assert any(e["event"]=="inference_discarded" and e["reason"]=="ownership_changed"
                   and e["unix_s"]>resets[0]["unix_s"] for e in events)
        assert [e for e in events if e["event"]=="episode_start"][-1]["unix_s"]>finished[-1]["unix_s"]
    if recovery_resume:
        recoveries=[e for e in events if e["event"]=="planner_recovery_hold"]
        assert len(recoveries)==1 and recoveries[0]["episode_preserved"]
        assert recoveries[0]["critical"] is True
        assert any(e["event"]=="inference_discarded" and e["unix_s"]>recoveries[0]["unix_s"]
                   and e.get("epoch",recoveries[0]["epoch"])<recoveries[0]["epoch"] for e in events)
        held=[e for e in events if e["event"]=="execution_hold" and e["timestamp"]>recoveries[0]["timestamp"]]
        assert held  # Data/UI loop continued through the recovery hold.
        assert context["recovery_count"]==1
