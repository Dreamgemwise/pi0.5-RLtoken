"""No FCI, camera, GPU or live policy IO in these reset ownership tests."""
import json
import os
import socket
from pathlib import Path
import threading
import time

import pytest

from examples.fr3_rlt_base40k.control import ControlSession
from examples.fr3_rlt_base40k.reset_control import (
    TARGET_ID, LocalControlServer, ResetCoordinator, local_command,
)


def feedback(session, **changes):
    return dict(session_id=session.session_id, epoch=session.epoch, owner=session.owner,
                reset_supported=True, reset_state="idle", reset_command_id=0,
                reset_error="", **changes)


def test_reset_requires_finalized_episode_and_supported_live_controller():
    reset = ResetCoordinator()
    session = ControlSession(123)
    control = feedback(session)
    with pytest.raises(ValueError, match="Y/X"):
        reset.begin(control, episode=True, can_send=True)
    with pytest.raises(ValueError, match="预览"):
        reset.begin(control, episode=False, can_send=False)
    with pytest.raises(ValueError, match="终端2"):
        reset.begin({}, episode=False, can_send=True)
    busy=dict(control,reset_state="opening")
    with pytest.raises(ValueError, match="控制端仍在"):
        reset.begin(busy,episode=False,can_send=True)
    assert not reset.active


def test_reset_waits_for_new_hold_epoch_and_does_not_accept_old_plan():
    reset = ResetCoordinator()
    session = ControlSession(123)
    session.packet("handoff",owner="policy",lease_sec=.25)
    old = feedback(session)
    reset.begin(old,episode=False,can_send=True,now=0.)
    # Main thread deliberately hands off a fresh hold epoch before polling.
    session.packet("handoff",owner="hold",lease_sec=.25)
    assert reset.poll(old,session,handoff_pending=True,now=.1)==(None,None)
    assert reset.poll(old,session,handoff_pending=False,now=.1)==(None,None)
    packet,event = reset.poll(feedback(session),session,handoff_pending=False,now=.2)
    assert packet["kind"]=="reset" and packet["owner"]=="hold"
    assert packet["target_id"]==TARGET_ID and packet["epoch"]==2
    assert set(packet).isdisjoint({"joints","pose","chunk"})
    assert event["event"]=="reset_command_sent"
    with pytest.raises(ValueError,match="重复"):
        reset.begin(feedback(session),episode=False,can_send=True)


def test_reset_completion_uses_matching_id_and_preserves_hold():
    reset = ResetCoordinator();session=ControlSession(123)
    session.packet("handoff",owner="hold",lease_sec=.25)
    reset.begin(feedback(session),episode=False,can_send=True,now=0.)
    packet,_ = reset.poll(feedback(session),session,handoff_pending=False,now=.1)
    old = feedback(session);old.update(reset_state="complete",reset_command_id=packet["command_id"]-1)
    assert reset.poll(old,session,handoff_pending=False,now=.2)==(None,None)
    assert reset.active
    for phase in ["braking","opening","lifting","returning","settling","complete"]:
        control=feedback(session);control.update(reset_state=phase,reset_command_id=packet["command_id"])
        _,event=reset.poll(control,session,handoff_pending=False,now=.3)
        assert event["state"]==phase
    assert not reset.active and reset.phase=="complete"
    assert session.owner=="hold"  # Completion cannot begin a new episode.


def test_reset_cancel_requires_new_hold_ack_and_controller_cancelled():
    reset=ResetCoordinator();session=ControlSession(123)
    session.packet("handoff",owner="hold",lease_sec=.25)
    reset.begin(feedback(session),episode=False,can_send=True,now=0.)
    packet,_=reset.poll(feedback(session),session,handoff_pending=False,now=.1)
    reset.cancel();session.packet("handoff",owner="hold",lease_sec=.25)
    control=feedback(session);control.update(reset_state="lifting",reset_command_id=packet["command_id"])
    reset.poll(control,session,handoff_pending=True,now=.2)
    assert reset.active and reset.phase=="cancelling"
    control.update(reset_state="cancelled")
    reset.poll(control,session,handoff_pending=True,now=.3)
    assert reset.active
    _,event=reset.poll(control,session,handoff_pending=False,now=.4)
    assert not reset.active and event["event"]=="reset_cancelled"


def test_reset_timeout_revokes_epoch_and_waits_for_cancel_without_reopening_start_gate():
    reset=ResetCoordinator();session=ControlSession(123)
    session.packet("handoff",owner="hold",lease_sec=.25)
    reset.begin(feedback(session),episode=False,can_send=True,now=0.)
    reset.poll(feedback(session),session,handoff_pending=False,now=.1)
    _,event=reset.poll(feedback(session),session,handoff_pending=False,now=1.2)
    assert event["state"]=="cancelling" and reset.active and session.session_id==123
    assert event["requires_hold_cancel"] is True
    assert session.owner=="hold"
    session.packet("handoff",owner="hold",lease_sec=.25)
    reset.poll(feedback(session),session,handoff_pending=True,now=1.3)
    assert reset.active
    reset.poll(feedback(session),session,handoff_pending=False,now=1.4)
    assert not reset.active and reset.phase=="cancelled"


def test_local_command_is_queued_for_current_main_thread_and_status_has_no_robot_io(tmp_path):
    path=tmp_path/"control.sock";server=LocalControlServer(path)
    try:
        assert path.stat().st_mode & 0o777 == 0o600
        server.update(state="idle",episode_active=False,reset={"active":False,"state":"idle"})
        assert local_command(path,"status")["state"]=="idle"
        result=[]
        client=threading.Thread(target=lambda:result.append(local_command(path,"reset")))
        client.start()
        deadline=time.monotonic()+1
        pending=[]
        while not pending and time.monotonic()<deadline:
            pending=server.pending();time.sleep(.005)
        assert len(pending)==1 and pending[0].command=="reset"
        pending[0].reply(True,message="queued")
        client.join(timeout=1)
        assert result==[{"accepted":True,"message":"queued"}]
    finally:server.close()
    assert not path.exists()


def test_local_control_refuses_another_rollout_and_non_socket_path(tmp_path):
    path=tmp_path/"control.sock";server=LocalControlServer(path)
    try:
        with pytest.raises(RuntimeError,match="Another"):
            LocalControlServer(path)
    finally:server.close()
    path.write_text("do not replace")
    with pytest.raises(RuntimeError,match="non-socket"):
        LocalControlServer(path)
    assert path.read_text()=="do not replace"


def test_malformed_local_request_cannot_kill_reset_command_listener(tmp_path):
    path=tmp_path/"control.sock";server=LocalControlServer(path)
    try:
        for payload in [b'{"command":[]}\n',b'{"command":"reset","extra":1}\n',b'not-json\n']:
            with socket.socket(socket.AF_UNIX) as client:
                client.settimeout(1.);client.connect(str(path));client.sendall(payload)
                response=json.loads(client.recv(4096))
                assert response["accepted"] is False
        assert local_command(path,"status")["accepted"] is True
        assert server.pending()==[]
    finally:server.close()
