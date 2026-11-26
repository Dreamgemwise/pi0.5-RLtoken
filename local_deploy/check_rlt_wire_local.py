"""Cross-language fixtures through the production C++ parser; no FCI objects."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import time

import msgpack
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO/"examples/fr3_rlt"),str(REPO/"examples/fr3_realtime")]
from control import ControlSession
from cartesian_action_plan import CartesianActionChunk


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=REPO/"tmp/analysis/20261119_fr3_rlt_deploy/wire")
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    binary = REPO/"examples/fr3_realtime_libfranka/build-rlt/rlt_server_packet_test"
    session = ControlSession(123)
    valid = [session.packet("handoff",owner="hold",lease_sec=.25),
             session.packet("handoff",owner="policy",lease_sec=.25)]
    policy = session.packet("policy")
    pose = [.5,.2,.2,0.,0.,0.,1.,0.]
    policy["chunk"] = CartesianActionChunk(np.tile(pose,(15,1)),time.time(),1/15,policy["command_id"]).to_msg()
    valid += [policy,session.packet("handoff",owner="human",lease_sec=.25)]
    for intent in ("hold","open","close"):
        valid.append(session.packet("teleop",pose=pose.copy(),gripper_intent=intent))
    valid += [session.packet("heartbeat"),session.packet("stop")]
    invalid = []
    for field,value in [("version","legacy"),("session_id",True),("epoch",0),("pose",pose[:7]),
                        ("gripper_intent","unknown"),("owner","policy")]:
        packet = copy.deepcopy(valid[4])
        packet[field] = value
        invalid.append(packet)
    packet = copy.deepcopy(valid[4])
    del packet["gripper_intent"]
    invalid.append(packet)
    packet = copy.deepcopy(policy)
    packet["chunk"]["action_id"] += 1
    invalid.append(packet)
    invalid.append(policy["chunk"])
    for value in (True,-1,1.5):
        packet=copy.deepcopy(valid[0])
        packet["planner_recovery_ack"]=value
        invalid.append(packet)
    packet=copy.deepcopy(valid[0])
    del packet["planner_recovery_ack"]
    invalid.append(packet)
    outcomes = []
    for expected,packets in [(True,valid),(False,invalid)]:
        for index,packet in enumerate(packets):
            path = args.output/f"{'valid' if expected else 'invalid'}_{index:02d}.msgpack"
            path.write_bytes(msgpack.packb(packet,use_bin_type=True))
            result = subprocess.run([str(binary),str(path)],capture_output=True,text=True,check=False)
            passed = (result.returncode==0)==expected
            outcomes.append(dict(fixture=path.name,passed=passed,expected_accept=expected,
                                 returncode=result.returncode,output=result.stdout.strip() or result.stderr.strip()))
            if not passed:
                raise RuntimeError(f"C++/Python wire mismatch: {outcomes[-1]}")
    report = dict(robot_connected=False,camera_opened=False,valid_packets=len(valid),
                  malformed_packets=len(invalid),all_passed=True,results=outcomes)
    (args.output/"verification.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="results"}))


if __name__=="__main__":
    main()
