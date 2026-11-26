"""Run the actual terminal-3 launcher on recorded inputs, then shut it down."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import numpy as np
import websockets.sync.client

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"local_deploy"),str(ROOT/"packages/openpi-client/src")]
from check_cartesian_droid_policy_offline import recorded_observation
from openpi_client.websocket_client_policy import WebsocketClientPolicy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--token-checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--port",type=int,default=8014)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    token = args.token_checkpoint.resolve(strict=True)
    # Refuse to interfere with an existing service on this port.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1",args.port))
    env = dict(os.environ,RLT_TOKEN_CHECKPOINT=str(token),RLT_POLICY_PORT=str(args.port),
               DEPLOY_RUN_ID="fr3_rlt_launcher_validation",JAX_PLATFORMS="cuda")
    env.pop("DEPLOY_LOG_ACTIVE_ROLE",None)
    transcript = args.output.with_suffix(".launcher.log")
    client = None
    started = time.monotonic()
    with transcript.open("w") as output:
        process = subprocess.Popen([str(ROOT/"local_deploy/start_rlt_features_local.sh")],cwd=ROOT,env=env,
                                   stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            deadline = started+180
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"Real launcher exited {process.returncode}; inspect {transcript}")
                try:
                    with websockets.sync.client.connect(f"ws://127.0.0.1:{args.port}",open_timeout=1,
                                                        compression=None,max_size=None) as connection:
                        connection.recv(timeout=1)
                    break
                except (ConnectionRefusedError,TimeoutError):
                    if time.monotonic()>deadline:
                        raise TimeoutError(f"Real feature launcher never became ready: {transcript}")
                    time.sleep(.5)
            client = WebsocketClientPolicy("127.0.0.1",args.port)
            metadata = client.get_server_metadata()
            if not (metadata.get("rlt_features_ready") is True and metadata["action_horizon"]==15
                    and metadata["initialization_model"]=="pi05_droid" and metadata["rlt_token_id"]):
                raise RuntimeError("Real launcher served a different/untrained model")
            obs,provenance = recorded_observation(ROOT/"datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange",109,0)
            timings=[]
            for _ in range(3):
                begin=time.monotonic()
                result=client.infer(obs)
                if not (np.asarray(result["actions"]).shape==(15,8) and np.asarray(result["z_rl"]).shape==(2048,)
                        and np.isfinite(result["actions"]).all() and np.isfinite(result["z_rl"]).all()):
                    raise RuntimeError("Real launcher inference contract failed")
                timings.append(dict(roundtrip_ms=(time.monotonic()-begin)*1000,**result["rlt_timing"]))
            if timings[0]["roundtrip_ms"]>=500:
                raise RuntimeError("First ordinary request is still stale; startup must prewarm the no-noise path")
            report=dict(real_launcher=str(ROOT/"local_deploy/start_rlt_features_local.sh"),
                        port=args.port,metadata=metadata,recorded_input=provenance,
                        stable_roundtrips=timings,robot_connected=False,camera_connected=False,
                        actions_shape=[15,8],z_shape=[2048],service_left_running=False)
        finally:
            if client is not None:
                client._ws.close()
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGTERM)
                    process.wait(timeout=10)
    report["launcher_returncode_after_interrupt"]=process.returncode
    with socket.socket() as probe:
        probe.settimeout(.2)
        if probe.connect_ex(("127.0.0.1",args.port))==0:
            raise RuntimeError("Launcher exited but its test service still owns the port")
    args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(passed=True,actions_shape=[15,8],z_shape=[2048],
                         robot_connected=False,service_left_running=False,timings=timings)))


if __name__=="__main__":
    main()
