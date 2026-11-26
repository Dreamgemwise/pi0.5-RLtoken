"""Verify a running Cartesian policy with recorded images and direct pose output.

Only the policy WebSocket is used. This script never constructs a robot state
subscriber or action pusher, never opens cameras, and never connects to FCI.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "examples/fr3_realtime"))

import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from cartesian_action_plan import load_cartesian_contract, normalize_cartesian_actions, validate_cartesian_metadata
from check_cartesian_policy_offline import recorded_observation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8013)
    parser.add_argument("--dataset", type=Path, default=REPO / "datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange")
    parser.add_argument("--episode", type=int, default=109)
    parser.add_argument("--frames", type=int, nargs="+", default=[0, 70, 120])
    parser.add_argument("--report", type=Path, default=REPO / "tmp/cartesian_local_setup/native_cartesian_service_validation.json")
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "running", "robot_connections": 0, "camera_connections": 0,
              "robot_actions_sent": 0, "endpoint": f"ws://{args.host}:{args.port}", "results": []}
    policy = None
    def timeout(*_):
        raise TimeoutError("Recorded-policy WebSocket validation exceeded 120 seconds")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(120)
    try:
        dataset = args.dataset.resolve(strict=True)
        contract = load_cartesian_contract(dataset)
        policy = WebsocketClientPolicy(args.host, args.port)
        metadata = policy.get_server_metadata()
        horizon, _ = validate_cartesian_metadata(metadata)
        report.update(metadata=metadata, urdf_sha256=contract["urdf_sha256"], dataset=str(dataset), rtc_enabled=False,
                      execution_action_space="absolute_cartesian_pose", inverse_kinematics_applied=False)
        for frame in args.frames:
            observation, source = recorded_observation(dataset, args.episode, frame, None)
            started = time.monotonic()
            output = policy.infer(observation)
            infer_ms = (time.monotonic()-started)*1000
            raw = np.asarray(output["actions"])
            normalized, norm_info = normalize_cartesian_actions(raw, contract, horizon)
            np.savez(args.report.parent / f"native_recorded_ep{args.episode}_frame{frame}_prediction.npz",
                     raw_cartesian_actions=raw, normalized_cartesian_actions=normalized,
                     raw_observation_joints=source["raw_joint_state"][:7])
            result = {"episode": args.episode, "frame": frame, "shape": list(raw.shape),
                      "all_targets_finite": bool(np.isfinite(raw).all()), "infer_ms": infer_ms,
                      "normalization": norm_info, "inverse_kinematics_applied": False,
                      "first_predicted_nominal_flange_pose": raw[0].tolist(),
                      "first_normalized_nominal_flange_pose": normalized[0].tolist()}
            report["results"].append(result)
            print(json.dumps({"episode": args.episode, "frame": frame, "infer_ms": round(infer_ms, 2),
                              "inverse_kinematics_applied": False,
                              "robot_actions_sent": 0}), flush=True)
        report["status"] = "passed"
        report["interpretation"] = "Recorded-image inference and direct Cartesian output checks, not a live grasp/insertion or prediction-accuracy evaluation"
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        signal.alarm(0)
        if policy is not None:
            policy._ws.close()
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
