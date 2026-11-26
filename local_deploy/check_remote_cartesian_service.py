"""Check an existing Cartesian WebSocket using recorded inputs only.

No robot subscriber, action sender, camera, model loading, or GPU execution.
All requests share one connection. FlashRT receives reset on the first request
and force_refresh on the final request when at least three frames are supplied.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
REPO = Path(__file__).resolve().parents[1]
for location in (REPO / "examples/fr3_realtime", REPO / "packages/openpi-client/src", REPO / "src", REPO / "local_deploy"):
    sys.path.insert(0, str(location))

import numpy as np
from cartesian_action_plan import load_cartesian_contract, normalize_cartesian_actions, validate_cartesian_metadata
from openpi_client.websocket_client_policy import WebsocketClientPolicy

DEFAULT_DATASET = REPO / "datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot encode {type(value).__name__}")


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=json_value, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_observation(observation: dict) -> dict:
    """Validate already offset model input; never shift J7 a second time."""
    result = dict(observation)
    for key in ("observation/exterior_image_1_left", "observation/wrist_image_left"):
        array = np.asarray(result[key])
        if array.dtype != np.uint8 or array.shape != (224, 224, 3):
            raise ValueError(f"Expected recorded uint8 RGB[224,224,3] for {key}")
        result[key] = np.ascontiguousarray(array)
    joints = np.asarray(result["observation/joint_position"], dtype=np.float32)
    gripper = np.asarray(result["observation/gripper_position"], dtype=np.float32).reshape(-1)
    if joints.shape != (7,) or not np.isfinite(joints).all():
        raise ValueError("Expected seven finite model-input joints")
    if gripper.shape != (1,) or not np.isfinite(gripper).all() or not 0 <= gripper[0] <= 1:
        raise ValueError("Expected one closed-fraction gripper observation in [0,1]")
    if not isinstance(result.get("prompt"), str) or not result["prompt"].strip():
        raise ValueError("Expected nonempty task prompt")
    result["observation/joint_position"] = joints.copy()
    result["observation/gripper_position"] = gripper.copy()
    result["action_space"] = "absolute_cartesian_pose"
    return result


def observation_from_npz(path: Path) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if "model_joint_state" in arrays:
        # Lossless base40k fixtures contain the already offset 8D model state.
        state = np.asarray(arrays["model_joint_state"], dtype=np.float32)
        if state.shape != (8,):
            raise ValueError("NPZ model_joint_state must have eight model-input values")
        observation = {
            "observation/exterior_image_1_left": arrays["front_rgb"],
            "observation/wrist_image_left": arrays["wrist_rgb"],
            "observation/joint_position": state[:7],
            "observation/gripper_position": state[7:],
            "prompt": str(np.asarray(arrays["prompt"]).item()),
        }
    else:
        observation = {key: arrays[key] for key in (
            "observation/exterior_image_1_left", "observation/wrist_image_left",
            "observation/joint_position", "observation/gripper_position")}
        observation["prompt"] = str(np.asarray(arrays["prompt"]).item())
    return validate_observation(observation), {"npz": str(path), "joint7_transform": "already_offset_no_second_shift"}


def recorded_inputs(args):
    if args.observation_npz:
        return [observation_from_npz(path.resolve(strict=True)) for path in args.observation_npz]
    # Import the existing canonical dataset reader only when needed. It applies
    # the training J7 offset exactly once and never constructs/loads a model.
    from check_cartesian_policy_offline import recorded_observation
    return [
        (validate_observation(observation), source)
        for observation, source in (
            recorded_observation(args.dataset, args.episode, frame, args.prompt) for frame in args.frames)
    ]


def is_flashrt(metadata: dict) -> bool:
    return any("flashrt" in str(metadata.get(key, "")).lower()
               for key in ("server", "server_type", "backend", "inference_backend"))


def run_check(args, *, policy_factory=WebsocketClientPolicy, input_loader=recorded_inputs) -> dict:
    if not math.isfinite(args.request_hz) or args.request_hz <= 0:
        raise ValueError("request_hz must be finite and positive")
    if args.report.exists():
        raise FileExistsError(f"Report already exists: {args.report}; choose a new report path")
    report = dict(status="running", endpoint=f"ws://{args.host}:{args.port}",
                  robot_connections=0, camera_connections=0, robot_actions_sent=0,
                  request_hz=args.request_hz, results=[])
    policy = None
    try:
        args.dataset = args.dataset.resolve(strict=True)
        contract = load_cartesian_contract(args.dataset)
        inputs = input_loader(args)
        if not inputs:
            raise ValueError("At least one recorded observation is required")
        policy = policy_factory(args.host, args.port)
        metadata = policy.get_server_metadata()
        if not isinstance(metadata, dict):
            raise ValueError("Policy metadata must be a mapping")
        horizon, policy_dt = validate_cartesian_metadata(metadata)
        shape = metadata.get("action_shape")
        if shape is not None and shape != [horizon, 8]:
            raise ValueError(f"Conflicting action_shape: {shape!r}")
        flashrt = is_flashrt(metadata)
        report.update(metadata=metadata, precision=metadata.get("precision"),
                      cache_frames=metadata.get("cache_frames"), horizon=horizon,
                      policy_dt=policy_dt, dataset=str(args.dataset), flashrt=flashrt,
                      joint7_input_offset_applied_by="canonical_recorded_observation_or_already_offset_npz",
                      output_action_space="absolute_cartesian_pose", rtc_enabled=False)
        write_report(args.report, report)
        for index, (observation, source) in enumerate(inputs):
            started_round = time.monotonic()
            request = validate_observation(observation)
            if flashrt and index == 0:
                request["reset"] = True
            force_refresh = flashrt and len(inputs) >= 3 and index == len(inputs) - 1
            if force_refresh:
                request["force_refresh"] = True
            start = time.monotonic()
            output = policy.infer(request)
            client_rtt_ms = (time.monotonic() - start) * 1000
            if not isinstance(output, dict):
                raise ValueError("Policy output must be a mapping")
            raw = np.asarray(output["actions"])
            normalized, normal_info = normalize_cartesian_actions(raw, contract, horizon)
            server_timing = output.get("server_timing", {})
            if not isinstance(server_timing, dict):
                raise ValueError("server_timing must be a mapping when present")
            server_ms = server_timing.get("infer_ms")
            if server_ms is not None and (isinstance(server_ms, bool) or not isinstance(server_ms, (int, float))
                                          or not math.isfinite(server_ms) or server_ms < 0):
                raise ValueError("server_timing.infer_ms must be finite and nonnegative")
            reused = output.get("reused")
            if reused is not None and type(reused) is not bool:
                raise ValueError("reused must be boolean when present")
            archive = args.report.parent / f"{args.report.stem}_request{index + 1:03d}.npz"
            if archive.exists():
                raise FileExistsError(f"Prediction archive already exists: {archive}")
            np.savez_compressed(archive, raw_actions=raw, normalized_actions=normalized,
                                model_input_joints=request["observation/joint_position"],
                                measured_gripper_closed_fraction=request["observation/gripper_position"])
            row = dict(request_index=index + 1, source=source, action_shape=list(raw.shape),
                       all_targets_finite=bool(np.isfinite(raw).all()), client_rtt_ms=client_rtt_ms,
                       server_infer_ms=server_ms, server_timing=server_timing, reused=reused,
                       reset=bool(request.get("reset", False)), force_refresh=bool(force_refresh),
                       raw_actions_file=str(archive), normalization=normal_info,
                       first_action=raw[0].tolist())
            report["results"].append(row)
            write_report(args.report, report)
            print(json.dumps({key: row[key] for key in (
                "request_index", "action_shape", "client_rtt_ms", "server_infer_ms", "reused", "reset", "force_refresh")},
                default=json_value), flush=True)
            if index + 1 < len(inputs):
                remaining = 1 / args.request_hz - (time.monotonic() - started_round)
                if remaining > 0:
                    time.sleep(remaining)
        if flashrt and metadata.get("cache_frames") == 2 and len(inputs) == 3:
            observed = [item["reused"] for item in report["results"]]
            report["kv_sequence_expected"] = [False, True, False]
            report["kv_sequence_observed"] = observed
            if observed != [False, True, False]:
                raise ValueError(f"FlashRT cache_frames=2 refresh sequence mismatch: {observed!r}")
        report.update(status="passed", interpretation="Recorded-input remote inference and pose-contract checks; no robot actions or insertion-success test.")
    except BaseException as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if policy is not None:
            try:
                policy._ws.close()
            except Exception:
                pass
        write_report(args.report, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="10.10.30.187")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--episode", type=int, default=109)
    parser.add_argument("--frames", type=int, nargs="+", default=[0, 5, 10])
    parser.add_argument("--observation-npz", type=Path, action="append",
                        help="Repeat for NPZ model-input observations; J7 must already be offset")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--request-hz", type=float, default=1.5)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--report", type=Path,
                        default=REPO / "tmp/remote_orin_droid" / datetime.now().strftime("%Y%m%d_%H%M%S_%f") / "recorded_service_check.json")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.timeout <= 0:
        parser.error("port must be 1..65535 and timeout must be positive")
    def expired(*_):
        raise TimeoutError(f"Remote policy validation exceeded {args.timeout} seconds")
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(args.timeout)
    try:
        run_check(args)
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
