#!/usr/bin/env python3
"""Start the independent 40k full-position job after a GPU is consistently idle.

Only queries GPU status and launches this checkout's training script. Existing
GPU processes are never stopped. Start this queue with nohup to survive SSH.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import fcntl
import io
import json
import os
from pathlib import Path
import subprocess
import time


EXPERIMENT = "insert_joint_position_pi05_base_full_server_40k_v1"
CONFIG = "pi05_fr3_insert_joint_position_full_server"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def parse_snapshot(gpu_csv: str, process_csv: str) -> list[dict]:
    """Accept only complete numeric GPU status; unknown fields fail closed."""
    processes: dict[str, list[int]] = defaultdict(list)
    for row in csv.reader(io.StringIO(process_csv)):
        if not row or not any(value.strip() for value in row):
            continue
        if len(row) == 1 and "No running processes found" in row[0]:
            continue
        if len(row) != 2:
            raise ValueError(f"Unexpected GPU-process row shape: {len(row)}")
        processes[row[0].strip()].append(int(row[1].strip()))
    result = []
    for row in csv.reader(io.StringIO(gpu_csv)):
        if not row or not any(value.strip() for value in row):
            continue
        if len(row) != 6:
            raise ValueError(f"Unexpected GPU status row shape: {len(row)}")
        index, uuid, name, total, used, utilization = map(str.strip, row)
        result.append(dict(index=int(index), uuid=uuid, name=name, memory_total_mib=int(total),
                           memory_used_mib=int(used), utilization_percent=int(utilization),
                           compute_pids=processes.get(uuid, [])))
    if not result:
        raise ValueError("nvidia-smi did not report a GPU")
    return result


def gpu_snapshot() -> list[dict]:
    gpu = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True, timeout=15)
    processes = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True, timeout=15)
    return parse_snapshot(gpu, processes)


def idle(gpu: dict, *, memory_limit_mib: int = 2048, utilization_limit: int = 10) -> bool:
    return (not gpu["compute_pids"] and gpu["memory_used_mib"] < memory_limit_mib
            and gpu["utilization_percent"] < utilization_limit)


def eligible_gpu(snapshot: list[dict], allowed: list[int], counts: dict[str, int], required: int,
                 *, memory_limit_mib: int, utilization_limit: int) -> dict | None:
    """Count consecutive checks per UUID; vanished/replaced GPUs lose history."""
    present = {g["uuid"] for g in snapshot if g["index"] in allowed}
    for uuid in list(counts):
        if uuid not in present:
            del counts[uuid]
    by_index = {g["index"]: g for g in snapshot}
    chosen = None
    for index in allowed:
        gpu = by_index.get(index)
        if gpu is None:
            continue
        uuid = gpu["uuid"]
        counts[uuid] = counts.get(uuid, 0) + 1 if idle(gpu, memory_limit_mib=memory_limit_mib,
                                                     utilization_limit=utilization_limit) else 0
        if chosen is None and counts[uuid] >= required:
            chosen = gpu
    return chosen


def build_launch(repo: Path, experiment: str, gpu_uuid: str, *, microbatch: int,
                 accumulation: int, steps: int,
                 launch_script: Path | None = None) -> tuple[list[str], dict[str, str]]:
    env = os.environ.copy()
    env.update(EXP_NAME=experiment, CUDA_VISIBLE_DEVICES=gpu_uuid, STEPS=str(steps),
               BATCH_SIZE=str(microbatch), GRADIENT_ACCUMULATION_STEPS=str(accumulation),
               FSDP_DEVICES="1", RESUME="0")
    script = launch_script or repo / "local_deploy/train_position_full_server.sh"
    return ["bash", str(script)], env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--experiment", default=EXPERIMENT)
    parser.add_argument("--gpu-indices", default="0", help="Allowed GPU indices in priority order")
    parser.add_argument("--idle-checks", type=int, default=3)
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--memory-limit-mib", type=int, default=2048)
    parser.add_argument("--utilization-limit", type=int, default=10)
    parser.add_argument("--max-wait-seconds", type=float, default=0, help="0 means no queue deadline")
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--state-path", type=Path)
    parser.add_argument("--log-path", type=Path)
    parser.add_argument("--launch-script", type=Path, default=Path("local_deploy/train_position_full_server.sh"),
                        help="Shell inside repo; may validate a smoke checkpoint before formal training")
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    launch_script = (repo / args.launch_script).resolve()
    if not launch_script.is_file() or not launch_script.is_relative_to(repo):
        parser.error("launch-script must be an existing shell file inside repo-root")
    if not args.experiment or Path(args.experiment).name != args.experiment or args.experiment in (".", ".."):
        parser.error("experiment must be one nonempty directory name")
    try:
        allowed = list(dict.fromkeys(int(x) for x in args.gpu_indices.split(",")))
    except ValueError:
        parser.error("gpu-indices must contain integers separated by commas")
    if not allowed or min(allowed) < 0 or min(args.idle_checks, args.memory_limit_mib,
        args.microbatch, args.accumulation, args.steps) <= 0 or args.poll_seconds <= 0 or args.max_wait_seconds < 0:
        parser.error("queue intervals, sizes and device indices are invalid")
    if not 0 < args.utilization_limit <= 100:
        parser.error("utilization-limit must be in (0,100]")
    state_path = args.state_path or repo / "tmp/server_setup" / (args.experiment + ".queue.json")
    log_path = args.log_path or repo / "logs/position_training" / (args.experiment + ".log")
    lock_path = repo / "tmp/server_setup" / (args.experiment + ".queue.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_path.open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.exit(2, "This experiment already has a queue/training supervisor\n")
    lock.write(f"{os.getpid()} {utc_now()}\n"); lock.flush()
    state = dict(status="queued", queued_at_utc=utc_now(), supervisor_pid=os.getpid(), repo=str(repo),
        experiment=args.experiment, config=CONFIG, optimizer_steps=args.steps,
        microbatch=args.microbatch, accumulation=args.accumulation,
        effective_batch=args.microbatch*args.accumulation, allowed_gpu_indices=allowed,
        log_path=str(log_path), state_path=str(state_path), idle_checks_required=args.idle_checks,
        poll_seconds=args.poll_seconds, launch_script=str(launch_script), robot_connected=False,
        reservation_scope="cooperative idle check only; not an exclusive GPU scheduler reservation")
    write_state(state_path, state)
    counts: dict[str, int] = {}
    queued_monotonic = time.monotonic()
    try:
        while True:
            if args.max_wait_seconds and time.monotonic()-queued_monotonic >= args.max_wait_seconds:
                state.update(status="queue_timeout", finished_at_utc=utc_now())
                write_state(state_path, state)
                raise SystemExit(3)
            try:
                snapshot = gpu_snapshot()
                chosen = eligible_gpu(snapshot, allowed, counts, args.idle_checks,
                    memory_limit_mib=args.memory_limit_mib, utilization_limit=args.utilization_limit)
                state.update(last_checked_at_utc=utc_now(), gpu_snapshot=snapshot,
                             consecutive_idle_checks=counts.copy())
                state.pop("last_query_error", None)
            except (subprocess.SubprocessError, OSError, ValueError) as error:
                counts.clear()
                chosen = None
                state.update(last_checked_at_utc=utc_now(), last_query_error=str(error), consecutive_idle_checks={})
            write_state(state_path, state)
            if chosen is None:
                print(f"{utc_now()} queued: {state.get('gpu_snapshot', state.get('last_query_error'))}", flush=True)
                time.sleep(args.poll_seconds)
                continue
            # Check again directly before launch. This is a cooperative guard,
            # not an exclusive GPU reservation against other users' schedulers.
            fresh = next((g for g in gpu_snapshot() if g["uuid"] == chosen["uuid"]), None)
            if fresh is None or not idle(fresh, memory_limit_mib=args.memory_limit_mib,
                                        utilization_limit=args.utilization_limit):
                counts.clear()
                continue
            command, env = build_launch(repo, args.experiment, chosen["uuid"],
                microbatch=args.microbatch, accumulation=args.accumulation, steps=args.steps,
                launch_script=launch_script)
            checkpoint_root = repo / "checkpoints" / CONFIG / args.experiment
            if checkpoint_root.exists():
                raise RuntimeError(f"Refusing to overwrite/resume existing experiment: {checkpoint_root}")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a") as log:
                print(f"{utc_now()} launching {command} on {chosen['uuid']}", flush=True)
                log.write(f"\n{utc_now()} queue launch: {json.dumps(command)}\n"); log.flush()
                # Keep this experiment's lock in the pipeline too: if a remote
                # supervisor is accidentally killed, a second queue still
                # cannot launch duplicate work while its child is alive.
                child = subprocess.Popen(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT,
                                         pass_fds=(lock.fileno(),))
                state.update(status="running", started_at_utc=utc_now(), training_pid=child.pid,
                    gpu_index=chosen["index"], gpu_uuid=chosen["uuid"], command=command,
                    training_environment={k: env[k] for k in ["EXP_NAME", "CUDA_VISIBLE_DEVICES", "STEPS",
                       "BATCH_SIZE", "GRADIENT_ACCUMULATION_STEPS", "FSDP_DEVICES", "RESUME"]})
                write_state(state_path, state)
                return_code = child.wait()
                state.update(status="completed" if return_code == 0 else "failed",
                             exit_code=return_code, finished_at_utc=utc_now())
                write_state(state_path, state)
                raise SystemExit(return_code if return_code >= 0 else 128-return_code)
    except KeyboardInterrupt:
        state.update(status="interrupted", finished_at_utc=utc_now())
        write_state(state_path, state)
        raise
    except Exception as error:
        state.update(status="failed", error=str(error), finished_at_utc=utc_now())
        write_state(state_path, state)
        raise


if __name__ == "__main__":
    main()
