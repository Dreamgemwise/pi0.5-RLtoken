"""Launch a separate Cartesian-state DROID experiment on an idle server GPU."""

from __future__ import annotations

import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path("/data/mqz/pi05_fr3_cartesian_pose_state_droid")
CONFIG = "pi05_fr3_insert_cartesian_pose_state_droid_vision_full_action_full_language_lora_40k"
EXPERIMENT = "insert_cartesian_pose_state_pi05_droid_vision_full_action_full_language_lora_40k_v1"
GPU_UUID = "GPU-a14079ef-c7eb-5e20-6602-3ec286a9bb94"
PYTHON = "/home/mqz/miniforge3/envs/openpi-dev/bin/python"


def main() -> None:
    os.chdir(ROOT)
    records = ROOT / "tmp/server_setup"
    records.mkdir(parents=True, exist_ok=True)
    job_path = records / f"{EXPERIMENT}.job.json"
    gpu_lock = open(f"/data/mqz/.pi05-training-{GPU_UUID}.lock", "a+")
    experiment_lock = open(records / f"{EXPERIMENT}.lock", "a+")
    for lock in (gpu_lock, experiment_lock):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if job_path.exists():
        raise RuntimeError(f"Existing launch record requires inspection: {job_path}")
    if (ROOT / "checkpoints" / CONFIG / EXPERIMENT).exists():
        raise RuntimeError("Formal checkpoint directory exists; refusing to overwrite")
    if shutil.disk_usage(ROOT).free < 200 * 1024**3:
        raise RuntimeError("Less than 200 GiB available for the independent training run")

    gpu_query = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    gpu_rows = [[part.strip() for part in line.split(",")] for line in gpu_query.splitlines() if line.strip()]
    selected = [row for row in gpu_rows if row[1] == GPU_UUID]
    if len(selected) != 1 or selected[0][0] != "0" or int(selected[0][2]) > 512 or int(selected[0][3]) > 5:
        raise RuntimeError(f"GPU0 is not idle: {selected}")
    app_query = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True,
    )
    if any(GPU_UUID in line for line in app_query.splitlines()):
        raise RuntimeError("GPU0 already has a compute process")
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    selection = dict(
        checked_at_utc=now, gpu_uuid=GPU_UUID, gpu_rows=gpu_rows,
        existing_compute_apps=app_query.splitlines(), selected_gpu_idle=True,
    )
    (records / f"{EXPERIMENT}.gpu_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    log_path = ROOT / "logs/cartesian_pose_state_training" / f"{EXPERIMENT}.pipeline.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(
        os.environ, CUDA_VISIBLE_DEVICES=GPU_UUID, EXP_NAME=EXPERIMENT,
        PI05_PYTHON=PYTHON, BATCH_SIZE="8", GRADIENT_ACCUMULATION_STEPS="1",
        PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
    )
    with log_path.open("xb") as log:
        process = subprocess.Popen(
            ["bash", "local_deploy/train_cartesian_pose_state_droid_pipeline.sh"],
            cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True,
            pass_fds=(gpu_lock.fileno(), experiment_lock.fileno()),
        )
        record = dict(
            status="running", phase="starting", pipeline_pid=process.pid, process_group=process.pid,
            started_at_utc=now, project=str(ROOT), config=CONFIG, experiment=EXPERIMENT,
            gpu_uuid=GPU_UUID, initializer="official pi05_droid", optimizer_steps=40000,
            observation_state="cartesian_pose_plus_gripper", dataset_observation_column="observation.state",
            action_space="absolute_cartesian_pose", action_horizon=15, physical_dimensions=8,
            batch_size=8, accumulation=1, image_encoder_full=True, action_expert_full=True,
            language_lora_rank=16, log=str(log_path), robot_connections=0,
        )
        temporary = job_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(job_path)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
