#!/usr/bin/env bash
# Independent two-step checkpoint validation, then fresh official-base 40k run.
set -euo pipefail
CARTESIAN_DROID_PIPELINE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CARTESIAN_DROID_PIPELINE_ROOT"
PI05_PYTHON="${PI05_PYTHON:-/home/mqz/miniforge3/envs/openpi-dev/bin/python}"
CARTESIAN_DROID_PIPELINE_CONFIG=pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k
CARTESIAN_DROID_PIPELINE_EXPERIMENT="${EXP_NAME:-insert_cartesian_flange_pi05_droid_vision_full_action_full_language_lora_40k_v1}"
CARTESIAN_DROID_PIPELINE_STATE="tmp/server_setup/${CARTESIAN_DROID_PIPELINE_EXPERIMENT}.pipeline.json"
export PYTHONPATH="$CARTESIAN_DROID_PIPELINE_ROOT/src:$CARTESIAN_DROID_PIPELINE_ROOT/packages/openpi-client/src"
export HF_HUB_OFFLINE=1 HF_LEROBOT_HOME="$CARTESIAN_DROID_PIPELINE_ROOT/datasets"
export OPENPI_DATA_HOME="$CARTESIAN_DROID_PIPELINE_ROOT/.cache/openpi"
export JAX_COMPILATION_CACHE_DIR="$CARTESIAN_DROID_PIPELINE_ROOT/tmp/jax-cache-cartesian-droid-h15"
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p tmp/server_setup logs/cartesian_training
phase() {
  "$PI05_PYTHON" - "$CARTESIAN_DROID_PIPELINE_STATE" "$1" "$CARTESIAN_DROID_PIPELINE_EXPERIMENT" <<'PY'
from pathlib import Path
from datetime import datetime,timezone
import json,os,sys
p=Path(sys.argv[1]);v=json.loads(p.read_text()) if p.exists() else {}
v.update(phase=sys.argv[2],experiment=sys.argv[3],updated_at_utc=datetime.now(timezone.utc).isoformat(),
 gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),batch=int(os.environ.get('BATCH_SIZE','8')),
 accumulation=int(os.environ.get('GRADIENT_ACCUMULATION_STEPS','1')),optimizer_steps=40000,
 initialization='official pi05_droid',action_space='absolute_cartesian_pose',robot_connections=0)
v.setdefault('history',[]).append(dict(phase=v['phase'],at_utc=v['updated_at_utc']))
t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
job=p.with_name(f'{sys.argv[3]}.job.json')
if job.exists():
    record=json.loads(job.read_text())
    record.update(phase=v['phase'],updated_at_utc=v['updated_at_utc'])
    record['status']={'failed':'failed','user_stopped':'stopped','completed':'completed'}.get(v['phase'],'running')
    temp=job.with_suffix('.tmp');temp.write_text(json.dumps(record,indent=2)+'\n');temp.replace(job)
PY
}
trap 'phase failed' ERR
trap 'phase user_stopped; exit 143' TERM
trap 'phase user_stopped; exit 130' INT
phase checking_inputs
EXP_NAME="$CARTESIAN_DROID_PIPELINE_EXPERIMENT" bash local_deploy/train_cartesian_droid_server.sh --check-inputs
CARTESIAN_DROID_PIPELINE_SMOKE="${CARTESIAN_DROID_PIPELINE_EXPERIMENT}_smoke"
phase smoke_training
EXP_NAME="$CARTESIAN_DROID_PIPELINE_SMOKE" STEPS=2 SAVE_INTERVAL=1 LOG_INTERVAL=1 RESUME=0 \
  bash local_deploy/train_cartesian_droid_server.sh \
  > "logs/cartesian_training/${CARTESIAN_DROID_PIPELINE_SMOKE}.log" 2>&1
phase smoke_checkpoint_reload
"$PI05_PYTHON" local_deploy/check_cartesian_droid_policy_offline.py \
  --checkpoint "checkpoints/$CARTESIAN_DROID_PIPELINE_CONFIG/$CARTESIAN_DROID_PIPELINE_SMOKE/1" \
  --report "tmp/server_setup/${CARTESIAN_DROID_PIPELINE_EXPERIMENT}.smoke_reload.json"
phase formal_training
EXP_NAME="$CARTESIAN_DROID_PIPELINE_EXPERIMENT" STEPS=40000 RESUME=0 \
  bash local_deploy/train_cartesian_droid_server.sh
phase final_checkpoint_reload
"$PI05_PYTHON" local_deploy/check_cartesian_droid_policy_offline.py \
  --checkpoint "checkpoints/$CARTESIAN_DROID_PIPELINE_CONFIG/$CARTESIAN_DROID_PIPELINE_EXPERIMENT/39999" \
  --report "tmp/server_setup/${CARTESIAN_DROID_PIPELINE_EXPERIMENT}.final_reload.json"
phase completed
