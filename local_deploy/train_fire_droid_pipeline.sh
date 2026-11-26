#!/usr/bin/env bash
# Validate DROID/base, actual loader and saved inference before fresh 40k SFT.
set -euo pipefail
FIRE_PIPELINE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$FIRE_PIPELINE_ROOT"
PI05_PYTHON="${PI05_PYTHON:-/home/handsome/mqz/envs/pi05-fire/bin/python}"
FIRE_PIPELINE_CONFIG=pi05_fr3_fire_delta7_droid_vision_full_action_full_language_lora_40k
FIRE_PIPELINE_EXPERIMENT="${EXP_NAME:-insert_fire_delta7_pi05_droid_vision_full_action_full_language_lora_40k_v1}"
FIRE_PIPELINE_STATE="tmp/server_setup/${FIRE_PIPELINE_EXPERIMENT}.pipeline.json"
export PYTHONPATH="$FIRE_PIPELINE_ROOT/src:$FIRE_PIPELINE_ROOT/packages/openpi-client/src"
export HF_HUB_OFFLINE=1 HF_LEROBOT_HOME="$FIRE_PIPELINE_ROOT/datasets"
export OPENPI_DATA_HOME="$FIRE_PIPELINE_ROOT/.cache/openpi"
export JAX_COMPILATION_CACHE_DIR="$FIRE_PIPELINE_ROOT/tmp/jax-cache-fire-droid"
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p tmp/server_setup logs/fire_training
phase() {
  "$PI05_PYTHON" - "$FIRE_PIPELINE_STATE" "$1" "$FIRE_PIPELINE_EXPERIMENT" <<'PY'
from pathlib import Path
from datetime import datetime,timezone
import json,os,sys
p=Path(sys.argv[1]);v=json.loads(p.read_text()) if p.exists() else {}
v.update(phase=sys.argv[2],experiment=sys.argv[3],updated_at_utc=datetime.now(timezone.utc).isoformat(),
 gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),batch=int(os.environ.get('BATCH_SIZE','8')),
 accumulation=int(os.environ.get('GRADIENT_ACCUMULATION_STEPS','1')),optimizer_steps=40000,
 initialization='official pi05_droid',wire_action_shape=[15,8],physical_loss_dimensions=7,robot_connections=0)
v.setdefault('history',[]).append(dict(phase=v['phase'],at_utc=v['updated_at_utc']))
t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
job_path=p.with_name(p.name.replace('.pipeline.json','.job.json'))
if job_path.exists():
 job=json.loads(job_path.read_text());job.update(pipeline_phase=v['phase'],last_phase_at_utc=v['updated_at_utc'])
 job['status']='formal_training_running' if v['phase']=='formal_training' else v['phase']
 if v['phase'] in ('completed','failed','user_stopped'):job['finished_at_utc']=v['updated_at_utc']
 q=job_path.with_suffix('.tmp');q.write_text(json.dumps(job,indent=2)+'\n');q.replace(job_path)
PY
}
trap 'phase failed' ERR
trap 'phase user_stopped; exit 143' TERM
trap 'phase user_stopped; exit 130' INT
phase waiting_for_verified_droid
while [[ ! -f models/pi05_droid/base_provenance.json ]]; do sleep 10; done
phase checking_inputs
EXP_NAME="$FIRE_PIPELINE_EXPERIMENT" bash local_deploy/train_fire_droid_server.sh --check-inputs
phase waiting_for_idle_gpu
CUDA_VISIBLE_DEVICES="$("$PI05_PYTHON" local_deploy/select_fire_idle_gpu.py \
  --indices "${FIRE_GPU_INDICES:-0,1}" \
  --report "tmp/server_setup/${FIRE_PIPELINE_EXPERIMENT}.gpu_selection.json")"
export CUDA_VISIBLE_DEVICES
FIRE_PIPELINE_SMOKE="${FIRE_PIPELINE_EXPERIMENT}_smoke"
phase smoke_training
EXP_NAME="$FIRE_PIPELINE_SMOKE" STEPS=2 SAVE_INTERVAL=1 LOG_INTERVAL=1 RESUME=0 \
  bash local_deploy/train_fire_droid_server.sh > "logs/fire_training/${FIRE_PIPELINE_SMOKE}.log" 2>&1
phase smoke_checkpoint_reload
"$PI05_PYTHON" local_deploy/check_fire_policy_offline.py \
  --checkpoint "checkpoints/$FIRE_PIPELINE_CONFIG/$FIRE_PIPELINE_SMOKE/1" \
  --report "tmp/server_setup/${FIRE_PIPELINE_EXPERIMENT}.smoke_reload.json"
phase formal_training
EXP_NAME="$FIRE_PIPELINE_EXPERIMENT" STEPS=40000 RESUME=0 bash local_deploy/train_fire_droid_server.sh
phase final_checkpoint_reload
"$PI05_PYTHON" local_deploy/check_fire_policy_offline.py \
  --checkpoint "checkpoints/$FIRE_PIPELINE_CONFIG/$FIRE_PIPELINE_EXPERIMENT/39999" \
  --report "tmp/server_setup/${FIRE_PIPELINE_EXPERIMENT}.final_reload.json"
phase completed
