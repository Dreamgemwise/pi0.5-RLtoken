#!/usr/bin/env bash
# Independent two-step checkpoint validation, then fresh official-base 40k run.
set -euo pipefail
POSITION_PIPELINE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$POSITION_PIPELINE_ROOT"
PI05_PYTHON="${PI05_PYTHON:-$HOME/miniforge3/envs/openpi-dev/bin/python}"
POSITION_PIPELINE_CONFIG=pi05_fr3_insert_joint_position_vlm_lora_action_full_40k
POSITION_PIPELINE_EXPERIMENT="${EXP_NAME:-insert_joint_position_pi05_base_vlm_lora_action_full_40k_v1}"
POSITION_PIPELINE_STATE="tmp/server_setup/${POSITION_PIPELINE_EXPERIMENT}.pipeline.json"
export PYTHONPATH="$POSITION_PIPELINE_ROOT/src:$POSITION_PIPELINE_ROOT/packages/openpi-client/src"
export HF_HUB_OFFLINE=1 HF_LEROBOT_HOME="$POSITION_PIPELINE_ROOT/datasets"
export OPENPI_DATA_HOME="$POSITION_PIPELINE_ROOT/.cache/openpi"
export JAX_COMPILATION_CACHE_DIR="$POSITION_PIPELINE_ROOT/tmp/jax-cache-position-lora40k"
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
mkdir -p tmp/server_setup logs/position_training
phase() {
  "$PI05_PYTHON" - "$POSITION_PIPELINE_STATE" "$1" "$POSITION_PIPELINE_EXPERIMENT" <<'PY'
from pathlib import Path
from datetime import datetime,timezone
import json,os,sys
p=Path(sys.argv[1]);v=json.loads(p.read_text()) if p.exists() else {}
v.update(phase=sys.argv[2],experiment=sys.argv[3],updated_at_utc=datetime.now(timezone.utc).isoformat(),
 gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),batch=int(os.environ.get('BATCH_SIZE','8')),
 accumulation=int(os.environ.get('GRADIENT_ACCUMULATION_STEPS','1')),optimizer_steps=40000,
 initialization='original official pi05_base',action_space='joint_position',robot_connections=0)
v.setdefault('history',[]).append(dict(phase=v['phase'],at_utc=v['updated_at_utc']))
t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
PY
}
trap 'phase failed' ERR
trap 'phase user_stopped; exit 143' TERM
trap 'phase user_stopped; exit 130' INT
phase checking_inputs
EXP_NAME="$POSITION_PIPELINE_EXPERIMENT" bash local_deploy/train_position_lora40k_server.sh --check-inputs
POSITION_PIPELINE_SMOKE="${POSITION_PIPELINE_EXPERIMENT}_smoke"
phase smoke_training
EXP_NAME="$POSITION_PIPELINE_SMOKE" STEPS=2 SAVE_INTERVAL=1 LOG_INTERVAL=1 RESUME=0 \
  bash local_deploy/train_position_lora40k_server.sh \
  > "logs/position_training/${POSITION_PIPELINE_SMOKE}.log" 2>&1
phase smoke_checkpoint_reload
"$PI05_PYTHON" local_deploy/check_position_lora40k_policy_offline.py \
  --checkpoint "checkpoints/$POSITION_PIPELINE_CONFIG/$POSITION_PIPELINE_SMOKE/1" \
  --report "tmp/server_setup/${POSITION_PIPELINE_EXPERIMENT}.smoke_reload.json"
phase formal_training
EXP_NAME="$POSITION_PIPELINE_EXPERIMENT" STEPS=40000 RESUME=0 \
  bash local_deploy/train_position_lora40k_server.sh
phase final_checkpoint_reload
"$PI05_PYTHON" local_deploy/check_position_lora40k_policy_offline.py \
  --checkpoint "checkpoints/$POSITION_PIPELINE_CONFIG/$POSITION_PIPELINE_EXPERIMENT/39999" \
  --report "tmp/server_setup/${POSITION_PIPELINE_EXPERIMENT}.final_reload.json"
phase completed
