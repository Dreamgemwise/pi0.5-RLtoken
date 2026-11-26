#!/usr/bin/env bash
# Validate one independent smoke checkpoint before starting fresh 40k training.
set -euo pipefail
CARTESIAN_VISION_PIPELINE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CARTESIAN_VISION_PIPELINE_ROOT"
PI05_PYTHON="${PI05_PYTHON:-$HOME/miniforge3/envs/openpi-dev/bin/python}"
CARTESIAN_VISION_PIPELINE_CONFIG=pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k
CARTESIAN_VISION_PIPELINE_EXPERIMENT="${EXP_NAME:-insert_cartesian_flange_pi05_base_vision_full_action_full_language_lora_40k_v1}"
CARTESIAN_VISION_PIPELINE_STATE="tmp/server_setup/${CARTESIAN_VISION_PIPELINE_EXPERIMENT}.pipeline.json"
export PYTHONPATH="$CARTESIAN_VISION_PIPELINE_ROOT/src:$CARTESIAN_VISION_PIPELINE_ROOT/packages/openpi-client/src"
export HF_HUB_OFFLINE=1 HF_LEROBOT_HOME="$CARTESIAN_VISION_PIPELINE_ROOT/datasets"
export OPENPI_DATA_HOME="$CARTESIAN_VISION_PIPELINE_ROOT/.cache/openpi"
export JAX_COMPILATION_CACHE_DIR="$CARTESIAN_VISION_PIPELINE_ROOT/tmp/jax-cache-cartesian-vision-full40k"
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
mkdir -p tmp/server_setup logs/cartesian_training
phase() {
  "$PI05_PYTHON" - "$CARTESIAN_VISION_PIPELINE_STATE" "$1" "$CARTESIAN_VISION_PIPELINE_EXPERIMENT" <<'PY'
from pathlib import Path
from datetime import datetime,timezone
import json,os,sys
p=Path(sys.argv[1]);v=json.loads(p.read_text()) if p.exists() else {}
v.update(phase=sys.argv[2],experiment=sys.argv[3],updated_at_utc=datetime.now(timezone.utc).isoformat(),
 gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),batch=int(os.environ.get('BATCH_SIZE','8')),
 accumulation=int(os.environ.get('GRADIENT_ACCUMULATION_STEPS','1')),optimizer_steps=40000,
 initialization='original official pi05_base',robot_connections=0)
v.setdefault('history',[]).append(dict(phase=v['phase'],at_utc=v['updated_at_utc']))
t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
PY
}
trap 'phase failed' ERR
trap 'phase user_stopped; exit 143' TERM
trap 'phase user_stopped; exit 130' INT
phase checking_inputs
EXP_NAME="$CARTESIAN_VISION_PIPELINE_EXPERIMENT" bash local_deploy/train_cartesian_vision_full40k_server.sh --check-inputs
CARTESIAN_VISION_PIPELINE_SMOKE="${CARTESIAN_VISION_PIPELINE_EXPERIMENT}_smoke"
phase smoke_training
EXP_NAME="$CARTESIAN_VISION_PIPELINE_SMOKE" STEPS=2 SAVE_INTERVAL=1 LOG_INTERVAL=1 RESUME=0 \
  bash local_deploy/train_cartesian_vision_full40k_server.sh \
  > "logs/cartesian_training/${CARTESIAN_VISION_PIPELINE_SMOKE}.log" 2>&1
phase smoke_checkpoint_reload
"$PI05_PYTHON" local_deploy/check_cartesian_policy_offline.py \
  --config "$CARTESIAN_VISION_PIPELINE_CONFIG" \
  --checkpoint "checkpoints/$CARTESIAN_VISION_PIPELINE_CONFIG/$CARTESIAN_VISION_PIPELINE_SMOKE/1" \
  --report "tmp/server_setup/${CARTESIAN_VISION_PIPELINE_EXPERIMENT}.smoke_reload.json"
phase formal_training
EXP_NAME="$CARTESIAN_VISION_PIPELINE_EXPERIMENT" STEPS=40000 RESUME=0 \
  bash local_deploy/train_cartesian_vision_full40k_server.sh
phase final_checkpoint_reload
"$PI05_PYTHON" local_deploy/check_cartesian_policy_offline.py \
  --config "$CARTESIAN_VISION_PIPELINE_CONFIG" \
  --checkpoint "checkpoints/$CARTESIAN_VISION_PIPELINE_CONFIG/$CARTESIAN_VISION_PIPELINE_EXPERIMENT/39999" \
  --report "tmp/server_setup/${CARTESIAN_VISION_PIPELINE_EXPERIMENT}.final_reload.json"
phase completed
