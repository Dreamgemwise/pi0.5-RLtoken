#!/usr/bin/env bash
# GPU-idle queue entry point: validate a genuine full update before the 40k job.
set -euo pipefail
FULL_PIPELINE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$FULL_PIPELINE_ROOT"
PI05_PYTHON="${PI05_PYTHON:-$HOME/miniforge3/envs/openpi-dev/bin/python}"
FULL_PIPELINE_EXPERIMENT="${EXP_NAME:-insert_joint_position_pi05_base_full_server_40k_v1}"
FULL_PIPELINE_STEPS="${STEPS:-40000}"
FULL_PIPELINE_BATCH="${BATCH_SIZE:-2}"
FULL_PIPELINE_ACCUMULATION="${GRADIENT_ACCUMULATION_STEPS:-8}"
FULL_PIPELINE_EFFECTIVE=$((FULL_PIPELINE_BATCH * FULL_PIPELINE_ACCUMULATION))
FULL_PIPELINE_STATE="tmp/server_setup/${FULL_PIPELINE_EXPERIMENT}.pipeline.json"
mkdir -p tmp/server_setup logs/position_training
export PYTHONUNBUFFERED=1
export PYTHONPATH="$FULL_PIPELINE_ROOT/src:$FULL_PIPELINE_ROOT/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_LEROBOT_HOME="$FULL_PIPELINE_ROOT/datasets" HF_HUB_OFFLINE=1
export OPENPI_DATA_HOME="$FULL_PIPELINE_ROOT/.cache/openpi"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$FULL_PIPELINE_ROOT/tmp/jax-cache-full-position"
export HF_HOME="$FULL_PIPELINE_ROOT/tmp/hf-home"
export HF_DATASETS_CACHE="$FULL_PIPELINE_ROOT/tmp/hf-datasets"
export XDG_CACHE_HOME="$FULL_PIPELINE_ROOT/tmp/cache"
export MPLCONFIGDIR="$FULL_PIPELINE_ROOT/tmp/matplotlib"
export TMPDIR="$FULL_PIPELINE_ROOT/tmp/runtime"
mkdir -p "$TMPDIR" "$HF_HOME" "$HF_DATASETS_CACHE" "$JAX_COMPILATION_CACHE_DIR" "$MPLCONFIGDIR"

phase() {
  "$PI05_PYTHON" - "$FULL_PIPELINE_STATE" "$1" "$FULL_PIPELINE_EXPERIMENT" \
    "$FULL_PIPELINE_BATCH" "$FULL_PIPELINE_ACCUMULATION" "$FULL_PIPELINE_STEPS" <<'PY'
from pathlib import Path
from datetime import datetime, timezone
import json, os, sys
p=Path(sys.argv[1]);value=json.loads(p.read_text()) if p.exists() else {}
value.update(phase=sys.argv[2],experiment=sys.argv[3],microbatch=int(sys.argv[4]),
 accumulation=int(sys.argv[5]),optimizer_steps=int(sys.argv[6]),gpu_uuid=os.environ.get("CUDA_VISIBLE_DEVICES"),
 updated_at_utc=datetime.now(timezone.utc).isoformat(),robot_connections=0)
value.setdefault("history",[]).append(dict(phase=value["phase"],at_utc=value["updated_at_utc"]))
t=p.with_suffix(".tmp");t.write_text(json.dumps(value,indent=2)+"\n");t.replace(p)
PY
}
trap 'phase failed' ERR
phase checking_inputs
bash local_deploy/train_position_full_server.sh --check-inputs
phase smoke_training
run_smoke() {
  FULL_PIPELINE_SMOKE="${FULL_PIPELINE_EXPERIMENT}_smoke_mb${FULL_PIPELINE_BATCH}"
  FULL_PIPELINE_SMOKE_LOG="logs/position_training/${FULL_PIPELINE_SMOKE}.log"
  EXP_NAME="$FULL_PIPELINE_SMOKE" STEPS=2 BATCH_SIZE="$FULL_PIPELINE_BATCH" \
    GRADIENT_ACCUMULATION_STEPS="$FULL_PIPELINE_ACCUMULATION" LOG_INTERVAL=1 SAVE_INTERVAL=1 RESUME=0 \
    bash local_deploy/train_position_full_server.sh > "$FULL_PIPELINE_SMOKE_LOG" 2>&1
}
smoke_exceeded_memory() {
  "$PI05_PYTHON" - "$FULL_PIPELINE_SMOKE_LOG" <<'PY'
from pathlib import Path
import re,sys
text=Path(sys.argv[1]).read_text(errors="replace")
raise SystemExit(0 if re.search(r"RESOURCE_EXHAUSTED|CUDA_ERROR_OUT_OF_MEMORY|out of memory",text,re.I) else 1)
PY
}
if run_smoke; then
  :
else
  FULL_PIPELINE_SMOKE_CODE=$?
  if [[ "$FULL_PIPELINE_BATCH" != 1 ]] && smoke_exceeded_memory; then
    printf 'Smoke exceeded GPU memory; retrying one fresh smoke with microbatch 1, effective batch preserved.\n'
    FULL_PIPELINE_BATCH=1
    FULL_PIPELINE_ACCUMULATION="$FULL_PIPELINE_EFFECTIVE"
    phase smoke_retry_microbatch1
    run_smoke
  else
    cat "$FULL_PIPELINE_SMOKE_LOG"
    phase smoke_failed
    exit "$FULL_PIPELINE_SMOKE_CODE"
  fi
fi
phase smoke_checkpoint_reload
"$PI05_PYTHON" local_deploy/check_position_policy_local.py \
  --config pi05_fr3_insert_joint_position_full_rtc \
  --checkpoint "checkpoints/pi05_fr3_insert_joint_position_full_server/$FULL_PIPELINE_SMOKE/1" \
  --report "tmp/server_setup/${FULL_PIPELINE_EXPERIMENT}.smoke_policy.json"

# A successful smoke is a separate experiment. Formal training starts from the
# original official base again, not from smoke or the previous 20k LoRA model.
phase formal_training
EXP_NAME="$FULL_PIPELINE_EXPERIMENT" STEPS="$FULL_PIPELINE_STEPS" BATCH_SIZE="$FULL_PIPELINE_BATCH" \
  GRADIENT_ACCUMULATION_STEPS="$FULL_PIPELINE_ACCUMULATION" RESUME=0 \
  bash local_deploy/train_position_full_server.sh
phase final_checkpoint_reload
"$PI05_PYTHON" local_deploy/check_position_policy_local.py \
  --config pi05_fr3_insert_joint_position_full_rtc \
  --checkpoint "checkpoints/pi05_fr3_insert_joint_position_full_server/$FULL_PIPELINE_EXPERIMENT/$((FULL_PIPELINE_STEPS-1))" \
  --report "tmp/server_setup/${FULL_PIPELINE_EXPERIMENT}.final_policy.json"
phase completed
