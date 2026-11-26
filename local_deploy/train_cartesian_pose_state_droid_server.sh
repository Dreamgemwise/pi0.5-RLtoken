#!/usr/bin/env bash
# Independent Cartesian pose observation and absolute Cartesian action recipe.
set -euo pipefail
POSE_STATE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$POSE_STATE_ROOT"
PI05_PYTHON="${PI05_PYTHON:-/home/mqz/miniforge3/envs/openpi-dev/bin/python}"
POSE_STATE_CONFIG=pi05_fr3_insert_cartesian_pose_state_droid_vision_full_action_full_language_lora_40k
POSE_STATE_EXPERIMENT="${EXP_NAME:-insert_cartesian_pose_state_pi05_droid_vision_full_action_full_language_lora_40k_v1}"
POSE_STATE_PARAMS="$POSE_STATE_ROOT/models/pi05_droid/params"
case "$POSE_STATE_EXPERIMENT" in ''|.|..|*[!a-zA-Z0-9_.-]*) printf 'Invalid EXP_NAME.\n' >&2; exit 2 ;; esac
if [[ "$#" != 0 && ( "$#" != 1 || "$1" != --check-inputs ) ]]; then
  printf 'Use named environment overrides, or --check-inputs.\n' >&2; exit 2
fi
if [[ "${BATCH_SIZE:-8}" != 8 || "${GRADIENT_ACCUMULATION_STEPS:-1}" != 1 || "${RESUME:-0}" != 0 ]]; then
  printf 'This independent recipe requires batch8, accumulation1, and fresh official-base initialization.\n' >&2; exit 2
fi
POSE_STATE_STEPS="${STEPS:-40000}"
POSE_STATE_SAVE_INTERVAL="${SAVE_INTERVAL:-1000}"
if [[ "$POSE_STATE_STEPS" != 40000 && "$POSE_STATE_STEPS" != 2 ]]; then
  printf 'STEPS must be 40000 (formal) or 2 (isolated smoke).\n' >&2; exit 2
fi
if [[ ( "$POSE_STATE_STEPS" == 40000 && "$POSE_STATE_SAVE_INTERVAL" != 1000 ) ||
      ( "$POSE_STATE_STEPS" == 2 && "$POSE_STATE_SAVE_INTERVAL" != 1 ) ]]; then
  printf 'SAVE_INTERVAL must be 1000 for formal training and 1 for smoke.\n' >&2; exit 2
fi
export PYTHONPATH="$POSE_STATE_ROOT/src:$POSE_STATE_ROOT/packages/openpi-client/src"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_LEROBOT_HOME="$POSE_STATE_ROOT/datasets" OPENPI_DATA_HOME="$POSE_STATE_ROOT/.cache/openpi"
export HF_HOME="$POSE_STATE_ROOT/tmp/hf-home" HF_DATASETS_CACHE="$POSE_STATE_ROOT/tmp/hf-datasets"
export XDG_CACHE_HOME="$POSE_STATE_ROOT/tmp/cache" MPLCONFIGDIR="$POSE_STATE_ROOT/tmp/matplotlib"
export JAX_COMPILATION_CACHE_DIR="$POSE_STATE_ROOT/tmp/jax-cache-cartesian-pose-state-droid-h15"
export TMPDIR="$POSE_STATE_ROOT/tmp/runtime"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p "$TMPDIR" "$HF_HOME" "$HF_DATASETS_CACHE" "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR" tmp/server_setup
"$PI05_PYTHON" - "$POSE_STATE_PARAMS" <<'PY'
from pathlib import Path
import hashlib,json,sys
p=Path(sys.argv[1]);v=json.loads((p.parent/'base_provenance.json').read_text())
assert v['model_id']=='pi05_droid' and v['source_uri']=='gs://openpi-assets/checkpoints/pi05_droid'
assert v['all_objects_checksum_verified'] is True and v['pinned_object_generations'] is True
assert hashlib.sha256((p/'_METADATA').read_bytes()).hexdigest()==v['params_metadata_sha256']
print('Verified checksum-pinned original official pi05_droid initializer.')
PY
if [[ "${1:-}" == --check-inputs ]]; then
  JAX_PLATFORMS=cpu "$PI05_PYTHON" local_deploy/verify_cartesian_pose_state_droid_training_inputs.py \
    --check-model-shapes --report "tmp/server_setup/${POSE_STATE_EXPERIMENT}.inputs.json"
  exit
fi
if [[ -z "$CUDA_VISIBLE_DEVICES" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
  printf 'Select exactly one GPU for this experiment.\n' >&2; exit 2
fi
if [[ -e "checkpoints/$POSE_STATE_CONFIG/$POSE_STATE_EXPERIMENT" ]]; then
  printf 'Checkpoint directory exists; refusing to resume or overwrite this experiment.\n' >&2; exit 2
fi
args=(
  -u scripts/train.py "$POSE_STATE_CONFIG" --exp-name "$POSE_STATE_EXPERIMENT"
  --weight-loader.params-path "$POSE_STATE_PARAMS"
  --num-train-steps "$POSE_STATE_STEPS" --batch-size 8 --gradient-accumulation-steps 1
  --fsdp-devices 1 --num-workers "${NUM_WORKERS:-4}" --seed 42
  --save-interval "$POSE_STATE_SAVE_INTERVAL" --keep-period 10000
  --checkpoint-max-to-keep 2 --log-interval "${LOG_INTERVAL:-10}"
)
printf 'Cartesian pose state DROID: full vision/action; language LoRA rank16.\n'
printf 'H15; state/output absolute fr3_link0->fr3_link8 xyz(m)+quaternion_xyzw+gripper; no joint7 offset.\n'
printf '8 physical state/action channels; internal padding to32 excluded from action loss.\n'
printf 'Command:'; printf ' %q' "$PI05_PYTHON" "${args[@]}"; printf '\n'
exec "$PI05_PYTHON" "${args[@]}"
