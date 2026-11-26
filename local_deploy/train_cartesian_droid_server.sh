#!/usr/bin/env bash
# Absolute Cartesian xyz/quaternion/gripper from DROID; all eight channels trained.
set -euo pipefail
CARTESIAN_DROID_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CARTESIAN_DROID_ROOT"
PI05_PYTHON="${PI05_PYTHON:-/home/mqz/miniforge3/envs/openpi-dev/bin/python}"
CARTESIAN_DROID_CONFIG=pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k
CARTESIAN_DROID_EXPERIMENT="${EXP_NAME:-insert_cartesian_flange_pi05_droid_vision_full_action_full_language_lora_40k_v1}"
CARTESIAN_DROID_PARAMS="$CARTESIAN_DROID_ROOT/models/pi05_droid/params"
case "$CARTESIAN_DROID_EXPERIMENT" in ''|.|..|*/*) printf 'Invalid EXP_NAME.\n' >&2; exit 2 ;; esac
export PYTHONPATH="$CARTESIAN_DROID_ROOT/src:$CARTESIAN_DROID_ROOT/packages/openpi-client/src"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export HF_LEROBOT_HOME="$CARTESIAN_DROID_ROOT/datasets" OPENPI_DATA_HOME="$CARTESIAN_DROID_ROOT/.cache/openpi"
export HF_HOME="$CARTESIAN_DROID_ROOT/tmp/hf-home" HF_DATASETS_CACHE="$CARTESIAN_DROID_ROOT/tmp/hf-datasets"
export XDG_CACHE_HOME="$CARTESIAN_DROID_ROOT/tmp/cache" MPLCONFIGDIR="$CARTESIAN_DROID_ROOT/tmp/matplotlib"
export JAX_COMPILATION_CACHE_DIR="$CARTESIAN_DROID_ROOT/tmp/jax-cache-cartesian-droid-h15"
export TMPDIR="$CARTESIAN_DROID_ROOT/tmp/runtime"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p "$TMPDIR" "$HF_HOME" "$HF_DATASETS_CACHE" "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR" tmp/server_setup
if [[ -z "$CUDA_VISIBLE_DEVICES" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
  printf 'Select exactly one GPU for this experiment.\n' >&2; exit 2
fi
"$PI05_PYTHON" - "$CARTESIAN_DROID_PARAMS" "${BATCH_SIZE:-8}" "${GRADIENT_ACCUMULATION_STEPS:-1}" "${STEPS:-40000}" <<'PY'
from pathlib import Path
import hashlib,json,sys
p=Path(sys.argv[1]);v=json.loads((p.parent/'base_provenance.json').read_text())
assert v['model_id']=='pi05_droid' and v['source_uri']=='gs://openpi-assets/checkpoints/pi05_droid'
assert v['all_objects_checksum_verified'] and v['pinned_object_generations']
assert hashlib.sha256((p/'_METADATA').read_bytes()).hexdigest()==v['params_metadata_sha256']
assert min(map(int,sys.argv[2:]))>0
print('Verified checksum-pinned official pi05_droid; no pi05_base or task-finetuned initializer.')
PY
if [[ "${1:-}" == --check-inputs ]]; then
  [[ "$#" == 1 ]] || { printf 'Unexpected input-check arguments.\n' >&2; exit 2; }
  JAX_PLATFORMS=cpu "$PI05_PYTHON" local_deploy/verify_cartesian_droid_training_inputs.py \
    --report "tmp/server_setup/${CARTESIAN_DROID_EXPERIMENT}.inputs.json"
  exit
fi
if [[ "$#" != 0 ]]; then printf 'Use named environment overrides.\n' >&2; exit 2; fi
args=(
  -u scripts/train.py "$CARTESIAN_DROID_CONFIG" --exp-name "$CARTESIAN_DROID_EXPERIMENT"
  --weight-loader.params-path "$CARTESIAN_DROID_PARAMS"
  --num-train-steps "${STEPS:-40000}" --batch-size "${BATCH_SIZE:-8}"
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-1}"
  --fsdp-devices 1 --num-workers "${NUM_WORKERS:-4}"
  --save-interval "${SAVE_INTERVAL:-1000}" --keep-period 10000
  --checkpoint-max-to-keep 2 --log-interval "${LOG_INTERVAL:-10}"
)
if [[ "${RESUME:-0}" == 1 ]]; then args+=(--resume); fi
printf 'Cartesian DROID: SigLIP full, action expert full, language LoRA rank16.\n'
printf 'H15; absolute xyz(m)+quaternion_xyzw+gripper. All 8 physical channels train; internal padding to32 excluded.\n'
printf 'Command:'; printf ' %q' "$PI05_PYTHON" "${args[@]}"; printf '\n'
exec "$PI05_PYTHON" "${args[@]}"
