#!/usr/bin/env bash
# Independent Cartesian experiment: full vision/action, language-only LoRA.
set -euo pipefail
CARTESIAN_VISION_FULL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CARTESIAN_VISION_FULL_ROOT"
PI05_PYTHON="${PI05_PYTHON:-$HOME/miniforge3/envs/openpi-dev/bin/python}"
export PYTHONPATH="$CARTESIAN_VISION_FULL_ROOT/src:$CARTESIAN_VISION_FULL_ROOT/packages/openpi-client/src"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OPENPI_DATA_HOME="$CARTESIAN_VISION_FULL_ROOT/.cache/openpi"
export HF_LEROBOT_HOME="$CARTESIAN_VISION_FULL_ROOT/datasets"
export HF_HOME="$CARTESIAN_VISION_FULL_ROOT/tmp/hf-home"
export HF_DATASETS_CACHE="$CARTESIAN_VISION_FULL_ROOT/tmp/hf-datasets"
export XDG_CACHE_HOME="$CARTESIAN_VISION_FULL_ROOT/tmp/cache"
export JAX_COMPILATION_CACHE_DIR="$CARTESIAN_VISION_FULL_ROOT/tmp/jax-cache-cartesian-vision-full40k"
export MPLCONFIGDIR="$CARTESIAN_VISION_FULL_ROOT/tmp/matplotlib"
export TMPDIR="$CARTESIAN_VISION_FULL_ROOT/tmp/runtime"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p "$TMPDIR" "$HF_HOME" "$HF_DATASETS_CACHE" "$JAX_COMPILATION_CACHE_DIR" "$MPLCONFIGDIR" tmp/server_setup
CARTESIAN_VISION_FULL_CONFIG=pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k
CARTESIAN_VISION_FULL_BASE="$CARTESIAN_VISION_FULL_ROOT/models/pi05_base/params"
CARTESIAN_VISION_FULL_EXPERIMENT="${EXP_NAME:-insert_cartesian_flange_pi05_base_vision_full_action_full_language_lora_40k_v1}"

"$PI05_PYTHON" - "$CARTESIAN_VISION_FULL_BASE" <<'PY'
from pathlib import Path
import hashlib,json,sys
p=Path(sys.argv[1]);provenance=json.loads((p.parent/'base_provenance.json').read_text())
assert provenance.get('model_id')=='pi05_base' and provenance.get('all_objects_checksum_verified')
assert hashlib.sha256((p/'_METADATA').read_bytes()).hexdigest()==provenance['params_metadata_sha256']
print('Verified original official pi05_base initializer; no previous fine-tuned weights are used.')
PY
if [[ "${1:-}" == "--check-inputs" ]]; then
  shift
  JAX_PLATFORMS=cpu "$PI05_PYTHON" local_deploy/verify_cartesian_vision_full40k_inputs.py \
    --report "tmp/server_setup/${CARTESIAN_VISION_FULL_EXPERIMENT}.inputs.json" "$@"
  exit
fi
args=(
  -u scripts/train.py "$CARTESIAN_VISION_FULL_CONFIG"
  --exp-name "$CARTESIAN_VISION_FULL_EXPERIMENT"
  --weight-loader.params-path "$CARTESIAN_VISION_FULL_BASE"
  --num-train-steps "${STEPS:-40000}"
  --batch-size "${BATCH_SIZE:-8}"
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-1}"
  --fsdp-devices 1
  --num-workers "${NUM_WORKERS:-4}"
  --save-interval "${SAVE_INTERVAL:-1000}"
  --keep-period 10000
  --checkpoint-max-to-keep 2
  --log-interval "${LOG_INTERVAL:-10}"
)
if [[ "${RESUME:-0}" == "1" ]]; then args+=(--resume); fi
printf 'Cartesian training: GPU=%s batch=%s accumulation=%s updates=%s experiment=%s\n' \
  "$CUDA_VISIBLE_DEVICES" "${BATCH_SIZE:-8}" "${GRADIENT_ACCUMULATION_STEPS:-1}" "${STEPS:-40000}" "$CARTESIAN_VISION_FULL_EXPERIMENT"
printf 'Language LoRA rank16; language backbone frozen. Entire SigLIP and action expert/projections train in full. No image LoRA.\n'
printf 'Absolute nominal flange xyz(m)+quaternion xyzw+gripper; joint observation and two images; H50 / 15Hz.\n'
printf 'Command:'; printf ' %q' "$PI05_PYTHON" "${args[@]}" "$@"; printf '\n'
exec "$PI05_PYTHON" "${args[@]}" "$@"
