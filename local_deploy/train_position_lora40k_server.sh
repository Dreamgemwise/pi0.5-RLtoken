#!/usr/bin/env bash
# Joint-angle labels; language/visual LoRA and full action expert.
set -euo pipefail
POSITION_LORA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$POSITION_LORA_ROOT"
PI05_PYTHON="${PI05_PYTHON:-$HOME/miniforge3/envs/openpi-dev/bin/python}"
POSITION_LORA_CONFIG=pi05_fr3_insert_joint_position_vlm_lora_action_full_40k
POSITION_LORA_BASE="$POSITION_LORA_ROOT/models/pi05_base/params"
POSITION_LORA_EXPERIMENT="${EXP_NAME:-insert_joint_position_pi05_base_vlm_lora_action_full_40k_v1}"
case "$POSITION_LORA_EXPERIMENT" in
  ''|.|..|*/*) printf 'EXP_NAME must be one nonempty directory name.\n' >&2; exit 2 ;;
esac
export PYTHONPATH="$POSITION_LORA_ROOT/src:$POSITION_LORA_ROOT/packages/openpi-client/src"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OPENPI_DATA_HOME="$POSITION_LORA_ROOT/.cache/openpi"
export HF_LEROBOT_HOME="$POSITION_LORA_ROOT/datasets"
export HF_HOME="$POSITION_LORA_ROOT/tmp/hf-home"
export HF_DATASETS_CACHE="$POSITION_LORA_ROOT/tmp/hf-datasets"
export XDG_CACHE_HOME="$POSITION_LORA_ROOT/tmp/cache"
export JAX_COMPILATION_CACHE_DIR="$POSITION_LORA_ROOT/tmp/jax-cache-position-lora40k"
export MPLCONFIGDIR="$POSITION_LORA_ROOT/tmp/matplotlib"
export TMPDIR="$POSITION_LORA_ROOT/tmp/runtime"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
if [[ -z "$CUDA_VISIBLE_DEVICES" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
  printf 'Select exactly one GPU.\n' >&2; exit 2
fi
mkdir -p "$TMPDIR" "$HF_HOME" "$HF_DATASETS_CACHE" "$JAX_COMPILATION_CACHE_DIR" "$MPLCONFIGDIR" tmp/server_setup
"$PI05_PYTHON" - "$POSITION_LORA_BASE" "${BATCH_SIZE:-8}" "${GRADIENT_ACCUMULATION_STEPS:-1}" "${STEPS:-40000}" <<'PY'
from pathlib import Path
import hashlib,json,sys
p=Path(sys.argv[1]);provenance=json.loads((p.parent/'base_provenance.json').read_text())
assert provenance.get('model_id')=='pi05_base' and provenance.get('all_objects_checksum_verified')
assert hashlib.sha256((p/'_METADATA').read_bytes()).hexdigest()==provenance['params_metadata_sha256']
assert (p/'manifest.ocdbt').is_file()
assert min(map(int,sys.argv[2:]))>0
print('Verified original official pi05_base initializer; independent joint-angle experiment.')
PY
if [[ "${1:-}" == "--check-inputs" ]]; then
  [[ "$#" == 1 ]] || { printf 'Unexpected input-check arguments.\n' >&2; exit 2; }
  JAX_PLATFORMS=cpu "$PI05_PYTHON" local_deploy/verify_position_lora40k_inputs.py \
    --report "tmp/server_setup/${POSITION_LORA_EXPERIMENT}.inputs.json"
  exit
fi
if [[ "$#" != 0 ]]; then printf 'Use named environment overrides only.\n' >&2; exit 2; fi
args=(
  -u scripts/train.py "$POSITION_LORA_CONFIG"
  --exp-name "$POSITION_LORA_EXPERIMENT"
  --weight-loader.params-path "$POSITION_LORA_BASE"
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
printf 'Joint-position: full action expert+projections; language/image LoRA rank16; both backbones frozen.\n'
printf 'Targets: seven raw hardware joint angles(rad)+gripper; next-state labels; H50/15Hz.\n'
printf 'Command:'
printf ' %q' "$PI05_PYTHON" "${args[@]}"
printf '\n'
exec "$PI05_PYTHON" "${args[@]}"
