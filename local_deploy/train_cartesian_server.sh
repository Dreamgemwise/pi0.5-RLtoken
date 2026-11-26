#!/usr/bin/env bash
set -euo pipefail

CARTESIAN_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CARTESIAN_REPO_ROOT"
PI05_PYTHON="${PI05_PYTHON:-$HOME/miniforge3/envs/openpi-dev/bin/python}"
export PYTHONPATH="$CARTESIAN_REPO_ROOT/src:$CARTESIAN_REPO_ROOT/packages/openpi-client/src"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OPENPI_DATA_HOME="$CARTESIAN_REPO_ROOT/.cache/openpi"
export HF_LEROBOT_HOME="$CARTESIAN_REPO_ROOT/datasets"
export HF_HUB_OFFLINE=1
export HF_HOME="$CARTESIAN_REPO_ROOT/tmp/hf-home"
export HF_DATASETS_CACHE="$CARTESIAN_REPO_ROOT/tmp/hf-datasets"
export XDG_CACHE_HOME="$CARTESIAN_REPO_ROOT/tmp/cache"
export JAX_COMPILATION_CACHE_DIR="$CARTESIAN_REPO_ROOT/tmp/jax-cache"
export MPLCONFIGDIR="$CARTESIAN_REPO_ROOT/tmp/matplotlib"
export TMPDIR="$CARTESIAN_REPO_ROOT/tmp/runtime"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"
mkdir -p "$TMPDIR" "$HF_HOME" "$HF_DATASETS_CACHE" "$JAX_COMPILATION_CACHE_DIR" "$MPLCONFIGDIR"

CARTESIAN_CONFIG=pi05_fr3_insert_cartesian_flange_server
CARTESIAN_BASE_PARAMS="$CARTESIAN_REPO_ROOT/models/pi05_base/params"
EXP_NAME="${EXP_NAME:-insert_cartesian_flange_pi05_base_batch8_20k_v1}"

"$PI05_PYTHON" - "$CARTESIAN_BASE_PARAMS" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

params = Path(sys.argv[1])
provenance = json.loads((params.parent / "base_provenance.json").read_text())
if provenance.get("model_id") != "pi05_base" or not provenance.get("all_objects_checksum_verified"):
    raise SystemExit("Expected checksum-verified original official pi05_base")
if hashlib.sha256((params / "_METADATA").read_bytes()).hexdigest() != provenance["params_metadata_sha256"]:
    raise SystemExit("Base metadata checksum differs from provenance")
dataset = Path("datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange")
report = json.loads((dataset / "conversion_report.json").read_text())
if report.get("action_space") != "absolute_cartesian_pose" or report.get("target_frame") != "fr3_link8":
    raise SystemExit("Expected Cartesian flange dataset")
if (report["episodes"], report["frames"], report["fps"]) != (123, 43210, 15):
    raise SystemExit("Unexpected Cartesian dataset")
print("Verified original pi05_base and the 123-episode Cartesian flange dataset")
PY

args=(
  -u scripts/train.py "$CARTESIAN_CONFIG"
  --exp-name "$EXP_NAME"
  --weight-loader.params-path "$CARTESIAN_BASE_PARAMS"
  --num-train-steps "${STEPS:-20000}"
  --batch-size "${BATCH_SIZE:-8}"
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-1}"
  --fsdp-devices 1
  --num-workers "${NUM_WORKERS:-2}"
  --save-interval "${SAVE_INTERVAL:-1000}"
  --keep-period 10000
  --checkpoint-max-to-keep 2
  --log-interval "${LOG_INTERVAL:-10}"
)
if [[ "${RESUME:-0}" == "1" ]]; then
  args+=(--resume)
fi
printf 'Cartesian flange training: GPU=%s batch=%s accumulation=%s updates=%s experiment=%s\n' \
  "$CUDA_VISIBLE_DEVICES" "${BATCH_SIZE:-8}" "${GRADIENT_ACCUMULATION_STEPS:-1}" "${STEPS:-20000}" "$EXP_NAME"
printf 'Targets: base-to-flange xyz(m), quaternion xyzw, gripper closed fraction; H=50 at 15 Hz.\n'
printf 'VLM language LoRA, trainable image encoder and full action expert; initializer=official pi05_base.\n'
printf 'Command:'
printf ' %q' "$PI05_PYTHON" "${args[@]}" "$@"
printf '\n'
exec "$PI05_PYTHON" "${args[@]}" "$@"
