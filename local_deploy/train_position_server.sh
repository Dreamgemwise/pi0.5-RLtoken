#!/usr/bin/env bash
set -euo pipefail

SERVER_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SERVER_REPO_ROOT"
PI05_PYTHON="${PI05_PYTHON:-$HOME/miniforge3/envs/openpi-dev/bin/python}"
export PYTHONPATH="$SERVER_REPO_ROOT/src:$SERVER_REPO_ROOT/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OPENPI_DATA_HOME="$SERVER_REPO_ROOT/.cache/openpi"
export HF_LEROBOT_HOME="$SERVER_REPO_ROOT/datasets"
export HF_HUB_OFFLINE=1
export HF_HOME="$SERVER_REPO_ROOT/tmp/hf-home"
export HF_DATASETS_CACHE="$SERVER_REPO_ROOT/tmp/hf-datasets"
export XDG_CACHE_HOME="$SERVER_REPO_ROOT/tmp/cache"
export JAX_COMPILATION_CACHE_DIR="$SERVER_REPO_ROOT/tmp/jax-cache-server"
export MPLCONFIGDIR="$SERVER_REPO_ROOT/tmp/matplotlib"
export TMPDIR="$SERVER_REPO_ROOT/tmp/runtime"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"
mkdir -p "$TMPDIR" "$HF_HOME" "$HF_DATASETS_CACHE" "$JAX_COMPILATION_CACHE_DIR" "$MPLCONFIGDIR"

POSITION_CONFIG=pi05_fr3_insert_joint_position_server
POSITION_DATASET_ID=fr3_insert_red_block_into_green_block_clean_123eps_joint_position
POSITION_BASE_PARAMS="$SERVER_REPO_ROOT/models/pi05_base/params"
EXP_NAME="${EXP_NAME:-insert_joint_position_pi05_base_server_20k_v1}"

"$PI05_PYTHON" - "$POSITION_BASE_PARAMS" "$POSITION_DATASET_ID" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

params = Path(sys.argv[1])
provenance = json.loads((params.parent / "base_provenance.json").read_text())
if provenance.get("model_id") != "pi05_base" or provenance.get("source_uri") != "gs://openpi-assets/checkpoints/pi05_base":
    raise SystemExit("Expected the original official pi05_base initializer")
if not provenance.get("all_objects_checksum_verified") or not (params / "manifest.ocdbt").is_file():
    raise SystemExit("Original base is incomplete or has not passed its checksums")
if hashlib.sha256((params / "_METADATA").read_bytes()).hexdigest() != provenance["params_metadata_sha256"]:
    raise SystemExit("Original base metadata checksum mismatch")
dataset = Path("datasets") / sys.argv[2]
info = json.loads((dataset / "meta/info.json").read_text())
if (info["total_episodes"], info["total_frames"], info["fps"]) != (123, 43210, 15):
    raise SystemExit("Unexpected position dataset")
if not (dataset / "conversion_report.json").is_file() or len(list((dataset / "videos").rglob("*.mp4"))) != 246:
    raise SystemExit("Position dataset or its two-camera videos are missing")
stats = Path("assets/pi05_fr3_insert_joint_position") / sys.argv[2]
expected = json.loads((stats / "norm_stats_provenance.json").read_text())["norm_stats_sha256"]
if hashlib.sha256((stats / "norm_stats.json").read_bytes()).hexdigest() != expected:
    raise SystemExit("Position normalization checksum mismatch")
print("Verified original pi05_base, 123 position episodes, 246 videos and position normalization")
PY

args=(
  -u scripts/train.py "$POSITION_CONFIG"
  --exp-name "$EXP_NAME"
  --weight-loader.params-path "$POSITION_BASE_PARAMS"
  --num-train-steps "${STEPS:-20000}"
  --batch-size "${BATCH_SIZE:-16}"
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-1}"
  --fsdp-devices "${FSDP_DEVICES:-1}"
  --num-workers "${NUM_WORKERS:-4}"
  --save-interval "${SAVE_INTERVAL:-1000}"
  --keep-period 10000
  --checkpoint-max-to-keep 2
  --log-interval "${LOG_INTERVAL:-10}"
)
if [[ "${RESUME:-0}" == "1" ]]; then
  args+=(--resume)
fi
printf 'Server position training: original pi05_base; trainable image encoder, VLM LoRA and full action expert.\n'
printf 'Command:'
printf ' %q' "$PI05_PYTHON" "${args[@]}" "$@"
printf '\n'
exec "$PI05_PYTHON" "${args[@]}" "$@"
