#!/usr/bin/env bash
set -euo pipefail

FULL_POSITION_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$FULL_POSITION_REPO_ROOT"
PI05_PYTHON="${PI05_PYTHON:-$HOME/miniforge3/envs/openpi-dev/bin/python}"
POSITION_CONFIG=pi05_fr3_insert_joint_position_full_server
POSITION_DATASET_ID=fr3_insert_red_block_into_green_block_clean_123eps_joint_position
POSITION_BASE_PARAMS="$FULL_POSITION_REPO_ROOT/models/pi05_base/params"
EXP_NAME="${EXP_NAME:-insert_joint_position_pi05_base_full_server_40k_v1}"
STEPS="${STEPS:-40000}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
FSDP_DEVICES="${FSDP_DEVICES:-1}"
if [[ "$FSDP_DEVICES" != 1 ]]; then
  printf 'This full-position launcher uses one GPU; FSDP_DEVICES must be 1.\n' >&2
  exit 2
fi
case "$EXP_NAME" in
  ''|.|..|*/*) printf 'EXP_NAME must be one nonempty directory name.\n' >&2; exit 2 ;;
esac

export PYTHONPATH="$FULL_POSITION_REPO_ROOT/src:$FULL_POSITION_REPO_ROOT/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OPENPI_DATA_HOME="$FULL_POSITION_REPO_ROOT/.cache/openpi"
export HF_LEROBOT_HOME="$FULL_POSITION_REPO_ROOT/datasets"
export HF_HUB_OFFLINE=1
export HF_HOME="$FULL_POSITION_REPO_ROOT/tmp/hf-home"
export HF_DATASETS_CACHE="$FULL_POSITION_REPO_ROOT/tmp/hf-datasets"
export XDG_CACHE_HOME="$FULL_POSITION_REPO_ROOT/tmp/cache"
export JAX_COMPILATION_CACHE_DIR="$FULL_POSITION_REPO_ROOT/tmp/jax-cache-full-position"
export MPLCONFIGDIR="$FULL_POSITION_REPO_ROOT/tmp/matplotlib"
export TMPDIR="$FULL_POSITION_REPO_ROOT/tmp/runtime"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ "$CUDA_VISIBLE_DEVICES" == *,* || -z "$CUDA_VISIBLE_DEVICES" ]]; then
  printf 'Select exactly one GPU index or UUID through CUDA_VISIBLE_DEVICES.\n' >&2
  exit 2
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"
mkdir -p "$TMPDIR" "$HF_HOME" "$HF_DATASETS_CACHE" "$JAX_COMPILATION_CACHE_DIR" "$MPLCONFIGDIR"

"$PI05_PYTHON" - "$POSITION_BASE_PARAMS" "$POSITION_DATASET_ID" "$BATCH_SIZE" "$GRADIENT_ACCUMULATION_STEPS" "$STEPS" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

params, dataset_id = Path(sys.argv[1]), sys.argv[2]
batch, accumulation, steps = map(int, sys.argv[3:])
if min(batch, accumulation, steps) < 1:
    raise SystemExit("Microbatch, gradient accumulation and steps must be positive integers")
provenance = json.loads((params.parent / "base_provenance.json").read_text())
if provenance.get("model_id") != "pi05_base" or provenance.get("source_uri") != "gs://openpi-assets/checkpoints/pi05_base":
    raise SystemExit("Expected the original official pi05_base initializer")
if not provenance.get("all_objects_checksum_verified") or not (params / "manifest.ocdbt").is_file():
    raise SystemExit("Original base is incomplete or has not passed its checksums")
if hashlib.sha256((params / "_METADATA").read_bytes()).hexdigest() != provenance["params_metadata_sha256"]:
    raise SystemExit("Original base metadata checksum mismatch")
dataset = Path("datasets") / dataset_id
info = json.loads((dataset / "meta/info.json").read_text())
if (info["total_episodes"], info["total_frames"], info["fps"]) != (123, 43210, 15):
    raise SystemExit("Expected the 123-episode, 43,210-frame, 15Hz joint-position dataset")
names = [f"joint_position_{i}" for i in range(7)] + ["gripper_position"]
if info.get("features", {}).get("action", {}).get("names") != names:
    raise SystemExit("Dataset actions must be seven absolute joint positions plus gripper position")
if not (dataset / "conversion_report.json").is_file() or len(list((dataset / "videos").rglob("*.mp4"))) != 246:
    raise SystemExit("Position conversion provenance or its 246 two-camera videos are missing")
stats = Path("assets/pi05_fr3_insert_joint_position") / dataset_id
expected = json.loads((stats / "norm_stats_provenance.json").read_text())["norm_stats_sha256"]
if hashlib.sha256((stats / "norm_stats.json").read_bytes()).hexdigest() != expected:
    raise SystemExit("Position normalization checksum mismatch")
print(json.dumps(dict(config="pi05_fr3_insert_joint_position_full_server", initializer="pi05_base",
    episodes=123, frames=43210, fps=15, action_space="absolute_joint_position",
    microbatch=batch, accumulation=accumulation, effective_batch=batch*accumulation,
    optimizer_steps=steps, full_finetune=True, robot_connected=False), sort_keys=True), flush=True)
PY

if [[ "${1:-}" == --check-inputs ]]; then
  if [[ "$#" != 1 ]]; then printf '%s\n' '--check-inputs does not accept training arguments.' >&2; exit 2; fi
  exit 0
fi
if [[ "$#" != 0 ]]; then
  printf 'Set training overrides through named environment variables; unsupported argument: %s\n' "$1" >&2
  exit 2
fi
args=(
  -u scripts/train.py "$POSITION_CONFIG"
  --exp-name "$EXP_NAME"
  --weight-loader.params-path "$POSITION_BASE_PARAMS"
  --num-train-steps "$STEPS"
  --batch-size "$BATCH_SIZE"
  --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS"
  --fsdp-devices 1
  --num-workers "${NUM_WORKERS:-4}"
  --save-interval "${SAVE_INTERVAL:-1000}"
  --keep-period 10000
  --checkpoint-max-to-keep 2
  --log-interval "${LOG_INTERVAL:-10}"
)
if [[ "${RESUME:-0}" == 1 ]]; then args+=(--resume); fi
printf 'Full position finetune: original pi05_base; image encoder, complete VLM and complete action expert.\n'
printf 'Command:'
printf ' %q' "$PI05_PYTHON" "${args[@]}"
printf '\n'
exec "$PI05_PYTHON" "${args[@]}"
