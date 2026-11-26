#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh

export HF_LEROBOT_HOME="$LOCAL_REPO_ROOT/datasets"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_HOME="$LOCAL_REPO_ROOT/tmp/hf-home"
export HF_DATASETS_CACHE="$LOCAL_REPO_ROOT/tmp/hf-datasets"
export XDG_CACHE_HOME="$LOCAL_REPO_ROOT/tmp"
export JAX_COMPILATION_CACHE_DIR="$LOCAL_REPO_ROOT/tmp/jax-cache-position"
export MPLCONFIGDIR="$LOCAL_REPO_ROOT/tmp/matplotlib"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"

POSITION_CONFIG="pi05_fr3_insert_joint_position"
POSITION_DATASET_ID="fr3_insert_red_block_into_green_block_clean_123eps_joint_position"
POSITION_BASE_PARAMS="${POSITION_BASE_PARAMS:-$LOCAL_REPO_ROOT/models/pi05_base/params}"
EXP_NAME="${EXP_NAME:-insert_joint_position_pi05_base_v1}"
STEPS="${STEPS:-30000}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-16}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1000}"
NUM_WORKERS="${NUM_WORKERS:-0}"

if [[ ! -d "$POSITION_BASE_PARAMS" ]]; then
  printf 'Original pi05_base params are missing: %s\n' "$POSITION_BASE_PARAMS" >&2
  printf 'No DROID or task-finetuned fallback will be used.\n' >&2
  exit 1
fi
/home/mscape/miniforge3/envs/openpi-dev/bin/python - "$POSITION_BASE_PARAMS" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

params = Path(sys.argv[1]).resolve(strict=True)
marker = params.parent / "base_provenance.json"
if not marker.is_file():
    raise SystemExit(f"Original base provenance is missing: {marker}")
provenance = json.loads(marker.read_text())
source = str(provenance.get("source_uri", "")).rstrip("/")
official_sources = {
    "gs://openpi-assets/checkpoints/pi05_base",
    "https://storage.googleapis.com/openpi-assets/checkpoints/pi05_base",
}
official_hf = source.lower() == "https://huggingface.co/physical-intelligence/pi05_base"
if provenance.get("model_id") != "pi05_base" or (source not in official_sources and not official_hf):
    raise SystemExit(f"Initializer is not recorded as the original official pi05_base: {marker}")
metadata = params / "_METADATA"
if not metadata.is_file() or not (params / "manifest.ocdbt").is_file():
    raise SystemExit(f"Original base params are incomplete: {params}")
if hashlib.sha256(metadata.read_bytes()).hexdigest() != provenance.get("params_metadata_sha256"):
    raise SystemExit("Original base metadata checksum does not match its provenance")
print(f"Original model verified: pi05_base ({source})")
PY
if [[ "${RESUME:-0}" == "1" ]]; then
  /home/mscape/miniforge3/envs/openpi-dev/bin/python - \
    "$LOCAL_REPO_ROOT/checkpoints/$POSITION_CONFIG/$EXP_NAME" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
completed = sorted(
    (p for p in root.glob("*") if p.is_dir() and p.name.isdigit()),
    key=lambda p: int(p.name),
)
if not completed:
    raise SystemExit("No completed original-base position checkpoint to resume; use a new EXP_NAME for a fresh run.")
marker = completed[-1] / "assets/conversion_policy_metadata.json"
if not marker.is_file() or json.loads(marker.read_text()).get("initialization_model") != "pi05_base":
    raise SystemExit("Refusing to resume a position run initialized from old DROID/task weights.")
PY
fi
if [[ ! -f "datasets/$POSITION_DATASET_ID/conversion_report.json" ]]; then
  printf 'Position dataset missing; run local_deploy/convert_dataset_to_joint_positions.py first.\n' >&2
  exit 1
fi
if [[ ! -f "assets/$POSITION_CONFIG/$POSITION_DATASET_ID/norm_stats.json" || "${RECOMPUTE_STATS:-0}" == "1" ]]; then
  conda run --no-capture-output -n openpi-dev python local_deploy/compute_position_norm_stats.py
fi

args=(
  python scripts/train.py "$POSITION_CONFIG"
  --exp-name "$EXP_NAME"
  --weight-loader.params-path "$POSITION_BASE_PARAMS"
  --num-train-steps "$STEPS"
  --batch-size "$BATCH_SIZE"
  --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS"
  --num-workers "$NUM_WORKERS"
  --save-interval "$SAVE_INTERVAL"
  --keep-period "${KEEP_PERIOD:-15000}"
  --checkpoint-max-to-keep "${CHECKPOINT_MAX_TO_KEEP:-2}"
  --log-interval "${LOG_INTERVAL:-10}"
)
if [[ "${RESUME:-0}" == "1" ]]; then
  args+=(--resume)
fi
# Never overwrite an earlier checkpoint directory by default.
printf 'Position policy: config=%s experiment=%s steps=%s microbatch=%s accumulation=%s\n' \
  "$POSITION_CONFIG" "$EXP_NAME" "$STEPS" "$BATCH_SIZE" "$GRADIENT_ACCUMULATION_STEPS"
printf 'Action targets: raw hardware joint radians + gripper closed fraction; horizon=50 at 15 Hz.\n'
printf 'Memory adaptation to tea_mem: frozen image encoder on the 24 GB GPU; VLM LoRA and full action expert remain trainable.\n'
printf 'Initialization: %s\n' "$POSITION_BASE_PARAMS"
printf 'Initialization contract: original official pi05_base; task/DROID fallback disabled.\n'
printf 'Training command:'
printf ' %q' conda run --no-capture-output -n openpi-dev "${args[@]}" "$@"
printf '\n'
exec conda run --no-capture-output -n openpi-dev "${args[@]}" "$@"
