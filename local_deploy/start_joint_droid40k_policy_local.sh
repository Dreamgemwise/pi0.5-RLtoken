#!/usr/bin/env bash
# Ordinary DROID joint H15 policy; use the H15/H50 position client with --no-rtc.
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh
source ./local_deploy/deploy_logging.sh
deploy_log_wrap terminal3_joint_droid40k_policy "$0" "$@"

CHECK_ASSETS_ONLY=0
if [[ "$#" == 1 && "$1" == --check-assets-only ]]; then
  CHECK_ASSETS_ONLY=1
elif [[ "$#" != 0 ]]; then
  printf 'Usage: %s [--check-assets-only]\n' "$0" >&2
  exit 2
fi

JOINT_DROID_CONFIG=pi05_fr3_insert_joint_position_droid_vision_full_action_full_language_lora_40k
JOINT_DROID_EXPERIMENT=insert_joint_position_pi05_droid_vision_full_action_full_language_lora_40k_v1
JOINT_DROID_POLICY_DIR="${JOINT_DROID_POLICY_DIR:-$LOCAL_REPO_ROOT/checkpoints/$JOINT_DROID_CONFIG/$JOINT_DROID_EXPERIMENT/39999}"
JOINT_DROID_DATASET_DIR="${JOINT_DROID_DATASET_DIR:-$LOCAL_REPO_ROOT/datasets/fr3_insert_red_block_into_green_block_clean_123eps_joint_position}"
POSITION_POLICY_PORT="${POSITION_POLICY_PORT:-8012}"

# Only stdlib is imported; --check-assets-only never probes a port or loads JAX.
/home/mscape/miniforge3/envs/openpi-dev/bin/python - \
  "$JOINT_DROID_POLICY_DIR" "$LOCAL_REPO_ROOT" "$JOINT_DROID_DATASET_DIR" "$JOINT_DROID_CONFIG" <<'PY'
from pathlib import Path
import hashlib
import json
import math
import sys

checkpoint, repo, dataset = map(Path, sys.argv[1:4])
config_name = sys.argv[4]
asset = "fr3_insert_red_block_into_green_block_clean_123eps_joint_position"
expected = {
    "action_space": "joint_position", "policy_dt": 1/15, "action_dt": 1/15,
    "action_horizon": 15, "action_dim": 8, "wire_action_dim": 8, "model_action_dim": 32,
    "joint7_input_offset_rad": 0.7853981852531433, "joint7_output_offset_rad": 0.0,
    "gripper_convention": "closed_fraction", "rtc_enabled": False,
    "joint_action_units": "raw_hardware_radians", "initialization_model": "pi05_droid",
    "training_recipe": "joint_droid_vision_full_action_full_language_lora_40k",
    "training_image_encoder_full": True, "training_action_expert_full": True,
    "training_language_backbone_frozen": True, "image_lora_rank": 0,
    "language_lora_rank": 16, "optimizer_updates": 40000,
}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def matches(actual, value):
    if isinstance(value, float):
        return type(actual) in (int, float) and math.isclose(actual, value, rel_tol=0, abs_tol=1e-8)
    return type(actual) is type(value) and actual == value

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

try:
    for relative in ["params/manifest.ocdbt", "params/_METADATA", "_CHECKPOINT_METADATA"]:
        p = checkpoint / relative
        require(p.is_file() and p.stat().st_size > 0, f"Missing completed joint DROID checkpoint file: {p}")
    require(json.loads((checkpoint / "_CHECKPOINT_METADATA").read_text()).get("commit_timestamp_nsecs"),
            "Joint DROID checkpoint is not committed")
    metadata = json.loads((checkpoint / "assets/conversion_policy_metadata.json").read_text())
    for key, value in expected.items():
        require(matches(metadata.get(key), value), f"Joint DROID metadata mismatch {key}")
    configured = repo / "assets/pi05_fr3_joint_droid_h15" / asset
    configured_path = configured / "norm_stats.json"
    saved_path = checkpoint / "assets" / asset / "norm_stats.json"
    stats, saved = [json.loads(p.read_text()) for p in [configured_path, saved_path]]
    require(stats == saved, "Joint DROID checkpoint normalization differs from dedicated H15 assets")
    require(set(stats.get("norm_stats", {})) == {"state", "actions"}, "Expected joint state/action normalization")
    for feature in stats["norm_stats"].values():
        for field in ["mean", "std", "q01", "q99"]:
            values = feature.get(field)
            require(isinstance(values, list) and len(values) == 8
                    and all(type(x) in (int, float) and math.isfinite(x) for x in values),
                    f"Invalid eight-dimensional joint normalization: {field}")
    provenance = json.loads((configured / "norm_stats_provenance.json").read_text())
    for key, value in {
        "config_name": config_name, "action_space": "joint_position",
        "joint7_input_offset_rad": expected["joint7_input_offset_rad"], "joint7_output_offset_rad": 0.0,
        "action_horizon": 15, "fps": 15.0, "episodes": 123, "state_vectors": 43210,
        "action_vectors_including_horizon_padding": 648150, "stat_dimensions": 8,
        "model_action_dimensions_after_padding": 32,
        "action_units": ["rad"] * 7 + ["closed_fraction"],
    }.items():
        require(matches(provenance.get(key), value), f"Joint DROID normalization provenance mismatch: {key}")
    require(provenance.get("norm_stats_sha256") == digest(configured_path), "H15 normalization checksum differs")
    require(digest(saved_path) == digest(configured_path), "Saved H15 normalization checksum differs")
    require(provenance.get("source_info_sha256") == digest(dataset / "meta/info.json"),
            "Joint dataset metadata differs from normalization source")
    conversion = json.loads((dataset / "conversion_report.json").read_text())
    for key, value in {"action_space": "absolute_joint_position",
                       "joint_coordinate_convention": "raw_hardware_joints_rad",
                       "joint7_output_offset_rad": 0.0}.items():
        require(matches(conversion.get(key), value), f"Joint dataset conversion mismatch: {key}")
except (OSError, ValueError, TypeError, KeyError) as error:
    raise SystemExit(f"Joint DROID preflight failed before model loading: {error}") from error
print("Joint DROID assets verified: H15/15Hz; raw hardware joint angles+gripper; RTC disabled", flush=True)
print(f"Joint DROID model config verified: {config_name}", flush=True)
PY

if [[ "$CHECK_ASSETS_ONLY" == 1 ]]; then
  printf 'Joint DROID preflight completed; no model, GPU, port or robot initialized.\n'
  exit 0
fi

/home/mscape/miniforge3/envs/openpi-dev/bin/python ./local_deploy/check_policy_port.py \
  --port "$POSITION_POLICY_PORT"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.80}"
args=(
  python scripts/serve_policy.py
  --port "$POSITION_POLICY_PORT"
  --diagnostic-log "$DEPLOY_COMPONENT_LOG_DIR/position_policy.jsonl"
  policy:checkpoint
  --policy.config "$JOINT_DROID_CONFIG"
  --policy.dir "$JOINT_DROID_POLICY_DIR"
)
deploy_log_command conda run --no-capture-output -n openpi-dev "${args[@]}"
exec conda run --no-capture-output -n openpi-dev "${args[@]}"
