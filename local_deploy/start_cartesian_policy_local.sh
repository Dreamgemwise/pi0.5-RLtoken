#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh
source ./local_deploy/deploy_logging.sh
deploy_log_wrap terminal3_cartesian_policy "$0" "$@"

CHECK_ASSETS_ONLY=0
if [[ "$#" == "1" && "$1" == "--check-assets-only" ]]; then
  CHECK_ASSETS_ONLY=1
elif [[ "$#" != "0" ]]; then
  printf 'Usage: %s [--check-assets-only]\n' "$0" >&2
  exit 2
fi

CARTESIAN_POLICY_PORT="${CARTESIAN_POLICY_PORT:-8013}"
CARTESIAN_POLICY_CONFIG="${CARTESIAN_POLICY_CONFIG:-pi05_fr3_insert_cartesian_flange_server}"
case "$CARTESIAN_POLICY_CONFIG" in
  pi05_fr3_insert_cartesian_flange_server)
    CARTESIAN_DEFAULT_CHECKPOINT="$LOCAL_REPO_ROOT/checkpoints/pi05_fr3_insert_cartesian_flange_server/insert_cartesian_flange_pi05_base_batch8_20k_v1/19999"
    ;;
  pi05_fr3_insert_cartesian_flange_vlm_lora_action_full_40k)
    CARTESIAN_DEFAULT_CHECKPOINT="$LOCAL_REPO_ROOT/checkpoints/pi05_fr3_insert_cartesian_flange_vlm_lora_action_full_40k/insert_cartesian_flange_pi05_base_vlm_lora_action_full_40k_v1/39999"
    ;;
  pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k)
    CARTESIAN_DEFAULT_CHECKPOINT="$LOCAL_REPO_ROOT/checkpoints/pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k/insert_cartesian_flange_pi05_base_vision_full_action_full_language_lora_40k_v1/39999"
    ;;
  pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k)
    CARTESIAN_DEFAULT_CHECKPOINT="$LOCAL_REPO_ROOT/checkpoints/pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k/insert_cartesian_flange_pi05_droid_vision_full_action_full_language_lora_40k_v1/39999"
    ;;
  *)
    printf 'Unsupported Cartesian policy config: %s\n' "$CARTESIAN_POLICY_CONFIG" >&2
    exit 2
    ;;
esac
CARTESIAN_POLICY_DIR="${CARTESIAN_POLICY_DIR:-$CARTESIAN_DEFAULT_CHECKPOINT}"
CARTESIAN_DATASET_DIR="${CARTESIAN_DATASET_DIR:-$LOCAL_REPO_ROOT/datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange}"

# This stdlib-only preflight runs before GPU/model initialization. A joint
# checkpoint, wrong flange frame, or mismatched normalization must fail here.
/home/mscape/miniforge3/envs/openpi-dev/bin/python - \
  "$CARTESIAN_POLICY_DIR" "$LOCAL_REPO_ROOT" "$CARTESIAN_DATASET_DIR" "$CARTESIAN_POLICY_CONFIG" <<'PY'
from pathlib import Path
import hashlib
import json
import math
import sys

checkpoint, repo, dataset = map(Path, sys.argv[1:4])
config_name = sys.argv[4]
asset_id = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
expected = {
    "action_space": "absolute_cartesian_pose",
    "pose_kind": "nominal_model_base_to_flange_fk",
    "base_frame": "fr3_link0", "target_frame": "fr3_link8",
    "position_units": "m", "orientation": "quaternion_xyzw",
    "observation_state": "joint_position_plus_gripper",
    "dataset_observation_column": "observation.joint_state",
    "policy_dt": 1/15, "action_dt": 1/15,
    "action_horizon": 50, "action_dim": 8,
    "joint7_input_offset_rad": math.pi/4, "joint7_output_offset_rad": 0.,
    "gripper_convention": "closed_fraction", "rtc_enabled": False,
    "initialization_model": "pi05_base",
    "training_recipe": "cartesian_flange_vlm_lora_action_full_server",
    "training_image_encoder_frozen": False,
}
if config_name == "pi05_fr3_insert_cartesian_flange_vlm_lora_action_full_40k":
    expected.update({
        "training_recipe": "cartesian_flange_language_image_lora_action_full_40k",
        "training_image_backbone_frozen": True,
        "training_language_backbone_frozen": True,
        "training_action_expert_full": True,
        "image_lora_rank": 16,
        "image_lora_alpha": 16.0,
        "language_lora_rank": 16,
        "optimizer_updates": 40_000,
    })
elif config_name in {
    "pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k",
    "pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k",
}:
    expected.update({
        "training_recipe": "cartesian_flange_vision_full_action_full_language_lora_40k",
        "training_image_encoder_frozen": False,
        "training_image_backbone_frozen": False,
        "training_image_encoder_full": True,
        "training_language_backbone_frozen": True,
        "training_action_expert_full": True,
        "image_lora_rank": 0,
        "language_lora_rank": 16,
        "optimizer_updates": 40_000,
    })
is_droid = config_name == "pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k"
if is_droid:
    expected.update({
        "initialization_model": "pi05_droid",
        "action_horizon": 15,
        "wire_action_dim": 8,
        "model_action_dim": 32,
        "training_recipe": "cartesian_flange_droid_vision_full_action_full_language_lora_40k",
    })
try:
    for relative in ["params/manifest.ocdbt", "params/_METADATA", "_CHECKPOINT_METADATA"]:
        p = checkpoint / relative
        if not p.is_file() or p.stat().st_size == 0:
            raise ValueError(f"Missing completed Cartesian checkpoint file: {p}")
    commit = json.loads((checkpoint / "_CHECKPOINT_METADATA").read_text())
    if not commit.get("commit_timestamp_nsecs"):
        raise ValueError("Cartesian checkpoint is not committed")
    metadata = json.loads((checkpoint / "assets/conversion_policy_metadata.json").read_text())
    for key, value in expected.items():
        saved = metadata.get(key)
        if isinstance(value, float):
            valid = isinstance(saved, (float, int)) and not isinstance(saved, bool) and math.isclose(saved, value, rel_tol=0, abs_tol=1e-7)
        else:
            valid = type(saved) is type(value) and saved == value
        if not valid:
            raise ValueError(f"Cartesian metadata mismatch {key}: {saved!r}, expected {value!r}")
    assets_root = "assets/pi05_fr3_cartesian_droid_h15" if is_droid else "assets/pi05_fr3_insert_cartesian_flange"
    configured_dir = repo / assets_root / asset_id
    configured_path = configured_dir / "norm_stats.json"
    saved_path = checkpoint / "assets" / asset_id / "norm_stats.json"
    configured, saved = [json.loads(p.read_text()) for p in [configured_path, saved_path]]
    if configured != saved:
        raise ValueError("Cartesian checkpoint normalization differs from configured Cartesian assets")
    stats = configured.get("norm_stats", configured)
    if set(stats) != {"state", "actions"}:
        raise ValueError("Expected separate state/actions Cartesian normalization")
    for feature in stats.values():
        for field in ["mean", "std", "q01", "q99"]:
            values = feature.get(field)
            if not isinstance(values, list) or len(values) != 8 or not all(math.isfinite(v) for v in values):
                raise ValueError(f"Invalid 8-dimensional Cartesian normalization: {field}")
    provenance = json.loads((configured_dir / "norm_stats_provenance.json").read_text())
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    if provenance.get("norm_stats_sha256") != digest(configured_path):
        raise ValueError("Cartesian normalization checksum differs from its provenance")
    if provenance.get("source_info_sha256") != digest(dataset / "meta/info.json"):
        raise ValueError("Cartesian dataset metadata differs from the normalization source")
    for key, value in {"action_space": "absolute_cartesian_pose", "base_frame": "fr3_link0",
                       "target_frame": "fr3_link8", "dataset_observation_column": "observation.joint_state",
                       "action_horizon": expected["action_horizon"]}.items():
        if provenance.get(key) != value:
            raise ValueError(f"Cartesian normalization provenance mismatch {key}")
    if is_droid:
        for key, value in {"config_name": config_name, "stat_dimensions": 8,
                           "model_action_dimensions_after_padding": 32}.items():
            if type(provenance.get(key)) is not type(value) or provenance[key] != value:
                raise ValueError(f"Cartesian normalization provenance mismatch {key}")
        if provenance.get("conversion_report_sha256") != digest(dataset / "conversion_report.json"):
            raise ValueError("Cartesian dataset conversion report differs from the normalization source")
except (OSError, ValueError, TypeError, KeyError) as error:
    raise SystemExit(f"Cartesian policy preflight failed before model loading: {error}") from error
print(f"Cartesian assets verified: nominal fr3_link0->fr3_link8, quaternion xyzw, H{expected['action_horizon']}/15Hz, RTC disabled", flush=True)
print(f"Cartesian model config verified: {config_name}", flush=True)
PY

if [[ "$CHECK_ASSETS_ONLY" == "1" ]]; then
  printf 'Cartesian preflight completed; no model, GPU or robot initialized.\n'
  exit 0
fi

/home/mscape/miniforge3/envs/openpi-dev/bin/python ./local_deploy/check_policy_port.py \
  --port "$CARTESIAN_POLICY_PORT"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.80}"
args=(
  python scripts/serve_policy.py
  --port "$CARTESIAN_POLICY_PORT"
  --diagnostic-log "$DEPLOY_COMPONENT_LOG_DIR/cartesian_policy.jsonl"
  policy:checkpoint
  --policy.config "$CARTESIAN_POLICY_CONFIG"
  --policy.dir "$CARTESIAN_POLICY_DIR"
)
deploy_log_command conda run --no-capture-output -n openpi-dev "${args[@]}"
exec conda run --no-capture-output -n openpi-dev "${args[@]}"
