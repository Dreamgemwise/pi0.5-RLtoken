#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh
source ./local_deploy/deploy_logging.sh
deploy_log_wrap terminal3_position_policy "$0" "$@"

POSITION_POLICY_PORT="${POSITION_POLICY_PORT:-8012}"
/home/mscape/miniforge3/envs/openpi-dev/bin/python ./local_deploy/check_policy_port.py \
  --port "$POSITION_POLICY_PORT"

POSITION_CONFIG="${POSITION_CONFIG:-pi05_fr3_insert_joint_position_rtc}"
POSITION_EXPERIMENT="${POSITION_EXPERIMENT:-insert_joint_position_pi05_base_server_20k_v1}"
POSITION_TRAIN_CONFIG="${POSITION_TRAIN_CONFIG:-pi05_fr3_insert_joint_position_server}"
POSITION_CHECKPOINT_ROOT="$LOCAL_REPO_ROOT/checkpoints/$POSITION_TRAIN_CONFIG/$POSITION_EXPERIMENT"
POSITION_POLICY_DIR="${POSITION_POLICY_DIR:-}"
POSITION_ASSET_ID="fr3_insert_red_block_into_green_block_clean_123eps_joint_position"
if [[ -z "$POSITION_POLICY_DIR" ]]; then
  POSITION_POLICY_DIR="$(/home/mscape/miniforge3/envs/openpi-dev/bin/python - "$POSITION_CHECKPOINT_ROOT" "$POSITION_ASSET_ID" <<'PY'
from pathlib import Path
import json
import sys
root, asset = Path(sys.argv[1]), sys.argv[2]
steps = [p for p in root.glob("*") if p.is_dir() and p.name.isdigit()
         and (p / "params").is_dir() and (p / "assets" / asset / "norm_stats.json").is_file()
         and (p / "assets/conversion_policy_metadata.json").is_file()
         and json.loads((p / "assets/conversion_policy_metadata.json").read_text()).get("initialization_model") == "pi05_base"]
if not steps:
    raise SystemExit(f"No completed position checkpoint in {root}; train the position policy first.")
print(max(steps, key=lambda p: int(p.name)))
PY
)"
fi
if [[ ! -d "$POSITION_POLICY_DIR/params" ||
      ! -f "$POSITION_POLICY_DIR/assets/$POSITION_ASSET_ID/norm_stats.json" ||
      ! -f "$POSITION_POLICY_DIR/assets/conversion_policy_metadata.json" ]]; then
  printf 'Position params or position normalization assets missing: %s\n' "$POSITION_POLICY_DIR" >&2
  exit 1
fi
/home/mscape/miniforge3/envs/openpi-dev/bin/python - "$POSITION_POLICY_DIR" <<'PY'
import json
from pathlib import Path
import sys

marker = Path(sys.argv[1]) / "assets/conversion_policy_metadata.json"
if json.loads(marker.read_text()).get("initialization_model") != "pi05_base":
    raise SystemExit("Expected a position checkpoint trained from original pi05_base, not the previous task-weight initializer.")
PY
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.80}"
args=(
  python scripts/serve_policy.py
  --port "$POSITION_POLICY_PORT"
  --diagnostic-log "$DEPLOY_COMPONENT_LOG_DIR/position_policy.jsonl"
  --rtc.num-steps 10
  --rtc.execute-horizon "${RTC_EXECUTE_HORIZON:-15}"
  --rtc.max-guidance-weight "${RTC_GUIDANCE:-0.3}"
  --rtc.action-dims 8
  policy:checkpoint
  --policy.config "$POSITION_CONFIG"
  --policy.dir "$POSITION_POLICY_DIR"
)
deploy_log_command conda run --no-capture-output -n openpi-dev "${args[@]}"
exec conda run --no-capture-output -n openpi-dev "${args[@]}"
