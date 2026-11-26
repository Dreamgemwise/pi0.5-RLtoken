#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh
source ./local_deploy/deploy_logging.sh
deploy_log_wrap terminal1_insert "$0" "$@"

preview=0
if [[ "${1:-}" == "--preview" && "$#" == 1 ]]; then
  preview=1
elif [[ "$#" != 0 ]]; then
  printf 'Usage: %s [--preview]\n' "$0" >&2
  exit 2
fi

INSERT_DATASET_DIR="${INSERT_DATASET_DIR:-/media/mscape/83544E44A9DC06C6/red book/fr3_insert_red_block_into_green_block_clean_123eps}"
FR3_BUILD_DIR="${FR3_BUILD_DIR:-./examples/fr3_realtime_libfranka/build-local}"
ROBOT_FCI_IP="${ROBOT_FCI_IP:-172.16.0.2}"
TIME_TO_GO="${TIME_TO_GO:-12.0}"

# Recompute from the insert dataset on every run; missing data is an error.
deploy_log_command conda run --no-capture-output -n openpi-dev \
  python local_deploy/insert_start_pose.py --dataset "$INSERT_DATASET_DIR"
conda run --no-capture-output -n openpi-dev \
  python local_deploy/insert_start_pose.py --dataset "$INSERT_DATASET_DIR"

args=(
  "$FR3_BUILD_DIR/go_home"
  --robot-ip "$ROBOT_FCI_IP"
  --time-to-go "$TIME_TO_GO"
  --target-joints-file ./local_deploy/insert_start/insert_start_joints.txt
  --diagnostic-log "$DEPLOY_COMPONENT_LOG_DIR/home.csv"
)
if [[ "${NO_GRIPPER:-0}" == 1 || "${RESET_OPEN_GRIPPER:-1}" == 0 ]]; then
  args+=(--no-gripper)
fi
if [[ "$preview" == 1 ]]; then
  args+=(--dry-run)
fi

deploy_log_command conda run --no-capture-output -n fr3-realtime-libfranka "${args[@]}"
exec conda run --no-capture-output -n fr3-realtime-libfranka "${args[@]}"
