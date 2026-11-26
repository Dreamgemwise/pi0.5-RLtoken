#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh
source ./local_deploy/deploy_logging.sh
deploy_log_wrap terminal1_home "$0" "$@"

ROBOT_FCI_IP="${ROBOT_FCI_IP:-172.16.0.2}"
TIME_TO_GO="${TIME_TO_GO:-8.0}"
FR3_BUILD_DIR="${FR3_BUILD_DIR:-./examples/fr3_realtime_libfranka/build-local}"

args=(
  "${FR3_BUILD_DIR}/go_home"
  --robot-ip "${ROBOT_FCI_IP}"
  --time-to-go "${TIME_TO_GO}"
  --diagnostic-log "$DEPLOY_COMPONENT_LOG_DIR/home.csv"
)

if [[ "${NO_GRIPPER:-0}" == "1" ]]; then
  args+=(--no-gripper)
fi

deploy_log_command conda run --no-capture-output -n fr3-realtime-libfranka "${args[@]}"
exec conda run --no-capture-output -n fr3-realtime-libfranka "${args[@]}"
