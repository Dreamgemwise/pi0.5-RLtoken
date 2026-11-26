#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh
source ./local_deploy/deploy_logging.sh
deploy_log_wrap terminal2_robot "$0" "$@"

ROBOT_FCI_IP="${ROBOT_FCI_IP:-172.16.0.2}"
BIND="${BIND:-0.0.0.0}"
DYNAMICS_FACTOR="${DYNAMICS_FACTOR:-0.05}"
EMA_ALPHA="${EMA_ALPHA:-0.35}"
FR3_BUILD_DIR="${FR3_BUILD_DIR:-./examples/fr3_realtime_libfranka/build-local}"

args=(
  "${FR3_BUILD_DIR}/robot_server"
  --robot-ip "${ROBOT_FCI_IP}"
  --bind "${BIND}"
  --dynamics-factor "${DYNAMICS_FACTOR}"
  --ema-alpha "${EMA_ALPHA}"
  --diagnostic-log "$DEPLOY_COMPONENT_LOG_DIR/robot_state.csv"
)

if [[ "${NO_GRIPPER:-0}" == "1" ]]; then
  args+=(--no-gripper)
fi

deploy_log_command conda run --no-capture-output -n fr3-realtime-libfranka "${args[@]}"
exec conda run --no-capture-output -n fr3-realtime-libfranka "${args[@]}"
