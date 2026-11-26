#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh
source ./local_deploy/deploy_logging.sh
deploy_log_wrap terminal1_lift_5cm "$0" "$@"

args=(
  "${FR3_BUILD_DIR:-./examples/fr3_realtime_libfranka/build-local}/lift_5cm"
  --robot-ip "${ROBOT_FCI_IP:-172.16.0.2}"
  --time-to-go "${TIME_TO_GO:-8.0}"
  --diagnostic-log "$DEPLOY_COMPONENT_LOG_DIR/lift.csv"
)
deploy_log_command conda run --no-capture-output -n fr3-realtime-libfranka "${args[@]}" "$@"
exec conda run --no-capture-output -n fr3-realtime-libfranka "${args[@]}" "$@"
