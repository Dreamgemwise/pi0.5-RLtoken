#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/rlt_env.sh
source ./local_deploy/deploy_logging.sh
deploy_log_wrap terminal2_rlt_robot "$0" "$@"
args=(./examples/fr3_realtime_libfranka/build-rlt/cartesian_rlt_robot_server
  --robot-ip "${ROBOT_FCI_IP:-172.16.0.2}" --bind "${BIND:-0.0.0.0}"
  --max-translation-velocity "${CARTESIAN_MAX_TRANSLATION_VELOCITY:-0.05}"
  --max-translation-acceleration "${CARTESIAN_MAX_TRANSLATION_ACCELERATION:-0.15}"
  --max-translation-jerk "${CARTESIAN_MAX_TRANSLATION_JERK:-1.0}"
  --max-rotation-velocity "${CARTESIAN_MAX_ROTATION_VELOCITY:-0.3}"
  --max-rotation-acceleration "${CARTESIAN_MAX_ROTATION_ACCELERATION:-0.8}"
  --max-rotation-jerk "${CARTESIAN_MAX_ROTATION_JERK:-4.0}"
  --lookahead-sec .08 --gripper-state-timeout .25
  --diagnostic-log "$DEPLOY_COMPONENT_LOG_DIR/robot_state.csv")
inspect_only=0
for option in "$@"; do
  case "$option" in --check-config|--help|-h) inspect_only=1 ;; esac
done
if [[ "$inspect_only" == 0 ]]; then
  "$RLT_PYTHON" -c 'from local_deploy.check_policy_port import check_bindable; [check_bindable("0.0.0.0",p) for p in (5555,5556)]'
fi
deploy_log_command conda run --no-capture-output -n fr3-realtime-libfranka "${args[@]}" "$@"
exec conda run --no-capture-output -n fr3-realtime-libfranka "${args[@]}" "$@"
