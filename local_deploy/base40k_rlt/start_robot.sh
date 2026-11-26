#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
base40k_fixed_identity_args "$@"
base40k_log_wrap terminal2_base40k_rlt_robot "$0" "$@"
binary="$BASE40K_RLT_ROOT/examples/fr3_realtime_libfranka/build-rlt-base40k/cartesian_rlt_robot_server"
args=(--robot-ip "${ROBOT_FCI_IP:-172.16.0.2}" --bind 0.0.0.0 --state-port 5575 --action-port 5576
  --max-translation-velocity "${CARTESIAN_MAX_TRANSLATION_VELOCITY:-0.05}"
  --max-translation-acceleration "${CARTESIAN_MAX_TRANSLATION_ACCELERATION:-0.15}"
  --max-translation-jerk "${CARTESIAN_MAX_TRANSLATION_JERK:-1.0}"
  --max-rotation-velocity "${CARTESIAN_MAX_ROTATION_VELOCITY:-0.3}"
  --max-rotation-acceleration "${CARTESIAN_MAX_ROTATION_ACCELERATION:-0.8}"
  --max-rotation-jerk "${CARTESIAN_MAX_ROTATION_JERK:-4.0}"
  --lookahead-sec 0.08 --gripper-state-timeout 0.25
  --diagnostic-log "$DEPLOY_COMPONENT_LOG_DIR/robot_state.csv")
inspect=0
for arg in "$@"; do case "$arg" in --help|-h|--check-config) inspect=1 ;; esac; done
if [[ "$inspect" == 1 ]]; then
  exec "$binary" "${args[@]}" "$@"
fi
case "${ROBOT_FCI_IP:-172.16.0.2}" in *[!0-9.]*|'') echo 'ROBOT_FCI_IP must be an IPv4 address.' >&2; exit 2 ;; esac
lock_ip="${ROBOT_FCI_IP:-172.16.0.2}"
lock_ip="${lock_ip//./_}"
exec 9>"/tmp/fr3_fci_${lock_ip}.lock"
flock -n 9 || { echo 'Another Base40k deployment owns the robot; stop its terminal2 first.' >&2; exit 2; }
"$BASE40K_RLT_PYTHON" - <<'INNER'
from local_deploy.check_policy_port import check_bindable
for port in (5555,5556,5565,5566,5575,5576):
    check_bindable('0.0.0.0',port)
INNER
base40k_command "$binary" "${args[@]}" "$@"
exec "$binary" "${args[@]}" "$@"
