#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh
source ./local_deploy/deploy_logging.sh
deploy_log_wrap terminal2_position_robot "$0" "$@"

ROBOT_FCI_IP="${ROBOT_FCI_IP:-172.16.0.2}"
BIND="${BIND:-0.0.0.0}"
FR3_BUILD_DIR="${FR3_BUILD_DIR:-./examples/fr3_realtime_libfranka/build-local}"
# Position a/j may be reduced separately; velocity still follows this factor.
DYNAMICS_FACTOR="${DYNAMICS_FACTOR:-0.2}"
CONTROLLER_MODE="${CONTROLLER_MODE:-joint}"
POSITION_QUEUE_MODE="${POSITION_QUEUE_MODE:-rtc_suffix}"
POSITION_REFERENCE_MODE="${POSITION_REFERENCE_MODE:-otg}"
case "$POSITION_QUEUE_MODE" in
  rtc_suffix)
    if [[ "$CONTROLLER_MODE" != "joint" || "$POSITION_REFERENCE_MODE" != "otg" ]]; then
      printf 'rtc_suffix requires CONTROLLER_MODE=joint and POSITION_REFERENCE_MODE=otg.\n' >&2
      exit 2
    fi
    ;;
  blend) ;;
  *) printf 'Unknown POSITION_QUEUE_MODE: %s (expected rtc_suffix or blend).\n' "$POSITION_QUEUE_MODE" >&2; exit 2 ;;
esac

args=(
  "${FR3_BUILD_DIR}/robot_server"
  --robot-ip "${ROBOT_FCI_IP}"
  --bind "${BIND}"
  --action-space joint_position
  --controller-mode "${CONTROLLER_MODE}"
  --gripper-state-timeout "${GRIPPER_STATE_TIMEOUT:-0.25}"
  --dynamics-factor "${DYNAMICS_FACTOR}"
  --position-acceleration-factor "${POSITION_ACCELERATION_FACTOR:-${DYNAMICS_FACTOR}}"
  --position-jerk-factor "${POSITION_JERK_FACTOR:-${DYNAMICS_FACTOR}}"
  --position-reference-mode "${POSITION_REFERENCE_MODE}"
  --position-queue-mode "${POSITION_QUEUE_MODE}"
  --position-lookahead-sec "${POSITION_LOOKAHEAD_SEC:-0.08}"
  --ema-alpha 1.0
  --position-overlap-steps "${POSITION_OVERLAP_STEPS:-0}"
  --position-min-overlap-steps "${POSITION_MIN_OVERLAP_STEPS:-4}"
  --diagnostic-log "$DEPLOY_COMPONENT_LOG_DIR/robot_state.csv"
)
if [[ "${NO_GRIPPER:-0}" == "1" ]]; then
  args+=(--no-gripper)
fi
deploy_log_command conda run --no-capture-output -n fr3-realtime-libfranka "${args[@]}" "$@"
exec conda run --no-capture-output -n fr3-realtime-libfranka "${args[@]}" "$@"
