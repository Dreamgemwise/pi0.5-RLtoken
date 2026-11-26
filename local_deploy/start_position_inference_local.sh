#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh
source ./local_deploy/deploy_logging.sh
deploy_log_wrap terminal4_position_inference "$0" "$@"
args=(
  python examples/fr3_realtime/inference_position_client.py
  --robot-ip "${ROBOT_HOST:-127.0.0.1}"
  --policy-host "${POLICY_HOST:-127.0.0.1}"
  --policy-port "${POSITION_POLICY_PORT:-8012}"
  --prompt "${PROMPT:-Insert the red block into the green block}"
  --front-camera "${FRONT_CAMERA:-/dev/video0}"
  --wrist-camera "${WRIST_CAMERA:-/dev/video2}"
  --camera-mode "${CAMERA_MODE:-HD720}"
  --camera-eye "${CAMERA_EYE:-LEFT}"
  --camera-fourcc "${CAMERA_FOURCC:-YUYV}"
  --front-transform "${FRONT_TRANSFORM:-none}"
  --wrist-transform "${WRIST_TRANSFORM:-none}"
  --request-hz "${REQUEST_HZ:-3.0}"
  --position-reference-mode "${POSITION_REFERENCE_MODE:-otg}"
  --position-queue-mode "${POSITION_QUEUE_MODE:-rtc_suffix}"
  --gripper-state-timeout "${GRIPPER_STATE_TIMEOUT:-0.25}"
  --ema-alpha "${POSITION_EMA_ALPHA:-0.35}"
  --ema-blend "${POSITION_EMA_BLEND:-0}"
  --action-scale "${POSITION_ACTION_SCALE:-1.0}"
  --boundary-blend-steps "${BOUNDARY_BLEND_STEPS:-0}"
  --rtc-execute-horizon "${RTC_EXECUTE_HORIZON:-15}"
  --rtc-guidance "${RTC_GUIDANCE:-0.3}"
  --diagnostic-log "$DEPLOY_COMPONENT_LOG_DIR/position_inference.jsonl"
  --diagnostic-image-every "${DIAGNOSTIC_IMAGE_EVERY:-3}"
)
if [[ "${NO_SEND:-0}" == "1" ]]; then args+=(--no-send); fi
if [[ "${DISPLAY_IMAGES:-1}" == "1" ]]; then args+=(--display); fi
deploy_log_command conda run --no-capture-output -n openpi-dev "${args[@]}" "$@"
exec conda run --no-capture-output -n openpi-dev "${args[@]}" "$@"
