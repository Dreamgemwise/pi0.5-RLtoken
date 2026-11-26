#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh
source ./local_deploy/deploy_logging.sh
deploy_log_wrap terminal4_inference "$0" "$@"

ROBOT_HOST="${ROBOT_HOST:-127.0.0.1}"
POLICY_HOST="${POLICY_HOST:-127.0.0.1}"
POLICY_PORT="${POLICY_PORT:-8011}"
PROMPT="${PROMPT:-Insert the red block into the green block}"
FRONT_CAMERA="${FRONT_CAMERA:-/dev/video0}"
WRIST_CAMERA="${WRIST_CAMERA:-/dev/video2}"
CAMERA_MODE="${CAMERA_MODE:-HD720}"
CAMERA_EYE="${CAMERA_EYE:-LEFT}"
CAMERA_FOURCC="${CAMERA_FOURCC:-YUYV}"
REQUEST_HZ="${REQUEST_HZ:-3.0}"
FRONT_TRANSFORM="${FRONT_TRANSFORM:-none}"
WRIST_TRANSFORM="${WRIST_TRANSFORM:-none}"

args=(
  python examples/fr3_realtime/inference_client.py
  --robot-ip "${ROBOT_HOST}"
  --policy-host "${POLICY_HOST}"
  --policy-port "${POLICY_PORT}"
  --prompt "${PROMPT}"
  --front-camera "${FRONT_CAMERA}"
  --wrist-camera "${WRIST_CAMERA}"
  --camera-mode "${CAMERA_MODE}"
  --camera-eye "${CAMERA_EYE}"
  --camera-fourcc "${CAMERA_FOURCC}"
  --request-hz "${REQUEST_HZ}"
  --front-transform "${FRONT_TRANSFORM}"
  --wrist-transform "${WRIST_TRANSFORM}"
  --diagnostic-log "$DEPLOY_COMPONENT_LOG_DIR/inference.jsonl"
  --diagnostic-image-every "${DIAGNOSTIC_IMAGE_EVERY:-3}"
  --display
)

if [[ "${FLIP_FRONT:-0}" == "1" ]]; then
  args+=(--flip-front)
fi

if [[ "${SYNCHRONOUS:-0}" == "1" ]]; then
  args+=(
    --synchronous
    --sync-action-steps "${SYNC_ACTION_STEPS:-6}"
    --sync-timeout "${SYNC_TIMEOUT:-8.0}"
    --sync-state-timeout "${SYNC_STATE_TIMEOUT:-0.25}"
    --sync-completion "${SYNC_COMPLETION:-consumed}"
    --sync-max-tracking-error "${SYNC_MAX_TRACKING_ERROR:-0.03}"
    --sync-stability-tolerance "${SYNC_STABILITY_TOLERANCE:-0.0005}"
    --sync-position-tolerance "${SYNC_POSITION_TOLERANCE:-0.01}"
    --sync-velocity-tolerance "${SYNC_VELOCITY_TOLERANCE:-0.02}"
    --sync-settle-time "${SYNC_SETTLE_TIME:-0.10}"
  )
fi

if [[ "${FLIP_WRIST:-0}" == "1" ]]; then
  args+=(--flip-wrist)
fi

if [[ -n "${RECORD_DIR:-}" ]]; then
  args+=(--record-dir "${RECORD_DIR}")
fi

deploy_log_command conda run --no-capture-output -n openpi-dev "${args[@]}"
exec conda run --no-capture-output -n openpi-dev "${args[@]}"
