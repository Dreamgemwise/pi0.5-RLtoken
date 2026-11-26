#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh
source ./local_deploy/deploy_logging.sh
deploy_log_wrap terminal4_cartesian_ik_inference "$0" "$@"

# Separate from inference_cartesian_client.py: this client solves nominal
# flange poses to raw joint targets before sending to the joint OTG backend.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
args=(
  python examples/fr3_realtime/inference_cartesian_ik_client.py
  --robot-ip "${ROBOT_HOST:-127.0.0.1}"
  --policy-host "${POLICY_HOST:-127.0.0.1}"
  --policy-port "${CARTESIAN_POLICY_PORT:-8013}"
  --dataset "${CARTESIAN_DATASET:-$LOCAL_REPO_ROOT/datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange}"
  --prompt "${PROMPT:-Insert the red block into the green block}"
  --front-camera "${FRONT_CAMERA:-/dev/video0}"
  --wrist-camera "${WRIST_CAMERA:-/dev/video2}"
  --camera-mode "${CAMERA_MODE:-HD720}"
  --camera-eye "${CAMERA_EYE:-LEFT}"
  --camera-fourcc "${CAMERA_FOURCC:-YUYV}"
  --front-transform "${FRONT_TRANSFORM:-none}"
  --wrist-transform "${WRIST_TRANSFORM:-none}"
  --request-hz "${REQUEST_HZ:-3.0}"
  --max-chunk-age "${MAX_CHUNK_AGE:-0.5}"
  --state-timeout "${ROBOT_STATE_TIMEOUT:-0.25}"
  --gripper-state-timeout "${GRIPPER_STATE_TIMEOUT:-0.25}"
  --camera-frame-timeout "${CAMERA_FRAME_TIMEOUT:-0.25}"
  --max-ik-joint-jump "${MAX_IK_JOINT_JUMP:-0.15}"
  --max-orientation-start-deg "${CARTESIAN_MAX_ORIENTATION_START_DEG:-5.0}"
  --max-orientation-step-deg "${CARTESIAN_MAX_ORIENTATION_STEP_DEG:-5.0}"
  --max-orientation-replan-deg "${CARTESIAN_MAX_ORIENTATION_REPLAN_DEG:-5.0}"
  --orientation-replan-window-sec "${CARTESIAN_ORIENTATION_REPLAN_WINDOW_SEC:-0.5}"
  --diagnostic-log "$DEPLOY_COMPONENT_LOG_DIR/cartesian_ik_inference.jsonl"
  --diagnostic-image-every "${DIAGNOSTIC_IMAGE_EVERY:-3}"
)
if [[ -n "${CARTESIAN_URDF:-}" ]]; then args+=(--urdf "$CARTESIAN_URDF"); fi
if [[ "${NO_SEND:-0}" == "1" ]]; then args+=(--no-send); fi
if [[ "${DISPLAY_IMAGES:-1}" == "1" ]]; then args+=(--display); fi
if [[ "${1:-}" == "--print-command" ]]; then
  shift
  deploy_log_command conda run --no-capture-output -n openpi-dev "${args[@]}" "$@"
  exit 0
fi
deploy_log_command conda run --no-capture-output -n openpi-dev "${args[@]}" "$@"
exec conda run --no-capture-output -n openpi-dev "${args[@]}" "$@"
