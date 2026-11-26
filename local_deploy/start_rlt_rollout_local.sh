#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/rlt_env.sh
source ./local_deploy/deploy_logging.sh
deploy_log_wrap terminal4_rlt_rollout "$0" "$@"
# Only the light residual model runs here; keep it away from the VLA GPU.
export JAX_PLATFORMS=cpu
args=(examples/fr3_rlt/rollout.py
  --robot-host "${ROBOT_HOST:-127.0.0.1}" --policy-host "${POLICY_HOST:-127.0.0.1}"
  --policy-port "${RLT_POLICY_PORT:-8014}" --request-hz "${REQUEST_HZ:-1.5}"
  --front-camera "${FRONT_CAMERA:-/dev/video0}" --wrist-camera "${WRIST_CAMERA:-/dev/video2}"
  --linear-speed "${XBOX_LINEAR_SPEED:-0.03}" --angular-speed "${XBOX_ANGULAR_SPEED:-0.20}"
  --max-orientation-start-deg "${CARTESIAN_MAX_ORIENTATION_START_DEG:-25.0}"
  --max-orientation-step-deg "${CARTESIAN_MAX_ORIENTATION_STEP_DEG:-25.0}"
  --max-orientation-replan-deg "${CARTESIAN_MAX_ORIENTATION_REPLAN_DEG:-25.0}"
  --orientation-replan-window-sec "${CARTESIAN_ORIENTATION_REPLAN_WINDOW_SEC:-0.5}"
  --prompt "${PROMPT:-Insert the red block into the green block}"
  --run-dir "$DEPLOY_COMPONENT_LOG_DIR/session")
if [[ -n "${XBOX_DEVICE:-}" ]]; then args+=(--xbox-device "$XBOX_DEVICE"); fi
if [[ -n "${RLT_ACTOR_CHECKPOINT:-}" ]]; then args+=(--actor "$RLT_ACTOR_CHECKPOINT"); fi
if [[ "${NO_SEND:-0}" == 1 ]]; then args+=(--no-send); fi
if [[ "${DISPLAY_IMAGES:-1}" == 1 ]]; then args+=(--display); else args+=(--no-display); fi
deploy_log_command "$RLT_PYTHON" "${args[@]}" "$@"
exec "$RLT_PYTHON" "${args[@]}" "$@"
