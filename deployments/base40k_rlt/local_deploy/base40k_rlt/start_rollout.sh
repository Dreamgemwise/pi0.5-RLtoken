#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
base40k_fixed_identity_args "$@"
base40k_log_wrap terminal4_base40k_rlt_rollout "$0" "$@"
export JAX_PLATFORMS=cpu
args=(-m examples.fr3_rlt_base40k.rollout
  --robot-host "${ROBOT_HOST:-127.0.0.1}" --policy-host "${POLICY_HOST:-127.0.0.1}"
  --policy-port 8024 --request-hz "${REQUEST_HZ:-0.5}"
  --dataset "$BASE40K_RLT_DATASET"
  --front-camera "${FRONT_CAMERA:-/dev/video0}" --wrist-camera "${WRIST_CAMERA:-/dev/video2}"
  --linear-speed "${XBOX_LINEAR_SPEED:-0.03}" --angular-speed "${XBOX_ANGULAR_SPEED:-0.20}"
  --max-orientation-start-deg "${CARTESIAN_MAX_ORIENTATION_START_DEG:-25.0}"
  --max-orientation-step-deg "${CARTESIAN_MAX_ORIENTATION_STEP_DEG:-25.0}"
  --max-orientation-replan-deg "${CARTESIAN_MAX_ORIENTATION_REPLAN_DEG:-25.0}"
  --orientation-replan-window-sec 0.5
  --prompt "${PROMPT:-Insert the red block into the green block}"
  --run-dir "$DEPLOY_COMPONENT_LOG_DIR/session")
if [[ -n "${XBOX_DEVICE:-}" ]]; then args+=(--xbox-device "$XBOX_DEVICE"); fi
if [[ -n "${BASE40K_RLT_ACTOR_CHECKPOINT:-}" ]]; then
  base40k_inside "$BASE40K_RLT_ACTOR_CHECKPOINT"
  args+=(--actor "$BASE40K_RLT_ACTOR_CHECKPOINT")
fi
if [[ "${NO_SEND:-0}" == 1 ]]; then args+=(--no-send); fi
if [[ "${DISPLAY_IMAGES:-1}" == 1 ]]; then args+=(--display); else args+=(--no-display); fi
base40k_command "$BASE40K_RLT_PYTHON" "${args[@]}" "$@"
exec "$BASE40K_RLT_PYTHON" "${args[@]}" "$@"
