#!/usr/bin/env bash
set -euo pipefail
export BASE40K_RLT_RUN_ID="${BASE40K_RLT_RUN_ID:-base40k_chunk_rlt_v1}"
case "${NO_SEND:-0}" in
  0) ;;
  *) echo 'The C10 rollout does not implement NO_SEND preview. Refusing to start; no commands were sent.' >&2; exit 2 ;;
esac
case "${DISPLAY_IMAGES:-1}" in 0|1) ;; *) echo 'DISPLAY_IMAGES must be 0 or 1.' >&2; exit 2;; esac
source "$(dirname "$0")/env.sh"
base40k_fixed_identity_args "$@"
base40k_log_wrap terminal4_base40k_chunk_rollout "$0" "$@"
export JAX_PLATFORMS=cpu
output="${BASE40K_CHUNK_OUTPUT:-$BASE40K_RLT_ROOT/checkpoints/rlt_chunk/base40k_c10_v1}"
actor="${BASE40K_CHUNK_ACTOR_CHECKPOINT:-$output/actor.npz}"
contract="${BASE40K_CHUNK_CONTRACT_JSON:-$output/contract.json}"
for path in "$output" "$actor" "$contract"; do base40k_inside "$path"; done
if [[ ! -f "$actor" || ! -f "$contract" ]]; then
  echo 'Initialize the dedicated chunk Actor first: ./local_deploy/base40k_rlt/train_chunk.sh --initialize' >&2
  exit 2
fi
args=(-m examples.fr3_rlt_chunk.chunk_rollout --robot-host "${ROBOT_HOST:-127.0.0.1}"
  --policy-host "${POLICY_HOST:-127.0.0.1}" --policy-port 8024
  --dataset "$BASE40K_RLT_DATASET" --front-camera "${FRONT_CAMERA:-/dev/video0}"
  --wrist-camera "${WRIST_CAMERA:-/dev/video2}" --prompt "${PROMPT:-Insert the red block into the green block}"
  --run-dir "$DEPLOY_COMPONENT_LOG_DIR/session" --actor "$actor" --contract "$contract"
  --task-mode "${BASE40K_CHUNK_TASK_MODE:-full_task}")
if [[ "${DISPLAY_IMAGES:-1}" == 1 ]]; then args+=(--display); else args+=(--no-display); fi
base40k_command "$BASE40K_RLT_PYTHON" "${args[@]}" "$@"
exec "$BASE40K_RLT_PYTHON" "${args[@]}" "$@"
