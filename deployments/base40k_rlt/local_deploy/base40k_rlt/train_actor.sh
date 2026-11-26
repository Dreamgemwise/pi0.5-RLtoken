#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
base40k_fixed_identity_args "$@"
base40k_log_wrap terminal5_base40k_rlt_learner "$0" "$@"
export JAX_PLATFORMS=cpu
episodes="${BASE40K_RLT_EPISODES_DIR:-$BASE40K_RLT_ROOT/logs}"
contract="${BASE40K_RLT_CONTRACT_JSON:-$BASE40K_RLT_ROOT/checkpoints/rlt_actor/base40k_h50_v1/contract.json}"
output="${BASE40K_RLT_ACTOR_OUTPUT:-$BASE40K_RLT_ROOT/checkpoints/rlt_actor/base40k_h50_v1}"
token="${BASE40K_RLT_TOKEN_CHECKPOINT:-$BASE40K_RLT_ROOT/checkpoints/rlt_stage1/base40k_h50_39999_full5000_v1/token_best.npz}"
for path in "$episodes" "$contract" "$output" "$token"; do base40k_inside "$path"; done
exec "$BASE40K_RLT_PYTHON" -m examples.fr3_rlt_base40k.learn \
  --episodes "$episodes" --contract "$contract" --output "$output" --token-checkpoint "$token" \
  --updates "${BASE40K_RLT_ACTOR_UPDATES:-10000}" --q-weight "${BASE40K_RLT_Q_WEIGHT:-0}" "$@"
