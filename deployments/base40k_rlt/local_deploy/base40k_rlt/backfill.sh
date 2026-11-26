#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
base40k_fixed_identity_args "$@"
unset JAX_PLATFORMS
: "${BASE40K_RLT_EPISODES_DIR:?Set BASE40K_RLT_EPISODES_DIR}"
: "${BASE40K_RLT_BACKFILL_OUTPUT:?Set BASE40K_RLT_BACKFILL_OUTPUT to a new directory}"
token="${BASE40K_RLT_TOKEN_CHECKPOINT:-$BASE40K_RLT_ROOT/checkpoints/rlt_stage1/base40k_h50_39999_full5000_v1/token_best.npz}"
for path in "$BASE40K_RLT_EPISODES_DIR" "$BASE40K_RLT_BACKFILL_OUTPUT" "$token"; do base40k_inside "$path"; done
exec "$BASE40K_RLT_PYTHON" -m examples.fr3_rlt_base40k.backfill \
  --episodes "$BASE40K_RLT_EPISODES_DIR" --output "$BASE40K_RLT_BACKFILL_OUTPUT" \
  --checkpoint "$BASE40K_RLT_CHECKPOINT" --dataset "$BASE40K_RLT_DATASET" --token-checkpoint "$token" "$@"
