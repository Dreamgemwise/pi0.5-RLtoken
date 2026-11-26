#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
base40k_fixed_identity_args "$@"
unset JAX_PLATFORMS
args=(-m examples.fr3_rlt_base40k.stage1 check
  --checkpoint "$BASE40K_RLT_CHECKPOINT" --dataset "$BASE40K_RLT_DATASET"
  --episode 109 --frame 0 --output "$BASE40K_RLT_ROOT/verification/feature_parity.json")
mkdir -p "$BASE40K_RLT_ROOT/verification"
if [[ -n "${BASE40K_RLT_TOKEN_CHECKPOINT:-}" ]]; then
  base40k_inside "$BASE40K_RLT_TOKEN_CHECKPOINT"
  args+=(--token-checkpoint "$BASE40K_RLT_TOKEN_CHECKPOINT")
fi
exec "$BASE40K_RLT_PYTHON" "${args[@]}" "$@"
