#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
base40k_fixed_identity_args "$@"
base40k_log_wrap terminal3_base40k_rlt_features "$0" "$@"
"$BASE40K_RLT_PYTHON" local_deploy/verify_isolation.py --verify --verify-weights
unset JAX_PLATFORMS
"$BASE40K_RLT_PYTHON" local_deploy/check_policy_port.py --port 8024
args=(-m examples.fr3_rlt_base40k.serve_features --port 8024 --host 127.0.0.1
  --checkpoint "$BASE40K_RLT_CHECKPOINT" --dataset "$BASE40K_RLT_DATASET"
  --no-shared-prefix-inference)
token="${BASE40K_RLT_TOKEN_CHECKPOINT:-$BASE40K_RLT_ROOT/checkpoints/rlt_stage1/base40k_h50_39999_full5000_v1/token_best.npz}"
base40k_inside "$token"
if [[ -f "$token" ]]; then
  args+=(--token-checkpoint "$token")
else
  echo 'Base40k token is not trained yet: frozen Base40k + takeover collection only; no RL residual. Lossless observations can be backfilled later.'
fi
base40k_command "$BASE40K_RLT_PYTHON" "${args[@]}" "$@"
exec "$BASE40K_RLT_PYTHON" "${args[@]}" "$@"
