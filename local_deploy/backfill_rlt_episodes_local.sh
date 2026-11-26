#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/rlt_env.sh
unset JAX_PLATFORMS
if [[ -z "${RLT_EPISODES_DIR:-}" || -z "${RLT_BACKFILL_OUTPUT:-}" ]]; then
  echo "Set RLT_EPISODES_DIR and a new RLT_BACKFILL_OUTPUT directory." >&2
  exit 2
fi
exec "$RLT_PYTHON" examples/fr3_rlt/backfill.py \
  --episodes "$RLT_EPISODES_DIR" --output "$RLT_BACKFILL_OUTPUT" \
  --token-checkpoint "${RLT_TOKEN_CHECKPOINT:-$RLT_REPO_ROOT/checkpoints/fr3_rlt_stage1/droid_cartesian_h15_39999_full5000_v2/token_best.npz}" "$@"
