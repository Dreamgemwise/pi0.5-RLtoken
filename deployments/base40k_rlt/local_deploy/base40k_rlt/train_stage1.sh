#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
base40k_fixed_identity_args "$@"
unset JAX_PLATFORMS
cache="${BASE40K_RLT_FEATURE_CACHE:-$BASE40K_RLT_ROOT/datasets/rlt_feature_cache_base40k_h50_39999_v1}"
output="${BASE40K_RLT_STAGE1_OUTPUT:-$BASE40K_RLT_ROOT/checkpoints/rlt_stage1/base40k_h50_39999_full5000_v1}"
for path in "$cache" "$output"; do base40k_inside "$path"; done
if [[ -f "$output/token_best.npz" ]]; then
  echo 'Base40k token already exists. Choose a new BASE40K_RLT_STAGE1_OUTPUT to train another token; existing Actor bindings are preserved.' >&2
  exit 2
fi
if [[ ! -f "$cache/manifest.json" ]]; then
  "$BASE40K_RLT_PYTHON" -m examples.fr3_rlt_base40k.stage1 cache \
    --checkpoint "$BASE40K_RLT_CHECKPOINT" --dataset "$BASE40K_RLT_DATASET" \
    --episodes all --frames-per-episode "${BASE40K_RLT_FRAMES_PER_EPISODE:-4}" --output "$cache"
fi
exec "$BASE40K_RLT_PYTHON" -m examples.fr3_rlt_base40k.stage1 train \
  --manifest "$cache/manifest.json" --output "$output" \
  --steps "${BASE40K_RLT_STAGE1_STEPS:-5000}" --batch-size 1 --log-every 250 "$@"
