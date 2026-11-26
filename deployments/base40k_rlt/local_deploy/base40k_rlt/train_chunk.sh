#!/usr/bin/env bash
set -euo pipefail
export BASE40K_RLT_RUN_ID="${BASE40K_RLT_RUN_ID:-base40k_chunk_rlt_v1}"
source "$(dirname "$0")/env.sh"
base40k_fixed_identity_args "$@"
for option in "$@"; do
  case "$option" in --root|--root=*) echo '--root is sealed to this deployment.' >&2; exit 2;; esac
done
base40k_log_wrap terminal5_base40k_chunk_learner "$0" "$@"
export JAX_PLATFORMS=cpu
output="${BASE40K_CHUNK_OUTPUT:-$BASE40K_RLT_ROOT/checkpoints/rlt_chunk/base40k_c10_v1}"
episodes="${BASE40K_CHUNK_EPISODES_DIR:-$BASE40K_RLT_ROOT/logs/$BASE40K_RLT_RUN_ID}"
token="${BASE40K_RLT_TOKEN_CHECKPOINT:-$BASE40K_RLT_ROOT/checkpoints/rlt_stage1/base40k_h50_39999_full5000_v1/token_best.npz}"
for path in "$output" "$episodes" "$token"; do base40k_inside "$path"; done
mode=(--watch --resume)
for option in "$@"; do
  case "$option" in --initialize|--watch|--check-status) mode=(); break;; esac
done
args=(-m examples.fr3_rlt_chunk.learn --root "$BASE40K_RLT_ROOT" --output "$output"
  --episodes "$episodes" --token-checkpoint "$token"
  --updates "${BASE40K_CHUNK_UPDATES:-100000}" --batch-size "${BASE40K_CHUNK_BATCH_SIZE:-128}")
base40k_command "$BASE40K_RLT_PYTHON" "${args[@]}" "${mode[@]}" "$@"
exec "$BASE40K_RLT_PYTHON" "${args[@]}" "${mode[@]}" "$@"
