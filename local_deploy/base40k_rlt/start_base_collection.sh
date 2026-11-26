#!/usr/bin/env bash
# Fresh autonomous Base collection: never load the online residual Actor.
set -euo pipefail
export BASE40K_RLT_ACTOR_CHECKPOINT=""
export BASE40K_RLT_RUN_ID="${BASE40K_RLT_RUN_ID:-base40k_base_collect_v2}"
exec bash "$(dirname "$0")/start_rollout.sh" "$@"
