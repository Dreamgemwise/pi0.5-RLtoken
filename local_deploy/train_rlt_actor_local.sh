#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/rlt_env.sh
export JAX_PLATFORMS=cpu
if [[ -z "${RLT_EPISODES_DIR:-}" || -z "${RLT_CONTRACT_JSON:-}" || -z "${RLT_ACTOR_OUTPUT:-}" ]]; then
  echo "Set RLT_EPISODES_DIR (finalized episodes), RLT_CONTRACT_JSON and RLT_ACTOR_OUTPUT." >&2
  exit 2
fi
exec "$RLT_PYTHON" examples/fr3_rlt/learn.py \
  --episodes "$RLT_EPISODES_DIR" --contract "$RLT_CONTRACT_JSON" --output "$RLT_ACTOR_OUTPUT" \
  --updates "${RLT_ACTOR_UPDATES:-1000}" --q-weight "${RLT_Q_WEIGHT:-0}" "$@"
