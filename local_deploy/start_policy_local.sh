#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh
source ./local_deploy/deploy_logging.sh
deploy_log_wrap terminal3_policy "$0" "$@"

export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-.70}"

POLICY_PORT="${POLICY_PORT:-8011}"
if [[ ! -d "${POLICY_DIR}/params" || ! -f "${POLICY_DIR}/assets/droid/norm_stats.json" ]]; then
  printf 'Checkpoint params or DROID norm stats missing: %s\n' "$POLICY_DIR" >&2
  exit 1
fi

args=(
  python scripts/serve_policy.py
  --port "${POLICY_PORT}"
  --diagnostic-log "$DEPLOY_COMPONENT_LOG_DIR/policy.jsonl"
  policy:checkpoint
  --policy.config="${POLICY_CONFIG}"
  --policy.dir="${POLICY_DIR}"
)
deploy_log_command conda run --no-capture-output -n openpi-dev "${args[@]}"
exec conda run --no-capture-output -n openpi-dev "${args[@]}"
