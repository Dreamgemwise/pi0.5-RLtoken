#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh
source ./local_deploy/deploy_logging.sh
args=(new-run)
if [[ "$#" == 1 ]]; then
  args+=(--name "$1")
elif [[ "$#" != 0 ]]; then
  printf 'Usage: %s [experiment-name]\n' "$0" >&2
  exit 2
fi
exec "$DEPLOY_LOG_PYTHON" ./local_deploy/terminal_log.py "${args[@]}"
