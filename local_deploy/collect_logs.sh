#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh
source ./local_deploy/deploy_logging.sh
exec "$DEPLOY_LOG_PYTHON" ./local_deploy/terminal_log.py bundle
