#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/rlt_env.sh
source ./local_deploy/deploy_logging.sh
deploy_log_wrap terminal3_rlt_features "$0" "$@"
unset JAX_PLATFORMS
args=(examples/fr3_rlt/serve_features.py --port "${RLT_POLICY_PORT:-8014}")
if [[ -n "${RLT_TOKEN_CHECKPOINT:-}" ]]; then args+=(--token-checkpoint "$RLT_TOKEN_CHECKPOINT"); fi
deploy_log_command "$RLT_PYTHON" "${args[@]}" "$@"
exec "$RLT_PYTHON" "${args[@]}" "$@"
