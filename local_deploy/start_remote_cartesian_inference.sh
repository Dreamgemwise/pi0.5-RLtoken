#!/usr/bin/env bash
# Local cameras/control; inference goes to the already-running Orin service.
set -euo pipefail
cd "$(dirname "$0")/.."
export POLICY_HOST="${POLICY_HOST:-10.10.30.187}"
export CARTESIAN_POLICY_PORT="${CARTESIAN_POLICY_PORT:-8010}"
export POLICY_EXPECTED_PRECISION="${POLICY_EXPECTED_PRECISION:-bf16}"
export POLICY_FORCE_REFRESH="${POLICY_FORCE_REFRESH:-0}"
export ROBOT_HOST="${ROBOT_HOST:-127.0.0.1}"
export REQUEST_HZ="${REQUEST_HZ:-1.5}"
export MAX_CHUNK_AGE="${MAX_CHUNK_AGE:-0.5}"
export NO_SEND="${NO_SEND:-0}"
exec bash ./local_deploy/start_cartesian_inference_local.sh "$@"
