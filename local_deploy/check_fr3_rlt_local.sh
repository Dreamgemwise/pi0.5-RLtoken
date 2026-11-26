#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/rlt_env.sh
export JAX_PLATFORMS=cpu
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
"$RLT_PYTHON" -m pytest examples/fr3_rlt/tests -q --tb=short
conda run --no-capture-output -n fr3-realtime-libfranka ctest \
  --test-dir examples/fr3_realtime_libfranka/build-rlt -R '^rlt_' --output-on-failure
"$RLT_PYTHON" local_deploy/check_rlt_wire_local.py
./local_deploy/start_rlt_robot_local.sh --check-config
echo "RLT offline checks passed; no robot or camera connection was created."
