#!/usr/bin/env bash
# Isolated Python overlay: dependencies are reused read-only; no pip mutation.
RLT_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$RLT_REPO_ROOT/local_deploy/env_local.sh"
export PYTHONPATH="$RLT_REPO_ROOT/examples/fr3_rlt:$RLT_REPO_ROOT/examples/fr3_realtime:$PYTHONPATH"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export DEPLOY_RUN_ID="${DEPLOY_RUN_ID:-fr3_rlt_droid_h15_v1}"
RLT_PYTHON="${RLT_PYTHON:-$RLT_REPO_ROOT/.venv-fr3-rlt/bin/python}"
if [[ ! -x "$RLT_PYTHON" ]]; then
  echo "RLT Python overlay missing. Run bash local_deploy/prepare_fr3_rlt.sh first." >&2
  return 2
fi
