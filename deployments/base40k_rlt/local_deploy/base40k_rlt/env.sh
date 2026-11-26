#!/usr/bin/env bash
# Source only from the sealed Base40k RLT bundle.
set -euo pipefail
unset PYTHONHOME VIRTUAL_ENV CONDA_PREFIX CONDA_DEFAULT_ENV
BASE40K_RLT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE40K_RLT_CONFIG=pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k
if [[ ! -f "$BASE40K_RLT_ROOT/asset_manifest.json" || ! -x "$BASE40K_RLT_ROOT/runtime/bin/python" ]]; then
  echo 'Use deployments/base40k_rlt/local_deploy/base40k_rlt; no development-checkout fallback is allowed.' >&2
  return 2
fi
for inherited in CARTESIAN_POLICY_CONFIG POLICY_CONFIG; do
  value="${!inherited:-}"
  if [[ -n "$value" && "$value" != "$BASE40K_RLT_CONFIG" ]]; then
    echo "Refusing inherited $inherited=$value; unset it before starting the isolated Base40k bundle." >&2
    return 2
  fi
done
for inherited in RLT_POLICY_PORT CARTESIAN_POLICY_PORT; do
  value="${!inherited:-}"
  if [[ -n "$value" && "$value" != 8024 ]]; then
    echo "Refusing inherited $inherited=$value; Base40k RLT policy port is fixed at 8024." >&2
    return 2
  fi
done
for inherited in RLT_PYTHON RLT_TOKEN_CHECKPOINT RLT_ACTOR_CHECKPOINT RLT_FEATURE_CACHE RLT_STAGE1_OUTPUT RLT_EPISODES_DIR RLT_CONTRACT_JSON RLT_ACTOR_OUTPUT RLT_BACKFILL_OUTPUT; do
  if [[ -n "${!inherited:-}" ]]; then
    echo "Refusing legacy $inherited; use the BASE40K_RLT_ namespace for this bundle." >&2
    return 2
  fi
done
BASE40K_RLT_PYTHON="$BASE40K_RLT_ROOT/runtime/bin/python"
export PATH="$BASE40K_RLT_ROOT/runtime/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export PYTHONPATH="$BASE40K_RLT_ROOT/src:$BASE40K_RLT_ROOT/packages/openpi-client/src:$BASE40K_RLT_ROOT:$BASE40K_RLT_ROOT/examples/fr3_realtime"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENPI_DATA_HOME="$BASE40K_RLT_ROOT/.cache/openpi"
export HF_HOME="$BASE40K_RLT_ROOT/.cache/huggingface"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export DEPLOY_LOG_ROOT="$BASE40K_RLT_ROOT/logs"
export DEPLOY_RUN_ID="${BASE40K_RLT_RUN_ID:-base40k_rlt_h50_v1}"
export LD_LIBRARY_PATH="$BASE40K_RLT_ROOT/control_runtime/lib:$BASE40K_RLT_ROOT/control_runtime/lib/x86_64-linux-gnu"
BASE40K_RLT_CHECKPOINT="$BASE40K_RLT_ROOT/checkpoints/base40k/39999"
BASE40K_RLT_DATASET="$BASE40K_RLT_ROOT/datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
cd "$BASE40K_RLT_ROOT"
"$BASE40K_RLT_PYTHON" "$BASE40K_RLT_ROOT/local_deploy/verify_isolation.py" --verify

base40k_inside() {
  "$BASE40K_RLT_PYTHON" - "$BASE40K_RLT_ROOT" "$1" <<'INNER'
from pathlib import Path
import sys
root,path=map(lambda x:Path(x).expanduser().resolve(),sys.argv[1:])
if not path.is_relative_to(root):
    raise SystemExit(f"Base40k RLT artifact must be inside its own bundle: {path}")
INNER
}

base40k_log_wrap() {
  local role="$1" script="$2"
  shift 2
  if [[ "${BASE40K_RLT_LOG_ACTIVE_ROLE:-}" != "$role" ]]; then
    DEPLOY_COMPONENT_LOG_DIR="$("$BASE40K_RLT_PYTHON" local_deploy/terminal_log.py prepare --role "$role")"
    export DEPLOY_COMPONENT_LOG_DIR BASE40K_RLT_LOG_ACTIVE_ROLE="$role"
    exec "$BASE40K_RLT_PYTHON" local_deploy/terminal_log.py run \
      --directory "$DEPLOY_COMPONENT_LOG_DIR" --role "$role" -- bash "$script" "$@"
  else
    : "${DEPLOY_COMPONENT_LOG_DIR:?Missing the Base40k logged process directory}"
    base40k_inside "$DEPLOY_COMPONENT_LOG_DIR"
    case "$DEPLOY_COMPONENT_LOG_DIR" in
      "$BASE40K_RLT_ROOT"/logs/*) ;;
      *) echo 'Inherited log directory is outside this Base40k RL log tree.' >&2; return 2 ;;
    esac
  fi
}
base40k_command() { printf 'Executing:'; printf ' %q' "$@"; printf '\n'; }

base40k_fixed_identity_args() {
  for option in "$@"; do
    case "$option" in
      --checkpoint|--checkpoint=*|--dataset|--dataset=*|--port|--port=*|--host|--host=*|--policy-port|--policy-port=*|--state-port|--state-port=*|--action-port|--action-port=*|--token-checkpoint|--token-checkpoint=*|--actor|--actor=*|--episodes|--episodes=*|--contract|--contract=*|--output|--output=*|--manifest|--manifest=*|--run-dir|--run-dir=*|--policy-host|--policy-host=*|--robot-host|--robot-host=*|--robot-ip|--robot-ip=*|--bind|--bind=*|--control-socket|--control-socket=*)
        echo "Deployment-owned argument $option is sealed; use this bundle's documented environment variables." >&2
        return 2 ;;
    esac
  done
}
