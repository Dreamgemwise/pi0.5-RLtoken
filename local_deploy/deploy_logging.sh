#!/usr/bin/env bash
# Source after env_local.sh. A separate folder is kept for every process restart.
DEPLOY_LOG_PYTHON="${DEPLOY_LOG_PYTHON:-/usr/bin/python3}"

deploy_log_init() {
  local role="$1"
  DEPLOY_COMPONENT_LOG_DIR="$("$DEPLOY_LOG_PYTHON" "$LOCAL_REPO_ROOT/local_deploy/terminal_log.py" prepare --role "$role")"
  DEPLOY_COMPONENT_ROLE="$role"
  export DEPLOY_COMPONENT_LOG_DIR DEPLOY_COMPONENT_ROLE
  export PYTHONUNBUFFERED=1
}

deploy_log_exec() {
  exec "$DEPLOY_LOG_PYTHON" "$LOCAL_REPO_ROOT/local_deploy/terminal_log.py" run \
    --directory "$DEPLOY_COMPONENT_LOG_DIR" --role "$DEPLOY_COMPONENT_ROLE" -- "$@"
}

deploy_log_wrap() {
  local role="$1"
  shift
  if [[ "${DEPLOY_LOG_ACTIVE_ROLE:-}" != "$role" ]]; then
    deploy_log_init "$role"
    export DEPLOY_LOG_ACTIVE_ROLE="$role"
    local script="$LOCAL_REPO_ROOT/local_deploy/${1##*/}"
    shift
    deploy_log_exec bash "$script" "$@"
  fi
}

deploy_log_command() {
  printf 'Executing:'
  printf ' %q' "$@"
  printf '\n'
}
