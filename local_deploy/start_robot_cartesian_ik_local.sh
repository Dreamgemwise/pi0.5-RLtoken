#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh
source ./local_deploy/deploy_logging.sh
deploy_log_wrap terminal2_cartesian_ik_robot "$0" "$@"

# Dedicated flange-model -> local IK -> joint OTG -> JointImpedance path.
# direct_suffix replaces the old suffix; it never averages old/new targets.
FR3_BUILD_DIR="${FR3_BUILD_DIR:-./examples/fr3_realtime_libfranka/build-local}"
args=(
  "$FR3_BUILD_DIR/robot_server"
  --robot-ip "${ROBOT_FCI_IP:-172.16.0.2}"
  --bind "${BIND:-0.0.0.0}"
  --action-space joint_position
  --controller-mode joint
  --gripper-state-timeout "${GRIPPER_STATE_TIMEOUT:-0.25}"
  --dynamics-factor "${DYNAMICS_FACTOR:-0.2}"
  --position-acceleration-factor "${POSITION_ACCELERATION_FACTOR:-0.1}"
  --position-jerk-factor "${POSITION_JERK_FACTOR:-0.04}"
  --position-reference-mode otg
  --position-queue-mode direct_suffix
  --position-lookahead-sec "${POSITION_LOOKAHEAD_SEC:-0.08}"
  --ema-alpha 1.0
  --position-overlap-steps 0
  --position-min-overlap-steps 4
  --diagnostic-log "$DEPLOY_COMPONENT_LOG_DIR/robot_state.csv"
)
if [[ "${NO_GRIPPER:-0}" == "1" ]]; then args+=(--no-gripper); fi

if [[ "${1:-}" == "--print-command" ]]; then
  shift
  deploy_log_command conda run --no-capture-output -n fr3-realtime-libfranka "${args[@]}" "$@"
  exit 0
fi

inspect_only=0
for option in "$@"; do
  case "$option" in
    --check-config|--help|-h) inspect_only=1 ;;
    --action-space|--action-space=*|--controller-mode|--controller-mode=*|--position-reference-mode|--position-reference-mode=*|--position-queue-mode|--position-queue-mode=*|--ema-alpha|--ema-alpha=*)
      printf 'This entry fixes joint_position + joint OTG + direct_suffix + JointImpedance, without EMA.\n' >&2
      exit 2
      ;;
  esac
done
if [[ "$inspect_only" == "0" ]]; then
  /home/mscape/miniforge3/envs/openpi-dev/bin/python - <<'PY'
import sys
from local_deploy.check_policy_port import check_bindable
for port in (5555, 5556):
    try:
        check_bindable("0.0.0.0", port)
    except OSError as exc:
        print(f"机器人状态/动作端口 {port} 不可用：{exc}。请先停止旧终端2控制服务；本次尚未连接FCI。", file=sys.stderr)
        raise SystemExit(2) from exc
PY
fi
deploy_log_command conda run --no-capture-output -n fr3-realtime-libfranka "${args[@]}" "$@"
exec conda run --no-capture-output -n fr3-realtime-libfranka "${args[@]}" "$@"
