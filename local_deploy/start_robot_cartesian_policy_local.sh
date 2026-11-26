#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh
source ./local_deploy/deploy_logging.sh
deploy_log_wrap terminal2_cartesian_robot "$0" "$@"

# Model nominal flange targets go directly to native CartesianPose control.
# No local IK, joint targets, joint impedance, RTC or output EMA.
FR3_BUILD_DIR="${FR3_BUILD_DIR:-./examples/fr3_realtime_libfranka/build-local}"
args=(
  "$FR3_BUILD_DIR/cartesian_robot_server"
  --robot-ip "${ROBOT_FCI_IP:-172.16.0.2}"
  --bind "${BIND:-0.0.0.0}"
  --max-translation-velocity "${CARTESIAN_MAX_TRANSLATION_VELOCITY:-0.05}"
  --max-translation-acceleration "${CARTESIAN_MAX_TRANSLATION_ACCELERATION:-0.15}"
  --max-translation-jerk "${CARTESIAN_MAX_TRANSLATION_JERK:-1.0}"
  --max-rotation-velocity "${CARTESIAN_MAX_ROTATION_VELOCITY:-0.3}"
  --max-rotation-acceleration "${CARTESIAN_MAX_ROTATION_ACCELERATION:-0.8}"
  --max-rotation-jerk "${CARTESIAN_MAX_ROTATION_JERK:-4.0}"
  --lookahead-sec "${CARTESIAN_LOOKAHEAD_SEC:-0.08}"
  --gripper-state-timeout "${GRIPPER_STATE_TIMEOUT:-0.25}"
  --diagnostic-log "$DEPLOY_COMPONENT_LOG_DIR/robot_state.csv"
)
if [[ "${NO_GRIPPER:-0}" == "1" ]]; then args+=(--no-gripper); fi

# Fail before opening FCI if another robot-state/action server owns the ports.
# --check-config and help remain entirely offline, including the port check.
inspect_only=0
for option in "$@"; do
  case "$option" in --check-config|--help|-h) inspect_only=1 ;; esac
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
