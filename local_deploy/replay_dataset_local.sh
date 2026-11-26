#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh

usage() {
  cat <<'EOF'
Usage: ./local_deploy/replay_dataset_local.sh [--preview | --execute] [--move-to-start]
       ./local_deploy/replay_dataset_local.sh --list-episodes

Default: offline preview, no robot connection.
--execute        Connect to FR3 and replay the selected episode once.
--move-to-start  Allow smooth motion from the current pose to this episode's first frame.
                 Without this flag, start error > MAX_START_ERROR (default .05 rad) aborts.
--list-episodes  List the dataset episodes; no build or robot connection.

Environment:
  REPLAY_DATASET / INSERT_DATASET_DIR   LeRobot v2 FR3 dataset path
  EPISODE=109 START_FRAME=0 END_FRAME=  End frame is exclusive
  SPEED=0.5                           .5 = half speed, twice the recorded duration
  ROBOT_FCI_IP=172.16.0.2 TIME_TO_START=12 MAX_START_ERROR=0.05
  GRIPPER_MODE=lock                    lock | hold | dataset
  RESET_OPEN_GRIPPER=1                 Open and wait before arm reset (0 explicitly retains)
  WAIT_FOR_GRIPPER=1                   Smoothly stop at gripper events and wait for completion
  CONTROLLER_MODE=cartesian            cartesian | joint
  FR3_BUILD_DIR=./examples/fr3_realtime_libfranka/build-local

Stop robot_server, inference client, and any other FCI controller before --execute.
See local_deploy/数据集真机回放.md for examples and logging fields.
EOF
}

mode=preview
mode_selected=0
move_to_start=0
list_episodes=0
for arg in "$@"; do
  case "$arg" in
    --preview|--execute)
      if [[ "$mode_selected" == 1 ]]; then
        printf 'Specify only one of --preview / --execute.\n' >&2
        exit 2
      fi
      mode="${arg#--}"
      mode_selected=1
      ;;
    --move-to-start) move_to_start=1 ;;
    --list-episodes) list_episodes=1 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown argument: %s\n' "$arg" >&2; usage >&2; exit 2 ;;
  esac
done
if [[ "$list_episodes" == 1 && ( "$mode_selected" == 1 || "$move_to_start" == 1 ) ]]; then
  printf -- '--list-episodes cannot be combined with motion/preview options.\n' >&2
  exit 2
fi

REPLAY_DATASET="${REPLAY_DATASET:-${INSERT_DATASET_DIR:-/media/mscape/83544E44A9DC06C6/red book/fr3_insert_red_block_into_green_block_clean_123eps}}"
if [[ "$list_episodes" == 1 ]]; then
  exec conda run --no-capture-output -n openpi-dev \
    python local_deploy/prepare_dataset_replay.py --dataset "$REPLAY_DATASET" --list-episodes
fi

source ./local_deploy/deploy_logging.sh
if [[ -z "${DEPLOY_RUN_ID:-}" ]]; then
  export DEPLOY_RUN_ID="replay_$(date +%Y%m%d_%H%M%S)_${RANDOM}"
fi
deploy_log_wrap dataset_replay "$0" "$@"

EPISODE="${EPISODE:-109}"
SPEED="${SPEED:-0.5}"
GRIPPER_MODE="${GRIPPER_MODE:-lock}"
CONTROLLER_MODE="${CONTROLLER_MODE:-cartesian}"
FR3_BUILD_DIR="${FR3_BUILD_DIR:-./examples/fr3_realtime_libfranka/build-local}"
FR3_CONDA_ENV="${FR3_CONDA_ENV:-fr3-realtime-libfranka}"
ROBOT_FCI_IP="${ROBOT_FCI_IP:-172.16.0.2}"
TIME_TO_START="${TIME_TO_START:-12.0}"
MAX_START_ERROR="${MAX_START_ERROR:-0.05}"
WAIT_FOR_GRIPPER="${WAIT_FOR_GRIPPER:-1}"
RESET_OPEN_GRIPPER="${RESET_OPEN_GRIPPER:-1}"
if [[ "$WAIT_FOR_GRIPPER" != 0 && "$WAIT_FOR_GRIPPER" != 1 ]]; then
  printf 'WAIT_FOR_GRIPPER must be 0 or 1.\n' >&2
  exit 2
fi
if [[ "$RESET_OPEN_GRIPPER" != 0 && "$RESET_OPEN_GRIPPER" != 1 ]]; then
  printf 'RESET_OPEN_GRIPPER must be 0 or 1.\n' >&2
  exit 2
fi

prepare=(python local_deploy/prepare_dataset_replay.py
  --dataset "$REPLAY_DATASET" --episode "$EPISODE"
  --start-frame "${START_FRAME:-0}"
  --output-dir "$DEPLOY_COMPONENT_LOG_DIR/prepared")
if [[ -n "${END_FRAME:-}" ]]; then
  prepare+=(--end-frame "$END_FRAME")
fi
deploy_log_command conda run --no-capture-output -n openpi-dev "${prepare[@]}"
conda run --no-capture-output -n openpi-dev "${prepare[@]}"

if [[ ! -x "$FR3_BUILD_DIR/replay_trajectory" ]]; then
  printf 'Replay executable missing; compiling offline.\n'
  ./local_deploy/build_dataset_replay.sh
fi

args=("$FR3_BUILD_DIR/replay_trajectory"
  --trajectory "$DEPLOY_COMPONENT_LOG_DIR/prepared/trajectory.csv"
  --robot-ip "$ROBOT_FCI_IP" --speed "$SPEED"
  --time-to-start "$TIME_TO_START" --max-start-error "$MAX_START_ERROR"
  --gripper-mode "$GRIPPER_MODE" --controller-mode "$CONTROLLER_MODE"
  --diagnostic-log "$DEPLOY_COMPONENT_LOG_DIR/replay_state.csv")
if [[ "$move_to_start" == 1 ]]; then
  args+=(--move-to-start)
fi
if [[ "$WAIT_FOR_GRIPPER" == 0 ]]; then
  args+=(--no-wait-for-gripper)
fi
if [[ "$RESET_OPEN_GRIPPER" == 0 ]]; then
  args+=(--keep-gripper-on-reset)
fi
if [[ "$mode" == preview ]]; then
  args+=(--dry-run)
else
  # Reject concurrent local FCI programs before opening a robot connection.
  # Only executable basenames are examined; conda/bash wrappers are ignored.
  /usr/bin/python3 - "$ROBOT_FCI_IP" <<'PY'
import os
from pathlib import Path
import sys

robot_ip = sys.argv[1]
busy = []
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit() or int(proc.name) == os.getpid():
        continue
    try:
        argv = [x.decode(errors='replace') for x in (proc / 'cmdline').read_bytes().split(b'\0') if x]
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    if not argv or Path(argv[0]).name not in {'robot_server', 'readonly_state_publisher', 'go_home', 'replay_trajectory'}:
        continue
    target = '172.16.0.2'
    if '--robot-ip' in argv:
        index = argv.index('--robot-ip')
        if index + 1 < len(argv):
            target = argv[index + 1]
    if target == robot_ip:
        busy.append((proc.name, argv[0]))
if busy:
    for pid, command in busy:
        print(f'FCI program already running for {robot_ip}: pid={pid} executable={command}', file=sys.stderr)
    raise SystemExit('Stop the existing controller before replay; no robot connection was opened.')
PY
  mkdir -p ./tmp
  exec 9>./tmp/fr3-dataset-replay.lock
  if ! flock --nonblock 9; then
    printf 'Another dataset replay owns the local replay lock.\n' >&2
    exit 1
  fi
fi

printf 'Replay mode=%s episode=%s speed=%s gripper=%s; logs=%s\n' \
  "$mode" "$EPISODE" "$SPEED" "$GRIPPER_MODE" "$DEPLOY_COMPONENT_LOG_DIR"
deploy_log_command conda run --no-capture-output -n "$FR3_CONDA_ENV" "${args[@]}"
exec conda run --no-capture-output -n "$FR3_CONDA_ENV" "${args[@]}"
