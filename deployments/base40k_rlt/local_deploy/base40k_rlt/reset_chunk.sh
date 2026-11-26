#!/usr/bin/env bash
set -euo pipefail
export BASE40K_RLT_RUN_ID="${BASE40K_RLT_RUN_ID:-base40k_chunk_rlt_v1}"
source "$(dirname "$0")/env.sh"
base40k_log_wrap terminal1_base40k_chunk_reset "$0" "$@"
if (( $# > 1 )); then echo 'Usage: reset_chunk.sh [reset|cancel|status]' >&2; exit 2; fi
command="${1:-reset}"
case "$command" in reset|cancel|status) ;; *) echo 'Usage: reset_chunk.sh [reset|cancel|status]' >&2; exit 2;; esac
# Contact only the dedicated, already-running C10 rollout. This command
# creates no FCI, camera, policy server or competing control session.
exec "$BASE40K_RLT_PYTHON" - "$BASE40K_RLT_ROOT/run/chunk_control.sock" "$command" <<'INNER'
import json,sys
from examples.fr3_rlt_chunk.reset_control import local_command
try:
    result=local_command(sys.argv[1],sys.argv[2])
except OSError as error:
    raise SystemExit(f'无法联系完整动作Chunk终端4，请先启动start_chunk_rollout.sh：{error}') from error
print(json.dumps(result,ensure_ascii=False,indent=2))
if not result.get('accepted'): raise SystemExit(2)
INNER
