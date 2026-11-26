#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
# Contact the currently running rollout through AF_UNIX only. No new robot,
# model, camera or ownership session is created by this command.
exec "$BASE40K_RLT_PYTHON" -m examples.fr3_rlt_base40k.reset_command "$@"
