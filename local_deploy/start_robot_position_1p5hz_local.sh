#!/usr/bin/env bash
set -euo pipefail

position_profile_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$position_profile_dir/profiles/position_1p5hz_overlap5.sh"
printf 'Position test profile: request=1.5Hz, overlap=5 future targets, min=4; approximate 5+5, not fixed 10-step dwell.\n'
exec "$position_profile_dir/start_robot_position_server_local.sh" "$@"
