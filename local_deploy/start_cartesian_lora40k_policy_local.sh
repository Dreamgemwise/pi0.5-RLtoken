#!/usr/bin/env bash
# Select the image+language LoRA parameter tree required by checkpoint 39999.
set -euo pipefail
export CARTESIAN_POLICY_CONFIG=pi05_fr3_insert_cartesian_flange_vlm_lora_action_full_40k
exec bash "$(dirname "$0")/start_cartesian_policy_local.sh" "$@"
