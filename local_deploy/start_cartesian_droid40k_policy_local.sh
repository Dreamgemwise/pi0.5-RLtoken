#!/usr/bin/env bash
# Select the DROID-initialized Cartesian H15 full-vision/action, language-LoRA policy.
set -euo pipefail
export CARTESIAN_POLICY_CONFIG=pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k
exec bash "$(dirname "$0")/start_cartesian_policy_local.sh" "$@"
