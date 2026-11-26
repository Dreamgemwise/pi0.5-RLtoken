#!/usr/bin/env bash
# Select the full-SigLIP/action, language-LoRA parameter tree for base checkpoint 39999.
set -euo pipefail
export CARTESIAN_POLICY_CONFIG=pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k
exec bash "$(dirname "$0")/start_cartesian_policy_local.sh" "$@"
