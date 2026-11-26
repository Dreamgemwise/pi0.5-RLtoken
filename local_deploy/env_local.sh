#!/usr/bin/env bash
# Reuse installed environments while importing this checkout's source code.
LOCAL_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="/home/mscape/miniforge3/bin:$PATH"
export PYTHONPATH="$LOCAL_REPO_ROOT/src:$LOCAL_REPO_ROOT/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$LOCAL_REPO_ROOT/.cache/openpi}"
# Use a separate port from the original checkout's default (8010).
export POLICY_PORT="${POLICY_PORT:-8011}"
export POLICY_CONFIG="${POLICY_CONFIG:-pi05_fr3_red_block_123eps_vlm_lora_action_full}"
export POLICY_DIR="${POLICY_DIR:-$LOCAL_REPO_ROOT/models/fr3_red_block_vlm_lora_action_full}"
