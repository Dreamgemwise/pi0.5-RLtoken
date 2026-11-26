#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/rlt_env.sh
unset JAX_PLATFORMS
stage1_cache="${RLT_FEATURE_CACHE:-$RLT_REPO_ROOT/datasets/rlt_feature_cache_droid_cartesian_h15_39999_v1}"
stage1_output="${RLT_STAGE1_OUTPUT:-$RLT_REPO_ROOT/checkpoints/fr3_rlt_stage1/droid_cartesian_h15_39999_full5000_v2}"
cache_complete=0
if [[ -f "$stage1_cache/manifest.json" ]]; then
  if "$RLT_PYTHON" - "$stage1_cache/manifest.json" "${RLT_FRAMES_PER_EPISODE:-4}" <<'PY'
import json,sys
from collections import Counter
manifest=json.load(open(sys.argv[1]))
counts=Counter(row['episode'] for row in manifest['records'])
raise SystemExit(0 if set(counts)==set(range(123)) and min(counts.values())>=int(sys.argv[2]) else 1)
PY
  then cache_complete=1; fi
fi
if [[ "$cache_complete" == 0 ]]; then
  "$RLT_PYTHON" examples/fr3_rlt/stage1.py cache \
    --episodes all --frames-per-episode "${RLT_FRAMES_PER_EPISODE:-4}" --output "$stage1_cache"
fi
# Cache construction exits and releases the VLA before token training loads.
exec "$RLT_PYTHON" examples/fr3_rlt/stage1.py train \
  --manifest "$stage1_cache/manifest.json" --output "$stage1_output" \
  --steps "${RLT_STAGE1_STEPS:-5000}" --batch-size 1 --log-every 250 "$@"
