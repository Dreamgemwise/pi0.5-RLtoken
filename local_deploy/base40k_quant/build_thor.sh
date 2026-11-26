#!/usr/bin/env bash
# Offline build and fixed-fixture validation inside the Thor container (SM110).
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'HELP'
Build and validate the base40k vision-FP8 TensorRT engine on Thor.
Usage: build_thor.sh
Run inside an already prepared GPU container; this script does not run Docker.
Environment overrides:
  ROOT                 Repository/tool root (default: /workspace).
  BUNDLE               Artifact bundle (default: /workspace).
  PYTHON_BIN           Python (default: python3).
  ONNX_PATH            FP8 ONNX graph; keep its external weights beside it.
  VALIDATION_CACHE     Real-image/fixed-noise engine_validation_inputs.npz.
  ENGINE_PATH          New output engine path; existing outputs are refused.
  LOG_PATH             New build log (default: ENGINE_PATH.build.log).
  WORKSPACE_MIB        TensorRT workspace limit (default: 8192).
  OPTIMIZATION_LEVEL   TensorRT optimization level (default: 3).
This script installs nothing and starts no policy service or robot connection.
HELP
  exit 0
fi
if (( $# != 0 )); then
  echo "Unexpected arguments; use --help for environment overrides." >&2
  exit 2
fi

quant_repo_root="${ROOT:-/workspace}"
quant_bundle="${BUNDLE:-/workspace}"
quant_python="${PYTHON_BIN:-python3}"
quant_onnx="${ONNX_PATH:-$quant_bundle/artifacts/final_vision/fp8/model_fp8.onnx}"
quant_cache="${VALIDATION_CACHE:-$quant_bundle/artifacts/final_vision/engine_validation_inputs.npz}"
quant_engine="${ENGINE_PATH:-$quant_bundle/engines/thor_sm110_fp8.engine}"
quant_log="${LOG_PATH:-$quant_engine.build.log}"
quant_builder="$quant_repo_root/local_deploy/base40k_quant/build_engine.py"

for quant_input in "$quant_onnx" "$quant_cache" "$quant_builder"; do
  [[ -r "$quant_input" ]] || { echo "Missing readable input: $quant_input" >&2; exit 1; }
done
command -v "$quant_python" >/dev/null || { echo "Python not found: $quant_python" >&2; exit 1; }
for quant_new_output in "$quant_engine" "$quant_engine.json" "$quant_log"; do
  [[ ! -e "$quant_new_output" ]] || { echo "Refusing existing output: $quant_new_output" >&2; exit 1; }
done
mkdir -p -- "$(dirname -- "$quant_engine")" "$(dirname -- "$quant_log")"
"$quant_python" -u "$quant_builder" \
  --onnx "$quant_onnx" \
  --output "$quant_engine" \
  --precision fp8 \
  --expected-sm 110 \
  --workspace-mib "${WORKSPACE_MIB:-8192}" \
  --optimization-level "${OPTIMIZATION_LEVEL:-3}" \
  --hardware-compatibility none \
  --validation-cache "$quant_cache" \
  2>&1 | tee -- "$quant_log"
