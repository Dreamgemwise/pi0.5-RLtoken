#!/usr/bin/env bash
# Offline build and fixed-fixture validation on the RTX 5090 (SM120).
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'HELP'
Build and validate the base40k vision-FP8 TensorRT engine on RTX 5090.
Usage: build_rtx5090.sh
Environment overrides:
  ROOT                 Repository root (default: this script's repository).
  BUNDLE               Artifact bundle (default: ROOT/deployments/base40k_fp8).
  PYTHON_BIN           Python (default: BUNDLE/runtime/bin/python).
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

quant_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
quant_repo_root="${ROOT:-$(cd -- "$quant_script_dir/../.." && pwd)}"
quant_bundle="${BUNDLE:-$quant_repo_root/deployments/base40k_fp8}"
quant_python="${PYTHON_BIN:-$quant_bundle/runtime/bin/python}"
quant_onnx="${ONNX_PATH:-$quant_bundle/artifacts/final_vision/fp8/model_fp8.onnx}"
quant_cache="${VALIDATION_CACHE:-$quant_bundle/artifacts/final_vision/engine_validation_inputs.npz}"
quant_engine="${ENGINE_PATH:-$quant_bundle/engines/rtx5090_sm120_fp8.engine}"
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
  --expected-sm 120 \
  --workspace-mib "${WORKSPACE_MIB:-8192}" \
  --optimization-level "${OPTIMIZATION_LEVEL:-3}" \
  --hardware-compatibility none \
  --validation-cache "$quant_cache" \
  2>&1 | tee -- "$quant_log"
