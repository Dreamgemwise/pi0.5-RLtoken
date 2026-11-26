#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh

FR3_BUILD_DIR="${FR3_BUILD_DIR:-./examples/fr3_realtime_libfranka/build-local}"
FR3_CONDA_ENV="${FR3_CONDA_ENV:-fr3-realtime-libfranka}"

conda run --no-capture-output -n "$FR3_CONDA_ENV" \
  cmake -S ./examples/fr3_realtime_libfranka -B "$FR3_BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
    -DCMAKE_PREFIX_PATH="/home/mscape/miniforge3/envs/$FR3_CONDA_ENV"
conda run --no-capture-output -n "$FR3_CONDA_ENV" \
  cmake --build "$FR3_BUILD_DIR" --target replay_trajectory go_home replay_trajectory_test gripper_reset_test --parallel 2
conda run --no-capture-output -n "$FR3_CONDA_ENV" \
  ctest --test-dir "$FR3_BUILD_DIR" --output-on-failure -R '^(replay_trajectory|gripper_reset)$'
