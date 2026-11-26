#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_deploy/env_local.sh
if [[ ! -x .venv-fr3-rlt/bin/python ]]; then
  /home/mscape/miniforge3/envs/openpi-dev/bin/python -m venv --system-site-packages .venv-fr3-rlt
fi
source ./local_deploy/rlt_env.sh
JAX_PLATFORMS=cpu "$RLT_PYTHON" -c 'import jax, flax, optax, scipy, evdev, zmq; print("RLT dependency overlay ready; existing openpi-dev unchanged")'
conda run --no-capture-output -n fr3-realtime-libfranka cmake \
  -S examples/fr3_realtime_libfranka \
  -B examples/fr3_realtime_libfranka/build-rlt \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
conda run --no-capture-output -n fr3-realtime-libfranka cmake \
  --build examples/fr3_realtime_libfranka/build-rlt \
  --target cartesian_rlt_robot_server rlt_control_test rlt_server_packet_test rlt_reference_test rlt_takeover_replay_test -j2
conda run --no-capture-output -n fr3-realtime-libfranka ctest \
  --test-dir examples/fr3_realtime_libfranka/build-rlt -R '^rlt_' --output-on-failure
echo "Prepared isolated RLT environment and controller. No FCI/camera connection created."
