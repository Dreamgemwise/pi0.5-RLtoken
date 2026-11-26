"""Load the selected policy and infer on synthetic observations without robot I/O."""
import argparse
import os
import time

import jax
import numpy as np

from openpi.policies import droid_policy, policy_config
from openpi.training import config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=os.environ.get("POLICY_CONFIG", "pi05_droid"))
    parser.add_argument("--checkpoint", default=os.environ.get("POLICY_DIR", "models/pi05_droid"))
    parser.add_argument("--prompt", default="Insert the red block into the green block")
    args = parser.parse_args()
    devices = jax.devices()
    print(f"JAX devices: {devices}", flush=True)
    if not any(device.platform == "gpu" for device in devices):
        raise RuntimeError("GPU required for this deployment check")
    start = time.monotonic()
    print(f"Config: {args.config}\nCheckpoint: {args.checkpoint}", flush=True)
    policy = policy_config.create_trained_policy(
        config.get_config(args.config), args.checkpoint
    )
    print(f"Policy loaded in {time.monotonic() - start:.1f}s", flush=True)
    observation = droid_policy.make_droid_example()
    observation["prompt"] = args.prompt
    for iteration in range(2):
        start = time.monotonic()
        result = policy.infer(observation)
        actions = result["actions"]
        assert actions.ndim == 2 and actions.shape[1] == 8, actions.shape
        assert np.isfinite(actions).all(), "Non-finite actions"
        print(
            f"Inference {iteration + 1}: shape={actions.shape}, "
            f"finite=True, elapsed={time.monotonic() - start:.3f}s",
            flush=True,
        )
    print("PASS: synthetic policy inference; no robot connection was opened", flush=True)


if __name__ == "__main__":
    main()
