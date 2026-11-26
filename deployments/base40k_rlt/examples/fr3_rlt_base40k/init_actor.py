"""Create a fresh, source-bound zero-residual Base40k Actor/learner on CPU.

This initializes an optimizer and an untrained critic. No VLA is loaded and
no training update, robot connection, or device/camera acquisition is made.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from examples.fr3_rlt_base40k.contract import CONFIG_NAME, ROOT, owned_path, sha256, source_fingerprint

TOKEN_FORMAT = "fr3_base40k_h50_rlt_token_v1"


def checkpoint_source(checkpoint: Path) -> dict:
    checkpoint = Path(checkpoint).resolve(strict=True)
    metadata = json.loads((checkpoint / "assets/conversion_policy_metadata.json").read_text())
    if (metadata.get("initialization_model") != "pi05_base"
            or metadata.get("action_horizon") != 50 or metadata.get("action_dim") != 8
            or metadata.get("training_recipe") != "cartesian_flange_vision_full_action_full_language_lora_40k"
            or metadata.get("optimizer_updates") != 40000):
        raise ValueError("Actor initialization requires the owned Base40k H50 checkpoint")
    return source_fingerprint(checkpoint)


def token_identity(token_checkpoint: Path, expected_source: dict) -> dict:
    """Read only token identity; serving separately validates its parameter tree."""
    with np.load(token_checkpoint, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["__metadata__"]))
        if (metadata.get("format") != TOKEN_FORMAT
                or metadata.get("source") != expected_source
                or metadata.get("sft_frozen") is not True or metadata.get("rlt_alpha") != 0.0
                or type(metadata.get("steps")) is not int or metadata["steps"] < 1
                or metadata.get("feature_kind") != "post_transformer_image_prefix"
                or metadata.get("image_only") is not True):
            raise ValueError("Token must be a trained token bound to this Base40k source")
        config = metadata.get("config", {})
        if (config.get("input_dim") != 2048 or config.get("embed_dim") != 2048
                or config.get("num_rl_tokens") != 1):
            raise ValueError("Base40k Actor requires the one-token 2048-dimensional encoder")
    return {"rlt_source_id": expected_source["id"], "rlt_token_id": sha256(token_checkpoint)}


def initialize(token_checkpoint: Path, output: Path, *, checkpoint: Path | None = None,
               max_residual_m: float = .003, seed: int = 42, learning_rate: float = 3e-4) -> dict:
    output = owned_path(output, root=ROOT)
    if output.exists():
        raise ValueError("Actor initialization never overwrites an existing output directory")
    owned_checkpoint = (ROOT / "checkpoints/base40k/39999").resolve(strict=True)
    checkpoint = Path(checkpoint or owned_checkpoint).resolve(strict=True)
    if checkpoint != owned_checkpoint:
        raise ValueError("Actor initialization only accepts deployment-owned Base40k weights")
    token_checkpoint = Path(token_checkpoint).resolve(strict=True)
    if not token_checkpoint.is_relative_to((ROOT / "checkpoints").resolve()):
        raise ValueError("Actor token checkpoint must belong to this deployment")
    source = checkpoint_source(checkpoint)
    contract = token_identity(token_checkpoint, source)
    # Set before importing the learner's JAX dependency in this CLI process.
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    from examples.fr3_rlt_base40k.actor import ActorConfig
    from examples.fr3_rlt_base40k.learn import RLTTrainer

    config = ActorConfig(seed=seed, max_residual_m=max_residual_m)
    with jax.default_device(jax.devices("cpu")[0]):
        trainer = RLTTrainer(config, contract=contract, learning_rate=learning_rate)
        reference = np.tile(np.array([.5, .15, .25, 0, 0, 0, 1, .5], np.float32), (50, 1))
        generated = trainer.policy.predict(np.zeros(2048, np.float32), np.zeros(30, np.float32), reference)
        if not np.array_equal(generated, reference) or trainer.step != 0:
            raise RuntimeError("Fresh Actor must preserve every Base target exactly at update zero")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.initialize-", dir=output.parent))
        try:
            trainer.save(temporary)
            (temporary / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
            report = {"format": "fr3_base40k_h50_actor_initialization_v1", "contract": contract,
                      "source": source, "token_checkpoint": str(token_checkpoint),
                      "actor_version": 0, "learner_updates": 0, "untrained_zero_policy": True,
                      "zero_residual_exact_baseline": True, "action_horizon": 50,
                      "runtime_device": "cpu", "token_parameters_loaded": False,
                      "robot_connected": False, "camera_connected": False,
                      "output": str(output.resolve())}
            (temporary / "initialization.json").write_text(json.dumps(report, indent=2) + "\n")
            # Atomic creation reserves the destination; no existing Actor or learner can be replaced.
            output.mkdir(exist_ok=False)
            for path in temporary.iterdir():
                os.link(path, output / path.name)
        finally:
            shutil.rmtree(temporary)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--token-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints/rlt_actor/base40k_h50_v1")
    parser.add_argument("--max-residual-m", type=float, default=.003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    args = parser.parse_args()
    print(json.dumps(initialize(args.token_checkpoint, args.output, max_residual_m=args.max_residual_m,
                                seed=args.seed, learning_rate=args.learning_rate), indent=2))


if __name__ == "__main__":
    main()
