#!/usr/bin/env python3
"""Fixed-fixture/fixed-noise original or dense JAX reference, with no downloads.

Run each variant in a separate process. Outputs are physical, unnormalized
[N,50,8] Cartesian targets accepted by metrics.compare_archives. No cameras,
robot interfaces or policy servers are opened by this program.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import dataclasses
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlparse

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from local_deploy.base40k_quant import convert, fixtures  # noqa: E402


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checkpoint_contract(checkpoint: Path, variant: str) -> dict:
    checkpoint = checkpoint.resolve(strict=True)
    require(variant in {"original", "dense"}, "Expected original or dense variant")
    require(not (checkpoint / "model.safetensors").exists(), "Expected a JAX Orbax checkpoint")
    if variant == "original":
        convert.source_contract(checkpoint)
    else:
        report = json.loads((checkpoint / "lora_merge_report.json").read_text())
        require(report.get("complete") is True and report.get("source_arrays") == 61
                and report.get("output_arrays") == 51 and len(report.get("merged", [])) == 5,
                "Dense reference requires a complete five-group LoRA merge report")
        require(report.get("canonical_source_precision") == "bfloat16"
                and report.get("factor_precision") == "bfloat16_before_FP32_fold",
                "Dense reference requires canonical BF16 source/factors")
        _, names = convert.array_metadata(checkpoint)
        require(len(names) == 51 and not any("lora" in name for name in names), "Expected 51 dense JAX arrays")
        metadata = json.loads((checkpoint / "assets/conversion_policy_metadata.json").read_text())
        for key, expected in convert.EXPECTED.items():
            require(type(metadata.get(key)) is type(expected) and metadata[key] == expected,
                    f"Wrong dense source metadata: {key}")
        for key, expected in {"policy_dt": 1 / 15, "action_dt": 1 / 15,
                              "joint7_input_offset_rad": float(fixtures.JOINT7_INPUT_OFFSET_RAD),
                              "joint7_output_offset_rad": 0.0}.items():
            require(type(metadata.get(key)) in (float, int)
                    and math.isclose(metadata[key], expected, rel_tol=0, abs_tol=1e-8),
                    f"Wrong dense coordinate/clock: {key}")
        require((checkpoint / "assets" / fixtures.DATASET_ID / "norm_stats.json").is_file(),
                "Dense checkpoint normalization assets missing")
    result = {"checkpoint": str(checkpoint), "variant": variant,
              "policy_metadata_sha256": convert.sha256_file(checkpoint / "assets/conversion_policy_metadata.json"),
              "orbax_tree_metadata_sha256": convert.sha256_file(checkpoint / "params/_METADATA"),
              "normalization_sha256": convert.sha256_file(checkpoint / "assets" / fixtures.DATASET_ID / "norm_stats.json")}
    if variant == "dense":
        result["merge_report_sha256"] = convert.sha256_file(checkpoint / "lora_merge_report.json")
    return result


def reference_config(train_config, variant: str):
    """Retain all training input/output transforms; remove only folded adapters."""
    require(variant in {"original", "dense"}, "Expected original or dense variant")
    model = train_config.model
    require(train_config.name == fixtures.CONFIG_NAME, "Wrong base40k training configuration")
    require(model.pi05 and model.action_horizon == 50 and model.action_dim == 32
            and model.max_token_len == 200 and model.image_lora_rank == 0
            and model.paligemma_variant == "gemma_2b_lora" and model.action_expert_variant == "gemma_300m",
            "Expected pi05 base H50/token200 language-LoRA/full-vision/full-action model")
    metadata = train_config.policy_metadata or {}
    require(metadata.get("action_space") == "absolute_cartesian_pose"
            and metadata.get("action_dim") == 8 and metadata.get("initialization_model") == "pi05_base"
            and metadata.get("rtc_enabled") is False, "Wrong canonical Cartesian policy contract")
    if variant == "dense":
        train_config = dataclasses.replace(train_config, model=dataclasses.replace(model, paligemma_variant="gemma_2b"))
    return train_config


@contextmanager
def offline_downloads(download_module):
    """Resolve existing resources without invoking fsspec or mutating caches."""
    original = download_module.maybe_download
    receipts = []
    def cached_only(url, *, force_download=False, **_kwargs):
        require(not force_download, "Reference generation forbids forced downloads")
        parsed = urlparse(str(url))
        if not parsed.scheme:
            path = Path(url).expanduser().resolve(strict=True)
        else:
            root = Path(os.getenv("OPENPI_DATA_HOME", "~/.cache/openpi")).expanduser().resolve(strict=True)
            path = (root / parsed.netloc / parsed.path.strip("/")).resolve(strict=True)
            require(path.is_relative_to(root), "Cached resource escapes OPENPI_DATA_HOME")
        receipts.append({"requested": str(url), "local_path": str(path),
                         "sha256": convert.sha256_file(path) if path.is_file() else None})
        return path
    download_module.maybe_download = cached_only
    try:
        yield receipts
    finally:
        download_module.maybe_download = original


def load_policy(checkpoint: Path, variant: str, num_steps: int):
    for location in (REPO_ROOT / "packages/openpi-client/src", REPO_ROOT / "src"):
        sys.path.insert(0, str(location))
    import jax
    from openpi.policies import policy_config
    from openpi.shared import download
    from openpi.training import config
    require(Path(policy_config.__file__).resolve().is_relative_to(REPO_ROOT / "src"),
            "Reference must import canonical main-repository OpenPI, not the quantization vendor")
    selected = reference_config(config.get_config(fixtures.CONFIG_NAME), variant)
    start = time.perf_counter()
    with offline_downloads(download) as resources:
        policy = policy_config.create_trained_policy(selected, checkpoint,
                                                     sample_kwargs={"num_steps": num_steps})
    runtime = {"backend": jax.default_backend(), "jax_version": jax.__version__,
               "devices": [{"id": device.id, "platform": device.platform, "kind": device.device_kind}
                           for device in jax.devices()],
               "CUDA_VISIBLE_DEVICES": os.getenv("CUDA_VISIBLE_DEVICES"),
               "JAX_PLATFORMS": os.getenv("JAX_PLATFORMS"),
               "load_seconds": time.perf_counter() - start,
               "cached_resources": resources, "network_downloads": 0,
               "canonical_policy_config_file": str(Path(policy_config.__file__).resolve()),
               "canonical_policy_config_sha256": convert.sha256_file(policy_config.__file__),
               "numpy_version": np.__version__}
    details = {"name": selected.name, "pi05": selected.model.pi05, "action_horizon": selected.model.action_horizon,
               "model_action_dim": selected.model.action_dim, "physical_action_dim": 8,
               "max_token_len": selected.model.max_token_len, "dtype": selected.model.dtype,
               "paligemma_variant": selected.model.paligemma_variant,
               "action_expert_variant": selected.model.action_expert_variant,
               "image_lora_rank": selected.model.image_lora_rank, "num_denoising_steps": num_steps,
               "policy_metadata": selected.policy_metadata}
    return policy, details, runtime


def run_reference(checkpoint: Path, fixture_directory: Path, output: Path, *, variant: str,
                  num_steps: int = 10, expected_samples: int = 16) -> dict:
    require(isinstance(num_steps, int) and num_steps > 0, "Denoising steps must be positive")
    require(isinstance(expected_samples, int) and expected_samples > 0, "Expected sample count must be positive")
    checkpoint = Path(checkpoint).resolve(strict=True)
    fixture_directory = Path(fixture_directory).resolve(strict=True)
    output = Path(output).resolve()
    require(output.suffix == ".npz", "Output must be a .npz prediction archive")
    report_path = output.with_suffix(".report.json")
    require(not output.exists() and not report_path.exists(), "Refusing existing prediction archive or report")
    require(not output.is_relative_to(checkpoint) and not output.is_relative_to(fixture_directory),
            "Predictions must be outside the source checkpoint and fixture directories")
    checkpoint_report = checkpoint_contract(checkpoint, variant)
    samples = list(fixtures.iter_fixtures(fixture_directory, split="evaluation", verify_checksums=True))
    require(len(samples) == expected_samples, f"Expected {expected_samples} evaluation fixtures; got {len(samples)}")
    report = {"format": "base40k_jax_reference_v1", "variant": variant, "checkpoint": checkpoint_report,
              "fixtures": str(fixture_directory), "fixture_manifest_sha256": convert.sha256_file(fixture_directory / "manifest.json"),
              "output": str(output), "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "complete": False, "sample_count": len(samples), "completed_samples": 0, "samples": [],
              "fixed_noise": True, "rtc_enabled": False, "robot_connections": 0, "camera_connections": 0,
              "note": "Original/dense JAX reference only; compare separately against converted Torch and FP8 predictions."}
    output.parent.mkdir(parents=True, exist_ok=True)
    convert.json_write(report_path, report)
    started = time.perf_counter()
    try:
        policy, config, runtime = load_policy(checkpoint, variant, num_steps)
        report.update(config=config, runtime=runtime)
        predictions, ids, noise_hashes = [], [], []
        for index, (entry, sample) in enumerate(samples):
            noise = sample["noise"].copy()
            digest = fixtures.array_sha256(noise)
            require(digest == entry["noise_sha256"], "Fixed-noise fixture hash mismatch")
            observation = fixtures.observation_from_fixture(sample)
            begin = time.perf_counter()
            result = policy.infer(observation, noise=noise)
            action = np.asarray(result["actions"], dtype=np.float32)
            elapsed = time.perf_counter() - begin
            require(action.shape == (50, 8), f"Expected physical 50x8 policy output; got {action.shape}")
            require(fixtures.array_sha256(noise) == digest, "Policy mutated its fixed noise input")
            finite = bool(np.isfinite(action).all())
            predictions.append(action.copy()); ids.append(entry["id"]); noise_hashes.append(digest)
            report["samples"].append({"id": entry["id"], "noise_sha256": digest,
                                      "actions_sha256": fixtures.array_sha256(action), "all_finite": finite,
                                      "nonfinite_elements": int(np.count_nonzero(~np.isfinite(action))),
                                      "wall_seconds": elapsed, "first_call_includes_compilation": index == 0})
            report["completed_samples"] = index + 1
            convert.json_write(report_path, report)
            print(json.dumps({"event": "jax_reference_sample", "variant": variant, "id": entry["id"],
                              "seconds": elapsed, "all_finite": finite}), flush=True)
        actions = np.stack(predictions)
        temporary = output.with_suffix(".npz.tmp")
        with temporary.open("xb") as stream:
            np.savez_compressed(stream, actions=actions, fixture_ids=np.asarray(ids, dtype=np.str_),
                                noise_sha256=np.asarray(noise_hashes, dtype=np.str_))
        temporary.replace(output)
        report.update(complete=True, all_finite=bool(np.isfinite(actions).all()),
                      nonfinite_elements=int(np.count_nonzero(~np.isfinite(actions))),
                      actions_shape=list(actions.shape), actions_dtype=str(actions.dtype),
                      archive_sha256=convert.sha256_file(output), total_seconds=time.perf_counter() - started,
                      completed_at_utc=datetime.now(timezone.utc).isoformat())
        convert.json_write(report_path, report)
        require(report["all_finite"], "Nonfinite JAX predictions; archive/report retained for diagnosis")
        return report
    except Exception as error:
        report.update(error={"type": type(error).__name__, "message": str(error)},
                      total_seconds=time.perf_counter() - started)
        convert.json_write(report_path, report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New .npz prediction archive")
    parser.add_argument("--variant", choices=("original", "dense"), required=True)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--expected-samples", type=int, default=16)
    parser.add_argument("--platform", choices=("cpu", "cuda", "gpu"),
                        help="Optional JAX backend; use cuda for NVIDIA to avoid probing ROCm; otherwise retain environment")
    args = parser.parse_args()
    if args.platform:
        os.environ["JAX_PLATFORMS"] = args.platform
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    result = run_reference(args.checkpoint, args.fixtures, args.output, variant=args.variant,
                           num_steps=args.num_steps, expected_samples=args.expected_samples)
    print(json.dumps({"event": "jax_reference_complete", "output": str(args.output),
                      "variant": args.variant, "all_finite": result["all_finite"]}), flush=True)


if __name__ == "__main__":
    main()
