"""Validate a Cartesian checkpoint and infer on recorded data without robot IO."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import av
import numpy as np
import pyarrow.parquet as pq

from openpi.policies import policy_config
from openpi.policies.fr3_cartesian_policy import model_joint_state
from openpi.shared import normalize
from openpi.training import config


CONFIG_NAME = "pi05_fr3_insert_cartesian_flange_server"
DATASET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE_KEYS = (
    "observation.images.exterior_image_1_left",
    "observation.images.wrist_image_left",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_saved_contract(checkpoint: Path, dataset: Path, cfg) -> dict:
    """Run strict checks here: generic policy loader guards joint policies only."""
    metadata_path = checkpoint / "assets/conversion_policy_metadata.json"
    actual = json.loads(metadata_path.read_text())
    expected = cfg.policy_metadata
    # Compare every declared recipe/coordinate field, not just the action name.
    for key, value in expected.items():
        if key not in actual:
            raise ValueError(f"Checkpoint metadata missing {key}")
        saved = actual[key]
        if isinstance(value, float):
            valid = isinstance(saved, (float, int)) and math.isclose(saved, value, rel_tol=0, abs_tol=1e-8)
        else:
            valid = type(saved) is type(value) and saved == value
        if not valid:
            raise ValueError(f"Checkpoint metadata mismatch for {key}: saved={saved!r}, expected={value!r}")
    if actual["action_space"] != "absolute_cartesian_pose" or actual["rtc_enabled"]:
        raise ValueError("Expected ordinary Cartesian sampling without RTC")
    if not (checkpoint / "params/manifest.ocdbt").is_file():
        raise ValueError("Checkpoint does not contain completed JAX parameters")
    asset_id = cfg.data.assets.asset_id
    if asset_id != DATASET_ID:
        raise ValueError("Unexpected normalization asset ID")
    configured_assets = Path(cfg.data.assets.assets_dir)
    if not configured_assets.is_absolute():
        configured_assets = REPO_ROOT / configured_assets
    configured_dir = configured_assets / asset_id
    checkpoint_dir = checkpoint / "assets" / asset_id
    configured = normalize.load(configured_dir)
    saved = normalize.load(checkpoint_dir)
    if set(configured) != {"state", "actions"} or set(saved) != set(configured):
        raise ValueError("Expected state/actions normalization entries")
    for key in ("state", "actions"):
        for field in ("mean", "std", "q01", "q99"):
            expected_array = getattr(configured[key], field)
            saved_array = getattr(saved[key], field)
            if expected_array is None or saved_array is None:
                raise ValueError(f"Missing quantile normalization: {key}.{field}")
            expected_array = np.asarray(expected_array)
            saved_array = np.asarray(saved_array)
            if expected_array.shape != (8,) or not np.isfinite(expected_array).all():
                raise ValueError(f"Invalid configured normalization: {key}.{field}")
            if not np.array_equal(saved_array, expected_array):
                raise ValueError(f"Checkpoint normalization differs from configured asset: {key}.{field}")
    provenance = json.loads((configured_dir / "norm_stats_provenance.json").read_text())
    if provenance["norm_stats_sha256"] != _sha256(configured_dir / "norm_stats.json"):
        raise ValueError("Configured normalization checksum differs from its provenance")
    if provenance["source_info_sha256"] != _sha256(dataset / "meta/info.json"):
        raise ValueError("Recorded dataset metadata differs from normalization source")
    for key, value in {
        "action_space": "absolute_cartesian_pose",
        "base_frame": "fr3_link0",
        "target_frame": "fr3_link8",
        "dataset_observation_column": "observation.joint_state",
        "action_horizon": 50,
    }.items():
        if provenance.get(key) != value:
            raise ValueError(f"Normalization provenance mismatch for {key}")
    return {
        "checkpoint_metadata": actual,
        "all_config_metadata_fields_match": True,
        "normalization_asset_id": asset_id,
        "normalization_arrays_match_configured_asset": True,
        "checkpoint_norm_stats_sha256": _sha256(checkpoint_dir / "norm_stats.json"),
        "configured_norm_stats_sha256": _sha256(configured_dir / "norm_stats.json"),
        "dataset_info_sha256": _sha256(dataset / "meta/info.json"),
    }


def recorded_observation(dataset: Path, episode: int, frame_index: int, prompt: str | None) -> tuple[dict, dict]:
    info = json.loads((dataset / "meta/info.json").read_text())
    relative = {"episode_chunk": episode // info["chunks_size"], "episode_index": episode}
    parquet = (dataset / info["data_path"].format(**relative)).resolve(strict=True)
    if not parquet.is_relative_to(dataset):
        raise ValueError("Dataset parquet path escapes dataset")
    table = pq.read_table(parquet)
    if not 0 <= frame_index < table.num_rows:
        raise ValueError(f"Frame {frame_index} outside episode with {table.num_rows} rows")
    joint_state = np.asarray(table["observation.joint_state"][frame_index].as_py(), dtype=np.float32)
    observed = model_joint_state(joint_state)
    images = {}
    image_sources = {}
    for key in IMAGE_KEYS:
        video = dataset / info["video_path"].format(**relative, video_key=key)
        with av.open(str(video)) as container:
            for index, frame in enumerate(container.decode(video=0)):
                if index == frame_index:
                    images[key] = frame.to_ndarray(format="rgb24")
                    break
        if key not in images:
            raise ValueError(f"Recorded image frame {frame_index} is missing: {video}")
        image_sources[key] = {"video": str(video), "shape": list(images[key].shape)}
    if prompt is None:
        tasks = {
            int(row["task_index"]): row["task"]
            for row in map(json.loads, (dataset / "meta/tasks.jsonl").read_text().splitlines())
        }
        prompt = tasks[int(table["task_index"][frame_index].as_py())]
    observation = {
        "observation/exterior_image_1_left": images[IMAGE_KEYS[0]],
        "observation/wrist_image_left": images[IMAGE_KEYS[1]],
        "observation/joint_position": observed[:7],
        "observation/gripper_position": observed[7:],
        "prompt": prompt,
        "action_space": "absolute_cartesian_pose",
    }
    source = {
        "episode": episode,
        "frame": frame_index,
        "raw_joint_state": joint_state.tolist(),
        "model_joint_observation": observed.tolist(),
        "recorded_cartesian_state": table["observation.state"][frame_index].as_py(),
        "recorded_action_target": table["action"][frame_index].as_py(),
        "prompt": prompt,
        "images": image_sources,
    }
    return observation, source


def run(args: argparse.Namespace) -> dict:
    checkpoint = args.checkpoint.resolve(strict=True)
    dataset = args.dataset.resolve(strict=True)
    config_name = getattr(args, "config", CONFIG_NAME)
    cfg = config.get_config(config_name)
    validation = validate_saved_contract(checkpoint, dataset, cfg)
    observation, source = recorded_observation(dataset, args.episode, args.frame, args.prompt)
    start = time.monotonic()
    policy = policy_config.create_trained_policy(cfg, checkpoint)
    loading_ms = (time.monotonic() - start) * 1000
    start = time.monotonic()
    result = policy.infer(observation)
    inference_ms = (time.monotonic() - start) * 1000
    actions = np.asarray(result["actions"])
    if actions.shape != (50, 8):
        raise ValueError(f"Expected 50x8 Cartesian targets, got {actions.shape}")
    if not np.isfinite(actions).all():
        raise ValueError("Cartesian policy returned nonfinite targets")
    norms = np.linalg.norm(actions[:, 3:7].astype(np.float64), axis=1)
    return {
        "status": "passed",
        "checkpoint": str(checkpoint),
        "dataset": str(dataset),
        "config_name": config_name,
        **validation,
        "observation": source,
        "policy_metadata": policy.metadata,
        "shape": list(actions.shape),
        "all_targets_finite": True,
        "model_loading_ms": loading_ms,
        "inference_ms_including_first_compile": inference_ms,
        "first_cartesian_target": actions[0].tolist(),
        "minimum_cartesian_target": actions.min(axis=0).tolist(),
        "maximum_cartesian_target": actions.max(axis=0).tolist(),
        "predicted_quaternion_norm": {
            "min": float(norms.min()),
            "mean": float(norms.mean()),
            "median": float(np.median(norms)),
            "max": float(norms.max()),
            "max_abs_deviation_from_one": float(np.max(np.abs(norms - 1))),
        },
        "quaternion_note": "Raw model quaternion norms are reported, not forced to one or graded for an early checkpoint.",
        "robot_connections": 0,
        "rtc_enabled": False,
        "quality_assessment": "Checks checkpoint compatibility and finite inference; does not establish task success or deployment readiness.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG_NAME)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "datasets" / DATASET_ID)
    parser.add_argument("--episode", type=int, default=109)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run(args)
    except Exception as exc:
        report = {
            "status": "failed",
            "checkpoint": str(args.checkpoint),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "robot_connections": 0,
            "rtc_enabled": False,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise SystemExit(1) from exc
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
