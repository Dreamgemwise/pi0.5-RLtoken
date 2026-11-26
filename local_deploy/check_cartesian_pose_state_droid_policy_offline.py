# ruff: noqa: PLC0415
"""Reload the ordinary Cartesian-pose-state DROID checkpoint on recorded episode 109.

The checker uses two recorded RGB images and the recorded Cartesian state.
It creates no robot, camera, policy socket, or RTC sampler. JAX follows the
execution environment unless --platform explicitly selects CPU or GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_NAME = "pi05_fr3_insert_cartesian_pose_state_droid_vision_full_action_full_language_lora_40k"
DATASET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
ASSETS_ROOT = "assets/pi05_fr3_cartesian_pose_state_droid_h15"
IMAGE_KEYS = ("observation.images.exterior_image_1_left", "observation.images.wrist_image_left")
POSE_NAMES = ["x", "y", "z", "quat_x", "quat_y", "quat_z", "quat_w", "gripper_position"]
POSE_UNITS = ["m"] * 3 + ["quaternion_xyzw"] * 4 + ["closed_fraction"]
ACTION_HORIZON = 15
ACTION_DIMENSIONS = 8


def require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metadata_equal(actual, expected) -> bool:
    if type(expected) is float:
        return type(actual) in (int, float) and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-8)
    return type(actual) is type(expected) and actual == expected


def validate_saved_contract(checkpoint: Path, dataset: Path, cfg, *, repo: Path = REPO_ROOT) -> dict:
    expected = cfg.policy_metadata
    contract = {
        "action_space": "absolute_cartesian_pose",
        "initialization_model": "pi05_droid",
        "rtc_enabled": False,
        "base_frame": "fr3_link0",
        "target_frame": "fr3_link8",
        "orientation": "quaternion_xyzw",
        "action_horizon": 15,
        "action_dim": 8,
        "wire_action_dim": 8,
        "model_action_dim": 32,
        "state_dim": 8,
        "observation_state": "cartesian_pose_plus_gripper",
        "dataset_observation_column": "observation.state",
        "state_layout": "xyz_quaternion_xyzw_gripper_closed_fraction",
        "state_base_frame": "fr3_link0",
        "state_target_frame": "fr3_link8",
        "state_position_units": "m",
        "state_orientation": "quaternion_xyzw",
        "state_pose_kind": "nominal_model_base_to_flange_fk",
        "state_gripper_convention": "closed_fraction",
        "policy_observation_pose_key": "observation/cartesian_pose",
        "policy_observation_gripper_key": "observation/gripper_position",
        "joint7_input_offset_rad": 0.0,
        "joint7_output_offset_rad": 0.0,
        "gripper_convention": "closed_fraction",
        "tool_transform_applied": False,
    }
    for key, value in contract.items():
        require(metadata_equal(expected.get(key), value), f"Wrong ordinary pose-state training contract: {key}")
    actual = json.loads((checkpoint / "assets/conversion_policy_metadata.json").read_text())
    for key, value in expected.items():
        require(key in actual and metadata_equal(actual[key], value), f"Checkpoint training metadata mismatch: {key}")
    commit = json.loads((checkpoint / "_CHECKPOINT_METADATA").read_text())
    require(bool(commit.get("commit_timestamp_nsecs")), "Checkpoint is not committed")
    require((checkpoint / "params/manifest.ocdbt").is_file(), "Checkpoint parameters are incomplete")
    require(cfg.data.repo_id == cfg.data.assets.asset_id == DATASET_ID, "Wrong pose-state normalization asset ID")
    assets = Path(cfg.data.assets.assets_dir)
    if not assets.is_absolute():
        assets = repo / assets
    require(
        assets.resolve() == (repo / ASSETS_ROOT).resolve(), "Expected the dedicated pose-state H15 normalization asset"
    )
    configured = assets / DATASET_ID
    saved = checkpoint / "assets" / DATASET_ID
    configured_stats = json.loads((configured / "norm_stats.json").read_text())["norm_stats"]
    saved_stats = json.loads((saved / "norm_stats.json").read_text())["norm_stats"]
    for stats in (configured_stats, saved_stats):
        require(set(stats) == {"state", "actions"}, "Expected Cartesian state and action normalization")
    for key in ("state", "actions"):
        for field in ("mean", "std", "q01", "q99"):
            a = np.asarray(configured_stats[key][field])
            b = np.asarray(saved_stats[key][field])
            require(
                a.shape == b.shape == (8,) and np.isfinite(a).all() and np.isfinite(b).all(),
                f"Invalid pose-state normalization: {key}.{field}",
            )
            require(np.array_equal(a, b), f"Checkpoint normalization differs: {key}.{field}")
    provenance = json.loads((configured / "norm_stats_provenance.json").read_text())
    digest = sha256(configured / "norm_stats.json")
    require(digest == provenance["norm_stats_sha256"], "Normalization provenance checksum mismatch")
    require(sha256(saved / "norm_stats.json") == digest, "Saved normalization checksum mismatch")
    for relative, field in (
        ("meta/info.json", "source_info_sha256"),
        ("meta/episodes.jsonl", "source_episodes_sha256"),
        ("conversion_report.json", "conversion_report_sha256"),
    ):
        require(
            sha256(dataset / relative) == provenance[field], f"Dataset differs from normalization source: {relative}"
        )
    provenance_contract = {
        "config_name": CONFIG_NAME,
        "action_space": "absolute_cartesian_pose",
        "observation_state": "cartesian_pose_plus_gripper",
        "dataset_observation_column": "observation.state",
        "state_layout": "xyz_quaternion_xyzw_gripper_closed_fraction",
        "state_dim": 8,
        "state_base_frame": "fr3_link0",
        "state_target_frame": "fr3_link8",
        "state_position_units": "m",
        "state_orientation": "quaternion_xyzw",
        "state_pose_kind": "nominal_model_base_to_flange_fk",
        "state_gripper_convention": "closed_fraction",
        "pose_kind": "nominal_model_base_to_flange_fk",
        "base_frame": "fr3_link0",
        "target_frame": "fr3_link8",
        "tool_transform_applied": False,
        "state_components": POSE_NAMES,
        "state_units": POSE_UNITS,
        "action_components": POSE_NAMES,
        "action_units": POSE_UNITS,
        "joint7_input_offset_rad": 0.0,
        "joint7_output_offset_rad": 0.0,
        "action_horizon": 15,
        "fps": 15.0,
        "episodes": 123,
        "state_vectors": 43210,
        "action_vectors_including_horizon_padding": 648150,
        "stat_dimensions": 8,
        "model_action_dimensions_after_padding": 32,
    }
    for key, value in provenance_contract.items():
        require(metadata_equal(provenance.get(key), value), f"Normalization convention mismatch: {key}")
    conversion = json.loads((dataset / "conversion_report.json").read_text())
    for key, value in {
        "action_space": "absolute_cartesian_pose",
        "base_frame": "fr3_link0",
        "target_frame": "fr3_link8",
        "position_units": "m",
        "tool_transform_applied": False,
        "orientation": "normalized quaternion xyzw with within-episode sign continuity",
        "action_rule": "action[t]=Cartesian state[t+1]; final action holds final state",
    }.items():
        require(metadata_equal(conversion.get(key), value), f"Wrong nominal base-to-flange conversion: {key}")
    require(
        provenance.get("conversion_pose_kind") == conversion.get("pose_kind"),
        "Normalization conversion pose kind differs",
    )
    return {
        "checkpoint_metadata": actual,
        "all_training_metadata_fields_match": True,
        "normalization_asset_id": DATASET_ID,
        "normalization_arrays_match_configured_asset": True,
        "configured_norm_stats_sha256": digest,
        "checkpoint_norm_stats_sha256": sha256(saved / "norm_stats.json"),
        "dataset_info_sha256": provenance["source_info_sha256"],
        "dataset_episodes_sha256": provenance["source_episodes_sha256"],
        "training_metadata_rtc_enabled": False,
    }


def validate_recorded_labels(poses: np.ndarray, actions: np.ndarray) -> None:
    require(
        poses.ndim == 2 and poses.shape[1:] == (8,) and len(poses) > 0 and actions.shape == poses.shape,
        "Expected nonempty Nx8 Cartesian pose observations and targets",
    )
    require(np.isfinite(poses).all() and np.isfinite(actions).all(), "Nonfinite recorded pose/target")
    require(
        np.array_equal(actions[:-1], poses[1:]) and np.array_equal(actions[-1], poses[-1]),
        "Cartesian labels must be next-frame poses with final hold",
    )
    require(np.all((poses[:, 7] >= 0) & (poses[:, 7] <= 1)), "Recorded gripper must be a closed fraction")
    quaternions = poses[:, 3:7].astype(np.float64)
    require(
        np.allclose(np.linalg.norm(quaternions, axis=1), 1, rtol=0, atol=1e-6),
        "Recorded pose quaternion is not unit length",
    )
    require(
        np.all(np.sum(quaternions[:-1] * quaternions[1:], axis=1) >= -1e-7),
        "Recorded pose quaternion sign continuity is broken",
    )


def pose_observation(pose: np.ndarray, exterior: np.ndarray, wrist: np.ndarray, prompt: str) -> dict:
    """Build the public pose input contract without joint preprocessing."""
    pose = np.asarray(pose, dtype=np.float32)
    require(pose.shape == (8,) and np.isfinite(pose).all(), "Expected a finite eight-channel Cartesian state")
    require(
        math.isclose(float(np.linalg.norm(pose[3:7])), 1.0, rel_tol=0, abs_tol=1e-6),
        "Input quaternion must be unit xyzw",
    )
    require(0 <= pose[7] <= 1, "Input gripper must be a closed fraction")
    for value in (exterior, wrist):
        require(
            value.dtype == np.uint8 and value.ndim == 3 and value.shape[-1] == 3, "Expected recorded RGB uint8 images"
        )
    require(isinstance(prompt, str) and bool(prompt.strip()), "Recorded task prompt is missing")
    return {
        "observation/exterior_image_1_left": exterior,
        "observation/wrist_image_left": wrist,
        "observation/cartesian_pose": pose[:7].copy(),
        "observation/gripper_position": pose[7:].copy(),
        "prompt": prompt,
    }


def recorded_observation(dataset: Path, episode: int, frame_index: int) -> tuple[dict, dict]:
    import av
    import pyarrow.parquet as pq

    dataset = dataset.resolve(strict=True)
    info = json.loads((dataset / "meta/info.json").read_text())
    require(
        (info["total_episodes"], info["total_frames"], info["fps"]) == (123, 43210, 15),
        "Unexpected Cartesian dataset size/frequency",
    )
    require(0 <= episode < info["total_episodes"], "Episode outside recorded dataset")
    relative = {"episode_chunk": episode // info["chunks_size"], "episode_index": episode}
    path = (dataset / info["data_path"].format(**relative)).resolve(strict=True)
    require(path.is_relative_to(dataset), "Parquet path escapes dataset")
    table = pq.read_table(path, columns=["observation.state", "action", "task_index"])
    poses = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    validate_recorded_labels(poses, actions)
    require(0 <= frame_index < len(poses), "Recorded frame outside episode")
    images, sources = {}, {}
    for key in IMAGE_KEYS:
        video = (dataset / info["video_path"].format(**relative, video_key=key)).resolve(strict=True)
        require(video.is_relative_to(dataset), "Video path escapes dataset")
        with av.open(str(video)) as container:
            for index, frame in enumerate(container.decode(video=0)):
                if index == frame_index:
                    images[key] = frame.to_ndarray(format="rgb24")
                    break
        require(key in images, f"Recorded frame missing from {video}")
        sources[key] = {
            "video": str(video),
            "shape": list(images[key].shape),
            "decoded_rgb_sha256": hashlib.sha256(images[key].tobytes()).hexdigest(),
        }
    tasks_path = dataset / "meta/tasks.jsonl"
    tasks = {
        int(row["task_index"]): row["task"]
        for row in (json.loads(line) for line in tasks_path.read_text().splitlines() if line.strip())
    }
    prompt = tasks[int(table["task_index"][frame_index].as_py())]
    observation = pose_observation(poses[frame_index], images[IMAGE_KEYS[0]], images[IMAGE_KEYS[1]], prompt)
    return observation, {
        "episode": episode,
        "frame": frame_index,
        "recorded_cartesian_state": poses[frame_index].tolist(),
        "policy_cartesian_pose": observation["observation/cartesian_pose"].tolist(),
        "policy_gripper_position": observation["observation/gripper_position"].tolist(),
        "next_recorded_cartesian_target": actions[frame_index].tolist(),
        "dataset_observation_column": "observation.state",
        "joint7_input_offset_rad": 0.0,
        "all_episode_next_cartesian_labels_verified": True,
        "recorded_quaternion_unit_length_and_sign_continuity_verified": True,
        "prompt": prompt,
        "tasks_sha256": sha256(tasks_path),
        "images": sources,
        "parquet": str(path),
        "parquet_sha256": sha256(path),
    }


def validate_inference_output(actions: np.ndarray) -> None:
    require(actions.shape == (ACTION_HORIZON, ACTION_DIMENSIONS), f"Ordinary output must be 15x8, got {actions.shape}")
    require(np.isfinite(actions).all(), "Ordinary output contains nonfinite targets")


def quaternion_metrics(actions: np.ndarray) -> dict:
    norms = np.linalg.norm(actions[:, 3:7].astype(np.float64), axis=1)
    return {
        "norm_min": float(norms.min()),
        "norm_mean": float(norms.mean()),
        "norm_max": float(norms.max()),
        "max_abs_norm_deviation_from_one": float(np.max(np.abs(norms - 1))),
        "near_zero_quaternions": int(np.count_nonzero(norms <= 1e-12)),
    }


def run(args: argparse.Namespace) -> dict:
    import jax

    from openpi import transforms
    from openpi.policies import policy_config
    from openpi.shared import normalize
    from openpi.training import config

    checkpoint = args.checkpoint.resolve(strict=True)
    dataset = args.dataset.resolve(strict=True)
    training = config.get_config(CONFIG_NAME)
    require(
        training.model.pi05 and training.model.action_horizon == 15 and training.model.action_dim == 32,
        "Expected pi05 H15/model32",
    )
    require(
        training.model.image_lora_rank == 0
        and training.model.paligemma_variant == "gemma_2b_lora"
        and training.model.action_expert_variant == "gemma_300m",
        "Expected full vision/action with language LoRA",
    )
    validation = validate_saved_contract(checkpoint, dataset, training)
    observation, source = recorded_observation(dataset, args.episode, args.frame)
    provenance = json.loads((REPO_ROOT / ASSETS_ROOT / DATASET_ID / "norm_stats_provenance.json").read_text())
    relative = str(Path(source["parquet"]).relative_to(dataset))
    require(
        source["parquet_sha256"] == provenance["source_parquet_sha256"][relative],
        "Recorded inference episode differs from normalization source",
    )
    data = training.data.create(training.assets_dirs, training.model)
    transformed = transforms.compose(data.data_transforms.inputs)(dict(observation))
    raw_state = np.asarray(transformed["state"])
    require(
        np.array_equal(raw_state, np.asarray(source["recorded_cartesian_state"], np.float32)),
        "Production pose input transform changed the recorded Cartesian state",
    )
    stats = normalize.load(checkpoint / "assets" / DATASET_ID)
    normalized = transforms.Normalize(stats, use_quantiles=data.use_quantile_norm)(transformed)
    require(
        np.asarray(normalized["state"]).shape == (8,) and np.isfinite(normalized["state"]).all(),
        "Invalid normalized pose input",
    )
    started = time.monotonic()
    policy = policy_config.create_trained_policy(training, checkpoint)
    load_ms = (time.monotonic() - started) * 1000
    started = time.monotonic()
    actions = np.asarray(policy.infer(observation)["actions"])
    inference_ms = (time.monotonic() - started) * 1000
    validate_inference_output(actions)
    return {
        "status": "passed",
        "checkpoint": str(checkpoint),
        "dataset": str(dataset),
        "training_config": CONFIG_NAME,
        "inference_config": CONFIG_NAME,
        **validation,
        "observation": source,
        "production_pose_input_transform_verified": True,
        "normalized_cartesian_state": np.asarray(normalized["state"]).tolist(),
        "normalization_uses_quantiles": data.use_quantile_norm,
        "inference_metadata": policy.metadata,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "model_loading_ms": load_ms,
        "ordinary_inference_ms_including_compile": inference_ms,
        "wire_action_shape": list(actions.shape),
        "physical_action_dimensions": 8,
        "gripper_channel_index": 7,
        "zero_padding_wire_channel_present": False,
        "all_targets_finite": True,
        "ordinary_cartesian_targets": actions.tolist(),
        "minimum_cartesian_target": actions.min(axis=0).tolist(),
        "maximum_cartesian_target": actions.max(axis=0).tolist(),
        "ordinary_quaternion": quaternion_metrics(actions),
        "quaternion_note": "Raw predictions preserved; finite smoke outputs verify compatibility, not task quality.",
        "robot_connections": 0,
        "camera_connections": 0,
        "robot_actions_sent": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "datasets" / DATASET_ID)
    parser.add_argument("--episode", type=int, default=109)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--platform", choices=("auto", "cpu", "gpu"), default="auto")
    args = parser.parse_args()
    if args.platform != "auto":
        os.environ["JAX_PLATFORMS"] = "cuda" if args.platform == "gpu" else "cpu"
    try:
        report = run(args)
    except Exception as error:
        report = {
            "status": "failed",
            "checkpoint": str(args.checkpoint),
            "error_type": type(error).__name__,
            "error": str(error),
            "robot_connections": 0,
            "camera_connections": 0,
            "robot_actions_sent": 0,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        raise SystemExit(1) from error
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
