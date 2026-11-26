# ruff: noqa: PLC0415
"""Strict checkpoint reload for the DROID-initialized absolute Cartesian H15 experiment.

Uses recorded images and measured joints only. No robot or camera connection.
Training metadata is checked against the training config (RTC disabled), then
the matching RTC parameter tree is used for ordinary and guided inference.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_NAME = "pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k"
RTC_CONFIG_NAME = CONFIG_NAME + "_rtc"
DATASET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
IMAGE_KEYS = ("observation.images.exterior_image_1_left", "observation.images.wrist_image_left")
JOINT7_INPUT_OFFSET_RAD = np.float32(np.pi / 4)
ACTION_HORIZON = 15
ACTION_DIMENSIONS = 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for data in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def metadata_equal(saved, expected) -> bool:
    if isinstance(expected, float):
        return type(saved) in (int, float) and math.isclose(saved, expected, rel_tol=0, abs_tol=1e-8)
    return type(saved) is type(expected) and saved == expected


def validate_saved_contract(checkpoint: Path, dataset: Path, cfg, *, repo: Path = REPO_ROOT) -> dict:
    expected = cfg.policy_metadata
    require(
        expected["action_space"] == "absolute_cartesian_pose" and expected["rtc_enabled"] is False,
        "Validate saved metadata against the ordinary training config, not its RTC sampler",
    )
    require(expected.get("initialization_model") == "pi05_droid", "Expected the official DROID initializer")
    require(
        expected.get("action_horizon") == ACTION_HORIZON and expected.get("action_dim") == ACTION_DIMENSIONS,
        "Expected 15x8 absolute Cartesian targets, with the eighth channel controlling the gripper",
    )
    require(
        metadata_equal(expected.get("joint7_input_offset_rad"), float(JOINT7_INPUT_OFFSET_RAD))
        and metadata_equal(expected.get("joint7_output_offset_rad"), 0.0)
        and expected.get("gripper_convention") == "closed_fraction"
        and expected.get("base_frame") == "fr3_link0"
        and expected.get("target_frame") == "fr3_link8"
        and expected.get("orientation") == "quaternion_xyzw"
        and expected.get("dataset_observation_column") == "observation.joint_state",
        "Expected raw joint inputs and base-to-flange xyz/quaternion-xyzw/closed-fraction targets",
    )
    actual = json.loads((checkpoint / "assets/conversion_policy_metadata.json").read_text())
    for key, value in expected.items():
        require(key in actual and metadata_equal(actual[key], value), f"Checkpoint training metadata mismatch: {key}")
    commit = json.loads((checkpoint / "_CHECKPOINT_METADATA").read_text())
    require(bool(commit.get("commit_timestamp_nsecs")), "Checkpoint is not committed")
    require((checkpoint / "params/manifest.ocdbt").is_file(), "Checkpoint parameters are incomplete")
    asset_id = cfg.data.assets.asset_id
    require(asset_id == DATASET_ID and cfg.data.repo_id == DATASET_ID, "Wrong Cartesian normalization asset")
    assets = Path(cfg.data.assets.assets_dir)
    if not assets.is_absolute():
        assets = repo / assets
    require(
        assets.resolve() == (repo / "assets/pi05_fr3_cartesian_droid_h15").resolve(),
        "Expected the dedicated DROID H15 Cartesian normalization asset",
    )
    configured = assets / asset_id
    saved = checkpoint / "assets" / asset_id
    configured_stats = json.loads((configured / "norm_stats.json").read_text())
    saved_stats = json.loads((saved / "norm_stats.json").read_text())
    require(set(configured_stats["norm_stats"]) == {"state", "actions"}, "Invalid normalization features")
    require(set(saved_stats["norm_stats"]) == {"state", "actions"}, "Invalid saved normalization features")
    for key in ("state", "actions"):
        for field in ("mean", "std", "q01", "q99"):
            a = np.asarray(configured_stats["norm_stats"][key][field])
            b = np.asarray(saved_stats["norm_stats"][key][field])
            require(
                a.shape == (8,) and b.shape == (8,) and np.isfinite(a).all() and np.isfinite(b).all(),
                f"Invalid Cartesian normalization: {key}.{field}",
            )
            require(np.array_equal(a, b), f"Checkpoint normalization differs: {key}.{field}")
    provenance = json.loads((configured / "norm_stats_provenance.json").read_text())
    digest = sha256(configured / "norm_stats.json")
    require(provenance["norm_stats_sha256"] == digest, "Normalization provenance checksum mismatch")
    require(sha256(saved / "norm_stats.json") == digest, "Saved normalization checksum mismatch")
    require(
        sha256(dataset / "meta/info.json") == provenance["source_info_sha256"],
        "Dataset metadata differs from normalization source",
    )
    for key, value in {
        "config_name": CONFIG_NAME,
        "action_space": "absolute_cartesian_pose",
        "base_frame": "fr3_link0",
        "target_frame": "fr3_link8",
        "dataset_observation_column": "observation.joint_state",
        "joint7_input_offset_rad": float(JOINT7_INPUT_OFFSET_RAD),
        "joint7_output_offset_rad": 0.0,
        "action_horizon": ACTION_HORIZON,
        "fps": 15.0,
        "episodes": 123,
        "state_vectors": 43210,
        "action_vectors_including_horizon_padding": 43210 * ACTION_HORIZON,
        "stat_dimensions": ACTION_DIMENSIONS,
        "model_action_dimensions_after_padding": 32,
        "action_units": ["m"] * 3 + ["quaternion_xyzw"] * 4 + ["closed_fraction"],
    }.items():
        require(metadata_equal(provenance.get(key), value), f"Normalization convention mismatch: {key}")
    conversion_path = dataset / "conversion_report.json"
    require(sha256(conversion_path) == provenance["conversion_report_sha256"], "Cartesian conversion report differs from normalization source")
    conversion = json.loads(conversion_path.read_text())
    require(
        conversion.get("action_space") == "absolute_cartesian_pose"
        and conversion.get("base_frame") == "fr3_link0"
        and conversion.get("target_frame") == "fr3_link8"
        and conversion.get("position_units") == "m"
        and conversion.get("original_joint_state_column") == "observation.joint_state"
        and conversion.get("tool_transform_applied") is False
        and conversion.get("orientation") == "normalized quaternion xyzw with within-episode sign continuity",
        "Dataset must contain absolute base-to-flange xyz/quaternion-xyzw targets with original joint observations",
    )
    return {
        "checkpoint_metadata": actual,
        "all_training_metadata_fields_match": True,
        "normalization_asset_id": asset_id,
        "normalization_arrays_match_configured_asset": True,
        "configured_norm_stats_sha256": digest,
        "checkpoint_norm_stats_sha256": sha256(saved / "norm_stats.json"),
        "dataset_info_sha256": provenance["source_info_sha256"],
        "training_metadata_rtc_enabled": False,
    }


def observed_joint_state(raw_state: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw_state, dtype=np.float32)
    require(raw.shape == (8,) and np.isfinite(raw).all(), "Invalid raw joint observation")
    observed = raw.copy()
    observed[6] -= JOINT7_INPUT_OFFSET_RAD
    return observed


def validate_recorded_labels(joints: np.ndarray, poses: np.ndarray, actions: np.ndarray) -> None:
    require(
        joints.ndim == 2 and joints.shape[1:] == (8,) and len(joints) > 0
        and poses.shape == joints.shape == actions.shape,
        "Expected Nx8 raw joint observations, Cartesian states and targets",
    )
    require(np.isfinite(joints).all() and np.isfinite(poses).all() and np.isfinite(actions).all(), "Nonfinite recorded state/target")
    require(np.array_equal(actions[:-1], poses[1:]) and np.array_equal(actions[-1], poses[-1]),
            "Cartesian labels must be next-frame poses with final hold")
    require(np.array_equal(poses[:, 7], joints[:, 7]), "Cartesian gripper differs from raw joint observation")
    require(np.all((joints[:, 7] >= 0) & (joints[:, 7] <= 1)), "Recorded gripper must be a closed fraction")
    for name, values in (("state", poses), ("target", actions)):
        quaternions = values[:, 3:7].astype(np.float64)
        require(np.allclose(np.linalg.norm(quaternions, axis=1), 1, rtol=0, atol=1e-6),
                f"Recorded {name} quaternion is not unit length")
        require(np.all(np.sum(quaternions[:-1] * quaternions[1:], axis=1) >= -1e-7),
                f"Recorded {name} quaternion sign continuity is broken")


def recorded_observation(dataset: Path, episode: int, frame_index: int) -> tuple[dict, dict]:
    import av
    import pyarrow.parquet as pq

    info = json.loads((dataset / "meta/info.json").read_text())
    require(
        (info["total_episodes"], info["total_frames"], info["fps"]) == (123, 43210, 15),
        "Unexpected Cartesian dataset size/frequency",
    )
    require(episode >= 0, "Episode must be nonnegative")
    relative = {"episode_chunk": episode // info["chunks_size"], "episode_index": episode}
    path = (dataset / info["data_path"].format(**relative)).resolve(strict=True)
    require(path.is_relative_to(dataset), "Parquet path escapes dataset")
    table = pq.read_table(path)
    joints = np.asarray(table["observation.joint_state"].to_pylist(), dtype=np.float32)
    poses = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    validate_recorded_labels(joints, poses, actions)
    require(0 <= frame_index < len(joints), "Recorded frame outside episode")
    raw = joints[frame_index].copy()
    observed = observed_joint_state(raw)
    images = {}
    sources = {}
    for key in IMAGE_KEYS:
        video = dataset / info["video_path"].format(**relative, video_key=key)
        with av.open(str(video)) as container:
            for index, frame in enumerate(container.decode(video=0)):
                if index == frame_index:
                    images[key] = frame.to_ndarray(format="rgb24")
                    break
        require(key in images, f"Recorded frame missing from {video}")
        sources[key] = {"video": str(video), "shape": list(images[key].shape)}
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
    return observation, {
        "episode": episode,
        "frame": frame_index,
        "raw_joint_state": raw.tolist(),
        "model_joint_observation": observed.tolist(),
        "recorded_cartesian_state": poses[frame_index].tolist(),
        "next_recorded_cartesian_target": actions[frame_index].tolist(),
        "all_episode_next_cartesian_labels_verified": True,
        "recorded_quaternion_unit_length_and_sign_continuity_verified": True,
        "prompt": prompt,
        "images": sources,
        "parquet_sha256": sha256(path),
    }


def validate_inference_outputs(ordinary: np.ndarray, guided: np.ndarray) -> None:
    for name, value in (("ordinary", ordinary), ("RTC guided", guided)):
        require(
            value.shape == (ACTION_HORIZON, ACTION_DIMENSIONS),
            f"{name} output must be 15x8, got {value.shape}",
        )
        require(np.isfinite(value).all(), f"{name} output contains nonfinite targets")


def quaternion_metrics(actions: np.ndarray) -> dict:
    """Report raw predictions without changing or grading an early checkpoint."""
    quaternions = actions[:, 3:7].astype(np.float64)
    norms = np.linalg.norm(quaternions, axis=1)
    valid = norms > 1e-12
    adjacent_valid = valid[:-1] & valid[1:]
    dots = np.sum(quaternions[:-1][adjacent_valid] * quaternions[1:][adjacent_valid], axis=1)
    dots /= norms[:-1][adjacent_valid] * norms[1:][adjacent_valid]
    return dict(norm_min=float(norms.min()), norm_mean=float(norms.mean()), norm_max=float(norms.max()),
                max_abs_norm_deviation_from_one=float(np.max(np.abs(norms - 1))),
                near_zero_quaternions=int(np.count_nonzero(~valid)),
                minimum_adjacent_normalized_dot=float(dots.min()) if len(dots) else None,
                adjacent_negative_dot_count=int(np.count_nonzero(dots < 0)))


def run(args: argparse.Namespace) -> dict:
    from openpi.models.pi0_config import Pi0Config
    from openpi.policies import policy_config
    from openpi.rtc.config import RTCConfig
    from openpi.training import config

    checkpoint = args.checkpoint.resolve(strict=True)
    dataset = args.dataset.resolve(strict=True)
    training = config.get_config(CONFIG_NAME)
    rtc = config.get_config(RTC_CONFIG_NAME)
    require(training.model.action_horizon == ACTION_HORIZON, "Training horizon must be 15")
    require(
        training.model.pi05 and training.model.image_lora_rank == 0
        and training.model.paligemma_variant == "gemma_2b_lora"
        and training.model.action_expert_variant == "gemma_300m",
        "Expected full vision/action with language-only LoRA",
    )
    for field in dataclasses.fields(Pi0Config):
        require(
            getattr(training.model, field.name) == getattr(rtc.model, field.name),
            f"RTC model parameter configuration differs: {field.name}",
        )
    validation = validate_saved_contract(checkpoint, dataset, training)
    observation, source = recorded_observation(dataset, args.episode, args.frame)
    configured_assets = Path(training.data.assets.assets_dir)
    if not configured_assets.is_absolute():
        configured_assets = REPO_ROOT / configured_assets
    provenance = json.loads((configured_assets / DATASET_ID / "norm_stats_provenance.json").read_text())
    info = json.loads((dataset / "meta/info.json").read_text())
    relative = info["data_path"].format(episode_chunk=args.episode // info["chunks_size"], episode_index=args.episode)
    require(
        source["parquet_sha256"] == provenance["source_parquet_sha256"][relative],
        "Recorded inference episode differs from normalization source",
    )
    started = time.monotonic()
    policy = policy_config.create_trained_policy(rtc, checkpoint, sample_kwargs=RTCConfig().sample_kwargs())
    load_ms = (time.monotonic() - started) * 1000
    started = time.monotonic()
    ordinary = np.asarray(policy.infer({**observation, "enable_rtc": False})["actions"])
    ordinary_ms = (time.monotonic() - started) * 1000
    started = time.monotonic()
    guided = np.asarray(
        policy.infer(
            {
                **observation,
                "prev_action_chunk": np.repeat(
                    np.asarray(source["recorded_cartesian_state"], np.float32)[None], ACTION_HORIZON, axis=0
                ),
                "inference_delay": 2,
                "execute_horizon": 8,
                "enable_rtc": True,
                "mask_prefix_delay": False,
                "max_guidance_weight": 0.3,
            }
        )["actions"]
    )
    guided_ms = (time.monotonic() - started) * 1000
    validate_inference_outputs(ordinary, guided)
    return dict(
        status="passed",
        checkpoint=str(checkpoint),
        dataset=str(dataset),
        training_config=CONFIG_NAME,
        inference_config=RTC_CONFIG_NAME,
        **validation,
        observation=source,
        inference_metadata=policy.metadata,
        model_loading_ms=load_ms,
        without_previous_shape=list(ordinary.shape),
        with_previous_shape=list(guided.shape),
        ordinary_inference_ms_including_compile=ordinary_ms,
        guided_inference_ms_including_compile=guided_ms,
        all_targets_finite=True,
        wire_action_shape=[ACTION_HORIZON, ACTION_DIMENSIONS],
        physical_action_dimensions=ACTION_DIMENSIONS,
        gripper_channel_index=7,
        zero_padding_wire_channel_present=False,
        first_ordinary_cartesian_target=ordinary[0].tolist(),
        first_guided_cartesian_target=guided[0].tolist(),
        minimum_guided_cartesian_target=guided.min(axis=0).tolist(),
        maximum_guided_cartesian_target=guided.max(axis=0).tolist(),
        ordinary_quaternion=quaternion_metrics(ordinary),
        guided_quaternion=quaternion_metrics(guided),
        quaternion_note="Raw predictions reported without normalization; smoke checks compatibility, not task quality.",
        robot_connections=0,
        camera_connections=0,
        robot_actions_sent=0,
        quality_assessment="Checks saved training contract and recorded-image inference, not insertion success.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "datasets" / DATASET_ID)
    parser.add_argument("--episode", type=int, default=109)
    parser.add_argument("--frame", type=int, default=0)
    args = parser.parse_args()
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
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise SystemExit(1) from error
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
