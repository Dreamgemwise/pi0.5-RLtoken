# ruff: noqa: PLC0415
"""Strict FIRe seven-channel checkpoint reload on recorded images; no hardware IO."""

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

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_NAME = "pi05_fr3_fire_delta7_droid_vision_full_action_full_language_lora_40k"
DATASET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_fire_eef_delta7"
IMAGE_KEYS = ("observation.images.exterior_image_1_left", "observation.images.wrist_image_left")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def equal_metadata(saved, expected):
    if isinstance(expected, float):
        return type(saved) in (float, int) and math.isclose(saved, expected, rel_tol=0, abs_tol=1e-8)
    return type(saved) is type(expected) and saved == expected


def validate_saved_contract(checkpoint: Path, dataset: Path, cfg, *, repo=REPO_ROOT) -> dict:
    actual = json.loads((checkpoint / "assets/conversion_policy_metadata.json").read_text())
    for key, expected in cfg.policy_metadata.items():
        require(key in actual and equal_metadata(actual[key], expected), f"Saved FIRe metadata mismatch: {key}")
    for key, expected in {
        "action_space": "fire_eef_relative_pose_delta_gripper",
        "action_dim": 7,
        "wire_action_dim": 8,
        "model_action_dim": 32,
        "action_horizon": 15,
        "gripper_action_included": True,
        "last_output_padding_zero": True,
        "padding_dimensions_excluded_from_loss": True,
    }.items():
        require(equal_metadata(actual.get(key), expected), f"Expected 15x8 FIRe arm/gripper contract: {key}")
    require(actual["initialization_model"] == "pi05_droid", "Expected DROID initialization")
    commit = json.loads((checkpoint / "_CHECKPOINT_METADATA").read_text())
    require(bool(commit.get("commit_timestamp_nsecs")), "Checkpoint has not committed")
    require((checkpoint / "params/manifest.ocdbt").is_file(), "Checkpoint parameters missing")
    require(cfg.data.assets.asset_id == DATASET_ID, "Wrong normalization asset")
    configured = repo / cfg.data.assets.assets_dir / DATASET_ID
    saved = checkpoint / "assets" / DATASET_ID
    configured_stats = json.loads((configured / "norm_stats.json").read_text())["norm_stats"]
    saved_stats = json.loads((saved / "norm_stats.json").read_text())["norm_stats"]
    require(set(configured_stats) == set(saved_stats) == {"state", "actions"}, "Unexpected normalization entries")
    for name, dimension in [("state", 9), ("actions", 7)]:
        for field in ("mean", "std", "q01", "q99"):
            a, b = (np.asarray(value[name][field]) for value in [configured_stats, saved_stats])
            require(
                a.shape == b.shape == (dimension,) and np.isfinite(a).all() and np.isfinite(b).all(),
                f"Invalid normalization: {name}.{field}",
            )
            require(np.array_equal(a, b), f"Saved normalization differs: {name}.{field}")
    provenance = json.loads((configured / "norm_stats_provenance.json").read_text())
    digest = sha256(configured / "norm_stats.json")
    require(
        digest == provenance["norm_stats_sha256"] == sha256(saved / "norm_stats.json"), "Normalization SHA256 differs"
    )
    require(sha256(dataset / "meta/info.json") == provenance["source_info_sha256"], "Dataset metadata changed")
    require(
        sha256(dataset / "conversion_report.json") == provenance["conversion_report_sha256"],
        "Conversion source changed",
    )
    for key, expected in {
        "config_name": CONFIG_NAME,
        "action_horizon": 15,
        "action_dimensions": 7,
        "observation_dimensions": 9,
        "native_translation_scale_m": 0.05,
        "action_sequence_key": "target.eef_pose",
        "action_sequence_keys": ["target.eef_pose", "target.gripper_position"],
        "gripper_sequence_key": "target.gripper_position",
        "wire_action_dimensions": 8,
        "gripper_action_trained": True,
        "zero_padding_column": 7,
        "padding_dimensions_excluded_from_norm": True,
    }.items():
        require(provenance.get(key) == expected, f"Normalization contract differs: {key}")
    return {
        "all_config_metadata_fields_match": True,
        "checkpoint_metadata": actual,
        "normalization_arrays_match_configured_asset": True,
        "normalization_asset_id": DATASET_ID,
        "normalization_sha256": digest,
        "dataset_info_sha256": provenance["source_info_sha256"],
        "checkpoint_commit_timestamp_nsecs": commit["commit_timestamp_nsecs"],
    }


def recorded_observation(dataset: Path, episode: int | None, frame_index: int) -> tuple[dict, dict]:
    import av
    import pyarrow.parquet as pq

    info = json.loads((dataset / "meta/info.json").read_text())
    episodes = [json.loads(line) for line in (dataset / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
    origins = [
        json.loads(line) for line in (dataset / "meta/episode_origins.jsonl").read_text().splitlines() if line.strip()
    ]
    if episode is None:
        preferred = [item["episode_index"] for item in origins if item["source_episode_index"] == 109]
        episode = preferred[0] if preferred else episodes[0]["episode_index"]
    require(episode in {item["episode_index"] for item in episodes}, "Unknown converted episode")
    relative = {"episode_index": episode, "episode_chunk": episode // info["chunks_size"]}
    path_relative = info["data_path"].format(**relative)
    path = (dataset / path_relative).resolve(strict=True)
    require(path.is_relative_to(dataset), "Episode parquet escapes dataset")
    table = pq.read_table(path)
    require(0 <= frame_index < table.num_rows, "Frame outside recorded episode")
    state = np.asarray(table["observation.state"][frame_index].as_py(), np.float32)
    require(state.shape == (9,) and np.isfinite(state).all(), "Invalid recorded FIRe observation")
    images = {}
    sources = {}
    for key in IMAGE_KEYS:
        video = dataset / info["video_path"].format(**relative, video_key=key)
        with av.open(str(video)) as container:
            for index, frame in enumerate(container.decode(video=0)):
                if index == frame_index:
                    images[key] = frame.to_ndarray(format="rgb24")
                    break
        require(key in images, f"Missing recorded image frame: {video}")
        sources[key] = {"video": str(video), "shape": list(images[key].shape)}
    tasks = {
        int(row["task_index"]): row["task"]
        for row in map(json.loads, (dataset / "meta/tasks.jsonl").read_text().splitlines())
    }
    prompt = tasks[int(table["task_index"][frame_index].as_py())]
    observation = {
        "observation/state": state,
        "observation/images/left_view": images[IMAGE_KEYS[0]],
        "observation/wrist_view": images[IMAGE_KEYS[1]],
        "prompt": prompt,
    }
    return observation, {
        "episode": episode,
        "frame": frame_index,
        "recorded_state": state.tolist(),
        "original_episode": int(table["source.episode_index"][frame_index].as_py()),
        "original_frame": int(table["source.frame_index"][frame_index].as_py()),
        "raw_joint_state": table["observation.joint_state"][frame_index].as_py(),
        "recorded_next_pose": table["target.eef_pose"][frame_index].as_py(),
        "recorded_next_gripper": table["target.gripper_position"][frame_index].as_py(),
        "audit_action_si": table["action"][frame_index].as_py(),
        "prompt": prompt,
        "images": sources,
        "parquet_sha256": sha256(path),
        "parquet_relative": path_relative,
    }


def validate_prediction(actions: np.ndarray, anchor_pose: np.ndarray) -> np.ndarray:
    from openpi.policies.fr3_fire_policy import compose_relative_pose_si
    from openpi.policies.fr3_fire_policy import native_to_si_actions
    from openpi.policies.fr3_fire_policy import relative_pose_si
    from openpi.policies.fr3_fire_policy import si_to_native_actions

    require(
        actions.shape == (15, 8) and np.isfinite(actions).all(), "Expected finite 15x8 native FIRe arm/gripper output"
    )
    require(np.all(actions[:, 7] == 0), "FIRe wire channel eight must be exact zero padding")
    require(np.all((actions[:, 6] >= 0) & (actions[:, 6] <= 1)), "Gripper output must be a clipped closed fraction")
    arm = actions[:, :6]
    decoded = compose_relative_pose_si(anchor_pose, native_to_si_actions(arm))
    require(decoded.shape == (15, 7) and np.isfinite(decoded).all(), "Invalid decoded pose targets")
    require(
        np.allclose(np.linalg.norm(decoded[:, 3:7], axis=-1), 1, atol=1e-6, rtol=0), "Decoded quaternion is not unit"
    )
    recovered_si = relative_pose_si(anchor_pose, decoded)
    # Euler components may differ by full turns or equivalent branches. Compare
    # recovered translation and the reconstructed target rotations instead.
    require(
        np.allclose(si_to_native_actions(recovered_si)[:, :3], arm[:, :3], atol=1e-6, rtol=1e-6),
        "Native translation did not round-trip through the common anchor",
    )
    reconstructed = compose_relative_pose_si(anchor_pose, recovered_si)
    from openpi.policies.fr3_fire_policy import pose7_wxyz_to_matrix

    require(
        np.allclose(pose7_wxyz_to_matrix(reconstructed), pose7_wxyz_to_matrix(decoded), atol=1e-6, rtol=0),
        "Native orientation did not round-trip through the common anchor",
    )
    return decoded


def run(args) -> dict:
    from openpi.policies import policy_config
    from openpi.training import config

    checkpoint = args.checkpoint.resolve(strict=True)
    dataset = args.dataset.resolve(strict=True)
    cfg = config.get_config(CONFIG_NAME)
    validation = validate_saved_contract(checkpoint, dataset, cfg)
    observation, source = recorded_observation(dataset, args.episode, args.frame)
    provenance = json.loads(
        (REPO_ROOT / cfg.data.assets.assets_dir / DATASET_ID / "norm_stats_provenance.json").read_text()
    )
    require(
        provenance["source_parquet_sha256"][source["parquet_relative"]] == source["parquet_sha256"],
        "Recorded observation differs from normalization source",
    )
    started = time.monotonic()
    policy = policy_config.create_trained_policy(cfg, checkpoint)
    loading_ms = (time.monotonic() - started) * 1000
    started = time.monotonic()
    actions = np.asarray(policy.infer(observation)["actions"])
    inference_ms = (time.monotonic() - started) * 1000
    decoded = validate_prediction(actions, observation["observation/state"][:7])
    return dict(
        status="passed",
        checkpoint=str(checkpoint),
        dataset=str(dataset),
        config_name=CONFIG_NAME,
        **validation,
        observation=source,
        shape=list(actions.shape),
        all_targets_finite=True,
        decoded_absolute_pose_shape=list(decoded.shape),
        all_decoded_targets_finite=True,
        physical_action_dimensions=7,
        wire_action_dimensions=8,
        last_output_padding_zero=True,
        gripper_output_range=[float(actions[:, 6].min()), float(actions[:, 6].max())],
        gripper_output_clipped=True,
        common_anchor_round_trip_verified=True,
        first_native_action=actions[0].tolist(),
        first_decoded_absolute_target=decoded[0].tolist(),
        minimum_native_action=actions.min(axis=0).tolist(),
        maximum_native_action=actions.max(axis=0).tolist(),
        model_loading_ms=loading_ms,
        inference_ms_including_first_compile=inference_ms,
        robot_connections=0,
        camera_connections=0,
        robot_actions_sent=0,
        interpretation="Recorded-image contract/load/finite-output check; not insertion success or physical TCP calibration.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "datasets" / DATASET_ID)
    parser.add_argument("--episode", type=int, default=None)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run(args)
    except Exception as error:
        report = {
            "status": "failed",
            "error": str(error),
            "error_type": type(error).__name__,
            "checkpoint": str(args.checkpoint),
            "robot_connections": 0,
            "camera_connections": 0,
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
