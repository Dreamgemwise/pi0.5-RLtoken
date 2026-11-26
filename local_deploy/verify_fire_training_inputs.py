# ruff: noqa: PLC0415
"""CPU preflight for DROID-initialized FIRe seven-channel SFT; no hardware IO."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# Keep standalone audits writable and isolated from the user's global cache.
os.environ.setdefault("HF_DATASETS_CACHE", str(Path(__file__).resolve().parents[1] / "tmp/hf-datasets-fire"))

import numpy as np
from verify_cartesian_lora40k_inputs import audit_base_shapes
from verify_cartesian_lora40k_inputs import require
from verify_cartesian_lora40k_inputs import sha256
from verify_cartesian_vision_full40k_inputs import audit_trainable_scope

CONFIG_NAME = "pi05_fr3_fire_delta7_droid_vision_full_action_full_language_lora_40k"
DATASET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_fire_eef_delta7"
IMAGE_KEYS = ("observation.images.exterior_image_1_left", "observation.images.wrist_image_left")


def validate_labels(state, target, target_gripper, action, *, episode="unknown") -> None:
    from openpi.policies.fr3_fire_policy import relative_pose_si

    require(state.ndim == 2 and state.shape[1] == 9 and len(state) > 0, f"Invalid state: {episode}")
    require(
        target.shape == (len(state), 7) and target_gripper.shape == (len(state), 1) and action.shape == (len(state), 8),
        f"Invalid actions: {episode}",
    )
    require(all(np.isfinite(v).all() for v in (state, target, target_gripper, action)), f"Nonfinite labels: {episode}")
    require(np.allclose(np.linalg.norm(state[:, 3:7], axis=-1), 1, atol=1e-6, rtol=0), "Nonunit quaternion")
    require(np.all(state[:, 7:] >= 0), "Negative derived finger opening")
    next_pose = np.concatenate([state[1:, :7], state[-1:, :7]])
    require(np.array_equal(target, next_pose), f"Target is not next absolute pose with terminal hold: {episode}")
    require(
        np.allclose(action[:, :6], relative_pose_si(state[:, :7], target), atol=1e-7, rtol=0),
        f"SI audit delta does not reproduce target: {episode}",
    )
    require(
        np.array_equal(action[:, 6:7], target_gripper) and not action[:, 7].any(),
        "Audit gripper/zero padding differs from future labels",
    )
    require(np.all((target_gripper >= 0) & (target_gripper <= 1)), "Gripper target outside closed-fraction range")


def audit_dataset(cfg, repo: Path) -> dict:
    import pyarrow.parquet as pq

    dataset = repo / "datasets" / DATASET_ID
    info_path = dataset / "meta/info.json"
    conversion_path = dataset / "conversion_report.json"
    info = json.loads(info_path.read_text())
    report = json.loads(conversion_path.read_text())
    require(
        0 < info["total_episodes"] <= 123 and 0 < info["total_frames"] <= 43210 and info["fps"] == 15,
        "Unexpected source/phase dataset size",
    )
    require(
        report["episodes"] == info["total_episodes"] and report["frames"] == info["total_frames"],
        "Conversion totals differ",
    )
    for key, expected in {
        "action_space": "eef_relative_pose_delta7_si",
        "training_target_column": "target.eef_pose",
        "training_gripper_target_column": "target.gripper_position",
        "training_action_sequence_keys": ["target.eef_pose", "target.gripper_position"],
        "action_dimensions_valid": 7,
        "action_dimensions_stored": 8,
        "zero_padding_column": 7,
        "base_frame": "fr3_link0",
        "target_frame": "fr3_link8",
        "tool_transform_applied": False,
        "historical_tcp_measured": False,
        "historical_force_available": False,
        "third_camera_available": False,
        "closed_candidate_is_successful_grasp": False,
        "source_files_unchanged": True,
    }.items():
        require(report.get(key) == expected, f"Conversion contract differs: {key}")
    require(
        report["phase"] == "all" and info["total_episodes"] == 123 and info["total_frames"] == 43210,
        "Expected all original 123 trajectories",
    )
    for name, dim in [("observation.state", 9), ("target.eef_pose", 7), ("target.gripper_position", 1), ("action", 8)]:
        require(info["features"][name]["shape"] == [dim], f"Unexpected dimensions: {name}")
    stats = repo / cfg.data.assets.assets_dir / DATASET_ID
    provenance = json.loads((stats / "norm_stats_provenance.json").read_text())
    for key, expected in {
        "config_name": CONFIG_NAME,
        "action_space": "eef_relative_pose_delta7_native",
        "action_dimensions": 7,
        "observation_dimensions": 9,
        "action_horizon": 15,
        "action_sequence_key": "target.eef_pose",
        "native_translation_scale_m": 0.05,
        "action_sequence_keys": ["target.eef_pose", "target.gripper_position"],
        "wire_action_dimensions": 8,
        "gripper_sequence_key": "target.gripper_position",
        "zero_padding_column": 7,
        "padding_dimensions_excluded_from_norm": True,
        "input_quaternion": "wxyz",
        "target_quaternion": "wxyz",
        "model_action_dimensions_after_padding": 32,
        "gripper_action_trained": True,
        "historical_force_available": False,
        "phase": report["phase"],
        "episodes": info["total_episodes"],
        "state_vectors": info["total_frames"],
    }.items():
        require(provenance.get(key) == expected, f"Normalization contract differs: {key}")
    for path, key in [
        (info_path, "source_info_sha256"),
        (conversion_path, "conversion_report_sha256"),
        (stats / "norm_stats.json", "norm_stats_sha256"),
    ]:
        require(sha256(path) == provenance[key], f"Source checksum differs: {key}")
    normalized = json.loads((stats / "norm_stats.json").read_text())["norm_stats"]
    require(set(normalized) == {"state", "actions"}, "Unexpected normalization features")
    for key, dimension in [("state", 9), ("actions", 7)]:
        for field in ("mean", "std", "q01", "q99"):
            value = np.asarray(normalized[key][field])
            require(value.shape == (dimension,) and np.isfinite(value).all(), f"Invalid {key}.{field}")
    episodes = [json.loads(line) for line in (dataset / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
    origins = [
        json.loads(line) for line in (dataset / "meta/episode_origins.jsonl").read_text().splitlines() if line.strip()
    ]
    require(len(episodes) == len(origins) == info["total_episodes"], "Origin list differs")
    hashes = {}
    frames = videos = valid = padded = 0
    for index, (episode, origin) in enumerate(zip(episodes, origins, strict=True)):
        require(episode["episode_index"] == origin["episode_index"] == index, "Discontinuous episode indices")
        relative = {"episode_index": index, "episode_chunk": index // info["chunks_size"]}
        rel = info["data_path"].format(**relative)
        path = dataset / rel
        require(path.resolve().is_relative_to(dataset.resolve()), "Parquet escapes dataset")
        digest = sha256(path)
        require(provenance["source_parquet_sha256"].get(rel) == digest, "Parquet checksum differs")
        hashes[rel] = digest
        table = pq.read_table(path)
        state = np.asarray(table["observation.state"].to_pylist(), np.float32)
        target = np.asarray(table["target.eef_pose"].to_pylist(), np.float32)
        target_gripper = np.asarray(table["target.gripper_position"].to_pylist(), np.float32)
        action = np.asarray(table["action"].to_pylist(), np.float32)
        validate_labels(state, target, target_gripper, action, episode=index)
        n = len(state)
        require(n == episode["length"] == origin["length"], "Episode length differs")
        require(np.array_equal(table["frame_index"].to_numpy(), np.arange(n)), "Discontinuous frame index")
        require(np.array_equal(table["episode_index"].to_numpy(), np.full(n, index)), "Episode column differs")
        require(np.array_equal(table["index"].to_numpy(), np.arange(frames, frames + n)), "Global row index differs")
        require(
            np.allclose(table["timestamp"].to_numpy(), np.arange(n) / 15, atol=1e-5, rtol=0),
            "Nominal timestamps differ",
        )
        require(
            np.array_equal(
                table["source.frame_index"].to_numpy(),
                np.arange(origin["source_frame_start"], origin["source_frame_stop_exclusive"]),
            ),
            "Video/source frame origin differs",
        )
        require(
            not table["observation.force_available"].to_numpy().any()
            and not table["observation.tcp_measured"].to_numpy().any(),
            "Historical measurements fabricated",
        )
        if report["phase"] == "closed":
            require(table["phase.gripper_closed_candidate"].to_numpy().all(), "Open-gripper row in closed phase")
        joints = np.asarray(table["observation.joint_state"].to_pylist(), np.float32)
        next_gripper = np.concatenate([joints[1:, 7:8], joints[-1:, 7:8]])
        require(np.array_equal(target_gripper, next_gripper), "Gripper supervision is not next recorded closure")
        expected_finger = 0.04 * (1 - joints[:, 7])
        require(
            np.allclose(state[:, 7:], expected_finger[:, None], atol=1e-8, rtol=0), "Derived finger opening differs"
        )
        for key in IMAGE_KEYS:
            video = dataset / info["video_path"].format(**relative, video_key=key)
            require(video.is_file() and video.stat().st_size > 0, f"Missing recorded view: {video}")
            videos += 1
        valid += int((np.arange(n)[:, None] + np.arange(15)[None, :] < n).sum())
        padded += n * 15 - int((np.arange(n)[:, None] + np.arange(15)[None, :] < n).sum())
        frames += n
    require(frames == info["total_frames"] and videos == info["total_videos"] == 2 * len(episodes), "Totals differ")
    require(set(hashes) == set(provenance["source_parquet_sha256"]), "Normalization manifest differs")
    require(
        provenance["valid_action_vectors"] == valid and provenance["padded_action_vectors"] == padded,
        "Horizon padding statistics differ",
    )
    return {
        "phase": report["phase"],
        "episodes": len(episodes),
        "frames": frames,
        "videos": videos,
        "quaternion_order": "wxyz",
        "pose_frame": "nominal_fr3_link8_not_measured_tcp",
        "source_indices_verified": True,
        "all_next_absolute_poses_verified": True,
        "all_pose_delta_gripper_audit_labels_verified": True,
        "normalization_sha256": provenance["norm_stats_sha256"],
        "source_parquet_sha256": hashes,
        "historical_force_recorded": False,
        "third_camera_recorded": False,
    }


def audit_real_loader(cfg, repo: Path) -> dict:
    """Run production LeRobot sampling/transforms and a real CPU batch."""
    import jax

    from openpi.policies.fr3_fire_policy import FR3FIReRepack
    from openpi.policies.fr3_fire_policy import relative_pose_si
    from openpi.policies.fr3_fire_policy import si_to_native_actions
    from openpi.training import data_loader

    os.environ["HF_LEROBOT_HOME"] = str(repo / "datasets")
    data = cfg.data.create(cfg.assets_dirs, cfg.model)
    raw = data_loader.create_torch_dataset(data, cfg.model.action_horizon, cfg.model)
    first = raw[0]
    require(np.asarray(first["target.eef_pose"]).shape == (15, 7), "LeRobot did not sample absolute future poses")
    require(
        np.asarray(first["target.gripper_position"]).shape == (15, 1),
        "LeRobot did not sample matching future gripper targets",
    )
    repacked = FR3FIReRepack()(first)
    pose_actions = si_to_native_actions(
        relative_pose_si(np.asarray(first["observation.state"])[:7], np.asarray(first["target.eef_pose"]))
    ).astype(np.float32)
    expected = np.concatenate([pose_actions, np.asarray(first["target.gripper_position"], np.float32)], axis=-1)
    require(
        np.allclose(repacked["actions"], expected, atol=1e-6, rtol=1e-6),
        "Production repack differs from anchored labels",
    )
    require(
        np.array_equal(first["target.eef_pose_is_pad"], first["target.gripper_position_is_pad"]),
        "Pose and gripper future rows have different validity",
    )
    transformed = data_loader.transform_dataset(raw, data)
    tail = transformed[len(raw) - 1]
    mask = np.asarray(tail["action_loss_mask"])
    require(
        mask.shape == (15, 32) and mask[0, :7].all() and not mask[1:].any() and not mask[:, 7:].any(),
        "Terminal future rows or unused action dimensions are not masked",
    )
    loader = data_loader.create_torch_data_loader(
        data,
        cfg.model,
        cfg.model.action_horizon,
        cfg.batch_size,
        shuffle=False,
        num_workers=0,
        num_batches=1,
    )
    observation, actions = next(iter(loader))
    actions = np.asarray(jax.device_get(actions))
    loss_mask = np.asarray(jax.device_get(observation.action_loss_mask))
    require(actions.shape == (8, 15, 32) and np.isfinite(actions).all(), "Invalid real batch")
    require(
        loss_mask.shape == actions.shape and not loss_mask[:, :, 7:].any(),
        "Mask includes nonphysical action dimensions",
    )
    require(loss_mask[:, :, :7].all(), "The first real batch unexpectedly masks a physical dimension")
    require(np.asarray(observation.state).shape == (8, 32), "Input state was not padded to model dimensions")
    require(not np.asarray(observation.image_masks["right_wrist_0_rgb"]).any(), "Absent third image must be masked")
    return {
        "real_lerobot_batch_verified": True,
        "batch_actions_shape": list(actions.shape),
        "physical_loss_dimensions": 7,
        "wire_dimensions": 8,
        "wire_zero_pad_index": 7,
        "terminal_padding_mask_verified": True,
        "shared_observation_anchor_verified": True,
        "third_image_mask_verified": True,
        "decoded_recorded_images": True,
    }


def verify(repo: Path, *, check_loader: bool = True) -> dict:
    import flax.nnx as nnx
    import flax.traverse_util
    import jax

    from openpi.training import config

    os.chdir(repo)
    os.environ["HF_LEROBOT_HOME"] = str(repo / "datasets")
    cfg = config.get_config(CONFIG_NAME)
    require(
        (cfg.batch_size, cfg.gradient_accumulation_steps, cfg.num_train_steps) == (8, 1, 40000),
        "Unexpected update/batch budget",
    )
    require(not cfg.resume and not cfg.overwrite and cfg.ema_decay is None, "Expected fresh non-EMA experiment")
    require(
        cfg.model.pi05 and cfg.model.action_horizon == 15 and cfg.model.action_dim == 32,
        "DROID horizon/model dimensions differ",
    )
    require(
        cfg.model.paligemma_variant == "gemma_2b_lora"
        and cfg.model.action_expert_variant == "gemma_300m"
        and cfg.model.image_lora_rank == 0,
        "Expected full vision/action and language-only LoRA",
    )
    require((cfg.lr_schedule.warmup_steps, cfg.lr_schedule.decay_steps) == (2000, 40000), "Unexpected LR schedule")
    require(
        math.isclose(cfg.lr_schedule.peak_lr, 5e-5) and math.isclose(cfg.lr_schedule.decay_lr, 5e-6),
        "Unexpected LR endpoints",
    )
    require(isinstance(cfg.data, config.LeRobotFR3FIReDataConfig), "Wrong FIRe data factory")
    require(cfg.data.repo_id == cfg.data.assets.asset_id == DATASET_ID, "Wrong FIRe dataset")
    require(
        cfg.policy_metadata["initialization_model"] == "pi05_droid" and cfg.policy_metadata["action_dim"] == 7,
        "Wrong DROID initializer or physical action dimensions",
    )
    for key, expected in {
        "action_space": "fire_eef_relative_pose_delta_gripper",
        "wire_action_dim": 8,
        "last_output_padding_zero": True,
        "padding_dimensions_excluded_from_loss": True,
        "gripper_action_included": True,
        "action_horizon": 15,
        "dataset_phase": "all",
    }.items():
        require(cfg.policy_metadata.get(key) == expected, f"Unexpected wire/training metadata: {key}")
    shape = jax.eval_shape(lambda: nnx.state(cfg.model.create(jax.random.key(cfg.seed))))
    flat = flax.traverse_util.flatten_dict(shape.to_pure_dict(), sep="/")
    trainable = flax.traverse_util.flatten_dict(shape.filter(cfg.trainable_filter).to_pure_dict(), sep="/")
    scope = audit_trainable_scope(flat, trainable)
    require(scope["trainable_parameters"] == 872771344, "Unexpected trainable parameter scope")
    base = repo / cfg.weight_loader.params_path
    require(base.resolve() == (repo / "models/pi05_droid/params").resolve(), "Initializer is not official DROID")
    provenance = json.loads((base.parent / "base_provenance.json").read_text())
    require(
        provenance["model_id"] == "pi05_droid" and provenance["all_objects_checksum_verified"],
        "DROID provenance not verified",
    )
    require(provenance["source_uri"] == "gs://openpi-assets/checkpoints/pi05_droid", "Wrong official source")
    require(sha256(base / "_METADATA") == provenance["params_metadata_sha256"], "DROID metadata checksum differs")
    base_report = audit_base_shapes(flat, json.loads((base / "_METADATA").read_text()))
    data_contract = cfg.data.create(cfg.assets_dirs, cfg.model)
    require(
        tuple(data_contract.action_sequence_keys) == ("target.eef_pose", "target.gripper_position"),
        "LeRobot must sample pose and gripper targets on the same future clock",
    )
    return dict(
        status="passed",
        config=CONFIG_NAME,
        **scope,
        **base_report,
        **audit_dataset(cfg, repo),
        **(audit_real_loader(cfg, repo) if check_loader else {}),
        initializer=str(base),
        action_horizon=15,
        model_action_dimensions=32,
        physical_action_dimensions=7,
        wire_action_dimensions=8,
        real_loader_checked=check_loader,
        robot_connections=0,
        camera_connections=0,
        preflight_backend=jax.default_backend(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--skip-loader", action="store_true", help="Only for partial local audits; server launch must check loader"
    )
    args = parser.parse_args()
    report = verify(args.repo_root.resolve(), check_loader=not args.skip_loader)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "source_parquet_sha256"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
