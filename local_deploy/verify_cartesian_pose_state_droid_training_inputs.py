"""CPU audit of pose-state/pose-action DROID H15 training inputs.

By default this checks data, normalization, official-base provenance and the
production data loader. --check-model-shapes additionally audits abstract model
shapes/trainability. No complete model weights or GPU arrays are allocated.
"""

# Keep optional model/loader dependencies lazy so label/statistics tests stay light.
# ruff: noqa: PLC0415

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from compute_cartesian_pose_state_norm_stats import ASSETS_ROOT
from compute_cartesian_pose_state_norm_stats import CONFIG_NAME
from compute_cartesian_pose_state_norm_stats import DATASET_ID
from compute_cartesian_pose_state_norm_stats import compute_statistics
from compute_cartesian_pose_state_norm_stats import validate_metadata
from compute_cartesian_pose_state_norm_stats import validate_pose_targets
import numpy as np
from verify_cartesian_droid_training_inputs import IMAGE_KEYS
from verify_cartesian_droid_training_inputs import validate_cartesian_labels
from verify_cartesian_droid_training_inputs import validate_loss_mask
from verify_cartesian_droid_training_inputs import validate_pose_fk
from verify_cartesian_lora40k_inputs import audit_base_shapes
from verify_cartesian_lora40k_inputs import require
from verify_cartesian_lora40k_inputs import sha256
from verify_cartesian_vision_full40k_inputs import audit_trainable_scope


def validate_pose_repack(pose: np.ndarray, actions: np.ndarray, result: dict) -> None:
    require("observation/joint_position" not in result, "Pose observation must use an explicit Cartesian key")
    state = np.concatenate([result["observation/cartesian_pose"], result["observation/gripper_position"]])
    require(np.array_equal(state, pose), "Pose observation changed or J7 preprocessing was applied")
    require(np.array_equal(result["actions"], actions), "Absolute Cartesian targets changed")


def validate_normalization(norm: dict, expected: dict) -> None:
    require(set(norm) == {"state", "actions"}, "Expected pose-state and Cartesian-action normalization")
    for name in ("state", "actions"):
        for field in ("mean", "std", "q01", "q99"):
            actual = np.asarray(norm[name][field])
            target = np.asarray(getattr(expected[name], field))
            require(actual.shape == (8,) and np.isfinite(actual).all(), f"Invalid normalization {name}.{field}")
            require(
                np.array_equal(actual, target), f"Normalization is not computed from pose8/H15 targets: {name}.{field}"
            )


def validate_batch_state(actual: np.ndarray, expected: np.ndarray) -> float:
    """Check the exact float32 boundary used when JAX receives CPU batches."""
    require(actual.dtype == np.float32, "Production batch state must be float32")
    require(
        actual.shape == expected.shape and np.array_equal(actual, expected.astype(np.float32)),
        "CPU batch state differs from float32 normalized recorded pose",
    )
    return float(np.max(np.abs(actual.astype(np.float64) - expected)))


def audit_dataset(cfg, repo: Path) -> dict:
    from convert_dataset_to_cartesian import nominal_fk
    import pyarrow.parquet as pq

    from openpi.policies.fr3_cartesian_policy import FR3CartesianPoseStateRepack

    dataset = repo / "datasets" / DATASET_ID
    info_path = dataset / "meta/info.json"
    info = json.loads(info_path.read_text())
    conversion_path = dataset / "conversion_report.json"
    conversion = json.loads(conversion_path.read_text())
    validate_metadata(info, conversion)
    require(
        (info["total_episodes"], info["total_frames"], info["fps"]) == (123, 43210, 15),
        "Unexpected dataset size or cadence",
    )
    urdf = dataset / conversion["model_snapshot"]
    require(
        urdf.resolve().is_relative_to(dataset.resolve()) and sha256(urdf) == conversion["model_sha256"],
        "Nominal FK model snapshot differs",
    )
    stats = Path(cfg.data.assets.assets_dir)
    if not stats.is_absolute():
        stats = repo / stats
    stats /= cfg.data.assets.asset_id
    provenance = json.loads((stats / "norm_stats_provenance.json").read_text())
    require(
        sha256(stats / "norm_stats.json") == provenance["norm_stats_sha256"],
        "Pose-state normalization checksum mismatch",
    )
    # Recompute every statistic, including H15's repeated terminal future targets.
    expected_stats, expected_provenance = compute_statistics(dataset, cfg.model.action_horizon)
    for key, expected in expected_provenance.items():
        if key != "dataset":  # The data root differs between local and remote hosts.
            require(provenance.get(key) == expected, f"Unexpected pose-state normalization provenance: {key}")
    require(
        provenance["action_vectors_including_horizon_padding"] == 648150, "Expected all H15 targets including padding"
    )
    norm = json.loads((stats / "norm_stats.json").read_text())["norm_stats"]
    validate_normalization(norm, expected_stats)
    episodes = [json.loads(line) for line in (dataset / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
    parquet_hashes = {}
    frames = videos = 0
    max_position_error = max_rotation_error = 0.0
    repack = FR3CartesianPoseStateRepack()
    for episode in episodes:
        index = int(episode["episode_index"])
        relative = {"episode_index": index, "episode_chunk": index // info["chunks_size"]}
        path_relative = info["data_path"].format(**relative)
        path = dataset / path_relative
        require(path.resolve().is_relative_to(dataset.resolve()), "Cartesian parquet escapes dataset")
        parquet_hashes[path_relative] = sha256(path)
        table = pq.read_table(
            path, columns=["observation.state", "observation.joint_state", "action", "frame_index", "timestamp"]
        )
        pose = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        joints = np.asarray(table["observation.joint_state"].to_pylist(), dtype=np.float32)
        action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        length = int(episode["length"])
        validate_pose_targets(pose, action, length)
        validate_cartesian_labels(pose, joints, action, length)
        position_error, rotation_error = validate_pose_fk(pose, nominal_fk(urdf, joints[:, :7]))
        max_position_error = max(max_position_error, position_error)
        max_rotation_error = max(max_rotation_error, rotation_error)
        require(
            np.array_equal(table["frame_index"].to_numpy(), np.arange(length)),
            "Cartesian frame indices are discontinuous",
        )
        require(
            np.allclose(table["timestamp"].to_numpy(), np.arange(length) / 15, atol=1e-5, rtol=0),
            "Unexpected Cartesian timestamps",
        )
        # Omit joints entirely: a pose-state recipe must not depend on that column.
        sample = {
            "observation.state": pose[0].copy(),
            "action": action[:1].copy(),
            **{key: np.zeros((224, 224, 3), dtype=np.uint8) for key in IMAGE_KEYS},
        }
        validate_pose_repack(pose[0], action[:1], repack(sample))
        sample["observation.joint_state"] = np.full(8, 999, np.float32)
        validate_pose_repack(pose[0], action[:1], repack(sample))
        require(np.array_equal(sample["observation.state"], pose[0]), "Pose preprocessing mutated the dataset")
        for key in IMAGE_KEYS:
            video = dataset / info["video_path"].format(**relative, video_key=key)
            require(video.is_file() and video.stat().st_size > 0, f"Missing Cartesian video: {video}")
            videos += 1
        frames += length
    require(frames == 43210 and videos == 246, "Unexpected Cartesian totals")
    require(parquet_hashes == provenance["source_parquet_sha256"], "Normalization source manifest differs")
    return {
        "episodes": 123,
        "frames": frames,
        "videos": videos,
        "fps": 15,
        "all_next_cartesian_labels_verified": True,
        "final_actions_hold_last_pose": True,
        "all_nominal_fk_poses_verified": True,
        "nominal_fk_model_sha256": conversion["model_sha256"],
        "max_position_fk_error_m": max_position_error,
        "max_rotation_matrix_fk_error": max_rotation_error,
        "quaternion_unit_norm_and_sign_continuity_verified": True,
        "gripper_labels_preserved": True,
        "pose_state_column_verified": True,
        "joint_state_column_ignored_by_repack": True,
        "joint7_input_offset_rad": 0.0,
        "joint7_output_offset_rad": 0.0,
        "output_is_cartesian": True,
        "all_normalization_statistics_recomputed": True,
        "action_vectors_including_horizon_padding": 648150,
        "normalization_sha256": provenance["norm_stats_sha256"],
        "dataset_info_sha256": provenance["source_info_sha256"],
        "conversion_report_sha256": sha256(conversion_path),
        "parquet_sha256": parquet_hashes,
        "measured_historical_tcp_verified": False,
        "real_sensor_exposure_synchronization_verified": False,
    }


def audit_real_loader(cfg, repo: Path) -> dict:
    import jax
    import pyarrow.parquet as pq

    from openpi import transforms
    from openpi.training import data_loader

    data = cfg.data.create(cfg.assets_dirs, cfg.model)
    require(tuple(data.action_sequence_keys) == ("action",), "Expected absolute Cartesian target sequence")
    raw = data_loader.create_torch_dataset(data, cfg.model.action_horizon, cfg.model)
    first = raw[0]
    raw_action = np.asarray(first["action"], np.float32)
    raw_state = np.asarray(first["observation.state"], np.float32)
    require(raw_action.shape == (15, 8) and raw_state.shape == (8,), "Expected Cartesian H15 targets and pose8 state")
    dataset = repo / "datasets" / DATASET_ID
    info = json.loads((dataset / "meta/info.json").read_text())
    first_path = dataset / info["data_path"].format(episode_index=0, episode_chunk=0)
    recorded = pq.read_table(first_path, columns=["observation.state", "action"])
    require(
        np.array_equal(raw_state, np.asarray(recorded["observation.state"][0].as_py(), np.float32)),
        "Production loader changed recorded Cartesian state",
    )
    recorded_action = np.asarray(recorded["action"].to_pylist(), np.float32)
    require(np.array_equal(raw_action, recorded_action[:15]), "Production H15 targets differ from recorded next poses")
    # Inspect the actual configured repack + input transforms before normalization.
    unnormalized = transforms.compose((*data.repack_transforms.inputs, *data.data_transforms.inputs))(dict(first))
    require(
        np.array_equal(unnormalized["state"], raw_state), "Input transforms changed pose state or applied joint offsets"
    )
    require(np.array_equal(unnormalized["actions"], raw_action), "Input transforms changed absolute targets")
    terminal = raw[len(raw) - 1]
    terminal_pose = np.asarray(terminal["observation.state"], np.float32)
    require(
        np.array_equal(np.asarray(terminal["action"], np.float32), np.tile(terminal_pose, (15, 1))),
        "Terminal H15 padding must hold final pose",
    )
    transformed = data_loader.transform_dataset(raw, data)
    first_transformed = transformed[0]
    validate_loss_mask(np.asarray(first_transformed["action_loss_mask"]))
    validate_loss_mask(np.asarray(transformed[len(raw) - 1]["action_loss_mask"]), terminal=True)
    # Check normalized pose8 is precisely the configured statistic transform.
    expected = transforms.Normalize(data.norm_stats, use_quantiles=data.use_quantile_norm)({"state": raw_state.copy()})[
        "state"
    ]
    require(np.array_equal(first_transformed["state"][:8], expected), "Production state uses different normalization")
    require(not np.asarray(first_transformed["state"])[8:].any(), "Padded state coordinates must be zero")
    loader = data_loader.create_torch_data_loader(
        data, cfg.model, cfg.model.action_horizon, cfg.batch_size, shuffle=False, num_workers=0, num_batches=1
    )
    observation, actions = next(iter(loader))
    actions = np.asarray(jax.device_get(actions))
    state = np.asarray(jax.device_get(observation.state))
    mask = np.asarray(jax.device_get(observation.action_loss_mask))
    require(actions.shape == (8, 15, 32) and np.isfinite(actions).all(), "Invalid production Cartesian batch")
    require(mask.shape == actions.shape, "Batch mask differs")
    for row in mask:
        validate_loss_mask(row)
    require(
        state.shape == (8, 32) and np.isfinite(state).all() and not state[:, 8:].any(),
        "Invalid padded pose-state batch",
    )
    # Normalize uses float64 statistics. JAX's production batch has float32 state;
    # compare bit-for-bit after that required cast, without a numeric tolerance.
    cast_difference = validate_batch_state(state[0, :8], expected)
    require(not np.asarray(observation.image_masks["right_wrist_0_rgb"]).any(), "Missing third camera is not masked")
    return {
        "real_lerobot_batch_verified": True,
        "batch_actions_shape": list(actions.shape),
        "batch_state_shape": list(state.shape),
        "physical_loss_dimensions": 8,
        "wire_dimensions": 8,
        "terminal_padding_mask_verified": True,
        "absolute_cartesian_targets_verified": True,
        "dataset_observation_column": "observation.state",
        "normalized_pose_state_verified": True,
        "no_joint7_input_offset_verified": True,
        "normalized_batch_state_dtype": str(state.dtype),
        "exact_float32_state_cast_verified": True,
        "max_first_state_float64_to_float32_difference": cast_difference,
        "decoded_recorded_images": True,
        "third_image_mask_verified": True,
        "production_horizon_matches_recorded_targets": True,
    }


def verify(repo: Path, *, check_loader: bool = True, check_base: bool = True, check_model_shapes: bool = False) -> dict:
    from openpi.training import config

    os.environ["HF_LEROBOT_HOME"] = str(repo / "datasets")
    os.environ.setdefault("OPENPI_DATA_HOME", str(repo / ".cache/openpi"))
    os.environ.setdefault("HF_HOME", str(repo / "tmp/hf-home"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(repo / "tmp/hf-datasets"))
    os.chdir(repo)
    cfg = config.get_config(CONFIG_NAME)
    require(cfg.num_train_steps == 40000, "Expected 40k optimizer updates")
    require(
        (cfg.batch_size, cfg.gradient_accumulation_steps, cfg.fsdp_devices) == (8, 1, 1),
        "Expected batch8/accumulation1/one GPU",
    )
    require(
        cfg.ema_decay is None and not cfg.resume and not cfg.overwrite,
        "Expected fresh experiment without EMA/overwrite/resume",
    )
    require(
        cfg.model.pi05 and cfg.model.action_horizon == 15 and cfg.model.action_dim == 32, "Expected PI05 H15/model32"
    )
    require(
        cfg.model.paligemma_variant == "gemma_2b_lora" and cfg.model.action_expert_variant == "gemma_300m",
        "Expected language LoRA and complete action expert",
    )
    require(cfg.model.image_lora_rank == 0, "Expected full SigLIP with no visual adapters")
    require(
        (cfg.lr_schedule.warmup_steps, cfg.lr_schedule.decay_steps) == (2000, 40000),
        "Learning rate must cover 40k updates",
    )
    require(
        math.isclose(cfg.lr_schedule.peak_lr, 5e-5) and math.isclose(cfg.lr_schedule.decay_lr, 5e-6),
        "Unexpected learning rate endpoints",
    )
    require(
        isinstance(cfg.data, config.LeRobotFR3CartesianPoseStateDataConfig),
        "Expected explicit Cartesian-pose-state data transforms",
    )
    require(cfg.data.repo_id == cfg.data.assets.asset_id == DATASET_ID, "Unexpected dataset or asset ID")
    require(cfg.data.assets.assets_dir == ASSETS_ROOT, "Expected independent Cartesian pose-state H15 statistics")
    for key, expected in {
        "action_space": "absolute_cartesian_pose",
        "initialization_model": "pi05_droid",
        "rtc_enabled": False,
        "base_frame": "fr3_link0",
        "target_frame": "fr3_link8",
        "orientation": "quaternion_xyzw",
        "dataset_observation_column": "observation.state",
        "observation_state": "cartesian_pose_plus_gripper",
        "state_layout": "xyz_quaternion_xyzw_gripper_closed_fraction",
        "state_dim": 8,
        "state_base_frame": "fr3_link0",
        "state_target_frame": "fr3_link8",
        "state_position_units": "m",
        "state_orientation": "quaternion_xyzw",
        "state_pose_kind": "nominal_model_base_to_flange_fk",
        "state_gripper_convention": "closed_fraction",
        "policy_observation_pose_key": "observation/cartesian_pose",
        "policy_observation_gripper_key": "observation/gripper_position",
        "action_horizon": 15,
        "action_dim": 8,
        "joint7_input_offset_rad": 0.0,
        "joint7_output_offset_rad": 0.0,
        "gripper_convention": "closed_fraction",
    }.items():
        require(cfg.policy_metadata.get(key) == expected, f"Unexpected pose-state policy metadata: {key}")
    for name in ("policy_dt", "action_dt"):
        require(math.isclose(cfg.policy_metadata[name], 1 / 15, abs_tol=1e-8), f"Unexpected action clock: {name}")
    base = Path(cfg.weight_loader.params_path)
    if not base.is_absolute():
        base = repo / base
    require(
        base.resolve() == (repo / "models/pi05_droid/params").resolve(),
        "Expected original official DROID initialization",
    )
    base_report = {"official_base_verified": False}
    base_metadata = None
    if check_base:
        provenance = json.loads((base.parent / "base_provenance.json").read_text())
        require(
            provenance["model_id"] == "pi05_droid" and provenance["all_objects_checksum_verified"],
            "Official DROID provenance incomplete",
        )
        require(
            provenance["source_uri"] == "gs://openpi-assets/checkpoints/pi05_droid"
            and provenance.get("pinned_object_generations") is True,
            "Unexpected DROID source",
        )
        require(sha256(base / "_METADATA") == provenance["params_metadata_sha256"], "Base metadata checksum differs")
        base_metadata = json.loads((base / "_METADATA").read_text())
        base_report.update(official_base_verified=True, base_metadata_sha256=provenance["params_metadata_sha256"])
    scope_report = {}
    if check_model_shapes:
        import flax.nnx as nnx
        import flax.traverse_util
        import jax

        shape = jax.eval_shape(lambda: nnx.state(cfg.model.create(jax.random.key(cfg.seed))))
        flat = flax.traverse_util.flatten_dict(shape.to_pure_dict(), sep="/")
        trainable = flax.traverse_util.flatten_dict(shape.filter(cfg.trainable_filter).to_pure_dict(), sep="/")
        scope_report = audit_trainable_scope(flat, trainable)
        require(
            scope_report["trainable_parameters"] == 872771344 and scope_report["total_parameters"] == 3381303056,
            "Unexpected full-vision/full-action/language-LoRA scope",
        )
        if base_metadata is not None:
            base_report.update(audit_base_shapes(flat, base_metadata))
            require(
                base_report["base_parameter_leaves"] == 51 and base_report["newly_initialized_lora_leaves"] == 10,
                "Unexpected additions to original DROID",
            )
    return dict(
        status="passed" if check_base and check_loader else "partial",
        config=CONFIG_NAME,
        **scope_report,
        **base_report,
        **audit_dataset(cfg, repo),
        **(audit_real_loader(cfg, repo) if check_loader else {}),
        initializer=str(base),
        model_shapes_checked=check_model_shapes,
        strict_full_model_load_checked=False,
        model={
            "paligemma": cfg.model.paligemma_variant,
            "action_expert": cfg.model.action_expert_variant,
            "image_lora_rank": cfg.model.image_lora_rank,
            "action_horizon": cfg.model.action_horizon,
        },
        num_train_steps=cfg.num_train_steps,
        batch_size=cfg.batch_size,
        accumulation=cfg.gradient_accumulation_steps,
        robot_connections=0,
        camera_connections=0,
        gpu_training_started=False,
        real_loader_checked=check_loader,
        preflight_backend="cpu",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--skip-loader", action="store_true", help="Partial audit only; launch must check production loader"
    )
    parser.add_argument(
        "--skip-base", action="store_true", help="Partial local audit only; server must verify original DROID"
    )
    parser.add_argument(
        "--check-model-shapes",
        action="store_true",
        help="Additionally audit CPU abstract model shapes and trainability",
    )
    args = parser.parse_args()
    report = verify(
        args.repo_root.resolve(),
        check_loader=not args.skip_loader,
        check_base=not args.skip_base,
        check_model_shapes=args.check_model_shapes,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.report)
    print(json.dumps({key: value for key, value in report.items() if key != "parquet_sha256"}, indent=2))


if __name__ == "__main__":
    main()
