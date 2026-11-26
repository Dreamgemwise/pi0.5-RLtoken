"""CPU-only audit: absolute-Cartesian DROID H15, full vision/action, language LoRA.

The model is created abstractly with eval_shape. No GPU arrays, robot, camera,
policy sockets or full base-model tensors are loaded.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

from verify_cartesian_lora40k_inputs import audit_base_shapes, require, sha256
from verify_cartesian_vision_full40k_inputs import audit_trainable_scope


CONFIG_NAME = "pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k"
DATASET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
IMAGE_KEYS = (
    "observation.images.exterior_image_1_left",
    "observation.images.wrist_image_left",
)


def validate_cartesian_labels(pose: np.ndarray, joints: np.ndarray, action: np.ndarray, length: int) -> None:
    require(length > 0 and pose.shape == joints.shape == action.shape == (length, 8), "Expected N×8 Cartesian pose/joint observation/action")
    require(all(np.isfinite(value).all() for value in (pose, joints, action)), "Cartesian data contains nonfinite values")
    require(np.array_equal(action[:-1], pose[1:]), "Actions are not the next recorded Cartesian pose")
    require(np.array_equal(action[-1], pose[-1]), "Final action must hold the last Cartesian pose")
    require(np.array_equal(pose[:, 7], joints[:, 7]), "Gripper changed during Cartesian conversion")
    require(np.all((pose[:, 7] >= 0) & (pose[:, 7] <= 1)), "Gripper is not a closed fraction")
    require(np.allclose(np.linalg.norm(pose[:, 3:7], axis=1), 1, atol=1e-6, rtol=0), "Cartesian quaternion is not unit xyzw")
    require(np.all(np.sum(pose[:-1, 3:7] * pose[1:, 3:7], axis=1) >= 0), "Adjacent quaternion signs are discontinuous")


def validate_pose_fk(pose: np.ndarray, transforms: np.ndarray) -> tuple[float, float]:
    from scipy.spatial.transform import Rotation

    require(transforms.shape == (len(pose), 4, 4) and np.isfinite(transforms).all(), "Invalid nominal FK transforms")
    position_error = float(np.max(np.abs(transforms[:, :3, 3] - pose[:, :3])))
    rotation_error = float(np.max(np.abs(transforms[:, :3, :3] - Rotation.from_quat(pose[:, 3:7]).as_matrix())))
    require(position_error < 1e-6 and rotation_error < 1e-6, "Recorded pose differs from nominal raw-hardware-joint FK")
    return position_error, rotation_error


def audit_dataset(cfg, repo: Path) -> dict:
    import pyarrow.parquet as pq

    from convert_dataset_to_cartesian import nominal_fk
    from openpi.policies.fr3_cartesian_policy import FR3CartesianRepack, POSE_NAMES, model_joint_state

    dataset = repo / "datasets" / DATASET_ID
    info_path = dataset / "meta/info.json"
    info = json.loads(info_path.read_text())
    require((info["total_episodes"], info["total_frames"], info["fps"]) == (123, 43210, 15), "Unexpected dataset size or cadence")
    require(info["features"]["action"]["names"] == list(POSE_NAMES), "Expected xyz/quaternion_xyzw/gripper action columns")
    conversion_path = dataset / "conversion_report.json"
    conversion = json.loads(conversion_path.read_text())
    for key, expected in {
        "action_space": "absolute_cartesian_pose", "base_frame": "fr3_link0", "target_frame": "fr3_link8",
        "orientation": "normalized quaternion xyzw with within-episode sign continuity", "tool_transform_applied": False,
        "input_joint_convention": "raw hardware radians; no model joint7 offset",
        "episodes": 123, "frames": 43210, "original_joint_state_column": "observation.joint_state",
        "action_rule": "action[t]=Cartesian state[t+1]; final action holds final state",
    }.items():
        require(conversion.get(key) == expected, f"Unexpected Cartesian conversion convention: {key}")
    urdf = dataset / conversion["model_snapshot"]
    require(urdf.resolve().is_relative_to(dataset.resolve()) and sha256(urdf) == conversion["model_sha256"], "Nominal FK model snapshot differs")
    stats = Path(cfg.data.assets.assets_dir)
    if not stats.is_absolute():
        stats = repo / stats
    stats /= cfg.data.assets.asset_id
    provenance = json.loads((stats / "norm_stats_provenance.json").read_text())
    require(sha256(stats / "norm_stats.json") == provenance["norm_stats_sha256"], "Cartesian normalization checksum mismatch")
    require(sha256(info_path) == provenance["source_info_sha256"], "Dataset metadata differs from normalization source")
    require(sha256(conversion_path) == provenance["conversion_report_sha256"], "Conversion report differs from normalization source")
    for key, expected in {
        "config_name": CONFIG_NAME, "action_space": "absolute_cartesian_pose",
        "dataset_observation_column": "observation.joint_state", "base_frame": "fr3_link0", "target_frame": "fr3_link8",
        "action_horizon": 15, "fps": 15, "episodes": 123, "state_vectors": 43210,
        "action_vectors_including_horizon_padding": 648150,
        "stat_dimensions": 8, "model_action_dimensions_after_padding": 32,
    }.items():
        require(provenance.get(key) == expected, f"Unexpected normalization provenance: {key}")
    require(math.isclose(provenance["joint7_input_offset_rad"], np.pi / 4, abs_tol=1e-7), "Joint7 observation offset is inconsistent")
    require(provenance["action_components"] == list(POSE_NAMES), "Cartesian action order differs")
    require(provenance["action_units"] == ["m"] * 3 + ["quaternion_xyzw"] * 4 + ["closed_fraction"], "Cartesian action units differ")
    norm = json.loads((stats / "norm_stats.json").read_text())["norm_stats"]
    require(set(norm) == {"state", "actions"}, "Expected joint-input and Cartesian-action normalization")
    for name in ("state", "actions"):
        for field in ("mean", "std", "q01", "q99"):
            values = np.asarray(norm[name][field])
            require(values.shape == (8,) and np.isfinite(values).all(), f"Invalid normalization {name}.{field}")
    episodes = [json.loads(line) for line in (dataset / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
    require(len(episodes) == 123 and len({x["episode_index"] for x in episodes}) == 123, "Unexpected Cartesian episode list")
    parquet_hashes = {}
    frames = videos = 0
    max_position_error = max_rotation_error = 0.0
    for episode in episodes:
        index = int(episode["episode_index"])
        relative = dict(episode_index=index, episode_chunk=index // info["chunks_size"])
        path_relative = info["data_path"].format(**relative)
        path = dataset / path_relative
        require(path.resolve().is_relative_to(dataset.resolve()), "Cartesian parquet escapes dataset")
        digest = sha256(path)
        require(provenance["source_parquet_sha256"].get(path_relative) == digest, f"Parquet differs from normalization source: {path_relative}")
        parquet_hashes[path_relative] = digest
        table = pq.read_table(path, columns=["observation.state", "observation.joint_state", "action", "frame_index", "timestamp"])
        pose = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        joints = np.asarray(table["observation.joint_state"].to_pylist(), dtype=np.float32)
        action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        length = int(episode["length"])
        validate_cartesian_labels(pose, joints, action, length)
        position_error, rotation_error = validate_pose_fk(pose, nominal_fk(urdf, joints[:, :7]))
        max_position_error = max(max_position_error, position_error)
        max_rotation_error = max(max_rotation_error, rotation_error)
        require(np.array_equal(table["frame_index"].to_numpy(), np.arange(length)), "Cartesian frame indices are discontinuous")
        require(np.allclose(table["timestamp"].to_numpy(), np.arange(length) / 15, atol=1e-5, rtol=0), "Unexpected nominal Cartesian timestamp sequence")
        sample = {
            "observation.joint_state": joints[0].copy(), "observation.state": pose[0].copy(), "action": action[:1].copy(),
            **{key: np.zeros((224, 224, 3), dtype=np.uint8) for key in IMAGE_KEYS},
        }
        repacked = FR3CartesianRepack()(sample)
        actual_state = np.concatenate([repacked["observation/joint_position"], repacked["observation/gripper_position"]])
        require(np.array_equal(actual_state, model_joint_state(joints[0])), "Joint observation or J7 input offset differs")
        require(np.array_equal(repacked["actions"], action[:1]), "Absolute xyz/quaternion/gripper action was changed")
        require(np.array_equal(sample["observation.joint_state"], joints[0]), "Observation preprocessing mutated recorded joints")
        for key in IMAGE_KEYS:
            video = dataset / info["video_path"].format(**relative, video_key=key)
            require(video.is_file() and video.stat().st_size > 0, f"Cartesian episode video is missing or empty: {video}")
            videos += 1
        frames += length
    require(frames == 43210 and videos == 246, "Unexpected Cartesian totals")
    require(set(parquet_hashes) == set(provenance["source_parquet_sha256"]), "Cartesian normalization source manifest differs")
    return dict(
        episodes=123, frames=frames, videos=videos, fps=15,
        all_next_cartesian_labels_verified=True, final_actions_hold_last_pose=True,
        all_nominal_fk_poses_verified=True, nominal_fk_model_sha256=conversion["model_sha256"],
        max_position_fk_error_m=max_position_error, max_rotation_matrix_fk_error=max_rotation_error,
        quaternion_unit_norm_and_sign_continuity_verified=True,
        retained_joint_observations_verified=True, gripper_labels_preserved=True,
        joint7_input_offset_rad=float(np.float32(np.pi / 4)), output_is_cartesian=True,
        normalization_sha256=provenance["norm_stats_sha256"], dataset_info_sha256=provenance["source_info_sha256"],
        conversion_report_sha256=sha256(conversion_path), parquet_sha256=parquet_hashes,
        measured_historical_tcp_verified=False, real_sensor_exposure_synchronization_verified=False,
    )



def validate_loss_mask(mask: np.ndarray, *, terminal: bool = False) -> None:
    """All eight physical xyz/quaternion/gripper channels count toward loss."""
    mask = np.asarray(mask)
    require(mask.shape == (15, 32), "Expected H15/model32 action mask")
    require(mask.dtype == np.bool_, "Action mask must be boolean")
    require(not mask[:, 8:].any(), "Model padding must not contribute to loss")
    if terminal:
        require(mask[0, :8].all() and not mask[1:].any(), "Terminal future padding is not masked")
    else:
        require(mask[:, :8].all(), "A physical Cartesian/gripper channel was masked")


def audit_real_loader(cfg, repo: Path) -> dict:
    """Exercise the production LeRobot H15 sampling and padded CPU batch."""
    import jax
    import pyarrow.parquet as pq

    from openpi.policies.fr3_cartesian_policy import FR3CartesianRepack, model_joint_state
    from openpi.training import data_loader

    os.environ["HF_LEROBOT_HOME"] = str(repo / "datasets")
    os.environ.setdefault("OPENPI_DATA_HOME", str(repo / ".cache/openpi"))
    os.environ.setdefault("HF_HOME", str(repo / "tmp/hf-home"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(repo / "tmp/hf-datasets"))
    data = cfg.data.create(cfg.assets_dirs, cfg.model)
    require(tuple(data.action_sequence_keys) == ("action",), "Expected absolute Cartesian target sequence")
    raw = data_loader.create_torch_dataset(data, cfg.model.action_horizon, cfg.model)
    first = raw[0]
    raw_action = np.asarray(first["action"], np.float32)
    raw_state = np.asarray(first["observation.joint_state"], np.float32)
    require(raw_action.shape == (15, 8) and raw_state.shape == (8,), "Invalid Cartesian H15 actions or raw joint observation")
    dataset = repo / "datasets" / DATASET_ID
    info = json.loads((dataset / "meta/info.json").read_text())
    first_path = dataset / info["data_path"].format(episode_index=0, episode_chunk=0)
    recorded = pq.read_table(first_path, columns=["observation.joint_state", "action"])
    require(np.array_equal(raw_state, np.asarray(recorded["observation.joint_state"][0].as_py(), np.float32)),
            "Production loader changed the current raw hardware observation")
    require(np.array_equal(raw_action, np.asarray(recorded["action"][:15].to_pylist(), np.float32)),
            "Production H15 actions are not the next fifteen recorded targets at 15 Hz")
    repacked = FR3CartesianRepack()(first)
    expected_joints = model_joint_state(raw_state)[:7]
    require(np.array_equal(repacked["observation/joint_position"], expected_joints), "J7 input preprocessing differs")
    require(np.array_equal(repacked["actions"], raw_action), "Absolute Cartesian action was changed")
    transformed = data_loader.transform_dataset(raw, data)
    validate_loss_mask(np.asarray(transformed[0]["action_loss_mask"]))
    validate_loss_mask(np.asarray(transformed[len(raw) - 1]["action_loss_mask"]), terminal=True)
    loader = data_loader.create_torch_data_loader(
        data, cfg.model, cfg.model.action_horizon, cfg.batch_size,
        shuffle=False, num_workers=0, num_batches=1,
    )
    observation, actions = next(iter(loader))
    actions = np.asarray(jax.device_get(actions))
    mask = np.asarray(jax.device_get(observation.action_loss_mask))
    require(actions.shape == (8, 15, 32) and np.isfinite(actions).all(), "Invalid production Cartesian batch")
    require(mask.shape == actions.shape, "Batch mask shape differs")
    for row in mask:
        validate_loss_mask(row)
    require(np.asarray(observation.state).shape == (8, 32), "Joint observations were not padded correctly")
    require(not np.asarray(observation.image_masks["right_wrist_0_rgb"]).any(), "Missing third camera is not masked")
    return dict(real_lerobot_batch_verified=True, batch_actions_shape=list(actions.shape),
                physical_loss_dimensions=8, wire_dimensions=8, terminal_padding_mask_verified=True,
                absolute_cartesian_targets_verified=True, dataset_observation_column="observation.joint_state",
                decoded_recorded_images=True, third_image_mask_verified=True,
                production_horizon_matches_recorded_targets=True)

def verify(repo: Path, *, check_loader: bool = True, check_base: bool = True) -> dict:
    import flax.nnx as nnx
    import flax.traverse_util
    import jax

    from openpi.training import config

    os.environ["HF_LEROBOT_HOME"] = str(repo / "datasets")
    os.environ.setdefault("HF_HOME", str(repo / "tmp/hf-home"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(repo / "tmp/hf-datasets"))
    os.chdir(repo)
    cfg = config.get_config(CONFIG_NAME)
    require(cfg.num_train_steps == 40000, "Expected 40k optimizer updates")
    require((cfg.batch_size, cfg.gradient_accumulation_steps, cfg.fsdp_devices) == (8, 1, 1), "Expected batch8/accumulation1/one GPU")
    require(cfg.ema_decay is None and not cfg.resume and not cfg.overwrite, "Expected fresh experiment without weight EMA/overwrite/resume")
    require(cfg.model.pi05 and cfg.model.action_horizon == 15 and cfg.model.action_dim == 32, "Unexpected pi05 shape")
    require(cfg.model.paligemma_variant == "gemma_2b_lora" and cfg.model.action_expert_variant == "gemma_300m", "Expected language LoRA and complete action expert")
    require(cfg.model.image_lora_rank == 0, "Expected full SigLIP with no visual adapters")
    require((cfg.lr_schedule.warmup_steps, cfg.lr_schedule.decay_steps) == (2000, 40000), "Learning rate must cover all40k updates")
    require(math.isclose(cfg.lr_schedule.peak_lr, 5e-5) and math.isclose(cfg.lr_schedule.decay_lr, 5e-6), "Unexpected learning rate endpoints")
    require(isinstance(cfg.data, config.LeRobotFR3CartesianDataConfig), "Expected Cartesian data transforms")
    require(cfg.data.repo_id == cfg.data.assets.asset_id == DATASET_ID, "Unexpected Cartesian dataset or asset ID")
    for key, expected in {
        "action_space": "absolute_cartesian_pose", "initialization_model": "pi05_droid", "rtc_enabled": False,
        "base_frame": "fr3_link0", "target_frame": "fr3_link8", "orientation": "quaternion_xyzw",
        "dataset_observation_column": "observation.joint_state",
        "action_horizon": 15, "action_dim": 8, "joint7_output_offset_rad": 0.0,
        "gripper_convention": "closed_fraction",
    }.items():
        require(cfg.policy_metadata.get(key) == expected, f"Unexpected policy metadata: {key}")
    require(math.isclose(cfg.policy_metadata["joint7_input_offset_rad"], np.pi / 4, abs_tol=1e-7), "Joint7 input metadata differs")
    for name in ("policy_dt", "action_dt"):
        require(math.isclose(cfg.policy_metadata[name], 1 / 15, abs_tol=1e-8), f"Unexpected Cartesian action clock: {name}")
    shape = jax.eval_shape(lambda: nnx.state(cfg.model.create(jax.random.key(cfg.seed))))
    flat = flax.traverse_util.flatten_dict(shape.to_pure_dict(), sep="/")
    trainable = flax.traverse_util.flatten_dict(shape.filter(cfg.trainable_filter).to_pure_dict(), sep="/")
    scope_report = audit_trainable_scope(flat, trainable)
    require(scope_report["trainable_parameters"] == 872771344, "Unexpected training scope")
    require(scope_report["total_parameters"] == 3381303056, "Unexpected model parameter count")
    require(cfg.data.assets.assets_dir == "assets/pi05_fr3_cartesian_droid_h15", "Expected independent Cartesian H15 statistics")
    base = Path(cfg.weight_loader.params_path)
    if not base.is_absolute():
        base = repo / base
    require(base.resolve() == (repo / "models/pi05_droid/params").resolve(), "Expected official DROID, not pi05_base or a previous task finetune")
    base_report = dict(official_base_verified=False)
    if check_base:
        provenance = json.loads((base.parent / "base_provenance.json").read_text())
        require(provenance["model_id"] == "pi05_droid" and provenance["all_objects_checksum_verified"], "Official DROID provenance is incomplete")
        require(provenance["source_uri"] == "gs://openpi-assets/checkpoints/pi05_droid", "Unexpected DROID source")
        require(provenance.get("pinned_object_generations") is True, "DROID object generations were not pinned")
        metadata_path = base / "_METADATA"
        require(sha256(metadata_path) == provenance["params_metadata_sha256"], "Original base metadata checksum differs")
        base_report = audit_base_shapes(flat, json.loads(metadata_path.read_text()))
        require(base_report["base_parameter_leaves"] == 51 and base_report["newly_initialized_lora_leaves"] == 10, "Unexpected additions to original DROID")
        base_report.update(official_base_verified=True, base_metadata_sha256=provenance["params_metadata_sha256"])
    return dict(
        status="passed" if check_base and check_loader else "partial", config=CONFIG_NAME, **scope_report, **base_report, **audit_dataset(cfg, repo),
        **(audit_real_loader(cfg, repo) if check_loader else {}),
        initializer=str(base),
        model=dict(paligemma=cfg.model.paligemma_variant, action_expert=cfg.model.action_expert_variant,
                   image_lora_rank=cfg.model.image_lora_rank, image_lora_alpha=cfg.model.image_lora_alpha,
                   action_horizon=cfg.model.action_horizon),
        num_train_steps=cfg.num_train_steps, batch_size=cfg.batch_size, accumulation=cfg.gradient_accumulation_steps,
        lr_schedule=dict(warmup_steps=cfg.lr_schedule.warmup_steps, peak_lr=cfg.lr_schedule.peak_lr,
                         decay_steps=cfg.lr_schedule.decay_steps, decay_lr=cfg.lr_schedule.decay_lr),
        robot_connections=0, camera_connections=0, gpu_training_started=False, real_loader_checked=check_loader,
        preflight_backend=jax.default_backend(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--skip-loader", action="store_true", help="Partial audit only; launch must check real loader")
    parser.add_argument("--skip-base", action="store_true", help="Partial local audit only; server launch must verify official DROID")
    args = parser.parse_args()
    report = verify(args.repo_root.resolve(), check_loader=not args.skip_loader, check_base=not args.skip_base)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.report)
    print(json.dumps({key: value for key, value in report.items() if key != "parquet_sha256"}, indent=2))


if __name__ == "__main__":
    main()
