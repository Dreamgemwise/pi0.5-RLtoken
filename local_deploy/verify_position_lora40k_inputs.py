"""CPU-only audit for joint-position 40k: language/image LoRA, full action expert.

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

from verify_cartesian_lora40k_inputs import audit_base_shapes, audit_trainable_scope, require, sha256


CONFIG_NAME = "pi05_fr3_insert_joint_position_vlm_lora_action_full_40k"
DATASET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_joint_position"
IMAGE_KEYS = (
    "observation.images.exterior_image_1_left",
    "observation.images.wrist_image_left",
)


def validate_joint_labels(state: np.ndarray, action: np.ndarray, length: int) -> None:
    require(length > 0 and state.shape == action.shape == (length, 8), "Expected N×8 joint-position state/action")
    require(np.isfinite(state).all() and np.isfinite(action).all(), "Joint state/action contains nonfinite values")
    require(np.array_equal(action[:-1], state[1:]), "Actions are not the next raw recorded joint state")
    require(np.array_equal(action[-1], state[-1]), "Final action must hold the last raw joint state")
    require(np.all((state[:, 7] >= 0) & (state[:, 7] <= 1)), "Gripper state is not a closed fraction")


def audit_dataset(cfg, repo: Path) -> dict:
    import pyarrow.parquet as pq

    from openpi.training.config import FR3Repack

    dataset = repo / "datasets" / DATASET_ID
    info_path = dataset / "meta/info.json"
    info = json.loads(info_path.read_text())
    require((info["total_episodes"], info["total_frames"], info["fps"]) == (123, 43210, 15), "Unexpected dataset size or cadence")
    require(info["features"]["action"]["names"] == [f"joint_position_{i}" for i in range(7)] + ["gripper_position"], "Expected absolute joint-position action columns")
    conversion_path = dataset / "conversion_report.json"
    conversion = json.loads(conversion_path.read_text())
    for key, expected in {
        "action_space": "absolute_joint_position", "joint_coordinate_convention": "raw_hardware_joints_rad",
        "joint7_output_offset_rad": 0.0, "episodes": 123, "frames": 43210,
        "all_action_rows_verified_against_next_recorded_state": True,
        "all_final_actions_verified_as_hold": True,
    }.items():
        require(conversion.get(key) == expected, f"Unexpected joint conversion convention: {key}")
    stats = Path(cfg.data.assets.assets_dir)
    if not stats.is_absolute():
        stats = repo / stats
    stats /= cfg.data.assets.asset_id
    provenance = json.loads((stats / "norm_stats_provenance.json").read_text())
    require(sha256(stats / "norm_stats.json") == provenance["norm_stats_sha256"], "Joint normalization checksum mismatch")
    require(sha256(info_path) == provenance["source_info_sha256"], "Dataset metadata differs from normalization source")
    for key, expected in {
        "action_space": "joint_position", "joint7_output_offset_rad": 0.0,
        "action_horizon": 50, "fps": 15, "episodes": 123, "state_vectors": 43210,
        "action_vectors_including_horizon_padding": 2160500,
    }.items():
        require(provenance.get(key) == expected, f"Unexpected normalization provenance: {key}")
    require(math.isclose(provenance["joint7_input_offset_rad"], np.pi / 4, abs_tol=1e-7), "Joint7 observation offset is inconsistent")
    require(provenance["action_units"] == ["rad"] * 7 + ["closed_fraction"], "Joint action units differ")
    norm = json.loads((stats / "norm_stats.json").read_text())["norm_stats"]
    require(set(norm) == {"state", "actions"}, "Expected separate state/action joint normalization")
    for name in ("state", "actions"):
        for field in ("mean", "std", "q01", "q99"):
            values = np.asarray(norm[name][field])
            require(values.shape == (8,) and np.isfinite(values).all(), f"Invalid joint normalization {name}.{field}")
    episodes = [json.loads(line) for line in (dataset / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
    require(len(episodes) == 123 and len({x["episode_index"] for x in episodes}) == 123, "Unexpected joint episode list")
    parquet_hashes = {}
    frames = 0
    videos = 0
    for episode in episodes:
        index = int(episode["episode_index"])
        relative = dict(episode_index=index, episode_chunk=index // info["chunks_size"])
        path_relative = info["data_path"].format(**relative)
        path = dataset / path_relative
        require(path.resolve().is_relative_to(dataset.resolve()), "Joint parquet escapes dataset")
        digest = sha256(path)
        require(provenance["source_parquet_sha256"].get(path_relative) == digest, f"Joint parquet differs from normalization source: {path_relative}")
        parquet_hashes[path_relative] = digest
        table = pq.read_table(path, columns=["observation.state", "action", "frame_index", "timestamp"])
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        length = int(episode["length"])
        validate_joint_labels(state, action, length)
        require(np.array_equal(table["frame_index"].to_numpy(), np.arange(length)), "Joint frame indices are discontinuous")
        require(np.allclose(table["timestamp"].to_numpy(), np.arange(length) / 15, atol=1e-5, rtol=0), "Unexpected nominal joint timestamp sequence")
        sample = {
            "observation.state": state[0].copy(), "action": action[:1].copy(),
            **{key: np.zeros((224, 224, 3), dtype=np.uint8) for key in IMAGE_KEYS},
        }
        repacked = FR3Repack()(sample)
        expected_joints = state[0, :7].copy()
        expected_joints[6] -= np.float32(np.pi / 4)
        require(np.array_equal(repacked["observation/joint_position"], expected_joints), "Joint7 input offset mismatch")
        require(np.array_equal(repacked["observation/gripper_position"], state[0, 7:8]), "Gripper observation changed")
        require(np.array_equal(repacked["actions"], action[:1]), "Raw hardware action angles were shifted")
        require(np.array_equal(sample["observation.state"], state[0]), "Observation preprocessing mutated the recorded state")
        for key in IMAGE_KEYS:
            video = dataset / info["video_path"].format(**relative, video_key=key)
            require(video.is_file() and video.stat().st_size > 0, f"Joint episode video is missing or empty: {video}")
            videos += 1
        frames += length
    require(frames == 43210 and videos == 246, "Unexpected joint totals")
    require(set(parquet_hashes) == set(provenance["source_parquet_sha256"]), "Joint normalization source manifest differs")
    return dict(
        episodes=123, frames=frames, videos=videos, fps=15,
        all_next_raw_joint_labels_verified=True, final_actions_hold_last_state=True,
        joint7_input_offset_rad=float(np.float32(np.pi / 4)), joint7_output_offset_rad=0.0,
        normalization_sha256=provenance["norm_stats_sha256"], dataset_info_sha256=provenance["source_info_sha256"],
        conversion_report_sha256=sha256(conversion_path), parquet_sha256=parquet_hashes,
        real_sensor_exposure_synchronization_verified=False,
    )


def verify(repo: Path) -> dict:
    import flax.nnx as nnx
    import flax.traverse_util
    import jax

    from openpi.training import config

    cfg = config.get_config(CONFIG_NAME)
    require(cfg.num_train_steps == 40000, "Expected 40k optimizer updates")
    require((cfg.batch_size, cfg.gradient_accumulation_steps, cfg.fsdp_devices) == (8, 1, 1), "Expected batch8/accumulation1/one GPU")
    require(cfg.ema_decay is None and not cfg.resume and not cfg.overwrite, "Expected fresh experiment without weight EMA/overwrite/resume")
    require(cfg.model.pi05 and cfg.model.action_horizon == 50 and cfg.model.action_dim == 32, "Unexpected pi05 shape")
    require(cfg.model.paligemma_variant == "gemma_2b_lora" and cfg.model.action_expert_variant == "gemma_300m", "Expected language LoRA and complete action expert")
    require(cfg.model.image_lora_rank == 16 and cfg.model.image_lora_alpha == 16.0, "Expected rank16/alpha16 image LoRA")
    require((cfg.lr_schedule.warmup_steps, cfg.lr_schedule.decay_steps) == (2000, 40000), "Learning rate must cover all40k updates")
    require(math.isclose(cfg.lr_schedule.peak_lr, 5e-5) and math.isclose(cfg.lr_schedule.decay_lr, 5e-6), "Unexpected learning rate endpoints")
    require(isinstance(cfg.data, config.LeRobotFR3DataConfig), "Expected joint-position data transforms")
    require(cfg.data.repo_id == cfg.data.assets.asset_id == DATASET_ID, "Unexpected joint dataset or asset ID")
    for key, expected in {
        "action_space": "joint_position", "initialization_model": "pi05_base", "rtc_enabled": False,
        "action_horizon": 50, "action_dim": 8, "joint7_output_offset_rad": 0.0,
        "gripper_convention": "closed_fraction",
    }.items():
        require(cfg.policy_metadata.get(key) == expected, f"Unexpected policy metadata: {key}")
    require(math.isclose(cfg.policy_metadata["joint7_input_offset_rad"], np.pi / 4, abs_tol=1e-7), "Joint7 input metadata differs")
    for name in ("policy_dt", "action_dt"):
        require(math.isclose(cfg.policy_metadata[name], 1 / 15, abs_tol=1e-8), f"Unexpected joint action clock: {name}")
    shape = jax.eval_shape(lambda: nnx.state(cfg.model.create(jax.random.key(cfg.seed))))
    flat = flax.traverse_util.flatten_dict(shape.to_pure_dict(), sep="/")
    trainable = flax.traverse_util.flatten_dict(shape.filter(cfg.trainable_filter).to_pure_dict(), sep="/")
    scope_report = audit_trainable_scope(flat, trainable)
    base = Path(cfg.weight_loader.params_path)
    if not base.is_absolute():
        base = repo / base
    require(base.resolve() == (repo / "models/pi05_base/params").resolve(), "Expected original official base, not previous joint or Cartesian finetune")
    provenance = json.loads((base.parent / "base_provenance.json").read_text())
    require(provenance["model_id"] == "pi05_base" and provenance["all_objects_checksum_verified"], "Original base provenance is incomplete")
    metadata_path = base / "_METADATA"
    require(sha256(metadata_path) == provenance["params_metadata_sha256"], "Original base metadata checksum differs")
    base_report = audit_base_shapes(flat, json.loads(metadata_path.read_text()))
    return dict(
        status="passed", config=CONFIG_NAME, **scope_report, **base_report, **audit_dataset(cfg, repo),
        initializer=str(base), base_metadata_sha256=provenance["params_metadata_sha256"],
        model=dict(paligemma=cfg.model.paligemma_variant, action_expert=cfg.model.action_expert_variant,
                   image_lora_rank=cfg.model.image_lora_rank, image_lora_alpha=cfg.model.image_lora_alpha,
                   action_horizon=cfg.model.action_horizon),
        num_train_steps=cfg.num_train_steps, batch_size=cfg.batch_size, accumulation=cfg.gradient_accumulation_steps,
        lr_schedule=dict(warmup_steps=cfg.lr_schedule.warmup_steps, peak_lr=cfg.lr_schedule.peak_lr,
                         decay_steps=cfg.lr_schedule.decay_steps, decay_lr=cfg.lr_schedule.decay_lr),
        robot_connections=0, gpu_training_started=False, preflight_backend=jax.default_backend(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.repo_root.resolve())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.report)
    print(json.dumps({key: value for key, value in report.items() if key != "parquet_sha256"}, indent=2))


if __name__ == "__main__":
    main()
