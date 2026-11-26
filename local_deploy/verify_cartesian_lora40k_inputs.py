"""CPU-only audit of Cartesian labels, base weights and exact LoRA trainability.

This script allocates model shapes, never full weights, and opens no hardware
connections. Run it from the repository root with the project's Python.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re

# Do not silently turn a preflight into a GPU initialization.
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np


CONFIG_NAME = "pi05_fr3_insert_cartesian_flange_vlm_lora_action_full_40k"
DATASET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
IMAGE_KEYS = (
    "observation.images.exterior_image_1_left",
    "observation.images.wrist_image_left",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def component(path: str) -> str:
    """Match the actual Gemma expert split, not all weights under PaliGemma."""
    if path.startswith("PaliGemma/img/"):
        return "vision_lora" if "lora" in path else "vision_backbone"
    if path.startswith("PaliGemma/llm/"):
        # This is the same expert naming convention used by get_freeze_filter.
        if re.fullmatch(r".*llm.*_1.*", path):
            return "action_expert"
        return "language_lora" if "lora" in path else "language_backbone"
    if path.split("/", 1)[0] in {
        "action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out", "state_proj",
        "action_time_mlp_in", "action_time_mlp_out",
    }:
        return "action_projections"
    raise ValueError(f"Unclassified parameter; audit its training scope first: {path}")


def audit_trainable_scope(flat: dict, trainable: dict) -> dict:
    require(set(trainable) <= set(flat), "Trainable tree contains unknown leaves")
    groups: dict[str, dict] = defaultdict(lambda: dict(parameters=0, leaves=0, trainable_parameters=0, trainable_leaves=0))
    expected_trainable = {"vision_lora", "language_lora", "action_expert", "action_projections"}
    for path, value in flat.items():
        group = component(path)
        count = math.prod(value.shape)
        is_trainable = path in trainable
        require(is_trainable == (group in expected_trainable), f"Unexpected trainability: {path}, trainable={is_trainable}")
        require(group != "action_expert" or "lora" not in path, f"Action expert must be full, not LoRA: {path}")
        summary = groups[group]
        summary["parameters"] += count
        summary["leaves"] += 1
        if is_trainable:
            summary["trainable_parameters"] += count
            summary["trainable_leaves"] += 1
    expected_groups = expected_trainable | {"vision_backbone", "language_backbone"}
    require(set(groups) == expected_groups, f"Missing parameter groups: {expected_groups - set(groups)}")
    return dict(
        total_parameters=sum(x["parameters"] for x in groups.values()),
        trainable_parameters=sum(x["trainable_parameters"] for x in groups.values()),
        parameter_leaves=len(flat),
        trainable_leaves=len(trainable),
        components=dict(sorted(groups.items())),
        exact_training_scope_verified=True,
    )


def metadata_shapes(metadata: dict) -> dict[str, tuple[int, ...]]:
    shapes = {}
    for entry in metadata["tree_metadata"].values():
        keys = [item["key"] for item in entry["key_metadata"]]
        require(keys and keys[0] == "params", "Unexpected base metadata root")
        value = entry["value_metadata"]
        require("write_shape" in value and not value.get("skip_deserialize", False), "Unsupported base metadata leaf")
        shapes["/".join(keys[1:])] = tuple(value["write_shape"])
    require(bool(shapes), "Empty base parameter metadata")
    return shapes


def audit_base_shapes(flat: dict, metadata: dict) -> dict:
    base = metadata_shapes(metadata)
    non_lora = {key: tuple(value.shape) for key, value in flat.items() if "lora" not in key}
    require(set(base) == set(non_lora), f"Base parameter keys differ; missing={set(non_lora)-set(base)}, extra={set(base)-set(non_lora)}")
    for key, shape in non_lora.items():
        require(base[key] == shape, f"Base shape mismatch for {key}: {base[key]} != {shape}")
    return dict(base_parameter_leaves=len(base), all_non_lora_keys_and_shapes_match_official_base=True,
                newly_initialized_lora_leaves=len(flat) - len(non_lora))


def audit_dataset(cfg, repo: Path) -> dict:
    import pyarrow.parquet as pq

    from openpi.policies.fr3_cartesian_policy import FR3CartesianRepack, model_joint_state

    dataset = repo / "datasets" / DATASET_ID
    info_path = dataset / "meta/info.json"
    info = json.loads(info_path.read_text())
    require((info["total_episodes"], info["total_frames"], info["fps"]) == (123, 43210, 15), "Unexpected dataset size/frequency")
    episodes = [json.loads(line) for line in (dataset / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
    require(len(episodes) == 123 and len({int(x["episode_index"]) for x in episodes}) == 123, "Invalid episode list")
    stats = Path(cfg.data.assets.assets_dir)
    if not stats.is_absolute():
        stats = repo / stats
    stats = stats / cfg.data.assets.asset_id
    provenance = json.loads((stats / "norm_stats_provenance.json").read_text())
    require(sha256(stats / "norm_stats.json") == provenance["norm_stats_sha256"], "Normalization checksum mismatch")
    require(sha256(info_path) == provenance["source_info_sha256"], "Dataset metadata differs from normalization source")
    require(sha256(dataset / "conversion_report.json") == provenance["conversion_report_sha256"], "Conversion report differs from normalization source")
    for key, expected in {
        "action_space": "absolute_cartesian_pose", "base_frame": "fr3_link0", "target_frame": "fr3_link8",
        "dataset_observation_column": "observation.joint_state", "action_horizon": 50,
        "fps": 15, "episodes": 123, "state_vectors": 43210,
    }.items():
        require(provenance.get(key) == expected, f"Normalization provenance mismatch: {key}")
    norm = json.loads((stats / "norm_stats.json").read_text())["norm_stats"]
    for key in ("state", "actions"):
        for field in ("mean", "std", "q01", "q99"):
            array = np.asarray(norm[key][field])
            require(array.shape == (8,) and np.isfinite(array).all(), f"Invalid normalization: {key}.{field}")
    frame_count = 0
    parquet_hashes = {}
    image_count = 0
    for episode in episodes:
        index = int(episode["episode_index"])
        relative = dict(episode_index=index, episode_chunk=index // info["chunks_size"])
        path_relative = info["data_path"].format(**relative)
        path = dataset / path_relative
        require(path.resolve().is_relative_to(dataset.resolve()), "Parquet escapes dataset")
        digest = sha256(path)
        require(provenance["source_parquet_sha256"].get(path_relative) == digest, f"Parquet differs from normalization source: {path_relative}")
        parquet_hashes[path_relative] = digest
        table = pq.read_table(path, columns=["observation.state", "observation.joint_state", "action", "frame_index", "timestamp"])
        pose = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        joints = np.asarray(table["observation.joint_state"].to_pylist(), dtype=np.float32)
        action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        length = int(episode["length"])
        require(length > 0 and pose.shape == joints.shape == action.shape == (length, 8), f"Invalid shape: episode {index}")
        require(all(np.isfinite(x).all() for x in [pose, joints, action]), f"Nonfinite data: episode {index}")
        require(np.array_equal(action[:-1], pose[1:]) and np.array_equal(action[-1], pose[-1]), f"Next-pose label mismatch: episode {index}")
        require(np.array_equal(pose[:, 7], joints[:, 7]), f"Gripper changed during conversion: episode {index}")
        require(np.allclose(np.linalg.norm(pose[:, 3:7], axis=1), 1, atol=1e-5, rtol=0), f"Invalid quaternion: episode {index}")
        require(np.array_equal(table["frame_index"].to_numpy(), np.arange(length)), f"Invalid frame indices: episode {index}")
        require(np.allclose(table["timestamp"].to_numpy(), np.arange(length) / 15, rtol=0, atol=1e-5), f"Unexpected nominal frame clock: episode {index}")
        sample = {
            "observation.joint_state": joints[0], "observation.state": pose[0], "action": action[:1],
            **{key: np.zeros((224, 224, 3), dtype=np.uint8) for key in IMAGE_KEYS},
        }
        repacked = FR3CartesianRepack()(sample)
        actual_state = np.concatenate([repacked["observation/joint_position"], repacked["observation/gripper_position"]])
        require(np.array_equal(actual_state, model_joint_state(joints[0])), f"Joint observation transform mismatch: episode {index}")
        require(np.array_equal(repacked["actions"], action[:1]), f"Pose action transform mismatch: episode {index}")
        for key in IMAGE_KEYS:
            video = dataset / info["video_path"].format(**relative, video_key=key)
            require(video.is_file() and video.stat().st_size > 0, f"Missing/empty video: {video}")
            image_count += 1
        frame_count += length
    require(frame_count == 43210 and image_count == 246, "Dataset total mismatch")
    require(set(parquet_hashes) == set(provenance["source_parquet_sha256"]), "Parquet manifest differs from normalization source")
    return dict(episodes=123, frames=frame_count, videos=image_count, fps=15,
                all_next_pose_labels_verified=True, retained_joint_observations_verified=True,
                gripper_labels_preserved=True, normalization_sha256=provenance["norm_stats_sha256"],
                dataset_info_sha256=provenance["source_info_sha256"],
                conversion_report_sha256=provenance["conversion_report_sha256"], parquet_sha256=parquet_hashes,
                real_sensor_exposure_synchronization_verified=False)


def verify(repo: Path) -> dict:
    import flax.nnx as nnx
    import flax.traverse_util
    import jax

    from openpi.training import config

    cfg = config.get_config(CONFIG_NAME)
    require(cfg.num_train_steps == 40000, "Expected 40k updates")
    require((cfg.batch_size, cfg.gradient_accumulation_steps, cfg.fsdp_devices) == (8, 1, 1), "Expected batch8, accumulation1, one GPU")
    require(cfg.ema_decay is None and not cfg.resume and not cfg.overwrite, "Expected independent experiment without EMA/resume/overwrite")
    require(cfg.model.pi05 and cfg.model.action_horizon == 50 and cfg.model.action_dim == 32, "Unexpected pi05 model dimensions")
    require(cfg.model.paligemma_variant == "gemma_2b_lora" and cfg.model.action_expert_variant == "gemma_300m", "Expected language LoRA and full action expert")
    require(cfg.model.image_lora_rank == 16 and cfg.model.image_lora_alpha == 16.0, "Expected vision LoRA rank16/alpha16")
    require((cfg.lr_schedule.warmup_steps, cfg.lr_schedule.decay_steps) == (2000, 40000), "Expected LR schedule to cover all 40k updates")
    require(math.isclose(cfg.lr_schedule.peak_lr, 5e-5) and math.isclose(cfg.lr_schedule.decay_lr, 5e-6), "Unexpected LR endpoints")
    require(isinstance(cfg.data, config.LeRobotFR3CartesianDataConfig), "Expected Cartesian data transforms")
    require(cfg.data.repo_id == DATASET_ID and cfg.data.assets.asset_id == DATASET_ID, "Unexpected dataset/assets")
    require(cfg.policy_metadata["action_space"] == "absolute_cartesian_pose" and cfg.policy_metadata["dataset_observation_column"] == "observation.joint_state", "Unexpected input/output contract")
    require(cfg.policy_metadata["initialization_model"] == "pi05_base" and not cfg.policy_metadata["rtc_enabled"], "Expected original pi05 base and ordinary training")
    shape = jax.eval_shape(lambda: nnx.state(cfg.model.create(jax.random.key(cfg.seed))))
    flat = flax.traverse_util.flatten_dict(shape.to_pure_dict(), sep="/")
    trainable = flax.traverse_util.flatten_dict(shape.filter(cfg.trainable_filter).to_pure_dict(), sep="/")
    scope_report = audit_trainable_scope(flat, trainable)
    base = Path(cfg.weight_loader.params_path)
    if not base.is_absolute():
        base = repo / base
    require(base.resolve() == (repo / "models/pi05_base/params").resolve(), "Initializer must be the original official pi05 base, not a previous finetune")
    provenance = json.loads((base.parent / "base_provenance.json").read_text())
    require(provenance["model_id"] == "pi05_base" and provenance["all_objects_checksum_verified"], "Base checksum provenance missing")
    metadata_path = base / "_METADATA"
    require(sha256(metadata_path) == provenance["params_metadata_sha256"], "Base metadata differs from verified original")
    base_report = audit_base_shapes(flat, json.loads(metadata_path.read_text()))
    return dict(status="passed", config=CONFIG_NAME, **scope_report, **base_report,
                **audit_dataset(cfg, repo), initializer=str(base), base_metadata_sha256=provenance["params_metadata_sha256"],
                model=dict(paligemma=cfg.model.paligemma_variant, action_expert=cfg.model.action_expert_variant,
                           image_lora_rank=cfg.model.image_lora_rank, image_lora_alpha=cfg.model.image_lora_alpha,
                           action_horizon=cfg.model.action_horizon),
                num_train_steps=cfg.num_train_steps, batch_size=cfg.batch_size, accumulation=cfg.gradient_accumulation_steps,
                lr_schedule=dict(warmup_steps=cfg.lr_schedule.warmup_steps, peak_lr=cfg.lr_schedule.peak_lr,
                                 decay_steps=cfg.lr_schedule.decay_steps, decay_lr=cfg.lr_schedule.decay_lr),
                robot_connections=0, gpu_training_started=False, preflight_backend=jax.default_backend())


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
