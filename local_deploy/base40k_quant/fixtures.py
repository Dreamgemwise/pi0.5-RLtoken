"""Lossless recorded-input fixtures for the Cartesian base H50 quantization.

This module does not import JAX/Torch or open cameras, robots or policy sockets.
Temporal quantiles are sampling locations, not annotated manipulation phases.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Iterator

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_NAME = "pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k"
DATASET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
IMAGE_KEYS = (
    "observation.images.exterior_image_1_left",
    "observation.images.wrist_image_left",
)
HORIZON = 50
MODEL_ACTION_DIM = 32
JOINT7_INPUT_OFFSET_RAD = np.float32(np.pi / 4)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def model_joint_state(raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float32)
    if raw.shape != (8,) or not np.isfinite(raw).all() or not 0 <= raw[7] <= 1:
        raise ValueError("Expected finite eight-dimensional raw joint/gripper observation")
    result = raw.copy()
    result[6] -= JOINT7_INPUT_OFFSET_RAD
    return result


def fixed_noise(seed: int, episode: int, frame: int) -> np.ndarray:
    if min(seed, episode, frame) < 0:
        raise ValueError("Noise seed, episode and frame must be nonnegative")
    generator = np.random.default_rng(np.random.SeedSequence([seed, episode, frame]))
    # All frameworks receive the same noise representable in the FP16 engine.
    return generator.standard_normal((HORIZON, MODEL_ACTION_DIM)).astype(np.float32).astype(np.float16).astype(np.float32)


def frame_indices(length: int, fractions: tuple[float, ...]) -> list[int]:
    if length <= 0 or not fractions or any(not np.isfinite(f) or not 0 <= f <= 1 for f in fractions):
        raise ValueError("Expected positive episode length and temporal fractions in [0,1]")
    return sorted({int(np.floor(f * (length - 1))) for f in fractions})


def validate_splits(calibration: tuple[int, ...], evaluation: tuple[int, ...]) -> None:
    if not calibration or not evaluation or min(calibration + evaluation) < 0:
        raise ValueError("Calibration and evaluation episode sets must be nonempty and nonnegative")
    if len(set(calibration)) != len(calibration) or len(set(evaluation)) != len(evaluation):
        raise ValueError("Repeated episodes in a split are not allowed")
    if set(calibration) & set(evaluation):
        raise ValueError("Calibration and held-out quantization evaluation episodes must be disjoint")


def validate_fixture(sample: dict[str, np.ndarray]) -> None:
    required = {"front_rgb", "wrist_rgb", "raw_joint_state", "model_joint_state", "prompt", "noise",
                "recorded_cartesian_state", "recorded_action"}
    if set(sample) != required:
        raise ValueError(f"Fixture fields differ: {sorted(set(sample) ^ required)}")
    for key in ("front_rgb", "wrist_rgb"):
        value = np.asarray(sample[key])
        if value.dtype != np.uint8 or value.shape != (224, 224, 3):
            raise ValueError(f"Expected recorded uint8 RGB224x224 image: {key}")
    for key in ("raw_joint_state", "model_joint_state", "recorded_cartesian_state", "recorded_action"):
        value = np.asarray(sample[key])
        if value.dtype != np.float32 or value.shape != (8,) or not np.isfinite(value).all():
            raise ValueError(f"Invalid eight-dimensional float32 fixture field: {key}")
    expected = model_joint_state(sample["raw_joint_state"])
    if not np.array_equal(sample["model_joint_state"], expected):
        raise ValueError("Fixture observation must apply the float32 J7 input offset exactly once")
    prompt = np.asarray(sample["prompt"])
    if prompt.shape != () or prompt.dtype.kind != "U" or not str(prompt.item()).strip():
        raise ValueError("Prompt must be a nonempty Unicode scalar, without pickle")
    noise = np.asarray(sample["noise"])
    if noise.dtype != np.float32 or noise.shape != (HORIZON, MODEL_ACTION_DIM) or not np.isfinite(noise).all():
        raise ValueError("Expected fixed finite float32 [50,32] noise")
    if not np.array_equal(noise, noise.astype(np.float16).astype(np.float32)):
        raise ValueError("Shared fixture noise must be exactly representable in FP16")
    for key in ("recorded_cartesian_state", "recorded_action"):
        value = sample[key]
        if abs(float(np.linalg.norm(value[3:7].astype(np.float64))) - 1) > 1e-6 or not 0 <= value[7] <= 1:
            raise ValueError(f"Recorded Cartesian quaternion/gripper contract differs: {key}")


def load_fixture(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        sample = {key: archive[key] for key in archive.files}
    validate_fixture(sample)
    return sample


def observation_from_fixture(sample: dict[str, np.ndarray]) -> dict:
    validate_fixture(sample)
    state = sample["model_joint_state"]
    return {
        "observation/exterior_image_1_left": sample["front_rgb"].copy(),
        "observation/wrist_image_left": sample["wrist_rgb"].copy(),
        "observation/joint_position": state[:7].copy(),
        "observation/gripper_position": state[7:].copy(),
        "prompt": str(sample["prompt"].item()),
        "action_space": "absolute_cartesian_pose",
    }


def iter_fixtures(directory: Path, split: str = "calibration", *, verify_checksums: bool = True) -> Iterator[tuple[dict, dict]]:
    directory = Path(directory).resolve(strict=True)
    manifest = json.loads((directory / "manifest.json").read_text())
    if (manifest.get("format"), manifest.get("config_name"), manifest.get("action_horizon"),
        manifest.get("model_action_dim"), manifest.get("physical_action_dim")) != (
            "base40k_quant_fixtures_v1", CONFIG_NAME, HORIZON, MODEL_ACTION_DIM, 8):
        raise ValueError("Fixture manifest is not for the Cartesian base H50 model")
    if split not in {"calibration", "evaluation"}:
        raise ValueError("Expected calibration or evaluation split")
    selected = [x for x in manifest["samples"] if x["split"] == split]
    if not selected:
        raise ValueError(f"No fixture samples for {split}")
    calibration = {x["episode"] for x in manifest["samples"] if x["split"] == "calibration"}
    evaluation = {x["episode"] for x in manifest["samples"] if x["split"] == "evaluation"}
    if calibration & evaluation:
        raise ValueError("Calibration/evaluation episode leakage in fixture manifest")
    ids = [x["id"] for x in manifest["samples"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated fixture identifiers")
    for entry in selected:
        path = (directory / entry["file"]).resolve(strict=True)
        if Path(entry["file"]).is_absolute() or not path.is_relative_to(directory):
            raise ValueError("Fixture path escapes the fixture directory")
        if verify_checksums and sha256(path) != entry["file_sha256"]:
            raise ValueError(f"Fixture file SHA256 differs: {entry['id']}")
        sample = load_fixture(path)
        if verify_checksums:
            for key in ("noise", "front_rgb", "wrist_rgb"):
                if array_sha256(sample[key]) != entry[key + "_sha256"]:
                    raise ValueError(f"Fixture decoded content differs: {entry['id']}/{key}")
        yield entry, sample


def _decode_selected(video: Path, frames: list[int]) -> dict[int, np.ndarray]:
    import av

    wanted = set(frames)
    images = {}
    with av.open(str(video)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in wanted:
                image = frame.to_ndarray(format="rgb24")
                if image.dtype != np.uint8 or image.shape != (224, 224, 3):
                    raise ValueError(f"Source video is not RGB224x224: {video}, frame={index}")
                images[index] = image
            if index >= max(frames):
                break
    if set(images) != wanted:
        raise ValueError(f"Source video is missing selected frames: {video}")
    return images


def generate(dataset: Path, output: Path, *, calibration_episodes: tuple[int, ...], evaluation_episodes: tuple[int, ...],
             calibration_fractions: tuple[float, ...] = (0, .2, .4, .6, .8, .95),
             evaluation_fractions: tuple[float, ...] = (0, .33, .66, .95), seed: int = 20261121) -> dict:
    import pyarrow.parquet as pq

    validate_splits(calibration_episodes, evaluation_episodes)
    dataset = Path(dataset).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite fixture directory: {output}")
    info = json.loads((dataset / "meta/info.json").read_text())
    conversion_path = dataset / "conversion_report.json"
    conversion = json.loads(conversion_path.read_text())
    if (float(info["fps"]), info["total_episodes"], info["total_frames"]) != (15.0, 123, 43210):
        raise ValueError("Expected the recorded 123-episode insert dataset at nominal 15Hz")
    if (conversion.get("action_space"), conversion.get("base_frame"), conversion.get("target_frame"),
        conversion.get("tool_transform_applied")) != ("absolute_cartesian_pose", "fr3_link0", "fr3_link8", False):
        raise ValueError("Expected the separate nominal-flange Cartesian dataset")
    tasks = {int(row["task_index"]): row["task"] for row in map(json.loads, (dataset / "meta/tasks.jsonl").read_text().splitlines())}
    episodes = {int(row["episode_index"]): row for row in map(json.loads, (dataset / "meta/episodes.jsonl").read_text().splitlines())}
    if any(index not in episodes for index in calibration_episodes + evaluation_episodes):
        raise ValueError("Requested episode is not present in the dataset")
    manifest = {
        "format": "base40k_quant_fixtures_v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_name": CONFIG_NAME, "dataset_id": DATASET_ID, "dataset": str(dataset),
        "dataset_info_sha256": sha256(dataset / "meta/info.json"), "conversion_report_sha256": sha256(conversion_path),
        "action_horizon": HORIZON, "model_action_dim": MODEL_ACTION_DIM, "physical_action_dim": 8,
        "policy_dt": 1 / 15, "joint7_input_offset_rad": float(JOINT7_INPUT_OFFSET_RAD),
        "action_components": ["x", "y", "z", "quat_x", "quat_y", "quat_z", "quat_w", "gripper_position"],
        "base_noise_seed": seed,
        "noise_rule": "PCG64(SeedSequence([seed,episode,frame])); standard_normal->float32->float16->float32",
        "numpy_version": np.__version__,
        "noise_storage_dtype": "float32_exactly_representable_in_float16",
        "sampling_note": "Temporal fractions cover different episode times; they are not annotated grasp/insertion phases.",
        "evaluation_note": "Held out from PTQ calibration only; these episodes may have been used in the original SFT training.",
        "calibration_episodes": list(calibration_episodes), "evaluation_episodes": list(evaluation_episodes),
        "calibration_fractions": list(calibration_fractions), "evaluation_fractions": list(evaluation_fractions),
        "samples": [], "robot_connections": 0, "camera_connections": 0,
    }
    output.mkdir(parents=True)
    for split, indexes, fractions in (("calibration", calibration_episodes, calibration_fractions),
                                       ("evaluation", evaluation_episodes, evaluation_fractions)):
        (output / split).mkdir()
        for episode in indexes:
            values = dict(episode_index=episode, episode_chunk=episode // int(info["chunks_size"]))
            parquet = (dataset / info["data_path"].format(**values)).resolve(strict=True)
            if not parquet.is_relative_to(dataset):
                raise ValueError("Dataset parquet path escapes dataset")
            table = pq.read_table(parquet, columns=["observation.joint_state", "observation.state", "action", "task_index", "frame_index"])
            if table.num_rows != int(episodes[episode]["length"]):
                raise ValueError("Source episode length differs from episode metadata")
            frames = frame_indices(table.num_rows, fractions)
            video_paths = [dataset / info["video_path"].format(**values, video_key=key) for key in IMAGE_KEYS]
            decoded = [_decode_selected(p, frames) for p in video_paths]
            source = {"parquet": str(parquet), "parquet_sha256": sha256(parquet),
                      "videos": {key: {"path": str(p), "sha256": sha256(p)} for key, p in zip(IMAGE_KEYS, video_paths, strict=True)}}
            for frame in frames:
                if int(table["frame_index"][frame].as_py()) != frame:
                    raise ValueError("Source frame indices do not match decoded video frame indices")
                raw = np.asarray(table["observation.joint_state"][frame].as_py(), np.float32)
                sample = {
                    "front_rgb": decoded[0][frame], "wrist_rgb": decoded[1][frame],
                    "raw_joint_state": raw, "model_joint_state": model_joint_state(raw),
                    "prompt": np.asarray(tasks[int(table["task_index"][frame].as_py())]),
                    "noise": fixed_noise(seed, episode, frame),
                    "recorded_cartesian_state": np.asarray(table["observation.state"][frame].as_py(), np.float32),
                    "recorded_action": np.asarray(table["action"][frame].as_py(), np.float32),
                }
                validate_fixture(sample)
                sample_id = f"{split}_episode{episode:06d}_frame{frame:06d}"
                relative = f"{split}/{sample_id}.npz"
                np.savez_compressed(output / relative, **sample)
                manifest["samples"].append({
                    "id": sample_id, "split": split, "file": relative, "episode": episode, "frame": frame,
                    "episode_length": table.num_rows, "actual_temporal_fraction": frame / max(table.num_rows - 1, 1),
                    "file_sha256": sha256(output / relative), "source": source,
                    **{key + "_sha256": array_sha256(sample[key]) for key in ("noise", "front_rgb", "wrist_rgb")},
                })
    manifest["num_calibration_samples"] = sum(x["split"] == "calibration" for x in manifest["samples"])
    manifest["num_evaluation_samples"] = sum(x["split"] == "evaluation" for x in manifest["samples"])
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def _int_list(text: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in text.split(",") if x.strip())


def _float_list(text: str) -> tuple[float, ...]:
    return tuple(float(x.strip()) for x in text.split(",") if x.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "datasets" / DATASET_ID)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration-episodes", type=_int_list, default=(0, 17, 35, 53, 71, 89, 107, 122))
    parser.add_argument("--eval-episodes", type=_int_list, default=(20, 60, 100, 109))
    parser.add_argument("--calibration-fractions", type=_float_list, default=(0, .2, .4, .6, .8, .95))
    parser.add_argument("--eval-fractions", type=_float_list, default=(0, .33, .66, .95))
    parser.add_argument("--seed", type=int, default=20261121)
    args = parser.parse_args()
    manifest = generate(args.dataset, args.output, calibration_episodes=args.calibration_episodes,
                        evaluation_episodes=args.eval_episodes, calibration_fractions=args.calibration_fractions,
                        evaluation_fractions=args.eval_fractions, seed=args.seed)
    print(json.dumps({k: manifest[k] for k in ("format", "num_calibration_samples", "num_evaluation_samples", "noise_rule")}, indent=2))


if __name__ == "__main__":
    main()
