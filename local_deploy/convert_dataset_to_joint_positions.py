"""Export a separate FR3 LeRobot dataset with next-state position actions.

This performs offline data conversion only. It does not load a model or contact
the robot. Joint targets remain in recorded raw hardware radians.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from prepare_dataset_replay import DEFAULT_DATASET, VELOCITY_NAMES, _metadata


DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / f"{DEFAULT_DATASET.name}_joint_position"
)
POSITION_NAMES = [f"joint_position_{index}" for index in range(7)] + ["gripper_position"]


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _feature_stats(array: np.ndarray) -> dict:
    values = array.astype(np.float64)
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "count": [len(values)],
    }


def convert(source: Path, output: Path) -> dict:
    source = source.resolve(strict=True)
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output already exists; choose a new dataset directory: {output}")
    if output.resolve().is_relative_to(source):
        raise ValueError("Output must be outside the source dataset")
    info, episodes, _ = _metadata(source)
    if info["features"].get("action", {}).get("names") != VELOCITY_NAMES:
        raise ValueError("Expected source actions named joint_velocity_0..6 plus gripper_position")
    metadata_names = {path.name for path in (source / "meta").iterdir()}
    expected_metadata = {"info.json", "tasks.jsonl", "episodes.jsonl", "episodes_stats.jsonl"}
    if metadata_names != expected_metadata:
        raise ValueError(f"Unexpected metadata files; review before copying: {metadata_names ^ expected_metadata}")
    source_hashes = {
        str(path.relative_to(source)): _hash(path)
        for path in (source / "meta").iterdir()
    }
    episode_stats = {}
    for line in (source / "meta/episodes_stats.jsonl").read_text().splitlines():
        row = json.loads(line)
        episode_id = int(row["episode_index"])
        if episode_id in episode_stats:
            raise ValueError(f"Duplicate stats for episode {episode_id}")
        episode_stats[episode_id] = row
    if set(episode_stats) != {int(episode["episode_index"]) for episode in episodes}:
        raise ValueError("Episode statistics do not cover exactly the source episodes")

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.partial-", dir=output.parent))
    try:
        (staging / "meta").mkdir()
        shutil.copy2(source / "meta/tasks.jsonl", staging / "meta/tasks.jsonl")
        shutil.copy2(source / "meta/episodes.jsonl", staging / "meta/episodes.jsonl")
        (staging / "videos").symlink_to(source / "videos", target_is_directory=True)
        all_actions = []
        converted_rows = []
        video_links_checked = 0
        fps = float(info["fps"])
        video_keys = [key for key, feature in info["features"].items() if feature["dtype"] == "video"]
        for episode in episodes:
            episode_id = int(episode["episode_index"])
            episode_chunk = episode_id // int(info["chunks_size"])
            relative = info["data_path"].format(episode_index=episode_id, episode_chunk=episode_chunk)
            source_path = (source / relative).resolve(strict=True)
            if not source_path.is_relative_to(source):
                raise ValueError("Source parquet escapes dataset root")
            source_hashes[relative] = _hash(source_path)
            table = pq.read_table(source_path)
            states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
            old_actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
            if states.shape != (int(episode["length"]), 8) or len(states) < 2:
                raise ValueError(f"Episode {episode_id}: invalid state shape or length")
            if old_actions.shape != states.shape or not np.isfinite(states).all() or not np.isfinite(old_actions).all():
                raise ValueError(f"Episode {episode_id}: invalid state/actions")
            if np.any(states[:, 7] < 0) or np.any(states[:, 7] > 1):
                raise ValueError(f"Episode {episode_id}: gripper closed fraction outside [0,1]")
            if not np.array_equal(old_actions[:-1, 7], states[1:, 7]):
                raise ValueError(f"Episode {episode_id}: source gripper labels are not next-state labels")
            if not np.allclose(old_actions[:-1, :7], np.diff(states[:, :7], axis=0) * fps, rtol=0, atol=2e-6):
                raise ValueError(f"Episode {episode_id}: source velocity labels do not match known contract")
            actions = np.concatenate((states[1:], states[-1:]), axis=0)
            action_field = table.schema.field("action")
            converted = table.set_column(
                table.schema.get_field_index("action"),
                action_field,
                pa.array(actions.tolist(), type=action_field.type),
            )
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(converted, destination)
            # Verify the actual exported file, including all unchanged fields.
            written = pq.read_table(destination)
            written_actions = np.asarray(written["action"].to_pylist(), dtype=np.float32)
            if not np.array_equal(written_actions, actions):
                raise ValueError(f"Episode {episode_id}: action round-trip failed")
            if not written.drop(["action"]).equals(table.drop(["action"])):
                raise ValueError(f"Episode {episode_id}: a non-action column changed")
            updated_stats = copy.deepcopy(episode_stats[episode_id])
            updated_stats["stats"]["action"] = _feature_stats(actions)
            converted_rows.append(updated_stats)
            all_actions.append(actions)
            for key in video_keys:
                relative_video = info["video_path"].format(
                    episode_index=episode_id, episode_chunk=episode_chunk, video_key=key
                )
                if not (staging / relative_video).is_file():
                    raise ValueError(f"Missing linked video: {relative_video}")
                video_links_checked += 1

        if sum(len(actions) for actions in all_actions) != int(info["total_frames"]):
            raise ValueError("Total frame count differs from metadata")
        updated_info = copy.deepcopy(info)
        updated_info["features"]["action"]["names"] = POSITION_NAMES
        _write_json(staging / "meta/info.json", updated_info)
        with (staging / "meta/episodes_stats.jsonl").open("w", encoding="utf-8") as handle:
            for row in converted_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        # Verify the source files stayed unchanged throughout the conversion.
        for relative, expected_hash in source_hashes.items():
            if _hash(source / relative) != expected_hash:
                raise ValueError(f"Source changed during export: {relative}")
        merged = np.concatenate(all_actions)
        report = {
            "source_dataset": str(source),
            "output_dataset": str(output),
            "action_space": "absolute_joint_position",
            "joint_coordinate_convention": "raw_hardware_joints_rad",
            "action_rule": "action[t] = observation.state[t+1]; final action = final state",
            "joint7_output_offset_rad": 0.0,
            "gripper_convention": "closed fraction; 0=open, 1=closed",
            "fps": fps,
            "episodes": len(episodes),
            "frames": len(merged),
            "linked_video_files_checked": video_links_checked,
            "videos_symlink_target": str(source / "videos"),
            "source_files_hash_verified": len(source_hashes),
            "non_action_columns_verified_unchanged": True,
            "all_action_rows_verified_against_next_recorded_state": True,
            "all_final_actions_verified_as_hold": True,
            "action_min": merged.min(axis=0).tolist(),
            "action_max": merged.max(axis=0).tolist(),
            "training_normalization_assets": "not generated; must use separate position-action training stats",
            "source_hashes": source_hashes,
        }
        _write_json(staging / "conversion_report.json", report)
        (staging / "README_POSITION_ACTION.md").write_text(
            "# FR3 insert123: absolute joint-position action dataset\n\n"
            "action[t] = observation.state[t+1]; the final action holds the final state.\n"
            "The first seven action values are raw hardware joint angles in radians;\n"
            "the eighth is gripper closed fraction (0=open, 1=closed).\n"
            "State columns, images, frame indices and the nominal 15 Hz time axis are unchanged.\n"
            "No model-side joint-seven offset was applied to the output targets.\n\n"
            "Videos are shared via an absolute symlink to the source dataset. Keep that source\n"
            "mounted and available. The original dataset was not modified.\n\n"
            "Episode action min/max/mean/std were recomputed. These are dataset metadata,\n"
            "not OpenPI training norm_stats assets. Create a separate training configuration\n"
            "and normalization asset set for position actions, and train a position policy.\n"
            "The existing velocity checkpoint and velocity-integrating execution server\n"
            "must not interpret these position values as joint velocities.\n\n"
            "This conversion does not recover missing physical sensor timestamps or establish\n"
            "image/state synchronization. See conversion_report.json for provenance.\n",
            encoding="utf-8",
        )
        os.rename(staging, output)
    except Exception:
        shutil.rmtree(staging)
        raise
    return {key: value for key, value in report.items() if key != "source_hashes"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(convert(args.source, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
