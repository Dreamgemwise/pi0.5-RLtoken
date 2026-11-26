"""Derive a reproducible starting pose only from the model's insert dataset."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


DATASET_NAME = "fr3_insert_red_block_into_green_block_clean_123eps"
TASK = "Insert the red block into the green block"
DEFAULT_DATASET = Path("/media/mscape/83544E44A9DC06C6/red book") / DATASET_NAME
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "insert_start"
JOINT_LOW = np.array([-2.85, -1.76, -2.85, -3.04, -2.85, 0.40, -2.85])
JOINT_HIGH = np.array([2.85, 1.76, 2.85, -0.15, 2.85, 3.65, 2.85])


def summarize(dataset: Path) -> dict:
    dataset = dataset.resolve(strict=True)
    source_variant = "original_velocity_dataset"
    if dataset.name == DATASET_NAME + "_joint_position":
        provenance = json.loads((dataset / "conversion_report.json").read_text())
        if (
            Path(provenance.get("source_dataset", "")).name != DATASET_NAME
            or provenance.get("action_space") != "absolute_joint_position"
            or provenance.get("joint_coordinate_convention") != "raw_hardware_joints_rad"
            or provenance.get("non_action_columns_verified_unchanged") is not True
            or provenance.get("all_action_rows_verified_against_next_recorded_state") is not True
            or (provenance.get("episodes"), provenance.get("frames"), provenance.get("fps")) != (123, 43210, 15)
        ):
            raise ValueError("Position export must preserve the selected insert dataset's raw joint states")
        source_variant = "verified_position_export_of_original_insert"
    elif dataset.name != DATASET_NAME:
        raise ValueError(f"Only the selected model's dataset is accepted: {DATASET_NAME}")
    info_bytes = (dataset / "meta/info.json").read_bytes()
    info = json.loads(info_bytes)
    if info.get("robot_type") != "franka_fr3" or info.get("total_episodes") != 123:
        raise ValueError("Expected the 123-episode Franka FR3 insert dataset")
    state_feature = info.get("features", {}).get("observation.state", {})
    if (
        state_feature.get("shape") != [8]
        or state_feature.get("names") != [f"joint_{i}" for i in range(7)] + ["gripper_position"]
    ):
        raise ValueError("Expected raw joint-position observations; Cartesian pose datasets cannot be used for reset")
    episodes = [json.loads(line) for line in (dataset / "meta/episodes.jsonl").read_text().splitlines()]
    if len(episodes) != 123 or sorted(e["episode_index"] for e in episodes) != list(range(123)):
        raise ValueError("Insert episode metadata must contain exactly episodes 0..122")
    tasks = [json.loads(line) for line in (dataset / "meta/tasks.jsonl").read_text().splitlines()]
    if tasks != [{"task_index": 0, "task": TASK}]:
        raise ValueError("Dataset task does not match the selected insert model")
    records = []
    for episode in sorted(episodes, key=lambda row: row["episode_index"]):
        if episode["tasks"] != [TASK]:
            raise ValueError(f"Non-insert episode encountered: {episode['episode_index']}")
        index = episode["episode_index"]
        relative = info["data_path"].format(
            episode_chunk=index // info["chunks_size"], episode_index=index
        )
        table = pq.read_table(
            dataset / relative,
            columns=["observation.state", "frame_index", "episode_index", "task_index"],
        )
        frame_indices = np.asarray(table["frame_index"].to_numpy())
        if len(frame_indices) != episode["length"] or np.count_nonzero(frame_indices == 0) != 1:
            raise ValueError(f"Missing or ambiguous frame zero: {relative}")
        row = table.slice(int(np.flatnonzero(frame_indices == 0)[0]), 1).to_pylist()[0]
        state = np.asarray(row["observation.state"], dtype=np.float64)
        if row["episode_index"] != index or row["task_index"] != 0:
            raise ValueError(f"Episode/task index mismatch: {relative}")
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError(f"Invalid raw joint state: {relative}")
        if np.any(state[:7] < JOINT_LOW) or np.any(state[:7] > JOINT_HIGH):
            raise ValueError(f"Initial state outside the controller's joint limits: {relative}")
        records.append({
            "episode_index": index,
            "parquet": relative,
            "frame_index": 0,
            "joints_rad": state[:7].tolist(),
            "gripper_position": float(state[7]),
        })
    joints = np.array([r["joints_rad"] for r in records])
    # A medoid is an actual recorded start, minimizing total joint-space
    # Euclidean distance to all other episode starts. No invented average pose.
    distances = np.linalg.norm(joints[:, None, :] - joints[None, :, :], axis=-1)
    selected_index = int(np.argmin(distances.sum(axis=1)))
    chosen = records[selected_index]
    digest = hashlib.sha256(info_bytes)
    digest.update(json.dumps(records, sort_keys=True, separators=(",", ":")).encode())
    return {
        "dataset_name": DATASET_NAME,
        "dataset_path": str(dataset),
        "source_variant": source_variant,
        "task": TASK,
        "episodes": len(records),
        "method": "medoid of raw frame-zero joint positions across all 123 insert episodes",
        "coordinate_convention": "raw hardware joints in radians; no model joint-7 offset applied",
        "source_sha256": digest.hexdigest(),
        "selected_parquet_sha256": hashlib.sha256(
            (dataset / chosen["parquet"]).read_bytes()
        ).hexdigest(),
        "selected": chosen,
        "statistics_rad": {
            "mean": joints.mean(axis=0).tolist(),
            "median": np.median(joints, axis=0).tolist(),
            "std": joints.std(axis=0).tolist(),
            "min": joints.min(axis=0).tolist(),
            "max": joints.max(axis=0).tolist(),
            "distance_from_selected_p50": float(np.median(distances[selected_index])),
            "distance_from_selected_p95": float(np.quantile(distances[selected_index], 0.95)),
            "distance_from_selected_max": float(distances[selected_index].max()),
        },
        "episode_starts": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = summarize(args.dataset)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir / "insert_start_summary.json"
    target = args.output_dir / "insert_start_joints.txt"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    target.write_text(" ".join(format(q, ".17g") for q in result["selected"]["joints_rad"]) + "\n")
    print(f"Dataset: {result['dataset_path']}")
    print(f"Insert starts analyzed: {result['episodes']}")
    print(f"Representative recorded start: episode {result['selected']['episode_index']}, frame 0")
    print(f"Target hardware joints (rad): {result['selected']['joints_rad']}")
    print(f"Source SHA256: {result['source_sha256']}")
    print(f"Statistics: {report}")
    print(f"Target file: {target}")


if __name__ == "__main__":
    main()
