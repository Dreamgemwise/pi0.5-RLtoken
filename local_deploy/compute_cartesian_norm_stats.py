"""Compute joint-observation / Cartesian-action normalization without GPU or video IO."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from openpi.policies.fr3_cartesian_policy import JOINT7_INPUT_OFFSET_RAD, POSE_NAMES, model_joint_state
from openpi.shared import normalize


REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
CONFIG_NAME = "pi05_fr3_insert_cartesian_flange_server"
DEFAULT_DATASET = REPO_ROOT / "datasets" / DATASET_ID
DEFAULT_OUTPUT = REPO_ROOT / "assets/pi05_fr3_insert_cartesian_flange" / DATASET_ID


def compute(dataset: Path, output: Path, action_horizon: int = 50, *, config_name: str = CONFIG_NAME) -> dict:
    if action_horizon < 1:
        raise ValueError("action_horizon must be positive")
    dataset = dataset.resolve(strict=True)
    info_path = dataset / "meta/info.json"
    info = json.loads(info_path.read_text())
    report = json.loads((dataset / "conversion_report.json").read_text())
    if report.get("action_space") != "absolute_cartesian_pose":
        raise ValueError("Expected the separately exported Cartesian dataset")
    if (report.get("base_frame"), report.get("target_frame")) != ("fr3_link0", "fr3_link8"):
        raise ValueError("Expected nominal base-to-flange poses")
    if report.get("tool_transform_applied") is not False:
        raise ValueError("This recipe assumes no extra tool transform")
    if info["features"]["action"]["names"] != list(POSE_NAMES):
        raise ValueError("Unexpected Cartesian action names")
    if info["features"]["observation.joint_state"]["shape"] != [8] or float(info["fps"]) != 15.0:
        raise ValueError("Expected eight-dimensional joint observations at nominal 15 Hz")
    episodes = [
        json.loads(line) for line in (dataset / "meta/episodes.jsonl").read_text().splitlines() if line.strip()
    ]
    stats = {"state": normalize.RunningStats(), "actions": normalize.RunningStats()}
    source_hashes = {}
    state_count = 0
    for episode in episodes:
        index = int(episode["episode_index"])
        relative = info["data_path"].format(episode_index=index, episode_chunk=index // int(info["chunks_size"]))
        path = (dataset / relative).resolve(strict=True)
        if not path.is_relative_to(dataset):
            raise ValueError("Data path escapes dataset")
        source_hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        table = pq.read_table(path, columns=["observation.joint_state", "observation.state", "action"])
        joints = np.asarray(table["observation.joint_state"].to_pylist(), dtype=np.float32)
        poses = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        expected_shape = (int(episode["length"]), 8)
        if joints.shape != expected_shape or poses.shape != expected_shape or actions.shape != expected_shape:
            raise ValueError(f"Episode {index}: incompatible shape")
        if not np.isfinite(joints).all() or not np.isfinite(poses).all() or not np.isfinite(actions).all():
            raise ValueError(f"Episode {index}: nonfinite values")
        if not np.array_equal(actions[:-1], poses[1:]) or not np.array_equal(actions[-1], poses[-1]):
            raise ValueError(f"Episode {index}: labels are not next Cartesian poses")
        if np.max(np.abs(np.linalg.norm(actions[:, 3:7].astype(np.float64), axis=1) - 1)) > 1e-6:
            raise ValueError(f"Episode {index}: invalid quaternion")
        if not np.array_equal(poses[:, 7], joints[:, 7]):
            raise ValueError(f"Episode {index}: gripper source differs")
        observed = model_joint_state(joints)
        stats["state"].update(observed.astype(np.float64))
        future = np.minimum(
            np.arange(len(actions))[:, None] + np.arange(action_horizon)[None, :], len(actions) - 1
        )
        stats["actions"].update(actions[future].astype(np.float64))
        state_count += len(joints)
    if len(episodes) != info["total_episodes"] or state_count != info["total_frames"]:
        raise ValueError("Dataset totals mismatch")
    normalize.save(output, {key: value.get_statistics() for key, value in stats.items()})
    provenance = {
        "config_name": config_name,
        "dataset": str(dataset),
        "input_state": "raw hardware joint angles + gripper, with model-side q7 offset",
        "dataset_observation_column": "observation.joint_state",
        "action_space": "absolute_cartesian_pose",
        "base_frame": "fr3_link0",
        "target_frame": "fr3_link8",
        "action_components": list(POSE_NAMES),
        "action_units": ["m"] * 3 + ["quaternion_xyzw"] * 4 + ["closed_fraction"],
        "joint7_input_offset_rad": float(JOINT7_INPUT_OFFSET_RAD),
        "joint7_output_offset_rad": 0.0,
        "action_horizon": action_horizon,
        "boundary": "min(observation_index + future_index, last_episode_row)",
        "fps": info["fps"],
        "episodes": len(episodes),
        "state_vectors": state_count,
        "action_vectors_including_horizon_padding": state_count * action_horizon,
        "stat_dimensions": 8,
        "model_action_dimensions_after_padding": 32,
        "method": "OpenPI RunningStats; float64 accumulation; per-episode updates; histogram quantiles",
        "source_info_sha256": hashlib.sha256(info_path.read_bytes()).hexdigest(),
        "conversion_report_sha256": hashlib.sha256((dataset / "conversion_report.json").read_bytes()).hexdigest(),
        "norm_stats_sha256": hashlib.sha256((output / "norm_stats.json").read_bytes()).hexdigest(),
        "source_parquet_sha256": source_hashes,
    }
    (output / "norm_stats_provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {key: value for key, value in provenance.items() if key != "source_parquet_sha256"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--action-horizon", type=int, default=50)
    parser.add_argument("--config-name", default=CONFIG_NAME)
    args = parser.parse_args()
    print(json.dumps(compute(args.dataset, args.output, args.action_horizon, config_name=args.config_name), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
