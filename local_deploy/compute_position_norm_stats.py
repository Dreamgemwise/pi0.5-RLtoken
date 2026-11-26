"""Compute FR3 position-policy stats without opening cameras or decoding videos.

Matches the training loader's numerical contract: raw position actions, a
pi/4 offset on observed joint seven only, and future chunks padded at
the episode boundary by repeating the last action. Uses OpenPI RunningStats.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from openpi.shared import normalize


REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_joint_position"
CONFIG_NAME = "pi05_fr3_insert_joint_position"
DEFAULT_DATASET = REPO_ROOT / "datasets" / DATASET_ID
DEFAULT_OUTPUT = REPO_ROOT / "assets" / CONFIG_NAME / DATASET_ID
JOINT7_INPUT_OFFSET_RAD = np.float32(np.pi / 4)


def compute(dataset: Path, output: Path, action_horizon: int = 50, *, config_name: str = CONFIG_NAME) -> dict:
    if action_horizon < 1:
        raise ValueError("action_horizon must be positive")
    dataset = dataset.resolve(strict=True)
    info = json.loads((dataset / "meta/info.json").read_text())
    report = json.loads((dataset / "conversion_report.json").read_text())
    if report.get("action_space") != "absolute_joint_position":
        raise ValueError("Expected the separately exported absolute-position dataset")
    if info["features"]["action"]["names"] != [f"joint_position_{i}" for i in range(7)] + ["gripper_position"]:
        raise ValueError("Dataset action names do not match raw absolute-position targets")
    if float(info["fps"]) != 15.0:
        raise ValueError("This position policy uses the source insert dataset's 15 Hz time axis")
    episodes = [
        json.loads(line)
        for line in (dataset / "meta/episodes.jsonl").read_text().splitlines()
        if line.strip()
    ]
    stats = {"state": normalize.RunningStats(), "actions": normalize.RunningStats()}
    state_count = 0
    action_count = 0
    source_hashes = {}
    for episode in episodes:
        episode_id = int(episode["episode_index"])
        relative = info["data_path"].format(
            episode_index=episode_id, episode_chunk=episode_id // int(info["chunks_size"])
        )
        parquet = (dataset / relative).resolve(strict=True)
        if not parquet.is_relative_to(dataset):
            raise ValueError("Data path escapes dataset")
        source_hashes[relative] = hashlib.sha256(parquet.read_bytes()).hexdigest()
        table = pq.read_table(parquet, columns=["observation.state", "action"])
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        if state.shape != (int(episode["length"]), 8) or actions.shape != state.shape:
            raise ValueError(f"Episode {episode_id}: incompatible shape")
        if not np.isfinite(state).all() or not np.isfinite(actions).all():
            raise ValueError(f"Episode {episode_id}: nonfinite data")
        if not np.array_equal(actions[:-1], state[1:]) or not np.array_equal(actions[-1], state[-1]):
            raise ValueError(f"Episode {episode_id}: targets are not next recorded positions")
        # FR3Repack transforms observed q7, while actions stay hardware angles.
        observed = state.copy()
        observed[:, 6] -= JOINT7_INPUT_OFFSET_RAD
        stats["state"].update(observed.astype(np.float64))
        query_indices = np.minimum(
            np.arange(len(actions))[:, None] + np.arange(action_horizon)[None, :],
            len(actions) - 1,
        )
        chunks = actions[query_indices]
        stats["actions"].update(chunks.astype(np.float64))
        state_count += len(state)
        action_count += len(state) * action_horizon
    if len(episodes) != int(info["total_episodes"]) or state_count != int(info["total_frames"]):
        raise ValueError("Dataset totals disagree with actual data")
    result = {key: accumulator.get_statistics() for key, accumulator in stats.items()}
    normalize.save(output, result)
    provenance = {
        "config_name": config_name,
        "dataset": str(dataset),
        "action_space": "joint_position",
        "action_units": ["rad"] * 7 + ["closed_fraction"],
        "joint7_input_offset_rad": float(JOINT7_INPUT_OFFSET_RAD),
        "joint7_output_offset_rad": 0.0,
        "action_horizon": action_horizon,
        "boundary": "min(observation_index + future_index, last_episode_row)",
        "fps": float(info["fps"]),
        "episodes": len(episodes),
        "state_vectors": state_count,
        "action_vectors_including_horizon_padding": action_count,
        "stat_dimensions": 8,
        "model_action_dimensions_after_padding": 32,
        "method": "OpenPI RunningStats; float64 accumulation; per-episode updates; histogram quantiles",
        "source_info_sha256": hashlib.sha256((dataset / "meta/info.json").read_bytes()).hexdigest(),
        "norm_stats_sha256": hashlib.sha256((output / "norm_stats.json").read_bytes()).hexdigest(),
        "source_parquet_sha256": source_hashes,
    }
    (output / "norm_stats_provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n"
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
