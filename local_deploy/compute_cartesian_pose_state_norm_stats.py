"""Compute Cartesian-pose observation / Cartesian-action statistics on CPU.

The input is observation.state, already exported as xyz/quaternion-xyzw/gripper.
No joint transformation, J7 offset, video decoding, or model allocation occurs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np
import pyarrow.parquet as pq

from openpi.shared import normalize

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
CONFIG_NAME = "pi05_fr3_insert_cartesian_pose_state_droid_vision_full_action_full_language_lora_40k"
ASSETS_ROOT = "assets/pi05_fr3_cartesian_pose_state_droid_h15"
DEFAULT_DATASET = REPO_ROOT / "datasets" / DATASET_ID
DEFAULT_OUTPUT = REPO_ROOT / ASSETS_ROOT / DATASET_ID
POSE_NAMES = ("x", "y", "z", "quat_x", "quat_y", "quat_z", "quat_w", "gripper_position")
POSE_UNITS = ["m"] * 3 + ["quaternion_xyzw"] * 4 + ["closed_fraction"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:  # noqa: FBT001 - validates a predicate, not an option.
    if not condition:
        raise ValueError(message)


def validate_metadata(info: dict, conversion: dict) -> None:
    for column in ("observation.state", "action"):
        feature = info["features"][column]
        require(feature["names"] == list(POSE_NAMES), f"Unexpected Cartesian names: {column}")
        require(feature["shape"] == [8] and feature["dtype"] == "float32", f"Expected float32 pose8: {column}")
    require(float(info["fps"]) == 15.0, "Expected nominal 15 Hz")
    for key, expected in {
        "action_space": "absolute_cartesian_pose",
        "base_frame": "fr3_link0",
        "target_frame": "fr3_link8",
        "position_units": "m",
        "orientation": "normalized quaternion xyzw with within-episode sign continuity",
        "tool_transform_applied": False,
        "input_joint_convention": "raw hardware radians; no model joint7 offset",
        "action_rule": "action[t]=Cartesian state[t+1]; final action holds final state",
        "original_joint_state_column": "observation.joint_state",
    }.items():
        require(conversion.get(key) == expected, f"Unexpected Cartesian conversion convention: {key}")
    require(
        (conversion["episodes"], conversion["frames"], conversion["fps"])
        == (info["total_episodes"], info["total_frames"], info["fps"]),
        "Conversion and dataset totals differ",
    )


def validate_pose_targets(pose: np.ndarray, action: np.ndarray, length: int) -> None:
    require(length > 0 and pose.shape == action.shape == (length, 8), "Expected nonempty Nx8 pose state/actions")
    require(np.isfinite(pose).all() and np.isfinite(action).all(), "Cartesian data contains nonfinite values")
    require(np.array_equal(action[:-1], pose[1:]), "Actions are not the next recorded Cartesian pose")
    require(np.array_equal(action[-1], pose[-1]), "Final action must hold the final Cartesian pose")
    require(np.all((pose[:, 7] >= 0) & (pose[:, 7] <= 1)), "Gripper is not a closed fraction")
    require(
        np.allclose(np.linalg.norm(pose[:, 3:7].astype(np.float64), axis=1), 1, atol=1e-6, rtol=0),
        "Cartesian quaternion is not unit xyzw",
    )
    require(
        np.all(np.sum(pose[:-1, 3:7].astype(np.float64) * pose[1:, 3:7], axis=1) >= 0),
        "Adjacent quaternion signs are discontinuous",
    )


def future_actions(actions: np.ndarray, action_horizon: int) -> np.ndarray:
    require(action_horizon > 0 and len(actions) > 0, "Positive action horizon and nonempty episode required")
    indices = np.minimum(np.arange(len(actions))[:, None] + np.arange(action_horizon)[None, :], len(actions) - 1)
    return actions[indices]


def compute_statistics(dataset: Path, action_horizon: int = 15, *, config_name: str = CONFIG_NAME) -> tuple[dict, dict]:
    require(action_horizon > 0, "action_horizon must be positive")
    dataset = dataset.resolve(strict=True)
    info_path = dataset / "meta/info.json"
    conversion_path = dataset / "conversion_report.json"
    episodes_path = dataset / "meta/episodes.jsonl"
    info = json.loads(info_path.read_text())
    conversion = json.loads(conversion_path.read_text())
    validate_metadata(info, conversion)
    episodes = [json.loads(line) for line in episodes_path.read_text().splitlines() if line.strip()]
    require(
        len(episodes) == info["total_episodes"]
        and len({episode["episode_index"] for episode in episodes}) == len(episodes),
        "Episode manifest differs",
    )
    stats = {"state": normalize.RunningStats(), "actions": normalize.RunningStats()}
    source_hashes = {}
    state_count = 0
    for episode in episodes:
        index = int(episode["episode_index"])
        relative = info["data_path"].format(episode_index=index, episode_chunk=index // int(info["chunks_size"]))
        path = (dataset / relative).resolve(strict=True)
        require(path.is_relative_to(dataset), "Data path escapes dataset")
        source_hashes[relative] = sha256(path)
        # Deliberately never load observation.joint_state for normalization.
        table = pq.read_table(path, columns=["observation.state", "action"])
        pose = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        validate_pose_targets(pose, actions, int(episode["length"]))
        stats["state"].update(pose.astype(np.float64))
        stats["actions"].update(future_actions(actions, action_horizon).astype(np.float64))
        state_count += len(pose)
    require(state_count == info["total_frames"], "Dataset frame total differs")
    provenance = {
        "config_name": config_name,
        "dataset": str(dataset),
        "input_state": "absolute Cartesian xyz/quaternion_xyzw/gripper; no joint preprocessing",
        "observation_state": "cartesian_pose_plus_gripper",
        "dataset_observation_column": "observation.state",
        "state_components": list(POSE_NAMES),
        "state_units": POSE_UNITS,
        "state_layout": "xyz_quaternion_xyzw_gripper_closed_fraction",
        "state_dim": 8,
        "action_space": "absolute_cartesian_pose",
        "base_frame": "fr3_link0",
        "target_frame": "fr3_link8",
        "pose_kind": "nominal_model_base_to_flange_fk",
        "conversion_pose_kind": conversion.get("pose_kind"),
        "state_base_frame": "fr3_link0",
        "state_target_frame": "fr3_link8",
        "state_position_units": "m",
        "state_orientation": "quaternion_xyzw",
        "state_pose_kind": "nominal_model_base_to_flange_fk",
        "state_gripper_convention": "closed_fraction",
        "measured_historical_tcp_verified": False,
        "tool_transform_applied": False,
        "action_components": list(POSE_NAMES),
        "action_units": POSE_UNITS,
        "joint7_input_offset_rad": 0.0,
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
        "source_info_sha256": sha256(info_path),
        "source_episodes_sha256": sha256(episodes_path),
        "conversion_report_sha256": sha256(conversion_path),
        "source_parquet_sha256": source_hashes,
    }
    return {key: value.get_statistics() for key, value in stats.items()}, provenance


def compute(dataset: Path, output: Path, action_horizon: int = 15, *, config_name: str = CONFIG_NAME) -> dict:
    stats, provenance = compute_statistics(dataset, action_horizon, config_name=config_name)
    normalize.save(output, stats)
    provenance["norm_stats_sha256"] = sha256(output / "norm_stats.json")
    (output / "norm_stats_provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    return {key: value for key, value in provenance.items() if key != "source_parquet_sha256"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--action-horizon", type=int, default=15)
    parser.add_argument("--config-name", default=CONFIG_NAME)
    args = parser.parse_args()
    print(json.dumps(compute(args.dataset, args.output, args.action_horizon, config_name=args.config_name), indent=2))


if __name__ == "__main__":
    main()
