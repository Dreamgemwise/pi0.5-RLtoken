"""Normalize actual same-observation-anchor FIRe chunks, not audit row deltas."""

from __future__ import annotations

import argparse
from datetime import UTC
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pyarrow.parquet as pq

from openpi.policies.fr3_fire_policy import relative_pose_si
from openpi.policies.fr3_fire_policy import si_to_native_actions
from openpi.shared import normalize

ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_fire_eef_delta7"
DEFAULT_DATASET = ROOT / "datasets" / DATASET_ID
DEFAULT_OUTPUT = ROOT / "assets/pi05_fr3_fire_delta7" / DATASET_ID


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def anchored_chunks(
    state: np.ndarray, next_pose: np.ndarray, next_gripper: np.ndarray, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    """Same target sampling and tail hold as the LeRobot future sequence loader."""
    state = np.asarray(state, np.float32)
    next_pose = np.asarray(next_pose, np.float32)
    next_gripper = np.asarray(next_gripper, np.float32)
    if horizon < 1 or state.ndim != 2 or state.shape[1] != 9 or next_pose.shape != (len(state), 7) or not len(state):
        raise ValueError("Expected Nx9 observations, Nx7 next poses and a positive horizon")
    if next_gripper.shape != (len(state), 1):
        raise ValueError("Expected Nx1 next-gripper targets")
    if not all(np.isfinite(value).all() for value in (state, next_pose, next_gripper)):
        raise ValueError("Nonfinite observation or target")
    if np.any((next_gripper < 0) | (next_gripper > 1)):
        raise ValueError("Gripper targets must be closed fractions in [0,1]")
    future = np.arange(len(state))[:, None] + np.arange(horizon)[None, :]
    valid = future < len(state)
    indices = np.minimum(future, len(state) - 1)
    target = next_pose[indices]
    actions_si = relative_pose_si(state[:, None, :7], target)
    native = si_to_native_actions(actions_si, position_scale_m=0.05).astype(np.float32)
    native = np.concatenate([native, next_gripper[indices]], axis=-1)
    if native.shape != (len(state), horizon, 7) or not np.isfinite(native).all():
        raise ValueError("Invalid anchored FIRe actions")
    return native, valid


def compute(
    dataset: Path,
    output: Path,
    horizon: int = 15,
    config_name: str = "pi05_fr3_fire_delta7_droid_vision_full_action_full_language_lora_40k",
) -> dict:
    if horizon < 1:
        raise ValueError("Horizon must be positive")
    dataset = dataset.resolve(strict=True)
    output = output.absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(dataset):
        raise ValueError("Use a new normalization directory outside the dataset")
    info_path = dataset / "meta/info.json"
    report_path = dataset / "conversion_report.json"
    info, report = (json.loads(path.read_text()) for path in [info_path, report_path])
    if (
        report.get("action_space") != "eef_relative_pose_delta7_si"
        or report.get("training_target_column") != "target.eef_pose"
        or report.get("training_gripper_target_column") != "target.gripper_position"
    ):
        raise ValueError("Expected FIRe seven-valid-dimensional dataset with absolute pose and gripper targets")
    if (report.get("base_frame"), report.get("target_frame"), report.get("tool_transform_applied")) != (
        "fr3_link0",
        "fr3_link8",
        False,
    ):
        raise ValueError("Unexpected pose coordinate provenance")
    if info["features"]["observation.state"]["shape"] != [9] or info["features"]["action"]["shape"] != [8]:
        raise ValueError("Expected nine-dimensional observations and eight stored action channels")
    if (info["features"]["target.eef_pose"]["shape"] != [7]
            or info["features"]["target.gripper_position"]["shape"] != [1]
            or float(info["fps"]) != 15):
        raise ValueError("Expected absolute pose7/gripper1 targets and nominal 15Hz")
    episodes = [json.loads(line) for line in (dataset / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
    running = {"state": normalize.RunningStats(), "actions": normalize.RunningStats()}
    hashes = {}
    count = valid_count = padded_count = 0
    for episode in episodes:
        index = int(episode["episode_index"])
        relative = info["data_path"].format(episode_index=index, episode_chunk=index // int(info["chunks_size"]))
        path = (dataset / relative).resolve(strict=True)
        if not path.is_relative_to(dataset):
            raise ValueError("Parquet escapes dataset")
        hashes[relative] = sha256(path)
        table = pq.read_table(
            path, columns=["observation.state", "observation.joint_state", "target.eef_pose", "target.gripper_position", "action"]
        )
        state = np.asarray(table["observation.state"].to_pylist(), np.float32)
        target = np.asarray(table["target.eef_pose"].to_pylist(), np.float32)
        target_gripper = np.asarray(table["target.gripper_position"].to_pylist(), np.float32)
        original_gripper = np.asarray(table["observation.joint_state"].to_pylist(), np.float32)[:, 7:8]
        audit = np.asarray(table["action"].to_pylist(), np.float32)
        if len(state) != int(episode["length"]) or audit.shape != (len(state), 8):
            raise ValueError("Dataset row count or eight-dimensional audit action shape mismatch")
        expected_next = np.concatenate([state[1:, :7], state[-1:, :7]])
        if not np.array_equal(target, expected_next):
            raise ValueError("Absolute targets must be the next recorded pose, holding the final pose")
        expected_gripper = np.concatenate([original_gripper[1:], original_gripper[-1:]])
        if not np.array_equal(target_gripper, expected_gripper) or not np.array_equal(audit[:, 6:7], target_gripper):
            raise ValueError("Gripper targets must be the next recorded closed fraction, holding the final state")
        if not np.array_equal(audit[:, 7], np.zeros(len(state), np.float32)):
            raise ValueError("Eighth action channel must be exact zero padding")
        expected_audit = relative_pose_si(state[:, :7], target).astype(np.float32)
        if not np.allclose(audit[:, :6], expected_audit, atol=1e-7, rtol=0):
            raise ValueError("SI audit action differs from current-to-next relative pose")
        native, valid = anchored_chunks(state, target, target_gripper, horizon)
        running["state"].update(state.astype(np.float64))
        running["actions"].update(native.astype(np.float64))
        count += len(state)
        valid_count += int(valid.sum())
        padded_count += int((~valid).sum())
    if len(episodes) != int(info["total_episodes"]) or count != int(info["total_frames"]):
        raise ValueError("Dataset totals mismatch")
    if count < 2:
        raise ValueError("Need at least two observation vectors for statistics")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.partial-", dir=output.parent))
    try:
        normalize.save(staging, {name: value.get_statistics() for name, value in running.items()})
        provenance = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "config_name": config_name,
            "dataset": str(dataset),
            "phase": report["phase"],
            "action_space": "eef_relative_pose_delta7_native",
            "action_dimensions": 7,
            "wire_action_dimensions": 8,
            "zero_padding_column": 7,
            "padding_dimensions_excluded_from_norm": True,
            "observation_dimensions": 9,
            "action_horizon": horizon,
            "executed_chunk_length": 8,
            "action_sequence_key": "target.eef_pose",
            "gripper_sequence_key": "target.gripper_position",
            "action_sequence_keys": ["target.eef_pose", "target.gripper_position"],
            "action_anchor": "observation.state[:7] shared by every future row",
            "input_quaternion": "wxyz",
            "target_quaternion": "wxyz",
            "rotation": "relative Euler xyz radians",
            "action_units": ["0.05m"] * 3 + ["rad"] * 3 + ["closed_fraction"],
            "native_translation_scale_m": 0.05,
            "base_frame": "fr3_link0",
            "target_frame": "fr3_link8",
            "pose_kind": "nominal_model_base_to_flange_fk",
            "boundary": "target[min(t+h,last)] relative to observation[t], h=0..H-1; target already stores next pose",
            "normalization_includes_terminal_padding": True,
            "loss_validity_rule": "valid iff t+h < episode_length; episode-overflow future rows masked from training loss",
            "fps": info["fps"],
            "episodes": len(episodes),
            "state_vectors": count,
            "action_vectors_including_horizon_padding": count * horizon,
            "valid_action_vectors": valid_count,
            "padded_action_vectors": padded_count,
            "model_action_dimensions_after_padding": 32,
            "gripper_action_trained": True,
            "derived_symmetric_finger_observation": True,
            "historical_force_available": False,
            "third_camera_available": False,
            "tool_transform_applied": False,
            "hardware_verified": False,
            "method": "OpenPI RunningStats; float64 accumulation over float32 model labels; episode-wise histograms",
            "source_info_sha256": sha256(info_path),
            "conversion_report_sha256": sha256(report_path),
            "norm_stats_sha256": sha256(staging / "norm_stats.json"),
            "source_parquet_sha256": hashes,
            "robot_connections": 0,
        }
        (staging / "norm_stats_provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
        if (
            sha256(info_path) != provenance["source_info_sha256"]
            or sha256(report_path) != provenance["conversion_report_sha256"]
        ):
            raise ValueError("Dataset metadata changed while computing statistics")
        for relative, digest in hashes.items():
            if sha256(dataset / relative) != digest:
                raise ValueError("Dataset parquet changed while computing statistics")
        os.rename(staging, output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {key: value for key, value in provenance.items() if key != "source_parquet_sha256"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--action-horizon", type=int, default=15)
    parser.add_argument("--config-name", default="pi05_fr3_fire_delta7_droid_vision_full_action_full_language_lora_40k")
    args = parser.parse_args()
    print(
        json.dumps(
            compute(args.dataset, args.output, args.action_horizon, args.config_name), ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
