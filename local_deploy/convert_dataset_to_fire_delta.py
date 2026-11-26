"""Export FIRe preparation data from recorded nominal FR3 flange poses.

No hardware is opened. ``action`` is an eight-column audit/wire record:
six SI pose deltas, next gripper, and zero padding. Training uses absolute
``target.eef_pose`` and ``target.gripper_position`` to build seven valid labels.
"""

from __future__ import annotations

import argparse
import copy
from datetime import UTC
from datetime import datetime
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from openpi.policies.fr3_fire_policy import observation_state_from_pose
from openpi.policies.fr3_fire_policy import relative_pose_si

ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_fire_eef_delta7"
DEFAULT_SOURCE = ROOT / "datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
DEFAULT_OUTPUT = ROOT / "datasets" / DATASET_ID
POSE_NAMES = ["x", "y", "z", "quat_w", "quat_x", "quat_y", "quat_z"]
STATE_NAMES = [*POSE_NAMES, "derived_finger_left_m", "derived_finger_right_m"]
ACTION_NAMES = ["delta_x", "delta_y", "delta_z", "delta_roll_x", "delta_pitch_y", "delta_yaw_z", "gripper_closed_fraction", "zero_padding"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def stats(values: np.ndarray) -> dict:
    values = np.asarray(values, np.float64)
    # LeRobot represents scalar fields as shape [1], even though Parquet
    # stores frame indices, timestamps and availability flags as scalars.
    # aggregate_stats rejects zero-dimensional feature statistics.
    if values.ndim == 1:
        values = values[:, None]
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "count": [len(values)],
    }


def select_segment(gripper: np.ndarray, phase: str, threshold: float) -> tuple[int, int] | None:
    """First continuous closed candidate only; this does not detect a grasp."""
    gripper = np.asarray(gripper)
    if gripper.ndim != 1 or not len(gripper) or not np.isfinite(gripper).all():
        raise ValueError("Expected nonempty finite gripper sequence")
    if not 0 < threshold < 1:
        raise ValueError("Gripper threshold must be strictly between zero and one")
    if phase == "all":
        return 0, len(gripper)
    if phase != "closed":
        raise ValueError("phase must be all or closed")
    closed = gripper >= threshold
    indices = np.flatnonzero(closed)
    if not len(indices):
        return None
    start = int(indices[0])
    reopened = np.flatnonzero(~closed[start:])
    return start, start + int(reopened[0]) if len(reopened) else len(gripper)


def make_labels(pose_xyzw_gripper: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source = np.asarray(pose_xyzw_gripper, np.float32)
    if source.ndim != 2 or source.shape[1] != 8 or not len(source) or not np.isfinite(source).all():
        raise ValueError("Expected Nx8 finite absolute flange poses")
    if np.any((source[:, 7] < 0) | (source[:, 7] > 1)):
        raise ValueError("Invalid gripper closed fraction")
    pose = source[:, [0, 1, 2, 6, 3, 4, 5]].copy()
    if np.max(np.abs(np.linalg.norm(pose[:, 3:7], axis=1) - 1)) > 1e-5:
        raise ValueError("Invalid source quaternion")
    state = observation_state_from_pose(pose, source[:, 7]).astype(np.float32)
    # Use the same normalized, canonical wxyz quaternion as policy input.
    pose = state[:, :7]
    target = np.concatenate([pose[1:], pose[-1:]], axis=0)
    action = relative_pose_si(pose, target).astype(np.float32)
    action[-1] = 0  # Explicit terminal hold; avoid round-off artifacts in audit labels.
    next_gripper = np.concatenate([source[1:, 7:8], source[-1:, 7:8]])
    action = np.concatenate([action, next_gripper, np.zeros_like(next_gripper)], axis=1)
    return state, target, action


def _trim_video(source: Path, output: Path, start: int, stop: int, fps: int) -> dict:
    """Decode exact source frame indices, encode lossless RGB, verify all pixels."""
    import av  # noqa: PLC0415

    output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    count = 0
    sum_pixel = np.zeros(3, np.float64)
    sum_sq = np.zeros(3, np.float64)
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    pixels = 0
    stream = None
    with av.open(str(source)) as inp, av.open(str(output), mode="w") as out:
        for index, frame in enumerate(inp.decode(video=0)):
            if index < start:
                continue
            if index >= stop:
                break
            rgb = frame.to_ndarray(format="rgb24")
            if stream is None:
                stream = out.add_stream("libx264rgb", rate=Fraction(fps, 1))
                stream.width, stream.height = rgb.shape[1], rgb.shape[0]
                stream.pix_fmt = "rgb24"
                stream.options = {"crf": "0", "preset": "veryfast"}
            digest.update(rgb.tobytes())
            flat = rgb.reshape(-1, 3).astype(np.float64) / 255
            sum_pixel += flat.sum(axis=0)
            sum_sq += (flat * flat).sum(axis=0)
            pixels += len(flat)
            low = np.minimum(low, flat.min(axis=0))
            high = np.maximum(high, flat.max(axis=0))
            encoded = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            encoded.pts = count
            encoded.time_base = Fraction(1, fps)
            for packet in stream.encode(encoded):
                out.mux(packet)
            count += 1
        if stream is not None:
            for packet in stream.encode():
                out.mux(packet)
    if count != stop - start:
        raise ValueError(f"Source video is short: {source}, expected {stop - start}, got {count}")
    verify_digest = hashlib.sha256()
    decoded = 0
    with av.open(str(output)) as inp:
        for frame in inp.decode(video=0):
            verify_digest.update(frame.to_ndarray(format="rgb24").tobytes())
            decoded += 1
    if decoded != count or verify_digest.hexdigest() != digest.hexdigest():
        raise ValueError("Lossless selected-frame video verification failed")
    mean = sum_pixel / pixels

    def reshape(values):
        return np.asarray(values).reshape(3, 1, 1).tolist()

    return {
        "frames": count,
        "source_frame_start": start,
        "source_frame_stop_exclusive": stop,
        "source_selected_decoded_rgb_sha256": digest.hexdigest(),
        "output_decoded_rgb_matches_source": True,
        "output_sha256": sha256(output),
        "stats": {
            "min": reshape(low),
            "max": reshape(high),
            "mean": reshape(mean),
            "std": reshape(np.sqrt(np.maximum(0, sum_sq / pixels - mean * mean))),
            "count": [count],
        },
    }


def convert(source: Path, output: Path, phase: str = "all", threshold: float = 0.5) -> dict:
    source = source.resolve(strict=True)
    output = output.absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source):
        raise ValueError("Use a new output directory outside the source dataset")
    if phase not in {"all", "closed"} or not 0 < threshold < 1:
        raise ValueError("Invalid phase or gripper threshold")
    info = json.loads((source / "meta/info.json").read_text())
    source_report = json.loads((source / "conversion_report.json").read_text())
    if (source_report.get("action_space"), source_report.get("base_frame"), source_report.get("target_frame")) != (
        "absolute_cartesian_pose",
        "fr3_link0",
        "fr3_link8",
    ) or source_report.get("tool_transform_applied") is not False:
        raise ValueError("Expected previously audited nominal flange dataset without tool transform")
    if int(info["fps"]) != 15:
        raise ValueError("Expected nominal 15Hz dataset")
    episodes = [json.loads(line) for line in (source / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
    original_stats = {
        int(row["episode_index"]): row["stats"]
        for row in map(json.loads, (source / "meta/episodes_stats.jsonl").read_text().splitlines())
    }
    source_hashes = {str(p.relative_to(source)): sha256(p) for p in (source / "meta").iterdir() if p.is_file()}
    source_hashes["conversion_report.json"] = sha256(source / "conversion_report.json")
    if (source / "kinematics").is_dir():
        source_hashes.update(
            {str(p.relative_to(source)): sha256(p) for p in (source / "kinematics").rglob("*") if p.is_file()}
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.partial-", dir=output.parent))
    try:
        (staging / "meta").mkdir()
        shutil.copy2(source / "meta/tasks.jsonl", staging / "meta/tasks.jsonl")
        if (source / "kinematics").is_dir():
            shutil.copytree(source / "kinematics", staging / "kinematics")
        if phase == "all":
            (staging / "videos").symlink_to(source / "videos", target_is_directory=True)
        new_info = copy.deepcopy(info)
        features = new_info["features"]
        features["source.absolute_flange_pose"] = copy.deepcopy(info["features"]["observation.state"])
        features["source.absolute_action"] = copy.deepcopy(info["features"]["action"])
        features["observation.state"] = {"dtype": "float32", "shape": [9], "names": STATE_NAMES}
        features["target.eef_pose"] = {"dtype": "float32", "shape": [7], "names": POSE_NAMES}
        features["target.gripper_position"] = {"dtype": "float32", "shape": [1], "names": ["gripper_closed_fraction"]}
        features["action"] = {"dtype": "float32", "shape": [8], "names": ACTION_NAMES}
        for name in ["source.frame_index", "source.episode_index", "source.index"]:
            features[name] = {"dtype": "int64", "shape": [1]}
        features["source.timestamp"] = {"dtype": "float32", "shape": [1]}
        for name in ["phase.gripper_closed_candidate", "observation.force_available", "observation.tcp_measured"]:
            features[name] = {"dtype": "bool", "shape": [1]}
        video_keys = [name for name, feature in features.items() if feature["dtype"] == "video"]
        if len(video_keys) != 2:
            raise ValueError("Expected two recorded views; do not invent a third camera")
        new_episodes, episode_stats, origins, skipped, video_records = [], [], [], [], []
        arrays = {name: [] for name in ["observation.state", "target.eef_pose", "target.gripper_position", "action"]}
        global_index = 0
        source_frames = 0
        for original in episodes:
            old_index = int(original["episode_index"])
            source_rel = info["data_path"].format(
                episode_index=old_index, episode_chunk=old_index // info["chunks_size"]
            )
            source_path = (source / source_rel).resolve(strict=True)
            if not source_path.is_relative_to(source):
                raise ValueError("Source parquet escapes dataset")
            source_hashes[source_rel] = sha256(source_path)
            table = pq.read_table(source_path)
            pose = np.asarray(table["observation.state"].to_pylist(), np.float32)
            joint = np.asarray(table["observation.joint_state"].to_pylist(), np.float32)
            if pose.shape != joint.shape or pose.shape != (int(original["length"]), 8) or not np.isfinite(joint).all():
                raise ValueError("Invalid source joint/pose shape")
            source_frames += len(pose)
            segment = select_segment(pose[:, 7], phase, threshold)
            if segment is None:
                skipped.append({"source_episode": old_index, "reason": "no_closed_candidate"})
                continue
            start, stop = segment
            index, count = len(new_episodes), stop - start
            state, target, action = make_labels(pose[start:stop])
            selected = table.slice(start, count)
            columns = {
                name: selected[name] for name in selected.column_names if name not in {"observation.state", "action"}
            }
            columns.update(
                {
                    "source.absolute_flange_pose": selected["observation.state"],
                    "source.absolute_action": selected["action"],
                }
            )
            for name in ["frame_index", "episode_index", "index", "timestamp"]:
                columns["source." + name] = selected[name]
            columns.update(
                {
                    "observation.state": pa.array(state.tolist(), type=pa.list_(pa.float32())),
                    "target.eef_pose": pa.array(target.tolist(), type=pa.list_(pa.float32())),
                    "target.gripper_position": pa.array(action[:, 6:7].tolist(), type=pa.list_(pa.float32())),
                    "action": pa.array(action.tolist(), type=pa.list_(pa.float32())),
                    "frame_index": pa.array(np.arange(count), type=pa.int64()),
                    "episode_index": pa.array(np.full(count, index), type=pa.int64()),
                    "index": pa.array(np.arange(global_index, global_index + count), type=pa.int64()),
                    "timestamp": pa.array(np.arange(count, dtype=np.float32) / int(info["fps"]), type=pa.float32()),
                    "phase.gripper_closed_candidate": pa.array(pose[start:stop, 7] >= threshold),
                    "observation.force_available": pa.array(np.zeros(count, dtype=bool)),
                    "observation.tcp_measured": pa.array(np.zeros(count, dtype=bool)),
                }
            )
            converted = pa.table(columns)
            relative = info["data_path"].format(episode_index=index, episode_chunk=index // info["chunks_size"])
            dest = staging / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(converted, dest)
            written = pq.read_table(dest)
            for name, values in [("observation.state", state), ("target.eef_pose", target),
                                 ("target.gripper_position", action[:, 6:7]), ("action", action)]:
                if not np.array_equal(np.asarray(written[name].to_pylist(), np.float32), values):
                    raise ValueError(f"Parquet round-trip failed: {name}")
                arrays[name].append(values)
            if not written["observation.joint_state"].equals(selected["observation.joint_state"]):
                raise ValueError("Original joint observations changed")
            current_stats = {name: stats(np.asarray(written[name].to_pylist())) for name in written.column_names}
            for key in video_keys:
                src_video = source / info["video_path"].format(
                    episode_index=old_index, episode_chunk=old_index // info["chunks_size"], video_key=key
                )
                # Hash referenced videos too: selected source frames can never be
                # silently changed by this exporter, including shared symlinks.
                source_hashes[str(src_video.relative_to(source))] = sha256(src_video)
                if phase == "closed":
                    dest_video = staging / info["video_path"].format(
                        episode_index=index, episode_chunk=index // info["chunks_size"], video_key=key
                    )
                    details = _trim_video(src_video, dest_video, start, stop, int(info["fps"]))
                    current_stats[key] = details.pop("stats")
                    video_records.append(
                        dict(episode_index=index, source_episode_index=old_index, video_key=key, **details)
                    )
                    features[key]["info"]["video.codec"] = "h264"
                    features[key]["info"]["video.pix_fmt"] = "gbrp"
                else:
                    if index != old_index:
                        raise ValueError("Full-video aliases require unchanged episode indices")
                    current_stats[key] = copy.deepcopy(original_stats[old_index][key])
            new_episodes.append({**original, "episode_index": index, "length": count})
            episode_stats.append({"episode_index": index, "stats": current_stats})
            origins.append(
                {
                    "episode_index": index,
                    "source_episode_index": old_index,
                    "source_frame_start": start,
                    "source_frame_stop_exclusive": stop,
                    "length": count,
                }
            )
            global_index += count
        if source_frames != int(info["total_frames"]) or len(episodes) != int(info["total_episodes"]):
            raise ValueError("Source metadata totals do not match parquet")
        if not new_episodes:
            raise ValueError("No episodes satisfy selected phase")
        new_info.update(
            total_episodes=len(new_episodes),
            total_frames=global_index,
            total_videos=len(new_episodes) * len(video_keys),
            total_chunks=(len(new_episodes) - 1) // int(info["chunks_size"]) + 1,
            splits={"train": f"0:{len(new_episodes)}"},
        )
        write_json(staging / "meta/info.json", new_info)
        for name, rows in [
            ("episodes.jsonl", new_episodes),
            ("episodes_stats.jsonl", episode_stats),
            ("episode_origins.jsonl", origins),
        ]:
            (staging / "meta" / name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        write_json(
            staging / "meta/stats.json", {name: stats(np.concatenate(values)) for name, values in arrays.items()}
        )
        for rel, expected in source_hashes.items():
            if sha256(source / rel) != expected:
                raise ValueError(f"Source file changed during export: {rel}")
        report = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "source_dataset": str(source),
            "output_dataset": str(output),
            "episodes": len(new_episodes),
            "frames": global_index,
            "fps": info["fps"],
            "phase": phase,
            "phase_rule": "all recorded rows"
            if phase == "all"
            else "first continuous gripper_closed_fraction >= threshold segment",
            "closed_threshold": threshold,
            "closed_candidate_is_successful_grasp": False,
            "action_space": "eef_relative_pose_delta7_si",
            "action_components": ACTION_NAMES,
            "action_units": ["m"] * 3 + ["rad"] * 3 + ["closed_fraction", "zero_padding"],
            "action_dimensions_valid": 7,
            "action_dimensions_stored": 8,
            "zero_padding_column": 7,
            "action_column_semantics": "one-step SI audit label; not the model future chunk",
            "training_target_column": "target.eef_pose",
            "training_gripper_target_column": "target.gripper_position",
            "training_action_sequence_keys": ["target.eef_pose", "target.gripper_position"],
            "training_action_rule": "relative targets at t+h+1 (tail-held) anchored at observation pose t",
            "rotation": "relative rotation R_anchor.T @ R_target, Euler xyz (extrinsic) radians",
            "chunk_anchor": "same observation pose for every future row; never integrate rowwise audit deltas",
            "fire_native_translation_scale_m": 0.05,
            "native_action_rule": "SI displacement divided by 0.05; Euler radians unchanged",
            "base_frame": "fr3_link0",
            "target_frame": "fr3_link8",
            "pose_kind": "nominal_model_base_to_flange_fk",
            "tool_transform_applied": False,
            "historical_tcp_measured": False,
            "historical_force_available": False,
            "fixed_part_pose_available": False,
            "successful_insertion_labels_available": False,
            "camera_exposure_timestamps_available": False,
            "gripper_observation": "derived symmetric finger joints: width=0.08*(1-closed_fraction), each finger=width/2; not separately measured",
            "observed_state_components": STATE_NAMES,
            "original_gripper_preserved_in": "observation.joint_state[7]",
            "original_joint_observation": "observation.joint_state",
            "original_velocity_action": "source.action",
            "third_camera_available": False,
            "videos_mode": "source symlinks" if phase == "all" else "lossless RGB selected-frame re-encoding",
            "video_rgb_verification": video_records,
            "skipped_source_episodes": skipped,
            "episode_origins": origins,
            "source_files_hash_verified": len(source_hashes),
            "source_files_unchanged": True,
            "source_hashes": source_hashes,
            "urdf_sha256": source_report.get("model_sha256"),
            "robot_connections": 0,
            "hardware_verified": False,
        }
        write_json(staging / "conversion_report.json", report)
        (staging / "README_FIRE.md").write_text(
            "# FIRe preparation dataset\n\n"
            "Action audit/wire is [SI delta6, next gripper closed fraction, zero padding].\n"
            "Training uses target.eef_pose and target.gripper_position to build seven\n"
            "valid SAME-OBSERVATION-ANCHOR future labels; divide only xyz by 0.05.\n"
            "The eighth output is constant zero padding and must be excluded from loss.\n"
            "Euler xyz is a relative rotation, never world Euler subtraction or rotvec.\n"
            "Poses are nominal URDF flange FK, not measured historical fingertip/TCP.\n"
            "Finger observations are symmetric estimates derived from recorded closed fraction.\n"
            "No historical force, third camera, fixed-object pose or insertion-success truth is invented.\n"
            "Closed phase selects a gripper-state candidate, not verified successful grasp.\n"
            "Original observations, velocity actions, flange targets and source indices are retained.\n",
            encoding="utf-8",
        )
        os.rename(staging, output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {
        key: value
        for key, value in report.items()
        if key not in {"source_hashes", "episode_origins", "video_rgb_verification"}
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--phase", choices=["all", "closed"], default="all")
    parser.add_argument("--closed-threshold", type=float, default=0.5)
    args = parser.parse_args()
    print(
        json.dumps(convert(args.source, args.output, args.phase, args.closed_threshold), ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
