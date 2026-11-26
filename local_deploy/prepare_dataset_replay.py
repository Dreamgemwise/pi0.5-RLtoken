"""Export one recorded FR3 episode for the standalone libfranka replay runner.

Replay uses measured observation.state joint positions in hardware radians.
The training action field is diagnostic only: it is never integrated to obtain
the replay path, and no model-side joint-seven offset is applied.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

DEFAULT_DATASET = Path("/media/mscape/83544E44A9DC06C6/red book/fr3_insert_red_block_into_green_block_clean_123eps")
DEFAULT_EPISODE = 109
STATE_NAMES = [f"joint_{i}" for i in range(7)] + ["gripper_position"]
VELOCITY_NAMES = [f"joint_velocity_{i}" for i in range(7)] + ["gripper_position"]
CSV_HEADER = ["time_s"] + [f"q{i}" for i in range(7)] + ["gripper_closed"]
JOINT_LOW = np.array([-2.85, -1.76, -2.85, -3.04, -2.85, 0.40, -2.85])
JOINT_HIGH = np.array([2.85, 1.76, 2.85, -0.15, 2.85, 3.65, 2.85])


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _check_integer(value: object, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return int(value)


def _metadata(dataset: Path) -> tuple[dict, list[dict], dict[int, str]]:
    info = json.loads((dataset / "meta/info.json").read_text())
    if info.get("robot_type") != "franka_fr3":
        raise ValueError("Only robot_type=franka_fr3 with raw recorded hardware joints is supported")
    if not str(info.get("codebase_version", "")).startswith("v2."):
        raise ValueError("Expected LeRobot v2 episode parquet layout; v3 file/chunk indexing is unsupported")
    state = info.get("features", {}).get("observation.state", {})
    if state.get("shape") != [8] or state.get("names") != STATE_NAMES:
        raise ValueError("observation.state must be raw joint_0..joint_6 plus gripper_position (8 values)")
    # Explicit incompatible conventions must not be mistaken for raw hardware
    # angles. Current recorder metadata has no extra coordinate/unit fields.
    for metadata in (info, state):
        if metadata.get("normalized", False) or metadata.get("model_joint7_offset_rad", 0) != 0:
            raise ValueError("Normalized/model-offset state metadata cannot be replayed as hardware joints")
        if metadata.get("joint_units", "rad") not in ("rad", "radian", "radians"):
            raise ValueError("Joint units must be radians")
        convention = metadata.get("coordinate_convention")
        if convention is not None and convention not in ("raw", "hardware", "raw_hardware_joints_rad"):
            raise ValueError(f"Unsupported state coordinate_convention: {convention!r}")
    try:
        fps = float(info["fps"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Dataset fps must be finite and positive") from exc
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Dataset fps must be finite and positive")
    _check_integer(info.get("chunks_size"), "chunks_size", 1)
    if not isinstance(info.get("data_path"), str):
        raise ValueError("Dataset data_path is missing")
    episodes = _read_jsonl(dataset / "meta/episodes.jsonl")
    ids = [_check_integer(e.get("episode_index"), "episode_index") for e in episodes]
    if len(set(ids)) != len(ids) or len(ids) != info.get("total_episodes"):
        raise ValueError("Episode metadata contains duplicate IDs or does not match total_episodes")
    tasks: dict[int, str] = {}
    for task in _read_jsonl(dataset / "meta/tasks.jsonl"):
        index = _check_integer(task.get("task_index"), "task_index")
        if index in tasks or not isinstance(task.get("task"), str) or not task["task"].strip():
            raise ValueError("Task metadata contains duplicate IDs or missing task text")
        tasks[index] = task["task"]
    return info, episodes, tasks


def _integer_column(table, name: str) -> np.ndarray:
    values = np.asarray(table[name].to_pylist())
    if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"{name} must contain non-null integer values")
    return values


def prepare(
    dataset: Path, episode: int = DEFAULT_EPISODE, start_frame: int = 0, end_frame: int | None = None
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load and validate a recorded episode; end_frame is exclusive.

    Returns source-relative times reset to zero, unmodified selected 8D states,
    and a JSON-serializable provenance/trajectory summary. No files or sockets
    are opened for output by this function.
    """
    dataset = Path(dataset).resolve(strict=True)
    episode = _check_integer(episode, "episode")
    start_frame = _check_integer(start_frame, "start_frame")
    if end_frame is not None:
        end_frame = _check_integer(end_frame, "end_frame", 1)
    info, episodes, tasks = _metadata(dataset)
    matches = [e for e in episodes if e["episode_index"] == episode]
    if len(matches) != 1:
        raise ValueError(f"Episode {episode} not found; choose an ID from --list-episodes")
    meta_episode = matches[0]
    length = _check_integer(meta_episode.get("length"), "episode length", 2)
    end_frame = length if end_frame is None else end_frame
    if not 0 <= start_frame < end_frame <= length or end_frame - start_frame < 2:
        raise ValueError(f"Need at least 2 frames with 0 <= start < end <= {length}; end is exclusive")
    relative = info["data_path"].format(episode_chunk=episode // info["chunks_size"], episode_index=episode)
    parquet = (dataset / relative).resolve(strict=True)
    if not parquet.is_relative_to(dataset):
        raise ValueError("Dataset data_path must remain inside dataset root")
    table = pq.read_table(parquet)
    required = {"timestamp", "observation.state", "frame_index", "episode_index", "task_index"}
    if missing := required.difference(table.column_names):
        raise ValueError(f"Parquet missing required columns: {sorted(missing)}")
    if table.num_rows != length:
        raise ValueError(f"Parquet has {table.num_rows} rows, episode metadata says {length}")
    frame_indices = _integer_column(table, "frame_index")
    if not np.array_equal(frame_indices, np.arange(length)):
        raise ValueError("frame_index must be ordered, unique, contiguous 0..length-1; gaps cannot be replayed")
    episode_indices = _integer_column(table, "episode_index")
    if not np.all(episode_indices == episode):
        raise ValueError("Parquet episode_index does not match selected episode")
    task_indices = _integer_column(table, "task_index")
    unknown = set(task_indices.tolist()).difference(tasks)
    if unknown:
        raise ValueError(f"Parquet references unknown task IDs: {sorted(unknown)}")
    selected_tasks = list(dict.fromkeys(tasks[int(i)] for i in task_indices))
    if set(selected_tasks) != set(meta_episode.get("tasks", [])):
        raise ValueError("Parquet task text does not match episode metadata")
    timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
    if timestamps.shape != (length,) or not np.isfinite(timestamps).all():
        raise ValueError("timestamp must contain finite scalar seconds")
    intervals = np.diff(timestamps)
    fps = float(info["fps"])
    if (intervals <= 0).any():
        raise ValueError("timestamp must be strictly increasing; duplicate/backward times cannot be replayed")
    if (intervals > 1.5 / fps).any() or (intervals < 0.5 / fps).any():
        raise ValueError("timestamp intervals differ from dataset fps (allowed 0.5..1.5 frame periods)")
    try:
        states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("observation.state rows must each contain 8 finite values") from exc
    if states.shape != (length, 8) or not np.isfinite(states).all():
        raise ValueError("observation.state rows must each contain 8 finite values")
    bad_q = np.argwhere((states[:, :7] < JOINT_LOW) | (states[:, :7] > JOINT_HIGH))
    if len(bad_q):
        frame, joint = bad_q[0]
        raise ValueError(
            f"Recorded joint outside replay soft limits: frame={frame}, joint={joint}, q={states[frame, joint]}"
        )
    if ((states[:, 7] < 0) | (states[:, 7] > 1)).any():
        raise ValueError("gripper_position must be closed fraction in [0,1], 0=open and 1=closed")

    selected = states[start_frame:end_frame].copy()
    times = timestamps[start_frame:end_frame].copy()
    source_t0 = float(times[0])
    times -= times[0]
    velocity = np.diff(selected[:, :7], axis=0) / np.diff(times)[:, None]
    gripper_closed = selected[:, 7] >= 0.5
    change_indices = np.concatenate(([0], np.flatnonzero(np.diff(gripper_closed.astype(int))) + 1))
    events = [
        {
            "frame_index": int(start_frame + i),
            "time_s": float(times[i]),
            "closed": bool(gripper_closed[i]),
            "recorded_value": float(selected[i, 7]),
        }
        for i in change_indices
    ]
    diagnostic: dict = {"available": False, "used_for_replay": False}
    action_meta = info.get("features", {}).get("action", {})
    if "action" in table.column_names and action_meta.get("names") == VELOCITY_NAMES:
        try:
            actions = np.asarray(table["action"].to_pylist(), dtype=np.float64)
        except (TypeError, ValueError):
            actions = np.empty((0,))
        if actions.shape == (length, 8) and np.isfinite(actions).all():
            actions = actions[start_frame:end_frame]
            residual = selected[1:, :7] - selected[:-1, :7] - actions[:-1, :7] * np.diff(times)[:, None]
            diagnostic.update(
                available=True,
                semantics="compare q[t+1]-q[t] with recorded action[t]*dt; training velocities are not commands here",
                recorded_action_max_abs_rad_s=np.max(np.abs(actions[:, :7]), axis=0).tolist(),
                one_step_integration_residual_max_abs_rad=np.max(np.abs(residual), axis=0).tolist(),
                one_step_integration_residual_rms_rad=float(np.sqrt(np.mean(residual**2))),
            )
        else:
            diagnostic["reason"] = "action column is not finite Nx8; state-only replay is unaffected"
    else:
        diagnostic["reason"] = "action is absent or metadata is not joint_velocity_0..6"
    sources = [dataset / "meta/info.json", dataset / "meta/episodes.jsonl", dataset / "meta/tasks.jsonl", parquet]
    hashes = {str(p.relative_to(dataset)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    summary = {
        "dataset_path": str(dataset),
        "episode_index": episode,
        "tasks": selected_tasks,
        "parquet": relative,
        "source_sha256": digest,
        "source_file_sha256": hashes,
        "source_fps": fps,
        "episode_frames": length,
        "selection": {
            "start_frame": start_frame,
            "end_frame_exclusive": end_frame,
            "frame_count": len(selected),
            "frame_indices": list(range(start_frame, end_frame)),
            "source_start_time_s": source_t0,
            "source_end_time_s": float(timestamps[end_frame - 1]),
        },
        "duration_s": float(times[-1]),
        "coordinate_convention": "raw_hardware_joints_rad",
        "joint7_offset_applied_rad": 0.0,
        "replay_source": "observation.state; measured recorded positions, not integrated training actions",
        "initial_joints_rad": selected[0, :7].tolist(),
        "final_joints_rad": selected[-1, :7].tolist(),
        "joint_min_rad": np.min(selected[:, :7], axis=0).tolist(),
        "joint_max_rad": np.max(selected[:, :7], axis=0).tolist(),
        "sampled_joint_velocity_max_abs_rad_s": np.max(np.abs(velocity), axis=0).tolist(),
        "gripper_semantics": "closed fraction [0,1], threshold 0.5; runner chooses hold/lock/dataset behavior",
        "gripper_events": events,
        "training_action_diagnostic": diagnostic,
        "csv_columns": CSV_HEADER,
        "interpolation_note": "Runner interpolates between these measured samples; C2 interpolation is not source-measured 1kHz motion.",
    }
    return times, selected, summary


def write_outputs(output_dir: Path, times: np.ndarray, states: np.ndarray, summary: dict) -> dict[str, Path]:
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    text = io.StringIO(newline="")
    writer = csv.writer(text)
    writer.writerow(CSV_HEADER)
    for t, row in zip(times, states, strict=True):
        writer.writerow([format(float(x), ".17g") for x in [t, *row]])
    contents = {
        "trajectory.csv": text.getvalue(),
        "initial_joints.txt": " ".join(format(float(x), ".17g") for x in states[0, :7]) + "\n",
        "summary.json": json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    }
    # Each file is replaced atomically, and summary is written last. The wrapper
    # waits for this process to complete before invoking the hardware runner.
    result = {}
    for name, content in contents.items():
        target = output_dir / name
        temporary = output_dir / f".{name}.tmp"
        temporary.write_text(content)
        temporary.replace(target)
        result[name] = target
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--episode",
        type=int,
        default=DEFAULT_EPISODE,
        help="Recorded episode ID (default109, the existing insert representative episode)",
    )
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, help="Exclusive ending frame index; defaults to episode length")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--list-episodes", action="store_true", help="Print episode IDs, lengths and tasks; write nothing"
    )
    args = parser.parse_args(argv)
    try:
        if args.list_episodes:
            info, episodes, _ = _metadata(args.dataset.resolve(strict=True))
            for e in sorted(episodes, key=lambda e: e["episode_index"]):
                print(
                    f"episode={e['episode_index']} frames={e['length']} "
                    f"nominal_s={(e['length'] - 1) / float(info['fps']):.3f} "
                    f"tasks={json.dumps(e['tasks'], ensure_ascii=False)}"
                )
            return 0
        times, states, summary = prepare(args.dataset, args.episode, args.start_frame, args.end_frame)
        out = (
            args.output_dir
            or Path(__file__).resolve().parents[1] / "tmp/dataset_replay" / f"episode_{args.episode:06d}"
        )
        outputs = write_outputs(out, times, states, summary)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"Dataset replay preparation failed: {exc}", file=sys.stderr)
        return 2
    print(f"Dataset: {summary['dataset_path']}")
    print(
        f"Recorded episode: {args.episode}; frames [{args.start_frame}, {summary['selection']['end_frame_exclusive']})"
    )
    print(f"Task: {', '.join(summary['tasks'])}")
    print(f"Recorded time: {summary['duration_s']:.6f}s; source fps={summary['source_fps']}; samples={len(times)}")
    print("Replay source: measured raw joint positions in radians; no joint7 model offset")
    print("Initial joints (rad): " + " ".join(f"{q:.10g}" for q in states[0, :7]))
    print(f"Recorded gripper events: {len(summary['gripper_events'])} (including initial state)")
    print(f"Source SHA256: {summary['source_sha256']}")
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
