"""Reject corrupted/ambiguous recordings before they can reach robot replay."""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SPEC = importlib.util.spec_from_file_location(
    "prepare_dataset_replay", Path(__file__).parents[1] / "prepare_dataset_replay.py"
)
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


@pytest.fixture
def recording(tmp_path):
    root = tmp_path / "recording"
    (root / "meta").mkdir(parents=True)
    data = root / "data/chunk-000/episode_000003.parquet"
    data.parent.mkdir(parents=True)
    info = {
        "robot_type": "franka_fr3",
        "codebase_version": "v2.1",
        "fps": 15,
        "chunks_size": 1000,
        "total_episodes": 1,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": {
            "observation.state": {"shape": [8], "names": replay.STATE_NAMES},
            "action": {"shape": [8], "names": replay.VELOCITY_NAMES},
        },
    }
    states = np.tile([0.1, 0, 0.2, -2.3, 0, 2.2, 1.3, 0], (5, 1))
    states[:, 0] += np.arange(5) * 0.001
    states[2:, 7] = 0.9375
    actions = np.zeros_like(states)
    actions[:-1, :7] = np.diff(states[:, :7], axis=0) * 15
    rows = {
        "timestamp": np.arange(5) / 15,
        "observation.state": states.tolist(),
        "action": actions.tolist(),
        "frame_index": list(range(5)),
        "episode_index": [3] * 5,
        "task_index": [0] * 5,
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/episodes.jsonl").write_text(json.dumps({"episode_index": 3, "length": 5, "tasks": ["insert"]}) + "\n")
    (root / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "insert"}) + "\n")
    pq.write_table(pa.table(rows), data)
    return root, data, info, rows


def test_raw_positions_no_joint7_shift_and_selection_clock(recording, tmp_path):
    root, _, _, rows = recording
    times, states, summary = replay.prepare(root, 3, 1, 4)
    np.testing.assert_allclose(times, [0, 1 / 15, 2 / 15])
    np.testing.assert_array_equal(states, np.array(rows["observation.state"])[1:4])
    assert states[0, 6] == 1.3  # No +/-pi/4 transform.
    assert summary["joint7_offset_applied_rad"] == 0
    assert summary["selection"]["frame_indices"] == [1, 2, 3]
    assert summary["training_action_diagnostic"]["one_step_integration_residual_rms_rad"] < 1e-15
    assert summary["training_action_diagnostic"]["used_for_replay"] is False
    assert [(e["frame_index"], e["closed"]) for e in summary["gripper_events"]] == [(1, False), (2, True)]
    files = replay.write_outputs(tmp_path / "export", times, states, summary)
    with files["trajectory.csv"].open() as f:
        csv_rows = list(csv.reader(f))
    assert csv_rows[0] == replay.CSV_HEADER
    assert len(csv_rows) == 4
    assert json.loads(files["summary.json"].read_text())["source_sha256"] == summary["source_sha256"]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda info: info.update(robot_type="bi_so_follower"), "robot_type"),
        (lambda info: info["features"]["observation.state"].update(names=["q"] * 8), "joint_0"),
        (lambda info: info.update(coordinate_convention="model_joint7_shifted"), "coordinate_convention"),
        (lambda info: info.update(model_joint7_offset_rad=-0.785), "model-offset"),
        (lambda info: info.update(joint_units="degrees"), "radians"),
        (lambda info: info.update(codebase_version="v3.0"), "v2"),
        (lambda info: info.update(fps=0), "fps"),
    ],
)
def test_reject_unsupported_metadata(recording, change, match):
    root, _, info, _ = recording
    change(info)
    (root / "meta/info.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match=match):
        replay.prepare(root, 3)


@pytest.mark.parametrize(
    ("column", "index", "value", "match"),
    [
        ("timestamp", 2, float("nan"), "finite"),
        ("timestamp", 2, 1 / 15, "strictly increasing"),
        ("timestamp", 4, 0.5, "fps"),
        ("frame_index", 2, 3, "contiguous"),
        ("episode_index", 2, 4, "episode_index"),
        ("task_index", 2, 1, "unknown task"),
    ],
)
def test_reject_invalid_time_or_indices(recording, column, index, value, match):
    root, data, _, rows = recording
    rows[column] = list(rows[column])
    rows[column][index] = value
    pq.write_table(pa.table(rows), data)
    with pytest.raises(ValueError, match=match):
        replay.prepare(root, 3)


@pytest.mark.parametrize(
    ("joint", "value", "match"),
    [
        (0, float("nan"), "finite"),
        (0, 4.0, "soft limits"),
        (7, 1.2, "closed fraction"),
    ],
)
def test_reject_invalid_recorded_state(recording, joint, value, match):
    root, data, _, rows = recording
    rows["observation.state"][2][joint] = value
    pq.write_table(pa.table(rows), data)
    with pytest.raises(ValueError, match=match):
        replay.prepare(root, 3)


@pytest.mark.parametrize(("start", "end"), [(0, 1), (4, 4), (0, 6), (-1, 4)])
def test_reject_invalid_frame_selection(recording, start, end):
    with pytest.raises(ValueError, match=r"at least 2 frames|start_frame must"):
        replay.prepare(recording[0], 3, start, end)


def test_missing_action_does_not_change_measured_path(recording):
    root, data, _, rows = recording
    del rows["action"]
    pq.write_table(pa.table(rows), data)
    _, states, summary = replay.prepare(root, 3)
    np.testing.assert_array_equal(states, rows["observation.state"])
    assert summary["training_action_diagnostic"]["available"] is False
