# ruff: noqa: E402
"""Meaningful offline conversion and normalization tests; no hardware IO."""

import json
from pathlib import Path
import sys

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "local_deploy"))
from compute_fire_delta_norm_stats import anchored_chunks
from compute_fire_delta_norm_stats import compute
from convert_dataset_to_fire_delta import convert
from convert_dataset_to_fire_delta import make_labels
from convert_dataset_to_fire_delta import select_segment
from convert_dataset_to_fire_delta import stats

from openpi.policies.fr3_fire_policy import compose_relative_pose_si

VIEWS = ["observation.images.exterior_image_1_left", "observation.images.wrist_image_left"]


def video(path, count):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264rgb", rate=15)
        stream.width = stream.height = 16
        stream.pix_fmt = "rgb24"
        stream.options = {"crf": "0", "preset": "veryfast"}
        for i in range(count):
            rgb = np.zeros((16, 16, 3), dtype=np.uint8)
            rgb[:] = [i * 20, 200 - i * 20, 25]
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    (root / "meta").mkdir(parents=True)
    data_path = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    video_path = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    features = {
        "observation.state": {"dtype": "float32", "shape": [8], "names": [str(i) for i in range(8)]},
        "observation.joint_state": {"dtype": "float32", "shape": [8]},
        "action": {"dtype": "float32", "shape": [8]},
        "source.action": {"dtype": "float32", "shape": [8]},
        **{key: {"dtype": "int64", "shape": [1]} for key in ["frame_index", "index", "episode_index", "task_index"]},
        "timestamp": {"dtype": "float32", "shape": [1]},
        **{
            key: {"dtype": "video", "shape": [16, 16, 3], "info": {"video.fps": 15.0, "video.codec": "h264"}}
            for key in VIEWS
        },
    }
    episodes = [{"episode_index": 0, "length": 6, "tasks": ["insert"]}]
    info = {
        "codebase_version": "v2.1",
        "robot_type": "franka_fr3",
        "total_episodes": 1,
        "total_frames": 6,
        "total_tasks": 1,
        "total_videos": 2,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 15,
        "splits": {"train": "0:1"},
        "data_path": data_path,
        "video_path": video_path,
        "features": features,
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/episodes.jsonl").write_text(json.dumps(episodes[0]) + "\n")
    (root / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "insert"}) + "\n")
    image_stats = {"min": [[[0]]] * 3, "max": [[[1]]] * 3, "mean": [[[0.5]]] * 3, "std": [[[0.1]]] * 3, "count": [6]}
    (root / "meta/episodes_stats.jsonl").write_text(
        json.dumps({"episode_index": 0, "stats": dict.fromkeys(VIEWS, image_stats)}) + "\n"
    )
    (root / "conversion_report.json").write_text(
        json.dumps(
            {
                "action_space": "absolute_cartesian_pose",
                "base_frame": "fr3_link0",
                "target_frame": "fr3_link8",
                "tool_transform_applied": False,
            }
        )
    )
    pose = np.zeros((6, 8), np.float32)
    pose[:, 0] = np.arange(6) * 0.01
    pose[:, 2] = 0.2
    pose[:, 3:7] = Rotation.from_euler("z", (np.arange(6) * 0.03)[:, None]).as_quat()
    pose[:, 7] = [0, 0, 0.9375, 0.9375, 0, 0.9375]
    joint = np.zeros_like(pose)
    joint[:, 7] = pose[:, 7]
    action = np.concatenate([pose[1:], pose[-1:]])
    p = root / data_path.format(episode_chunk=0, episode_index=0)
    p.parent.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "observation.state": pose.tolist(),
                "observation.joint_state": joint.tolist(),
                "action": action.tolist(),
                "source.action": np.zeros_like(pose).tolist(),
                "frame_index": list(range(6)),
                "index": list(range(6)),
                "episode_index": [0] * 6,
                "task_index": [0] * 6,
                "timestamp": (np.arange(6, dtype=np.float32) / 15).tolist(),
            }
        ),
        p,
    )
    for key in VIEWS:
        video(root / video_path.format(episode_chunk=0, episode_index=0, video_key=key), 6)
    return root


def test_closed_segment_never_includes_reopen_or_later_retry():
    assert select_segment(np.array([0, 0, 1, 1, 0, 1]), "closed", 0.5) == (2, 4)
    assert select_segment(np.array([1, 1]), "closed", 0.5) == (0, 2)
    assert select_segment(np.array([0, 0]), "closed", 0.5) is None
    with pytest.raises(ValueError, match="phase"):
        select_segment(np.array([0]), "other", 0.5)


def test_scalar_metadata_statistics_keep_lerobot_feature_axis():
    for values in [np.arange(3), np.array([True, False, False]), np.arange(3) / 15]:
        result = stats(values)
        for key in ["min", "max", "mean", "std"]:
            assert np.asarray(result[key]).shape == (1,)
        assert result["count"] == [3]


def test_labels_preserve_six_si_deltas_gripper_and_zero_wire_padding():
    source = np.zeros((3, 8), np.float32)
    source[:, 6] = 1
    source[:, 0] = [0, 0.01, 0.03]
    source[:, 7] = [0.0, 0.9375, 0.9375]
    state, targets, action = make_labels(source)
    assert state.shape == (3, 9)
    assert targets.shape == (3, 7)
    assert action.shape == (3, 8)
    np.testing.assert_allclose(state[:, 7:], [[0.04, 0.04], [0.0025, 0.0025], [0.0025, 0.0025]])
    np.testing.assert_allclose(action[:, 0], [0.01, 0.02, 0], atol=1e-8)
    np.testing.assert_allclose(compose_relative_pose_si(state[:, :7], action[:, :6]), targets, atol=1e-8)
    np.testing.assert_array_equal(action[:, 6], [0.9375, 0.9375, 0.9375])
    np.testing.assert_array_equal(action[:, 7], 0)


def test_horizon_uses_single_anchor_and_correct_terminal_padding():
    source = np.zeros((3, 8), np.float32)
    source[:, 6] = 1
    source[:, 0] = [0, 0.01, 0.03]
    source[:, 7] = [0, .9375, 0]
    state, target, audit = make_labels(source)
    native, valid = anchored_chunks(state, target, audit[:, 6:7], 4)
    # The second row is .03 from observation0, not .02 from observation1.
    np.testing.assert_allclose(native[0, :, 0], [0.2, 0.6, 0.6, 0.6], atol=1e-7)
    np.testing.assert_array_equal(valid, [[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0]])
    assert native.shape == (3, 4, 7)
    np.testing.assert_array_equal(native[0, :, 6], [.9375, 0, 0, 0])


def test_all_conversion_preserves_source_rows_and_links_video(source, tmp_path):
    out = tmp_path / "all"
    before = (source / "meta/info.json").read_bytes()
    report = convert(source, out, "all")
    assert report["frames"] == 6
    assert report["source_files_unchanged"]
    assert (out / "videos").is_symlink()
    table = pq.read_table(out / "data/chunk-000/episode_000000.parquet")
    actions = np.asarray(table["action"].to_pylist())
    assert actions.shape == (6, 8)
    np.testing.assert_array_equal(actions[:, 7], 0)
    np.testing.assert_array_equal(actions[:, 6:7], np.asarray(table["target.gripper_position"].to_pylist()))
    np.testing.assert_array_equal(table["frame_index"].to_numpy(), table["source.frame_index"].to_numpy())
    assert (source / "meta/info.json").read_bytes() == before
    saved_stats = json.loads((out / "meta/episodes_stats.jsonl").read_text())["stats"]
    for name in ["source.frame_index", "source.episode_index", "source.timestamp", "observation.force_available"]:
        assert np.asarray(saved_stats[name]["mean"]).shape == (1,)
    with pytest.raises(ValueError, match="new output"):
        convert(source, out)


def test_closed_conversion_trims_video_exactly_and_renumbers(source, tmp_path):
    out = tmp_path / "closed"
    report = convert(source, out, "closed")
    assert report["frames"] == 2
    assert not report["closed_candidate_is_successful_grasp"]
    table = pq.read_table(out / "data/chunk-000/episode_000000.parquet")
    np.testing.assert_array_equal(table["frame_index"].to_numpy(), [0, 1])
    np.testing.assert_array_equal(table["source.frame_index"].to_numpy(), [2, 3])
    np.testing.assert_allclose(table["timestamp"].to_numpy(), [0, 1 / 15])
    np.testing.assert_array_equal(np.asarray(table["action"].to_pylist())[-1, :6], np.zeros(6))
    assert np.asarray(table["action"].to_pylist())[-1, 6] == .9375
    assert np.asarray(table["action"].to_pylist())[-1, 7] == 0
    for key in VIEWS:
        path = out / f"videos/chunk-000/{key}/episode_000000.mp4"
        with av.open(str(path)) as inp:
            frames = [f.to_ndarray(format="rgb24") for f in inp.decode(video=0)]
        assert len(frames) == 2
        np.testing.assert_array_equal(frames[0][0, 0], [40, 160, 25])
        np.testing.assert_array_equal(frames[1][0, 0], [60, 140, 25])
    full_report = json.loads((out / "conversion_report.json").read_text())
    assert all(row["output_decoded_rgb_matches_source"] for row in full_report["video_rgb_verification"])


def test_norms_use_model_native_anchor_targets_not_audit_column(source, tmp_path):
    out = tmp_path / "converted"
    convert(source, out, "all")
    assets = tmp_path / "assets"
    provenance = compute(out, assets, horizon=3)
    assert provenance["state_vectors"] == 6
    assert provenance["action_vectors_including_horizon_padding"] == 18
    assert provenance["valid_action_vectors"] == 15
    assert provenance["padded_action_vectors"] == 3
    table = pq.read_table(out / "data/chunk-000/episode_000000.parquet")
    state = np.asarray(table["observation.state"].to_pylist(), np.float32)
    targets = np.asarray(table["target.eef_pose"].to_pylist(), np.float32)
    gripper = np.asarray(table["target.gripper_position"].to_pylist(), np.float32)
    values, _ = anchored_chunks(state, targets, gripper, 3)
    saved = json.loads((assets / "norm_stats.json").read_text())["norm_stats"]
    np.testing.assert_allclose(saved["actions"]["mean"], values.astype(np.float64).mean(axis=(0, 1)), atol=1e-12)
    assert len(saved["state"]["mean"]) == 9
    assert len(saved["actions"]["mean"]) == 7
    assert provenance["wire_action_dimensions"] == 8
    assert provenance["gripper_action_trained"]
    assert provenance["action_sequence_keys"] == ["target.eef_pose", "target.gripper_position"]


def test_norm_rejects_accidentally_trained_wire_padding(source, tmp_path):
    out = tmp_path / "converted"
    convert(source, out, "all")
    path = out / "data/chunk-000/episode_000000.parquet"
    table = pq.read_table(path)
    action = np.asarray(table["action"].to_pylist(), np.float32)
    action[2, 7] = 1
    table = table.set_column(table.column_names.index("action"), "action", pa.array(action.tolist()))
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="exact zero"):
        compute(out, tmp_path / "bad_assets")


def test_norm_rejects_gripper_target_shift(source, tmp_path):
    out = tmp_path / "converted"
    convert(source, out, "all")
    path = out / "data/chunk-000/episode_000000.parquet"
    table = pq.read_table(path)
    gripper = np.asarray(table["target.gripper_position"].to_pylist(), np.float32)
    gripper[0] = .5
    table = table.set_column(table.column_names.index("target.gripper_position"), "target.gripper_position", pa.array(gripper.tolist()))
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="next recorded closed fraction"):
        compute(out, tmp_path / "bad_assets")


def test_failed_export_does_not_leave_partial_dataset(source, tmp_path):
    video_path = source / f"videos/chunk-000/{VIEWS[0]}/episode_000000.mp4"
    video_path.unlink()
    out = tmp_path / "bad"
    with pytest.raises(FileNotFoundError):
        convert(source, out, "closed")
    assert not out.exists()
    assert not list(tmp_path.glob(".bad.partial-*"))
