"""Offline FR3 dataset export: nominal base-to-flange Cartesian pose targets.

Uses recorded raw joint angles, never the model-side joint-seven offset.
No hardware, camera or policy connections are opened.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from prepare_dataset_replay import DEFAULT_DATASET, _metadata


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "datasets" / f"{DEFAULT_DATASET.name}_cartesian_flange"
DEFAULT_URDF = Path("/home/mscape/pick/pi0.5-on-Franka-Research3/polymetis_fr3/fr3_arm.urdf")
DEFAULT_FK_PYTHON = Path("/home/mscape/miniforge3/envs/fr3-realtime-libfranka/bin/python")
BASE_FRAME = "fr3_link0"
TARGET_FRAME = "fr3_link8"
POSE_NAMES = ["x", "y", "z", "quat_x", "quat_y", "quat_z", "quat_w", "gripper_position"]
JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)]


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _stats(values: np.ndarray) -> dict:
    values = values.astype(np.float64)
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "count": [len(values)],
    }


def nominal_fk(urdf: Path, joints: np.ndarray) -> np.ndarray:
    """Vectorized URDF FK, cross-checked against independent Pinocchio below."""
    robot = ET.parse(urdf).getroot()
    by_child = {element.find("child").attrib["link"]: element for element in robot.findall("joint")}
    chain = []
    child = TARGET_FRAME
    while child != BASE_FRAME:
        if child not in by_child:
            raise ValueError(f"No kinematic chain from {BASE_FRAME} to {TARGET_FRAME}")
        joint = by_child[child]
        chain.append(joint)
        child = joint.find("parent").attrib["link"]
    chain.reverse()
    active = [joint.attrib["name"] for joint in chain if joint.attrib["type"] != "fixed"]
    if active != JOINT_NAMES:
        raise ValueError(f"Unexpected active joint order: {active}")
    transforms = np.broadcast_to(np.eye(4), (len(joints), 4, 4)).copy()
    for joint in chain:
        origin = joint.find("origin")
        xyz = np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
        rpy = np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
        fixed = np.eye(4)
        fixed[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
        fixed[:3, 3] = xyz
        transforms = transforms @ fixed
        if joint.attrib["type"] == "fixed":
            continue
        if joint.attrib["type"] != "revolute" or joint.find("mimic") is not None:
            raise ValueError("Only the known seven revolute FR3 joints are supported")
        axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
        if not np.isclose(np.linalg.norm(axis), 1.0):
            raise ValueError("Joint axis must be normalized")
        index = JOINT_NAMES.index(joint.attrib["name"])
        moving = np.broadcast_to(np.eye(4), transforms.shape).copy()
        moving[:, :3, :3] = Rotation.from_rotvec(joints[:, index, None] * axis).as_matrix()
        transforms = transforms @ moving
    return transforms


def check_with_pinocchio(urdf: Path, python: Path, joints: np.ndarray, transforms: np.ndarray, folder: Path) -> dict:
    # Use all dataset samples, not just a few hand-picked configurations.
    input_path, output_path = folder / "fk_input.npy", folder / "fk_reference.npy"
    np.save(input_path, joints)
    worker = """
import json, sys
import numpy as np
import pinocchio as pin
model = pin.buildModelFromUrdf(sys.argv[1])
assert model.nq == 7
assert list(model.names)[1:] == ['fr3_joint%d' % i for i in range(1, 8)]
data = model.createData()
base = model.getFrameId('fr3_link0')
tip = model.getFrameId('fr3_link8')
assert base < model.nframes and tip < model.nframes
q = np.load(sys.argv[2])
result = np.empty((len(q), 4, 4))
for i, value in enumerate(q):
    pin.framesForwardKinematics(model, data, value)
    result[i] = (data.oMf[base].inverse() * data.oMf[tip]).homogeneous
np.save(sys.argv[3], result)
print(json.dumps({'pinocchio_version': pin.__version__, 'samples': len(q)}))
"""
    environment = {
        **os.environ,
        "PYTHONPATH": "",
        "LD_LIBRARY_PATH": str(python.parent.parent / "lib"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    process = subprocess.run(
        [str(python), "-B", "-c", worker, str(urdf), str(input_path), str(output_path)],
        capture_output=True, text=True, check=True, timeout=60, env=environment,
    )
    reference = np.load(output_path)
    error = float(np.max(np.abs(reference - transforms)))
    if error > 1e-10:
        raise ValueError(f"NumPy/Pinocchio FK mismatch: {error}")
    input_path.unlink()
    output_path.unlink()
    return {**json.loads(process.stdout), "max_transform_element_error": error}


def convert(source: Path, output: Path, urdf: Path, fk_python: Path) -> dict:
    source, urdf = source.resolve(strict=True), urdf.resolve(strict=True)
    output = output.absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source):
        raise ValueError("Use a new output directory outside the original dataset")
    info, episodes, _ = _metadata(source)
    source_hashes = {
        str(path.relative_to(source)): _hash(path)
        for path in (source / "meta").iterdir() if path.is_file()
    }
    old_stats = {
        int(row["episode_index"]): row
        for row in map(json.loads, (source / "meta/episodes_stats.jsonl").read_text().splitlines())
    }
    loaded = []
    for episode in episodes:
        index = int(episode["episode_index"])
        relative = info["data_path"].format(episode_index=index, episode_chunk=index // info["chunks_size"])
        path = (source / relative).resolve(strict=True)
        if not path.is_relative_to(source):
            raise ValueError("Parquet escapes dataset root")
        source_hashes[relative] = _hash(path)
        table = pq.read_table(path)
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        if state.shape != (int(episode["length"]), 8) or not np.isfinite(state).all():
            raise ValueError(f"Episode {index}: invalid source states")
        loaded.append((episode, relative, table, state))
    if sum(len(row[3]) for row in loaded) != int(info["total_frames"]):
        raise ValueError("Source total_frames mismatch")
    all_joints = np.concatenate([row[3][:, :7] for row in loaded]).astype(np.float64)
    transforms = nominal_fk(urdf, all_joints)
    if not np.isfinite(transforms).all():
        raise ValueError("FK contains nonfinite values")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.partial-", dir=output.parent))
    try:
        (staging / "meta").mkdir()
        (staging / "kinematics").mkdir()
        model_copy = staging / "kinematics/fr3_nominal_arm.urdf"
        shutil.copy2(urdf, model_copy)
        reference = check_with_pinocchio(model_copy, fk_python, all_joints, transforms, staging)
        for name in ("tasks.jsonl", "episodes.jsonl"):
            shutil.copy2(source / "meta" / name, staging / "meta" / name)
        (staging / "videos").symlink_to(source / "videos", target_is_directory=True)
        updated_info = copy.deepcopy(info)
        updated_info["features"]["observation.joint_state"] = copy.deepcopy(info["features"]["observation.state"])
        updated_info["features"]["source.action"] = copy.deepcopy(info["features"]["action"])
        for key in ("observation.state", "action"):
            updated_info["features"][key] = {"dtype": "float32", "shape": [8], "names": POSE_NAMES}
        all_states, all_actions, statistics = [], [], []
        offset = 0
        min_quaternion_dot = 1.0
        max_quaternion_norm_error = 0.0
        max_quaternion_rotation_error = 0.0
        for episode, relative, table, joint_state in loaded:
            count = len(joint_state)
            transform = transforms[offset:offset + count]
            offset += count
            quat = Rotation.from_matrix(transform[:, :3, :3]).as_quat()
            quat /= np.linalg.norm(quat, axis=1, keepdims=True)
            if quat[0, 3] < 0:
                quat[0] *= -1
            for i in range(1, count):
                if np.dot(quat[i - 1], quat[i]) < 0:
                    quat[i] *= -1
            state = np.column_stack((transform[:, :3, 3], quat, joint_state[:, 7])).astype(np.float32)
            actions = np.concatenate((state[1:], state[-1:]))
            converted = table.append_column("observation.joint_state", table["observation.state"])
            converted = converted.append_column("source.action", table["action"])
            for name, values in (("observation.state", state), ("action", actions)):
                field = table.schema.field(name)
                converted = converted.set_column(
                    converted.schema.get_field_index(name), field, pa.array(values.tolist(), type=field.type)
                )
            path = staging / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(converted, path)
            written = pq.read_table(path)
            if not written.drop(["observation.state", "action", "observation.joint_state", "source.action"]).equals(
                table.drop(["observation.state", "action"])
            ):
                raise ValueError("Source indices or timestamps changed")
            if not written["observation.joint_state"].equals(table["observation.state"]):
                raise ValueError("Original joint state was not preserved")
            if not written["source.action"].equals(table["action"]):
                raise ValueError("Original action was not preserved")
            if not np.array_equal(np.asarray(written["action"].to_pylist(), dtype=np.float32), actions):
                raise ValueError("Cartesian action round-trip failed")
            q32 = state[:, 3:7].astype(np.float64)
            max_quaternion_norm_error = max(
                max_quaternion_norm_error, float(np.max(np.abs(np.linalg.norm(q32, axis=1) - 1)))
            )
            max_quaternion_rotation_error = max(
                max_quaternion_rotation_error,
                float(np.max(np.abs(Rotation.from_quat(q32).as_matrix() - transform[:, :3, :3]))),
            )
            if count > 1:
                min_quaternion_dot = min(min_quaternion_dot, float(np.min(np.sum(q32[:-1] * q32[1:], axis=1))))
            stats = copy.deepcopy(old_stats[int(episode["episode_index"])])
            stats["stats"]["observation.joint_state"] = copy.deepcopy(stats["stats"]["observation.state"])
            stats["stats"]["source.action"] = copy.deepcopy(stats["stats"]["action"])
            stats["stats"]["observation.state"] = _stats(state)
            stats["stats"]["action"] = _stats(actions)
            statistics.append(stats)
            all_states.append(state)
            all_actions.append(actions)
        if min_quaternion_dot < 0 or max_quaternion_norm_error > 1e-6 or max_quaternion_rotation_error > 1e-6:
            raise ValueError("Quaternion validation failed")
        _json(staging / "meta/info.json", updated_info)
        with (staging / "meta/episodes_stats.jsonl").open("w") as file:
            for row in statistics:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        for relative, expected in source_hashes.items():
            if _hash(source / relative) != expected:
                raise ValueError(f"Source changed during export: {relative}")
        states = np.concatenate(all_states)
        example_offset = sum(len(row[3]) for row in loaded if int(row[0]["episode_index"]) < 109)
        report = {
            "date": "2026-11-11 Asia/Shanghai",
            "source_dataset": str(source),
            "output_dataset": str(output),
            "episodes": len(episodes),
            "frames": len(states),
            "fps": info["fps"],
            "action_space": "absolute_cartesian_pose",
            "pose_kind": "nominal_model_base_to_flange_fk; not measured historical TCP",
            "base_frame": BASE_FRAME,
            "target_frame": TARGET_FRAME,
            "position_units": "m",
            "orientation": "normalized quaternion xyzw with within-episode sign continuity",
            "gripper": "original closed fraction: 0=open; this dataset uses 0/0.9375",
            "input_joint_convention": "raw hardware radians; no model joint7 offset",
            "tool_transform_applied": False,
            "action_rule": "action[t]=Cartesian state[t+1]; final action holds final state",
            "original_joint_state_column": "observation.joint_state",
            "original_action_column": "source.action",
            "model_source_path": str(urdf),
            "model_sha256": _hash(model_copy),
            "model_snapshot": "kinematics/fr3_nominal_arm.urdf",
            "fk_cross_check": reference,
            "max_quaternion_norm_error": max_quaternion_norm_error,
            "max_quaternion_rotation_matrix_error": max_quaternion_rotation_error,
            "min_adjacent_quaternion_dot": min_quaternion_dot,
            "xyz_min_m": states[:, :3].min(axis=0).tolist(),
            "xyz_max_m": states[:, :3].max(axis=0).tolist(),
            "episode_109_frame_0_cartesian_state": states[example_offset].tolist(),
            "videos_symlink_target": str(source / "videos"),
            "source_files_hash_verified": len(source_hashes),
            "training_norm_stats_generated": False,
            "hardware_verified": False,
            "source_hashes": source_hashes,
        }
        _json(staging / "conversion_report.json", report)
        (staging / "README_CARTESIAN.md").write_text(
            "# FR3 insert123: nominal Cartesian flange poses\n\n"
            "observation.state and action are [x,y,z,qx,qy,qz,qw,gripper_closed_fraction].\n"
            "Positions are meters in fr3_link0; orientation is quaternion xyzw.\n"
            "The target is fr3_link8 (flange), using nominal URDF forward kinematics.\n"
            "No hand, tool, object-tip or robot-specific calibration transform is assumed.\n"
            "action[t] is the next recorded pose; the last action holds the final pose.\n\n"
            "Original joint states and velocity actions are retained in observation.joint_state\n"
            "and source.action. Images/indices/timestamps keep their original correspondence.\n"
            "Videos are symlinked to the original dataset and require the source disk mounted.\n\n"
            "All poses were cross-checked against Pinocchio using the same URDF. This verifies\n"
            "the mathematical conversion, not physical TCP accuracy or sensor synchronization.\n"
            "These poses are derived, not historical Cartesian sensor measurements.\n\n"
            "This is an offline data export. Existing FR3Repack, normalization assets,\n"
            "joint-space checkpoints and execution clients must be adapted before training\n"
            "or executing a Cartesian policy. Quaternions need appropriate normalization\n"
            "and rotation handling. No controller or training configuration was changed.\n",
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
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--fk-python", type=Path, default=DEFAULT_FK_PYTHON)
    args = parser.parse_args()
    print(json.dumps(convert(args.source, args.output, args.urdf, args.fk_python), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
