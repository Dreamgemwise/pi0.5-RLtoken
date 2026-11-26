"""Derive the reset target from the selected insert joint-position export."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq


DATASET_NAME = "fr3_insert_red_block_into_green_block_clean_123eps"
DATASET_RELATIVE = f"datasets/{DATASET_NAME}_joint_position"
TASK = "Insert the red block into the green block"
JOINT_LOW = np.array([-2.85, -1.76, -2.85, -3.04, -2.85, 0.40, -2.85])
JOINT_HIGH = np.array([2.85, 1.76, 2.85, -0.15, 2.85, 3.65, 2.85])


def summarize(root: Path):
    """Apply the standalone insert_start_pose checks without importing it."""
    root = root.resolve(strict=True)
    dataset = (root / DATASET_RELATIVE).resolve(strict=True)
    if not dataset.is_relative_to(root):
        raise ValueError("Reset dataset must be inside this deployment")
    provenance_bytes = (dataset / "conversion_report.json").read_bytes()
    provenance = json.loads(provenance_bytes)
    if (
        Path(provenance.get("source_dataset", "")).name != DATASET_NAME
        or provenance.get("action_space") != "absolute_joint_position"
        or provenance.get("joint_coordinate_convention") != "raw_hardware_joints_rad"
        or provenance.get("non_action_columns_verified_unchanged") is not True
        or provenance.get("all_action_rows_verified_against_next_recorded_state") is not True
        or (provenance.get("episodes"), provenance.get("frames"), provenance.get("fps")) != (123, 43210, 15)
    ):
        raise ValueError("Position export must preserve the selected insert dataset's raw joint states")
    info_bytes = (dataset / "meta/info.json").read_bytes()
    info = json.loads(info_bytes)
    if info.get("robot_type") != "franka_fr3" or (info.get("total_episodes"), info.get("fps")) != (123, 15):
        raise ValueError("Reset requires the selected 123-episode insert dataset")
    state_feature = info.get("features", {}).get("observation.state", {})
    if state_feature.get("shape") != [8] or state_feature.get("names") != [
        *[f"joint_{i}" for i in range(7)], "gripper_position"
    ]:
        raise ValueError("Reset requires raw joint-position observations")
    episodes = [json.loads(line) for line in (dataset / "meta/episodes.jsonl").read_text().splitlines()]
    if len(episodes) != 123 or sorted(e["episode_index"] for e in episodes) != list(range(123)):
        raise ValueError("Insert episode metadata must contain exactly episodes 0..122")
    tasks = [json.loads(line) for line in (dataset/"meta/tasks.jsonl").read_text().splitlines()]
    if tasks != [{"task_index": 0, "task": TASK}]:
        raise ValueError("Reset cannot use another task's data")
    starts, standalone_records = [], []
    for episode in sorted(episodes, key=lambda value: value["episode_index"]):
        index = episode["episode_index"]
        if episode["tasks"] != [TASK]:
            raise ValueError(f"Non-insert episode encountered: {index}")
        relative = info["data_path"].format(episode_chunk=index//info["chunks_size"], episode_index=index)
        file = dataset / relative
        table = pq.read_table(file,columns=["frame_index", "episode_index", "task_index",
                                            "observation.state"])
        frames = np.asarray(table["frame_index"].to_numpy())
        locations = np.flatnonzero(frames==0)
        if len(frames) != episode["length"] or len(locations) != 1:
            raise ValueError(f"Missing or ambiguous frame zero: {relative}")
        row = table.slice(int(locations[0]),1).to_pylist()[0]
        raw = np.asarray(row["observation.state"],np.float64)
        if raw.shape != (8,) or not np.isfinite(raw).all() or row["episode_index"] != index or row["task_index"] != 0:
            raise ValueError("Invalid insert start observation")
        if np.any(raw[:7] < JOINT_LOW) or np.any(raw[:7] > JOINT_HIGH):
            raise ValueError(f"Initial state outside the controller's joint limits: {relative}")
        joints = raw[:7].tolist()
        starts.append({"episode":index, "frame":0, "raw_hardware_joints_rad":joints,
                       "gripper_closed_fraction":float(raw[7]),
                       "parquet":relative, "sha256":hashlib.sha256(file.read_bytes()).hexdigest()})
        # Match insert_start_pose.py's canonical source digest exactly, so
        # the standalone command and in-service reset can be compared directly.
        standalone_records.append({"episode_index":index,"parquet":relative,"frame_index":0,
                                   "joints_rad":joints,"gripper_position":float(raw[7])})
    q = np.array([s["raw_hardware_joints_rad"] for s in starts])
    index = int(np.argmin(np.linalg.norm(q[:,None,:]-q[None,:,:],axis=-1).sum(axis=1)))
    if index != 109:
        raise ValueError(f"Reset medoid changed from verified episode109 to {index}")
    target = starts[index]
    standalone_digest = hashlib.sha256(info_bytes)
    standalone_digest.update(json.dumps(standalone_records,sort_keys=True,separators=(",", ":")).encode())
    return {"target_id":"insert_123eps_episode109_start_v1", "task":TASK, "episodes":123,
              "method":"Recorded medoid minimizing total Euclidean raw-joint distance across all 123 frame-zero starts",
              "dataset_relative":DATASET_RELATIVE,
              "source_variant":"verified_position_export_of_original_insert",
              "source_column":"observation.state", "joint7_offset_applied":False,
              "coordinate_convention":"raw hardware joints in radians; no model joint-7 offset applied",
              "standalone_source_sha256":standalone_digest.hexdigest(),
              "conversion_report_sha256":hashlib.sha256(provenance_bytes).hexdigest(),
              "target":target,"info_sha256":hashlib.sha256(info_bytes).hexdigest(),
              "starts_sha256":hashlib.sha256(json.dumps(starts,sort_keys=True).encode()).hexdigest(),
              "reset_open_gripper":True,"retreat_base_z_m":.05,"joint_return_duration_sec":12.,
              "episode_starts":starts}


def derive(root: Path):
    report = summarize(root)
    directory=root/"assets/base40k_reset";directory.mkdir(exist_ok=True,parents=True)
    (directory/"reset_profile.json").write_text(json.dumps(report,indent=2))
    (directory/"insert_start_joints.txt").write_text(' '.join(format(v,'.17g') for v in report["target"]["raw_hardware_joints_rad"])+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='episode_starts'},indent=2))


if __name__ == "__main__":
    derive(Path(__file__).resolve().parents[2])
