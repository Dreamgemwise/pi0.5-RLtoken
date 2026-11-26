"""Source-bound Base40k H50 checkpoint and recorded-observation contract.

This module is independent of all DROID/RLT legacy launchers and verifiers.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG_NAME = "pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k"
DATASET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
ACTION_HORIZON = 50
ACTION_DIMENSIONS = 8
IMAGE_KEYS = ("observation.images.exterior_image_1_left", "observation.images.wrist_image_left")
JOINT7_INPUT_OFFSET_RAD = np.float32(np.pi / 4)


def owned_path(path, *, root=None, must_exist=False):
    """Resolve paths before IO so symlinks cannot cross deployment boundaries."""
    root = Path(ROOT if root is None else root).resolve(strict=True)
    path = Path(path).expanduser().resolve(strict=must_exist)
    if not path.is_relative_to(root):
        raise ValueError(f"Base40k artifact must belong to this deployment: {path}")
    return path


def finalized_episode_paths(path):
    """Choose per-episode journals recursively; never master or pending logs."""
    path = Path(path)
    if path.is_dir():
        return sorted(path.glob("**/episode_*.jsonl"))
    if path.suffix != ".jsonl":
        raise ValueError("Replay input must be a finalized .jsonl episode")
    return [path]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_fingerprint(checkpoint):
    checkpoint = Path(checkpoint).resolve(strict=True)
    names = ["params/manifest.ocdbt", "assets/conversion_policy_metadata.json",
             f"assets/{DATASET_ID}/norm_stats.json"]
    hashes = {name: sha256(checkpoint/name) for name in names}
    return {"config": CONFIG_NAME, "files_sha256": hashes,
            "id": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metadata_equal(saved, expected):
    if isinstance(expected, float):
        return type(saved) in (float,int) and math.isclose(saved, expected, abs_tol=1e-7, rel_tol=0)
    return type(saved) is type(expected) and saved == expected


def validate_saved_contract(checkpoint, dataset, cfg, *, repo=ROOT):
    checkpoint, dataset, repo = map(Path, (checkpoint,dataset,repo))
    expected = cfg.policy_metadata
    require(cfg.name == CONFIG_NAME, "Base40k RLT accepts only its frozen Base40k config")
    strict = {"initialization_model":"pi05_base", "action_horizon":50, "action_dim":8,
        "action_space":"absolute_cartesian_pose", "pose_kind":"nominal_model_base_to_flange_fk",
        "base_frame":"fr3_link0", "target_frame":"fr3_link8", "position_units":"m",
        "orientation":"quaternion_xyzw", "observation_state":"joint_position_plus_gripper",
        "dataset_observation_column":"observation.joint_state", "policy_dt":1/15,
        "action_dt":1/15, "joint7_input_offset_rad":float(JOINT7_INPUT_OFFSET_RAD),
        "joint7_output_offset_rad":0., "gripper_convention":"closed_fraction", "rtc_enabled":False,
        "training_recipe":"cartesian_flange_vision_full_action_full_language_lora_40k",
        "training_image_encoder_full":True,"training_image_encoder_frozen":False,
        "training_image_backbone_frozen":False,"training_language_backbone_frozen":True,
        "training_action_expert_full":True,"image_lora_rank":0,"language_lora_rank":16,
        "optimizer_updates":40000}
    actual = json.loads((checkpoint/"assets/conversion_policy_metadata.json").read_text())
    for key,value in strict.items():
        require(metadata_equal(expected.get(key),value), f"Base config contract mismatch: {key}")
        require(metadata_equal(actual.get(key),value), f"Base checkpoint contract mismatch: {key}")
    for key,value in expected.items():
        require(metadata_equal(actual.get(key),value), f"Base saved training config mismatch: {key}")
    require(cfg.model.action_horizon == 50 and cfg.model.action_dim == 32, "Base must sample H50 with 32 model channels")
    require(bool(json.loads((checkpoint/"_CHECKPOINT_METADATA").read_text()).get("commit_timestamp_nsecs")), "Uncommitted Base checkpoint")
    require((checkpoint/"params/manifest.ocdbt").is_file(), "Missing Base parameter manifest")
    require(cfg.data.assets.asset_id == DATASET_ID and cfg.data.repo_id == DATASET_ID, "Wrong Base dataset identity")
    assets = Path(cfg.data.assets.assets_dir)
    if not assets.is_absolute(): assets = repo/assets
    require(assets.resolve() == (repo/"assets/pi05_fr3_insert_cartesian_flange").resolve(), "Wrong Base normalization directory")
    configured=assets/DATASET_ID
    saved=checkpoint/"assets"/DATASET_ID
    require(json.loads((configured/"norm_stats.json").read_text()) == json.loads((saved/"norm_stats.json").read_text()), "Base normalization differs")
    stats=json.loads((configured/"norm_stats.json").read_text())["norm_stats"]
    require(set(stats)=={"state","actions"},"Wrong Base stat fields")
    for feature in stats.values():
        for key in ["mean","std","q01","q99"]:
            arr=np.asarray(feature[key]);require(arr.shape==(8,) and np.isfinite(arr).all(),"Invalid Base normalization shape")
    provenance=json.loads((configured/"norm_stats_provenance.json").read_text())
    require(provenance.get("action_horizon")==50,"Base normalization horizon mismatch")
    require(provenance.get("norm_stats_sha256")==sha256(configured/"norm_stats.json"),"Base norm provenance mismatch")
    require(provenance.get("source_info_sha256")==sha256(dataset/"meta/info.json"),"Base dataset metadata mismatch")
    require(provenance.get("conversion_report_sha256")==sha256(dataset/"conversion_report.json"),"Base conversion provenance mismatch")
    return {"checkpoint_metadata":actual,"configured_norm_stats_sha256":sha256(configured/"norm_stats.json"),
        "all_training_metadata_fields_match":True,"normalization_arrays_match_configured_asset":True}


def observed_joint_state(raw_state):
    raw=np.asarray(raw_state,dtype=np.float32)
    require(raw.shape==(8,) and np.isfinite(raw).all(),"Invalid raw joint observation")
    value=raw.copy();value[6]-=JOINT7_INPUT_OFFSET_RAD
    return value


def validate_recorded_labels(joints, poses, actions):
    require(joints.ndim==2 and joints.shape[1:]==(8,) and len(joints)>0 and poses.shape==joints.shape==actions.shape,"Invalid recorded episode shapes")
    require(np.isfinite(joints).all() and np.isfinite(poses).all() and np.isfinite(actions).all(),"Nonfinite recorded data")
    require(np.array_equal(actions[:-1],poses[1:]) and np.array_equal(actions[-1],poses[-1]),"Expected next-frame Cartesian labels")
    require(np.array_equal(poses[:,7],joints[:,7]) and np.all((joints[:,7]>=0)&(joints[:,7]<=1)),"Invalid gripper convention")
    for values in [poses,actions]:
        q=values[:,3:7].astype(np.float64)
        require(np.allclose(np.linalg.norm(q,axis=1),1,atol=1e-6,rtol=0),"Non-unit recorded quaternion")
        require(np.all(np.sum(q[:-1]*q[1:],axis=1)>=-1e-7),"Broken recorded quaternion sign continuity")


def recorded_observation(dataset: Path, episode: int, frame_index: int) -> tuple[dict, dict]:
    import av
    import pyarrow.parquet as pq

    info = json.loads((dataset / "meta/info.json").read_text())
    require(
        (info["total_episodes"], info["total_frames"], info["fps"]) == (123, 43210, 15),
        "Unexpected Cartesian dataset size/frequency",
    )
    require(episode >= 0, "Episode must be nonnegative")
    relative = {"episode_chunk": episode // info["chunks_size"], "episode_index": episode}
    path = (dataset / info["data_path"].format(**relative)).resolve(strict=True)
    require(path.is_relative_to(dataset), "Parquet path escapes dataset")
    table = pq.read_table(path)
    joints = np.asarray(table["observation.joint_state"].to_pylist(), dtype=np.float32)
    poses = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    validate_recorded_labels(joints, poses, actions)
    require(0 <= frame_index < len(joints), "Recorded frame outside episode")
    raw = joints[frame_index].copy()
    observed = observed_joint_state(raw)
    images = {}
    sources = {}
    for key in IMAGE_KEYS:
        video = dataset / info["video_path"].format(**relative, video_key=key)
        with av.open(str(video)) as container:
            for index, frame in enumerate(container.decode(video=0)):
                if index == frame_index:
                    images[key] = frame.to_ndarray(format="rgb24")
                    break
        require(key in images, f"Recorded frame missing from {video}")
        sources[key] = {"video": str(video), "shape": list(images[key].shape)}
    tasks = {
        int(row["task_index"]): row["task"]
        for row in map(json.loads, (dataset / "meta/tasks.jsonl").read_text().splitlines())
    }
    prompt = tasks[int(table["task_index"][frame_index].as_py())]
    observation = {
        "observation/exterior_image_1_left": images[IMAGE_KEYS[0]],
        "observation/wrist_image_left": images[IMAGE_KEYS[1]],
        "observation/joint_position": observed[:7],
        "observation/gripper_position": observed[7:],
        "prompt": prompt,
        "action_space": "absolute_cartesian_pose",
    }
    return observation, {
        "episode": episode,
        "frame": frame_index,
        "raw_joint_state": raw.tolist(),
        "model_joint_observation": observed.tolist(),
        "recorded_cartesian_state": poses[frame_index].tolist(),
        "next_recorded_cartesian_target": actions[frame_index].tolist(),
        "all_episode_next_cartesian_labels_verified": True,
        "recorded_quaternion_unit_length_and_sign_continuity_verified": True,
        "prompt": prompt,
        "images": sources,
        "parquet_sha256": sha256(path),
    }
