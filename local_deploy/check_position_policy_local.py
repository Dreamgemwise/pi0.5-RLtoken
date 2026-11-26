"""Load a position checkpoint and infer on recorded images; no robot connection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import av
import numpy as np
import pyarrow.parquet as pq

from openpi.policies import policy_config
from openpi.rtc.config import RTCConfig
from openpi.training import config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", default="pi05_fr3_insert_joint_position_rtc",
                        help="Use the matching full_rtc config for a full-parameter checkpoint")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/fr3_insert_red_block_into_green_block_clean_123eps_joint_position"))
    parser.add_argument("--episode", type=int, default=109)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--report", type=Path, default=Path("tmp/analysis/20261111_position_setup/policy_smoke.json"))
    args = parser.parse_args()
    info = json.loads((args.dataset / "meta/info.json").read_text())
    relative = dict(episode_chunk=args.episode // info["chunks_size"], episode_index=args.episode)
    table = pq.read_table(args.dataset / info["data_path"].format(**relative))
    state = np.asarray(table["observation.state"][args.frame].as_py(), dtype=np.float32)
    images = {}
    for key in ("observation.images.exterior_image_1_left", "observation.images.wrist_image_left"):
        path = args.dataset / info["video_path"].format(**relative, video_key=key)
        with av.open(str(path)) as container:
            for index, frame in enumerate(container.decode(video=0)):
                if index == args.frame:
                    images[key] = frame.to_ndarray(format="rgb24")
                    break
        if key not in images:
            raise ValueError(f"Frame {args.frame} missing from {path}")
    policy = policy_config.create_trained_policy(
        config.get_config(args.config),
        args.checkpoint,
        sample_kwargs=RTCConfig().sample_kwargs(),
    )
    joints = state[:7].copy()
    joints[6] -= np.float32(np.pi / 4)
    observation = {
        "observation/exterior_image_1_left": images["observation.images.exterior_image_1_left"],
        "observation/wrist_image_left": images["observation.images.wrist_image_left"],
        "observation/joint_position": joints,
        "observation/gripper_position": state[7:],
        "prompt": "Insert the red block into the green block",
        "action_space": "joint_position",
    }
    start = time.monotonic()
    ordinary = policy.infer(observation)["actions"]
    base_ms = (time.monotonic() - start) * 1000
    start = time.monotonic()
    guided = policy.infer({
        **observation,
        "prev_action_chunk": np.repeat(state[None], 50, axis=0),
        "inference_delay": 2,
        "execute_horizon": 15,
        "enable_rtc": True,
        "mask_prefix_delay": False,
        "max_guidance_weight": 0.3,
    })["actions"]
    rtc_ms = (time.monotonic() - start) * 1000
    if ordinary.shape != (50, 8) or guided.shape != (50, 8):
        raise ValueError("Position policy did not produce 50x8 targets")
    if not np.isfinite(ordinary).all() or not np.isfinite(guided).all():
        raise ValueError("Position policy produced nonfinite targets")
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "config": args.config,
        "episode": args.episode,
        "frame": args.frame,
        "metadata": policy.metadata,
        "without_previous_shape": list(ordinary.shape),
        "with_previous_shape": list(guided.shape),
        "without_previous_ms_including_compile": base_ms,
        "with_previous_ms_including_compile": rtc_ms,
        "all_targets_finite": True,
        "first_raw_hardware_target": guided[0].tolist(),
        "minimum_raw_hardware_target": guided.min(axis=0).tolist(),
        "maximum_raw_hardware_target": guided.max(axis=0).tolist(),
        "robot_connections": 0,
        "quality_assessment": "This checks execution of the model, not task success or deployment readiness.",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
