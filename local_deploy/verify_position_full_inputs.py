"""CPU-only dataset/parameter-contract audit before queueing full finetuning."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import flax.nnx as nnx
import flax.traverse_util
import jax
import numpy as np
import pyarrow.parquet as pq

from openpi.training import config

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--report", type=Path, required=True)
args=parser.parse_args()
cfg=config.get_config("pi05_fr3_insert_joint_position_full_server")
assert cfg.freeze_filter is nnx.Nothing and "lora" not in cfg.model.paligemma_variant
assert cfg.num_train_steps==40000 and cfg.policy_metadata["action_space"]=="joint_position"
shape=jax.eval_shape(lambda: nnx.state(cfg.model.create(jax.random.key(42))))
flat=flax.traverse_util.flatten_dict(shape.to_pure_dict(),sep="/")
trainable=flax.traverse_util.flatten_dict(shape.filter(cfg.trainable_filter).to_pure_dict(),sep="/")
assert set(flat)==set(trainable)
count=sum(math.prod(x.shape) for x in flat.values())
assert count==3353433872 and not any("lora" in str(k) for k in flat)
dataset=Path("datasets")/cfg.data.repo_id
info=json.loads((dataset/"meta/info.json").read_text())
assert (info["total_episodes"],info["total_frames"],info["fps"])==(123,43210,15)
episodes=[json.loads(line)for line in(dataset/"meta/episodes.jsonl").open() if line.strip()]
assert len(episodes)==123
frames=0;hashes={}
for episode in episodes:
 i=episode["episode_index"]
 path=dataset/info["data_path"].format(episode_index=i,episode_chunk=i//info["chunks_size"])
 table=pq.read_table(path,columns=["observation.state","action"])
 state=np.asarray(table["observation.state"].to_pylist(),np.float32)
 action=np.asarray(table["action"].to_pylist(),np.float32)
 assert state.shape==action.shape==(episode["length"],8)
 assert np.isfinite(state).all() and np.isfinite(action).all()
 assert np.array_equal(action[:-1],state[1:]) and np.array_equal(action[-1],state[-1])
 frames+=len(state);hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
assert frames==43210
videos=list((dataset/"videos").rglob("*.mp4"))
assert len(videos)==246 and all(p.stat().st_size>0 for p in videos)
stats=Path("assets/pi05_fr3_insert_joint_position")/cfg.data.repo_id
prov=json.loads((stats/"norm_stats_provenance.json").read_text())
assert hashlib.sha256((stats/"norm_stats.json").read_bytes()).hexdigest()==prov["norm_stats_sha256"]
report=dict(config=cfg.name,total_parameters=count,trainable_parameters=count,lora_leaves=0,
 parameter_leaves=len(flat),episodes=len(episodes),frames=frames,videos=len(videos),fps=15,
 absolute_position_next_state_labels_verified=True,normalization_sha256=prov["norm_stats_sha256"],
 num_train_steps=cfg.num_train_steps,initializer=cfg.weight_loader.params_path,
 model=dict(paligemma=cfg.model.paligemma_variant,action_expert=cfg.model.action_expert_variant,
 action_horizon=cfg.model.action_horizon),parquet_sha256=hashes,robot_connections=0,gpu_training_started=False)
args.report.parent.mkdir(parents=True,exist_ok=True)
args.report.write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps({k:v for k,v in report.items() if k!="parquet_sha256"},indent=2))
