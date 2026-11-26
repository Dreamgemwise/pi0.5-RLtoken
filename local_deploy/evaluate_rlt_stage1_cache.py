"""Evaluate a trained token on every held-out episode cache; no VLA/hardware."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"examples/fr3_rlt"),str(ROOT/"src"),str(ROOT/"packages/openpi-client/src")]
import jax
import jax.numpy as jnp
import numpy as np
from feature_policy import load_token
from stage1 import checked_cache


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--token-checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    manifest = checked_cache(args.manifest)
    model,params,metadata = load_token(args.token_checkpoint,manifest["source"])
    apply = jax.jit(lambda weights,x,m:model.apply({"params":weights},x,m,train=False)[0])
    rows = []
    for record in manifest["records"]:
        if record["split"]!="validation":
            continue
        with np.load(args.manifest.parent/record["file"],allow_pickle=False) as data:
            value = float(apply(params,jnp.asarray(data["prefix"],dtype=jnp.float32)[None],
                                jnp.asarray(data["mask"],dtype=bool)[None]))
        if not np.isfinite(value):
            raise RuntimeError("Nonfinite held-out reconstruction loss")
        rows.append(dict(episode=record["episode"],frame=record["frame"],mse=value))
    report = dict(token_steps=metadata["steps"],source_id=manifest["source"]["id"],
                  validation_frames=len(rows),validation_episodes=len({r["episode"] for r in rows}),
                  mean_mse=float(np.mean([r["mse"] for r in rows])),
                  median_mse=float(np.median([r["mse"] for r in rows])),
                  max_mse=max(r["mse"] for r in rows),per_frame=rows,
                  robot_connected=False,camera_connected=False,task_success_rate_measured=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="per_frame"}))


if __name__=="__main__":
    main()
