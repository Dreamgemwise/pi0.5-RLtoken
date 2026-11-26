"""Cache frozen Base40k features, train token only, and check ordinary-policy parity.

Training runs in a separate process over immutable feature files: no VLA model
or VLA optimizer is constructed by ``train``. This enforces rlt_alpha=0.
"""
from __future__ import annotations
import argparse
import asyncio
from dataclasses import asdict
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from examples.fr3_rlt_base40k.feature_policy import (DEFAULT_CHECKPOINT, DEFAULT_DATASET, ROOT, load_feature_policy,
                            save_token, source_fingerprint)
from examples.fr3_rlt_base40k.contract import CONFIG_NAME, owned_path
from examples.fr3_rlt_base40k.rl_token import RLTokenConfig, RLTokenModel


def emit(path: Path, record: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")


def cache(args):
    from examples.fr3_rlt_base40k.contract import recorded_observation
    import pyarrow.parquet as pq
    args.output = owned_path(args.output, root=ROOT)
    policy = load_feature_policy(args.checkpoint, args.dataset)
    args.output.mkdir(parents=True, exist_ok=True)
    episodes = list(range(123)) if args.episodes == "all" else [int(v) for v in args.episodes.split(",")]
    if not episodes or any(not 0 <= e < 123 for e in episodes):
        raise ValueError("Episode ids must be in [0,122]")
    info = json.loads((args.dataset / "meta/info.json").read_text())
    manifest_path = args.output / "manifest.json"
    previous = None
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if (previous.get("format") != "fr3_base40k_h50_feature_cache_v1"
                or previous["source"] != policy.source):
            raise ValueError("Cannot mix SFT sources in one feature cache")
    manifest = {"format": "fr3_base40k_h50_feature_cache_v1", "source": policy.source,
                "dataset": str(args.dataset.resolve()), "records": []}
    known_records = {r["file"]: r for r in previous["records"]} if previous else {}
    for episode in episodes:
        relative = {"episode_chunk": episode // info["chunks_size"], "episode_index": episode}
        count = pq.read_metadata(args.dataset / info["data_path"].format(**relative)).num_rows
        indices = np.unique(np.linspace(0, count-1, min(args.frames_per_episode, count), dtype=int))
        for frame in indices:
            filename = f"episode_{episode:06d}_frame_{frame:06d}.npz"
            path = args.output / filename
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    if str(saved["source_id"]) != policy.source["id"]:
                        raise ValueError("Existing feature source mismatch")
            else:
                obs, provenance = recorded_observation(args.dataset, episode, int(frame))
                prefix, mask = policy.extract(obs)
                temporary = path.with_name(path.name + ".tmp")
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, prefix=prefix[0].astype(np.float16), mask=mask[0],
                        episode=np.int64(episode), frame=np.int64(frame), source_id=np.asarray(policy.source["id"]),
                        observation_provenance=np.asarray(json.dumps(provenance)))
                temporary.replace(path)
            record = {"file": filename, "episode": episode, "frame": int(frame),
                      "split": "validation" if episode % 10 == 0 else "train",
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            known_records[filename] = record
            manifest["records"] = sorted(known_records.values(), key=lambda item: (item["episode"], item["frame"]))
            temporary = manifest_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(manifest, indent=2))
            temporary.replace(manifest_path)
            print(json.dumps({"event": "feature_cached", **record}), flush=True)


def checked_cache(manifest_path):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != "fr3_base40k_h50_feature_cache_v1":
        raise ValueError("Unknown feature cache format")
    if (manifest.get("source", {}).get("config") != CONFIG_NAME
            or not isinstance(manifest.get("source", {}).get("id"), str)
            or not manifest["source"]["id"]):
        raise ValueError("Feature cache must bind this Base40k frozen source")
    records = manifest["records"]
    if not records:
        raise ValueError("Empty feature cache")
    train_episodes = {r["episode"] for r in records if r["split"] == "train"}
    val_episodes = {r["episode"] for r in records if r["split"] == "validation"}
    if not train_episodes or not val_episodes or train_episodes & val_episodes:
        raise ValueError("Need nonempty disjoint episode train/validation sets")
    manifest_path = owned_path(manifest_path, root=ROOT, must_exist=True)
    if manifest["source"] != source_fingerprint(ROOT / "checkpoints/base40k/39999"):
        raise ValueError("Feature cache source differs from this deployment's Base40k checkpoint")
    for rec in records:
        path = (manifest_path.parent / rec["file"]).resolve(strict=True)
        if not path.is_relative_to(manifest_path.parent.resolve()):
            raise ValueError("Cache file escapes cache directory")
        if hashlib.sha256(path.read_bytes()).hexdigest() != rec["sha256"]:
            raise ValueError(f"Feature cache checksum mismatch: {path}")
    return manifest


def train(args):
    if args.steps <= 0 or args.batch_size <= 0 or not 0 < args.learning_rate <= .01:
        raise ValueError("Invalid Stage1 training parameters")
    args.manifest = owned_path(args.manifest, root=ROOT, must_exist=True)
    args.output = owned_path(args.output, root=ROOT)
    manifest = checked_cache(args.manifest)
    source = manifest["source"]
    records = {split: [r for r in manifest["records"] if r["split"] == split] for split in ("train", "validation")}
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "training_config.json").exists():
        raise ValueError("Training output already exists; use a new run directory to preserve checkpoints")
    cfg = RLTokenConfig(embed_dim=2048, input_dim=2048, num_rl_tokens=1, num_layers=2)
    module = RLTokenModel(cfg)

    def load_batch(rows):
        features, masks = [], []
        for r in rows:
            with np.load(args.manifest.parent / r["file"], allow_pickle=False) as data:
                if str(data["source_id"]) != source["id"]:
                    raise ValueError("Cache source id mismatch")
                x = np.asarray(data["prefix"], dtype=np.float32)
                m = np.asarray(data["mask"], dtype=bool)
            if x.ndim != 2 or x.shape[-1] != 2048 or m.shape != x.shape[:1] or not m.any() or not np.isfinite(x).all():
                raise ValueError("Invalid cached feature")
            features.append(x)
            masks.append(m)
        return jnp.asarray(np.stack(features)), jnp.asarray(np.stack(masks))

    x, mask = load_batch([records["train"][0]] * args.batch_size)
    params = module.init(jax.random.key(args.seed), x, mask, train=False)["params"]
    optimizer = optax.chain(optax.clip_by_global_norm(1.), optax.adam(args.learning_rate))
    state = optimizer.init(params)

    @partial(jax.jit, donate_argnums=(0, 1))
    def update(p, state, x, m):
        def loss_fn(weights):
            return module.apply({"params": weights}, x, m, train=False)[0]
        loss, grad = jax.value_and_grad(loss_fn)(p)
        updates, state = optimizer.update(grad, state, p)
        return optax.apply_updates(p, updates), state, loss, optax.global_norm(grad)

    evaluate = jax.jit(lambda p, x, m: module.apply({"params": p}, x, m, train=False)[0])
    rng = np.random.default_rng(args.seed)
    best = float("inf")
    start = time.monotonic()
    log = args.output / "metrics.jsonl"
    config = {"format": "fr3_base40k_h50_rlt_stage1_training_v1", "source": source, "token_config": asdict(cfg),
              "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"},
              "sft_loaded_by_train_process": False, "sft_frozen_by_cached_feature_boundary": True,
              "train_episodes": sorted({r["episode"] for r in records["train"]}),
              "validation_episodes": sorted({r["episode"] for r in records["validation"]})}
    (args.output / "training_config.json").write_text(json.dumps(config, indent=2))
    for step in range(1, args.steps+1):
        update_start = time.monotonic()
        rows = [records["train"][i] for i in rng.integers(len(records["train"]), size=args.batch_size)]
        x, mask = load_batch(rows)
        params, state, loss, grad_norm = update(params, state, x, mask)
        value = float(loss)
        update_ms = (time.monotonic()-update_start)*1000
        if not np.isfinite(value) or not np.isfinite(float(grad_norm)):
            raise RuntimeError("Nonfinite Stage1 update")
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            values = []
            for rec in records["validation"][:args.validation_samples]:
                vx, vm = load_batch([rec] * args.batch_size)
                values.append(float(evaluate(params, vx, vm)))
            metrics = {"step": step, "train_mse": value, "validation_mse": float(np.mean(values)),
                       "grad_norm": float(grad_norm), "elapsed_sec": time.monotonic()-start,
                       "train_update_ms_including_cache_read": update_ms}
            emit(log, metrics)
            print(json.dumps(metrics), flush=True)
            save_token(args.output / "token_last.npz", params, cfg, source=source, steps=step, metrics=metrics)
            if metrics["validation_mse"] < best:
                best = metrics["validation_mse"]
                # Same parameters and metadata as last: atomic hardlink avoids
                # writing another multi-GB checkpoint and preserves the best.
                best_temporary = args.output / "token_best.npz.tmp"
                best_temporary.unlink(missing_ok=True)
                os.link(args.output / "token_last.npz", best_temporary)
                best_temporary.replace(args.output / "token_best.npz")


def check(args):
    from examples.fr3_rlt_base40k.contract import recorded_observation
    args.output = owned_path(args.output, root=ROOT)
    policy = load_feature_policy(args.checkpoint, args.dataset, args.token_checkpoint,
                                 shared_prefix_inference=args.shared_prefix_inference)
    obs, provenance = recorded_observation(args.dataset, args.episode, args.frame)
    noise = np.random.default_rng(42).standard_normal((50, 32)).astype(np.float32)
    base = policy.base.infer(obs, noise=noise)
    wrapped = policy.infer(obs, noise=noise)
    difference = float(np.max(np.abs(base["actions"]-wrapped["actions"])))
    if difference != 0.:
        raise RuntimeError(f"Frozen baseline parity failed: {difference}")
    prefix, mask = policy.extract(obs)
    result = {"frozen_baseline_max_absolute_difference": difference,
              "actions_shape": list(wrapped["actions"].shape), "prefix_shape": list(prefix.shape),
              "valid_image_tokens": int(mask.sum()), "source": policy.source,
              "metadata": policy.metadata, "recorded_input": provenance,
              "gpu_devices": [str(d) for d in jax.devices()],
              "robot_connected": False, "camera_connected": False}
    if "z_rl" in wrapped:
        result["z_shape"] = list(wrapped["z_rl"].shape)
        shared_output, shared_prefix, shared_mask = policy.infer_shared(obs, noise=noise)
        prefix_difference = float(np.max(np.abs(np.asarray(shared_prefix)-prefix)))
        shared_action_difference = float(np.max(np.abs(shared_output["actions"]-base["actions"])))
        if prefix_difference != 0 or shared_action_difference != 0 or not np.array_equal(np.asarray(shared_mask), mask):
            raise RuntimeError("Shared prefix differs from ordinary action/prefix paths")
        result["shared_prefix_max_absolute_difference"] = prefix_difference
        result["shared_prefix_actions_max_absolute_difference"] = shared_action_difference
        saved_rng = policy.base._rng
        ordinary_random = policy.base.infer(obs)
        policy.base._rng = saved_rng
        shared_random, _, _ = policy.infer_shared(obs)
        if not np.array_equal(ordinary_random["actions"], shared_random["actions"]):
            raise RuntimeError("Shared prefix changed RNG/noise sampling semantics")
        result["shared_prefix_same_rng_sampling_verified"] = True
        timings = []
        for _ in range(3):
            started = time.monotonic()
            repeated = policy.infer(obs, noise=noise)
            if not np.array_equal(repeated["actions"], base["actions"]):
                raise RuntimeError("Feature hook changed frozen baseline inference")
            timings.append({"total_ms": (time.monotonic()-started)*1000, **repeated["rlt_timing"]})
        result["stable_recorded_inference_timings"] = timings
    if args.websocket_port:
        from openpi.serving.websocket_policy_server import WebsocketPolicyServer
        from openpi_client.websocket_client_policy import WebsocketClientPolicy

        def client_check():
            client = WebsocketClientPolicy("127.0.0.1", args.websocket_port)
            try:
                metadata = client.get_server_metadata()
                output = client.infer(obs)
                if np.asarray(output["actions"]).shape != (50, 8) or not np.isfinite(output["actions"]).all():
                    raise RuntimeError("WebSocket action contract mismatch")
                if policy.token is not None and (np.asarray(output.get("z_rl")).shape != (2048,)
                        or not np.isfinite(output["z_rl"]).all()):
                    raise RuntimeError("WebSocket token contract mismatch")
                if metadata["rlt_source_id"] != policy.source["id"] or metadata["rlt_token_id"] != policy.token_id:
                    raise RuntimeError("WebSocket source identity mismatch")
                return {"port": args.websocket_port, "metadata_verified": True,
                        "actions_shape": list(np.asarray(output["actions"]).shape),
                        "z_shape": list(np.asarray(output["z_rl"]).shape) if "z_rl" in output else None}
            finally:
                client._ws.close()

        async def roundtrip():
            task = asyncio.create_task(WebsocketPolicyServer(policy, host="127.0.0.1",
                port=args.websocket_port, metadata=policy.metadata).run())
            try:
                await asyncio.sleep(.2)
                if task.done():
                    await task
                return await asyncio.to_thread(client_check)
            finally:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        result["websocket_roundtrip"] = asyncio.run(roundtrip())
        result["websocket_closed_after_check"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    caching = commands.add_parser("cache", allow_abbrev=False)
    caching.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    caching.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    caching.add_argument("--episodes", default="all")
    caching.add_argument("--frames-per-episode", type=int, default=4)
    caching.add_argument("--output", type=Path, required=True)
    caching.set_defaults(func=cache)
    training = commands.add_parser("train", allow_abbrev=False)
    training.add_argument("--manifest", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--steps", type=int, default=5000)
    training.add_argument("--batch-size", type=int, default=1)
    training.add_argument("--learning-rate", type=float, default=1e-4)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--log-every", type=int, default=50)
    training.add_argument("--validation-samples", type=int, default=16)
    training.set_defaults(func=train)
    checking = commands.add_parser("check", allow_abbrev=False)
    checking.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    checking.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    checking.add_argument("--token-checkpoint", type=Path)
    checking.add_argument("--shared-prefix-inference", action=argparse.BooleanOptionalAction, default=True)
    checking.add_argument("--episode", type=int, default=109)
    checking.add_argument("--frame", type=int, default=0)
    checking.add_argument("--websocket-port", type=int, default=0,
                          help="Optional temporary localhost policy/client round-trip, closed before exit")
    checking.add_argument("--output", type=Path, required=True)
    checking.set_defaults(func=check)
    args = parser.parse_args()
    if getattr(args, "frames_per_episode", 1) < 1 or getattr(args, "log_every", 1) < 1 or getattr(args, "validation_samples", 1) < 1:
        parser.error("Frame/log/validation counts must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
