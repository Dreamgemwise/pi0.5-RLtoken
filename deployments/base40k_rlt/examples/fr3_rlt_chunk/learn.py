"""CPU learner for the isolated direct-action C10 Base40k RLT deployment.

Initialize once, then watch finalized new-format episode journals. The random
Actor is never eligible for execution until both warmup gates are satisfied.
No model server, camera, gamepad or robot is opened by this program.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

# The learner is deliberately CPU-only, even on the serving workstation.
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import numpy as np

from .algorithm import ActionNormalizer, ChunkConfig, ChunkTrainer, FORMAT, _read_metadata
from .replay import build_transitions, finalized_episode_paths, read_episode, stack_batch

ROOT = Path(__file__).resolve().parents[2]
DATASET = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
CONFIG = "pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k"
DEFAULT_OUTPUT = "checkpoints/rlt_chunk/base40k_c10_v1"
DEFAULT_EPISODES = "logs/base40k_chunk_rlt_v1"
DEFAULT_TOKEN = "checkpoints/rlt_stage1/base40k_h50_39999_full5000_v1/token_best.npz"


def owned(path, root, *, must_exist=False):
    root = Path(root).resolve(strict=True)
    value = Path(path).expanduser()
    value = (root/value if not value.is_absolute() else value).resolve(strict=must_exist)
    if not value.is_relative_to(root):
        raise ValueError(f"Chunk RLT artifact must belong to its deployment root: {value}")
    return value


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assets(root, token_checkpoint=DEFAULT_TOKEN):
    """Bind quantiles, frozen VLA identity and frozen token to this bundle."""
    root = Path(root).resolve(strict=True)
    checkpoint = owned("checkpoints/base40k/39999", root, must_exist=True)
    names = ["params/manifest.ocdbt", "assets/conversion_policy_metadata.json",
             f"assets/{DATASET}/norm_stats.json"]
    paths = {name: owned(checkpoint/name, root, must_exist=True) for name in names}
    meta = json.loads(paths[names[1]].read_text())
    expected = dict(initialization_model="pi05_base", action_horizon=50, action_dim=8,
                    action_space="absolute_cartesian_pose", orientation="quaternion_xyzw",
                    gripper_convention="closed_fraction", policy_dt=1/15, action_dt=1/15,
                    training_recipe="cartesian_flange_vision_full_action_full_language_lora_40k",
                    optimizer_updates=40000)
    if any(type(meta.get(key)) is not type(value) or meta[key] != value for key, value in expected.items()):
        raise ValueError("Direct chunk learner requires its owned frozen Base40k H50 checkpoint")
    hashes = {name: sha256(path) for name, path in paths.items()}
    source = dict(config=CONFIG, files_sha256=hashes,
                  id=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest())
    token = owned(token_checkpoint, root, must_exist=True)
    if not token.is_relative_to(root/"checkpoints"):
        raise ValueError("Frozen token must be under the deployment checkpoints directory")
    with np.load(token, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["__metadata__"]))
    tc = metadata.get("config", {})
    if (metadata.get("format") != "fr3_base40k_h50_rlt_token_v1"
            or metadata.get("source") != source or metadata.get("sft_frozen") is not True
            or metadata.get("rlt_alpha") != 0.0 or type(metadata.get("steps")) is not int
            or metadata["steps"] < 1 or metadata.get("feature_kind") != "post_transformer_image_prefix"
            or metadata.get("image_only") is not True or tc.get("input_dim") != 2048
            or tc.get("embed_dim") != 2048 or tc.get("num_rl_tokens") != 1):
        raise ValueError("Frozen token is not trained and bound to this Base40k source")
    contract = dict(rlt_source_id=source["id"], rlt_token_id=sha256(token))
    return ActionNormalizer.from_file(paths[names[2]]), contract, dict(source=source,
        token_checkpoint=str(token), norm_stats=str(paths[names[2]]), runtime_device="cpu")


def _json_atomic(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", prefix="."+path.name, dir=path.parent,
                                     delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(value, stream, indent=2)
            stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def status(directory, *, expected_contract=None):
    with np.load(Path(directory)/"learner.npz", allow_pickle=False) as archive:
        meta = _read_metadata(archive, expected_contract)
    config = meta["config"]
    return dict(format=FORMAT, step=meta["step"], actor_version=meta["version"],
        ready=meta["ready"], valid_chunks=meta["valid_chunks"], update_budget=meta["update_budget"],
        imported_episodes=len(meta["imported"]), warmup_min_size=config["warmup_min_size"],
        warmup_updates=config["warmup_updates"], actor_output=meta["actor_output"],
        execution_policy="RL eligible between episodes" if meta["ready"] else "frozen Base only",
        contract=meta["contract"], runtime_device="cpu")


def initialize(root, output=DEFAULT_OUTPUT, token_checkpoint=DEFAULT_TOKEN, *, config=None):
    root = Path(root).resolve(strict=True)
    output = owned(output, root)
    if output.exists():
        raise ValueError("Initialization refuses to overwrite an existing learner; use --resume")
    normalizer, contract, provenance = assets(root, token_checkpoint)
    trainer = ChunkTrainer(config or ChunkConfig(), normalizer, contract)
    if trainer.ready or trainer.step or trainer.actor_version:
        raise RuntimeError("Fresh direct Actor must be random and ineligible for execution")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.initialize-", dir=output.parent))
    try:
        trainer.save(temporary)
        _json_atomic(temporary/"contract.json", contract)
        _json_atomic(temporary/"initialization.json", dict(provenance,
            format=FORMAT, config=asdict(trainer.config), random_actor=True, ready=False,
            base_only_during_warmup=True, optimizer_updates=0, robot_connected=False,
            actor_output="direct_absolute_action_chunk"))
        # Reserve the name without replacing any previous training run.
        output.mkdir(exist_ok=False)
        for path in temporary.iterdir():
            os.link(path, output/path.name)
    finally:
        shutil.rmtree(temporary)
    return status(output, expected_contract=contract)


def load_owned(root, output=DEFAULT_OUTPUT, token_checkpoint=DEFAULT_TOKEN):
    directory = owned(output, root, must_exist=True)
    normalizer, contract, _ = assets(root, token_checkpoint)
    owned(directory/"learner.npz", root, must_exist=True)
    trainer = ChunkTrainer.load(directory, expected_contract=contract)
    if trainer.normalizer.metadata() != normalizer.metadata():
        raise ValueError("Learner quantiles differ from its frozen Base40k source")
    return trainer, directory


def import_replays(trainer, episodes, root):
    """Reload trusted files each start; persistent digests grant budget once."""
    paths = finalized_episode_paths(owned(episodes, root, must_exist=True))
    replay, reports, loaded = [], [], set()
    for path in paths:
        path = owned(path, root, must_exist=True)
        digest = sha256(path)
        records, report = build_transitions(read_episode(path), expected_contract=trainer.contract)
        fresh = trainer.register_replay(str(path), digest, len(records))
        replay.extend(records); loaded.add(str(path))
        reports.append(dict(path=str(path), new=fresh, **report))
    missing = set(trainer.imported)-loaded
    if missing:
        raise ValueError("Previously imported replay disappeared or episodes root changed: "+str(sorted(missing)))
    return replay, reports


@contextmanager
def learner_lock(directory):
    with (Path(directory)/"learner.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another learner owns this output directory") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def watch(root, output, episodes, token_checkpoint, *, resume=False, batch_size=128,
          updates=100000, poll_sec=2., updates_per_cycle=100, once=False):
    if (type(batch_size) is not int or batch_size < 1 or type(updates) is not int or updates < 1
            or not np.isfinite(poll_sec) or not 0 < poll_sec <= 60
            or type(updates_per_cycle) is not int or updates_per_cycle < 1):
        raise ValueError("Invalid learner batch/update/poll settings")
    directory = owned(output, root)
    if directory.exists() and not resume:
        raise ValueError("Existing learner requires --resume; progress is never silently replaced")
    if not directory.exists():
        if resume:
            raise ValueError("Cannot resume a missing learner; initialize it first")
        initialize(root, output, token_checkpoint)
    # Reserve writer ownership before reading optimizer state.
    with learner_lock(directory):
        trainer, directory = load_owned(root, output, token_checkpoint)
        episodes = owned(episodes, root)
        episodes.mkdir(parents=True, exist_ok=True)
        try:
            while True:
                replay, reports = import_replays(trainer, episodes, root)
                for report in reports:
                    if report["new"]:
                        print(json.dumps(dict(event="replay_imported", **report)), flush=True)
                # Persist digests/budget before any update, including below warmup minimum.
                trainer.save(directory)
                allowed = min(updates_per_cycle, trainer.update_budget, max(0, updates-trainer.step))
                if trainer.valid_chunks < trainer.config.warmup_min_size:
                    allowed = 0
                for _ in range(allowed):
                    # Step-indexed selection is restart-stable; optimizer/JAX RNG are serialized.
                    rng = np.random.default_rng(np.random.SeedSequence([trainer.config.seed, trainer.step]))
                    selection = rng.integers(len(replay), size=batch_size)
                    metrics = trainer.update(stack_batch(replay[int(i)] for i in selection))
                    if trainer.step % 10 == 0 or trainer.step == trainer.config.warmup_updates:
                        print(json.dumps(dict(event="learner_update", **metrics)), flush=True)
                trainer.save(directory)
                current = status(directory, expected_contract=trainer.contract)
                _json_atomic(directory/"status.json", current)
                print(json.dumps(dict(event="learner_status", **current)), flush=True)
                if once or trainer.step >= updates:
                    return current
                time.sleep(poll_sec)
        except KeyboardInterrupt:
            trainer.save(directory)
            return status(directory, expected_contract=trainer.contract)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument("--episodes", type=Path, default=Path(DEFAULT_EPISODES))
    parser.add_argument("--token-checkpoint", type=Path, default=Path(DEFAULT_TOKEN))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--initialize", action="store_true")
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--check-status", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--updates", type=int, default=100000)
    parser.add_argument("--poll-sec", type=float, default=2.)
    parser.add_argument("--updates-per-cycle", type=int, default=100)
    parser.add_argument("--once", action="store_true", help="Import/train one CPU cycle then exit")
    args = parser.parse_args(argv)
    root = args.root.resolve(strict=True)
    if not Path(sys.executable).resolve().is_relative_to(owned("runtime", root, must_exist=True)):
        raise ValueError("Use the selected deployment's runtime/bin/python for this CPU learner")
    if args.resume and not args.watch:
        parser.error("--resume applies to --watch")
    if args.initialize:
        report = initialize(root, args.output, args.token_checkpoint)
    elif args.check_status:
        normalizer, contract, _ = assets(root, args.token_checkpoint)
        directory = owned(args.output, root, must_exist=True)
        report = status(owned(directory/"learner.npz", root, must_exist=True).parent,
                        expected_contract=contract)
        with np.load(directory/"learner.npz", allow_pickle=False) as archive:
            if _read_metadata(archive)["normalizer"] != normalizer.metadata():
                raise ValueError("Learner quantiles differ from frozen source")
    else:
        report = watch(root, args.output, args.episodes, args.token_checkpoint, resume=args.resume,
            batch_size=args.batch_size, updates=args.updates, poll_sec=args.poll_sec,
            updates_per_cycle=args.updates_per_cycle, once=args.once)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
