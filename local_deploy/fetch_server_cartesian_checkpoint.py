"""Download and verify the completed Cartesian flange policy, without optimizer state."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import tempfile


REPO = Path(__file__).resolve().parent.parent
REMOTE_CHECKPOINT = (
    "/data/mqz/pi05_fr3_cartesian/checkpoints/pi05_fr3_insert_cartesian_flange_server/"
    "insert_cartesian_flange_pi05_base_batch8_20k_v1/19999"
)
LOCAL_CHECKPOINT = REPO / "checkpoints/pi05_fr3_insert_cartesian_flange_server/insert_cartesian_flange_pi05_base_batch8_20k_v1/19999"
ASSET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
DROID_RECIPE = "cartesian_flange_droid_vision_full_action_full_language_lora_40k"
SUPPORTED_INITIALIZERS = {"pi05_base": 50, "pi05_droid": 15}
REMOTE_MANIFEST = r'''
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, sys
p = Path(sys.argv[1]).resolve(strict=True)
metadata = json.loads((p / "_CHECKPOINT_METADATA").read_text())
expected_step = sys.argv[2]
expected_initializer = sys.argv[3]
expected_horizon = int(sys.argv[4])
if {"pi05_base": 50, "pi05_droid": 15}.get(expected_initializer) != expected_horizon:
    raise SystemExit("Unsupported initializer/horizon pair")
if p.name != expected_step or not metadata.get("commit_timestamp_nsecs"):
    raise SystemExit("Expected the committed final server checkpoint " + expected_step)
policy = json.loads((p / "assets/conversion_policy_metadata.json").read_text())
if (policy.get("action_space"), policy.get("initialization_model"), policy.get("action_dim"), policy.get("action_horizon")) != ("absolute_cartesian_pose", expected_initializer, 8, expected_horizon):
    raise SystemExit("Unexpected model action space or initializer")
for key, value in {
    "pose_kind": "nominal_model_base_to_flange_fk",
    "base_frame": "fr3_link0", "target_frame": "fr3_link8",
    "position_units": "m", "orientation": "quaternion_xyzw",
    "observation_state": "joint_position_plus_gripper",
    "dataset_observation_column": "observation.joint_state",
    "rtc_enabled": False,
}.items():
    if policy.get(key) != value:
        raise SystemExit("Unexpected Cartesian policy convention: " + key)
for key in ("policy_dt", "action_dt"):
    if abs(policy.get(key, 0) - 1 / 15) > 1e-8:
        raise SystemExit("Unexpected Cartesian policy period: " + key)
files = {}
for q in sorted(p.rglob("*")):
    relative = q.relative_to(p).as_posix()
    if not (relative.startswith("params/") or relative.startswith("assets/") or relative == "_CHECKPOINT_METADATA"):
        continue
    if q.is_symlink():
        raise SystemExit("Unexpected checkpoint symlink: " + relative)
    if not q.is_file():
        continue
    digest = hashlib.sha256()
    with q.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    files[relative] = {"size": q.stat().st_size, "sha256": digest.hexdigest()}
for required in ("params/manifest.ocdbt", "params/_METADATA", "assets/conversion_policy_metadata.json", "assets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange/norm_stats.json"):
    if required not in files:
        raise SystemExit("Missing inference checkpoint file: " + required)
print(json.dumps({"checkpoint": str(p), "checkpoint_commit_timestamp_nsecs": metadata["commit_timestamp_nsecs"], "policy_metadata": policy, "files": files, "total_bytes": sum(f["size"] for f in files.values()), "created_at_utc": datetime.now(timezone.utc).isoformat()}))
'''


def validate_policy_metadata(
    policy: dict, *, expected_initializer: str = "pi05_base", expected_action_horizon: int = 50,
) -> None:
    """Reject a joint model, a TCP pose, or different quaternion/clock units."""
    if type(expected_action_horizon) is not int or SUPPORTED_INITIALIZERS.get(expected_initializer) != expected_action_horizon:
        raise ValueError("Unsupported initializer/horizon pair")
    expected = {
        "action_space": "absolute_cartesian_pose",
        "initialization_model": expected_initializer, "action_dim": 8, "action_horizon": expected_action_horizon,
        "pose_kind": "nominal_model_base_to_flange_fk",
        "base_frame": "fr3_link0", "target_frame": "fr3_link8",
        "position_units": "m", "orientation": "quaternion_xyzw",
        "observation_state": "joint_position_plus_gripper",
        "dataset_observation_column": "observation.joint_state",
        "gripper_convention": "closed_fraction", "rtc_enabled": False,
    }
    for key, value in expected.items():
        actual = policy.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"Unexpected Cartesian checkpoint metadata {key}: {actual!r}")
    for key in ("policy_dt", "action_dt"):
        actual = policy.get(key)
        if type(actual) not in (int, float) or not abs(actual - 1 / 15) <= 1e-8:
            raise ValueError(f"Unexpected Cartesian checkpoint action clock: {key}")


def validate_manifest(
    manifest: dict, *, expected_step: int | None = None, expected_recipe: str | None = None,
    expected_initializer: str = "pi05_base", expected_action_horizon: int = 50,
) -> None:
    if not manifest.get("checkpoint_commit_timestamp_nsecs") or not manifest.get("files"):
        raise ValueError("Incomplete remote checkpoint manifest")
    validate_policy_metadata(
        manifest.get("policy_metadata", {}), expected_initializer=expected_initializer,
        expected_action_horizon=expected_action_horizon,
    )
    if expected_step is not None and PurePosixPath(manifest.get("checkpoint", "")).name != str(expected_step):
        raise ValueError(f"Expected checkpoint {expected_step}")
    policy = manifest["policy_metadata"]
    if expected_recipe is not None and policy.get("training_recipe") != expected_recipe:
        raise ValueError("Unexpected checkpoint training recipe")
    if expected_recipe == "cartesian_flange_language_image_lora_action_full_40k":
        for key, value in {
            "training_image_backbone_frozen": True, "training_language_backbone_frozen": True,
            "training_action_expert_full": True, "image_lora_rank": 16,
            "image_lora_alpha": 16.0, "language_lora_rank": 16, "optimizer_updates": 40000,
        }.items():
            if type(policy.get(key)) is not type(value) or policy[key] != value:
                raise ValueError(f"Unexpected 40k LoRA training contract: {key}")
    if expected_initializer == "pi05_droid" and policy.get("training_recipe") != DROID_RECIPE:
        raise ValueError("Unexpected DROID training recipe")
    if expected_recipe == "cartesian_flange_vision_full_action_full_language_lora_40k" or expected_initializer == "pi05_droid":
        for key, value in {
            "training_image_encoder_frozen": False, "training_image_backbone_frozen": False,
            "training_image_encoder_full": True, "training_language_backbone_frozen": True,
            "training_action_expert_full": True, "image_lora_rank": 0,
            "language_lora_rank": 16, "optimizer_updates": 40000,
        }.items():
            if type(policy.get(key)) is not type(value) or policy[key] != value:
                raise ValueError(f"Unexpected 40k full-vision training contract: {key}")
    if expected_initializer == "pi05_droid":
        for key, value in {"wire_action_dim": 8, "model_action_dim": 32}.items():
            if type(policy.get(key)) is not int or policy[key] != value:
                raise ValueError(f"Unexpected DROID action dimensions: {key}")
    required = {"params/manifest.ocdbt", "params/_METADATA", "_CHECKPOINT_METADATA",
                "assets/conversion_policy_metadata.json", f"assets/{ASSET_ID}/norm_stats.json"}
    if not required.issubset(manifest["files"]):
        raise ValueError("Incomplete Cartesian inference files")
    for name, entry in manifest["files"].items():
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or not (
            name.startswith("params/") or name.startswith("assets/") or name == "_CHECKPOINT_METADATA"
        ):
            raise ValueError(f"Unexpected manifest path: {name}")
        if entry["size"] < 0 or len(entry["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in entry["sha256"]):
            raise ValueError(f"Invalid manifest entry: {name}")


def verify(root: Path, manifest: dict) -> None:
    for name, entry in manifest["files"].items():
        path = root / name
        if not path.is_file() or path.is_symlink() or path.stat().st_size != entry["size"]:
            raise ValueError(f"Missing or incomplete downloaded file: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"SHA256 mismatch: {path}")
    policy = json.loads((root / "assets/conversion_policy_metadata.json").read_text())
    if policy != manifest["policy_metadata"]:
        raise ValueError("Downloaded policy metadata differs from the source manifest")
    droid = policy.get("initialization_model") == "pi05_droid"
    assets_root = "assets/pi05_fr3_cartesian_droid_h15" if droid else "assets/pi05_fr3_insert_cartesian_flange"
    local_stats = REPO / assets_root / ASSET_ID / "norm_stats.json"
    downloaded_stats = root / "assets" / ASSET_ID / "norm_stats.json"
    if droid and not local_stats.is_file():
        raise ValueError("Missing dedicated DROID H15 normalization asset")
    if local_stats.is_file() and local_stats.read_bytes() != downloaded_stats.read_bytes():
        raise ValueError("Checkpoint normalization differs from the local Cartesian training assets")
    if droid:
        provenance = json.loads(local_stats.with_name("norm_stats_provenance.json").read_text())
        expected = {
            "config_name": "pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k",
            "action_horizon": 15, "stat_dimensions": 8, "model_action_dimensions_after_padding": 32,
            "action_space": "absolute_cartesian_pose", "base_frame": "fr3_link0", "target_frame": "fr3_link8",
            "dataset_observation_column": "observation.joint_state", "action_vectors_including_horizon_padding": 648150,
        }
        for key, value in expected.items():
            if type(provenance.get(key)) is not type(value) or provenance[key] != value:
                raise ValueError(f"DROID normalization provenance mismatch: {key}")
        source_info = REPO / "datasets" / ASSET_ID / "meta/info.json"
        conversion = REPO / "datasets" / ASSET_ID / "conversion_report.json"
        for key, path in (("norm_stats_sha256", local_stats), ("source_info_sha256", source_info),
                          ("conversion_report_sha256", conversion)):
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != provenance.get(key):
                raise ValueError(f"DROID normalization source checksum mismatch: {key}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="mqz@10.10.30.206")
    parser.add_argument("--remote-checkpoint", default=REMOTE_CHECKPOINT)
    parser.add_argument("--remote-python", default="/home/mqz/miniforge3/envs/openpi-dev/bin/python")
    parser.add_argument("--expected-step", type=int, default=19999)
    parser.add_argument("--expected-training-recipe")
    parser.add_argument("--expected-initializer", choices=tuple(SUPPORTED_INITIALIZERS), default="pi05_base")
    parser.add_argument("--expected-action-horizon", type=int, default=50)
    parser.add_argument("--destination", type=Path, default=LOCAL_CHECKPOINT)
    parser.add_argument("--bind-address", help="Optional source address for a direct SSH connection")
    args = parser.parse_args()
    if args.host.startswith("-") or any(c.isspace() for c in args.host):
        parser.error("Invalid SSH host")
    if args.expected_step < 0:
        parser.error("Expected checkpoint step must be nonnegative")
    if SUPPORTED_INITIALIZERS[args.expected_initializer] != args.expected_action_horizon:
        parser.error("Unsupported initializer/horizon pair; use pi05_base/50 or pi05_droid/15")
    destination = args.destination.expanduser().resolve()
    staging = destination.with_name(destination.name + ".download")
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]
    if args.bind_address:
        ssh += ["-b", args.bind_address]
    print(f"Source: {args.host}:{args.remote_checkpoint}", flush=True)
    print(f"Destination: {destination}", flush=True)
    print("Reading source checksums; only params, assets and commit metadata will transfer.", flush=True)
    remote_command = shlex.join([args.remote_python, "-u", "-", args.remote_checkpoint, str(args.expected_step),
                                 args.expected_initializer, str(args.expected_action_horizon)])
    response = subprocess.run(ssh + [args.host, remote_command], input=REMOTE_MANIFEST, text=True, stdout=subprocess.PIPE, check=True)
    manifest = json.loads(response.stdout)
    validate_manifest(manifest, expected_step=args.expected_step, expected_recipe=args.expected_training_recipe,
                      expected_initializer=args.expected_initializer, expected_action_horizon=args.expected_action_horizon)
    print(f"Verified source manifest: {len(manifest['files'])} files, {manifest['total_bytes'] / 2**30:.2f} GiB", flush=True)
    if destination.exists():
        verify(destination, manifest)
        print(f"Existing checkpoint verified: {destination}", flush=True)
        return
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "download_source_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    already_present = sum(min((staging / name).stat().st_size, entry["size"]) for name,entry in manifest["files"].items() if (staging / name).is_file())
    if shutil.disk_usage(staging).free < manifest["total_bytes"] - already_present + 2**30:
        raise SystemExit("Insufficient free space for the model transfer")
    with tempfile.NamedTemporaryFile(mode="w", prefix="cartesian-checkpoint-", suffix=".files", delete=False) as files:
        files.write("\n".join(manifest["files"]) + "\n")
        files_path = Path(files.name)
    try:
        command = ["rsync", "-a", "--partial", "--append-verify", "--info=progress2", "--protect-args",
                   "--files-from", str(files_path), "-e", shlex.join(ssh),
                   f"{args.host}:{args.remote_checkpoint.rstrip('/')}/", str(staging) + "/"]
        subprocess.run(command, check=True)
    finally:
        files_path.unlink(missing_ok=True)
    print("Checking all downloaded file SHA256 hashes...", flush=True)
    verify(staging, manifest)
    provenance = {"host": args.host, "source_checkpoint": manifest["checkpoint"],
                  "source_checkpoint_commit_timestamp_nsecs": manifest["checkpoint_commit_timestamp_nsecs"],
                  "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                  "all_inference_files_sha256_verified": True, "total_bytes": manifest["total_bytes"],
                  "checkpoint_step": args.expected_step,
                  "initialization_model": args.expected_initializer,
                  "action_horizon": args.expected_action_horizon,
                  "training_recipe": manifest["policy_metadata"].get("training_recipe"),
                  "optimizer_state_downloaded": False}
    (staging / "download_provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    staging.rename(destination)
    print(f"Ready: {destination}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print("Download did not finish. Restore server connectivity and rerun this command to resume.", flush=True)
        raise SystemExit(exc.returncode) from None
