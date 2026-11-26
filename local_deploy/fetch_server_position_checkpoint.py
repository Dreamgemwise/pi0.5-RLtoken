"""Download and verify the completed server position policy, without optimizer state."""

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
    "/data/mqz/pi05_fr3_position/checkpoints/pi05_fr3_insert_joint_position_server/"
    "insert_joint_position_pi05_base_server_20k_v1/19999"
)
LOCAL_CHECKPOINT = REPO / "checkpoints/pi05_fr3_insert_joint_position_server/insert_joint_position_pi05_base_server_20k_v1/19999"
ASSET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_joint_position"
REMOTE_MANIFEST = r'''
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, sys
p = Path(sys.argv[1]).resolve(strict=True)
metadata = json.loads((p / "_CHECKPOINT_METADATA").read_text())
if p.name != "19999" or not metadata.get("commit_timestamp_nsecs"):
    raise SystemExit("Expected the committed final server checkpoint 19999")
policy = json.loads((p / "assets/conversion_policy_metadata.json").read_text())
if (policy.get("action_space"), policy.get("initialization_model"), policy.get("action_dim"), policy.get("action_horizon")) != ("joint_position", "pi05_base", 8, 50):
    raise SystemExit("Unexpected model action space or initializer")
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
for required in ("params/manifest.ocdbt", "params/_METADATA", "assets/conversion_policy_metadata.json", "assets/fr3_insert_red_block_into_green_block_clean_123eps_joint_position/norm_stats.json"):
    if required not in files:
        raise SystemExit("Missing inference checkpoint file: " + required)
print(json.dumps({"checkpoint": str(p), "checkpoint_commit_timestamp_nsecs": metadata["commit_timestamp_nsecs"], "policy_metadata": policy, "files": files, "total_bytes": sum(f["size"] for f in files.values()), "created_at_utc": datetime.now(timezone.utc).isoformat()}))
'''


def validate_manifest(manifest: dict) -> None:
    if not manifest.get("checkpoint_commit_timestamp_nsecs") or not manifest.get("files"):
        raise ValueError("Incomplete remote checkpoint manifest")
    for name, entry in manifest["files"].items():
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or not (
            name.startswith("params/") or name.startswith("assets/") or name == "_CHECKPOINT_METADATA"
        ):
            raise ValueError(f"Unexpected manifest path: {name}")
        if entry["size"] < 0 or len(entry["sha256"]) != 64:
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
    local_stats = REPO / "assets/pi05_fr3_insert_joint_position" / ASSET_ID / "norm_stats.json"
    downloaded_stats = root / "assets" / ASSET_ID / "norm_stats.json"
    if local_stats.is_file() and local_stats.read_bytes() != downloaded_stats.read_bytes():
        raise ValueError("Checkpoint normalization differs from the local position training assets")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="mqz@10.10.30.206")
    parser.add_argument("--remote-checkpoint", default=REMOTE_CHECKPOINT)
    parser.add_argument("--remote-python", default="/home/mqz/miniforge3/envs/openpi-dev/bin/python")
    parser.add_argument("--destination", type=Path, default=LOCAL_CHECKPOINT)
    parser.add_argument("--bind-address", help="Optional source address for a direct SSH connection")
    args = parser.parse_args()
    if args.host.startswith("-") or any(c.isspace() for c in args.host):
        parser.error("Invalid SSH host")
    destination = args.destination.expanduser().resolve()
    staging = destination.with_name(destination.name + ".download")
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]
    if args.bind_address:
        ssh += ["-b", args.bind_address]
    print(f"Source: {args.host}:{args.remote_checkpoint}", flush=True)
    print(f"Destination: {destination}", flush=True)
    print("Reading source checksums; only params, assets and commit metadata will transfer.", flush=True)
    remote_command = shlex.join([args.remote_python, "-u", "-", args.remote_checkpoint])
    response = subprocess.run(ssh + [args.host, remote_command], input=REMOTE_MANIFEST, text=True, stdout=subprocess.PIPE, check=True)
    manifest = json.loads(response.stdout)
    validate_manifest(manifest)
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
    with tempfile.NamedTemporaryFile(mode="w", prefix="position-checkpoint-", suffix=".files", delete=False) as files:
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
