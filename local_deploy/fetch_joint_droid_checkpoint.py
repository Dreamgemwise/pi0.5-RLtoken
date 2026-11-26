"""Fetch the committed DROID joint-angle H15 40k policy with SHA256 checks.

Only inference params/assets and checkpoint commit metadata are copied. Partial
transfers remain in a staging directory and can be resumed. No robot IO.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import tempfile


REPO = Path(__file__).resolve().parent.parent
CONFIG = "pi05_fr3_insert_joint_position_droid_vision_full_action_full_language_lora_40k"
EXPERIMENT = "insert_joint_position_pi05_droid_vision_full_action_full_language_lora_40k_v1"
ASSET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_joint_position"
RECIPE = "joint_droid_vision_full_action_full_language_lora_40k"
REMOTE_CHECKPOINT = f"/home/handsome/mqz/pi05_joint_droid/checkpoints/{CONFIG}/{EXPERIMENT}/39999"
LOCAL_CHECKPOINT = REPO / "checkpoints" / CONFIG / EXPERIMENT / "39999"
ASSETS_ROOT = "assets/pi05_fr3_joint_droid_h15"
EXPECTED_POLICY = {
    "action_space": "joint_position", "initialization_model": "pi05_droid",
    "action_horizon": 15, "action_dim": 8, "wire_action_dim": 8, "model_action_dim": 32,
    "joint_action_units": "raw_hardware_radians",
    "joint7_input_offset_rad": 0.7853981852531433, "joint7_output_offset_rad": 0.0,
    "gripper_convention": "closed_fraction", "rtc_enabled": False,
    "policy_dt": 1 / 15, "action_dt": 1 / 15,
    "training_recipe": RECIPE, "training_image_encoder_full": True,
    "training_action_expert_full": True, "training_language_backbone_frozen": True,
    "image_lora_rank": 0, "language_lora_rank": 16, "optimizer_updates": 40000,
}
REQUIRED_FILES = {
    "params/manifest.ocdbt", "params/_METADATA", "_CHECKPOINT_METADATA",
    "assets/conversion_policy_metadata.json", f"assets/{ASSET_ID}/norm_stats.json",
}
REMOTE_MANIFEST = r'''
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, math, sys
p = Path(sys.argv[1]).resolve(strict=True)
expected = json.loads(sys.argv[2])
commit = json.loads((p / "_CHECKPOINT_METADATA").read_text())
stamp = commit.get("commit_timestamp_nsecs")
if p.name != "39999" or type(stamp) is not int or stamp <= 0:
    raise SystemExit("Expected committed final joint DROID checkpoint 39999")
policy = json.loads((p / "assets/conversion_policy_metadata.json").read_text())
for key, value in expected.items():
    actual = policy.get(key)
    valid = (type(actual) in (int, float) and math.isclose(actual, value, rel_tol=0, abs_tol=1e-8)) if type(value) is float else (type(actual) is type(value) and actual == value)
    if not valid:
        raise SystemExit("Unexpected joint DROID policy contract: " + key)
files = {}
for q in sorted(p.rglob("*")):
    name = q.relative_to(p).as_posix()
    if not (name.startswith("params/") or name.startswith("assets/") or name == "_CHECKPOINT_METADATA"):
        continue
    if q.is_symlink():
        raise SystemExit("Checkpoint symlink is not allowed: " + name)
    if not q.is_file():
        continue
    h = hashlib.sha256()
    with q.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    files[name] = {"size": q.stat().st_size, "sha256": h.hexdigest()}
print(json.dumps({"checkpoint": str(p), "checkpoint_commit_timestamp_nsecs": stamp,
                  "policy_metadata": policy, "files": files,
                  "total_bytes": sum(x["size"] for x in files.values()),
                  "created_at_utc": datetime.now(timezone.utc).isoformat()}))
'''


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def matches(actual, expected) -> bool:
    if type(expected) is float:
        return type(actual) in (int, float) and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-8)
    return type(actual) is type(expected) and actual == expected


def validate_policy_metadata(policy: dict) -> None:
    for key, value in EXPECTED_POLICY.items():
        if not matches(policy.get(key), value):
            raise ValueError(f"Unexpected joint DROID policy contract: {key}")


def valid_digest(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(x in "0123456789abcdef" for x in value)


def validate_manifest(manifest: dict) -> None:
    stamp = manifest.get("checkpoint_commit_timestamp_nsecs")
    if type(stamp) is not int or stamp <= 0 or PurePosixPath(manifest.get("checkpoint", "")).name != "39999":
        raise ValueError("Expected committed final checkpoint 39999")
    validate_policy_metadata(manifest.get("policy_metadata", {}))
    files = manifest.get("files")
    if not isinstance(files, dict) or not REQUIRED_FILES.issubset(files):
        raise ValueError("Missing required joint DROID inference files")
    for name, entry in files.items():
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or path.as_posix() != name or any(ord(c) < 32 for c in name) or not (
            name.startswith("params/") or name.startswith("assets/") or name == "_CHECKPOINT_METADATA"
        ):
            raise ValueError(f"Unexpected inference manifest path: {name}")
        if type(entry.get("size")) is not int or entry["size"] <= 0 or not valid_digest(entry.get("sha256")):
            raise ValueError(f"Invalid inference manifest entry: {name}")
    if type(manifest.get("total_bytes")) is not int or manifest["total_bytes"] != sum(x["size"] for x in files.values()):
        raise ValueError("Manifest total byte count differs from its files")


def validate_training_assets(repo: Path = REPO) -> Path:
    """Require the dedicated H15 statistics and the raw-joint source dataset."""
    stats = repo / ASSETS_ROOT / ASSET_ID / "norm_stats.json"
    provenance = json.loads(stats.with_name("norm_stats_provenance.json").read_text())
    expected = {
        "config_name": CONFIG, "action_space": "joint_position", "action_horizon": 15,
        "stat_dimensions": 8, "model_action_dimensions_after_padding": 32,
        "joint7_input_offset_rad": EXPECTED_POLICY["joint7_input_offset_rad"],
        "joint7_output_offset_rad": 0.0, "fps": 15.0, "episodes": 123,
        "state_vectors": 43210, "action_vectors_including_horizon_padding": 648150,
        "action_units": ["rad"] * 7 + ["closed_fraction"],
    }
    for key, value in expected.items():
        if not matches(provenance.get(key), value):
            raise ValueError(f"Joint H15 normalization provenance mismatch: {key}")
    dataset = repo / "datasets" / ASSET_ID
    for key, path in (("norm_stats_sha256", stats), ("source_info_sha256", dataset / "meta/info.json")):
        if not path.is_file() or sha256(path) != provenance.get(key):
            raise ValueError(f"Joint H15 normalization source checksum mismatch: {key}")
    values = json.loads(stats.read_text()).get("norm_stats", {})
    if set(values) != {"state", "actions"}:
        raise ValueError("Expected separate state/actions joint H15 normalization")
    for feature in values.values():
        for field in ("mean", "std", "q01", "q99"):
            v = feature.get(field)
            if not isinstance(v, list) or len(v) != 8 or not all(type(x) in (int, float) and math.isfinite(x) for x in v):
                raise ValueError(f"Invalid joint H15 normalization dimension or values: {field}")
    hashes = provenance.get("source_parquet_sha256", {})
    if not isinstance(hashes, dict) or len(hashes) != 123:
        raise ValueError("Expected 123 source parquet hashes")
    for name, digest in hashes.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or not name.startswith("data/") or not name.endswith(".parquet") or not valid_digest(digest):
            raise ValueError("Invalid source parquet provenance path or digest")
        p = dataset / name
        if not p.is_file() or not p.resolve().is_relative_to(dataset.resolve()) or sha256(p) != digest:
            raise ValueError(f"Joint H15 dataset differs from normalization source: {name}")
    # This provenance has no conversion_report_sha256. Verify its declared
    # semantics, while the actual parquet hashes above establish data identity.
    conversion = json.loads((dataset / "conversion_report.json").read_text())
    for key, value in {
        "action_space": "absolute_joint_position", "joint_coordinate_convention": "raw_hardware_joints_rad",
        "joint7_output_offset_rad": 0.0, "episodes": 123, "frames": 43210, "fps": 15.0,
        "all_action_rows_verified_against_next_recorded_state": True, "all_final_actions_verified_as_hold": True,
    }.items():
        if not matches(conversion.get(key), value):
            raise ValueError(f"Joint conversion semantics mismatch: {key}")
    return stats


def verify(root: Path, manifest: dict, *, repo: Path = REPO) -> None:
    validate_manifest(manifest)
    for name, entry in manifest["files"].items():
        p = root / name
        if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root.resolve()) or p.stat().st_size != entry["size"]:
            raise ValueError(f"Missing or incomplete downloaded inference file: {name}")
        if sha256(p) != entry["sha256"]:
            raise ValueError(f"SHA256 mismatch: {name}")
    policy = json.loads((root / "assets/conversion_policy_metadata.json").read_text())
    if policy != manifest["policy_metadata"]:
        raise ValueError("Downloaded policy metadata differs from source")
    commit = json.loads((root / "_CHECKPOINT_METADATA").read_text())
    if commit.get("commit_timestamp_nsecs") != manifest["checkpoint_commit_timestamp_nsecs"]:
        raise ValueError("Downloaded checkpoint commit differs from source")
    stats = validate_training_assets(repo)
    if (root / "assets" / ASSET_ID / "norm_stats.json").read_bytes() != stats.read_bytes():
        raise ValueError("Downloaded normalization differs from dedicated joint H15 assets")


def build_ssh(control_path: str | None = None, bind_address: str | None = None) -> list[str]:
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]
    if control_path:
        ssh += ["-S", control_path]
    if bind_address:
        ssh += ["-b", bind_address]
    return ssh


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="handsome@192.168.1.88")
    parser.add_argument("--remote-checkpoint", default=REMOTE_CHECKPOINT)
    parser.add_argument("--remote-python", default="/home/handsome/mqz/envs/pi05-fire/bin/python")
    parser.add_argument("--destination", type=Path, default=LOCAL_CHECKPOINT)
    parser.add_argument("--ssh-control-path", help="Existing SSH master socket; credentials are never stored")
    parser.add_argument("--bind-address")
    args = parser.parse_args()
    if args.host.startswith("-") or any(x.isspace() for x in args.host):
        parser.error("Invalid SSH host")
    validate_training_assets()
    destination = args.destination.expanduser().resolve()
    staging = destination.with_name(destination.name + ".download")
    ssh = build_ssh(args.ssh_control_path, args.bind_address)
    print(f"Source: {args.host}:{args.remote_checkpoint}", flush=True)
    print(f"Destination: {destination}", flush=True)
    print("Reading source SHA256 manifest; optimizer state is excluded.", flush=True)
    remote = shlex.join([args.remote_python, "-u", "-", args.remote_checkpoint, json.dumps(EXPECTED_POLICY)])
    response = subprocess.run(ssh + [args.host, remote], input=REMOTE_MANIFEST, text=True, stdout=subprocess.PIPE, check=True)
    manifest = json.loads(response.stdout)
    validate_manifest(manifest)
    print(f"Verified source manifest: {len(manifest['files'])} files, {manifest['total_bytes'] / 2**30:.2f} GiB", flush=True)
    if destination.exists():
        verify(destination, manifest)
        print(f"Existing checkpoint verified: {destination}", flush=True)
        return
    staging.mkdir(parents=True, exist_ok=True)
    source_manifest = staging / "download_source_manifest.json"
    if source_manifest.exists():
        old = json.loads(source_manifest.read_text())
        for key in ("checkpoint", "checkpoint_commit_timestamp_nsecs", "policy_metadata", "files", "total_bytes"):
            if old.get(key) != manifest[key]:
                raise ValueError("Existing partial download belongs to another source checkpoint")
    source_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    present = sum(min((staging / name).stat().st_size, v["size"]) for name, v in manifest["files"].items() if (staging / name).is_file())
    if shutil.disk_usage(staging).free < manifest["total_bytes"] - present + 2**30:
        raise SystemExit("Insufficient space for joint DROID checkpoint")
    with tempfile.NamedTemporaryFile(mode="w", prefix="joint-droid-checkpoint-", suffix=".files", delete=False) as f:
        f.write("\n".join(manifest["files"]) + "\n")
        file_list = Path(f.name)
    try:
        subprocess.run(["rsync", "-a", "--partial", "--append-verify", "--info=progress2", "--protect-args",
                        "--files-from", str(file_list), "-e", shlex.join(ssh),
                        f"{args.host}:{args.remote_checkpoint.rstrip('/')}/", str(staging) + "/"], check=True)
    finally:
        file_list.unlink(missing_ok=True)
    print("Checking every downloaded inference file SHA256...", flush=True)
    verify(staging, manifest)
    provenance = dict(host=args.host, source_checkpoint=manifest["checkpoint"],
                      source_checkpoint_commit_timestamp_nsecs=manifest["checkpoint_commit_timestamp_nsecs"],
                      downloaded_at_utc=datetime.now(timezone.utc).isoformat(),
                      all_inference_files_sha256_verified=True, total_bytes=manifest["total_bytes"],
                      checkpoint_step=39999, initialization_model="pi05_droid", action_horizon=15,
                      action_space="joint_position", training_recipe=RECIPE, optimizer_state_downloaded=False)
    (staging / "download_provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    staging.rename(destination)
    print(f"Ready: {destination}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print("Transfer incomplete. Rerun the same command to resume the staging download.", flush=True)
        raise SystemExit(error.returncode) from None
