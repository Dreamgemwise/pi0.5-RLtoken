"""Verify this Base40k bundle; no fallback to any development checkout."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "seal_manifest.json"
CODE_DIRS = ["src", "packages/openpi-client/src", "examples/fr3_realtime", "examples/fr3_rlt_base40k",
             "examples/fr3_realtime_libfranka/src", "examples/fr3_realtime_libfranka/tests",
             "datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange",
             "datasets/fr3_insert_red_block_into_green_block_clean_123eps_joint_position",
             "examples/fr3_rlt_chunk",
             ".cache/openpi/big_vision", "scripts", "local_deploy", "assets"]
CONFIG_NAME = "pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def immutable_files():
    result = set()
    for sub in CODE_DIRS:
        for p in (ROOT / sub).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in [".pyc", ".log"]:
                result.add(p)
    for name in ["examples/fr3_realtime_libfranka/build-rlt-base40k/cartesian_rlt_robot_server",
                 "examples/fr3_realtime_libfranka/build-chunk-rlt-base40k/cartesian_chunk_rlt_robot_server",
                 "examples/fr3_realtime_libfranka/CMakeLists.txt",
                 "control_runtime/lib/libfranka.so.0.21.1",
                 "control_runtime/lib/x86_64-linux-gnu/libruckig.so",
                 "asset_manifest.json", "runtime_relocation.json"]:
        p = ROOT / name
        if not p.is_file():
            raise RuntimeError(f"Bundle is incomplete: {p}")
        result.add(p)
    return sorted(result)


def model_contract():
    checkpoint = ROOT / "checkpoints/base40k/39999"
    meta = json.loads((checkpoint / "assets/conversion_policy_metadata.json").read_text())
    for key, value in {"initialization_model": "pi05_base", "action_horizon": 50,
                       "action_space": "absolute_cartesian_pose", "optimizer_updates": 40000,
                       "rtc_enabled": False}.items():
        if meta.get(key) != value:
            raise RuntimeError(f"Base40k metadata mismatch: {key}")
    manifest = json.loads((ROOT / "asset_manifest.json").read_text())
    for item in manifest["weights"]:
        p = checkpoint / item["path"]
        if not p.is_file() or p.is_symlink() or p.stat().st_size != item["bytes"]:
            raise RuntimeError(f"Missing or cross-linked checkpoint asset: {p}")
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--seal", action="store_true")
    group.add_argument("--verify", action="store_true")
    p.add_argument("--verify-weights", action="store_true")
    a = p.parse_args()
    if not Path(sys.executable).resolve().is_relative_to(ROOT / "runtime"):
        raise RuntimeError("Base40k RL must use its own runtime/bin/python")
    model_contract()
    for candidate in [ROOT / "runtime/lib/python3.11/site-packages/_editable_impl_openpi.pth",
                      ROOT / "runtime/lib/python3.11/site-packages/_editable_impl_openpi_client.pth"]:
        if candidate.exists():
            raise RuntimeError(f"Inherited development import fallback: {candidate}")
    if a.seal:
        records = {str(f.relative_to(ROOT)): digest(f) for f in immutable_files()}
        MANIFEST.write_text(json.dumps({"bundle": "base40k_rlt", "config": CONFIG_NAME,
            "policy_port": 8024, "state_port": 5575, "action_port": 5576,
            "wire_protocol": "fr3_base40k_rlt_v1",
            "chunk_wire_protocol": "fr3_base40k_chunk_rlt_v2",
            "chunk_controller_binary": "examples/fr3_realtime_libfranka/build-chunk-rlt-base40k/cartesian_chunk_rlt_robot_server",
            "files_sha256": records}, indent=2))
    else:
        seal = json.loads(MANIFEST.read_text())
        actual = {str(f.relative_to(ROOT)) for f in immutable_files()}
        if actual != set(seal["files_sha256"]):
            raise RuntimeError("Sealed deployment file set changed; explicit review and reseal required")
        for relative, wanted in seal["files_sha256"].items():
            file = ROOT / relative
            if file.is_symlink() or digest(file) != wanted:
                raise RuntimeError(f"Sealed runtime source changed: {file}")
        if a.verify_weights:
            assets = json.loads((ROOT / "asset_manifest.json").read_text())
            for record in assets["weights"]:
                file = ROOT / "checkpoints/base40k/39999" / record["path"]
                if digest(file) != record["sha256"]:
                    raise RuntimeError(f"Checkpoint checksum mismatch: {file}")
    print(json.dumps({"bundle": str(ROOT), "mode": "seal" if a.seal else "verify",
                      "config": CONFIG_NAME, "robot_connected": False}))


if __name__ == "__main__":
    main()
