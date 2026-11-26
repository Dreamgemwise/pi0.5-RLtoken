"""Copy Base40k assets into isolated bundles; no model or robot initialization."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

REPO = Path(__file__).resolve().parents[1]
CHECKPOINT = REPO / "checkpoints/pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k/insert_cartesian_flange_pi05_base_vision_full_action_full_language_lora_40k_v1/39999"
DATASET = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def copy_files(source: Path, target: Path) -> list[dict]:
    target.mkdir(parents=True, exist_ok=True)
    records = []
    for src in sorted(source.rglob("*")):
        if not src.is_file() or "__pycache__" in src.parts:
            continue
        dst = target / src.relative_to(source)
        dst.parent.mkdir(parents=True, exist_ok=True)
        wanted = digest(src)
        if not dst.is_file() or dst.stat().st_size != src.stat().st_size or digest(dst) != wanted:
            shutil.copy2(src, dst)
        if dst.is_symlink() or (src.stat().st_dev, src.stat().st_ino) == (dst.stat().st_dev, dst.stat().st_ino):
            raise RuntimeError(f"Asset must be an independent file, not a symlink/hardlink: {dst}")
        if digest(dst) != wanted:
            raise RuntimeError(f"Copy checksum mismatch: {dst}")
        records.append({"path": str(dst.relative_to(target)), "bytes": dst.stat().st_size, "sha256": wanted})
    return records


def prepare(bundle: Path):
    bundle = bundle.resolve()
    bundle.mkdir(parents=True, exist_ok=True)
    weights = copy_files(CHECKPOINT, bundle / "checkpoints/base40k/39999")
    for sub in ["meta", "kinematics", "data"]:
        copy_files(REPO / "datasets" / DATASET / sub, bundle / "datasets" / DATASET / sub)
    for name in ["conversion_report.json", "README_CARTESIAN.md"]:
        shutil.copy2(REPO / "datasets" / DATASET / name, bundle / "datasets" / DATASET / name)
    video_target = bundle / "datasets" / DATASET / "videos"
    if video_target.is_symlink():
        video_target.unlink()
    videos = copy_files(REPO / "datasets/shared_fr3_insert_123eps_videos", video_target)
    copy_files(REPO / "assets/pi05_fr3_insert_cartesian_flange", bundle / "assets/pi05_fr3_insert_cartesian_flange")
    copy_files(REPO / ".cache/openpi/big_vision", bundle / ".cache/openpi/big_vision")
    report = {"bundle": str(bundle), "source_checkpoint": str(CHECKPOINT),
              "model": "pi05_base initialized Cartesian H50 / 39999", "weights": weights,
              "videos": videos, "independent_files_verified": True,
              "robot_connected": False, "camera_connected": False}
    (bundle / "asset_manifest.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"bundle": str(bundle), "weight_files": len(weights),
                      "weight_bytes": sum(x["bytes"] for x in weights), "video_files": len(videos)}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    prepare(p.parse_args().bundle)
