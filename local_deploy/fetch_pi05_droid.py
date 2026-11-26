"""Download the official DROID-specialized pi05_droid with pinned generations/checksums.

Uses public GCS objects only. Downloads into a resumable staging directory and
publishes models/pi05_droid only after every object's size and CRC32C is verified,
plus MD5 where supplied (GCS composite objects do not have MD5 hashes).
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time

import google_crc32c
import requests

SOURCE_URI = "gs://openpi-assets/checkpoints/pi05_droid"
PREFIX = "checkpoints/pi05_droid/"
BUCKET = "openpi-assets"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "models/pi05_droid"


def list_objects() -> list[dict]:
    result = []
    page = None
    while True:
        params = {
            "prefix": PREFIX,
            "maxResults": 1000,
            "fields": "items(name,size,md5Hash,crc32c,generation),nextPageToken",
        }
        if page:
            params["pageToken"] = page
        response = requests.get(f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o", params=params, timeout=30)
        response.raise_for_status()
        body = response.json()
        result.extend(body.get("items", []))
        page = body.get("nextPageToken")
        if not page:
            break
    if not result or any(not item["name"].startswith(PREFIX) for item in result):
        raise ValueError("Unexpected official base listing")
    return sorted(result, key=lambda item: item["name"])


def digest_file(path: Path, name: str) -> str:
    digest = hashlib.new(name)
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def verify_object(path: Path, item: dict) -> None:
    if path.stat().st_size != int(item["size"]):
        raise ValueError(f"Object size mismatch: {path}")
    if "crc32c" not in item:
        raise ValueError(f"Official object lacks CRC32C: {item['name']}")
    crc = google_crc32c.Checksum()
    md5 = hashlib.md5() if "md5Hash" in item else None
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            crc.update(block)
            if md5 is not None:
                md5.update(block)
    if base64.b64encode(crc.digest()).decode() != item["crc32c"]:
        raise ValueError(f"Official CRC32C mismatch: {path}; partial ranges retained for inspection")
    if md5 is not None and base64.b64encode(md5.digest()).decode() != item["md5Hash"]:
        raise ValueError(f"Official MD5 mismatch: {path}; partial ranges retained for inspection")


def fetch(output: Path, workers: int, chunk_mib: int) -> dict:
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output exists; refusing to replace it: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f".{output.name}.download")
    staging.mkdir(exist_ok=True)
    objects = list_objects()
    manifest_path = staging / "base_remote_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != objects:
        raise ValueError("Official object generations changed; existing partial download requires review")
    manifest_path.write_text(json.dumps(objects, indent=2) + "\n")
    ranges = staging / ".ranges"
    ranges.mkdir(exist_ok=True)
    total_bytes = sum(int(item["size"]) for item in objects)
    jobs = []
    chunk_bytes = chunk_mib * 1024 * 1024
    resumed = 0
    paths = {}
    for item in objects:
        relative = Path(item["name"][len(PREFIX) :])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid official object path")
        path = staging / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        size = int(item["size"])
        paths[item["name"]] = path
        if not path.exists():
            with path.open("wb") as handle:
                handle.truncate(size)
        if path.stat().st_size != size:
            raise ValueError(f"Partial file has unexpected length: {path}")
        identifier = hashlib.sha256(item["name"].encode()).hexdigest()
        for start in range(0, size, chunk_bytes):
            end = min(start + chunk_bytes, size) - 1
            marker = ranges / f"{identifier}-{start}-{end}.done"
            if marker.is_file():
                resumed += end - start + 1
            else:
                jobs.append((item, path, start, end, marker))
    progress_lock = threading.Lock()
    downloaded = [resumed]
    sessions = threading.local()

    def transfer(job) -> None:
        item, path, start, end, marker = job
        if not hasattr(sessions, "http"):
            sessions.http = requests.Session()
        last_error = None
        for attempt in range(4):
            written = 0
            try:
                with sessions.http.get(
                    f"https://storage.googleapis.com/{BUCKET}/{item['name']}",
                    params={"generation": item["generation"]},
                    headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                    stream=True,
                    timeout=(20, 60),
                ) as response:
                    response.raise_for_status()
                    expected = f"bytes {start}-{end}/{item['size']}"
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError(
                            f"Incorrect range response: {response.status_code} {response.headers.get('Content-Range')}; expected {expected}"
                        )
                    descriptor = os.open(path, os.O_WRONLY)
                    try:
                        for block in response.iter_content(4 * 1024 * 1024):
                            if written + len(block) > end - start + 1:
                                raise ValueError("Response exceeds requested range")
                            view = memoryview(block)
                            while view:
                                count = os.pwrite(descriptor, view, start + written)
                                written += count
                                view = view[count:]
                    finally:
                        os.close(descriptor)
                if written != end - start + 1:
                    raise ValueError(f"Short range: {written}")
                marker.touch()
                with progress_lock:
                    downloaded[0] += written
                return
            except Exception as exc:
                last_error = exc
                if attempt < 3:
                    time.sleep(min(2**attempt, 4))
        raise RuntimeError(f"Failed object range {item['name']} {start}-{end}: {last_error}")

    print(
        f"Original pi05_droid: {len(objects)} objects, {total_bytes / 1e9:.3f} GB; resumed {resumed / 1e9:.3f} GB",
        flush=True,
    )
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = {executor.submit(transfer, job) for job in jobs}
        while pending:
            completed, pending = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
            for future in completed:
                future.result()
            with progress_lock:
                count = downloaded[0]
            print(
                f"Ranges downloaded: {count / 1e9:.3f}/{total_bytes / 1e9:.3f} GB ({100 * count / total_bytes:.1f}%), elapsed {time.monotonic() - started:.0f}s",
                flush=True,
            )
    for item in objects:
        path = paths[item["name"]]
        verify_object(path, item)
        print(f"Checksum verified: {item['name']}", flush=True)
    provenance = {
        "model_id": "pi05_droid",
        "source_uri": SOURCE_URI,
        "official_documentation": "https://github.com/Physical-Intelligence/openpi#base-models",
        "downloaded_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "object_count": len(objects),
        "total_bytes": total_bytes,
        "all_objects_checksum_verified": True,
        "crc32c_verified_objects": len(objects),
        "md5_verified_objects": sum("md5Hash" in item for item in objects),
        "pinned_object_generations": True,
        "params_metadata_sha256": digest_file(staging / "params/_METADATA", "sha256"),
    }
    (staging / "base_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    shutil.rmtree(ranges)
    os.rename(staging, output)
    print(json.dumps(provenance, indent=2), flush=True)
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-mib", type=int, default=128)
    args = parser.parse_args()
    if args.workers < 1 or args.chunk_mib < 1:
        parser.error("workers and chunk-mib must be positive")
    fetch(args.output, args.workers, args.chunk_mib)


if __name__ == "__main__":
    main()
