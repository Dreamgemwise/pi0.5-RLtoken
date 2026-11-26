"""Check the two physical V4L2 video sources before connecting a policy."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import struct


def camera_info(source: str) -> dict:
    path = Path(f"/dev/video{source}" if source.isdecimal() else source)
    if not path.exists():
        raise RuntimeError(f"Camera device does not exist: {path}")
    buffer = bytearray(104)  # Linux struct v4l2_capability.
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        try:
            fcntl.ioctl(descriptor, 0x80685600, buffer)  # VIDIOC_QUERYCAP
        finally:
            os.close(descriptor)
    except OSError as exc:
        raise RuntimeError(f"Cannot query V4L2 camera {path}: {exc}") from exc
    _, capabilities, device_caps = struct.unpack_from("=III", buffer, 80)
    effective_caps = device_caps if capabilities & 0x80000000 else capabilities
    return {
        "source": str(path),
        "device": str(path.resolve()),
        "card": bytes(buffer[16:48]).split(b"\0", 1)[0].decode(errors="replace"),
        "bus": bytes(buffer[48:80]).split(b"\0", 1)[0].decode(errors="replace"),
        "video_capture": bool(effective_caps & (0x1 | 0x1000)),
        "metadata_capture": bool(effective_caps & 0x800000),
    }


def camera_inventory() -> list[dict]:
    result = []
    for path in sorted(Path("/dev").glob("video*")):
        try:
            result.append(camera_info(str(path)))
        except RuntimeError as exc:
            result.append({"source": str(path), "error": str(exc)})
    return result


def validate_camera_pair(front: str, wrist: str) -> dict:
    try:
        pair = {"front": camera_info(front), "wrist": camera_info(wrist)}
        for role, info in pair.items():
            if not info["video_capture"]:
                raise RuntimeError(f"{role} source {info['source']} is not a video-capture node (metadata nodes cannot provide images)")
        if pair["front"]["device"] == pair["wrist"]["device"] or (
            pair["front"]["bus"] and pair["front"]["bus"] == pair["wrist"]["bus"]
        ):
            raise RuntimeError("Front and wrist sources belong to the same physical camera; two cameras are required")
        return pair
    except RuntimeError as exc:
        devices = json.dumps(camera_inventory(), ensure_ascii=False)
        raise RuntimeError(
            f"Camera preflight failed: {exc}\nAvailable devices: {devices}\n"
            "Reconnect the missing camera to USB 3 and set FRONT_CAMERA/WRIST_CAMERA to its video-capture node."
        ) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front-camera", default="/dev/video0")
    parser.add_argument("--wrist-camera", default="/dev/video2")
    parser.add_argument("--list", action="store_true", help="List video and metadata nodes without opening streams")
    args = parser.parse_args()
    if args.list:
        print(json.dumps(camera_inventory(), ensure_ascii=False, indent=2))
        return
    try:
        result = validate_camera_pair(args.front_camera, args.wrist_camera)
    except RuntimeError as exc:
        parser.exit(1, str(exc) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
