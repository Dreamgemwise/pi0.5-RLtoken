"""Optional FR3 request journal; this module never sends commands to hardware."""

from __future__ import annotations

from datetime import UTC
from datetime import datetime
import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


class DiagnosticLog:
    """Flush each event so a blocked policy request/send remains diagnosable.

    Logging is opt-in. Disk errors during a running experiment disable this
    journal with a warning rather than changing which robot actions are sent.
    Image timestamps are save times, not camera exposure timestamps.
    """

    def __init__(self, path: str | None, image_every: int = 0) -> None:
        self.path = Path(path).expanduser().resolve() if path else None
        self.image_every = image_every
        self._file = None
        self._start_monotonic = time.monotonic()
        self._session_id = f"{os.getpid()}_{time.time_ns()}"
        self._image_dir = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("a", encoding="utf-8", buffering=1)
            if image_every > 0:
                self._image_dir = self.path.parent / f"{self.path.stem}_images"
                self._image_dir.mkdir(parents=True, exist_ok=True)

    @property
    def enabled(self) -> bool:
        return self._file is not None

    def emit(self, event: str, **fields: Any) -> None:
        if self._file is None:
            return
        unix_s = time.time()
        monotonic_s = time.monotonic()
        record = {
            "schema_version": 1,
            "event": event,
            "unix_s": unix_s,
            "utc": datetime.fromtimestamp(unix_s, UTC).isoformat(timespec="milliseconds"),
            "monotonic_s": monotonic_s,
            "elapsed_s": monotonic_s - self._start_monotonic,
            "pid": os.getpid(),
            "session_id": self._session_id,
            **fields,
        }
        try:
            self._file.write(json.dumps(_json_value(record), ensure_ascii=False, allow_nan=False) + "\n")
            self._file.flush()
        except Exception as exc:
            logging.warning("diagnostic journal disabled after write failure (%s): %s", self.path, exc)
            self.close()

    def save_inputs(self, request_id: int, element: dict) -> dict[str, str]:
        """Save a sampled pair of actual preprocessed model inputs, without mutation."""
        if not self.enabled or self._image_dir is None or (request_id - 1) % self.image_every:
            return {}
        files = {}
        for name, key in (
            ("front", "observation/exterior_image_1_left"),
            ("wrist", "observation/wrist_image_left"),
        ):
            path = self._image_dir / f"{self._session_id}_{request_id:08d}_{name}.jpg"
            try:
                image_bgr = cv2.cvtColor(element[key], cv2.COLOR_RGB2BGR)
                if not cv2.imwrite(str(path), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError("cv2.imwrite returned false")
                files[name] = str(path.relative_to(self.path.parent))
            except Exception as exc:
                logging.warning("diagnostic image save failed (%s): %s", path, exc)
                self.emit("image_save_error", request_id=request_id, image=str(path), error=str(exc))
        return files

    def close(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            except OSError as exc:
                logging.warning("closing diagnostic journal failed: %s", exc)
            finally:
                self._file = None
