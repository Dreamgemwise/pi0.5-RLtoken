"""Small opt-in JSONL event writer for policy-server diagnostics."""

from __future__ import annotations

from contextlib import suppress
import datetime
import json
import logging
import math
import os
from pathlib import Path
import time

import numpy as np


def json_value(value):
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def observation_summary(obs: dict) -> dict:
    """Record numeric state and image layouts, never image buffers in JSON."""
    return {
        key: {"shape": list(value.shape), "dtype": str(value.dtype)}
        if isinstance(value, np.ndarray) and value.ndim >= 3
        else json_value(value)
        for key, value in obs.items()
    }


class DiagnosticLog:
    def __init__(self, path: str):
        file_path = Path(path).expanduser()
        file_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = file_path.open("a", encoding="utf-8", buffering=1)

    def event(self, event: str, **fields) -> None:
        if self._file is None:
            return
        record = {
            "schema_version": 1,
            "event": event,
            "unix_s": time.time(),
            "utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="milliseconds"),
            "monotonic_s": time.monotonic(),
            "pid": os.getpid(),
            **fields,
        }
        try:
            self._file.write(json.dumps(json_value(record), ensure_ascii=False, allow_nan=False) + "\n")
            self._file.flush()
        except OSError:
            logging.exception("Policy diagnostic log failed; disabling file logging")
            self.close()

    def close(self) -> None:
        if self._file is not None:
            with suppress(OSError):
                self._file.close()
            self._file = None
