"""Exercise the camera cache with fake reads and a deterministic receive clock."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/fr3_realtime"))
import streams


def camera(monkeypatch):
    """Construct the real stream without opening a camera or starting a thread."""
    clock = {"now": 100.0}
    calls = []

    class Capture:
        def isOpened(self):
            return True

        def set(self, *args):
            return True

        def release(self):
            pass

    class Thread:
        def __init__(self, *, target, daemon):
            self.target = target

        def start(self):
            pass

        def join(self, *, timeout):
            pass

    def monotonic():
        calls.append(clock["now"])
        return clock["now"]

    capture = Capture()
    monkeypatch.setattr(streams, "_set_v4l2_format", lambda *args: None)
    monkeypatch.setattr(streams.cv2, "VideoCapture", lambda *args: capture)
    monkeypatch.setattr(streams.threading, "Thread", Thread)
    monkeypatch.setattr(streams.time, "monotonic", monotonic)
    monkeypatch.setattr(streams.time, "sleep", lambda *args: None)
    stream = streams.ZedStream("fake-camera", eye="LEFT", fourcc="")
    return stream, capture, clock, calls


def test_empty_camera_has_no_frame_or_receive_timestamp(monkeypatch):
    stream, _, _, calls = camera(monkeypatch)
    assert stream.latest() is None
    assert stream.latest_with_timestamp() == (None, None)
    assert calls == []
    stream.close()


def test_successful_read_records_monotonic_receive_time_and_returns_copies(monkeypatch):
    stream, capture, _, calls = camera(monkeypatch)
    raw = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)

    def read():
        # One deterministic read still runs the full real conversion/publish path.
        stream._stop.set()
        return True, raw

    capture.read = read
    stream._thr.target()
    frame, received = stream.latest_with_timestamp()
    expected = raw[:, 2:, ::-1].copy()
    np.testing.assert_array_equal(frame, expected)
    assert received == 100.0
    assert calls == [100.0]

    frame[:] = 0
    legacy = stream.latest()
    np.testing.assert_array_equal(legacy, expected)
    legacy[:] = 255
    fresh_copy, same_received = stream.latest_with_timestamp()
    np.testing.assert_array_equal(fresh_copy, expected)
    assert same_received == received
    stream.close()


@pytest.mark.parametrize("failure", ["read_false", "frame_none", "exception"])
def test_read_failure_keeps_original_frame_receive_time(monkeypatch, failure):
    stream, capture, clock, calls = camera(monkeypatch)
    raw = np.full((2, 4, 3), [10, 20, 30], dtype=np.uint8)
    read_count = 0

    def read():
        nonlocal read_count
        read_count += 1
        if read_count == 1:
            return True, raw
        # The camera now fails while the monotonic clock advances. A consumer
        # must see the old receive time so it can reject this cached image.
        clock["now"] = 105.0
        stream._stop.set()
        if failure == "exception":
            raise RuntimeError("camera disconnected")
        return (False, raw) if failure == "read_false" else (True, None)

    capture.read = read
    stream._thr.target()
    frame, received = stream.latest_with_timestamp()
    np.testing.assert_array_equal(frame, raw[:, 2:, ::-1])
    assert read_count == 2
    assert received == 100.0
    assert clock["now"] - received == 5.0
    assert calls == [100.0]
    stream.close()
