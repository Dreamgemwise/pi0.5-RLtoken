import asyncio
import json

import numpy as np
from openpi_client import msgpack_numpy
import pytest
from websockets.exceptions import ConnectionClosedOK

from openpi.serving.diagnostic_log import DiagnosticLog
from openpi.serving.websocket_policy_server import WebsocketPolicyServer


class FakePolicy:
    def __init__(self, *, fail=False):
        self.fail = fail

    def infer(self, _observation):
        if self.fail:
            raise ValueError("diagnostic test inference failure")
        return {"actions": np.arange(128, dtype=np.float32).reshape(16, 8)}


class FakeWebsocket:
    remote_address = ("test", 1234)

    def __init__(self):
        self.sent = []
        self.closed = False
        self.received = False

    async def send(self, value):
        self.sent.append(value)

    async def recv(self):
        if self.received:
            raise ConnectionClosedOK(None, None)
        self.received = True
        return msgpack_numpy.packb(
            {
                "observation/joint_position": np.zeros(7, dtype=np.float32),
                "observation/exterior_image_1_left": np.zeros((224, 224, 3), dtype=np.uint8),
                "prompt": "insert",
            }
        )

    async def close(self, **_kwargs):
        self.closed = True


def test_policy_logging_retains_full_actions_and_omits_image_buffers(tmp_path):
    path = tmp_path / "policy.jsonl"
    diagnostics = DiagnosticLog(str(path))
    websocket = FakeWebsocket()
    asyncio.run(WebsocketPolicyServer(FakePolicy(), diagnostics=diagnostics)._handler(websocket))  # noqa: SLF001
    diagnostics.close()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [record["event"] for record in records] == [
        "connection_open",
        "infer_begin",
        "infer_complete",
        "response_sent",
        "connection_closed",
    ]
    assert records[1]["observation"]["observation/exterior_image_1_left"] == {
        "shape": [224, 224, 3],
        "dtype": "uint8",
    }
    expected = np.arange(128, dtype=np.float32).reshape(16, 8)
    np.testing.assert_array_equal(records[2]["output"]["actions"], expected)
    np.testing.assert_array_equal(msgpack_numpy.unpackb(websocket.sent[1])["actions"], expected)
    assert all("unix_s" in record and "monotonic_s" in record for record in records)


def test_inference_error_is_logged_before_preserving_error_response(tmp_path):
    path = tmp_path / "policy.jsonl"
    diagnostics = DiagnosticLog(str(path))
    websocket = FakeWebsocket()
    with pytest.raises(ValueError, match="test inference failure"):
        asyncio.run(WebsocketPolicyServer(FakePolicy(fail=True), diagnostics=diagnostics)._handler(websocket))  # noqa: SLF001
    diagnostics.close()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert records[-1]["event"] == "request_error"
    assert "test inference failure" in records[-1]["traceback"]
    assert "ValueError" in websocket.sent[-1]
    assert websocket.closed


def test_nonfinite_actions_remain_valid_json(tmp_path):
    path = tmp_path / "nonfinite.jsonl"
    diagnostics = DiagnosticLog(str(path))
    diagnostics.event("values", actions=np.array([np.nan, np.inf, -np.inf]))
    diagnostics.close()
    assert json.loads(path.read_text())["actions"] == ["nan", "inf", "-inf"]
