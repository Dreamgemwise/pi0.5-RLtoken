import logging
import time
from typing import Dict, Optional, Tuple
from urllib.parse import urlsplit

import websockets.sync.client
from typing_extensions import override

from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy


class WebsocketClientPolicy(_base_policy.BasePolicy):
    """Implements the Policy interface by communicating with a server over websocket.

    See WebsocketPolicyServer for a corresponding server implementation.
    """

    def __init__(self, host: str = "0.0.0.0", port: Optional[int] = None, api_key: Optional[str] = None) -> None:
        if host.startswith("ws"):
            self._uri = host
        else:
            self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        # Endpoint diagnostics must not expose URI credentials or query tokens.
        parsed_uri = urlsplit(self._uri)
        self._log_endpoint = f"{parsed_uri.scheme}://{parsed_uri.netloc.rsplit('@', 1)[-1]}"
        self._packer = msgpack_numpy.Packer()
        self._api_key = api_key
        self._request_count = 0
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        logging.info("Waiting for server at %s...", self._log_endpoint)
        connect_start = time.monotonic()
        attempt = 0
        while True:
            attempt += 1
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                conn = websockets.sync.client.connect(
                    self._uri, compression=None, max_size=None, additional_headers=headers
                )
                metadata = msgpack_numpy.unpackb(conn.recv())
                logging.info(
                    "Policy connected: endpoint=%s attempts=%d wait=%.1fms metadata_keys=%s",
                    self._log_endpoint, attempt, (time.monotonic() - connect_start) * 1000,
                    sorted(metadata) if isinstance(metadata, dict) else type(metadata).__name__,
                )
                return conn, metadata
            except ConnectionRefusedError:
                logging.info("Still waiting for server: endpoint=%s attempt=%d elapsed=%.1fs",
                             self._log_endpoint, attempt, time.monotonic() - connect_start)
                time.sleep(5)

    @override
    def infer(self, obs: Dict) -> Dict:  # noqa: UP006
        self._request_count += 1
        request_id = self._request_count
        start = time.monotonic()
        stage = "pack"
        try:
            data = self._packer.pack(obs)
            packed_at = time.monotonic()
            stage = "send"
            logging.debug("Policy request %d send_start: endpoint=%s bytes=%d",
                          request_id, self._log_endpoint, len(data))
            self._ws.send(data)
            sent_at = time.monotonic()
            stage = "receive"
            response = self._ws.recv()
            received_at = time.monotonic()
            if isinstance(response, str):
                # we're expecting bytes; if the server sends a string, it's an error.
                raise RuntimeError(f"Error in inference server:\n{response}")
            stage = "unpack"
            result = msgpack_numpy.unpackb(response)
            logging.debug(
                "Policy request %d complete: pack=%.2fms send=%.2fms wait=%.2fms unpack=%.2fms response_bytes=%d",
                request_id, (packed_at - start) * 1000, (sent_at - packed_at) * 1000,
                (received_at - sent_at) * 1000, (time.monotonic() - received_at) * 1000, len(response),
            )
            return result
        except BaseException as exc:
            logging.error("Policy request %d interrupted/failed: endpoint=%s stage=%s elapsed=%.1fms type=%s",
                          request_id, self._log_endpoint, stage, (time.monotonic() - start) * 1000,
                          type(exc).__name__)
            raise

    @override
    def reset(self) -> None:
        pass
