from __future__ import annotations

from collections.abc import Callable
import json
import logging
from pathlib import Path
import socket
import threading
from typing import Any

from pipeline.production.ipc_contracts import (
    MAX_CONTROL_MESSAGE_BYTES,
    ControlRequest,
    ControlResponse,
)


logger = logging.getLogger(__name__)
RequestHandler = Callable[[ControlRequest], dict[str, Any] | None]


def _encode(payload: dict[str, Any]) -> bytes:
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    if len(encoded) > MAX_CONTROL_MESSAGE_BYTES:
        raise ValueError("Control message exceeds size limit")
    return encoded + b"\n"


def _receive(connection: socket.socket) -> dict[str, Any]:
    chunks = bytearray()
    while len(chunks) <= MAX_CONTROL_MESSAGE_BYTES:
        chunk = connection.recv(min(4096, MAX_CONTROL_MESSAGE_BYTES + 1 - len(chunks)))
        if not chunk:
            break
        chunks.extend(chunk)
        newline = chunks.find(b"\n")
        if newline >= 0:
            del chunks[newline:]
            break
    if not chunks:
        raise ValueError("Empty control message")
    if len(chunks) > MAX_CONTROL_MESSAGE_BYTES:
        raise ValueError("Control message exceeds size limit")
    payload = json.loads(chunks.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Control message must be an object")
    return payload


class ControlServer:
    """Small local command server; every connection carries one request."""

    def __init__(self, path: Path, handler: RequestHandler) -> None:
        self.path = Path(path)
        self.handler = handler
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._socket: socket.socket | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.unlink(missing_ok=True)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(self.path))
        server.listen(4)
        server.settimeout(0.5)
        self._socket = server
        self._thread = threading.Thread(
            target=self._serve,
            name="smartcampus-control",
            daemon=True,
        )
        self._thread.start()

    def _serve(self) -> None:
        assert self._socket is not None
        while not self._stop.is_set():
            try:
                connection, _address = self._socket.accept()
            except TimeoutError:
                continue
            except OSError:
                if self._stop.is_set():
                    return
                raise
            with connection:
                connection.settimeout(5.0)
                request_id = "invalid"
                try:
                    request = ControlRequest.from_payload(_receive(connection))
                    request_id = request.request_id
                    response = ControlResponse.success(request_id, self.handler(request))
                except Exception as exc:
                    logger.warning("Control request failed: %s", exc)
                    response = ControlResponse.failure(request_id, str(exc))
                try:
                    connection.sendall(_encode(response.payload()))
                except OSError:
                    logger.debug("Control client disconnected before receiving its response")

    def stop(self) -> None:
        self._stop.set()
        server = self._socket
        self._socket = None
        if server is not None:
            server.close()
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=2.0)
        self.path.unlink(missing_ok=True)

    def __enter__(self) -> "ControlServer":
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.stop()


def send_control_request(
    path: Path,
    request: ControlRequest,
    *,
    timeout: float = 5.0,
) -> ControlResponse:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        client.connect(str(path))
        client.sendall(_encode(request.payload()))
        response = ControlResponse.from_payload(_receive(client))
    if response.request_id != request.request_id:
        raise RuntimeError("Control response request_id does not match request")
    return response
