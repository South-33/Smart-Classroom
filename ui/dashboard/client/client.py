from __future__ import annotations

from dataclasses import dataclass
import http.client
import json
import socket
import threading
import time
from typing import Any
from urllib.parse import quote, urlsplit

from pipeline.runtime.ipc_contracts import ControlRequest, ControlResponse
from ui.dashboard.server.protocol import (
    VIDEO_PACKET_FRAGMENT,
    VIDEO_PACKET_INIT,
    VIDEO_STREAM_HEADER,
    VIDEO_STREAM_MAGIC,
    VIDEO_STREAM_VERSION,
    read_exact,
)


DEFAULT_REMOTE_PORT = 8765


def normalize_remote_url(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError("remote address is required")
    if "://" not in text:
        text = f"http://{text}"
    parsed = urlsplit(text)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"invalid remote address: {value!r}")
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise ValueError("remote address must not contain a path, query, or fragment")
    port = parsed.port or DEFAULT_REMOTE_PORT
    host = parsed.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"{parsed.scheme}://{host}:{port}"


class RemoteClient:
    def __init__(self, base_url: str, *, token: str = "") -> None:
        self.base_url = normalize_remote_url(base_url)
        self.token = str(token or "")
        self._parsed = urlsplit(self.base_url)

    def video_reader(self, slot_id: str) -> "RemoteVideoStreamReader":
        return RemoteVideoStreamReader(self.base_url, slot_id, token=self.token)

    def get_status(self) -> dict[str, Any] | None:
        status, payload = self._json_request("GET", "/api/v1/status", timeout=3.0)
        if status == 503:
            return None
        if status != 200:
            raise RuntimeError(_error_message(payload, f"remote status failed ({status})"))
        return payload

    def send_control(self, action: str, params: dict[str, Any]) -> dict[str, Any]:
        request = ControlRequest.create(action, params)
        status, payload = self._json_request(
            "POST",
            "/api/v1/control",
            request.payload(),
            timeout=(
                65.0
                if action == "face_gallery.promote"
                else 40.0
                if action.startswith("identity.")
                else 10.0
            ),
        )
        if status != 200:
            raise RuntimeError(_error_message(payload, f"remote control failed ({status})"))
        response = ControlResponse.from_payload(payload)
        if response.request_id != request.request_id:
            raise RuntimeError("remote control response request_id does not match request")
        if not response.ok:
            raise RuntimeError(response.error or "remote control request failed")
        return response.result or {}

    def get_room_status(self) -> dict[str, Any]:
        status, payload = self._json_request("GET", "/api/v1/room", timeout=12.0)
        if status != 200:
            raise RuntimeError(_error_message(payload, f"room status failed ({status})"))
        return payload

    def get_recordings(self, day: str) -> dict[str, Any]:
        value = str(day).strip()
        status, payload = self._json_request(
            "GET",
            f"/api/v1/recordings?date={value}",
            timeout=5.0,
        )
        if status != 200:
            raise RuntimeError(_error_message(payload, f"recordings failed ({status})"))
        return payload

    def get_face_gallery_review(self) -> dict[str, Any]:
        status, payload = self._json_request(
            "GET",
            "/api/v1/face-gallery/review",
            timeout=8.0,
        )
        if status != 200:
            raise RuntimeError(
                _error_message(payload, f"face gallery review failed ({status})")
            )
        return payload

    def get_face_gallery_capture_image(self, capture_id: str) -> bytes:
        key = str(capture_id).strip()
        if not key:
            raise ValueError("capture_id is required")
        status, content_type, raw = self._raw_request(
            "GET",
            f"/api/v1/face-gallery/capture/{quote(key, safe='')}/image",
            timeout=8.0,
            accept="image/png",
        )
        if status != 200:
            payload = self._decode_json(raw)
            raise RuntimeError(
                _error_message(payload, f"candidate face image failed ({status})")
            )
        if content_type != "image/png":
            raise RuntimeError("candidate face endpoint returned a non-PNG payload")
        return raw

    def set_face_gallery_review_action(
        self,
        action: str,
        encounter_id: str,
        other_encounter_id: str | None = None,
        *,
        confirmed_encounter_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "action": str(action).strip(),
            "encounter_id": str(encounter_id).strip(),
        }
        if other_encounter_id is not None:
            payload["other_encounter_id"] = str(other_encounter_id).strip()
        if confirmed_encounter_ids is not None:
            payload["confirmed_encounter_ids"] = confirmed_encounter_ids
        status, response = self._json_request(
            "POST",
            "/api/v1/face-gallery/review/action",
            payload,
            # Promotion serializes candidate mutations for up to 60 seconds so
            # a review decision cannot change the profile being published.
            timeout=65.0,
        )
        if status != 200:
            raise RuntimeError(
                _error_message(response, f"face gallery review action failed ({status})")
            )
        return response

    def send_room_control(self, payload: dict[str, Any]) -> dict[str, Any]:
        status, response = self._json_request(
            "POST",
            "/api/v1/room/control",
            payload,
            timeout=15.0,
        )
        if status != 200:
            raise RuntimeError(_error_message(response, f"room control failed ({status})"))
        return response

    def set_room_automation(self, payload: dict[str, Any]) -> dict[str, Any]:
        status, response = self._json_request(
            "POST",
            "/api/v1/room/automation",
            payload,
            timeout=5.0,
        )
        if status != 200:
            raise RuntimeError(_error_message(response, f"automation update failed ({status})"))
        return response

    def set_door_access(self, payload: dict[str, Any]) -> dict[str, Any]:
        status, response = self._json_request(
            "POST",
            "/api/v1/room/door",
            payload,
            timeout=5.0,
        )
        if status != 200:
            raise RuntimeError(_error_message(response, f"door access update failed ({status})"))
        return response

    def service_action(self, action: str) -> dict[str, str]:
        status, payload = self._json_request(
            "POST",
            "/api/v1/service",
            {"action": action},
            timeout=25.0,
        )
        if status != 200:
            raise RuntimeError(_error_message(payload, f"remote service action failed ({status})"))
        return {str(key): str(value) for key, value in payload.items()}

    def _json_request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float,
    ) -> tuple[int, dict[str, Any]]:
        status, _content_type, raw = self._raw_request(
            method,
            path,
            payload,
            timeout=timeout,
        )
        return status, self._decode_json(raw)

    def _raw_request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float,
        accept: str = "application/json",
    ) -> tuple[int, str, bytes]:
        body = None
        headers = {"Accept": accept, "Connection": "close"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if payload is not None:
            body = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        connection = _connection(self._parsed, timeout=timeout)
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            status = response.status
            content_type = str(response.getheader("Content-Type") or "").split(";", 1)[0].strip().lower()
            raw = response.read()
        finally:
            connection.close()
        return status, content_type, raw

    @staticmethod
    def _decode_json(raw: bytes) -> dict[str, Any]:
        decoded: Any = {}
        if raw:
            try:
                decoded = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RuntimeError("remote endpoint returned invalid JSON") from exc
        if not isinstance(decoded, dict):
            raise RuntimeError("remote endpoint returned a non-object JSON payload")
        return decoded


@dataclass(frozen=True, slots=True)
class RemoteVideoFragment:
    slot_id: str
    sequence: int
    frame_index: int
    captured_at_ns: int
    source_age_ms: float
    frame_count: int
    payload_bytes: int
    received_at_ns: int


class RemoteVideoStreamReader:
    """Background metadata reader for the canonical camera video stream."""

    def __init__(self, base_url: str, slot_id: str, *, token: str = "") -> None:
        self.base_url = normalize_remote_url(base_url)
        self.slot_id = str(slot_id).upper()
        if self.slot_id not in {"A", "B"}:
            raise ValueError("video slot_id must be A or B")
        self.token = str(token or "")
        self._parsed = urlsplit(self.base_url)
        self._latest: RemoteVideoFragment | None = None
        self._lock = threading.Lock()
        self._connection_lock = threading.Lock()
        self._active_socket: socket.socket | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name=f"remote-video-{self.slot_id}",
            daemon=True,
        )
        self._thread.start()

    def read(
        self,
        *,
        retries: int = 2,
        after_sequence: int | None = None,
    ) -> RemoteVideoFragment | None:
        del retries
        with self._lock:
            item = self._latest
        if item is None or (after_sequence is not None and item.sequence == after_sequence):
            return None
        return item

    def close(self) -> None:
        self._stop.set()
        # Interrupt a blocking response.read() without closing http.client's
        # file objects from this thread. The worker remains the sole connection
        # owner and performs the actual close in its finally block.
        with self._connection_lock:
            active_socket = self._active_socket
        if active_socket is not None:
            try:
                active_socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self._thread.ident is not None:
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            connection = _connection(self._parsed, timeout=3.0)
            active_socket: socket.socket | None = None
            if self._stop.is_set():
                connection.close()
                return
            try:
                headers = {"Accept": "application/x-smartcampus-video"}
                if self.token:
                    headers["Authorization"] = f"Bearer {self.token}"
                connection.request(
                    "GET",
                    f"/api/v1/stream/{self.slot_id}",
                    headers=headers,
                )
                active_socket = connection.sock
                if active_socket is not None:
                    with self._connection_lock:
                        self._active_socket = active_socket
                response = connection.getresponse()
                if response.status != 200:
                    raise http.client.HTTPException(
                        f"video stream failed with status {response.status}"
                    )
                init_seen = False
                while not self._stop.is_set():
                    header = read_exact(response, VIDEO_STREAM_HEADER.size)
                    (
                        magic,
                        version,
                        packet_kind,
                        sequence,
                        frame_index,
                        captured_at_ns,
                        source_age_ns,
                        frame_count,
                        payload_length,
                    ) = VIDEO_STREAM_HEADER.unpack(header)
                    if magic != VIDEO_STREAM_MAGIC or version != VIDEO_STREAM_VERSION:
                        raise http.client.HTTPException("invalid video stream header")
                    if payload_length <= 0 or payload_length > 4 * 1024 * 1024:
                        raise http.client.HTTPException("invalid video packet size")
                    read_exact(response, payload_length)
                    if packet_kind == VIDEO_PACKET_INIT:
                        if sequence != 0 or frame_count != 0:
                            raise http.client.HTTPException("invalid video init packet")
                        init_seen = True
                        continue
                    if packet_kind != VIDEO_PACKET_FRAGMENT or not init_seen:
                        raise http.client.HTTPException("invalid video fragment packet")
                    if sequence <= 0 or captured_at_ns <= 0 or frame_count <= 0:
                        raise http.client.HTTPException("invalid video fragment metadata")
                    item = RemoteVideoFragment(
                        slot_id=self.slot_id,
                        sequence=sequence,
                        frame_index=frame_index,
                        captured_at_ns=captured_at_ns,
                        source_age_ms=source_age_ns / 1_000_000.0,
                        frame_count=frame_count,
                        payload_bytes=payload_length,
                        received_at_ns=time.monotonic_ns(),
                    )
                    with self._lock:
                        self._latest = item
            except (EOFError, OSError, TimeoutError, http.client.HTTPException):
                if not self._stop.is_set():
                    time.sleep(0.25)
            finally:
                with self._connection_lock:
                    if self._active_socket is active_socket:
                        self._active_socket = None
                connection.close()


def _connection(parsed: Any, *, timeout: float) -> http.client.HTTPConnection:
    cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    return cls(parsed.hostname, parsed.port, timeout=timeout)


def _error_message(payload: dict[str, Any], fallback: str) -> str:
    value = str(payload.get("error") or "").strip()
    return value or fallback


def main() -> None:
    """Exercise both ordinary camera video streams without decoding pixels."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Measure both remote camera streams while a Jetson soak checks device contention")
    parser.add_argument("--url", required=True)
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 < args.duration <= 600:
        parser.error("duration must be between 0 and 600 seconds")
    client = RemoteClient(args.url)
    readers = {slot: client.video_reader(slot) for slot in ("A", "B")}
    counts = {slot: 0 for slot in readers}
    sequences = {slot: None for slot in readers}
    started = time.monotonic()
    try:
        while time.monotonic() - started < args.duration:
            for slot, reader in readers.items():
                item = reader.read(after_sequence=sequences[slot])
                if item is not None:
                    sequences[slot] = item.sequence
                    counts[slot] += item.frame_count
            time.sleep(0.003)
        elapsed = time.monotonic() - started
    finally:
        for reader in readers.values():
            reader.close()
    result = {
        "duration_seconds": round(elapsed, 3),
        "received_frames": counts,
        "received_fps": {slot: round(count / elapsed, 3) for slot, count in counts.items()},
        "scope": "Normal remote client receiving both H.264 camera streams without decode or saved pixels. Pair with a Jetson soak for device CPU/thermal evidence.",
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    if not all(counts.values()):
        raise SystemExit("One or both remote camera streams produced no frames")


if __name__ == "__main__":
    main()
