from __future__ import annotations

import argparse
from dataclasses import dataclass
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import cv2

from .ipc_contracts import MAX_CONTROL_MESSAGE_BYTES, ControlRequest, ControlResponse
from .attendance import default_attendance_path, read_attendance_events
from .attendance_calendar import AttendanceCalendar
from .control_ipc import send_control_request
from .runtime_metrics import MetricSet, RollingRate
from .recorder_status import read_recorder_status
from .recording_browser import RecordingLibrary
from .remote_protocol import STREAM_HEADER, STREAM_MAGIC, STREAM_VERSION
from .remote_resources import HostResourceSampler
from .preview_ipc import PreviewStreamReader, default_ipc_dir, read_status

from jetson.services.room_control import RoomController
from jetson.services.room_automation import RoomAutomation
from jetson.services.door_access import DoorAccess, LogicalDoorActuator


DEFAULT_PORT = 8765
DEFAULT_PREVIEW_FPS = 30.0
DEFAULT_JPEG_QUALITY = 72
DEFAULT_PREVIEW_MAX_AGE_SECONDS = 1.0
ENGINE_SERVICE = "smartcampus-engine.service"
AUTO_ROOM_CONTROLLER = object()


@dataclass(frozen=True, slots=True)
class EncodedPreview:
    slot_id: str
    generation_key: str
    sequence: int
    frame_index: int
    captured_at_ns: int
    published_at_ns: int
    jpeg: bytes


class RemotePreviewEncoder:
    """Encode the existing bounded IPC previews once for all remote viewers."""

    def __init__(
        self,
        *,
        ipc_dir: Path,
        slot_ids: tuple[str, ...] = ("A", "B"),
        fps: float = DEFAULT_PREVIEW_FPS,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    ) -> None:
        self.ipc_dir = Path(ipc_dir)
        self.slot_ids = tuple(str(slot).upper() for slot in slot_ids)
        self.fps = max(1.0, min(30.0, float(fps)))
        self.jpeg_quality = max(35, min(90, int(jpeg_quality)))
        self.readers = {
            slot_id: PreviewStreamReader(slot_id, ipc_dir=self.ipc_dir)
            for slot_id in self.slot_ids
        }
        self._last_sequences: dict[str, int | None] = {slot_id: None for slot_id in self.slot_ids}
        self._last_published_ns: dict[str, int | None] = {slot_id: None for slot_id in self.slot_ids}
        self._stream_generations: dict[str, int] = {slot_id: 0 for slot_id in self.slot_ids}
        self._instance_id = uuid4().hex
        self._latest: dict[str, EncodedPreview] = {}
        self._metrics = MetricSet(
            tuple(
                name
                for slot_id in self.slot_ids
                for name in (f"encode_{slot_id}_ms", f"jpeg_{slot_id}_kib")
            )
        )
        self._output_rates = {slot_id: RollingRate() for slot_id in self.slot_ids}
        self._condition = threading.Condition()
        self._demand_until = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="remote-preview-encoder",
            daemon=True,
        )

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread.ident is not None:
            self._thread.join(timeout=2.0)
        for reader in self.readers.values():
            reader.close()

    def snapshot(
        self,
        slot_id: str,
        *,
        after_sequence: int | None = None,
        after_generation: str | None = None,
        wait_seconds: float = 0.0,
        max_age_seconds: float = DEFAULT_PREVIEW_MAX_AGE_SECONDS,
    ) -> EncodedPreview | None:
        slot = str(slot_id).upper()
        deadline = time.monotonic() + max(0.0, min(2.0, float(wait_seconds)))
        max_age_ns = int(max(0.0, float(max_age_seconds)) * 1_000_000_000)
        with self._condition:
            # Do not spend CPU JPEG-encoding when nobody is watching. A
            # request keeps the encoder warm briefly so normal long-polling
            # remains smooth without an always-on background encode tax.
            self._demand_until = max(self._demand_until, time.monotonic() + 2.0)
            self._condition.notify_all()
            while not self._stop.is_set():
                item = self._latest.get(slot)
                if item is not None:
                    source_age_ns = max(0, time.monotonic_ns() - item.captured_at_ns)
                    fresh = max_age_ns > 0 and source_age_ns <= max_age_ns
                    changed = (
                        after_sequence is None
                        or item.sequence != after_sequence
                        or (
                            after_generation is not None
                            and item.generation_key != after_generation
                        )
                    )
                    if fresh and changed:
                        return item
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._condition.wait(timeout=remaining)
        return None

    def metrics_snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._condition:
            active = now < self._demand_until
        return {
            "target_fps": self.fps,
            "jpeg_quality": self.jpeg_quality,
            "active": active,
            "metrics": self._metrics.snapshot(now=now),
            "output_fps": {
                slot_id: rate.snapshot(now=now)
                for slot_id, rate in self._output_rates.items()
            },
        }

    def _run(self) -> None:
        interval = 1.0 / self.fps
        # Poll somewhat faster than the target cadence so a 30 Hz encoder does
        # not phase-lock against a 30 Hz camera and repeatedly sample just
        # before one slot publishes its next frame. Reads that see the same
        # sequence stop at the IPC header and do not copy the image payload.
        poll_seconds = min(0.005, interval / 4.0)
        next_encode = {slot_id: time.monotonic() for slot_id in self.slot_ids}
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        while not self._stop.is_set():
            with self._condition:
                if time.monotonic() >= self._demand_until:
                    self._condition.wait(timeout=0.5)
                    now = time.monotonic()
                    next_encode = {slot_id: now for slot_id in self.slot_ids}
                    continue
            now = time.monotonic()
            encoded_any = False
            for slot_id, reader in self.readers.items():
                if now < next_encode[slot_id]:
                    continue
                previous_sequence = self._last_sequences[slot_id]
                previous_published_ns = self._last_published_ns[slot_id]
                frame = reader.read(
                    after_sequence=previous_sequence,
                    after_published_at_ns=previous_published_ns,
                )
                if frame is None:
                    continue
                scheduled_at = next_encode[slot_id]
                if previous_sequence is not None and frame.sequence <= previous_sequence:
                    self._stream_generations[slot_id] += 1
                self._last_sequences[slot_id] = frame.sequence
                self._last_published_ns[slot_id] = frame.published_at_ns
                encode_started = time.perf_counter()
                ok, encoded = cv2.imencode(".jpg", frame.frame, encode_params)
                encode_ms = (time.perf_counter() - encode_started) * 1000.0
                if not ok:
                    continue
                encoded_any = True
                self._metrics.add(f"encode_{slot_id}_ms", encode_ms)
                self._metrics.add(f"jpeg_{slot_id}_kib", encoded.nbytes / 1024.0)
                self._output_rates[slot_id].mark()
                next_encode[slot_id] = max(
                    scheduled_at + interval,
                    time.monotonic(),
                )
                item = EncodedPreview(
                    slot_id=slot_id,
                    generation_key=(
                        f"{self._instance_id}{self._stream_generations[slot_id]:016x}"
                    ),
                    sequence=frame.sequence,
                    frame_index=frame.frame_index,
                    captured_at_ns=frame.captured_at_ns,
                    published_at_ns=frame.published_at_ns,
                    jpeg=encoded.tobytes(),
                )
                with self._condition:
                    self._latest[slot_id] = item
                    self._condition.notify_all()
            # Even when one slot encoded, the other camera may publish a few
            # milliseconds later. A short bounded poll avoids phase aliasing
            # without busy-spinning or adding meaningful idle CPU cost.
            self._stop.wait(poll_seconds if not encoded_any else min(0.002, poll_seconds))


class RemoteServer:
    def __init__(
        self,
        *,
        host: str,
        port: int,
        ipc_dir: Path,
        preview_fps: float = DEFAULT_PREVIEW_FPS,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        token: str = "",
        recorder_status_path: Path | None = None,
        attendance_path: Path | None = None,
        tuya_env_file: Path | None = None,
        room_automation_path: Path | None = None,
        door_access_path: Path | None = None,
        door_actuator: Any | None = None,
        room_controller: Any = AUTO_ROOM_CONTROLLER,
        recordings_root: Path | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.ipc_dir = Path(ipc_dir)
        self.control_path = self.ipc_dir / "control.sock"
        self.token = str(token or "")
        self.recorder_status_path = recorder_status_path
        self.attendance_path = (
            default_attendance_path() if attendance_path is None else Path(attendance_path)
        )
        self.room_error = ""
        if room_controller is AUTO_ROOM_CONTROLLER:
            try:
                self.room_controller = RoomController.from_env(
                    tuya_env_file or Path("~/.config/smartcampus/tuya.env")
                )
            except Exception as exc:
                self.room_controller = None
                self.room_error = str(exc)
        else:
            self.room_controller = room_controller
        self.room_automation = (
            None
            if self.room_controller is None
            else RoomAutomation(
                self.room_controller,
                status_reader=lambda: read_status(
                    ipc_dir=self.ipc_dir,
                    max_age_seconds=3.0,
                ),
                config_path=(
                    room_automation_path
                    or Path("~/.config/smartcampus/room-automation.json")
                ),
            )
        )
        self.door_access = DoorAccess(
            door_actuator if door_actuator is not None else LogicalDoorActuator(),
            status_reader=lambda: read_status(
                ipc_dir=self.ipc_dir,
                max_age_seconds=3.0,
            ),
            config_path=(
                door_access_path
                or Path("~/.config/smartcampus/door-access.json")
            ),
        )
        self.previews = RemotePreviewEncoder(
            ipc_dir=self.ipc_dir,
            fps=preview_fps,
            jpeg_quality=jpeg_quality,
        )
        self.recordings = RecordingLibrary(
            root=recordings_root,
            recorder_status_path=self.recorder_status_path,
        )
        self.resources = HostResourceSampler()
        self.attendance_calendar = AttendanceCalendar(self.recordings, self.attendance_path)
        self.httpd = ThreadingHTTPServer((self.host, self.port), self._handler_type())
        self.httpd.daemon_threads = True

    def _handler_type(self) -> type[BaseHTTPRequestHandler]:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _authorized(self) -> bool:
                if not owner.token:
                    return True
                supplied = self.headers.get("Authorization", "")
                expected = f"Bearer {owner.token}"
                return hmac.compare_digest(supplied, expected)

            def _require_authorized(self) -> bool:
                if self._authorized():
                    return True
                self._send_json(401, {"error": "unauthorized"})
                return False

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict[str, Any]:
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError as exc:
                    raise ValueError("invalid Content-Length") from exc
                if length <= 0 or length > MAX_CONTROL_MESSAGE_BYTES:
                    raise ValueError("request body size is invalid")
                body = self.rfile.read(length)
                payload = json.loads(body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("request body must be an object")
                return payload

            def do_GET(self) -> None:  # noqa: N802
                if not self._require_authorized():
                    return
                parsed = urlsplit(self.path)
                if parsed.path == "/api/v1/status":
                    status = read_status(ipc_dir=owner.ipc_dir, max_age_seconds=3.0)
                    if status is None:
                        self._send_json(503, {"error": "engine status unavailable or stale"})
                    else:
                        # Desktop-only host telemetry is sampled in this
                        # low-priority bridge, never in the inference engine.
                        status = dict(status)
                        status["host_resources"] = owner.resources.snapshot()
                        status["remote_transport"] = owner.previews.metrics_snapshot()
                        recorder = read_recorder_status(
                            path=owner.recorder_status_path,
                            max_age_seconds=5.0,
                        )
                        if recorder is not None:
                            status["recorder"] = recorder
                        self._send_json(200, status)
                    return
                if parsed.path == "/api/v1/room":
                    if owner.room_controller is None:
                        room = {
                            "available": False,
                            "error": owner.room_error or "room control is not configured",
                            "ac": {},
                            "lights": {},
                            "lights_online": False,
                        }
                    else:
                        try:
                            room = owner.room_controller.status()
                        except Exception as exc:
                            room = {
                                "available": False,
                                "error": str(exc),
                                "ac": {},
                                "lights": {},
                                "lights_online": False,
                            }
                    room["automation"] = (
                        None
                        if owner.room_automation is None
                        else owner.room_automation.snapshot()
                    )
                    room["door"] = owner.door_access.snapshot()
                    self._send_json(200, room)
                    return
                if parsed.path == "/api/v1/attendance/calendar":
                    query = parse_qs(parsed.query)
                    try:
                        self._send_json(200, owner.attendance_calendar.month(str(query.get("month", [time.strftime("%Y-%m")])[0])))
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                    return
                if parsed.path == "/api/v1/attendance":
                    query = parse_qs(parsed.query)
                    raw_since = str(query.get("since", [""])[0]).strip()
                    raw_start = str(query.get("start", [""])[0]).strip()
                    raw_end = str(query.get("end", [""])[0]).strip()
                    try:
                        since_epoch = float(raw_since) if raw_since else None
                        start_epoch = float(raw_start) if raw_start else None
                        end_epoch = float(raw_end) if raw_end else None
                    except ValueError:
                        self._send_json(400, {"error": "attendance time bounds must be epoch seconds"})
                        return
                    if (
                        start_epoch is not None
                        and end_epoch is not None
                        and end_epoch <= start_epoch
                    ):
                        self._send_json(400, {"error": "attendance end must be after start"})
                        return
                    self._send_json(
                        200,
                        read_attendance_events(
                            path=owner.attendance_path,
                            since_epoch=since_epoch,
                            start_epoch=start_epoch,
                            end_epoch=end_epoch,
                            limit=20_000 if start_epoch is not None or end_epoch is not None else 5000,
                        ),
                    )
                    return
                if parsed.path == "/api/v1/attendance/evidence":
                    query = parse_qs(parsed.query)
                    day = str(query.get("date", [time.strftime("%Y-%m-%d")])[0])
                    try:
                        self._send_json(200, owner.recordings.attendance_evidence(day))
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                    return
                if parsed.path == "/api/v1/recordings/overview":
                    query = parse_qs(parsed.query)
                    year = str(query.get("year", [time.strftime("%Y")])[0])
                    month = str(query.get("month", [""])[0]).strip() or None
                    try:
                        self._send_json(200, owner.recordings.recording_year_overview(year, month=month))
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                    return
                if parsed.path == "/api/v1/recordings":
                    query = parse_qs(parsed.query)
                    day = str(query.get("date", [time.strftime("%Y-%m-%d")])[0])
                    requested_revision = str(query.get("revision", [""])[0]).strip()
                    try:
                        payload = owner.recordings.list_day(
                            day,
                            include_days=str(query.get("include_days", ["true"])[0]).lower() != "false",
                        )
                        if requested_revision and requested_revision == str(payload.get("revision") or ""):
                            payload = {
                                "available": True,
                                "date": payload.get("date"),
                                "revision": payload.get("revision"),
                                "unchanged": True,
                                "recorder": payload.get("recorder"),
                            }
                        self._send_json(200, payload)
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                    return
                if parsed.path.startswith("/api/v1/recordings/"):
                    parts = parsed.path.strip("/").split("/")
                    if len(parts) == 5 and parts[:3] == ["api", "v1", "recordings"] and parts[4] == "focus":
                        query = parse_qs(parsed.query)
                        event_id = str(query.get("event_id", [""])[0]).strip() or None
                        try:
                            self._send_json(
                                200,
                                owner.recordings.focus(parts[3], event_id=event_id),
                            )
                        except ValueError as exc:
                            self._send_json(400, {"error": str(exc)})
                        except FileNotFoundError as exc:
                            self._send_json(404, {"error": str(exc)})
                        return
                    if len(parts) == 6 and parts[:3] == ["api", "v1", "recordings"] and parts[4] == "frame":
                        session_id = parts[3]
                        slot_id = parts[5]
                        query = parse_qs(parsed.query)
                        try:
                            at_seconds = float(query.get("at", ["0"])[0])
                        except ValueError:
                            self._send_json(400, {"error": "recording time must be numeric"})
                            return
                        def query_flag(name: str) -> bool:
                            return str(query.get(name, ["0"])[0]).strip().casefold() in {
                                "1",
                                "true",
                                "yes",
                                "on",
                            }
                        try:
                            item = owner.recordings.frame(
                                session_id,
                                slot_id,
                                at_seconds=at_seconds,
                                show_boxes=query_flag("boxes"),
                                show_pose=query_flag("pose"),
                                show_labels=query_flag("labels"),
                            )
                        except ValueError as exc:
                            self._send_json(400, {"error": str(exc)})
                            return
                        except FileNotFoundError as exc:
                            self._send_json(404, {"error": str(exc)})
                            return
                        except RuntimeError as exc:
                            self._send_json(422, {"error": str(exc)})
                            return
                        self.send_response(200)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Length", str(len(item.jpeg)))
                        self.send_header("X-SmartCampus-At-Seconds", f"{item.at_seconds:.6f}")
                        self.send_header("X-SmartCampus-Duration-Seconds", f"{item.duration_seconds:.6f}")
                        self.send_header("X-SmartCampus-Source-Fps", f"{item.source_fps:.6f}")
                        self.send_header("X-SmartCampus-Width", str(item.width))
                        self.send_header("X-SmartCampus-Height", str(item.height))
                        self.send_header("X-SmartCampus-Track-Count", str(item.track_count))
                        self.send_header("X-SmartCampus-Sample-Index", str(item.sample_index))
                        self.send_header("X-SmartCampus-Encoded-At-Seconds", f"{item.encoded_at_seconds:.6f}")
                        if item.camera_at_seconds is not None:
                            self.send_header("X-SmartCampus-Camera-At-Seconds", f"{item.camera_at_seconds:.6f}")
                        if item.pair_skew_ms is not None:
                            self.send_header("X-SmartCampus-Pair-Skew-Ms", f"{item.pair_skew_ms:.3f}")
                        self.send_header("X-SmartCampus-Timing-Quality", item.timing_quality)
                        self.end_headers()
                        self.wfile.write(item.jpeg)
                        return
                if parsed.path.startswith("/api/v1/stream/"):
                    slot_id = parsed.path.rsplit("/", 1)[-1].upper()
                    if slot_id not in owner.previews.slot_ids:
                        self._send_json(404, {"error": "unknown preview slot"})
                        return
                    first_item: EncodedPreview | None = None
                    while first_item is None:
                        first_item = owner.previews.snapshot(slot_id, wait_seconds=1.0)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-smartcampus-preview")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Connection", "close")
                    self.send_header("X-SmartCampus-Generation", first_item.generation_key)
                    self.end_headers()
                    sequence: int | None = None
                    generation = first_item.generation_key
                    item: EncodedPreview | None = first_item
                    try:
                        while True:
                            if item is None:
                                item = owner.previews.snapshot(
                                    slot_id,
                                    after_sequence=sequence,
                                    after_generation=generation,
                                    wait_seconds=1.0,
                                )
                                continue
                            if item.generation_key != generation:
                                break
                            source_age_ns = max(0, time.monotonic_ns() - item.captured_at_ns)
                            header = STREAM_HEADER.pack(
                                STREAM_MAGIC,
                                STREAM_VERSION,
                                item.sequence,
                                item.frame_index,
                                item.captured_at_ns,
                                item.published_at_ns,
                                source_age_ns,
                                len(item.jpeg),
                            )
                            self.wfile.write(header)
                            self.wfile.write(item.jpeg)
                            self.wfile.flush()
                            sequence = item.sequence
                            item = None
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    finally:
                        self.close_connection = True
                    return
                if parsed.path.startswith("/api/v1/preview/"):
                    slot_id = parsed.path.rsplit("/", 1)[-1].upper()
                    if slot_id not in owner.previews.slot_ids:
                        self._send_json(404, {"error": "unknown preview slot"})
                        return
                    query = parse_qs(parsed.query)
                    after: int | None = None
                    after_generation = str(query.get("generation", [""])[0]).strip() or None
                    if query.get("after"):
                        try:
                            after = int(query["after"][0])
                        except (TypeError, ValueError):
                            self._send_json(400, {"error": "after must be an integer"})
                            return
                    try:
                        wait_seconds = float(query.get("wait", ["0"])[0])
                    except ValueError:
                        self._send_json(400, {"error": "wait must be numeric"})
                        return
                    item = owner.previews.snapshot(
                        slot_id,
                        after_sequence=after,
                        after_generation=after_generation,
                        wait_seconds=wait_seconds,
                    )
                    if item is None:
                        self.send_response(204)
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(item.jpeg)))
                    self.send_header("X-SmartCampus-Sequence", str(item.sequence))
                    self.send_header("X-SmartCampus-Generation", item.generation_key)
                    self.send_header("X-SmartCampus-Frame-Index", str(item.frame_index))
                    self.send_header("X-SmartCampus-Captured-Ns", str(item.captured_at_ns))
                    self.send_header("X-SmartCampus-Published-Ns", str(item.published_at_ns))
                    source_age_ms = max(
                        0.0,
                        (time.monotonic_ns() - item.captured_at_ns) / 1_000_000.0,
                    )
                    self.send_header("X-SmartCampus-Source-Age-Ms", f"{source_age_ms:.3f}")
                    self.end_headers()
                    self.wfile.write(item.jpeg)
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._require_authorized():
                    return
                parsed = urlsplit(self.path)
                try:
                    payload = self._read_json()
                    if parsed.path == "/api/v1/control":
                        request = ControlRequest.from_payload(payload)
                        try:
                            response = send_control_request(
                                owner.control_path,
                                request,
                                timeout=35.0 if request.action.startswith("identity.") else 8.0,
                            )
                        except (FileNotFoundError, ConnectionRefusedError):
                            # The engine recreates control.sock during restarts. Live
                            # preview/status can already be healthy while this tiny
                            # channel is still reconnecting, so return a protocol-level
                            # transient failure instead of leaking raw errno text.
                            response = ControlResponse.failure(
                                request.request_id,
                                "Engine control channel is reconnecting",
                            )
                        self._send_json(200, response.payload())
                        return
                    if parsed.path == "/api/v1/room/control":
                        if owner.room_controller is None:
                            self._send_json(
                                503,
                                {"error": owner.room_error or "room control is not configured"},
                            )
                            return
                        result = (
                            owner.room_automation.control_manual(payload)
                            if owner.room_automation is not None
                            else owner.room_controller.control(payload)
                        )
                        self._send_json(200, result)
                        return
                    if parsed.path == "/api/v1/room/automation":
                        if owner.room_automation is None:
                            self._send_json(503, {"error": "room automation is not configured"})
                            return
                        self._send_json(200, owner.room_automation.update_policy(payload))
                        return
                    if parsed.path == "/api/v1/room/door":
                        self._send_json(200, owner.door_access.update_policy(payload))
                        return
                    if parsed.path == "/api/v1/recordings/identity":
                        session_id = str(payload.get("session_id") or "").strip()
                        event_id = str(payload.get("event_id") or "").strip()
                        raw_label = payload.get("identity_label")
                        identity_label = None if raw_label is None else str(raw_label).strip()
                        if not session_id:
                            raise ValueError("session_id is required")
                        if not event_id:
                            raise ValueError("event_id is required")
                        status = read_status(ipc_dir=owner.ipc_dir, max_age_seconds=5.0)
                        enrollment = status.get("enrollment") if isinstance(status, dict) else None
                        enrollment = enrollment if isinstance(enrollment, dict) else {}
                        states = enrollment.get("identity_states")
                        enrolled_labels = {
                            str(item.get("label") or "").strip()
                            for item in states
                            if isinstance(item, dict) and str(item.get("label") or "").strip()
                        } if isinstance(states, list) else {
                            str(value).strip()
                            for value in (enrollment.get("identities") or [])
                            if str(value).strip()
                        }
                        self._send_json(
                            200,
                            owner.recordings.set_manual_passage_identity(
                                session_id,
                                event_id,
                                identity_label,
                                allowed_labels=enrolled_labels,
                            ),
                        )
                        return
                    if parsed.path == "/api/v1/service":
                        action = str(payload.get("action") or "").strip().lower()
                        self._send_json(200, _service_action(action))
                        return
                    self._send_json(404, {"error": "not found"})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})

        return Handler

    def serve_forever(self) -> None:
        self.previews.start()
        self.door_access.start()
        if self.room_automation is not None:
            self.room_automation.start()
        try:
            self.httpd.serve_forever(poll_interval=0.5)
        finally:
            self.httpd.server_close()
            self.previews.close()
            self.recordings.close()
            self.door_access.close()
            if self.room_automation is not None:
                self.room_automation.close()


def _service_action(action: str) -> dict[str, str]:
    if action not in {"start", "stop", "restart"}:
        raise ValueError("unsupported service action")
    result = subprocess.run(
        ["systemctl", "--user", action, ENGINE_SERVICE],
        check=False,
        capture_output=True,
        text=True,
        timeout=20.0,
    )
    state_result = subprocess.run(
        ["systemctl", "--user", "is-active", ENGINE_SERVICE],
        check=False,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise RuntimeError(detail[-1] if detail else f"systemctl {action} failed")
    return {"action": action, "state": state_result.stdout.strip() or "unknown"}


def resolve_bind_host(value: str) -> str:
    requested = str(value or "tailscale").strip()
    if requested.lower() not in {"tailscale", "auto"}:
        return requested
    result = subprocess.run(
        ["tailscale", "ip", "-4"],
        check=False,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    candidates = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if result.returncode != 0 or not candidates:
        raise RuntimeError("Tailscale IPv4 address is unavailable")
    address = candidates[0]
    ipaddress.ip_address(address)
    return address


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Expose SmartCampus UI IPC over the Jetson Tailscale interface."
    )
    parser.add_argument("--host", default="tailscale")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--ipc-dir", type=Path, default=default_ipc_dir())
    parser.add_argument("--preview-fps", type=float, default=DEFAULT_PREVIEW_FPS)
    parser.add_argument("--jpeg-quality", type=int, default=DEFAULT_JPEG_QUALITY)
    parser.add_argument("--token", default=os.environ.get("SMARTCAMPUS_REMOTE_TOKEN", ""))
    parser.add_argument(
        "--attendance-path",
        type=Path,
        default=default_attendance_path(),
    )
    parser.add_argument(
        "--tuya-env-file",
        type=Path,
        default=Path("~/.config/smartcampus/tuya.env"),
    )
    parser.add_argument(
        "--room-automation-path",
        type=Path,
        default=Path("~/.config/smartcampus/room-automation.json"),
    )
    parser.add_argument(
        "--door-access-path",
        type=Path,
        default=Path("~/.config/smartcampus/door-access.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    host = resolve_bind_host(args.host)
    server = RemoteServer(
        host=host,
        port=args.port,
        ipc_dir=args.ipc_dir.expanduser().resolve(),
        preview_fps=args.preview_fps,
        jpeg_quality=args.jpeg_quality,
        token=args.token,
        attendance_path=args.attendance_path.expanduser(),
        tuya_env_file=args.tuya_env_file.expanduser(),
        room_automation_path=args.room_automation_path.expanduser(),
        door_access_path=args.door_access_path.expanduser(),
    )
    print(
        f"SmartCampus remote bridge listening on http://{host}:{args.port} "
        f"({args.preview_fps:g} fps, JPEG {args.jpeg_quality})",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
