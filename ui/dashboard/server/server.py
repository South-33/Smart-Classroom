from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import hmac
from io import BytesIO
import ipaddress
import json
import logging
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import threading
import time
from typing import Any
from uuid import uuid4

import cv2
from PIL import Image, ImageGrab
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
import uvicorn

from pipeline.production.ipc_contracts import (
    MAX_CONTROL_MESSAGE_BYTES,
    ControlRequest,
    ControlResponse,
)
from pipeline.production.attendance.store import (
    default_attendance_path,
    read_attendance_day,
)
from pipeline.production.attendance.calendar import AttendanceCalendar
from pipeline.production.control_ipc import send_control_request
from pipeline.production.runtime_metrics import MetricSet, RollingRate
from pipeline.production.recording.status import read_recorder_status
from pipeline.production.recording.library import RecordingLibrary
from pipeline.production.recognition.provisional_gallery import GalleryPolicy
from pipeline.production.recognition.provisional_review_store import (
    ProvisionalReviewStore,
    ReviewAction,
    build_review_gallery,
    replay_review_topology,
)
from pipeline.production.recognition.shadow_profiles import (
    build_shadow_encounters,
    shadow_profile_report,
)
from pipeline.production.recognition.shadow_review import shadow_review_links
from ui.dashboard.server.protocol import STREAM_HEADER, STREAM_MAGIC, STREAM_VERSION
from ui.dashboard.server.resources import HostResourceSampler
from pipeline.production.config import PRODUCTION_CONFIG_PATH, PreviewPolicy, load_production_config
from pipeline.production.preview.ipc import PreviewStreamReader, default_ipc_dir, read_status

from classroom.control import RoomController
from classroom.automation import RoomAutomation
from classroom.door import DoorAccess, LogicalDoorActuator


DEFAULT_PORT = 8765
DEFAULT_PREVIEW_FPS = PreviewPolicy().fps
DEFAULT_JPEG_QUALITY = PreviewPolicy().jpeg_quality
DEFAULT_PREVIEW_MAX_AGE_SECONDS = 1.0
ENGINE_SERVICE = "smartcampus-engine.service"
AUTO_ROOM_CONTROLLER = object()
LCD_FPS = 4.0
LCD_MAX_WIDTH = 540
LCD_JPEG_QUALITY = 75
logger = logging.getLogger(__name__)
DEFAULT_FACE_SHADOW_DB = Path("data/runtime/face_gallery_shadow.sqlite3")
DEFAULT_FACE_REVIEW_DB = Path("data/runtime/provisional_face_reviews.sqlite3")


def _review_profile_graph_readonly(
    database: sqlite3.Connection,
    saved_ids: set[str],
) -> dict[str, Any]:
    """Replay only pseudonymous review topology; never read anchor vectors."""
    rows = database.execute(
        "SELECT sequence,action_id,created_at,action,encounter_id,"
        "other_encounter_id FROM review_actions ORDER BY sequence"
    ).fetchall()
    topology = replay_review_topology(
        saved_ids,
        [
            ReviewAction(
                sequence=int(row[0]),
                action_id=str(row[1]),
                created_at=float(row[2]),
                action=str(row[3]),
                encounter_id=str(row[4]),
                other_encounter_id=(None if row[5] is None else str(row[5])),
            )
            for row in rows
        ],
    )
    cannot_link = {
        frozenset(pair)
        for pair in topology["cannot_link_pairs"]
    }
    encounter_graph: dict[str, dict[str, Any]] = {}
    for members in topology["profiles"]:
        ordered = list(members)
        digest = hashlib.sha256(
            ("profile:" + ":".join(ordered)).encode("utf-8")
        ).hexdigest()[:10]
        for encounter_id in ordered:
            encounter_graph[encounter_id] = {
                "profile_id": digest,
                "profile_size": len(ordered),
                "cannot_link_count": sum(
                    encounter_id in pair for pair in cannot_link
                ),
            }
    return {
        "encounter_graph": encounter_graph,
        "profile_count": len(topology["profiles"]),
        "linked_profile_count": sum(
            len(members) > 1 for members in topology["profiles"]
        ),
        "cannot_link_pairs": len(cannot_link),
        "action_replay": topology["action_replay"],
    }


def _review_store_status_readonly(path: Path) -> dict[str, Any] | None:
    """Read aggregate durable-review state without creating or migrating it."""
    path = Path(path)
    if not path.is_file():
        return None
    database = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)
    try:
        tables = {
            str(row[0])
            for row in database.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "saved_encounters" not in tables or "review_actions" not in tables:
            raise ValueError("provisional review database does not match the expected schema")
        saved = int(database.execute("SELECT COUNT(*) FROM saved_encounters").fetchone()[0])
        actions = int(database.execute("SELECT COUNT(*) FROM review_actions").fetchone()[0])
        deleted = (
            int(database.execute("SELECT COUNT(*) FROM deleted_encounters").fetchone()[0])
            if "deleted_encounters" in tables
            else 0
        )
        backends = {
            str(row[0]): int(row[1])
            for row in database.execute(
                "SELECT backend_id,COUNT(*) FROM saved_encounters "
                "GROUP BY backend_id ORDER BY backend_id"
            ).fetchall()
        }
        saved_ids = {
            str(row[0])
            for row in database.execute(
                "SELECT encounter_id FROM saved_encounters ORDER BY encounter_id"
            ).fetchall()
        }
        graph = _review_profile_graph_readonly(database, saved_ids)
        return {
            "saved_encounters": saved,
            "review_actions": actions,
            "deleted_encounters": deleted,
            "saved_encounter_ids": sorted(saved_ids),
            "deleted_encounter_ids": [
                str(row[0])
                for row in database.execute(
                    "SELECT encounter_id FROM deleted_encounters ORDER BY encounter_id"
                ).fetchall()
            ] if "deleted_encounters" in tables else [],
            "backend_counts": backends,
            "database_bytes": path.stat().st_size,
            "stores_face_pixels": False,
            "stores_identity_names": False,
            **graph,
        }
    finally:
        database.close()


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
        self._cpu_timing = os.environ.get("SMARTCAMPUS_BENCHMARK_REMOTE_CPU_TIMING") == "1"
        self.readers = {
            slot_id: PreviewStreamReader(slot_id, ipc_dir=self.ipc_dir)
            for slot_id in self.slot_ids
        }
        self._last_sequences: dict[str, int | None] = {slot_id: None for slot_id in self.slot_ids}
        self._last_published_ns: dict[str, int | None] = {slot_id: None for slot_id in self.slot_ids}
        self._stream_generations: dict[str, int] = {slot_id: 0 for slot_id in self.slot_ids}
        self._instance_id = uuid4().hex
        self._latest: dict[str, EncodedPreview] = {}
        self._terminal_sequence = 0
        self._terminal_demand_until = 0.0
        self._terminal_error: str | None = None
        self._display = os.environ.get("DISPLAY", ":0")
        self._metrics = MetricSet(
            tuple(
                name
                for slot_id in (*self.slot_ids, "TERMINAL")
                for name in (
                    f"encode_{slot_id}_ms",
                    f"encode_{slot_id}_cpu_ms",
                    f"work_{slot_id}_cpu_ms",
                    f"jpeg_{slot_id}_kib",
                )
            )
        )
        self._output_rates = {
            slot_id: RollingRate() for slot_id in (*self.slot_ids, "TERMINAL")
        }
        self._condition = threading.Condition()
        self._demand_until = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="remote-preview-encoder",
            daemon=True,
        )
        self._terminal_thread = threading.Thread(
            target=self._terminal_run,
            name="remote-terminal-grabber",
            daemon=True,
        )

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()
        if not self._terminal_thread.is_alive():
            self._terminal_thread.start()

    def close(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread.ident is not None:
            self._thread.join(timeout=2.0)
        if self._terminal_thread.ident is not None:
            self._terminal_thread.join(timeout=2.0)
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
            now = time.monotonic()
            if slot == "TERMINAL":
                self._terminal_demand_until = max(self._terminal_demand_until, now + 2.0)
            else:
                self._demand_until = max(self._demand_until, now + 2.0)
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
            terminal_active = now < self._terminal_demand_until
        return {
            "target_fps": self.fps,
            "jpeg_quality": self.jpeg_quality,
            "active": active,
            "terminal": {
                "active": terminal_active,
                "target_fps": LCD_FPS,
                "max_width": LCD_MAX_WIDTH,
                "jpeg_quality": LCD_JPEG_QUALITY,
                "error": self._terminal_error,
            },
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
                work_cpu_started = time.thread_time() if self._cpu_timing else None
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
                encode_cpu_started = time.thread_time() if self._cpu_timing else None
                ok, encoded = cv2.imencode(".jpg", frame.frame, encode_params)
                encode_ms = (time.perf_counter() - encode_started) * 1000.0
                if not ok:
                    continue
                encoded_any = True
                self._metrics.add(f"encode_{slot_id}_ms", encode_ms)
                if encode_cpu_started is not None:
                    self._metrics.add(
                        f"encode_{slot_id}_cpu_ms",
                        (time.thread_time() - encode_cpu_started) * 1000.0,
                    )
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
                if work_cpu_started is not None:
                    self._metrics.add(
                        f"work_{slot_id}_cpu_ms",
                        (time.thread_time() - work_cpu_started) * 1000.0,
                    )

            # Even when one slot encoded, the other camera may publish a few
            # milliseconds later. A short bounded poll avoids phase aliasing
            # without busy-spinning or adding meaningful idle CPU cost.
            self._stop.wait(poll_seconds if not encoded_any else min(0.002, poll_seconds))

    def _terminal_run(self) -> None:
        interval = 1.0 / LCD_FPS
        while not self._stop.is_set():
            with self._condition:
                self._condition.wait_for(
                    lambda: self._stop.is_set() or time.monotonic() < self._terminal_demand_until
                )
            if self._stop.is_set():
                return
            started = time.monotonic()
            work_cpu_started = time.thread_time() if self._cpu_timing else None
            captured_at_ns = time.monotonic_ns()
            try:
                # Capture the actual X11 display, including its native dimensions.
                # Explicit xdisplay avoids Pillow spawning screenshot fallbacks.
                frame = ImageGrab.grab(xdisplay=self._display)
                frame.thumbnail(
                    (LCD_MAX_WIDTH, round(LCD_MAX_WIDTH * frame.height / frame.width)),
                    Image.Resampling.BILINEAR,
                )
                encode_cpu_started = time.thread_time() if self._cpu_timing else None
                with BytesIO() as buffer:
                    frame.save(buffer, format="JPEG", quality=LCD_JPEG_QUALITY)
                    jpeg = buffer.getvalue()
            except Exception as exc:
                error = str(exc) or type(exc).__name__
                with self._condition:
                    if error != self._terminal_error:
                        logger.warning("LCD capture unavailable: %s", error)
                    self._terminal_error = error
                    self._condition.notify_all()
                self._stop.wait(1.0)
                continue

            elapsed = time.monotonic() - started
            self._metrics.add("encode_TERMINAL_ms", elapsed * 1000.0)
            if encode_cpu_started is not None:
                self._metrics.add(
                    "encode_TERMINAL_cpu_ms",
                    (time.thread_time() - encode_cpu_started) * 1000.0,
                )
            if work_cpu_started is not None:
                self._metrics.add(
                    "work_TERMINAL_cpu_ms",
                    (time.thread_time() - work_cpu_started) * 1000.0,
                )
            self._metrics.add("jpeg_TERMINAL_kib", len(jpeg) / 1024.0)
            self._output_rates["TERMINAL"].mark()
            with self._condition:
                self._terminal_sequence += 1
                self._terminal_error = None
                self._latest["TERMINAL"] = EncodedPreview(
                    slot_id="TERMINAL",
                    generation_key=f"{self._instance_id}{0:016x}",
                    sequence=self._terminal_sequence,
                    frame_index=self._terminal_sequence,
                    captured_at_ns=captured_at_ns,
                    published_at_ns=time.monotonic_ns(),
                    jpeg=jpeg,
                )
                self._condition.notify_all()
            self._stop.wait(max(0.0, interval - elapsed))

class _ServerHandle:
    def __init__(self, owner: "RemoteServer", server_port: int) -> None:
        self._owner = owner
        self.server_port = int(server_port)

    def shutdown(self) -> None:
        self._owner.shutdown(force=True)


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
        dashboard_dir: Path | None = None,
        production_config_path: Path | None = None,
        face_shadow_db_path: Path | None = None,
        face_review_db_path: Path | None = None,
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
        self.dashboard_dir = Path(dashboard_dir or "ui/dashboard/dist")
        self.production_config_path = Path(
            production_config_path or PRODUCTION_CONFIG_PATH
        ).expanduser().resolve()
        self.face_shadow_db_path = Path(
            face_shadow_db_path or DEFAULT_FACE_SHADOW_DB
        ).expanduser().resolve()
        self.face_review_db_path = Path(
            face_review_db_path or DEFAULT_FACE_REVIEW_DB
        ).expanduser().resolve()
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
            attendance_path=self.attendance_path,
        )
        self.resources = HostResourceSampler()
        self.attendance_calendar = AttendanceCalendar(self.recordings, self.attendance_path)
        self._shutdown_requested = threading.Event()
        self._uvicorn: uvicorn.Server | None = None
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind((self.host, self.port))
        self._socket.listen(128)
        self.httpd = _ServerHandle(self, self._socket.getsockname()[1])
        self.app = Starlette(routes=self._routes())

    def _routes(self) -> list[Any]:
        return [
            Route("/api/v1/ping", self._ping, methods=["GET"]),
            Route("/api/v1/status", self._status, methods=["GET"]),
            Route("/api/v1/room", self._room, methods=["GET"]),
            Route("/api/v1/attendance/calendar", self._attendance_calendar, methods=["GET"]),
            Route("/api/v1/attendance", self._attendance, methods=["GET"]),
            Route("/api/v1/recordings", self._recordings, methods=["GET"]),
            Route("/api/v1/face-gallery/review", self._face_gallery_review, methods=["GET"]),
            Route(
                "/api/v1/face-gallery/review/action",
                self._face_gallery_review_action,
                methods=["POST"],
            ),
            Route(
                "/api/v1/recordings/{session_id:str}/frame/{slot_id:str}",
                self._recording_frame,
                methods=["GET"],
            ),
            Route("/api/v1/stream/{slot_id:str}", self._preview_stream, methods=["GET"]),
            Route("/api/v1/control", self._control, methods=["POST"]),
            Route("/api/v1/room/control", self._room_control, methods=["POST"]),
            Route("/api/v1/room/automation", self._room_automation_update, methods=["POST"]),
            Route("/api/v1/room/door", self._door_update, methods=["POST"]),
            Route("/api/v1/recordings/identity", self._recording_identity, methods=["POST"]),
            Route("/api/v1/service", self._service, methods=["POST"]),
            Route("/api/v1/{path:path}", self._api_not_found),
            Mount(
                "/",
                app=StaticFiles(directory=str(self.dashboard_dir), html=True, check_dir=False),
                name="dashboard",
            ),
        ]

    async def _ping(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        return self._json({"ok": True})

    async def _api_not_found(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        return self._json({"error": "not found"}, status_code=404)

    def _authorized(self, request: Request) -> bool:
        if not self.token:
            return True
        return hmac.compare_digest(
            request.headers.get("authorization", ""),
            f"Bearer {self.token}",
        )

    def _auth_error(self, request: Request) -> JSONResponse | None:
        if self._authorized(request):
            return None
        return self._json({"error": "unauthorized"}, status_code=401)

    @staticmethod
    def _json(payload: dict[str, Any], *, status_code: int = 200) -> JSONResponse:
        return JSONResponse(
            payload,
            status_code=status_code,
            headers={"Cache-Control": "no-store"},
        )

    async def _payload(self, request: Request) -> dict[str, Any]:
        raw_length = request.headers.get("content-length")
        if raw_length:
            try:
                length = int(raw_length)
            except ValueError as exc:
                raise ValueError("invalid Content-Length") from exc
            if length <= 0 or length > MAX_CONTROL_MESSAGE_BYTES:
                raise ValueError("request body size is invalid")
        body = await request.body()
        if not body or len(body) > MAX_CONTROL_MESSAGE_BYTES:
            raise ValueError("request body size is invalid")
        payload = json.loads(body.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("request body must be an object")
        return payload

    async def _status(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        status = await run_in_threadpool(
            read_status,
            ipc_dir=self.ipc_dir,
            max_age_seconds=3.0,
        )
        if status is None:
            return self._json({"error": "engine status unavailable or stale"}, status_code=503)
        status = dict(status)
        status["host_resources"] = await run_in_threadpool(self.resources.snapshot)
        status["remote_transport"] = self.previews.metrics_snapshot()
        recorder = await run_in_threadpool(
            read_recorder_status,
            path=self.recorder_status_path,
            max_age_seconds=5.0,
        )
        if recorder is not None:
            status["recorder"] = recorder
        return self._json(status)

    async def _room(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        if self.room_controller is None:
            room = {
                "available": False,
                "error": self.room_error or "room control is not configured",
                "ac": {},
                "lights": {},
                "lights_online": False,
            }
        else:
            try:
                room = await run_in_threadpool(self.room_controller.status)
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
            if self.room_automation is None
            else await run_in_threadpool(self.room_automation.snapshot)
        )
        room["door"] = await run_in_threadpool(self.door_access.snapshot)
        return self._json(room)

    async def _attendance_calendar(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        month = str(
            request.query_params.get("month")
            or self.recordings.site_day(time.time())[:7]
        )
        try:
            payload = await run_in_threadpool(self.attendance_calendar.month, month)
        except ValueError as exc:
            return self._json({"error": str(exc)}, status_code=400)
        return self._json(payload)

    async def _attendance(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        day = str(
            request.query_params.get("date")
            or self.recordings.site_day(time.time())
        ).strip()
        try:
            payload = await read_attendance_day(
                day, path=self.attendance_path, recordings=self.recordings,
            )
        except ValueError as exc:
            return self._json({"error": str(exc)}, status_code=400)
        return self._json(payload)

    async def _recordings(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        day = str(
            request.query_params.get("date")
            or self.recordings.site_day(time.time())
        )
        requested_revision = str(request.query_params.get("revision") or "").strip()
        include_days = str(request.query_params.get("include_days") or "true").lower() != "false"
        try:
            payload = await run_in_threadpool(
                self.recordings.list_day,
                day,
                include_days=include_days,
            )
            if str(request.query_params.get("view") or "").strip().casefold() == "review":
                payload = self.recordings.compact_review_catalog(payload)
            if requested_revision and requested_revision == str(payload.get("revision") or ""):
                payload = {
                    "available": True,
                    "date": payload.get("date"),
                    "revision": payload.get("revision"),
                    "unchanged": True,
                    "recorder": payload.get("recorder"),
                }
        except ValueError as exc:
            return self._json({"error": str(exc)}, status_code=400)
        return self._json(payload)

    async def _face_gallery_review(self, request: Request) -> Response:
        """Return pseudonymous, evidence-only provisional review metadata."""
        if error := self._auth_error(request):
            return error
        try:
            config = await run_in_threadpool(
                load_production_config,
                self.production_config_path,
            )
            policy = GalleryPolicy(
                enrolled_hold_threshold=config.app.face.hold_threshold,
                # Intentionally unset. Native held-out evidence has not earned
                # a cross-profile consistency threshold yet, so suggestions
                # remain disabled in the review surface.
                minimum_sample_median_similarity=None,
            )
            report = await run_in_threadpool(
                shadow_profile_report,
                self.face_shadow_db_path,
                policy=policy,
            )
            review_links = await run_in_threadpool(
                shadow_review_links,
                self.face_shadow_db_path,
                self.recordings.root(),
            )

            links_by_encounter: dict[str, list[dict[str, Any]]] = {}
            for item in review_links.get("items") or []:
                if not isinstance(item, dict):
                    continue
                encounter_id = str(item.get("encounter_id") or "").strip()
                recording = item.get("recording")
                if not encounter_id or not isinstance(recording, dict):
                    continue
                links_by_encounter.setdefault(encounter_id, []).append(recording)

            encounters = []
            for raw in report.get("encounters") or []:
                if not isinstance(raw, dict):
                    continue
                row = dict(raw)
                links = links_by_encounter.get(str(row.get("encounter_id") or ""), [])
                exact = [link for link in links if link.get("state") == "exact"]
                near = [link for link in links if link.get("state") == "near"]
                preferred = (exact or near or [None])[0]
                if isinstance(preferred, dict):
                    preferred = dict(preferred)
                    session_id = str(preferred.get("session") or "").strip()
                    manifest_path = self.recordings.root() / session_id / "manifest.json"
                    if manifest_path.is_file():
                        try:
                            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                            preferred["started_at"] = manifest.get("started_at")
                        except (OSError, json.JSONDecodeError, TypeError):
                            preferred["started_at"] = None
                row["recording"] = preferred
                row["recording_exact_links"] = len(exact)
                row["recording_near_links"] = len(near)
                encounters.append(row)

            review_store = None
            encounter_graph: dict[str, dict[str, Any]] = {}
            if self.face_review_db_path.is_file():
                review_store = await run_in_threadpool(
                    _review_store_status_readonly,
                    self.face_review_db_path,
                )
                if review_store is not None:
                    encounter_graph = dict(review_store.pop("encounter_graph", {}))
            saved_ids = set(
                str(value)
                for value in (review_store or {}).get("saved_encounter_ids", [])
            )
            deleted_ids = set(
                str(value)
                for value in (review_store or {}).get("deleted_encounter_ids", [])
            )
            encounters = [
                row
                for row in encounters
                if str(row.get("encounter_id") or "") not in deleted_ids
            ]
            for row in encounters:
                encounter_id = str(row.get("encounter_id") or "")
                row["review_state"] = (
                    "saved"
                    if encounter_id in saved_ids
                    else "live"
                )
                graph_row = encounter_graph.get(encounter_id)
                if graph_row is not None:
                    row.update(graph_row)
            return self._json({
                "available": bool(report.get("diagnostics", {}).get("available")),
                "mode": "review_only",
                "automatic_linking": False,
                "suggestions_enabled": False,
                "reason": (
                    "Cross-profile suggestions stay disabled until held-out native "
                    "replicated blind agent review earns an internal-consistency floor."
                ),
                "diagnostics": report.get("diagnostics") or {},
                "encounters": encounters,
                "suggestions": [],
                "review_store": review_store,
                "recording_link_summary": {
                    "observations": review_links.get("observations", 0),
                    "linked": review_links.get("linked", 0),
                    "exact": review_links.get("exact", 0),
                    "near": review_links.get("near", 0),
                    "unlinked": review_links.get("unlinked", 0),
                },
                "privacy": (
                    "No identity names, face pixels, or embedding vectors are returned."
                ),
            })
        except (OSError, ValueError, sqlite3.Error) as exc:
            return self._json({"error": str(exc)}, status_code=422)

    async def _face_gallery_review_action(self, request: Request) -> Response:
        """Apply one explicit review action to pseudonymous encounters."""
        if error := self._auth_error(request):
            return error
        try:
            payload = await self._payload(request)
            action = str(payload.get("action") or "").strip().casefold()
            first = str(payload.get("encounter_id") or "").strip()
            second = str(payload.get("other_encounter_id") or "").strip() or None
            supported = {
                "save",
                "link",
                "split",
                "cannot_link",
                "allow_link",
                "delete",
            }
            if action not in supported:
                raise ValueError("unsupported face-gallery review action")
            if not first:
                raise ValueError("encounter_id is required")
            if action in {"link", "cannot_link", "allow_link"} and second is None:
                raise ValueError(f"{action} requires other_encounter_id")
            if second == first:
                raise ValueError("review actions require distinct encounters")

            config = await run_in_threadpool(
                load_production_config,
                self.production_config_path,
            )
            policy = GalleryPolicy(
                enrolled_hold_threshold=config.app.face.hold_threshold,
                minimum_sample_median_similarity=None,
            )
            current, _diagnostics = await run_in_threadpool(
                build_shadow_encounters,
                self.face_shadow_db_path,
                policy=policy,
            )
            current_by_id = {item.encounter_id: item for item in current}
            store = await run_in_threadpool(
                ProvisionalReviewStore,
                self.face_review_db_path,
            )

            if action == "delete":
                await run_in_threadpool(store.delete_saved_encounter, first)
                return self._json({
                    "ok": True,
                    "action": action,
                    "encounter_id": first,
                    "review_store": store.status(),
                })

            required = [first] + ([] if second is None else [second])
            saved_ids = {
                encounter.encounter_id
                for encounter in await run_in_threadpool(store.load_saved_encounters)
            }
            deleted_ids = await run_in_threadpool(store.deleted_encounter_ids)
            for encounter_id in required:
                if encounter_id in deleted_ids:
                    raise ValueError("deleted/tombstoned encounter cannot be reviewed implicitly")
                if encounter_id in saved_ids:
                    continue
                encounter = current_by_id.get(encounter_id)
                if encounter is None:
                    raise ValueError("encounter is no longer available in the shadow inbox")
                await run_in_threadpool(store.save_encounter, encounter)
                saved_ids.add(encounter_id)

            if action != "save":
                gallery, _report = await run_in_threadpool(
                    build_review_gallery,
                    current,
                    policy=policy,
                    store=store,
                    backend_id=(
                        current_by_id[first].epoch.backend_id
                        if first in current_by_id
                        else next(
                            encounter.epoch.backend_id
                            for encounter in store.load_saved_encounters()
                            if encounter.encounter_id == first
                        )
                    ),
                )
                if action == "link":
                    assert second is not None
                    gallery.link_encounter(first, gallery.encounter_profile[second])
                elif action == "split":
                    gallery.unlink_encounter(first)
                elif action == "cannot_link":
                    assert second is not None
                    gallery.mark_cannot_link(first, second)
                elif action == "allow_link":
                    assert second is not None
                    gallery.clear_cannot_link(first, second)
                await run_in_threadpool(
                    store.append_action,
                    action,
                    first,
                    other_encounter_id=second,
                )
            return self._json({
                "ok": True,
                "action": action,
                "encounter_id": first,
                "other_encounter_id": second,
                "review_store": store.status(),
            })
        except (KeyError, OSError, StopIteration, ValueError, sqlite3.Error) as exc:
            return self._json({"error": str(exc)}, status_code=400)

    async def _recording_frame(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        session_id = str(request.path_params["session_id"])
        slot_id = str(request.path_params["slot_id"])
        try:
            at_seconds = float(request.query_params.get("at") or "0")
        except ValueError:
            return self._json({"error": "recording time must be numeric"}, status_code=400)

        def query_flag(name: str) -> bool:
            return str(request.query_params.get(name) or "0").strip().casefold() in {
                "1", "true", "yes", "on",
            }

        try:
            item = await run_in_threadpool(
                self.recordings.frame,
                session_id,
                slot_id,
                at_seconds=at_seconds,
                show_boxes=query_flag("boxes"),
                show_pose=query_flag("pose"),
                show_labels=query_flag("labels"),
            )
        except ValueError as exc:
            return self._json({"error": str(exc)}, status_code=400)
        except FileNotFoundError as exc:
            return self._json({"error": str(exc)}, status_code=404)
        except RuntimeError as exc:
            return self._json({"error": str(exc)}, status_code=422)

        headers = {
            "Cache-Control": "no-store",
            "X-SmartCampus-At-Seconds": f"{item.at_seconds:.6f}",
            "X-SmartCampus-Duration-Seconds": f"{item.duration_seconds:.6f}",
            "X-SmartCampus-Source-Fps": f"{item.source_fps:.6f}",
            "X-SmartCampus-Width": str(item.width),
            "X-SmartCampus-Height": str(item.height),
            "X-SmartCampus-Track-Count": str(item.track_count),
            "X-SmartCampus-Sample-Index": str(item.sample_index),
            "X-SmartCampus-Encoded-At-Seconds": f"{item.encoded_at_seconds:.6f}",
            "X-SmartCampus-Timing-Quality": item.timing_quality,
        }
        if item.camera_at_seconds is not None:
            headers["X-SmartCampus-Camera-At-Seconds"] = f"{item.camera_at_seconds:.6f}"
        if item.pair_skew_ms is not None:
            headers["X-SmartCampus-Pair-Skew-Ms"] = f"{item.pair_skew_ms:.3f}"
        return Response(item.jpeg, media_type="image/jpeg", headers=headers)

    async def _preview_stream(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        slot_id = str(request.path_params["slot_id"]).upper()
        if slot_id not in self.previews.slot_ids and slot_id != "TERMINAL":
            return self._json({"error": "unknown preview slot"}, status_code=404)
        first_item: EncodedPreview | None = None
        deadline = time.monotonic() + 5.0
        while first_item is None:
            first_item = await run_in_threadpool(
                self.previews.snapshot,
                slot_id,
                wait_seconds=1.0,
            )
            if await request.is_disconnected():
                return Response(status_code=499)
            if slot_id == "TERMINAL" and first_item is None and (
                self.previews._terminal_error or time.monotonic() >= deadline
            ):
                return self._json({"error": "Jetson screen unavailable"}, status_code=503)
        generation = first_item.generation_key

        def server_stopping() -> bool:
            uvicorn_server = self._uvicorn
            return self._shutdown_requested.is_set() or (
                uvicorn_server is not None and uvicorn_server.should_exit
            )

        def frames():
            sequence: int | None = None
            item: EncodedPreview | None = first_item
            while not server_stopping():
                if item is None:
                    item = self.previews.snapshot(
                        slot_id,
                        after_sequence=sequence,
                        after_generation=generation,
                        wait_seconds=1.0,
                    )
                    continue
                if server_stopping():
                    return
                if item.generation_key != generation:
                    return
                source_age_ns = max(0, time.monotonic_ns() - item.captured_at_ns)
                # The stream protocol is byte-oriented; clients use
                # read_exact() and do not observe ASGI chunk boundaries.
                # Sending the fixed header and JPEG as one body chunk avoids a
                # second ASGI scheduling/send event for every viewer frame
                # while preserving the wire bytes exactly.
                yield STREAM_HEADER.pack(
                    STREAM_MAGIC,
                    STREAM_VERSION,
                    item.sequence,
                    item.frame_index,
                    item.captured_at_ns,
                    item.published_at_ns,
                    source_age_ns,
                    len(item.jpeg),
                ) + item.jpeg
                sequence = item.sequence
                item = None

        return StreamingResponse(
            frames(),
            media_type="application/x-smartcampus-preview",
            headers={
                "Cache-Control": "no-store",
                "X-SmartCampus-Generation": generation,
            },
        )

    async def _control(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        try:
            payload = await self._payload(request)
            control_request = ControlRequest.from_payload(payload)
            try:
                response = await run_in_threadpool(
                    send_control_request,
                    self.control_path,
                    control_request,
                    timeout=35.0 if control_request.action.startswith("identity.") else 8.0,
                )
            except (FileNotFoundError, ConnectionRefusedError):
                response = ControlResponse.failure(
                    control_request.request_id,
                    "Engine control channel is reconnecting",
                )
            return self._json(response.payload())
        except Exception as exc:
            return self._json({"error": str(exc)}, status_code=400)

    async def _room_control(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        try:
            payload = await self._payload(request)
            if self.room_controller is None:
                return self._json(
                    {"error": self.room_error or "room control is not configured"},
                    status_code=503,
                )
            handler = (
                self.room_automation.control_manual
                if self.room_automation is not None
                else self.room_controller.control
            )
            return self._json(await run_in_threadpool(handler, payload))
        except Exception as exc:
            return self._json({"error": str(exc)}, status_code=400)

    async def _room_automation_update(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        if self.room_automation is None:
            return self._json({"error": "room automation is not configured"}, status_code=503)
        try:
            payload = await self._payload(request)
            return self._json(await run_in_threadpool(self.room_automation.update_policy, payload))
        except Exception as exc:
            return self._json({"error": str(exc)}, status_code=400)

    async def _door_update(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        try:
            payload = await self._payload(request)
            return self._json(await run_in_threadpool(self.door_access.update_policy, payload))
        except Exception as exc:
            return self._json({"error": str(exc)}, status_code=400)

    async def _recording_identity(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        try:
            payload = await self._payload(request)
            session_id = str(payload.get("session_id") or "").strip()
            event_id = str(payload.get("event_id") or "").strip()
            raw_label = payload.get("identity_label")
            identity_label = None if raw_label is None else str(raw_label).strip()
            if not session_id:
                raise ValueError("session_id is required")
            if not event_id:
                raise ValueError("event_id is required")
            status = await run_in_threadpool(
                read_status,
                ipc_dir=self.ipc_dir,
                max_age_seconds=5.0,
            )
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
            result = await run_in_threadpool(
                self.recordings.set_manual_passage_identity,
                session_id,
                event_id,
                identity_label,
                allowed_labels=enrolled_labels,
            )
            return self._json(result)
        except Exception as exc:
            return self._json({"error": str(exc)}, status_code=400)

    async def _service(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        try:
            payload = await self._payload(request)
            action = str(payload.get("action") or "").strip().lower()
            return self._json(await run_in_threadpool(_service_action, action))
        except Exception as exc:
            return self._json({"error": str(exc)}, status_code=400)

    def _warm_recording_metadata(self) -> None:
        day = self.recordings.site_day(time.time())
        month = day[:7]
        try:
            self.recordings.list_day(day, include_days=False)
            self.recordings.attendance_evidence(day)
            self.attendance_calendar.month(month)
        except Exception:
            return

    def shutdown(self, *, force: bool = False) -> None:
        self._shutdown_requested.set()
        if self._uvicorn is not None:
            self._uvicorn.should_exit = True
            if force:
                self._uvicorn.force_exit = True

    def serve_forever(self, *, poll_interval: float = 0.5) -> None:
        del poll_interval
        self.previews.start()
        self.door_access.start()
        if self.room_automation is not None:
            self.room_automation.start()
        threading.Thread(
            target=self._warm_recording_metadata,
            name="recording-metadata-warmup",
            daemon=True,
        ).start()
        config = uvicorn.Config(
            self.app,
            log_level="warning",
            access_log=False,
            lifespan="off",
            timeout_keep_alive=5,
            timeout_graceful_shutdown=2,
        )
        server = uvicorn.Server(config)
        self._uvicorn = server
        if self._shutdown_requested.is_set():
            server.should_exit = True
        try:
            server.run(sockets=[self._socket])
        finally:
            self._uvicorn = None
            try:
                self._socket.close()
            except OSError:
                pass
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
        description="Serve the SmartCampus dashboard and API over the Jetson Tailscale interface."
    )
    parser.add_argument("--host", default="tailscale")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--ipc-dir", type=Path, default=default_ipc_dir())
    parser.add_argument("--config", type=Path, default=PRODUCTION_CONFIG_PATH)
    parser.add_argument(
        "--face-shadow-db",
        type=Path,
        default=DEFAULT_FACE_SHADOW_DB,
    )
    parser.add_argument(
        "--face-review-db",
        type=Path,
        default=DEFAULT_FACE_REVIEW_DB,
    )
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
    preview = load_production_config(args.config).preview
    host = resolve_bind_host(args.host)
    server = RemoteServer(
        host=host,
        port=args.port,
        ipc_dir=args.ipc_dir.expanduser().resolve(),
        preview_fps=preview.fps,
        jpeg_quality=preview.jpeg_quality,
        token=args.token,
        production_config_path=args.config.expanduser(),
        face_shadow_db_path=args.face_shadow_db.expanduser(),
        face_review_db_path=args.face_review_db.expanduser(),
        attendance_path=args.attendance_path.expanduser(),
        tuya_env_file=args.tuya_env_file.expanduser(),
        room_automation_path=args.room_automation_path.expanduser(),
        door_access_path=args.door_access_path.expanduser(),
    )
    print(
        f"SmartCampus dashboard listening on http://{host}:{args.port} "
        f"({preview.fps:g} fps, JPEG {preview.jpeg_quality})",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
