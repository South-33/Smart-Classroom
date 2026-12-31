from __future__ import annotations

import argparse
import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import hmac
import ipaddress
import json
import logging
import math
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import threading
import time
from typing import Any

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
import uvicorn

from pipeline.runtime.ipc_contracts import (
    MAX_CONTROL_MESSAGE_BYTES,
    ControlRequest,
    ControlResponse,
)
from pipeline.attendance.store import (
    default_attendance_path,
    movement_summary,
    read_attendance_day,
    read_attendance_journal_day,
)
from pipeline.attendance.calendar import AttendanceCalendar, annotate_visits
from pipeline.runtime.control_ipc import send_control_request
from pipeline.recording.status import read_recorder_status
from pipeline.recording.library import RecordingLibrary
from pipeline.recognition.candidate_gallery import (
    apply_candidate_review_action,
    candidate_face_image,
    candidate_review_payload,
)
from ui.dashboard.server.protocol import (
    STREAM_HEADER,
    STREAM_MAGIC,
    STREAM_VERSION,
    VIDEO_MIME,
    VIDEO_PACKET_FRAGMENT,
    VIDEO_PACKET_INIT,
    VIDEO_STREAM_HEADER,
    VIDEO_STREAM_MAGIC,
    VIDEO_STREAM_VERSION,
)
from ui.dashboard.server.media_ipc import EncodedPreview, EncodedVideoFragment
from ui.dashboard.server.media_ipc import media_consumer_active
from ui.dashboard.server.media_source import SharedPreviewSource
from ui.dashboard.server.resources import HostResourceSampler
from ui.dashboard.server.shared_access import COOKIE_NAME, DEFAULT_ACCESS_PATH, SharedAccess, VIEWER_SESSION_SECONDS
from ui.dashboard.server.shared_view import (
    AsyncTtlLru,
    shared_attendance,
    shared_recordings,
    shared_status,
)
from ui.terminal.power import DisplayPower
from pipeline.runtime.config import PRODUCTION_CONFIG_PATH
from pipeline.preview.ipc import default_ipc_dir, read_status

from classroom.control import RoomController
from classroom.automation import RoomAutomation
from classroom.door import DoorAccess, default_door_actuator


DEFAULT_PORT = 8765
ENGINE_SERVICE = "smartcampus-engine.service"
AUTO_ROOM_CONTROLLER = object()
logger = logging.getLogger(__name__)
DEFAULT_FACE_CANDIDATE_DB = Path("data/runtime/candidate_faces.sqlite3")
RECORDING_PAGE_SIZE = 24
SHARED_HISTORY_CONCURRENCY = 2
SHARED_FRAME_QUEUE_LIMIT = 8
GZIP_MINIMUM_BYTES = 512
GZIP_ASSET_CACHE_SIZE = 32
_COMPRESSIBLE_MIME_PREFIXES = (
    "application/json",
    "application/javascript",
    "text/",
    "image/svg+xml",
)


class _StreamingSafeGZipMiddleware:
    """Pure-ASGI gzip compression for JSON and static assets without buffering streams.

    Bypasses live video streams (/api/v1/stream/) and any response without a
    known Content-Length so streaming routes are never buffered. Immutable
    hashed /assets/* bundles are compressed once and reused from a bounded cache.
    """

    def __init__(self, app: Any) -> None:
        self.app = app
        self._asset_cache: OrderedDict[tuple[str, int], bytes] = OrderedDict()

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path") or "")
        if path.startswith("/api/v1/stream/"):
            await self.app(scope, receive, send)
            return
        accept_encoding = ""
        for name, value in scope.get("headers") or ():
            if name.lower() == b"accept-encoding":
                accept_encoding = value.decode("latin1").lower()
                break
        if "gzip" not in accept_encoding:
            await self.app(scope, receive, send)
            return

        compress = False
        start_message: dict[str, Any] | None = None
        chunks: list[bytes] = []
        is_immutable_asset = path.startswith("/assets/")
        expected_length = 0

        async def send_wrapper(message: dict[str, Any]) -> None:
            nonlocal compress, start_message, expected_length
            msg_type = message.get("type")
            if msg_type == "http.response.start":
                status = int(message.get("status") or 200)
                headers = list(message.get("headers") or ())
                content_type = ""
                content_length = -1
                has_encoding = False
                for k, v in headers:
                    kl = k.lower()
                    if kl == b"content-type":
                        content_type = v.decode("latin1").lower()
                    elif kl == b"content-length":
                        try:
                            content_length = int(v.decode("latin1"))
                        except ValueError:
                            content_length = -1
                    elif kl == b"content-encoding":
                        has_encoding = True
                if (
                    status == 200
                    and not has_encoding
                    and content_length >= GZIP_MINIMUM_BYTES
                    and any(content_type.startswith(p) for p in _COMPRESSIBLE_MIME_PREFIXES)
                ):
                    compress = True
                    expected_length = content_length
                    start_message = message
                    return
                await send(message)
                return

            if msg_type == "http.response.body" and compress:
                body_chunk = message.get("body") or b""
                if body_chunk:
                    chunks.append(body_chunk)
                if message.get("more_body", False):
                    return
                raw = b"".join(chunks) if len(chunks) > 1 else (chunks[0] if chunks else b"")
                cache_key = (path, expected_length)
                compressed: bytes | None = None
                if is_immutable_asset:
                    compressed = self._asset_cache.get(cache_key)
                    if compressed is not None:
                        self._asset_cache.move_to_end(cache_key)
                if compressed is None:
                    level = 6 if is_immutable_asset else 4
                    compressed = gzip.compress(raw, compresslevel=level)
                    if is_immutable_asset:
                        self._asset_cache[cache_key] = compressed
                        self._asset_cache.move_to_end(cache_key)
                        while len(self._asset_cache) > GZIP_ASSET_CACHE_SIZE:
                            self._asset_cache.popitem(last=False)
                assert start_message is not None
                new_headers: list[tuple[bytes, bytes]] = []
                vary_seen = False
                for k, v in start_message.get("headers") or ():
                    kl = k.lower()
                    if kl == b"content-length":
                        continue
                    if kl == b"vary":
                        vary_seen = True
                        val = v.decode("latin1")
                        if "accept-encoding" not in val.lower():
                            v = f"{val}, Accept-Encoding".encode("latin1")
                    new_headers.append((k, v))
                new_headers.append((b"content-encoding", b"gzip"))
                new_headers.append((b"content-length", str(len(compressed)).encode("ascii")))
                if not vary_seen:
                    new_headers.append((b"vary", b"Accept-Encoding"))
                await send({**start_message, "headers": new_headers})
                await send({"type": "http.response.body", "body": compressed, "more_body": False})
                return

            await send(message)

        await self.app(scope, receive, send_wrapper)


def _payload_revision(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _path_revision(path: Path) -> str:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return "-"
    return f"{int(stat.st_mtime_ns):x}-{int(stat.st_size):x}"


def _candidate_review_revision(path: Path) -> str:
    source = Path(path).resolve()
    registry = source.with_name("enrollment_registry.json")
    lifecycle = source.with_name("half_lifecycle_state.json")
    return (
        f"{_path_revision(source)}:"
        f"{_path_revision(Path(str(source) + '-wal'))}:"
        f"{_path_revision(registry)}:"
        f"{_path_revision(lifecycle)}"
    )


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
        face_candidate_db_path: Path | None = None,
        profile: str = "operator",
        shared_access_path: Path | None = None,
    ) -> None:
        normalized_profile = str(profile).strip().lower()
        if normalized_profile not in {"operator", "shared"}:
            raise ValueError("dashboard profile must be operator or shared")
        if normalized_profile == "shared" and host not in {"127.0.0.1", "::1"}:
            raise ValueError("shared dashboard must bind only to loopback")
        self.profile = normalized_profile
        self.host = host
        self.port = int(port)
        self.ipc_dir = Path(ipc_dir)
        self.control_path = self.ipc_dir / "control.sock"
        self.token = str(token or "")
        self.shared_access = SharedAccess(shared_access_path or DEFAULT_ACCESS_PATH)
        self.recorder_status_path = recorder_status_path
        self.attendance_path = (
            default_attendance_path() if attendance_path is None else Path(attendance_path)
        )
        self.dashboard_dir = Path(dashboard_dir or "ui/dashboard/dist")
        self.production_config_path = Path(
            production_config_path or PRODUCTION_CONFIG_PATH
        ).expanduser().resolve()
        self.face_candidate_db_path = Path(
            face_candidate_db_path or DEFAULT_FACE_CANDIDATE_DB
        ).expanduser().resolve()
        self._face_gallery_mutation_lock = asyncio.Lock()
        self.room_error = ""
        if self.profile == "operator":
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
            self.door_access: DoorAccess | None = DoorAccess(
                door_actuator if door_actuator is not None else default_door_actuator(),
                status_reader=lambda: read_status(
                    ipc_dir=self.ipc_dir,
                    max_age_seconds=3.0,
                ),
                config_path=(
                    door_access_path
                    or Path("~/.config/smartcampus/door-access.json")
                ),
            )
        else:
            self.room_controller = None
            self.room_automation = None
            self.door_access = None
        self.previews = SharedPreviewSource(
            ipc_dir=self.ipc_dir,
            consumer=self.profile,
        )
        self.recordings = RecordingLibrary(
            root=recordings_root,
            recorder_status_path=self.recorder_status_path,
            attendance_path=self.attendance_path,
        )
        self.resources = HostResourceSampler()
        self.display_power = DisplayPower() if self.profile == "operator" else None
        self.attendance_calendar = AttendanceCalendar(self.recordings, self.attendance_path)
        self._shared_cache = AsyncTtlLru(max_entries=64)
        self._shared_history_slots = asyncio.Semaphore(SHARED_HISTORY_CONCURRENCY)
        self._shared_frame_slots = asyncio.Semaphore(SHARED_FRAME_QUEUE_LIMIT)
        self._shared_frame_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="smartcampus-shared-frame")
            if self.profile == "shared"
            else None
        )
        self._shutdown_requested = threading.Event()
        self._uvicorn: uvicorn.Server | None = None
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind((self.host, self.port))
        self._socket.listen(128)
        self.httpd = _ServerHandle(self, self._socket.getsockname()[1])
        self.app = Starlette(routes=self._routes())
        self.app.add_middleware(BaseHTTPMiddleware, dispatch=self._security_headers)
        self.app.add_middleware(_StreamingSafeGZipMiddleware)

    async def _security_headers(self, request: Request, call_next: Any) -> Response:
        unlock = request.method == "POST" and request.url.path == "/api/v1/share/unlock"
        if self.profile == "shared" and request.method not in {"GET", "HEAD"} and not unlock:
            response: Response = JSONResponse(
                {"error": "shared dashboard is read-only"},
                status_code=405,
                headers={"Allow": "GET, HEAD"},
            )
        else:
            response = await call_next(request)
        if request.url.path.startswith("/assets/") and response.status_code == 200:
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        elif request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "private, no-store"
        elif (
            request.url.path == "/"
            or request.url.path.endswith(".html")
        ) and response.status_code == 200:
            response.headers["Cache-Control"] = "no-cache"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "base-uri 'none'; "
            "object-src 'none'; "
            "frame-ancestors 'none'; "
            "form-action 'self'; "
            "connect-src 'self'; "
            "img-src 'self' blob: data:; "
            "media-src 'self' blob:; "
            "script-src 'self'; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com data:"
        )
        return response

    def _routes(self) -> list[Any]:
        common = [
            Route("/api/v1/ping", self._ping, methods=["GET"]),
            Route("/api/v1/bootstrap", self._bootstrap, methods=["GET"]),
            Route("/api/v1/status", self._status, methods=["GET"]),
            Route("/api/v1/attendance/history", self._attendance_history, methods=["GET"]),
            Route("/api/v1/attendance/calendar", self._attendance_calendar, methods=["GET"]),
            Route("/api/v1/attendance/unnamed", self._attendance_unnamed, methods=["GET"]),
            Route("/api/v1/attendance", self._attendance, methods=["GET"]),
            Route("/api/v1/recordings/calendar", self._recordings_calendar, methods=["GET"]),
            Route("/api/v1/recordings", self._recordings, methods=["GET"]),
            Route("/api/v1/recordings/locate", self._recording_locate, methods=["GET"]),
            Route(
                "/api/v1/recordings/{session_id:str}/frame/{slot_id:str}",
                self._recording_frame,
                methods=["GET"],
            ),
            Route("/api/v1/stream/{slot_id:str}", self._preview_stream, methods=["GET"]),
        ]
        if self.profile == "shared":
            return [
                Route("/share/{token:str}", self._share_exchange, methods=["GET"]),
                Route("/api/v1/share/unlock", self._share_unlock, methods=["POST"]),
                *common,
                Route("/api/v1/{path:path}", self._api_not_found, methods=["GET"]),
                Mount(
                    "/",
                    app=StaticFiles(directory=str(self.dashboard_dir), html=True, check_dir=False),
                    name="dashboard",
                ),
            ]
        return [
            *common,
            Route("/api/v1/room", self._room, methods=["GET"]),
            Route("/api/v1/display", self._display, methods=["GET", "POST"]),
            Route("/api/v1/face-gallery/review", self._face_gallery_review, methods=["GET"]),
            Route(
                "/api/v1/face-gallery/review/action",
                self._face_gallery_review_action,
                methods=["POST"],
            ),
            Route(
                "/api/v1/face-gallery/capture/{capture_id:str}/image",
                self._face_gallery_capture_image,
                methods=["GET"],
            ),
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

    async def _bootstrap(self, request: Request) -> Response:
        authenticated = self._auth_error(request) is None
        initial_status: dict[str, Any] | None = None
        if authenticated:
            try:
                initial_status = await self._load_status_payload()
            except LookupError:
                initial_status = None
        if self.profile == "shared":
            payload: dict[str, Any] = {
                "profile": "shared",
                "authenticated": authenticated,
                "pages": ["health", "attendance", "recordings"],
                "capabilities": {
                    "live": True,
                    "live_overlays": False,
                    "recording_overlays": True,
                    "recording_identity_edit": False,
                    "storage_details": False,
                    "lcd": False,
                    "service_control": False,
                },
            }
            if initial_status is not None:
                payload["initial_status"] = initial_status
            return self._json(payload)
        payload = {
            "profile": "operator",
            "authenticated": authenticated,
            "pages": [
                "health",
                "cameras",
                "room",
                "attendance",
                "recordings",
                "enrollment",
                "profiles",
            ],
            "capabilities": {
                "live": True,
                "live_overlays": True,
                "recording_overlays": True,
                "recording_identity_edit": True,
                "storage_details": True,
                "lcd": True,
                "service_control": True,
            },
        }
        if initial_status is not None:
            payload["initial_status"] = initial_status
        return self._json(payload)

    def _set_shared_cookie(self, response: Response, token: str) -> Response:
        response.set_cookie(
            COOKIE_NAME,
            token,
            httponly=True,
            secure=True,
            samesite="strict",
            path="/",
            max_age=VIEWER_SESSION_SECONDS,
        )
        response.headers["Cache-Control"] = "no-store"
        return response

    async def _share_unlock(self, request: Request) -> Response:
        """Exchange the operator-issued PIN without putting it in URLs or logs."""
        if request.headers.get("sec-fetch-site", "same-origin") != "same-origin":
            return self._json({"error": "forbidden"}, status_code=403)
        origin = request.headers.get("origin")
        if origin:
            from urllib.parse import urlsplit

            parsed = urlsplit(origin)
            if (
                parsed.scheme not in {"http", "https"}
                or parsed.netloc != request.headers.get("host", "")
                or parsed.path or parsed.query or parsed.fragment
            ):
                return self._json({"error": "forbidden"}, status_code=403)
        if request.headers.get("content-type", "").split(";", 1)[0].lower() != "application/json":
            return self._json({"error": "invalid request"}, status_code=400)
        try:
            declared = int(request.headers.get("content-length") or "0")
        except ValueError:
            return self._json({"error": "invalid request"}, status_code=400)
        if declared > 256:
            return self._json({"error": "request too large"}, status_code=413)
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 256:
                return self._json({"error": "request too large"}, status_code=413)
            body.extend(chunk)
        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, ValueError):
            return self._json({"error": "invalid request"}, status_code=400)
        if not isinstance(payload, dict) or set(payload) != {"code"}:
            return self._json({"error": "invalid request"}, status_code=400)
        code = payload["code"]
        if not isinstance(code, str) or len(code) > 128:
            return self._json({"error": "invalid viewing code"}, status_code=401)
        credential, status = await run_in_threadpool(
            self.shared_access.unlock,
            code,
            request.client.host if request.client else "unknown",
        )
        if status == 429:
            response = self._json({"error": "too many attempts; try again later"}, status_code=429)
            response.headers["Retry-After"] = "300"
            return response
        if credential is None:
            return self._json({"error": "invalid viewing code"}, status_code=401)
        return self._set_shared_cookie(self._json({"ok": True}), credential)

    async def _share_exchange(self, request: Request) -> Response:
        token = str(request.path_params.get("token") or "")
        if not self.shared_access.validate(token):
            return self._json({"error": "invalid or revoked share link"}, status_code=404)
        return self._set_shared_cookie(RedirectResponse("/", status_code=303), token)

    async def _ping(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        return self._json({"ok": True})

    async def _api_not_found(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        return self._json({"error": "not found"}, status_code=404)

    def _authorized(self, request: Request) -> bool:
        if self.profile == "shared":
            return self.shared_access.validate(request.cookies.get(COOKIE_NAME, ""))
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

    async def _load_status_payload(self) -> dict[str, Any]:
        assert self.resources is not None
        if self.profile == "shared":
            async def load_shared_status() -> dict[str, Any]:
                raw = await run_in_threadpool(
                    read_status,
                    ipc_dir=self.ipc_dir,
                    max_age_seconds=3.0,
                )
                if raw is None:
                    raise LookupError("engine status unavailable or stale")
                resources = await run_in_threadpool(self.resources.snapshot)
                transport = self.previews.metrics_snapshot()
                recorder = await run_in_threadpool(
                    read_recorder_status,
                    path=self.recorder_status_path,
                    max_age_seconds=5.0,
                )
                return shared_status(
                    raw, resources=resources, transport=transport, recorder=recorder,
                )
            return await self._shared_cache.get(
                "status",
                ttl_seconds=0.5,
                loader=load_shared_status,
            )
        status = await run_in_threadpool(
            read_status,
            ipc_dir=self.ipc_dir,
            max_age_seconds=3.0,
        )
        if status is None:
            raise LookupError("engine status unavailable or stale")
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
        return status

    async def _status(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        try:
            payload = await self._load_status_payload()
        except LookupError as exc:
            return self._json({"error": str(exc)}, status_code=503)
        return self._json(payload)

    async def _display(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        try:
            if request.method == "POST":
                payload = await self._payload(request)
                if set(payload) != {"mode"}:
                    raise ValueError("display request must contain only mode")
                result = await run_in_threadpool(self.display_power.set_mode, payload["mode"])
            else:
                result = await run_in_threadpool(self.display_power.snapshot)
            return self._json(result)
        except ValueError as exc:
            return self._json({"error": str(exc)}, status_code=400)
        except (OSError, RuntimeError) as exc:
            return self._json({"error": str(exc)}, status_code=503)

    async def _room(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        if self.room_controller is None:
            room = {
                "available": False,
                "error": self.room_error or "room control is not configured",
                "ac": {},
                "ac_online": False,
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
                    "ac_online": False,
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

    async def _attendance_history(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        start = request.query_params.get("start", "")
        end = request.query_params.get("end", "")

        async def load() -> dict[str, Any]:
            async with self._shared_history_slots:
                result = await run_in_threadpool(
                    self.attendance_calendar.history, start, end, journal_only=self.profile == "shared",
                )
            return {**result, "revision": _payload_revision(result)}

        try:
            if self.profile == "shared":
                payload = await self._shared_cache.get(
                    ("attendance-history", start, end), ttl_seconds=30, loader=load,
                )
            else:
                payload = await load()
        except ValueError as exc:
            return self._json({"error": str(exc)}, status_code=400)
        if request.query_params.get("revision") == payload["revision"]:
            return self._json({"revision": payload["revision"], "unchanged": True})
        return self._json(payload)

    async def _attendance_calendar(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        month = str(
            request.query_params.get("month")
            or self.recordings.site_day(time.time())[:7]
        )
        requested_revision = str(request.query_params.get("revision") or "").strip()
        try:
            if self.profile == "shared":
                async def load() -> dict[str, Any]:
                    async with self._shared_history_slots:
                        result = await run_in_threadpool(self.attendance_calendar.month, month)
                    return {**result, "revision": _payload_revision(result)}
                payload = await self._shared_cache.get(
                    ("attendance-calendar", month),
                    ttl_seconds=30.0,
                    loader=load,
                )
            else:
                result = await run_in_threadpool(self.attendance_calendar.month, month)
                payload = {**result, "revision": _payload_revision(result)}
        except ValueError as exc:
            return self._json({"error": str(exc)}, status_code=400)
        if requested_revision and requested_revision == str(payload.get("revision") or ""):
            return self._json({
                "available": payload.get("available"),
                "month": payload.get("month"),
                "revision": payload.get("revision"),
                "unchanged": True,
            })
        return self._json(payload)

    async def _shared_crossings(self, day: str) -> tuple[dict[str, Any], dict[str, str]]:
        async def load() -> tuple[dict[str, Any], dict[str, str]]:
            async with self._shared_history_slots:
                return await run_in_threadpool(self.recordings.crossing_index, day)
        return await self._shared_cache.get(
            ("attendance-crossings", day), ttl_seconds=15.0, loader=load,
        )

    async def _attendance(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        day = str(
            request.query_params.get("date")
            or self.recordings.site_day(time.time())
        ).strip()
        requested_revision = str(request.query_params.get("revision") or "").strip()
        try:
            if self.profile == "shared":
                async def load() -> dict[str, Any]:
                    async with self._shared_history_slots:
                        raw = await run_in_threadpool(
                            read_attendance_journal_day,
                            day,
                            path=self.attendance_path,
                        )
                    anonymous, directions = await self._shared_crossings(day)
                    result = shared_attendance({
                        **raw,
                        "recording_available": anonymous["available"],
                        "movement_summary": (
                            movement_summary(directions, raw["events"])
                            if anonymous["available"] and raw["available"] and raw["complete"] else None
                        ),
                    })
                    annotate_visits(result["events"])
                    return {**result, "revision": _payload_revision(result)}
                payload = await self._shared_cache.get(
                    ("attendance", day),
                    ttl_seconds=15.0,
                    loader=load,
                )
            else:
                result = await read_attendance_day(
                    day, path=self.attendance_path, recordings=self.recordings,
                )
                annotate_visits(result["events"])
                payload = {**result, "revision": _payload_revision(result)}
        except ValueError as exc:
            return self._json({"error": str(exc)}, status_code=400)
        if requested_revision and requested_revision == str(payload.get("revision") or ""):
            return self._json({
                "available": payload.get("available"),
                "date": payload.get("date"),
                "revision": payload.get("revision"),
                "unchanged": True,
            })
        return self._json(payload)

    async def _attendance_unnamed(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        day = str(
            request.query_params.get("date")
            or self.recordings.site_day(time.time())
        ).strip()
        requested_revision = str(request.query_params.get("revision") or "").strip()
        try:
            if self.profile == "shared":
                payload, _ = await self._shared_crossings(day)
            else:
                payload = await run_in_threadpool(self.recordings.unnamed_passages, day)
        except ValueError as exc:
            return self._json({"error": str(exc)}, status_code=400)
        if requested_revision and requested_revision == str(payload.get("revision") or ""):
            return self._json({
                "available": payload.get("available"),
                "date": payload.get("date"),
                "revision": payload.get("revision"),
                "unchanged": True,
            })
        return self._json(payload)

    async def _recording_locate(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        try:
            occurred_at = float(request.query_params.get("at") or "nan")
            if not math.isfinite(occurred_at) or occurred_at <= 0.0:
                raise ValueError("at must be a positive epoch timestamp")
            day = self.recordings.site_day(occurred_at)
            gap: dict[str, float] = {}
            options = {"gap": gap} if request.query_params.get("gap") == "1" else {}
            if self.profile == "shared":
                async with self._shared_history_slots:
                    links = await run_in_threadpool(
                        self.recordings.footage_links, day, [occurred_at], **options
                    )
            else:
                links = await run_in_threadpool(
                    self.recordings.footage_links, day, [occurred_at], **options
                )
        except ValueError as exc:
            return self._json({"error": str(exc)}, status_code=400)
        link = links[0] if links else None
        if link is None:
            return self._json({"available": False, **gap})
        return self._json({"available": True, **link})

    async def _recordings(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        day = str(
            request.query_params.get("date")
            or self.recordings.site_day(time.time())
        )
        requested_revision = str(request.query_params.get("revision") or "").strip()
        include_days = str(request.query_params.get("include_days") or "true").lower() != "false"
        review_view = str(request.query_params.get("view") or "").strip().casefold() == "review"
        try:
            if self.profile == "shared" or review_view:
                before = str(request.query_params.get("before") or "").strip()
                focus = str(request.query_params.get("focus") or "").strip()

                async def load_page() -> dict[str, Any]:
                    return await run_in_threadpool(
                        self.recordings.list_day_page,
                        day,
                        before=before,
                        limit=RECORDING_PAGE_SIZE,
                        focus_session=focus,
                        requested_revision=requested_revision,
                    )

                if self.profile == "shared":
                    async def load_shared() -> dict[str, Any]:
                        async with self._shared_history_slots:
                            return shared_recordings(await load_page())

                    payload = await self._shared_cache.get(
                        ("recordings", day, before, focus, requested_revision),
                        ttl_seconds=15.0,
                        loader=load_shared,
                    )
                else:
                    payload = self.recordings.compact_review_catalog(await load_page())
                return self._json(payload)
            payload = await run_in_threadpool(
                self.recordings.list_day,
                day,
                include_days=include_days,
            )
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

    async def _recordings_calendar(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        requested_revision = str(request.query_params.get("revision") or "").strip()
        if self.profile == "shared":
            async def load() -> dict[str, Any]:
                async with self._shared_history_slots:
                    return await run_in_threadpool(
                        self.recordings.day_summaries_payload,
                        requested_revision="",
                    )
            payload = await self._shared_cache.get(
                "recording-calendar",
                ttl_seconds=30.0,
                loader=load,
            )
            if requested_revision and requested_revision == str(payload.get("revision") or ""):
                payload = {
                    "available": payload.get("available"),
                    "revision": payload.get("revision"),
                    "unchanged": True,
                }
        else:
            payload = await run_in_threadpool(
                self.recordings.day_summaries_payload,
                requested_revision=requested_revision,
            )
        return self._json(payload)

    async def _face_gallery_review(self, request: Request) -> Response:
        """Return native candidate faces for explicit visual review."""
        if error := self._auth_error(request):
            return error
        try:
            requested_revision = str(request.query_params.get("revision") or "").strip()
            include_review_groups = (
                str(request.query_params.get("view") or "").strip().casefold()
                != "lifecycle"
            )
            revision = _candidate_review_revision(self.face_candidate_db_path)
            if requested_revision and requested_revision == revision:
                return self._json({
                    "available": self.face_candidate_db_path.is_file(),
                    "revision": revision,
                    "unchanged": True,
                })
            report = await run_in_threadpool(
                candidate_review_payload,
                self.face_candidate_db_path,
                include_review_groups=include_review_groups,
            )
            after_revision = _candidate_review_revision(self.face_candidate_db_path)
            if after_revision != revision:
                report = await run_in_threadpool(
                    candidate_review_payload,
                    self.face_candidate_db_path,
                    include_review_groups=include_review_groups,
                )
                revision = _candidate_review_revision(self.face_candidate_db_path)
            else:
                revision = after_revision
            for raw in report.get("encounters") or []:
                if not isinstance(raw, dict):
                    continue
                for raw_capture in raw.get("captures") or []:
                    if not isinstance(raw_capture, dict):
                        continue
                    capture_id = str(raw_capture.get("capture_id") or "").strip()
                    if capture_id:
                        raw_capture["image_path"] = (
                            f"/api/v1/face-gallery/capture/{capture_id}/image"
                        )
            report["revision"] = revision
            return self._json(report)
        except (OSError, ValueError, sqlite3.Error) as exc:
            return self._json({"error": str(exc)}, status_code=422)

    async def _face_gallery_review_action(self, request: Request) -> Response:
        """Apply one explicit same/different maintenance action."""
        if error := self._auth_error(request):
            return error
        try:
            payload = await self._payload(request)
            action = str(payload.get("action") or "").strip().casefold()
            first = str(payload.get("encounter_id") or "").strip()
            second = str(payload.get("other_encounter_id") or "").strip() or None
            async with self._face_gallery_mutation_lock:
                result = await run_in_threadpool(
                    apply_candidate_review_action,
                    self.face_candidate_db_path,
                    action,
                    first,
                    second,
                    confirmed_encounter_ids=payload.get("confirmed_encounter_ids"),
                )
            return self._json(result)
        except (KeyError, OSError, StopIteration, ValueError, sqlite3.Error) as exc:
            return self._json({"error": str(exc)}, status_code=400)

    async def _face_gallery_capture_image(self, request: Request) -> Response:
        """Return one exact aligned face image; never expose it without auth."""
        if error := self._auth_error(request):
            return error
        capture_id = str(request.path_params.get("capture_id") or "").strip()
        if not capture_id:
            return self._json({"error": "capture_id is required"}, status_code=400)
        try:
            result = await run_in_threadpool(
                candidate_face_image,
                self.face_candidate_db_path,
                capture_id,
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            return self._json({"error": str(exc)}, status_code=422)
        if result is None:
            return self._json({"error": "candidate face not found"}, status_code=404)
        image, sha256 = result
        etag = f'"{sha256}"'
        if request.headers.get("if-none-match") == etag:
            return Response(
                status_code=304,
                headers={
                    "Cache-Control": "private, no-store",
                    "ETag": etag,
                    "X-Content-Type-Options": "nosniff",
                },
            )
        return Response(
            image,
            media_type="image/png",
            headers={
                "Cache-Control": "private, no-store",
                "ETag": etag,
                "X-Content-Type-Options": "nosniff",
            },
        )

    async def _recording_frame(self, request: Request) -> Response:
        if error := self._auth_error(request):
            return error
        session_id = str(request.path_params["session_id"])
        slot_id = str(request.path_params["slot_id"])
        try:
            at_seconds = float(request.query_params.get("at") or "0")
        except ValueError:
            return self._json({"error": "recording time must be numeric"}, status_code=400)
        if not math.isfinite(at_seconds) or at_seconds < 0.0:
            return self._json(
                {"error": "recording time must be finite and non-negative"},
                status_code=400,
            )

        def query_flag(name: str) -> bool:
            return str(request.query_params.get(name) or "0").strip().casefold() in {
                "1", "true", "yes", "on",
            }

        show_boxes = query_flag("boxes")
        show_pose = query_flag("pose")
        show_labels = query_flag("labels")
        try:
            if self.profile == "shared":
                executor = self._shared_frame_executor
                assert executor is not None
                key = (
                    "recording-frame",
                    session_id,
                    slot_id.upper(),
                    round(at_seconds, 3),
                    show_boxes,
                    show_pose,
                    show_labels,
                )

                async def load_frame() -> Any:
                    try:
                        await asyncio.wait_for(
                            self._shared_frame_slots.acquire(),
                            timeout=0.05,
                        )
                    except asyncio.TimeoutError as exc:
                        raise RuntimeError("shared frame queue is busy") from exc
                    try:
                        loop = asyncio.get_running_loop()
                        return await loop.run_in_executor(
                            executor,
                            lambda: self.recordings.frame(
                                session_id,
                                slot_id,
                                at_seconds=at_seconds,
                                show_boxes=show_boxes,
                                show_pose=show_pose,
                                show_labels=show_labels,
                            ),
                        )
                    finally:
                        self._shared_frame_slots.release()

                item = await self._shared_cache.get(
                    key,
                    ttl_seconds=120.0,
                    loader=load_frame,
                )
            else:
                item = await run_in_threadpool(
                    self.recordings.frame,
                    session_id,
                    slot_id,
                    at_seconds=at_seconds,
                    show_boxes=show_boxes,
                    show_pose=show_pose,
                    show_labels=show_labels,
                )
        except ValueError as exc:
            return self._json({"error": str(exc)}, status_code=400)
        except FileNotFoundError as exc:
            return self._json({"error": str(exc)}, status_code=404)
        except RuntimeError as exc:
            if str(exc) == "shared frame queue is busy":
                return self._json(
                    {"error": "recording frame capacity is busy; retry shortly"},
                    status_code=429,
                )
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
        def shared_access_revoked() -> bool:
            return (
                self.profile == "shared"
                and not self.shared_access.validate(request.cookies.get(COOKIE_NAME, ""))
            )

        slot_id = str(request.path_params["slot_id"]).upper()
        if slot_id not in self.previews.slot_ids and slot_id != "TERMINAL":
            return self._json({"error": "unknown preview slot"}, status_code=404)
        if self.profile == "shared":
            if slot_id == "TERMINAL":
                return self._json({"error": "unknown preview slot"}, status_code=404)
            # Mark shared demand before checking diagnostics so operator cannot enable debug IDs mid-stream.
            self.previews.request(slot_id)
            status = await run_in_threadpool(
                read_status,
                ipc_dir=self.ipc_dir,
                max_age_seconds=3.0,
            )
            overlays = (
                status.get("health", {}).get("preview_overlays", {})
                if isinstance(status, dict)
                else {}
            )
            if isinstance(overlays, dict) and overlays.get("diagnostics") is True:
                return self._json(
                    {"error": "live view is temporarily unavailable during operator diagnostics"},
                    status_code=503,
                )
        first_item: EncodedPreview | EncodedVideoFragment | None = None
        deadline = time.monotonic() + 5.0
        while first_item is None:
            if shared_access_revoked():
                return self._json({"error": "unauthorized"}, status_code=401)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return self._json({"error": "preview unavailable"}, status_code=503)
            if slot_id == "TERMINAL":
                first_item = await run_in_threadpool(
                    self.previews.snapshot,
                    slot_id,
                    wait_seconds=min(1.0, remaining),
                )
            else:
                first_item = await run_in_threadpool(
                    self.previews.video_snapshot,
                    slot_id,
                    wait_seconds=min(1.0, remaining),
                )
            if slot_id == "TERMINAL" and first_item is None and self.previews.terminal_error:
                return self._json({"error": "Jetson screen unavailable"}, status_code=503)
        if shared_access_revoked():
            return self._json({"error": "unauthorized"}, status_code=401)
        generation = first_item.generation_key

        def server_stopping() -> bool:
            uvicorn_server = self._uvicorn
            return shared_access_revoked() or self._shutdown_requested.is_set() or (
                uvicorn_server is not None and uvicorn_server.should_exit
            )

        def jpeg_frames():
            sequence: int | None = None
            item = first_item if isinstance(first_item, EncodedPreview) else None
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

        def video_fragments():
            sequence: int | None = None
            item = first_item if isinstance(first_item, EncodedVideoFragment) else None
            init_sent = False
            while not server_stopping():
                if item is None:
                    item = self.previews.video_snapshot(
                        slot_id,
                        after_sequence=sequence,
                        after_generation=generation,
                        wait_seconds=1.0,
                    )
                    continue
                if server_stopping() or item.generation_key != generation:
                    return
                if not init_sent:
                    yield VIDEO_STREAM_HEADER.pack(
                        VIDEO_STREAM_MAGIC,
                        VIDEO_STREAM_VERSION,
                        VIDEO_PACKET_INIT,
                        0,
                        0,
                        0,
                        0,
                        0,
                        len(item.init_segment),
                    ) + item.init_segment
                    init_sent = True
                source_age_ns = max(0, time.monotonic_ns() - item.captured_at_ns)
                yield VIDEO_STREAM_HEADER.pack(
                    VIDEO_STREAM_MAGIC,
                    VIDEO_STREAM_VERSION,
                    VIDEO_PACKET_FRAGMENT,
                    item.sequence,
                    item.frame_index,
                    item.captured_at_ns,
                    source_age_ns,
                    item.frame_count,
                    len(item.fragment),
                ) + item.fragment
                sequence = item.sequence
                item = None

        if slot_id != "TERMINAL":
            return StreamingResponse(
                video_fragments(),
                media_type="application/x-smartcampus-video",
                headers={
                    "Cache-Control": "no-store",
                    "X-SmartCampus-Generation": generation,
                    "X-SmartCampus-Codec": VIDEO_MIME,
                },
            )
        return StreamingResponse(
            jpeg_frames(),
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
            if (
                control_request.action == "preview.overlay.set"
                and str(control_request.params.get("name") or "").casefold() == "diagnostics"
                and control_request.params.get("enabled") is True
                and any(
                    media_consumer_active(self.ipc_dir, f"camera-{slot.lower()}", "shared")
                    for slot in self.previews.slot_ids
                )
            ):
                return self._json(
                    {"error": "diagnostics are unavailable while a shared live viewer is connected"},
                    status_code=409,
                )
            try:
                async def forward_control() -> ControlResponse:
                    return await run_in_threadpool(
                        send_control_request,
                        self.control_path,
                        control_request,
                        timeout=(
                            60.0
                            if control_request.action == "face_gallery.promote"
                            else 35.0
                            if control_request.action.startswith("identity.")
                            else 8.0
                        ),
                    )

                if control_request.action == "face_gallery.promote":
                    async with self._face_gallery_mutation_lock:
                        response = await forward_control()
                else:
                    response = await forward_control()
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
            if "manual_unlocked" in payload:
                raw = payload["manual_unlocked"]
                if raw is not None and not isinstance(raw, bool):
                    raise ValueError("manual_unlocked must be a boolean or null")
                return self._json(await run_in_threadpool(self.door_access.set_manual_state, raw))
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
            self.recordings.list_day_page(day, limit=RECORDING_PAGE_SIZE)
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
        if self.door_access is not None:
            self.door_access.start()
        if self.room_automation is not None:
            self.room_automation.start()
        if self.profile == "operator":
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
            if self.door_access is not None:
                self.door_access.close()
            if self.room_automation is not None:
                self.room_automation.close()
            if self._shared_frame_executor is not None:
                self._shared_frame_executor.shutdown(wait=False, cancel_futures=True)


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
        description="Serve one fixed SmartCampus operator or shared dashboard authority."
    )
    parser.add_argument("--profile", choices=("operator", "shared"), default="operator")
    parser.add_argument("--host", default="tailscale")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--ipc-dir", type=Path, default=default_ipc_dir())
    parser.add_argument("--config", type=Path, default=PRODUCTION_CONFIG_PATH)
    parser.add_argument(
        "--face-candidate-db",
        type=Path,
        default=DEFAULT_FACE_CANDIDATE_DB,
    )
    parser.add_argument("--token", default=os.environ.get("SMARTCAMPUS_REMOTE_TOKEN", ""))
    parser.add_argument(
        "--shared-access-path",
        type=Path,
        default=DEFAULT_ACCESS_PATH,
    )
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
        token=args.token,
        production_config_path=args.config.expanduser(),
        face_candidate_db_path=args.face_candidate_db.expanduser(),
        attendance_path=args.attendance_path.expanduser(),
        tuya_env_file=args.tuya_env_file.expanduser(),
        room_automation_path=args.room_automation_path.expanduser(),
        door_access_path=args.door_access_path.expanduser(),
        profile=args.profile,
        shared_access_path=args.shared_access_path.expanduser(),
    )
    print(
        f"SmartCampus {args.profile} dashboard listening on http://{host}:{args.port}",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
