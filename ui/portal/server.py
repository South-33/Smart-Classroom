from __future__ import annotations

import argparse
import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import socket
import time
from typing import Any, Awaitable, Callable, Hashable, Mapping, TypeVar

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
import uvicorn

from jetson.deploy.record_engine_health import default_output_path as default_telemetry_path
from pipeline.attendance.store import default_attendance_path, read_attendance_day
from pipeline.recording.library import RecordingFrame, RecordingLibrary
from pipeline.recording.status import default_recorder_status_path, read_recorder_status


DEFAULT_PORT = 8766
MAX_TELEMETRY_TAIL_BYTES = 512 * 1024
FRAME_QUEUE_LIMIT = 8
RECORDING_PAGE_SIZE = 24
ARCHIVE_QUERY_CONCURRENCY = 2
HEALTH_CACHE_SECONDS = 10.0
METADATA_CACHE_SECONDS = 30.0
_T = TypeVar("_T")


class PortalBusy(RuntimeError):
    pass


class _AsyncTtlLru:
    """Small shared cache that coalesces concurrent loads for the same key."""

    def __init__(self, max_entries: int) -> None:
        self.max_entries = max(1, int(max_entries))
        self._values: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()
        self._inflight: dict[Hashable, asyncio.Task[Any]] = {}
        self._lock = asyncio.Lock()

    async def get(
        self,
        key: Hashable,
        *,
        ttl_seconds: float,
        loader: Callable[[], Awaitable[_T]],
    ) -> _T:
        now = time.monotonic()
        async with self._lock:
            cached = self._values.get(key)
            if cached is not None and cached[0] > now:
                self._values.move_to_end(key)
                return cached[1]
            if cached is not None:
                self._values.pop(key, None)
            task = self._inflight.get(key)
            if task is None:
                task = asyncio.create_task(
                    self._load_and_store(key, ttl_seconds=max(0.0, ttl_seconds), loader=loader)
                )
                self._inflight[key] = task
        return await asyncio.shield(task)

    async def _load_and_store(
        self,
        key: Hashable,
        *,
        ttl_seconds: float,
        loader: Callable[[], Awaitable[_T]],
    ) -> _T:
        try:
            value = await loader()
        except BaseException:
            async with self._lock:
                self._inflight.pop(key, None)
            raise
        async with self._lock:
            self._inflight.pop(key, None)
            self._values[key] = (time.monotonic() + ttl_seconds, value)
            self._values.move_to_end(key)
            while len(self._values) > self.max_entries:
                self._values.popitem(last=False)
        return value

def _number(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _latest_jsonl_record(path: Path) -> tuple[dict[str, Any] | None, float | None]:
    try:
        stat = path.stat()
        with path.open("rb") as stream:
            size = stat.st_size
            stream.seek(max(0, size - MAX_TELEMETRY_TAIL_BYTES))
            chunk = stream.read()
    except OSError:
        return None, None
    for raw_line in reversed(chunk.splitlines()):
        if not raw_line.strip():
            continue
        try:
            payload = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, TypeError):
            continue
        if isinstance(payload, dict):
            return payload, max(0.0, time.time() - stat.st_mtime)
    return None, max(0.0, time.time() - stat.st_mtime)


def _safe_recorder_status(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    status = _mapping(raw)
    retention = _mapping(status.get("retention"))
    mode = str(status.get("mode") or "").strip()
    return {
        "available": bool(status),
        "mode": mode or None,
        "recording": mode not in {"", "idle", "stopped", "disabled"},
        "effective_fps": _number(status.get("effective_fps")),
        "writer_drops": _number(status.get("writer_drops")),
        "health_allowed": (
            status.get("health_allowed")
            if isinstance(status.get("health_allowed"), bool)
            else None
        ),
        "health_reasons": [
            str(value)
            for value in status.get("health_reasons") or []
            if str(value).strip()
        ],
        "error_present": bool(status.get("last_error")),
        "age_seconds": _number(status.get("age_seconds")),
        "storage": {
            "disk_free_bytes": _number(retention.get("disk_free_bytes")),
            "disk_total_bytes": _number(retention.get("disk_total_bytes")),
            "reserve_bytes": _number(retention.get("reserve_bytes")),
        },
    }


def _safe_health(
    raw: Mapping[str, Any] | None,
    telemetry_age_seconds: float | None,
    recorder: Mapping[str, Any] | None,
) -> dict[str, Any]:
    record = _mapping(raw)
    status = _mapping(record.get("status"))
    engine = _mapping(record.get("engine"))
    resources = _mapping(record.get("resources"))
    streams = _mapping(record.get("streams"))

    def camera(slot: str) -> dict[str, Any]:
        item = _mapping(streams.get(slot))
        return {
            "processed_fps": _number(item.get("processed_fps_2s")),
            "capture_fps": _number(item.get("capture_fps_2s")),
            "latest_frame_age_ms": _number(item.get("latest_frame_age_ms")),
        }

    source_fresh = status.get("availability") == "fresh"
    transport_fresh = telemetry_age_seconds is not None and telemetry_age_seconds <= 30.0
    recorder_status = _safe_recorder_status(recorder)
    fresh = bool(record) and source_fresh and transport_fresh
    healthy = (
        fresh
        and engine.get("state") == "running"
        and not bool(engine.get("error_present"))
        and recorder_status["available"]
        and recorder_status["health_allowed"] is not False
        and not recorder_status["error_present"]
    )
    return {
        "available": bool(record),
        "fresh": fresh,
        "healthy": healthy,
        "measured_at": str(record.get("recorded_at_utc") or "") or None,
        "telemetry_age_seconds": telemetry_age_seconds,
        "engine": {
            "state": str(engine.get("state") or "") or None,
            "uptime_seconds": _number(engine.get("uptime_seconds")),
            "error_present": bool(engine.get("error_present")),
        },
        "cameras": {"A": camera("A"), "B": camera("B")},
        "resources": {
            "memory_available_bytes": _number(resources.get("memory_available_bytes")),
            "cpu_temp_c": _number(resources.get("cpu_temp_c")),
            "gpu_temp_c": _number(resources.get("gpu_temp_c")),
            "board_power_w": _number(resources.get("board_power_w")),
        },
        "recorder": recorder_status,
    }


def _safe_attendance(payload: Mapping[str, Any]) -> dict[str, Any]:
    people: dict[str, dict[str, Any]] = {}
    for raw in payload.get("events") or []:
        if not isinstance(raw, Mapping):
            continue
        label = str(raw.get("identity_label") or "").strip()
        occurred_at = _number(raw.get("occurred_at"))
        if not label or label.casefold().startswith("unknown") or occurred_at is None:
            continue
        link = None
        session_id = str(raw.get("recording_session_id") or "").strip()
        recording_at = _number(raw.get("recording_at_seconds"))
        if session_id and recording_at is not None:
            link = {"session_id": session_id, "at_seconds": recording_at}
        current = people.get(label)
        if current is None:
            people[label] = {
                "label": label,
                "first_seen": occurred_at,
                "last_seen": occurred_at,
                "observations": 1,
                "first_recording": link,
                "last_recording": link,
            }
            continue
        current["observations"] += 1
        if occurred_at < current["first_seen"]:
            current["first_seen"] = occurred_at
            current["first_recording"] = link
        if occurred_at > current["last_seen"]:
            current["last_seen"] = occurred_at
            current["last_recording"] = link
    movement = _mapping(payload.get("movement_summary"))
    return {
        "available": bool(payload.get("available")),
        "date": str(payload.get("date") or ""),
        "complete": bool(payload.get("journal_complete")) and bool(
            payload.get("recording_available")
        ),
        "people": sorted(people.values(), key=lambda item: (item["first_seen"], item["label"])),
        "movement": {
            "entries": int(movement.get("entries") or 0),
            "exits": int(movement.get("exits") or 0),
            "needs_review": int(movement.get("needs_review") or 0),
        },
        **({"error": str(payload.get("error"))} if payload.get("error") else {}),
    }


def _safe_recording(raw: Mapping[str, Any]) -> dict[str, Any]:
    videos = _mapping(raw.get("videos"))
    review_at_seconds = next(
        (
            value
            for event in raw.get("passage_events") or []
            if isinstance(event, Mapping)
            and (value := _number(event.get("at_seconds"))) is not None
        ),
        None,
    )
    return {
        "session_id": str(raw.get("session_id") or ""),
        "started_at": raw.get("started_at"),
        "duration_seconds": _number(raw.get("duration_seconds")),
        "timing_quality": str(raw.get("timing_quality") or "") or None,
        "known_labels": [
            str(value) for value in raw.get("known_labels") or [] if str(value).strip()
        ],
        "entries": int(raw.get("entries") or 0),
        "exits": int(raw.get("exits") or 0),
        "unconfirmed_passages": int(raw.get("unconfirmed_passages") or 0),
        "review_at_seconds": review_at_seconds,
        "videos": {slot: bool(videos.get(slot)) for slot in ("A", "B")},
    }


def _safe_recordings(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "available": bool(payload.get("available")),
        "date": str(payload.get("date") or ""),
        "recordings": [
            _safe_recording(value)
            for value in payload.get("recordings") or []
            if isinstance(value, Mapping)
        ],
        "next_before": (
            str(payload.get("next_before"))
            if payload.get("next_before") not in (None, "")
            else None
        ),
        **({"error": str(payload.get("error"))} if payload.get("error") else {}),
    }


class _ServerHandle:
    def __init__(self, owner: "PortalServer", server_port: int) -> None:
        self._owner = owner
        self.server_port = int(server_port)

    def shutdown(self) -> None:
        self._owner.shutdown(force=True)


class PortalServer:
    def __init__(
        self,
        *,
        port: int = DEFAULT_PORT,
        attendance_path: Path | None = None,
        recordings_root: Path | None = None,
        recorder_status_path: Path | None = None,
        telemetry_path: Path | None = None,
        portal_dir: Path | None = None,
    ) -> None:
        self.attendance_path = (
            default_attendance_path() if attendance_path is None else Path(attendance_path)
        )
        self.recorder_status_path = (
            default_recorder_status_path()
            if recorder_status_path is None
            else Path(recorder_status_path)
        )
        self.telemetry_path = (
            default_telemetry_path() if telemetry_path is None else Path(telemetry_path)
        )
        self.portal_dir = Path(portal_dir or "ui/portal/dist")
        self.recordings = RecordingLibrary(
            root=recordings_root,
            recorder_status_path=self.recorder_status_path,
            attendance_path=self.attendance_path,
        )
        self._metadata_cache = _AsyncTtlLru(max_entries=32)
        self._frame_cache = _AsyncTtlLru(max_entries=64)
        self._archive_slots = asyncio.Semaphore(ARCHIVE_QUERY_CONCURRENCY)
        self._frame_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="smartcampus-portal-frame",
        )
        self._frame_slots = asyncio.Semaphore(FRAME_QUEUE_LIMIT)
        self._uvicorn: uvicorn.Server | None = None
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind(("127.0.0.1", int(port)))
        self._socket.listen(64)
        self.httpd = _ServerHandle(self, self._socket.getsockname()[1])
        self.app = Starlette(routes=self._routes())
        self.app.add_middleware(BaseHTTPMiddleware, dispatch=self._guard_and_headers)

    async def _guard_and_headers(self, request: Request, call_next: Any) -> Response:
        if request.method not in {"GET", "HEAD"}:
            response: Response = JSONResponse(
                {"error": "stakeholder portal is read-only"},
                status_code=405,
                headers={"Allow": "GET, HEAD"},
            )
        else:
            response = await call_next(request)
        path = request.url.path
        if path.startswith("/assets/") and response.status_code == 200:
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        elif path.startswith("/api/"):
            response.headers["Cache-Control"] = "private, no-store"
        else:
            response.headers["Cache-Control"] = "no-cache"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; base-uri 'none'; object-src 'none'; "
            "frame-ancestors 'none'; form-action 'none'; connect-src 'self'; "
            "img-src 'self' blob: data:; script-src 'self'; style-src 'self'; font-src 'self'"
        )
        return response

    def _routes(self) -> list[Any]:
        return [
            Route("/api/v1/health", self._health, methods=["GET"]),
            Route("/api/v1/attendance", self._attendance, methods=["GET"]),
            Route("/api/v1/recordings", self._recordings, methods=["GET"]),
            Route(
                "/api/v1/recordings/{session_id:str}/frame/{slot_id:str}",
                self._recording_frame,
                methods=["GET"],
            ),
            Route(
                "/api/v1/recordings/{session_id:str}",
                self._recording_item,
                methods=["GET"],
            ),
            Route("/api/v1/{path:path}", self._api_not_found, methods=["GET"]),
            Mount(
                "/",
                app=StaticFiles(directory=str(self.portal_dir), html=True, check_dir=False),
                name="portal",
            ),
        ]

    @staticmethod
    def _json(payload: Mapping[str, Any], *, status_code: int = 200) -> JSONResponse:
        return JSONResponse(dict(payload), status_code=status_code)

    async def _health(self, _request: Request) -> Response:
        async def load() -> dict[str, Any]:
            record, age = await run_in_threadpool(_latest_jsonl_record, self.telemetry_path)
            recorder = await run_in_threadpool(
                read_recorder_status,
                path=self.recorder_status_path,
                max_age_seconds=None,
            )
            return _safe_health(record, age, recorder)

        payload = await self._metadata_cache.get(
            "health",
            ttl_seconds=HEALTH_CACHE_SECONDS,
            loader=load,
        )
        return self._json(payload)

    async def _attendance(self, request: Request) -> Response:
        day = str(
            request.query_params.get("date") or self.recordings.site_day(time.time())
        ).strip()

        async def load() -> dict[str, Any]:
            async with self._archive_slots:
                payload = await read_attendance_day(
                    day,
                    path=self.attendance_path,
                    recordings=self.recordings,
                )
                return _safe_attendance(payload)

        try:
            payload = await self._metadata_cache.get(
                ("attendance", day), ttl_seconds=METADATA_CACHE_SECONDS, loader=load
            )
        except ValueError as exc:
            return self._json({"error": str(exc)}, status_code=400)
        return self._json(payload)

    async def _recordings(self, request: Request) -> Response:
        day = str(
            request.query_params.get("date") or self.recordings.site_day(time.time())
        ).strip()
        before = str(request.query_params.get("before") or "").strip()

        async def load() -> dict[str, Any]:
            async with self._archive_slots:
                payload = await run_in_threadpool(
                    self.recordings.list_day_page,
                    day,
                    before=before,
                    limit=RECORDING_PAGE_SIZE,
                )
                return _safe_recordings(payload)

        try:
            payload = await self._metadata_cache.get(
                ("recordings", day, before),
                ttl_seconds=METADATA_CACHE_SECONDS,
                loader=load,
            )
        except ValueError as exc:
            return self._json({"error": str(exc)}, status_code=400)
        return self._json(payload)

    async def _recording_item(self, request: Request) -> Response:
        session_id = str(request.path_params.get("session_id") or "").strip()

        async def load() -> dict[str, Any]:
            async with self._archive_slots:
                item = await run_in_threadpool(self.recordings.recording_item, session_id)
                return _safe_recording(item)

        try:
            payload = await self._metadata_cache.get(
                ("recording", session_id),
                ttl_seconds=METADATA_CACHE_SECONDS,
                loader=load,
            )
        except ValueError as exc:
            return self._json({"error": str(exc)}, status_code=400)
        except FileNotFoundError:
            return self._json({"error": "recording not found"}, status_code=404)
        return self._json(payload)

    async def _decode_frame(
        self,
        session_id: str,
        slot_id: str,
        at_seconds: float,
    ) -> RecordingFrame:
        try:
            await asyncio.wait_for(self._frame_slots.acquire(), timeout=0.05)
        except TimeoutError as exc:
            raise PortalBusy("recording review is busy") from exc
        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                self._frame_executor,
                lambda: self.recordings.frame(
                    session_id,
                    slot_id,
                    at_seconds=at_seconds,
                    show_boxes=False,
                    show_pose=False,
                    show_labels=False,
                ),
            )
        finally:
            self._frame_slots.release()

    async def _recording_frame(self, request: Request) -> Response:
        session_id = str(request.path_params.get("session_id") or "")
        slot_id = str(request.path_params.get("slot_id") or "").upper()
        try:
            at_seconds = float(request.query_params.get("at") or "0")
        except ValueError:
            return self._json({"error": "recording time must be numeric"}, status_code=400)
        if not math.isfinite(at_seconds) or at_seconds < 0.0:
            return self._json(
                {"error": "recording time must be a finite non-negative number"},
                status_code=400,
            )
        cache_key = ("frame", session_id, slot_id, round(at_seconds, 3))
        try:
            item = await self._frame_cache.get(
                cache_key,
                ttl_seconds=120.0,
                loader=lambda: self._decode_frame(session_id, slot_id, at_seconds),
            )
        except PortalBusy:
            return JSONResponse(
                {"error": "recording review is busy; retry shortly"},
                status_code=429,
                headers={"Retry-After": "1"},
            )
        except ValueError as exc:
            return self._json({"error": str(exc)}, status_code=400)
        except FileNotFoundError:
            return self._json({"error": "recording frame not found"}, status_code=404)
        except RuntimeError:
            return self._json({"error": "recording frame unavailable"}, status_code=422)
        return Response(
            item.jpeg,
            media_type="image/jpeg",
            headers={
                "Cache-Control": "private, no-store",
                "X-SmartCampus-At-Seconds": f"{item.at_seconds:.6f}",
                "X-SmartCampus-Duration-Seconds": f"{item.duration_seconds:.6f}",
            },
        )

    async def _api_not_found(self, _request: Request) -> Response:
        return self._json({"error": "not found"}, status_code=404)

    def serve_forever(self) -> None:
        config = uvicorn.Config(
            self.app,
            log_level="warning",
            lifespan="off",
            timeout_keep_alive=5,
        )
        server = uvicorn.Server(config)
        self._uvicorn = server
        try:
            server.run(sockets=[self._socket])
        finally:
            self._frame_executor.shutdown(wait=True, cancel_futures=True)
            self.recordings.close()
            self._uvicorn = None
            try:
                self._socket.close()
            except OSError:
                pass

    def shutdown(self, *, force: bool = False) -> None:
        if self._uvicorn is not None:
            self._uvicorn.should_exit = True
            if force:
                self._uvicorn.force_exit = True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Serve the localhost-only SmartCampus stakeholder portal."
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--attendance-path", type=Path, default=default_attendance_path())
    parser.add_argument(
        "--recorder-status-path",
        type=Path,
        default=default_recorder_status_path(),
    )
    parser.add_argument("--telemetry-path", type=Path, default=default_telemetry_path())
    args = parser.parse_args()
    server = PortalServer(
        port=args.port,
        attendance_path=args.attendance_path.expanduser(),
        recorder_status_path=args.recorder_status_path.expanduser(),
        telemetry_path=args.telemetry_path.expanduser(),
    )
    print(
        f"SmartCampus stakeholder portal listening on http://127.0.0.1:{server.httpd.server_port}",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
