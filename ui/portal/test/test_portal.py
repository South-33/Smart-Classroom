from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import threading
import time

from pipeline.recording.library import RecordingFrame
from ui.portal import server as portal_owner
from ui.portal.server import PortalServer, _safe_attendance, _safe_recordings


def _request(port: int, method: str, path: str) -> tuple[int, dict[str, str], bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path)
        response = connection.getresponse()
        return response.status, {key.lower(): value for key, value in response.getheaders()}, response.read()
    finally:
        connection.close()


def _start(server: PortalServer) -> threading.Thread:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        try:
            status, _headers, _body = _request(
                server.httpd.server_port,
                "GET",
                "/",
            )
        except OSError:
            time.sleep(0.02)
            continue
        if status == 200:
            return thread
    raise AssertionError("portal did not start")


def _portal(tmp_path: Path) -> PortalServer:
    portal_dir = tmp_path / "dist"
    portal_dir.mkdir()
    (portal_dir / "index.html").write_text("<p>portal</p>", encoding="utf-8")
    return PortalServer(
        port=0,
        attendance_path=tmp_path / "attendance.sqlite3",
        recordings_root=tmp_path / "recordings",
        recorder_status_path=tmp_path / "recorder.json",
        telemetry_path=tmp_path / "telemetry.jsonl",
        portal_dir=portal_dir,
    )


def test_portal_is_loopback_only_and_rejects_every_mutating_method(tmp_path) -> None:
    server = _portal(tmp_path)
    assert server._socket.getsockname()[0] == "127.0.0.1"
    thread = _start(server)
    try:
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            status, headers, body = _request(
                server.httpd.server_port,
                method,
                "/api/v1/health",
            )
            assert status == 405
            assert headers["allow"] == "GET, HEAD"
            assert json.loads(body) == {"error": "stakeholder portal is read-only"}

        status, headers, _body = _request(server.httpd.server_port, "GET", "/")
        assert status == 200
        assert headers["x-frame-options"] == "DENY"
        assert "form-action 'none'" in headers["content-security-policy"]
        assert "data:" not in headers["content-security-policy"]
    finally:
        server.shutdown()
        thread.join(timeout=3)
        assert not thread.is_alive()


def test_health_api_is_an_allowlisted_projection(tmp_path) -> None:
    telemetry = tmp_path / "telemetry.jsonl"
    telemetry.write_text(
        json.dumps(
            {
                "recorded_at_utc": "2026-10-27T12:00:00.000+00:00",
                "status": {"availability": "fresh"},
                "engine": {
                    "state": "running",
                    "uptime_seconds": 90,
                    "error_present": False,
                    "config_sha256": "must-not-leak",
                    "run_id": "must-not-leak",
                },
                "resources": {
                    "memory_available_bytes": 2_000_000_000,
                    "cpu_temp_c": float("nan"),
                    "gpu_temp_c": 49.0,
                    "board_power_w": 13.4,
                    "pytorch_cuda_allocated_bytes": 123,
                },
                "streams": {
                    "A": {
                        "processed_fps_2s": 29.5,
                        "capture_fps_2s": 30.0,
                        "latest_frame_age_ms": 12.0,
                        "exposure": {"error": "must-not-leak"},
                    },
                    "B": {
                        "processed_fps_2s": 28.5,
                        "capture_fps_2s": 30.0,
                        "latest_frame_age_ms": 15.0,
                    },
                },
                "pipeline": {"face_gallery": {"pending": 3}},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    recorder = tmp_path / "recorder.json"
    recorder.write_text(
        json.dumps(
            {
                "mode": "background",
                "effective_fps": 2.0,
                "writer_drops": 0,
                "health_allowed": True,
                "health_reasons": [],
                "last_error": None,
                "root": "/secret/archive/path",
                "settings": {"secret": "must-not-leak"},
                "retention": {
                    "disk_free_bytes": 1000,
                    "disk_total_bytes": 2000,
                    "reserve_bytes": 500,
                },
            }
        ),
        encoding="utf-8",
    )
    server = _portal(tmp_path)
    thread = _start(server)
    try:
        status, _headers, body = _request(server.httpd.server_port, "GET", "/api/v1/health")
        assert status == 200
        payload = json.loads(body)
        serialized = json.dumps(payload)
        assert payload["healthy"] is True
        assert payload["cameras"]["A"]["processed_fps"] == 29.5
        assert payload["resources"]["cpu_temp_c"] is None
        assert payload["recorder"]["storage"]["disk_total_bytes"] == 2000
        for forbidden in (
            "engine",
            "telemetry_age_seconds",
            "memory_available_bytes",
            "capture_fps",
            "writer_drops",
            "health_reasons",
            "reserve_bytes",
            "config_sha256",
            "run_id",
            "pytorch_cuda_allocated_bytes",
            "face_gallery",
            "/secret/archive/path",
            "must-not-leak",
        ):
            assert forbidden not in serialized
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_attendance_projection_aggregates_people_and_drops_internal_evidence() -> None:
    payload = _safe_attendance(
        {
            "available": True,
            "date": "2026-10-27",
            "journal_complete": True,
            "recording_available": True,
            "events": [
                {
                    "identity_label": "Alice",
                    "occurred_at": 100.0,
                    "event_id": "private-event-id",
                    "track_id": 44,
                    "confidence": 0.98,
                    "recording_session_id": "session-1",
                    "recording_at_seconds": 1.5,
                },
                {
                    "identity_label": "Alice",
                    "occurred_at": 140.0,
                    "event_id": "private-event-id-2",
                    "track_id": 99,
                },
                {"identity_label": "unknown:1", "occurred_at": 150.0},
            ],
            "movement_summary": {"entries": 1, "exits": 0, "needs_review": 0},
        }
    )
    assert payload["people"] == [
        {
            "label": "Alice",
            "first_seen": 100.0,
            "last_seen": 140.0,
            "observations": 2,
        }
    ]
    serialized = json.dumps(payload)
    assert "private-event-id" not in serialized
    assert "track_id" not in serialized
    assert "confidence" not in serialized
    assert "recording_session_id" not in serialized


def test_recording_projection_omits_internal_metadata() -> None:
    payload = _safe_recordings(
        {
            "available": True,
            "date": "2026-10-27",
            "recordings": [
                {
                    "session_id": "session-1",
                    "state": "complete",
                    "started_at": "2026-10-27T01:00:00+00:00",
                    "duration_seconds": 10.0,
                    "timing_quality": "exact",
                    "known_labels": ["Alice"],
                    "known_count": 1,
                    "unknown_track_count": 0,
                    "peak_people": 1,
                    "entries": 1,
                    "exits": 0,
                    "unconfirmed_passages": 0,
                    "passage_events": [
                        {
                            "event_id": "private-id",
                            "direction": "entry",
                            "status": "confirmed",
                            "identity_label": "Alice",
                            "identity_source": "private-source",
                            "confidence": 0.99,
                            "at_seconds": 2.5,
                        }
                    ],
                    "videos": {"A": True, "B": False},
                    "playable": True,
                    "retention_class": "private",
                    "health_reasons": ["private"],
                }
            ],
        }
    )
    serialized = json.dumps(payload)
    assert payload["recordings"][0]["known_labels"] == ["Alice"]
    assert payload["recordings"][0]["review_at_seconds"] == 2.5
    for forbidden in (
        "event_id",
        "identity_source",
        "confidence",
        "passage_events",
        "unknown_track_count",
        "peak_people",
        "retention_class",
        "health_reasons",
    ):
        assert forbidden not in serialized


def test_concurrent_identical_frame_requests_share_one_decode(tmp_path, monkeypatch) -> None:
    server = _portal(tmp_path)
    calls = 0
    call_lock = threading.Lock()

    def fake_frame(*_args, **_kwargs) -> RecordingFrame:
        nonlocal calls
        with call_lock:
            calls += 1
        time.sleep(0.08)
        return RecordingFrame(
            jpeg=b"\xff\xd8\xff\xd9",
            at_seconds=1.25,
            duration_seconds=10.0,
            source_fps=4.0,
            width=64,
            height=48,
            track_count=0,
            sample_index=5,
            encoded_at_seconds=1.25,
            camera_at_seconds=1.25,
            pair_skew_ms=0.0,
            timing_quality="exact",
        )

    monkeypatch.setattr(server.recordings, "frame", fake_frame)
    thread = _start(server)
    try:
        path = "/api/v1/recordings/session-1/frame/A?at=1.250"
        with ThreadPoolExecutor(max_workers=12) as executor:
            results = list(
                executor.map(
                    lambda _index: _request(server.httpd.server_port, "GET", path),
                    range(12),
                )
            )
        assert [status for status, _headers, _body in results] == [200] * 12
        assert calls == 1
        assert all(body == b"\xff\xd8\xff\xd9" for _status, _headers, body in results)
        assert all(
            headers["cache-control"] == "private, no-store"
            for _status, headers, _body in results
        )
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_concurrent_health_requests_share_one_source_read(tmp_path, monkeypatch) -> None:
    server = _portal(tmp_path)
    calls = 0
    call_lock = threading.Lock()

    def fake_telemetry(_path: Path):
        nonlocal calls
        with call_lock:
            calls += 1
        time.sleep(0.05)
        return (
            {
                "recorded_at_utc": "2026-10-27T12:00:00.000+00:00",
                "status": {"availability": "fresh"},
                "engine": {
                    "state": "running",
                    "uptime_seconds": 90,
                    "error_present": False,
                },
                "resources": {},
                "streams": {},
            },
            0.1,
        )

    monkeypatch.setattr(portal_owner, "_latest_jsonl_record", fake_telemetry)
    monkeypatch.setattr(
        portal_owner,
        "read_recorder_status",
        lambda **_kwargs: {
            "mode": "background",
            "health_allowed": True,
            "last_error": None,
        },
    )
    thread = _start(server)
    try:
        with ThreadPoolExecutor(max_workers=24) as executor:
            results = list(
                executor.map(
                    lambda _index: _request(server.httpd.server_port, "GET", "/api/v1/health"),
                    range(48),
                )
            )
        assert [status for status, _headers, _body in results] == [200] * 48
        assert calls == 1
        assert all(json.loads(body)["healthy"] is True for _status, _headers, body in results)
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_concurrent_attendance_requests_share_one_journal_read(tmp_path, monkeypatch) -> None:
    server = _portal(tmp_path)
    calls = 0
    call_lock = threading.Lock()

    def fake_journal(day: str, *, path: Path) -> dict:
        nonlocal calls
        assert day == "2026-10-27"
        assert path == server.attendance_path
        with call_lock:
            calls += 1
        time.sleep(0.05)
        return {
            "available": True,
            "date": day,
            "complete": True,
            "events": [
                {
                    "identity_label": "Alice",
                    "occurred_at": 100.0,
                    "kind": "seen_inside",
                }
            ],
        }

    monkeypatch.setattr(portal_owner, "read_attendance_journal_day", fake_journal)
    monkeypatch.setattr(
        server.recordings,
        "attendance_evidence",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("stakeholder attendance must not scan recording evidence")
        ),
    )
    thread = _start(server)
    try:
        path = "/api/v1/attendance?date=2026-10-27"
        with ThreadPoolExecutor(max_workers=24) as executor:
            results = list(
                executor.map(
                    lambda _index: _request(server.httpd.server_port, "GET", path),
                    range(48),
                )
            )
        assert [status for status, _headers, _body in results] == [200] * 48
        assert calls == 1
        assert all(
            json.loads(body)["people"][0]["label"] == "Alice"
            for _status, _headers, body in results
        )
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_distinct_history_queries_never_fan_out_beyond_two_disk_reads(
    tmp_path,
    monkeypatch,
) -> None:
    server = _portal(tmp_path)
    active = 0
    peak = 0
    state_lock = threading.Lock()

    def fake_list_day_page(day: str, *, before: str = "", limit: int = 24):
        nonlocal active, peak
        assert before == ""
        assert limit == 24
        with state_lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.06)
            return {"available": True, "date": day, "recordings": [], "next_before": None}
        finally:
            with state_lock:
                active -= 1

    def fake_journal(day: str, *, path: Path) -> dict:
        nonlocal active, peak
        assert path == server.attendance_path
        with state_lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.06)
            return {"available": True, "date": day, "complete": True, "events": []}
        finally:
            with state_lock:
                active -= 1

    monkeypatch.setattr(server.recordings, "list_day_page", fake_list_day_page)
    monkeypatch.setattr(portal_owner, "read_attendance_journal_day", fake_journal)
    thread = _start(server)
    try:
        paths = [
            f"/api/v1/{'recordings' if day % 2 else 'attendance'}?date=2026-10-{day:02d}"
            for day in range(1, 13)
        ]
        with ThreadPoolExecutor(max_workers=12) as executor:
            results = list(
                executor.map(
                    lambda path: _request(server.httpd.server_port, "GET", path),
                    paths,
                )
            )
        assert [status for status, _headers, _body in results] == [200] * 12
        assert peak == 2
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_recording_frame_rejects_non_finite_or_negative_time(tmp_path) -> None:
    server = _portal(tmp_path)
    thread = _start(server)
    try:
        for value in ("nan", "inf", "-1"):
            status, _headers, body = _request(
                server.httpd.server_port,
                "GET",
                f"/api/v1/recordings/session-1/frame/A?at={value}",
            )
            assert status == 400
            assert "finite non-negative" in json.loads(body)["error"]
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_concurrent_identical_recording_queries_share_one_catalog_read(tmp_path, monkeypatch) -> None:
    server = _portal(tmp_path)
    calls = 0
    call_lock = threading.Lock()

    def fake_list_day_page(day: str, *, before: str = "", limit: int = 24) -> dict:
        nonlocal calls
        assert day == "2026-10-27"
        assert before == ""
        assert limit == 24
        with call_lock:
            calls += 1
        time.sleep(0.08)
        return {"available": True, "date": day, "recordings": [], "next_before": None}

    monkeypatch.setattr(server.recordings, "list_day_page", fake_list_day_page)
    thread = _start(server)
    try:
        path = "/api/v1/recordings?date=2026-10-27"
        with ThreadPoolExecutor(max_workers=16) as executor:
            results = list(
                executor.map(
                    lambda _index: _request(server.httpd.server_port, "GET", path),
                    range(16),
                )
            )
        assert [status for status, _headers, _body in results] == [200] * 16
        assert calls == 1
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_distinct_frame_burst_is_bounded_and_sheds_excess_work(tmp_path, monkeypatch) -> None:
    server = _portal(tmp_path)
    calls = 0
    call_lock = threading.Lock()

    def slow_frame(*_args, **kwargs) -> RecordingFrame:
        nonlocal calls
        with call_lock:
            calls += 1
        time.sleep(0.25)
        at_seconds = float(kwargs["at_seconds"])
        return RecordingFrame(
            jpeg=b"\xff\xd8\xff\xd9",
            at_seconds=at_seconds,
            duration_seconds=10.0,
            source_fps=4.0,
            width=64,
            height=48,
            track_count=0,
            sample_index=0,
            encoded_at_seconds=at_seconds,
            camera_at_seconds=at_seconds,
            pair_skew_ms=0.0,
            timing_quality="exact",
        )

    monkeypatch.setattr(server.recordings, "frame", slow_frame)
    thread = _start(server)
    try:
        with ThreadPoolExecutor(max_workers=20) as executor:
            results = list(
                executor.map(
                    lambda index: _request(
                        server.httpd.server_port,
                        "GET",
                        f"/api/v1/recordings/session-1/frame/A?at={index / 10:.3f}",
                    ),
                    range(20),
                )
            )
        statuses = [status for status, _headers, _body in results]
        assert 200 in statuses
        assert 429 in statuses
        assert calls < len(results)
    finally:
        server.shutdown()
        thread.join(timeout=3)
