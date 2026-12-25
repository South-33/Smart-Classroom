from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import asyncio
import http.client
import json
from pathlib import Path
import threading
import time

import pytest
from starlette.requests import Request

from pipeline.preview.ipc import write_status
from pipeline.recording.library import RecordingFrame
from pipeline.runtime.presence import live_room_presence
from ui.dashboard.server.media_ipc import EncodedVideoFragment
from ui.dashboard.server.protocol import VIDEO_PACKET_FRAGMENT, VIDEO_PACKET_INIT, VIDEO_STREAM_HEADER
from ui.dashboard.server.server import RemoteServer
from ui.dashboard.server.shared_access import SharedAccess, PIN_ATTEMPT_LIMIT, VIEWER_SESSION_SECONDS
from ui.dashboard.server.shared_view import shared_status


def _server(tmp_path: Path) -> tuple[RemoteServer, str]:
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path,
        profile="shared",
        shared_access_path=tmp_path / "shared-access.json",
        recordings_root=tmp_path / "recordings",
        dashboard_dir=tmp_path / "dist",
    )
    return server, server.shared_access.issue()


def _start(server: RemoteServer) -> threading.Thread:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread


def _request(
    port: int,
    method: str,
    path: str,
    *,
    token: str | None = None,
    body: bytes | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Cookie": f"smartcampus_share={token}"} if token else {}
    headers.update(extra_headers or {})
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        return response.status, {key.lower(): value for key, value in response.getheaders()}, response.read()
    finally:
        connection.close()


def test_shared_profile_requires_loopback(tmp_path) -> None:
    with pytest.raises(ValueError, match="loopback"):
        RemoteServer(
            host="0.0.0.0",
            port=0,
            ipc_dir=tmp_path,
            profile="shared",
            shared_access_path=tmp_path / "access.json",
        )


def test_shared_unlock_rejects_an_oversized_stream_before_reading_the_rest(tmp_path) -> None:
    server, _token = _server(tmp_path)
    received = 0

    async def receive():
        nonlocal received
        received += 1
        assert received <= 2, "oversized unlock must stop reading the request"
        return {"type": "http.request", "body": b"x" * 200, "more_body": True}

    request = Request({
        "type": "http", "method": "POST", "path": "/api/v1/share/unlock",
        "headers": [(b"content-type", b"application/json")],
    }, receive=receive)
    try:
        response = asyncio.run(server._share_unlock(request))
        assert response.status_code == 413
        assert received == 2
    finally:
        server._socket.close()


def test_shared_viewer_cannot_reach_any_operator_route(tmp_path) -> None:
    server, token = _server(tmp_path)
    private_paths = (
        "/api/v1/room", "/api/v1/display", "/api/v1/face-gallery/review",
        "/api/v1/face-gallery/review/action", "/api/v1/face-gallery/capture/test/image",
        "/api/v1/control", "/api/v1/room/control", "/api/v1/room/automation",
        "/api/v1/room/door", "/api/v1/recordings/identity", "/api/v1/service",
    )
    thread = _start(server)
    try:
        port = server.httpd.server_port
        for path in private_paths:
            for method in ("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"):
                status, _, _ = _request(port, method, path, token=token)
                assert status == (404 if method in {"GET", "HEAD"} else 405), (method, path, status)
        status, _, _ = _request(port, "GET", "/api/v1/stream/TERMINAL", token=token)
        assert status == 404
        status, _, _ = _request(
            port, "GET", "/api/v1/status", extra_headers={"Authorization": f"Bearer {token}"},
        )
        assert status == 401
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_share_link_is_hashed_once_and_exchanged_for_secure_cookie(tmp_path) -> None:
    server, token = _server(tmp_path)
    stored = (tmp_path / "shared-access.json").read_text(encoding="utf-8")
    assert token not in stored
    assert "token_sha256" in stored
    thread = _start(server)
    try:
        status, headers, _body = _request(
            server.httpd.server_port,
            "GET",
            f"/share/{token}",
        )
        assert status == 303
        assert headers["location"] == "/"
        cookie = headers["set-cookie"].lower()
        assert "smartcampus_share=" in cookie
        assert "httponly" in cookie
        assert "secure" in cookie
        assert "samesite=strict" in cookie
        assert token not in headers["location"]
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_shared_viewer_code_unlocks_without_putting_secret_in_url(tmp_path) -> None:
    server, token = _server(tmp_path)
    thread = _start(server)
    try:
        code_path = "/api/v1/share/unlock"
        headers = {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{server.httpd.server_port}"}
        status, _headers, _body = _request(server.httpd.server_port, "GET", "/api/v1/status")
        assert status == 401
        status, response_headers, body = _request(
            server.httpd.server_port, "POST", code_path,
            body=json.dumps({"code": token}).encode(), extra_headers=headers,
        )
        assert status == 200 and json.loads(body) == {"ok": True}
        cookie = response_headers["set-cookie"].lower()
        assert "httponly" in cookie and "secure" in cookie and "samesite=strict" in cookie
        assert "no-store" in response_headers["cache-control"]
        assert token not in body.decode() and token not in response_headers.get("location", "")
        status, _headers, _body = _request(server.httpd.server_port, "GET", "/api/v1/status", token=token)
        assert status in (200, 503)  # Authorization succeeds even without live engine IPC.
        for wrong in ("6767", "unknown"):
            status, _headers, body = _request(
                server.httpd.server_port, "POST", code_path,
                body=json.dumps({"code": wrong}).encode(), extra_headers=headers,
            )
            assert status == 401 and "invalid viewing code" in body.decode()
        for bad_headers in (
            {**headers, "Origin": "https://attacker.example"},
            {**headers, "Sec-Fetch-Site": "cross-site"},
        ):
            status, _headers, _body = _request(
                server.httpd.server_port, "POST", code_path,
                body=json.dumps({"code": token}).encode(), extra_headers=bad_headers,
            )
            assert status == 403
        status, _headers, _body = _request(
            server.httpd.server_port, "POST", code_path,
            body=b"x" * 300, extra_headers=headers,
        )
        assert status == 413
        server.shared_access.revoke()
        status, _headers, _body = _request(
            server.httpd.server_port, "POST", code_path,
            body=json.dumps({"code": token}).encode(), extra_headers=headers,
        )
        assert status == 401
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_four_digit_pin_unlocks_read_only_viewer_without_public_credentials(tmp_path) -> None:
    server, old_secret = _server(tmp_path)
    server.shared_access.set_pin("6767")
    assert old_secret not in (tmp_path / "shared-access.json").read_text(encoding="utf-8")
    thread = _start(server)
    try:
        port = server.httpd.server_port
        path = "/api/v1/share/unlock"
        headers = {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"}
        status, _, _ = _request(port, "GET", "/api/v1/ping")
        assert status == 401
        status, _, _ = _request(port, "GET", "/share/" + old_secret)
        assert status == 404
        status, response_headers, body = _request(
            port, "POST", path, body=b'{"code":"6767"}', extra_headers=headers,
        )
        assert status == 200 and json.loads(body) == {"ok": True}
        assert "no-store" in response_headers["cache-control"]
        cookie = response_headers["set-cookie"]
        assert "HttpOnly" in cookie and "Secure" in cookie and "SameSite=strict" in cookie
        assert f"Max-Age={VIEWER_SESSION_SECONDS}" in cookie
        assert "6767" not in cookie and "6767" not in body.decode()
        viewer_session = cookie.split(";", 1)[0].split("=", 1)[1]
        assert server.shared_access.validate(viewer_session)
        assert not server.shared_access.validate("6767")
        status, _, _ = _request(port, "GET", "/api/v1/ping", token=viewer_session)
        assert status == 200
        status, _, _ = _request(port, "GET", "/api/v1/room", token=viewer_session)
        assert status == 404
        status, _, _ = _request(port, "POST", "/api/v1/service", token=viewer_session)
        assert status == 405
        server.shared_access.set_pin("6767")
        status, _, _ = _request(port, "GET", "/api/v1/ping", token=viewer_session)
        assert status == 401
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_pin_attempts_are_limited_per_client_and_sessions_expire(tmp_path, monkeypatch) -> None:
    access = SharedAccess(tmp_path / "viewer.json")
    access.set_pin("6767")
    assert access.configured()
    assert "6767" not in (tmp_path / "viewer.json").read_text(encoding="utf-8")
    for _ in range(PIN_ATTEMPT_LIMIT):
        assert access.unlock("0000", "first") == (None, 401)
    assert access.unlock("6767", "first") == (None, 429)
    session, status = access.unlock("6767", "second")
    assert status == 200 and session is not None and access.validate(session)
    issued_at = int(session.split(".", 1)[0])
    monkeypatch.setattr("ui.dashboard.server.shared_access.time.time", lambda: issued_at + VIEWER_SESSION_SECONDS + 2)
    assert not access.validate(session)


@pytest.mark.parametrize("credential_change", ("revoke", "replace"))
@pytest.mark.parametrize("pin_mode", (False, True))
def test_invalidating_shared_link_closes_an_existing_video_stream(
    tmp_path, monkeypatch, credential_change: str, pin_mode: bool,
) -> None:
    server, token = _server(tmp_path)
    if pin_mode:
        server.shared_access.set_pin("6767")
        token, auth_status = server.shared_access.unlock("6767")
        assert auth_status == 200 and token is not None
    release_next = threading.Event()

    def fake_video(slot_id: str, *, after_sequence=None, wait_seconds=0.0, **_kwargs):
        if after_sequence is not None and not release_next.wait(timeout=min(0.1, wait_seconds)):
            return None
        return EncodedVideoFragment(
            slot_id=slot_id,
            generation_key="a" * 48,
            sequence=1 if after_sequence is None else 2,
            frame_index=1 if after_sequence is None else 2,
            captured_at_ns=time.monotonic_ns(),
            published_at_ns=time.monotonic_ns(),
            frame_count=15,
            init_segment=b"init",
            fragment=b"encoded-frame",
        )

    monkeypatch.setattr(server.previews, "video_snapshot", fake_video)
    thread = _start(server)
    connection = http.client.HTTPConnection("127.0.0.1", server.httpd.server_port, timeout=5)
    try:
        connection.request(
            "GET", "/api/v1/stream/A",
            headers={"Cookie": f"smartcampus_share={token}"},
        )
        response = connection.getresponse()
        assert response.status == 200
        for expected in (VIDEO_PACKET_INIT, VIDEO_PACKET_FRAGMENT):
            header = VIDEO_STREAM_HEADER.unpack(response.read(VIDEO_STREAM_HEADER.size))
            assert header[2] == expected
            assert response.read(header[-1])

        if credential_change == "revoke":
            server.shared_access.revoke()
        else:
            if pin_mode:
                server.shared_access.set_pin("6767")
            else:
                server.shared_access.issue()
        release_next.set()
        assert response.read(1) == b"", "revoked viewer must not receive another fragment"
        status, _headers, _body = _request(
            server.httpd.server_port, "GET", "/api/v1/status", token=token,
        )
        assert status == 401
    finally:
        connection.close()
        release_next.set()
        server.shutdown()
        thread.join(timeout=3)


def test_shared_route_table_is_read_only_and_admin_routes_do_not_exist(tmp_path, monkeypatch) -> None:
    server, token = _server(tmp_path)
    (tmp_path / "recordings").mkdir()
    monkeypatch.setattr(
        server.recordings,
        "footage_links",
        lambda _day, occurred_at: [
            {
                "session_id": "20261028_120000_test",
                "at_seconds": 7.25,
                "timing_quality": "source_indexed",
            }
            for _ in occurred_at
        ],
    )
    thread = _start(server)
    try:
        status, _headers, body = _request(server.httpd.server_port, "GET", "/api/v1/bootstrap")
        assert status == 200
        bootstrap = json.loads(body)
        assert bootstrap["profile"] == "shared"
        assert bootstrap["pages"] == ["health", "attendance", "recordings"]

        status, _headers, body = _request(
            server.httpd.server_port,
            "GET",
            "/api/v1/room",
            token=token,
        )
        assert status == 404
        assert json.loads(body) == {"error": "not found"}

        status, headers, body = _request(
            server.httpd.server_port,
            "POST",
            "/api/v1/service",
            token=token,
        )
        assert status == 405
        assert headers["allow"] == "GET, HEAD"
        assert json.loads(body) == {"error": "shared dashboard is read-only"}

        status, _headers, body = _request(
            server.httpd.server_port,
            "GET",
            "/api/v1/attendance?date=2026-10-28",
            token=token,
        )
        assert status == 200
        assert json.loads(body)["recording_available"] is True

        occurred_at = time.time()
        status, _headers, body = _request(
            server.httpd.server_port,
            "GET",
            f"/api/v1/recordings/locate?at={occurred_at}",
            token=token,
        )
        assert status == 200
        assert json.loads(body) == {
            "available": True,
            "session_id": "20261028_120000_test",
            "at_seconds": 7.25,
            "timing_quality": "source_indexed",
        }
    finally:
        server.shutdown()
        thread.join(timeout=3)



def test_shared_status_projects_only_viewer_fields(tmp_path) -> None:
    server, token = _server(tmp_path)
    write_status(
        {
            "state": "running",
            "pid": 999,
            "streams": {
                "A": {
                    "camera": {"role": "inside_cam", "secret": "no"},
                    "detector_signal": {"enabled": True, "usable": False, "raw": 1},
                    "processed": {"current_2s": 29.5},
                    "tracks": [{"track_id": 17}],
                },
                "B": {
                    "camera": {"role": "outside_cam"},
                    "processed": {"current_2s": 30.0},
                    "exposure": {
                        "adaptive_exposure_firmware_low_light_active": True,
                        "adaptive_exposure_exposure": 16000,
                        "adaptive_exposure_shutter_exposure": 180,
                    },
                },
            },
            "health": {
                "private": "no",
                "target_pair_fps": 30,
                "cpu_temp_c": 51.5,
                "memory_used_bytes": 2048,
                "global_stages": {
                    "batch_cycle_ms": {"current_2s": 31.2, "p95_30s": 40.5, "private": "no"},
                    "private_model_stage": {"current_2s": 1},
                },
            },
            "enrollment": {
                "identity_states": [
                    {
                        "label": "Student One",
                        "roles": ["student"],
                        "enabled": True,
                        "embedding": [1, 2, 3],
                    }
                ]
            },
            "recognition": {"raw_ids": [1, 2]},
        },
        ipc_dir=tmp_path,
    )
    thread = _start(server)
    try:
        status, _headers, body = _request(
            server.httpd.server_port,
            "GET",
            "/api/v1/status",
            token=token,
        )
        assert status == 200
        payload = json.loads(body)
        assert payload["state"] == "running"
        assert payload["streams"]["B"]["exposure"] == {
            "adaptive_exposure_firmware_low_light_active": True,
        }
        assert payload["enrollment"]["identity_states"] == [
            {"label": "Student One", "roles": ["student"], "enabled": True}
        ]
        assert payload["health"]["target_pair_fps"] == 30
        assert payload["health"]["cpu_temp_c"] == 51.5
        assert payload["health"]["global_stages"]["batch_cycle_ms"] == {
            "current_2s": 31.2, "p95_30s": 40.5,
        }
        assert "private_model_stage" not in payload["health"]["global_stages"]
        assert payload["host_resources"]["services"]["engine"]["active"] in (True, False, None)
        serialized = json.dumps(payload)
        for forbidden in ("track_id", "embedding", '"pid"', "private_model_stage", '"private"', "adaptive_exposure_exposure", "adaptive_exposure_shutter_exposure", "effective_config_sha256", "source_path"):
            assert forbidden not in serialized
    finally:
        server.shutdown()
        thread.join(timeout=3)


def _room_snapshot() -> dict:
    now = time.monotonic_ns()
    streams = {
        "A": {
            "camera": {"role": "inside_cam"}, "frame_index": 42,
            "processed": {"current_2s": 30}, "captured_at_ns": now - 10_000_000,
            "last_person_detected_at_ns": now - 70_000_000_000,
            "tracks": [],
        },
        "B": {"camera": {"role": "outside_cam"}, "last_person_detected_at_ns": now},
    }
    return {
        "state": "running", "published_at_monotonic_ns": now,
        "streams": streams, "presence": live_room_presence(streams),
    }


def test_shared_presence_is_aggregate_only_on_authenticated_bootstrap_and_poll(tmp_path) -> None:
    server, token = _server(tmp_path)
    raw = _room_snapshot()
    raw["streams"]["A"]["tracks"] = [
        {"is_known": True, "label": "Private name", "track_id": 999},
        {"is_known": False, "track_id": 456},
    ]
    raw["presence"] = live_room_presence(raw["streams"])
    write_status(raw, ipc_dir=tmp_path)
    thread = _start(server)
    try:
        port = server.httpd.server_port
        _, _, anon = _request(port, "GET", "/api/v1/bootstrap")
        assert "initial_status" not in json.loads(anon)
        assert _request(port, "GET", "/api/v1/status")[0] == 401
        for path in ("/api/v1/bootstrap", "/api/v1/status"):
            status, _, body = _request(port, "GET", path, token=token)
            assert status == 200
            payload = json.loads(body)
            projected = payload.get("initial_status", payload)["presence"]
            last = projected["last_detected_at"]
            assert last % 60 == 0 and 70 <= time.time() - last < 135
            assert projected == {"available": True, "total": 2, "stale": False, "last_detected_at": last}
            for key in (b"Private name", b"track_id", b"named", b"anonymous", b"inside_tracks",
                        b"captured_at_ns", b"last_person_detected_at_ns", b"published_at_monotonic_ns"):
                assert key not in body
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_shared_presence_distinguishes_zero_from_missing_unusable_and_stale() -> None:
    raw = _room_snapshot()
    projected = shared_status(raw)["presence"]
    assert projected["available"] is True and projected["total"] == 0
    for invalid in (None, False, -1, 1.5, "0", float("nan"), 2**53):
        raw["presence"]["total"] = invalid
        assert shared_status(raw)["presence"]["total"] is None
    raw["presence"] = {}
    assert shared_status(raw)["presence"]["available"] is False
    for change in (
        {"detector_signal": {"enabled": True, "usable": False}},
        {"captured_at_ns": None}, {"processed": {"current_2s": 0}},
        {"camera": {"role": "outside_cam"}},
    ):
        raw = _room_snapshot()
        raw["streams"]["A"].update(change)
        assert shared_status(raw)["presence"]["total"] is None
    raw = _room_snapshot()
    raw["streams"]["A"]["captured_at_ns"] -= 5_000_000_000
    snapshot = shared_status(raw)
    assert snapshot["streams"]["A"]["processed"]["current_2s"] is None
    stale = snapshot["presence"]
    assert stale["stale"] is True and stale["total"] is None and stale["last_detected_at"]
    raw["streams"]["A"]["last_person_detected_at_ns"] = raw["published_at_monotonic_ns"] + 1
    assert shared_status(raw)["presence"]["last_detected_at"] is None


def test_shared_health_keeps_useful_read_only_metrics_without_private_runtime_detail() -> None:
    projected = shared_status(
        {
            "state": "running",
            "health": {
                "uptime_seconds": 120,
                "board_power_w": 9.5,
                "effective_config_sha256": "never-public",
                "global_stages": {
                    "yolo_ms": {"current_2s": 6.2, "count_2s": 40, "backend_file": "never-public"},
                    "internal_private": {"current_2s": 14},
                },
            },
        },
        resources={
            "cpu": {"overall_percent": 39, "cores": [{"id": 0, "frequency_mhz": 1728}], "load1": 2.9},
            "gpu": {"util_percent": 50, "clock_mhz": 816, "private_bus": "never-public"},
            "services": {"engine": {"active": True, "cpu_percent": 77.2, "memory_mib": 1500, "tasks": 45}},
            "sampled_at_monotonic_ns": 123,
        },
        recorder={
            "mode": "background", "effective_fps": 2, "writer_drops": 0,
            "health_allowed": False, "last_error": "/home/private/recording-error",
            "retention": {"disk_free_bytes": 4000, "reserve_bytes": 2000, "storage_pressure": True,
                          "root": "/home/private"},
        },
        transport={
            "active": True, "codec": "h264", "video_bitrate_kbps": 1800,
            "output_fps": {"A": {"current_2s": 29.6, "private_frame_counter": 999}},
            "camera_errors": {"B": "/home/private/encoder-error"},
        },
    )
    assert projected["health"]["global_stages"] == {
        "yolo_ms": {"current_2s": 6.2, "count_2s": 40},
    }
    assert projected["host_resources"]["cpu"] == {"overall_percent": 39, "cores": [{}]}
    assert projected["host_resources"]["services"]["engine"] == {
        "active": True, "cpu_percent": 77.2, "memory_mib": 1500,
    }
    assert projected["recorder"]["last_error"] == "Recording error"
    assert projected["recorder"]["retention"]["storage_pressure"] is True
    assert projected["remote_transport"]["output_fps"]["A"]["current_2s"] == 29.6
    serialized = json.dumps(projected)
    for forbidden in (
        "never-public", "/home/private", "effective_config_sha256", "backend_file",
        "internal_private", "private_bus", "tasks", "sampled_at_monotonic_ns",
        "private_frame_counter", "camera_errors", "track_id", "pid",
    ):
        assert forbidden not in serialized


def test_shared_recording_revision_cache_does_not_hide_catalog_from_fresh_viewer(
    tmp_path, monkeypatch,
) -> None:
    server, token = _server(tmp_path)

    def page(
        day: str,
        *,
        before: str = "",
        limit: int = 24,
        focus_session: str = "",
        requested_revision: str = "",
    ) -> dict:
        del before, limit, focus_session
        if requested_revision == "r1":
            return {
                "available": True,
                "date": day,
                "revision": "r1",
                "unchanged": True,
            }
        return {
            "available": True,
            "date": day,
            "revision": "r1",
            "recordings": [{
                "session_id": "20261028_120000_test",
                "started_at": "2026-10-28T12:00:00+07:00",
                "duration_seconds": 30.0,
                "videos": {"A": True, "B": True},
                "playable": True,
            }],
            "next_before": None,
        }

    monkeypatch.setattr(server.recordings, "list_day_page", page)
    thread = _start(server)
    try:
        status, _headers, body = _request(
            server.httpd.server_port,
            "GET",
            "/api/v1/recordings?date=2026-10-28&view=review&revision=r1",
            token=token,
        )
        assert status == 200
        assert json.loads(body)["unchanged"] is True

        status, _headers, body = _request(
            server.httpd.server_port,
            "GET",
            "/api/v1/recordings?date=2026-10-28&view=review",
            token=token,
        )
        assert status == 200
        payload = json.loads(body)
        assert payload["unchanged"] is False
        assert [item["session_id"] for item in payload["recordings"]] == [
            "20261028_120000_test"
        ]
    finally:
        server.shutdown()
        thread.join(timeout=3)


def _frame() -> RecordingFrame:
    return RecordingFrame(
        jpeg=b"\xff\xd8\xff\xd9",
        at_seconds=1.25,
        duration_seconds=3.0,
        source_fps=2.0,
        width=10,
        height=8,
        track_count=0,
        sample_index=2,
        encoded_at_seconds=1.0,
        camera_at_seconds=1.0,
        pair_skew_ms=0.0,
        timing_quality="exact",
    )


def test_shared_identical_frames_coalesce_and_distinct_burst_sheds(tmp_path, monkeypatch) -> None:
    server, token = _server(tmp_path)
    calls = 0
    call_lock = threading.Lock()

    def slow_frame(*_args, **_kwargs) -> RecordingFrame:
        nonlocal calls
        with call_lock:
            calls += 1
        time.sleep(0.20)
        return _frame()

    monkeypatch.setattr(server.recordings, "frame", slow_frame)
    thread = _start(server)
    try:
        same_path = "/api/v1/recordings/session-1/frame/A?at=1.250"
        with ThreadPoolExecutor(max_workers=12) as executor:
            same = list(
                executor.map(
                    lambda _index: _request(
                        server.httpd.server_port,
                        "GET",
                        same_path,
                        token=token,
                    ),
                    range(12),
                )
            )
        assert [status for status, _headers, _body in same] == [200] * 12
        assert calls == 1

        calls = 0
        with ThreadPoolExecutor(max_workers=20) as executor:
            distinct = list(
                executor.map(
                    lambda index: _request(
                        server.httpd.server_port,
                        "GET",
                        f"/api/v1/recordings/session-{index}/frame/A?at={index / 10:.3f}",
                        token=token,
                    ),
                    range(20),
                )
            )
        statuses = [status for status, _headers, _body in distinct]
        assert 200 in statuses
        assert 429 in statuses
        assert calls < len(distinct)
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_shared_totals_reconcile_archive_and_journal_without_releasing_private_evidence(tmp_path):
    from pipeline.attendance.store import set_manual_passage_correction

    journal = tmp_path / "journal.sqlite3"
    for key in ("overlap", "journal-only"):
        set_manual_passage_correction(
            path=journal, passage_event_id=key, identity_label="Student",
            occurred_at=1793077200, direction="exit", status="confirmed",
            camera_role=None, confidence=None,
        )
    session = tmp_path / "recordings" / "20261027_120000_event"
    session.mkdir(parents=True)
    events = [
        dict(event_id="overlap", direction="exit", status="confirmed", at_seconds=1),
        dict(event_id="anonymous", direction="entry", status="confirmed", at_seconds=2),
        dict(event_id="private-key", direction="entry", status="confirmed", at_seconds=3,
             identity_label="ArchiveOnly", source_track_id=45678),
        dict(event_id="not-confirmed", direction="exit", status="ambiguous", at_seconds=4),
    ]
    (session / "manifest.json").write_text(json.dumps({
        "started_at": "2026-10-27T12:00:00+07:00", "duration_seconds": 8,
        "review_summary": {"version": 9, "passage_events": events},
    }))
    server = RemoteServer(host="127.0.0.1", port=0, ipc_dir=tmp_path,
                          profile="shared", shared_access_path=tmp_path / "share.json",
                          recordings_root=session.parent, attendance_path=journal)
    token = server.shared_access.issue()
    thread = _start(server)
    try:
        def get(suffix):
            code, _, body = _request(server.httpd.server_port, "GET",
                                    "/api/v1/attendance" + suffix + "?date=2026-10-27", token=token)
            assert code == 200
            assert not any(v in body for v in (b"ArchiveOnly", b"private-key", b"source_track_id", b"confirmed_directions"))
            return json.loads(body)

        assert get("")["movement_summary"] == {"entries": 2, "exits": 2, "needs_review": 0}
        assert [row["event_id"] for row in get("/unnamed")["events"]] == ["anonymous"]
        url = "/api/v1/attendance/history?start=2026-01-01&end=2026-12-31"
        assert _request(server.httpd.server_port, "GET", url)[0] == 401
        code, _, body = _request(server.httpd.server_port, "GET", url, token=token)
        assert code == 200
        result = json.loads(body)
        assert result["rows"] == [
            dict(date="2026-10-27", label="Student", first_entry=None, last_exit=1793077200,
                 seconds=None, visits=0, unpaired=2)
        ]
        _, _, body = _request(server.httpd.server_port, "GET", url + "&revision=" + result["revision"], token=token)
        assert json.loads(body)["unchanged"] is True
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_shared_bootstrap_authenticated_gzip_and_attendance_revision(tmp_path) -> None:
    import gzip
    import urllib.request

    dist = tmp_path / "dist"
    assets = dist / "assets"
    assets.mkdir(parents=True)
    js_payload = ("export const x = " + json.dumps("a" * 2000) + ";\n").encode("utf-8")
    (assets / "index-test.js").write_bytes(js_payload)
    (dist / "index.html").write_text("<html></html>", encoding="utf-8")

    share_path = tmp_path / "share.json"
    token = SharedAccess(share_path).issue()
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path,
        dashboard_dir=dist,
        recordings_root=tmp_path / "recordings",
        attendance_path=tmp_path / "attendance.sqlite3",
        profile="shared",
        shared_access_path=share_path,
    )
    (tmp_path / "recordings").mkdir()
    write_status({"state": "running", "updated_at": time.time()}, ipc_dir=tmp_path)
    thread = _start(server)
    try:
        st, _hdrs, body = _request(server.httpd.server_port, "GET", "/api/v1/bootstrap")
        assert st == 200
        anon = json.loads(body)
        assert anon["authenticated"] is False
        assert "initial_status" not in anon

        st, _hdrs, body = _request(server.httpd.server_port, "GET", "/api/v1/bootstrap", token=token)
        assert st == 200
        authed = json.loads(body)
        assert authed["authenticated"] is True
        assert authed["initial_status"]["state"] == "running"

        req = urllib.request.Request(
            f"http://127.0.0.1:{server.httpd.server_port}/assets/index-test.js",
            headers={"Accept-Encoding": "gzip"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Encoding") == "gzip"
            assert gzip.decompress(resp.read()) == js_payload

        st, _hdrs, body = _request(
            server.httpd.server_port,
            "GET",
            "/api/v1/attendance?date=2026-10-27",
            token=token,
        )
        assert st == 200
        first = json.loads(body)
        assert first.get("revision")

        st, _hdrs, body = _request(
            server.httpd.server_port,
            "GET",
            f"/api/v1/attendance?date=2026-10-27&revision={first['revision']}",
            token=token,
        )
        assert st == 200
        second = json.loads(body)
        assert second["unchanged"] is True
        assert second["revision"] == first["revision"]
    finally:
        server.shutdown()
        thread.join(timeout=3)
