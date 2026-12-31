from __future__ import annotations

import http.client
import json
from pathlib import Path
import socket
import threading
import time

import cv2
import numpy as np
import pytest

from pipeline.runtime.control_ipc import ControlServer
from pipeline.runtime.ipc_contracts import ControlResponse
from pipeline.attendance.store import AttendanceStore
from pipeline.recognition.candidate_gallery import CandidateFaceStore
from ui.dashboard.client.client import RemoteClient
from ui.dashboard.server.media import RemotePreviewEncoder
from ui.dashboard.server.media_ipc import EncodedPreviewStreamReader, MediaDemand
from ui.dashboard.server.server import RemoteServer
from ui.terminal.power import DisplayPower
from pipeline.preview.ipc import PreviewStreamWriter, write_status


def _wait_for_preview(reader, *, timeout: float = 4.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        item = reader.read()
        if item is not None:
            return item
        time.sleep(0.02)
    raise AssertionError("remote preview did not arrive")


def _publish_preview_frames(
    writer: PreviewStreamWriter,
    *,
    count: int = 90,
    start_index: int = 1,
    stop: threading.Event | None = None,
) -> None:
    for offset in range(count):
        if stop is not None and stop.is_set():
            return
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        frame[:, :, 1] = 160 + (offset % 40)
        writer.publish(frame, frame_index=start_index + offset)
        if stop is not None:
            if stop.wait(1 / 30):
                return
        else:
            time.sleep(1 / 30)


def _server_thread(server: RemoteServer) -> threading.Thread:
    return threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.01},
        daemon=True,
    )


def test_lcd_stream_keeps_native_qualified_display_resolution(monkeypatch, tmp_path):
    from PIL import Image
    from ui.dashboard.server import media as owner
    encoder = owner.RemotePreviewEncoder(ipc_dir=tmp_path)
    assert encoder.metrics_snapshot()["terminal"]["source_size"] is None
    MediaDemand(ipc_dir=tmp_path, consumer="test").request("terminal")
    capture_kwargs = {}

    def grab(**kwargs):
        capture_kwargs.update(kwargs)
        encoder._stop.set()  # Finish after publishing this one complete capture.
        return Image.new("RGB", (600, 1024), "green")

    monkeypatch.setattr(owner.ImageGrab, "grab", grab)
    try:
        encoder._terminal_run()
        assert capture_kwargs == {"xdisplay": encoder._display}
        assert encoder.metrics_snapshot()["terminal"]["source_size"] == (600, 1024)
        reader = EncodedPreviewStreamReader("TERMINAL", ipc_dir=tmp_path)
        from io import BytesIO
        try:
            item = reader.read()
            assert item is not None
            with Image.open(BytesIO(item.jpeg)) as image:
                assert image.size == (600, 1024)
        finally:
            reader.close()
    finally:
        encoder.close()


def test_remote_bridge_reuses_preview_status_and_control_ipc(tmp_path) -> None:
    writer = PreviewStreamWriter("A", ipc_dir=tmp_path, max_width=64, max_height=48)
    media = RemotePreviewEncoder(ipc_dir=tmp_path, fps=30.0, video_bitrate_kbps=900)
    media.start()
    control = (
        ControlServer(
            tmp_path / "control.sock",
            lambda request: {"action": request.action, "params": request.params},
        )
        if hasattr(socket, "AF_UNIX")
        else None
    )
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path,
        recorder_status_path=tmp_path / "recorder-status.json",
    )
    server_thread = _server_thread(server)
    reader = None
    publisher = None
    stop_publisher = threading.Event()
    try:
        if control is not None:
            control.start()
        write_status({"state": "running", "pid": 123, "streams": {}}, ipc_dir=tmp_path)
        (tmp_path / "recorder-status.json").write_text(
            json.dumps(
                {
                    "mode": "background",
                    "effective_fps": 2.0,
                    "writer_drops": 0,
                    "source_age_seconds": 0.02,
                }
            ),
            encoding="utf-8",
        )
        server_thread.start()

        client = RemoteClient(
            f"http://127.0.0.1:{server.httpd.server_port}"
        )
        status = client.get_status()
        assert status is not None
        assert status["state"] == "running"
        assert status["pid"] == 123
        assert "host_resources" in status
        assert "cpu" in status["host_resources"]
        assert "gpu" in status["host_resources"]
        assert "services" in status["host_resources"]
        assert status["recorder"]["mode"] == "background"
        assert status["recorder"]["effective_fps"] == 2.0
        assert status["recorder"]["age_seconds"] < 1.0

        reader = client.video_reader("A")
        publisher = threading.Thread(
            target=_publish_preview_frames,
            args=(writer,),
            kwargs={"start_index": 7, "stop": stop_publisher},
            daemon=True,
        )
        publisher.start()
        preview = _wait_for_preview(reader)
        assert preview.slot_id == "A"
        assert preview.frame_index >= 7
        assert preview.frame_count > 0
        assert preview.payload_bytes > 0
        assert preview.source_age_ms < 1_500

        deadline = time.monotonic() + 2.0
        transport = {}
        while time.monotonic() < deadline:
            write_status({"state": "running", "pid": 123, "streams": {}}, ipc_dir=tmp_path)
            streamed_status = client.get_status()
            assert streamed_status is not None
            transport = streamed_status["remote_transport"]
            if (
                transport.get("active") is True
                and transport.get("metrics", {}).get("fragment_A_kib", {}).get("lifetime_count", 0) >= 1
            ):
                break
            time.sleep(0.05)
        assert transport["active"] is True
        assert transport["output_fps"]["A"]["lifetime_count"] >= 1
        assert transport["codec"] == "h264"
        assert transport["video_bitrate_kbps"] == 900
        assert transport["metrics"]["fragment_A_kib"]["lifetime_count"] >= 1

        if control is not None:
            result = client.send_control("camera.controls.get", {"slot_id": "A"})
            assert result == {
                "action": "camera.controls.get",
                "params": {"slot_id": "A"},
            }
    finally:
        if reader is not None:
            reader.close()
        if server_thread.ident is not None:
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)
        if control is not None:
            control.stop()
        stop_publisher.set()
        if publisher is not None:
            publisher.join(timeout=4.0)
        media.close()
        writer.close(unlink=True)


def test_remote_bridge_shutdown_closes_active_preview_stream(tmp_path) -> None:
    writer = PreviewStreamWriter("A", ipc_dir=tmp_path, max_width=64, max_height=48)
    media = RemotePreviewEncoder(ipc_dir=tmp_path, fps=30.0, video_bitrate_kbps=900)
    media.start()
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path,
    )
    server_thread = _server_thread(server)
    reader = None
    publisher = None
    stop_publisher = threading.Event()
    try:
        server_thread.start()
        reader = RemoteClient(
            f"http://127.0.0.1:{server.httpd.server_port}"
        ).video_reader("A")
        publisher = threading.Thread(
            target=_publish_preview_frames,
            args=(writer,),
            kwargs={"stop": stop_publisher},
            daemon=True,
        )
        publisher.start()
        assert _wait_for_preview(reader).frame_index >= 1

        server.shutdown()
        server_thread.join(timeout=3.0)

        assert not server_thread.is_alive()
    finally:
        if reader is not None:
            reader.close()
        if server_thread.is_alive():
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)
        stop_publisher.set()
        if publisher is not None:
            publisher.join(timeout=4.0)
        media.close()
        writer.close(unlink=True)


def test_remote_bridge_token_is_enforced(tmp_path) -> None:
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path,
        token="secret-token",
    )
    server_thread = _server_thread(server)
    try:
        write_status({"state": "running", "pid": 1, "streams": {}}, ipc_dir=tmp_path)
        server_thread.start()
        base_url = f"http://127.0.0.1:{server.httpd.server_port}"
        assert RemoteClient(base_url, token="secret-token").get_status() is not None
        connection = http.client.HTTPConnection("127.0.0.1", server.httpd.server_port, timeout=3.0)
        connection.request("GET", "/api/v1/ping", headers={"Authorization": "Bearer secret-token"})
        response = connection.getresponse()
        assert response.status == 200
        assert json.loads(response.read().decode("utf-8")) == {"ok": True}
        connection.close()
        with pytest.raises(RuntimeError, match="unauthorized"):
            RemoteClient(base_url, token="wrong-token").get_status()
    finally:
        if server_thread.ident is not None:
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)


def test_display_control_is_authenticated_and_independent_of_engine(tmp_path, monkeypatch) -> None:
    calls = []
    state = {"on": True, "failed": False}

    def xset(*args):
        calls.append(args)
        if state["failed"]:
            raise RuntimeError("Display disconnected")
        if "force" in args:
            state["on"] = args[-1] == "on"
        return f"DPMS is Enabled\n Monitor is {'On' if state['on'] else 'Off'}\n"

    monkeypatch.setattr(DisplayPower, "_xset", staticmethod(xset))
    server = RemoteServer(host="127.0.0.1", port=0, ipc_dir=tmp_path, token="test", room_controller=None)
    server.display_power = DisplayPower(tmp_path / "display.json")
    thread = _server_thread(server)

    def request(method, payload=None, token="test"):
        connection = http.client.HTTPConnection("127.0.0.1", server.httpd.server_port, timeout=3)
        try:
            connection.request(method, "/api/v1/display", body=json.dumps(payload) if payload is not None else None,
                               headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    try:
        thread.start()
        assert request("GET", token="wrong")[0] == 401
        assert request("POST", {"mode": "off"}, token="wrong")[0] == 401
        assert calls == []
        schedule = {"start": "07:00", "end": "19:00", "timezone": "Asia/Phnom_Penh"}
        off = {"mode": "off", "requested_on": False, "on": False, "idle_seconds": 5.0, "schedule": schedule}
        assert request("POST", {"mode": "off"}) == (200, off)
        calls.clear()
        assert request("GET") == (200, off)
        assert calls == [("q",)]
        assert request("POST", {"mode": "daytime", "extra": True})[0] == 400
        assert request("POST", {"mode": "invalid"})[0] == 400
        assert request("POST", {"mode": "auto"}) == (200, {
            "mode": "auto", "requested_on": None, "on": False, "idle_seconds": 5.0, "schedule": schedule,
        })
        monkeypatch.setattr(DisplayPower, "_effective_mode", staticmethod(lambda mode: "on" if mode == "daytime" else mode))
        assert request("POST", {"mode": "daytime"}) == (200, {
            "mode": "daytime", "requested_on": None, "on": True, "idle_seconds": 5.0, "schedule": schedule,
        })
        state["failed"] = True
        assert request("POST", {"mode": "on"}) == (503, {"error": "Display disconnected"})
        assert json.loads(server.display_power.path.read_text()) == {"mode": "daytime"}
    finally:
        server.shutdown()
        thread.join(timeout=3)


@pytest.mark.parametrize("profile", ["operator", "shared"])
def test_remote_bridge_serves_compiled_dashboard(tmp_path, profile) -> None:
    dashboard = tmp_path / "dashboard"
    dashboard.mkdir()
    (dashboard / "index.html").write_text(
        "<!doctype html><title>SmartCampus</title><div id=\"root\">dashboard</div>",
        encoding="utf-8",
    )
    (dashboard / "assets").mkdir()
    (dashboard / "assets" / "index-test.js").write_text("export {};", encoding="utf-8")
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path / "ipc",
        dashboard_dir=dashboard,
        room_controller=None,
        profile=profile,
        shared_access_path=tmp_path / "shared-access.json",
    )
    server_thread = _server_thread(server)
    try:
        server_thread.start()
        connection = http.client.HTTPConnection("127.0.0.1", server.httpd.server_port, timeout=3.0)
        connection.request("GET", "/")
        response = connection.getresponse()
        body = response.read().decode("utf-8")
        connection.close()
        assert response.status == 200
        assert response.getheader("Content-Type", "").startswith("text/html")
        assert response.getheader("Cache-Control") == "no-cache"
        assert response.getheader("X-Content-Type-Options") == "nosniff"
        assert response.getheader("X-Frame-Options") == "DENY"
        assert response.getheader("Referrer-Policy") == "no-referrer"
        assert response.getheader("Cross-Origin-Resource-Policy") == "same-origin"
        assert response.getheader("Permissions-Policy") == "camera=(), microphone=(), geolocation=()"
        assert "default-src 'self'" in (response.getheader("Content-Security-Policy") or "")
        assert "frame-ancestors 'none'" in (response.getheader("Content-Security-Policy") or "")
        policy = dict(
            directive.strip().split(" ", 1)
            for directive in response.getheader("Content-Security-Policy").split(";")
        )
        assert set(policy["media-src"].split()) == {"'self'", "blob:"}
        assert "SmartCampus" in body

        connection = http.client.HTTPConnection("127.0.0.1", server.httpd.server_port, timeout=3.0)
        connection.request("GET", "/assets/index-test.js")
        response = connection.getresponse()
        response.read()
        connection.close()
        assert response.status == 200
        assert response.getheader("Cache-Control") == "public, max-age=31536000, immutable"
    finally:
        if server_thread.ident is not None:
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)


def test_remote_bridge_exposes_room_control_without_sharing_credentials(tmp_path) -> None:
    class FakeRoomController:
        def __init__(self) -> None:
            self.requests = []

        def status(self):
            return {
                "available": True,
                "ac": {"power": True, "mode": "cool", "temperature": 23, "fan": "medium"},
                "lights": {"front": False, "back": True},
            }

        def control(self, payload):
            self.requests.append(payload)
            return {"accepted": True, **payload}

    room = FakeRoomController()
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path,
        room_controller=room,
        door_access_path=tmp_path / "door-access.json",
    )
    server_thread = _server_thread(server)
    try:
        server_thread.start()
        client = RemoteClient(f"http://127.0.0.1:{server.httpd.server_port}")
        room_status = client.get_room_status()
        assert room_status["lights"] == {"front": False, "back": True}
        assert room_status["door"]["hardware_configured"] is False
        door = client.set_door_access(
            {"enabled": True, "allowed_roles": ["teacher"], "relock_seconds": 60}
        )
        assert door["policy"] == {
            "enabled": True,
            "allowed_roles": ["teacher"],
            "relock_seconds": 60,
        }
        result = client.send_room_control(
            {"target": "light", "load": "front", "state": True}
        )
        assert result["accepted"] is True
        assert room.requests == [{"target": "light", "load": "front", "state": True}]
    finally:
        if server_thread.ident is not None:
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)


def test_remote_bridge_exposes_day_attendance_with_exact_recording_links(tmp_path, monkeypatch) -> None:
    attendance_path = tmp_path / "attendance.sqlite3"
    recordings_root = tmp_path / "recordings"
    recordings_root.mkdir()
    store = AttendanceStore(attendance_path, run_id="remote-test")
    store.record_presence(
        label="Alice",
        camera_role="inside",
        track_id=7,
        timestamp_ms=time.monotonic() * 1000.0,
        confidence=0.94,
    )
    store.flush()
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path / "ipc",
        attendance_path=attendance_path,
        recordings_root=recordings_root,
    )
    located: list[tuple[str, list[float]]] = []

    def locate(day: str, occurred_at: list[float]):
        located.append((day, list(occurred_at)))
        return [
            {
                "session_id": "20261001_120000_test",
                "at_seconds": 12.5,
                "timing_quality": "source_indexed",
            }
            for _ in occurred_at
        ]

    monkeypatch.setattr(server.recordings, "footage_links", locate)
    server_thread = _server_thread(server)
    try:
        server_thread.start()
        connection = http.client.HTTPConnection("127.0.0.1", server.httpd.server_port, timeout=3.0)
        connection.request("GET", f"/api/v1/attendance?date={time.strftime('%Y-%m-%d')}")
        response = connection.getresponse()
        payload = json.loads(response.read().decode("utf-8"))
        connection.close()
        assert response.status == 200
        assert payload["available"] is True
        assert payload["journal_available"] is True
        assert payload["journal_complete"] is True
        assert payload["recording_available"] is True
        assert len(payload["events"]) == 1
        assert payload["events"][0]["subject_id"] == "known:Alice"
        assert payload["events"][0]["kind"] == "seen_inside"
        assert "recording_session_id" not in payload["events"][0]
        assert located == []

        occurred_at = float(payload["events"][0]["occurred_at"])
        connection = http.client.HTTPConnection("127.0.0.1", server.httpd.server_port, timeout=3.0)
        connection.request("GET", f"/api/v1/recordings/locate?at={occurred_at}")
        response = connection.getresponse()
        location = json.loads(response.read().decode("utf-8"))
        connection.close()
        assert response.status == 200
        assert location == {
            "available": True,
            "session_id": "20261001_120000_test",
            "at_seconds": 12.5,
            "timing_quality": "source_indexed",
        }
        assert located == [(server.recordings.site_day(occurred_at), [occurred_at])]

        def gap_only(day, times, *, gap):
            gap.update(previous_end=times[0] - 1, next_at=times[0] + 2)
            return [None]

        monkeypatch.setattr(server.recordings, "footage_links", gap_only)
        connection = http.client.HTTPConnection("127.0.0.1", server.httpd.server_port, timeout=3.0)
        connection.request("GET", f"/api/v1/recordings/locate?at={occurred_at}&gap=1")
        response = connection.getresponse()
        assert json.loads(response.read()) == {
            "available": False, "previous_end": occurred_at - 1, "next_at": occurred_at + 2,
        }
        connection.close()
    finally:
        if server_thread.ident is not None:
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)


def test_remote_bridge_exposes_revisioned_unnamed_passages(tmp_path, monkeypatch) -> None:
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path / "ipc",
        recordings_root=tmp_path / "recordings",
    )
    monkeypatch.setattr(
        server.recordings,
        "unnamed_passages",
        lambda day: {
            "available": True,
            "date": day,
            "revision": "unnamed-r1",
            "events": [{
                "event_id": "passage:run:1",
                "session_id": "session",
                "occurred_at": 10.0,
                "recording_at_seconds": 1.0,
                "direction": "entry",
                "confidence": 0.9,
                "timing_quality": "source_indexed",
            }],
        },
    )
    server_thread = _server_thread(server)
    try:
        server_thread.start()
        connection = http.client.HTTPConnection("127.0.0.1", server.httpd.server_port, timeout=3.0)
        connection.request("GET", "/api/v1/attendance/unnamed?date=2026-08-25")
        response = connection.getresponse()
        payload = json.loads(response.read().decode("utf-8"))
        connection.close()
        assert response.status == 200
        assert payload["revision"] == "unnamed-r1"
        assert len(payload["events"]) == 1

        connection = http.client.HTTPConnection("127.0.0.1", server.httpd.server_port, timeout=3.0)
        connection.request(
            "GET",
            "/api/v1/attendance/unnamed?date=2026-08-25&revision=unnamed-r1",
        )
        response = connection.getresponse()
        unchanged = json.loads(response.read().decode("utf-8"))
        connection.close()
        assert response.status == 200
        assert unchanged == {
            "available": True,
            "date": "2026-08-25",
            "revision": "unnamed-r1",
            "unchanged": True,
        }
    finally:
        if server_thread.ident is not None:
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)


def test_remote_bridge_exposes_date_scoped_recording_catalog(tmp_path) -> None:
    recordings = tmp_path / "recordings"
    session = recordings / "20260825_120000_deadbeef"
    session.mkdir(parents=True)
    video_path = session / "camera_a.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        4.0,
        (64, 48),
    )
    assert writer.isOpened()
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    frame[:, :, 2] = 180
    for _ in range(4):
        writer.write(frame)
    writer.release()
    (session / "samples.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "sample_index": index,
                    "tracks": {
                        "A": {
                            "frame_size": [64, 48],
                            "tracks": [{"bbox": [16, 12, 48, 36], "is_known": False}],
                        }
                    },
                }
            )
            for index in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    (session / "manifest.json").write_text(
        json.dumps(
            {
                "session_id": session.name,
                "state": "complete",
                "started_at": "2026-08-25T05:00:00.000+00:00",
                "duration_seconds": 60.0,
                "target_fps": 15.0,
                "payload_bytes": 1234,
                "paired_samples": 900,
                "dropped_pairs": 0,
                "videos": {"A": "camera_a.avi"},
                "cameras": {"A": {"role": "inside_cam"}},
                "samples_file": "samples.jsonl",
                "metadata": {"retention_class": "event"},
            }
        ),
        encoding="utf-8",
    )
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path / "ipc",
        recordings_root=recordings,
    )
    server_thread = _server_thread(server)
    try:
        server_thread.start()
        client = RemoteClient(f"http://127.0.0.1:{server.httpd.server_port}")
        payload = client.get_recordings("2026-08-25")
        assert payload["available"] is True
        assert payload["date"] == "2026-08-25"
        assert len(payload["recordings"]) == 1
        assert payload["recordings"][0]["session_id"] == session.name
        assert payload["recordings"][0]["playable"] is True

        connection = http.client.HTTPConnection(
            "127.0.0.1",
            server.httpd.server_port,
            timeout=10.0,
        )
        try:
            connection.request(
                "GET",
                f"/api/v1/recordings/{session.name}/frame/A?at=0.5&boxes=1",
                headers={"Accept": "image/jpeg"},
            )
            response = connection.getresponse()
            body = response.read()
            assert response.status == 200
            assert response.getheader("Content-Type") == "image/jpeg"
            assert float(response.getheader("X-SmartCampus-Source-Fps") or 0) == pytest.approx(4.0, rel=0.05)
            assert int(response.getheader("X-SmartCampus-Track-Count") or 0) == 1
            decoded = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert decoded is not None
            assert decoded.shape == (48, 64, 3)
        finally:
            connection.close()
    finally:
        if server_thread.ident is not None:
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)


def test_remote_bridge_exposes_revisioned_recording_calendar(tmp_path, monkeypatch) -> None:
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path / "ipc",
        recordings_root=tmp_path / "recordings",
    )
    monkeypatch.setattr(
        server.recordings,
        "day_summaries_payload",
        lambda requested_revision="": (
            {"available": True, "revision": "calendar-r1", "unchanged": True}
            if requested_revision == "calendar-r1"
            else {
                "available": True,
                "revision": "calendar-r1",
                "days": [{"date": "2026-10-19", "coverage_seconds": 3600.0}],
            }
        ),
    )
    server_thread = _server_thread(server)
    try:
        server_thread.start()
        connection = http.client.HTTPConnection("127.0.0.1", server.httpd.server_port, timeout=3.0)
        connection.request("GET", "/api/v1/recordings/calendar")
        response = connection.getresponse()
        payload = json.loads(response.read().decode("utf-8"))
        connection.close()
        assert response.status == 200
        assert payload["days"] == [{"date": "2026-10-19", "coverage_seconds": 3600.0}]

        connection = http.client.HTTPConnection("127.0.0.1", server.httpd.server_port, timeout=3.0)
        connection.request("GET", "/api/v1/recordings/calendar?revision=calendar-r1")
        response = connection.getresponse()
        unchanged = json.loads(response.read().decode("utf-8"))
        connection.close()
        assert response.status == 200
        assert unchanged == {"available": True, "revision": "calendar-r1", "unchanged": True}
    finally:
        if server_thread.ident is not None:
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)


def test_remote_bridge_exposes_exact_candidate_faces_without_vectors(tmp_path) -> None:
    candidate_db = tmp_path / "candidate_faces.sqlite3"
    store = CandidateFaceStore(
        candidate_db,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.0,
        max_captures=100,
        max_captures_per_encounter=3,
    )
    expected_face = np.repeat(
        np.random.default_rng(37).integers(60, 180, (112, 112, 1), dtype=np.uint8),
        3,
        axis=2,
    )
    for index, vector in enumerate((
        [1.0, 0.0, 0.0],
        [0.95, 0.31, 0.0],
        [0.95, -0.31, 0.0],
    )):
        assert store.record(
            run_id="review-run",
            slot_id="A",
            camera_role="inside",
            track_id=7,
            track_epoch_frame_index=100,
            frame_index=100 + index,
            timestamp_ms=1_000.0 + index * 500.0,
            embedding=np.asarray(vector, dtype=np.float32),
            embedding_norm=20.0,
            aligned_face=expected_face,
            pad_status="live",
            pad_live_score=0.99,
            decision_status="unknown",
            best_score=0.20,
            face_bbox=(10, 20, 110, 140),
            track_bbox=(0, 0, 140, 300),
            quality_metrics={"inter_eye_distance_px": 45},
            association_ambiguous=False,
        )
    store.flush()
    store.close()

    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path / "ipc",
        production_config_path=Path("pipeline/runtime/config.json"),
        face_candidate_db_path=candidate_db,
    )
    server_thread = _server_thread(server)
    try:
        server_thread.start()
        client = RemoteClient(f"http://127.0.0.1:{server.httpd.server_port}")
        payload = client.get_face_gallery_review()
        encoded = json.dumps(payload)
        assert payload["available"] is True
        assert payload["mode"] == "capture_review"
        assert payload["automatic_linking"] is False
        assert payload["grouping_role"] == "suggestion_only"
        assert len(payload["encounters"]) == 1
        encounter = payload["encounters"][0]
        assert len(encounter["encounter_id"]) == 16
        assert encounter["capture_count"] == 3
        assert payload["review_store"]["stores_face_pixels"] is True
        capture = encounter["captures"][0]
        assert capture["face_width"] == 112
        assert capture["face_height"] == 112
        assert capture["image_path"].endswith(f"/{capture['capture_id']}/image")
        assert '"embedding":' not in encoded.casefold()
        assert payload["revision"]

        connection = http.client.HTTPConnection(
            "127.0.0.1", server.httpd.server_port, timeout=5.0,
        )
        try:
            connection.request(
                "GET",
                "/api/v1/face-gallery/review"
                f"?revision={payload['revision']}",
            )
            response = connection.getresponse()
            unchanged = json.loads(response.read())
            assert response.status == 200
            assert unchanged == {
                "available": True,
                "revision": payload["revision"],
                "unchanged": True,
            }
        finally:
            connection.close()

        (tmp_path / "enrollment_registry.json").write_text(
            json.dumps({
                "stores": [{
                    "embedding_backend": "adaface-test-rgb-v1",
                    "identities": [{
                        "label": "other-known-person",
                        "enabled": True,
                        "embeddings": [[0.0, 1.0, 0.0]],
                    }],
                }],
            }),
            encoding="utf-8",
        )
        connection = http.client.HTTPConnection(
            "127.0.0.1", server.httpd.server_port, timeout=5.0,
        )
        try:
            connection.request(
                "GET",
                "/api/v1/face-gallery/review"
                f"?revision={payload['revision']}",
            )
            response = connection.getresponse()
            changed = json.loads(response.read())
            assert response.status == 200
            assert changed.get("unchanged") is not True
            assert changed["revision"] != payload["revision"]
            assert changed["grouping_role"] == "suggestion_only"
            assert changed["lifecycle"]["full_profiles_loaded"] == 1
        finally:
            connection.close()

        (tmp_path / "half_lifecycle_state.json").write_text("{}", encoding="utf-8")
        connection = http.client.HTTPConnection(
            "127.0.0.1", server.httpd.server_port, timeout=5.0,
        )
        try:
            connection.request(
                "GET",
                "/api/v1/face-gallery/review"
                f"?view=lifecycle&revision={changed['revision']}",
            )
            response = connection.getresponse()
            lifecycle_view = json.loads(response.read())
            assert response.status == 200
            assert lifecycle_view.get("unchanged") is not True
            assert lifecycle_view["revision"] != changed["revision"]
            assert lifecycle_view["profiles"] == []
        finally:
            connection.close()

        image_bytes = client.get_face_gallery_capture_image(capture["capture_id"])
        decoded = cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        np.testing.assert_array_equal(decoded, expected_face)

        connection = http.client.HTTPConnection(
            "127.0.0.1", server.httpd.server_port, timeout=5.0,
        )
        try:
            connection.request("GET", capture["image_path"])
            response = connection.getresponse()
            response.read()
            assert response.status == 200
            assert response.getheader("Content-Type") == "image/png"
            assert response.getheader("Cache-Control") == "private, no-store"
        finally:
            connection.close()
    finally:
        if server_thread.ident is not None:
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)


def test_remote_face_gallery_review_actions_link_split_and_delete_pixels(tmp_path) -> None:
    candidate_db = tmp_path / "candidate_faces.sqlite3"
    store = CandidateFaceStore(
        candidate_db,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.0,
        max_captures=100,
        max_captures_per_encounter=3,
    )
    for track_id, vector, value in (
        (100, [1.0, 0.0, 0.0], 30),
        (200, [0.99, 0.02, 0.0], 60),
    ):
        face = np.repeat(
            np.random.default_rng(value).integers(60, 180, (112, 112, 1), dtype=np.uint8),
            3,
            axis=2,
        )
        assert store.record(
            run_id="review-run",
            slot_id="A",
            camera_role="inside",
            track_id=track_id,
            track_epoch_frame_index=track_id,
            frame_index=track_id,
            timestamp_ms=float(track_id * 10),
            embedding=np.asarray(vector, dtype=np.float32),
            embedding_norm=20.0,
            aligned_face=face,
            pad_status="live",
            pad_live_score=0.99,
            decision_status="unknown",
            best_score=0.20,
            face_bbox=(10, 20, 110, 140),
            track_bbox=(0, 0, 140, 300),
            quality_metrics={"inter_eye_distance_px": 45},
            association_ambiguous=False,
        )
    store.flush()
    store.close()

    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path / "ipc",
        production_config_path=Path("pipeline/runtime/config.json"),
        face_candidate_db_path=candidate_db,
    )
    server_thread = _server_thread(server)

    try:
        server_thread.start()
        client = RemoteClient(f"http://127.0.0.1:{server.httpd.server_port}")
        initial = client.get_face_gallery_review()
        ids = sorted(item["encounter_id"] for item in initial["encounters"])
        assert len(ids) == 2
        first, second = ids

        linked = client.set_face_gallery_review_action("link", first, second, confirmed_encounter_ids=ids)
        assert linked["action"] == "link"
        assert linked["confirmed_encounter_ids"] == ids
        after_link = client.get_face_gallery_review()
        assert len({item["profile_id"] for item in after_link["encounters"]}) == 1
        assert {item["profile_size"] for item in after_link["encounters"]} == {2}
        assert after_link["review_store"]["linked_profiles"] == 1
        assert after_link["review_store"]["review_actions"] == 1

        with pytest.raises(RuntimeError, match="split linked encounters"):
            client.set_face_gallery_review_action("cannot_link", first, second)

        split = client.set_face_gallery_review_action("split", first)
        assert split["action"] == "split"
        after_split = client.get_face_gallery_review()
        assert len({item["profile_id"] for item in after_split["encounters"]}) == 2
        assert {item["profile_size"] for item in after_split["encounters"]} == {1}
        assert after_split["review_store"]["review_actions"] == 2
        separated = client.set_face_gallery_review_action("cannot_link", first, second)
        assert separated["action"] == "cannot_link"
        after_separate = client.get_face_gallery_review()
        assert {item["cannot_link_count"] for item in after_separate["encounters"]} == {1}
        assert after_separate["review_store"]["cannot_link_pairs"] == 1
        assert after_separate["review_store"]["review_actions"] == 3

        first_capture = next(
            item["captures"][0]["capture_id"]
            for item in after_separate["encounters"]
            if item["encounter_id"] == first
        )
        deleted = client.set_face_gallery_review_action("delete", first)
        assert deleted["action"] == "delete"
        final = client.get_face_gallery_review()
        assert [item["encounter_id"] for item in final["encounters"]] == [second]
        assert final["review_store"]["captures"] == 1
        assert final["review_store"]["deleted_encounters"] == 1

        connection = http.client.HTTPConnection(
            "127.0.0.1", server.httpd.server_port, timeout=5.0,
        )
        try:
            connection.request(
                "GET",
                f"/api/v1/face-gallery/capture/{first_capture}/image",
            )
            response = connection.getresponse()
            response.read()
            assert response.status == 404
        finally:
            connection.close()
    finally:
        if server_thread.ident is not None:
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)


def test_remote_control_reports_reconnecting_engine_channel_cleanly(tmp_path, monkeypatch) -> None:
    def missing_control_socket(*_args, **_kwargs):
        raise FileNotFoundError("control.sock")

    monkeypatch.setattr(
        "ui.dashboard.server.server.send_control_request",
        missing_control_socket,
    )
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path,
        room_controller=None,
    )
    server_thread = _server_thread(server)
    try:
        server_thread.start()
        client = RemoteClient(f"http://127.0.0.1:{server.httpd.server_port}")
        with pytest.raises(RuntimeError, match="Engine control channel is reconnecting"):
            client.send_control("camera.controls.get", {"slot_id": "A"})
    finally:
        if server_thread.ident is not None:
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)


def test_candidate_review_mutation_waits_for_promotion(tmp_path, monkeypatch) -> None:
    candidate_db = tmp_path / "candidate_faces.sqlite3"
    store = CandidateFaceStore(
        candidate_db,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.0,
        max_captures=10,
        max_captures_per_encounter=1,
    )
    assert store.record(
        run_id="review-run",
        slot_id="A",
        camera_role="inside",
        track_id=1,
        track_epoch_frame_index=1,
        frame_index=1,
        timestamp_ms=1_000.0,
        embedding=np.asarray([1.0, 0.0], dtype=np.float32),
        embedding_norm=20.0,
        aligned_face=np.repeat(
            np.random.default_rng(60).integers(60, 180, (112, 112, 1), dtype=np.uint8),
            3,
            axis=2,
        ),
        pad_status="live",
        pad_live_score=0.99,
        decision_status="unknown",
        best_score=0.20,
        face_bbox=(10, 20, 110, 140),
        track_bbox=(0, 0, 140, 300),
        quality_metrics={"inter_eye_distance_px": 45},
        association_ambiguous=False,
    )
    store.flush()
    store.close()

    promotion_started = threading.Event()
    release_promotion = threading.Event()

    def held_promotion(_path, request, *, timeout):
        assert timeout == 60.0
        promotion_started.set()
        assert release_promotion.wait(timeout=3.0)
        return ControlResponse.success(request.request_id, {"promoted": True})

    monkeypatch.setattr(
        "ui.dashboard.server.server.send_control_request",
        held_promotion,
    )
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path / "ipc",
        room_controller=None,
        face_candidate_db_path=candidate_db,
    )
    server_thread = _server_thread(server)
    promotion_errors: list[Exception] = []
    review_errors: list[Exception] = []
    try:
        server_thread.start()
        client = RemoteClient(f"http://127.0.0.1:{server.httpd.server_port}")
        encounter_id = client.get_face_gallery_review()["encounters"][0]["encounter_id"]

        def promote() -> None:
            try:
                client.send_control(
                    "face_gallery.promote",
                    {"encounter_id": encounter_id, "label": "alice"},
                )
            except Exception as exc:  # pragma: no cover - asserted below
                promotion_errors.append(exc)

        def review() -> None:
            try:
                client.set_face_gallery_review_action("delete", encounter_id)
            except Exception as exc:  # pragma: no cover - asserted below
                review_errors.append(exc)

        promotion_thread = threading.Thread(target=promote, daemon=True)
        review_thread = threading.Thread(target=review, daemon=True)
        promotion_thread.start()
        if not promotion_started.wait(timeout=2.0):
            promotion_thread.join(timeout=0.2)
            raise AssertionError(
                f"promotion request did not reach control stub: {promotion_errors!r}"
            )
        review_thread.start()
        time.sleep(0.1)
        assert review_thread.is_alive()

        release_promotion.set()
        promotion_thread.join(timeout=3.0)
        review_thread.join(timeout=3.0)
        assert not promotion_thread.is_alive()
        assert not review_thread.is_alive()
        assert promotion_errors == []
        assert review_errors == []
        assert client.get_face_gallery_review()["encounters"] == []
    finally:
        release_promotion.set()
        if server_thread.ident is not None:
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)


def test_remote_manual_room_control_uses_automation_serialization(tmp_path) -> None:
    class FakeRoomController:
        def status(self):
            return {
                "available": True,
                "ac": {"power": False, "mode": "cool", "temperature": 23, "fan": "auto"},
                "lights": {"front": False, "back": False},
            }

        def control(self, _payload):
            raise AssertionError("manual control should go through automation")

    class FakeAutomation:
        def __init__(self) -> None:
            self.requests = []

        def start(self):
            pass

        def close(self):
            pass

        def snapshot(self):
            return {}

        def control_manual(self, payload):
            self.requests.append(dict(payload))
            return {"accepted": True, **payload}

    room = FakeRoomController()
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path,
        room_controller=room,
    )
    automation = FakeAutomation()
    server.room_automation = automation
    server_thread = _server_thread(server)
    try:
        server_thread.start()
        client = RemoteClient(f"http://127.0.0.1:{server.httpd.server_port}")
        result = client.send_room_control({"target": "light", "load": "front", "state": True})
        assert result["accepted"] is True
        assert automation.requests == [{"target": "light", "load": "front", "state": True}]
    finally:
        if server_thread.ident is not None:
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)
def test_service_cpu_is_unknown_across_missing_counter(monkeypatch):
    from ui.dashboard.server import resources

    times = iter((1_000_000_000, 2_000_000_000, 3_000_000_000, 4_000_000_000))
    monkeypatch.setattr(resources.time, "monotonic_ns", lambda: next(times))
    monkeypatch.setattr(resources, "_cpu_times", lambda: {})
    monkeypatch.setattr(resources, "_read_int", lambda _path: None)
    current = [100_000]
    monkeypatch.setattr(resources, "_cgroup_cpu_usage_usec", lambda path:
                        current[0] if path.name == "smartcampus-engine.service" else None)
    sampler = resources.HostResourceSampler(uid=1000)
    first = sampler.snapshot()
    assert set(first["services"]) == {
        "engine", "terminal", "recorder", "media", "remote", "shared", "telemetry"
    }
    assert first["services"]["engine"]["cpu_percent"] is None
    current[0] = None
    assert sampler.snapshot()["services"]["engine"]["cpu_percent"] is None
    current[0] = 500_000
    assert sampler.snapshot()["services"]["engine"]["cpu_percent"] is None
    current[0] = 600_000
    assert sampler.snapshot()["services"]["engine"]["cpu_percent"] == 10.0


def test_service_presence_requires_tasks_and_preserves_unknown(monkeypatch):
    from ui.dashboard.server import resources

    monkeypatch.setattr(resources, "_cpu_times", lambda: {})
    monkeypatch.setattr(resources, "_cgroup_cpu_usage_usec", lambda _path: None)
    with monkeypatch.context() as patch:
        patch.setattr(resources.Path, "exists", lambda _path: True)
        patch.setattr(resources, "_read_int", lambda path: 0 if path.name == "pids.current" else None)
        stopped = resources.HostResourceSampler(uid=1000).snapshot()
        assert stopped["services"]["media"]["active"] is False
        patch.setattr(resources, "_read_int", lambda _path: None)
        unknown = resources.HostResourceSampler(uid=1000).snapshot()
        assert unknown["services"]["shared"]["active"] is None


def test_viewers_share_the_same_resource_sampling_window(monkeypatch):
    from ui.dashboard.server import resources

    times = iter((1_000_000_000, 1_100_000_000, 2_000_000_000, 2_100_000_000))
    monkeypatch.setattr(resources.time, "monotonic_ns", lambda: next(times))
    monkeypatch.setattr(resources, "_cpu_times", lambda: {})
    monkeypatch.setattr(resources, "_read_int", lambda _path: None)
    current = [100_000]
    monkeypatch.setattr(resources, "_cgroup_cpu_usage_usec", lambda path:
                        current[0] if path.name == "smartcampus-engine.service" else None)
    sampler = resources.HostResourceSampler(uid=1000)
    first = sampler.snapshot()
    current[0] = 400_000
    second_viewer = sampler.snapshot()
    assert second_viewer["sampled_at_monotonic_ns"] == first["sampled_at_monotonic_ns"]
    assert second_viewer["services"]["engine"]["cpu_percent"] is None
    next_window = sampler.snapshot()
    assert next_window["services"]["engine"]["cpu_percent"] == 30.0
    current[0] = 500_000
    assert sampler.snapshot()["services"]["engine"]["cpu_percent"] == 30.0
