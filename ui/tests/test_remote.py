from __future__ import annotations

import json
import socket
import threading
import time

import numpy as np
import pytest

from smartcampus.runtime.control_ipc import ControlServer
from smartcampus.runtime.attendance import AttendanceStore
from ui.remote.client import RemoteClient, normalize_remote_url
from smartcampus.runtime.remote_server import RemoteServer
from smartcampus.runtime.preview_ipc import PreviewStreamWriter, write_status


def _wait_for_preview(reader, *, timeout: float = 3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        item = reader.read()
        if item is not None:
            return item
        time.sleep(0.02)
    raise AssertionError("remote preview did not arrive")


def test_normalize_remote_url_defaults_to_tailscale_bridge_port() -> None:
    assert normalize_remote_url("100.90.80.70") == "http://100.90.80.70:8765"
    assert normalize_remote_url("jetson-campus:9000") == "http://jetson-campus:9000"
    assert normalize_remote_url("https://jetson-campus") == "https://jetson-campus:8765"

    with pytest.raises(ValueError):
        normalize_remote_url("http://jetson-campus/path")


def test_remote_bridge_reuses_preview_status_and_control_ipc(tmp_path) -> None:
    writer = PreviewStreamWriter("A", ipc_dir=tmp_path, max_width=64, max_height=48)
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
        preview_fps=30.0,
        jpeg_quality=80,
        recorder_status_path=tmp_path / "recorder-status.json",
    )
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    reader = None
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
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        frame[:, :, 1] = 180
        writer.publish(frame, frame_index=7)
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

        reader = client.preview_reader("A")
        preview = _wait_for_preview(reader)
        assert preview.slot_id == "A"
        assert preview.frame_index == 7
        assert preview.frame.shape == (48, 64, 3)
        assert preview.age_seconds < 1.0

        streamed_status = client.get_status()
        assert streamed_status is not None
        transport = streamed_status["remote_transport"]
        assert transport["active"] is True
        assert transport["output_fps"]["A"]["lifetime_count"] >= 1
        assert transport["metrics"]["encode_A_ms"]["lifetime_count"] >= 1
        assert transport["metrics"]["jpeg_A_kib"]["lifetime_count"] >= 1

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
        writer.close(unlink=True)


def test_remote_bridge_token_is_enforced(tmp_path) -> None:
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path,
        token="secret-token",
    )
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    try:
        write_status({"state": "running", "pid": 1, "streams": {}}, ipc_dir=tmp_path)
        server_thread.start()
        base_url = f"http://127.0.0.1:{server.httpd.server_port}"
        assert RemoteClient(base_url, token="secret-token").get_status() is not None
        with pytest.raises(RuntimeError, match="unauthorized"):
            RemoteClient(base_url, token="wrong-token").get_status()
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
    )
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    try:
        server_thread.start()
        client = RemoteClient(f"http://127.0.0.1:{server.httpd.server_port}")
        assert client.get_room_status()["lights"] == {"front": False, "back": True}
        result = client.send_room_control(
            {"target": "light", "load": "front", "state": True}
        )
        assert result["accepted"] is True
        assert room.requests == [{"target": "light", "load": "front", "state": True}]
    finally:
        if server_thread.ident is not None:
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)


def test_remote_bridge_exposes_persistent_attendance_history(tmp_path) -> None:
    attendance_path = tmp_path / "attendance.sqlite3"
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
    )
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    try:
        server_thread.start()
        client = RemoteClient(f"http://127.0.0.1:{server.httpd.server_port}")
        payload = client.get_attendance()
        assert payload["available"] is True
        assert len(payload["events"]) == 1
        assert payload["events"][0]["subject_id"] == "known:Alice"
        assert payload["events"][0]["kind"] == "seen_inside"
    finally:
        if server_thread.ident is not None:
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)
