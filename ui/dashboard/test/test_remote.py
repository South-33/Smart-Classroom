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

from pipeline.production.control_ipc import ControlServer
from pipeline.production.attendance.store import AttendanceStore
from pipeline.production.recognition.shadow_gallery import ShadowFaceGalleryStore
from ui.dashboard.client.client import RemoteClient
from ui.dashboard.server.server import RemoteServer
from pipeline.production.preview.ipc import PreviewStreamWriter, write_status


def _wait_for_preview(reader, *, timeout: float = 3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        item = reader.read()
        if item is not None:
            return item
        time.sleep(0.02)
    raise AssertionError("remote preview did not arrive")


def _server_thread(server: RemoteServer) -> threading.Thread:
    # Production keeps a relaxed 500 ms HTTP poll because shutdown is rare.
    # Tests start/stop a bridge per scenario, so avoid paying that idle wait
    # repeatedly while still exercising the full server lifecycle.
    return threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.01},
        daemon=True,
    )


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
    server_thread = _server_thread(server)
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


def test_remote_bridge_shutdown_closes_active_preview_stream(tmp_path) -> None:
    writer = PreviewStreamWriter("A", ipc_dir=tmp_path, max_width=64, max_height=48)
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path,
        preview_fps=30.0,
        jpeg_quality=80,
    )
    server_thread = _server_thread(server)
    reader = None
    try:
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        frame[:, :, 1] = 180
        writer.publish(frame, frame_index=1)
        server_thread.start()
        reader = RemoteClient(
            f"http://127.0.0.1:{server.httpd.server_port}"
        ).preview_reader("A")
        assert _wait_for_preview(reader).frame_index == 1

        server.shutdown()
        server_thread.join(timeout=3.0)

        assert not server_thread.is_alive()
    finally:
        if reader is not None:
            reader.close()
        if server_thread.is_alive():
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)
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


def test_remote_bridge_serves_compiled_dashboard(tmp_path) -> None:
    dashboard = tmp_path / "dashboard"
    dashboard.mkdir()
    (dashboard / "index.html").write_text(
        "<!doctype html><title>SmartCampus</title><div id=\"root\">dashboard</div>",
        encoding="utf-8",
    )
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path / "ipc",
        dashboard_dir=dashboard,
        room_controller=None,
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
        assert "SmartCampus" in body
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
    monkeypatch.setattr(
        server.recordings,
        "footage_links",
        lambda _day, occurred_at: [
            {
                "session_id": "20261001_120000_test",
                "at_seconds": 12.5,
                "timing_quality": "source_indexed",
            }
            for _ in occurred_at
        ],
    )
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
        assert payload["events"][0]["recording_session_id"] == "20261001_120000_test"
        assert payload["events"][0]["recording_at_seconds"] == 12.5
        assert payload["events"][0]["recording_timing_quality"] == "source_indexed"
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
            # Full-suite CPU contention can make the first OpenCV decode take
            # a few seconds on Windows. This test verifies the response, not a
            # latency SLA, so leave enough room to avoid aborting a valid JPEG
            # request while the rest of the suite is busy.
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


def test_remote_bridge_exposes_read_only_face_gallery_review_links(tmp_path) -> None:
    recordings = tmp_path / "recordings"
    session = recordings / "20261014_120000_gallery"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(
        json.dumps({
            "session_id": session.name,
            "state": "complete",
            "started_at": "2026-10-14T05:00:00.000+00:00",
            "duration_seconds": 4.0,
            "target_fps": 2.0,
            "samples_file": "samples.jsonl",
        }),
        encoding="utf-8",
    )
    (session / "samples.jsonl").write_text(
        "\n".join(json.dumps({
            "sample_index": index,
            "A": {
                "engine_run_id": "review-run",
                "frame_index": 100 + index,
            },
            "B": {},
        }) for index in range(3)) + "\n",
        encoding="utf-8",
    )

    shadow_db = tmp_path / "face_gallery_shadow.sqlite3"
    store = ShadowFaceGalleryStore(
        shadow_db,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.0,
        max_observations=100,
        require_live_pad=True,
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
            pad_status="live",
            pad_live_score=0.99,
            pad_spoof_score=0.01,
            decision_status="unknown",
            decision_label=None,
            best_label="Private Candidate",
            best_score=0.20,
            second_label="Other Private Candidate",
            second_score=0.10,
            margin=0.10,
            face_bbox=(10, 20, 110, 140),
            track_bbox=(0, 0, 140, 300),
            pose_direction=("FRONT", "LEFT", "RIGHT")[index],
            quality_metrics={"laplacian_var": 80.0 + index},
            association_ambiguous=False,
        )
    store.flush()
    store.close()

    review_db = tmp_path / "provisional_face_reviews.sqlite3"
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path / "ipc",
        recordings_root=recordings,
        production_config_path=Path("pipeline/production/config.json"),
        face_shadow_db_path=shadow_db,
        face_review_db_path=review_db,
    )
    server_thread = _server_thread(server)
    try:
        server_thread.start()
        client = RemoteClient(f"http://127.0.0.1:{server.httpd.server_port}")
        payload = client.get_face_gallery_review()
        encoded = json.dumps(payload)
        assert payload["available"] is True
        assert payload["mode"] == "review_only"
        assert payload["automatic_linking"] is False
        assert payload["suggestions_enabled"] is False
        assert payload["suggestions"] == []
        assert len(payload["encounters"]) == 1
        encounter = payload["encounters"][0]
        assert len(encounter["encounter_id"]) == 16
        assert encounter["sample_count"] == 3
        assert encounter["recording"]["state"] == "exact"
        assert encounter["recording"]["session"] == session.name
        assert encounter["recording_exact_links"] == 3
        assert payload["recording_link_summary"]["exact"] == 3
        assert payload["review_store"] is None
        assert not review_db.exists()
        assert "Private Candidate" not in encoded
        assert "Other Private Candidate" not in encoded
        assert '"embedding"' not in encoded.casefold()
    finally:
        if server_thread.ident is not None:
            server.httpd.shutdown()
            server_thread.join(timeout=3.0)


def test_remote_face_gallery_review_actions_freeze_split_and_tombstone(tmp_path) -> None:
    shadow_db = tmp_path / "face_gallery_shadow.sqlite3"
    store = ShadowFaceGalleryStore(
        shadow_db,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.0,
        max_observations=100,
        require_live_pad=True,
    )
    observation_index = 0
    for epoch, vectors in {
        100: ([1.0, 0.0, 0.0], [0.95, 0.31, 0.0], [0.95, -0.31, 0.0]),
        200: ([0.99, 0.02, 0.0], [0.94, 0.34, 0.0], [0.96, -0.28, 0.0]),
    }.items():
        for vector in vectors:
            assert store.record(
                run_id="review-run",
                slot_id="A",
                camera_role="inside",
                track_id=epoch,
                track_epoch_frame_index=epoch,
                frame_index=100 + observation_index,
                timestamp_ms=1_000.0 + observation_index * 500.0,
                embedding=np.asarray(vector, dtype=np.float32),
                embedding_norm=20.0,
                pad_status="live",
                pad_live_score=0.99,
                pad_spoof_score=0.01,
                decision_status="unknown",
                decision_label=None,
                best_label="Private Candidate",
                best_score=0.20,
                second_label="Other Private Candidate",
                second_score=0.10,
                margin=0.10,
                face_bbox=(10, 20, 110, 140),
                track_bbox=(0, 0, 140, 300),
                pose_direction=("FRONT", "LEFT", "RIGHT")[observation_index % 3],
                quality_metrics={"laplacian_var": 80.0 + observation_index},
                association_ambiguous=False,
            )
            observation_index += 1
    store.flush()
    store.close()

    review_db = tmp_path / "provisional_face_reviews.sqlite3"
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path / "ipc",
        recordings_root=tmp_path / "recordings",
        production_config_path=Path("pipeline/production/config.json"),
        face_shadow_db_path=shadow_db,
        face_review_db_path=review_db,
    )
    server_thread = _server_thread(server)

    def get_review() -> dict:
        connection = http.client.HTTPConnection(
            "127.0.0.1", server.httpd.server_port, timeout=5.0,
        )
        try:
            connection.request("GET", "/api/v1/face-gallery/review")
            response = connection.getresponse()
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
            return payload
        finally:
            connection.close()

    def action(payload: dict) -> tuple[int, dict]:
        connection = http.client.HTTPConnection(
            "127.0.0.1", server.httpd.server_port, timeout=5.0,
        )
        body = json.dumps(payload).encode("utf-8")
        try:
            connection.request(
                "POST",
                "/api/v1/face-gallery/review/action",
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "Content-Length": str(len(body)),
                },
            )
            response = connection.getresponse()
            return response.status, json.loads(response.read().decode("utf-8"))
        finally:
            connection.close()

    try:
        server_thread.start()
        initial = get_review()
        ids = sorted(item["encounter_id"] for item in initial["encounters"])
        assert len(ids) == 2
        first, second = ids

        status, linked = action({
            "action": "link",
            "encounter_id": first,
            "other_encounter_id": second,
        })
        assert status == 200
        assert linked["review_store"]["saved_encounters"] == 2
        assert linked["review_store"]["review_actions"] == 1
        after_link = get_review()
        assert {item["review_state"] for item in after_link["encounters"]} == {"saved"}
        assert len({item["profile_id"] for item in after_link["encounters"]}) == 1
        assert {item["profile_size"] for item in after_link["encounters"]} == {2}
        assert after_link["review_store"]["linked_profile_count"] == 1

        status, rejected = action({
            "action": "cannot_link",
            "encounter_id": first,
            "other_encounter_id": second,
        })
        assert status == 400
        assert "split encounters" in rejected["error"]

        status, split = action({"action": "split", "encounter_id": first})
        assert status == 200
        assert split["review_store"]["review_actions"] == 2
        after_split = get_review()
        assert len({item["profile_id"] for item in after_split["encounters"]}) == 2
        assert {item["profile_size"] for item in after_split["encounters"]} == {1}
        status, separated = action({
            "action": "cannot_link",
            "encounter_id": first,
            "other_encounter_id": second,
        })
        assert status == 200
        assert separated["review_store"]["review_actions"] == 3
        after_separate = get_review()
        assert {item["cannot_link_count"] for item in after_separate["encounters"]} == {1}
        assert after_separate["review_store"]["cannot_link_pairs"] == 1

        status, deleted = action({"action": "delete", "encounter_id": first})
        assert status == 200
        assert deleted["review_store"]["deleted_encounters"] == 1
        final = get_review()
        assert [item["encounter_id"] for item in final["encounters"]] == [second]
        assert final["review_store"]["saved_encounters"] == 1
        assert final["review_store"]["deleted_encounters"] == 1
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
    assert sampler.snapshot()["services"]["engine"]["cpu_percent"] is None
    current[0] = None
    assert sampler.snapshot()["services"]["engine"]["cpu_percent"] is None
    current[0] = 500_000
    assert sampler.snapshot()["services"]["engine"]["cpu_percent"] is None
    current[0] = 600_000
    assert sampler.snapshot()["services"]["engine"]["cpu_percent"] == 10.0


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
