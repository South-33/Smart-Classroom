from __future__ import annotations

import http.client
import threading
import time

import numpy as np
from PIL import Image, ImageGrab

from pipeline.preview.ipc import PreviewStreamWriter
from ui.dashboard.server.media import RemotePreviewEncoder
from ui.dashboard.server.media_ipc import EncodedPreview, EncodedPreviewStreamWriter
from ui.dashboard.server.media_source import SharedPreviewSource
from ui.dashboard.server.protocol import STREAM_HEADER, STREAM_MAGIC, STREAM_VERSION
from ui.dashboard.server.server import RemoteServer


def _item(*, generation: str = "a" * 48, sequence: int = 2, age_seconds: float = 0.0) -> EncodedPreview:
    captured_at_ns = time.monotonic_ns() - int(age_seconds * 1_000_000_000)
    return EncodedPreview(
        slot_id="A",
        generation_key=generation,
        sequence=sequence,
        frame_index=1,
        captured_at_ns=captured_at_ns,
        published_at_ns=captured_at_ns + 1,
        jpeg=b"jpeg",
    )


def test_snapshot_rejects_stale_cached_first_frame(tmp_path):
    writer = EncodedPreviewStreamWriter("A", ipc_dir=tmp_path)
    source = SharedPreviewSource(ipc_dir=tmp_path, consumer="test", slot_ids=("A",))
    try:
        writer.publish(_item(age_seconds=2.0))
        assert source.snapshot("A", wait_seconds=0.0, max_age_seconds=1.0) is None

        fresh = _item(age_seconds=0.01)
        writer.publish(fresh)
        assert source.snapshot("A", wait_seconds=0.0, max_age_seconds=1.0) == fresh
    finally:
        source.close()
        writer.close(unlink=True)


def test_snapshot_allows_sequence_reset_only_with_new_generation(tmp_path):
    writer = EncodedPreviewStreamWriter("A", ipc_dir=tmp_path)
    source = SharedPreviewSource(ipc_dir=tmp_path, consumer="test", slot_ids=("A",))
    try:
        restarted = _item(generation="b" * 48, sequence=2, age_seconds=0.01)
        writer.publish(restarted)

        assert source.snapshot(
            "A",
            after_sequence=2,
            after_generation="a" * 48,
            wait_seconds=0.0,
        ) == restarted
        assert source.snapshot(
            "A",
            after_sequence=2,
            after_generation="b" * 48,
            wait_seconds=0.0,
        ) is None
    finally:
        source.close()
        writer.close(unlink=True)


def test_stream_route_sends_v2_frame_and_generation(tmp_path):
    media = RemotePreviewEncoder(ipc_dir=tmp_path)
    media.start()
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path,
        room_controller=None,
        recordings_root=tmp_path / "recordings",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    with PreviewStreamWriter("A", ipc_dir=tmp_path, max_width=8, max_height=8) as writer:
        writer.publish(np.full((8, 8, 3), 50, dtype=np.uint8), frame_index=9)
        thread.start()
        connection = http.client.HTTPConnection(
            "127.0.0.1",
            server.httpd.server_port,
            timeout=3.0,
        )
        try:
            connection.request("GET", "/api/v1/stream/A")
            response = connection.getresponse()
            assert response.status == 200
            assert response.getheader("X-SmartCampus-Generation")
            header = response.read(STREAM_HEADER.size)
            (
                magic,
                version,
                sequence,
                frame_index,
                captured_at_ns,
                published_at_ns,
                source_age_ns,
                jpeg_length,
            ) = STREAM_HEADER.unpack(header)
            assert magic == STREAM_MAGIC
            assert version == STREAM_VERSION
            assert sequence > 0
            assert frame_index == 9
            assert captured_at_ns > 0
            assert published_at_ns > 0
            assert source_age_ns >= 0
            assert jpeg_length > 0
            assert len(response.read(jpeg_length)) == jpeg_length
        finally:
            connection.close()
            server.httpd.shutdown()
            thread.join(timeout=3.0)
            media.close()


def test_stream_route_sends_terminal_stream(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ImageGrab,
        "grab",
        lambda **kwargs: Image.new("RGB", (1080, 1920), "gray"),
    )
    media = RemotePreviewEncoder(ipc_dir=tmp_path)
    media.start()
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path,
        room_controller=None,
        recordings_root=tmp_path / "recordings",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    with PreviewStreamWriter("B", ipc_dir=tmp_path, max_width=16, max_height=9) as writer:
        writer.publish(np.full((9, 16, 3), 120, dtype=np.uint8), frame_index=1)
        thread.start()
        connection = http.client.HTTPConnection(
            "127.0.0.1",
            server.httpd.server_port,
            timeout=3.0,
        )
        try:
            connection.request("GET", "/api/v1/stream/TERMINAL")
            response = connection.getresponse()
            assert response.status == 200
            assert response.getheader("X-SmartCampus-Generation")
            header = response.read(STREAM_HEADER.size)
            (
                magic,
                version,
                sequence,
                frame_index,
                captured_at_ns,
                published_at_ns,
                source_age_ns,
                jpeg_length,
            ) = STREAM_HEADER.unpack(header)
            assert magic == STREAM_MAGIC
            assert version == STREAM_VERSION
            assert sequence > 0
            assert jpeg_length > 0
            jpeg_bytes = response.read(jpeg_length)
            assert len(jpeg_bytes) == jpeg_length
            assert jpeg_bytes.startswith(b"\xff\xd8")
            assert published_at_ns >= captured_at_ns
        finally:
            connection.close()
            server.httpd.shutdown()
            thread.join(timeout=3.0)
            media.close()


def test_slow_lcd_capture_does_not_block_camera_encoder(tmp_path, monkeypatch):
    capturing = threading.Event()
    release = threading.Event()
    def grab(**_kwargs):
        capturing.set()
        assert release.wait(2.0)
        return Image.new("RGB", (1080, 1920), "gray")
    monkeypatch.setattr(ImageGrab, "grab", grab)
    encoder = RemotePreviewEncoder(ipc_dir=tmp_path, slot_ids=("A",))
    encoder.start()
    source = SharedPreviewSource(ipc_dir=tmp_path, consumer="test", slot_ids=("A",))
    try:
        assert not capturing.is_set()
        source.request("TERMINAL")
        assert capturing.wait(1.0)
        with PreviewStreamWriter("A", ipc_dir=tmp_path, max_width=8, max_height=8) as writer:
            writer.publish(np.full((8, 8, 3), 50, dtype=np.uint8), frame_index=9)
            assert source.snapshot("A", wait_seconds=.5) is not None
    finally:
        release.set()
        source.close()
        encoder.close()


def test_lcd_failure_is_visible_without_breaking_camera_preview(tmp_path, monkeypatch):
    def unavailable(**_kwargs):
        raise OSError("display disconnected")
    monkeypatch.setattr(ImageGrab, "grab", unavailable)
    media = RemotePreviewEncoder(ipc_dir=tmp_path)
    media.start()
    server = RemoteServer(
        host="127.0.0.1", port=0, ipc_dir=tmp_path,
        room_controller=None, recordings_root=tmp_path / "recordings",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(
        "127.0.0.1", server.httpd.server_port, timeout=3.0,
    )
    try:
        connection.request("GET", "/api/v1/stream/TERMINAL")
        response = connection.getresponse()
        assert response.status == 503
        assert server.previews.terminal_error == "display disconnected"
        with PreviewStreamWriter("A", ipc_dir=tmp_path, max_width=8, max_height=8) as writer:
            writer.publish(np.full((8, 8, 3), 50, dtype=np.uint8), frame_index=9)
            assert server.previews.snapshot("A", wait_seconds=.5) is not None
    finally:
        connection.close()
        server.httpd.shutdown()
        thread.join(timeout=3.0)
        media.close()
