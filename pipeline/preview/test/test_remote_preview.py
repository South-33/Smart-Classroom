from __future__ import annotations

import http.client
import subprocess
import threading
import time

import numpy as np
from PIL import Image, ImageGrab

from pipeline.preview.ipc import PreviewStreamWriter
from ui.dashboard.server.media import RemotePreviewEncoder
from ui.dashboard.server.video_encoder import _ffmpeg_executable
from ui.dashboard.server.media_ipc import (
    EncodedVideoFragment,
    EncodedVideoStreamWriter,
)
from ui.dashboard.server.media_source import SharedPreviewSource
from ui.dashboard.server.protocol import (
    STREAM_HEADER,
    STREAM_MAGIC,
    STREAM_VERSION,
    VIDEO_PACKET_FRAGMENT,
    VIDEO_PACKET_INIT,
    VIDEO_STREAM_HEADER,
    VIDEO_STREAM_MAGIC,
    VIDEO_STREAM_VERSION,
)
from ui.dashboard.server.server import RemoteServer


def _video_item(
    *, generation: str = "a" * 48, sequence: int = 2, age_seconds: float = 0.0,
) -> EncodedVideoFragment:
    captured_at_ns = time.monotonic_ns() - int(age_seconds * 1_000_000_000)
    return EncodedVideoFragment(
        slot_id="A",
        generation_key=generation,
        sequence=sequence,
        frame_index=1,
        captured_at_ns=captured_at_ns,
        published_at_ns=captured_at_ns + 1,
        frame_count=15,
        init_segment=b"init",
        fragment=b"fragment",
    )


def test_snapshot_rejects_stale_cached_first_frame(tmp_path):
    writer = EncodedVideoStreamWriter("A", ipc_dir=tmp_path)
    source = SharedPreviewSource(ipc_dir=tmp_path, consumer="test", slot_ids=("A",))
    try:
        writer.begin_generation("a" * 48, b"init")
        writer.publish(_video_item(age_seconds=2.0))
        assert source.video_snapshot("A", wait_seconds=0.0, max_age_seconds=1.0) is None

        fresh = _video_item(age_seconds=0.01)
        writer.publish(fresh)
        actual = source.video_snapshot("A", wait_seconds=0.0, max_age_seconds=1.0)
        assert actual is not None
        assert actual.sequence == fresh.sequence
        assert actual.fragment == fresh.fragment
    finally:
        source.close()
        writer.close(unlink=True)


def test_snapshot_allows_sequence_reset_only_with_new_generation(tmp_path):
    writer = EncodedVideoStreamWriter("A", ipc_dir=tmp_path)
    source = SharedPreviewSource(ipc_dir=tmp_path, consumer="test", slot_ids=("A",))
    try:
        writer.begin_generation("b" * 48, b"new-init")
        restarted = _video_item(generation="b" * 48, sequence=2, age_seconds=0.01)
        writer.publish(restarted)

        actual = source.video_snapshot(
            "A",
            after_sequence=2,
            after_generation="a" * 48,
            wait_seconds=0.0,
        )
        assert actual is not None and actual.generation_key == "b" * 48
        assert source.video_snapshot(
            "A",
            after_sequence=2,
            after_generation="b" * 48,
            wait_seconds=0.0,
        ) is None
    finally:
        source.close()
        writer.close(unlink=True)


def test_stream_route_sends_video_init_fragment_and_generation(tmp_path):
    writer = EncodedVideoStreamWriter("A", ipc_dir=tmp_path)
    generation = "a" * 48
    writer.begin_generation(generation, b"mp4-init")
    item = _video_item(generation=generation, sequence=7, age_seconds=0.01)
    writer.publish(item)
    server = RemoteServer(
        host="127.0.0.1",
        port=0,
        ipc_dir=tmp_path,
        room_controller=None,
        recordings_root=tmp_path / "recordings",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    try:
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
            assert response.getheader("X-SmartCampus-Generation") == generation
            assert response.getheader("X-SmartCampus-Codec").startswith("video/mp4")
            init_header = VIDEO_STREAM_HEADER.unpack(response.read(VIDEO_STREAM_HEADER.size))
            assert init_header[:3] == (VIDEO_STREAM_MAGIC, VIDEO_STREAM_VERSION, VIDEO_PACKET_INIT)
            assert response.read(init_header[-1]) == b"mp4-init"
            fragment_header = VIDEO_STREAM_HEADER.unpack(response.read(VIDEO_STREAM_HEADER.size))
            assert fragment_header[:3] == (
                VIDEO_STREAM_MAGIC, VIDEO_STREAM_VERSION, VIDEO_PACKET_FRAGMENT,
            )
            assert fragment_header[3] == 7
            assert fragment_header[-2] == 15
            assert response.read(fragment_header[-1]) == b"fragment"
        finally:
            connection.close()
            server.httpd.shutdown()
            thread.join(timeout=3.0)
    finally:
        writer.close(unlink=True)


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
    try:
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
    finally:
        media.close()


def _publish_camera_frames(
    writer: PreviewStreamWriter,
    *,
    count: int = 60,
    stop: threading.Event | None = None,
) -> None:
    for index in range(count):
        if stop is not None and stop.is_set():
            return
        frame = np.full((48, 64, 3), 40 + (index % 20), dtype=np.uint8)
        writer.publish(frame, frame_index=index + 1)
        if stop is not None:
            if stop.wait(1 / 30):
                return
        else:
            time.sleep(1 / 30)


def _wait_video_snapshot(
    source: SharedPreviewSource,
    slot_id: str,
    *,
    after_sequence: int | None = None,
    after_generation: str | None = None,
    timeout: float = 8.0,
):
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        item = source.video_snapshot(
            slot_id,
            after_sequence=after_sequence,
            after_generation=after_generation,
            wait_seconds=min(2.0, remaining),
        )
        if item is not None:
            return item


def test_later_video_fragment_decodes_without_earlier_fragments(tmp_path):
    media = RemotePreviewEncoder(ipc_dir=tmp_path, slot_ids=("A",), fps=30.0)
    source = SharedPreviewSource(ipc_dir=tmp_path, consumer="test", slot_ids=("A",))
    media.start()
    try:
        with PreviewStreamWriter("A", ipc_dir=tmp_path, max_width=64, max_height=48) as writer:
            source.request("A")
            stop = threading.Event()
            publisher = threading.Thread(
                target=_publish_camera_frames,
                args=(writer,),
                kwargs={"count": 300, "stop": stop},
                daemon=True,
            )
            publisher.start()
            try:
                first = _wait_video_snapshot(source, "A")
                assert first is not None
                second = _wait_video_snapshot(
                    source,
                    "A",
                    after_sequence=first.sequence,
                    after_generation=first.generation_key,
                )
                assert second is not None
            finally:
                stop.set()
                publisher.join(timeout=2.0)

        avcc = second.init_segment.find(b"avcC")
        assert avcc >= 0
        assert second.init_segment[avcc + 4 : avcc + 8] == bytes.fromhex("0142c01e")
        sample = tmp_path / "latest-only.mp4"
        sample.write_bytes(second.init_segment + second.fragment)
        decoded = subprocess.run(
            [
                _ffmpeg_executable(),
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(sample),
                "-frames:v",
                "1",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=10,
        )
        assert decoded.returncode == 0, decoded.stderr.decode(errors="replace")
    finally:
        source.close()
        media.close()


def test_slow_lcd_capture_does_not_block_camera_encoder(tmp_path, monkeypatch):
    capturing = threading.Event()
    release = threading.Event()
    def grab(**_kwargs):
        capturing.set()
        assert release.wait(5.0)
        return Image.new("RGB", (1080, 1920), "gray")
    monkeypatch.setattr(ImageGrab, "grab", grab)
    encoder = RemotePreviewEncoder(ipc_dir=tmp_path, slot_ids=("A",))
    encoder.start()
    source = SharedPreviewSource(ipc_dir=tmp_path, consumer="test", slot_ids=("A",))
    try:
        assert not capturing.is_set()
        source.request("TERMINAL")
        assert capturing.wait(1.0)
        with PreviewStreamWriter("A", ipc_dir=tmp_path, max_width=64, max_height=48) as writer:
            source.request("A")
            time.sleep(0.35)
            stop = threading.Event()
            publisher = threading.Thread(
                target=_publish_camera_frames,
                args=(writer,),
                kwargs={"stop": stop},
                daemon=True,
            )
            publisher.start()
            try:
                assert _wait_video_snapshot(source, "A") is not None
            finally:
                stop.set()
                publisher.join(timeout=2.0)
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
        with PreviewStreamWriter("A", ipc_dir=tmp_path, max_width=64, max_height=48) as writer:
            server.previews.request("A")
            time.sleep(0.35)
            stop = threading.Event()
            publisher = threading.Thread(
                target=_publish_camera_frames,
                args=(writer,),
                kwargs={"stop": stop},
                daemon=True,
            )
            publisher.start()
            try:
                assert _wait_video_snapshot(server.previews, "A") is not None
            finally:
                stop.set()
                publisher.join(timeout=2.0)
    finally:
        connection.close()
        server.httpd.shutdown()
        thread.join(timeout=3.0)
        media.close()
