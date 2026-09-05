from __future__ import annotations

import http.client
import threading
import time

import numpy as np

from smartcampus.runtime.preview_ipc import PreviewStreamWriter
from smartcampus.runtime.remote_protocol import STREAM_HEADER, STREAM_MAGIC, STREAM_VERSION
from smartcampus.runtime.remote_server import EncodedPreview, RemotePreviewEncoder
from smartcampus.runtime.remote_server import RemoteServer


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
    encoder = RemotePreviewEncoder(ipc_dir=tmp_path, slot_ids=("A",))
    try:
        encoder._latest["A"] = _item(age_seconds=2.0)
        assert encoder.snapshot("A", wait_seconds=0.0, max_age_seconds=1.0) is None

        fresh = _item(age_seconds=0.01)
        encoder._latest["A"] = fresh
        assert encoder.snapshot("A", wait_seconds=0.0, max_age_seconds=1.0) == fresh
    finally:
        encoder.close()


def test_snapshot_allows_sequence_reset_only_with_new_generation(tmp_path):
    encoder = RemotePreviewEncoder(ipc_dir=tmp_path, slot_ids=("A",))
    try:
        restarted = _item(generation="b" * 48, sequence=2, age_seconds=0.01)
        encoder._latest["A"] = restarted

        assert encoder.snapshot(
            "A",
            after_sequence=2,
            after_generation="a" * 48,
            wait_seconds=0.0,
        ) == restarted
        assert encoder.snapshot(
            "A",
            after_sequence=2,
            after_generation="b" * 48,
            wait_seconds=0.0,
        ) is None
    finally:
        encoder.close()


def test_stream_route_sends_v2_frame_and_generation(tmp_path):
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
