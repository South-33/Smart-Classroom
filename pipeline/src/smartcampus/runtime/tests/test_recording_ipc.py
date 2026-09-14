from __future__ import annotations

import numpy as np

from smartcampus.runtime.recording_ipc import RecordingStreamReader, RecordingStreamWriter


def test_recording_ipc_keeps_frame_and_metadata_atomic(tmp_path):
    writer = RecordingStreamWriter(
        "A",
        ipc_dir=tmp_path,
        max_width=32,
        max_height=24,
    )
    reader = RecordingStreamReader("A", ipc_dir=tmp_path)
    try:
        first = np.full((24, 32, 3), 11, dtype=np.uint8)
        writer.publish(
            first,
            frame_index=101,
            captured_at_ns=1_000,
            metadata={"source_frame_size": [1920, 1080], "tracks": [{"track_id": 7}]},
        )
        item = reader.read()
        assert item is not None
        assert item.frame_index == 101
        assert item.captured_at_ns == 1_000
        assert item.metadata["tracks"][0]["track_id"] == 7
        assert np.array_equal(item.frame, first)

        assert reader.read(after_sequence=item.sequence) is None

        second = np.full((24, 32, 3), 23, dtype=np.uint8)
        writer.publish(
            second,
            frame_index=102,
            captured_at_ns=2_000,
            metadata={"source_frame_size": [1920, 1080], "tracks": [{"track_id": 8}]},
        )
        updated = reader.read(after_sequence=item.sequence)
        assert updated is not None
        assert updated.frame_index == 102
        assert updated.metadata["tracks"][0]["track_id"] == 8
        assert np.array_equal(updated.frame, second)
        # The shared slots may be reused while the recorder still owns a frame.
        writer.publish(second + 1, frame_index=103, captured_at_ns=3_000, metadata={})
        writer.publish(second + 2, frame_index=104, captured_at_ns=4_000, metadata={})
        assert np.array_equal(item.frame, first)
        assert np.array_equal(updated.frame, second)
        assert not item.frame.flags.writeable
    finally:
        reader.close()
        writer.close()


def test_recording_ipc_rejects_metadata_overflow(tmp_path):
    writer = RecordingStreamWriter(
        "B",
        ipc_dir=tmp_path,
        max_width=8,
        max_height=8,
        max_metadata_bytes=32,
    )
    try:
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        try:
            writer.publish(
                frame,
                frame_index=1,
                captured_at_ns=1,
                metadata={"oversized": "x" * 100},
            )
        except ValueError as exc:
            assert "metadata" in str(exc).lower()
        else:
            raise AssertionError("Expected oversized recording metadata to fail closed")
    finally:
        writer.close()
