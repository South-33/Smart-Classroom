from __future__ import annotations

import time

import numpy as np

from pipeline.production.preview.ipc import (
    PreviewStreamReader,
    PreviewStreamWriter,
    read_status,
    remove_ipc_files,
    write_status,
)


def test_preview_stream_round_trip_and_replaces_latest_frame(tmp_path):
    reader = PreviewStreamReader("A", ipc_dir=tmp_path)
    with PreviewStreamWriter("A", ipc_dir=tmp_path, max_width=8, max_height=6) as writer:
        first_source = np.full((3, 8, 3), 17, dtype=np.uint8)
        first = first_source[:, ::2]
        second = np.full((5, 7, 3), 93, dtype=np.uint8)
        first_sequence = writer.publish(first, frame_index=11, captured_at_ns=123)
        first_read = reader.read()
        second_sequence = writer.publish(second, frame_index=12, captured_at_ns=456)
        second_read = reader.read()

    assert first_read is not None
    assert first_read.sequence == first_sequence
    assert first_read.frame_index == 11
    assert first_read.captured_at_ns == 123
    np.testing.assert_array_equal(first_read.frame, first)
    assert second_read is not None
    assert second_read.sequence == second_sequence
    assert second_sequence > first_sequence
    np.testing.assert_array_equal(second_read.frame, second)


def test_preview_reader_rejects_in_progress_header(tmp_path):
    writer = PreviewStreamWriter("B", ipc_dir=tmp_path, max_width=8, max_height=6)
    try:
        writer.publish(np.zeros((2, 2, 3), dtype=np.uint8), frame_index=1)
        writer._sequence += 1
        writer._write_header(
            sequence=writer._sequence,
            active_slot=writer._active_slot,
            width=2,
            height=2,
            channels=3,
            row_bytes=6,
            frame_index=2,
            captured_at_ns=1,
            published_at_ns=1,
            byte_count=12,
        )
        assert PreviewStreamReader("B", ipc_dir=tmp_path).read(retries=0) is None
    finally:
        writer.close()


def test_preview_reader_after_sequence_and_reopen_recovery(tmp_path):
    reader = PreviewStreamReader("A", ipc_dir=tmp_path)
    assert reader.read() is None

    with PreviewStreamWriter("A", ipc_dir=tmp_path, max_width=4, max_height=4) as writer:
        frame1 = np.full((4, 4, 3), 10, dtype=np.uint8)
        seq1 = writer.publish(frame1, frame_index=1, captured_at_ns=100)
        res1 = reader.read(after_sequence=None)
        assert res1 is not None and res1.sequence == seq1
        # Unchanged poll returns None immediately
        assert reader.read(after_sequence=seq1) is None

    reader.close()


def test_preview_reader_detects_reused_sequence_after_writer_restart(tmp_path, monkeypatch):
    # Windows monotonic clocks can advance in ~15 ms ticks. Freeze the clock so
    # the restart discriminator cannot accidentally rely on scheduler timing.
    monkeypatch.setattr("pipeline.production.preview.ipc.time.monotonic_ns", lambda: 123_456_000_000)
    reader = PreviewStreamReader("A", ipc_dir=tmp_path)
    frame = np.full((4, 4, 3), 25, dtype=np.uint8)
    with PreviewStreamWriter("A", ipc_dir=tmp_path, max_width=4, max_height=4) as writer:
        sequence = writer.publish(frame, frame_index=1)
        first = reader.read()
        assert first is not None
        first_published = first.published_at_ns

    reader.close()
    with PreviewStreamWriter("A", ipc_dir=tmp_path, max_width=4, max_height=4) as writer:
        restarted_sequence = writer.publish(frame, frame_index=2)
        assert restarted_sequence == sequence
        restarted = reader.read(
            after_sequence=sequence,
            after_published_at_ns=first_published,
        )
        assert restarted is not None
        assert restarted.sequence == sequence
        assert restarted.frame_index == 2
        assert restarted.published_at_ns != first_published

    reader.close()
    # Recreate the writer with a different capacity after an engine restart.
    with PreviewStreamWriter("A", ipc_dir=tmp_path, max_width=8, max_height=8) as writer2:
        frame2 = np.full((8, 8, 3), 20, dtype=np.uint8)
        seq2 = writer2.publish(frame2, frame_index=2, captured_at_ns=200)
        res2 = reader.read(after_sequence=None)
        assert res2 is not None and res2.sequence == seq2
        assert res2.frame.shape == (8, 8, 3)

    reader.close()


def test_status_is_atomic_versioned_and_age_checked(tmp_path):
    write_status({"state": "running", "pid": 42}, ipc_dir=tmp_path)
    status = read_status(ipc_dir=tmp_path, max_age_seconds=1.0)
    assert status is not None
    assert status["state"] == "running"
    assert status["pid"] == 42
    assert status["age_seconds"] >= 0.0

    time.sleep(0.002)
    assert read_status(ipc_dir=tmp_path, max_age_seconds=0.0) is None

    remove_ipc_files(ipc_dir=tmp_path)
    assert read_status(ipc_dir=tmp_path) is None
