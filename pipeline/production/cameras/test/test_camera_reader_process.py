from __future__ import annotations

from multiprocessing import shared_memory

import cv2
import numpy as np
import pytest

import pipeline.production.cameras.camera_reader_process as camera_reader
from pipeline.production.cameras.camera_reader_process import (
    CameraReaderProcess,
    _CaptureFreshnessMeter,
    _fill_ring_slot,
    _read_capture_frame,
)


class _ImmediateTimeoutCondition:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def notify_all(self) -> None:
        return None

    def wait(self, *, timeout: float) -> None:
        raise AssertionError(f"deadline should expire before waiting ({timeout=})")


class _FakeSharedMemory:
    def __init__(self) -> None:
        self.closed = False
        self.unlinked = False

    def close(self) -> None:
        self.closed = True

    def unlink(self) -> None:
        self.unlinked = True


def test_capture_freshness_meter_reports_wire_rate_and_repeats() -> None:
    meter = _CaptureFreshnessMeter(started_at=10.0, window_seconds=1.0)
    first = np.zeros((32, 32, 3), dtype=np.uint8)
    changed = np.ones((32, 32, 3), dtype=np.uint8)

    assert meter.update(first, 10.0) is None
    assert meter.update(first, 10.5) is None
    metrics = meter.update(changed, 11.0)

    assert metrics is not None
    assert metrics["current_delivered_fps"] == 3.0
    assert metrics["current_unique_fps"] == 2.0
    assert metrics["total_frames"] == 3
    assert metrics["unique_frames"] == 2
    assert metrics["repeated_frames"] == 1
    assert metrics["max_repeat_run"] == 1
    assert metrics["repeat_ratio"] == 0.3333


def test_capture_freshness_meter_uses_a_bounded_downsample() -> None:
    meter = _CaptureFreshnessMeter(started_at=0.0, window_seconds=0.1)
    frame = np.zeros((1744, 2320, 3), dtype=np.uint8)

    first_signature = meter._signature(frame)
    frame[0, 0] = 255
    second_signature = meter._signature(frame)

    assert isinstance(first_signature, int)
    assert second_signature != first_signature


def test_stop_does_not_unmap_a_frame_that_is_still_borrowed(monkeypatch) -> None:
    reader = CameraReaderProcess(0, {})
    region = _FakeSharedMemory()
    reader._region = region
    reader._slots = np.zeros((1, 1), dtype=np.uint8)
    reader._active_leases = 1
    reader._lease_condition = _ImmediateTimeoutCondition()
    ticks = iter((10.0, 13.0))
    monkeypatch.setattr(camera_reader.time, "monotonic", lambda: next(ticks))

    reader.stop()

    assert region.unlinked
    assert not region.closed
    assert reader._region is region


def test_read_capture_frame_can_fill_a_reusable_unpublished_slot() -> None:
    source = np.random.default_rng(72).integers(0, 256, (33, 65, 3), dtype=np.uint8)
    destination = np.empty_like(source)

    class Capture:
        def read(self, image=None):
            if image is None:
                return True, source.copy()
            image[:] = source
            return True, image

    ok, frame = _read_capture_frame(Capture(), destination)
    assert ok
    assert frame is destination
    _fill_ring_slot(destination, frame)
    np.testing.assert_array_equal(destination, source)

    # The old read path is still valid when no safe ring destination exists.
    ok, frame = _read_capture_frame(Capture(), None)
    assert ok
    assert not np.shares_memory(frame, source)
    np.testing.assert_array_equal(frame, source)


def test_destination_fallback_copies_when_capture_returns_own_storage() -> None:
    source = np.random.default_rng(73).integers(0, 256, (31, 49, 3), dtype=np.uint8)
    destination = np.empty_like(source)

    class CaptureIgnoringDestination:
        def read(self, image=None):
            return True, source.copy()

    ok, frame = _read_capture_frame(CaptureIgnoringDestination(), destination)
    assert ok
    assert not np.shares_memory(frame, destination)
    _fill_ring_slot(destination, frame)
    np.testing.assert_array_equal(destination, source)


def test_slot_copy_is_skipped_only_when_buffer_layout_matches() -> None:
    source = np.random.default_rng(104).integers(0, 256, (9, 17, 3), dtype=np.uint8)
    slot = np.empty_like(source)
    slot[:] = source
    _fill_ring_slot(slot, slot)
    np.testing.assert_array_equal(slot, source)
    reversed_view = slot[..., ::-1]
    expected = reversed_view.copy()
    _fill_ring_slot(slot, reversed_view)
    np.testing.assert_array_equal(slot, expected)


def test_opencv_video_reader_can_write_exact_pixels_into_shared_memory(tmp_path) -> None:
    """Validate the Python read(image=...) API against normal OpenCV decoding."""
    path = tmp_path / "capture.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (96, 64))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPEG video writer is unavailable")
    rng = np.random.default_rng(210)
    try:
        for _ in range(12):
            writer.write(rng.integers(0, 256, (64, 96, 3), dtype=np.uint8))
    finally:
        writer.release()

    expected_reader = cv2.VideoCapture(str(path))
    destination_reader = cv2.VideoCapture(str(path))
    if not expected_reader.isOpened() or not destination_reader.isOpened():
        expected_reader.release()
        destination_reader.release()
        pytest.skip("OpenCV MJPEG video reader is unavailable")

    region = shared_memory.SharedMemory(create=True, size=5 * 64 * 96 * 3)
    slots = np.ndarray((5, 64, 96, 3), dtype=np.uint8, buffer=region.buf)
    destination = None
    decoded = None
    try:
        for index in range(12):
            ok, expected = expected_reader.read()
            destination = slots[index % 5]
            ok_dst, decoded = _read_capture_frame(destination_reader, destination)
            assert ok and ok_dst
            assert decoded is not None
            _fill_ring_slot(destination, decoded)
            np.testing.assert_array_equal(destination, expected)
            assert destination.flags.c_contiguous
    finally:
        expected_reader.release()
        destination_reader.release()
        destination = None
        decoded = None
        del slots
        region.close()
        region.unlink()
