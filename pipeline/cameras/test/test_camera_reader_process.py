from __future__ import annotations

from multiprocessing import shared_memory

import cv2
import numpy as np
import pytest

import pipeline.cameras.camera_reader_process as camera_reader
from pipeline.cameras.camera_reader_process import (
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


@pytest.mark.parametrize("behavior", ["direct", "independent", "unsupported"])
def test_capture_destination_preserves_pixels_and_falls_back(behavior):
    source = np.random.default_rng(72).integers(0, 256, (33, 65, 3), dtype=np.uint8)
    destination = np.empty_like(source)

    class Capture:
        def read(self, image=None):
            if behavior == "unsupported" and image is not None:
                raise TypeError("read() rejects the output argument")
            if behavior == "direct" and image is not None:
                image[:] = source
                return True, image
            return True, source.copy()

    ok, frame = _read_capture_frame(Capture(), destination)
    assert ok
    _fill_ring_slot(destination, frame)
    np.testing.assert_array_equal(destination, source)
    assert np.shares_memory(frame, destination) == (behavior == "direct")


def test_camera_child_reconnects_after_layout_change(monkeypatch) -> None:
    from queue import Queue
    from threading import Event, Lock
    from types import SimpleNamespace

    initial = np.full((12, 16, 3), 20, dtype=np.uint8)
    recovered = np.full_like(initial, 90)
    stop = Event()
    seq, slot, stamp, leased = [SimpleNamespace(value=value) for value in (0, -1, 0, 0)]
    ready, errors, metrics, commands, replies = [Queue() for _ in range(5)]
    regions = []
    real_shared_memory = shared_memory.SharedMemory

    def create_region(**kwargs):
        region = real_shared_memory(**kwargs)
        regions.append(real_shared_memory(name=region.name))
        return region

    class Capture:
        released = False

        def read(self, image=None):
            return True, np.zeros((24, 32, 3), dtype=np.uint8)

        def get(self, _property):
            return 30

        def release(self):
            self.released = True

    first, replacement = Capture(), Capture()
    opened = iter(((first, initial, ({}, 1.0)), (replacement, recovered, ({}, 2.0))))
    monkeypatch.setattr(camera_reader, "_open_valid_camera", lambda *_args: next(opened))
    monkeypatch.setattr(camera_reader.shared_memory, "SharedMemory", create_region)
    monkeypatch.setattr(camera_reader, "_RECONNECT_INITIAL_SECONDS", 0)

    class Published:
        def set(self):
            if seq.value == 2:
                stop.set()

    try:
        camera_reader._camera_reader_child(
            0, {}, ready, errors, metrics, commands, replies,
            stop, Published(), seq, slot, stamp, leased, Lock(),
        )
        assert errors.empty()
        assert seq.value == 2
        assert first.released and replacement.released
        info = ready.get_nowait()
        region = regions[0]
        assert region.name == info["shm_name"]
        try:
            frames = np.ndarray((camera_reader._FRAME_SLOT_COUNT, *initial.shape),
                                dtype=np.uint8, buffer=region.buf)
            np.testing.assert_array_equal(frames[slot.value], recovered)
            del frames
        finally:
            del region
        updates = list(metrics.queue)
        assert any(row.get("camera_reconnects") == 1 for row in updates)
        assert any("changed frame layout" in row.get("camera_last_error", "") for row in updates)
    finally:
        for region in regions:
            region.unlink()
            region.close()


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


def test_reader_can_prepare_newest_frame_while_previous_lease_is_held() -> None:
    reader = CameraReaderProcess(0, {})
    reader._slots = np.zeros((camera_reader._FRAME_SLOT_COUNT, 2, 2, 3), dtype=np.uint8)

    def publish(slot: int, sequence: int) -> None:
        with reader._metadata_lock:
            reader._slots[slot].fill(sequence)
            reader._published_slot.value = slot
            reader._published_seq.value = sequence
            reader._published_at_ns.value = sequence * 1_000_000_000

    publish(0, 1)
    first, seq, _ = reader._borrow_latest(0)
    assert first is not None and seq == 1
    assert reader._protected_slots_mask.value == 1

    publish(1, 2)
    second, seq, _ = reader._borrow_latest(1)
    assert second is not None and seq == 2
    assert reader._protected_slots_mask.value == 0b11
    assert np.all(first.frame == 1)
    assert reader._active_leases == 2

    publish(2, 3)
    blocked, _, _ = reader._borrow_latest(2)
    assert blocked is None
    first.release()
    third, seq, _ = reader._borrow_latest(2)
    assert third is not None and seq == 3
    assert reader._protected_slots_mask.value == 0b110
    assert np.all(second.frame == 2)
    second.release()
    third.release()
    assert reader._protected_slots_mask.value == 0
    assert reader._active_leases == 0


def test_two_consumers_of_same_camera_slot_keep_it_pinned_until_both_release() -> None:
    reader = CameraReaderProcess(0, {})
    reader._slots = np.zeros((camera_reader._FRAME_SLOT_COUNT, 2, 2, 3), dtype=np.uint8)
    reader._published_slot.value = 2
    reader._published_seq.value = 1
    first, _, _ = reader._borrow_latest(0)
    second, _, _ = reader._borrow_latest(0)
    assert first is not None and second is not None
    assert reader._pin_counts == {2: 2}
    assert reader._protected_slots_mask.value == 1 << 2
    first.release()
    assert reader._pin_counts == {2: 1}
    assert reader._protected_slots_mask.value == 1 << 2
    second.release()
    assert reader._pin_counts == {}
    assert reader._protected_slots_mask.value == 0


def test_writer_never_reuses_published_or_pinned_camera_slot() -> None:
    assert camera_reader._next_write_slot(0, 0b01110) == 4
    assert camera_reader._next_write_slot(4, 0b00111) == 3
    assert camera_reader._next_write_slot(0, 0b11110) is None


def test_start_unlinks_posix_shared_memory_immediately_after_attach(monkeypatch) -> None:
    reader = CameraReaderProcess(0, {})
    fake_region = _FakeSharedMemory()
    fake_region.buf = bytearray(camera_reader._FRAME_SLOT_COUNT * 2 * 2 * 3)

    class _FakeProcess:
        def __init__(self) -> None:
            self._alive = True

        def start(self) -> None:
            pass

        def is_alive(self) -> bool:
            return self._alive

        def join(self, timeout: float | None = None) -> None:
            self._alive = False

    class _FakeReadyQueue:
        def get(self, timeout: float | None = None):
            return {
                "shm_name": "psm_fake1234",
                "frame_shape": [2, 2, 3],
                "frame_dtype": "|u1",
            }

        def close(self) -> None:
            pass

        def join_thread(self) -> None:
            pass

    monkeypatch.setattr(camera_reader.os, "name", "posix")
    monkeypatch.setattr(camera_reader.shared_memory, "SharedMemory", lambda **_kw: fake_region)
    reader._process = _FakeProcess()
    reader._ready_queue = _FakeReadyQueue()
    try:
        reader.start()
        assert fake_region.unlinked
        assert not fake_region.closed
    finally:
        reader.stop()
