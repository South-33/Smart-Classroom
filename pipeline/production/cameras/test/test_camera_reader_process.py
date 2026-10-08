from __future__ import annotations

import numpy as np

import pipeline.production.cameras.camera_reader_process as camera_reader
from pipeline.production.cameras.camera_reader_process import (
    CameraReaderProcess,
    _CaptureFreshnessMeter,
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
    third, seq, _ = reader._borrow_latest(2)
    assert third is not None and seq == 3
    assert reader._protected_slots_mask.value == 0b111
    publish(3, 4)
    blocked, _, _ = reader._borrow_latest(3)
    assert blocked is None  # Bounded pins leave two write slots.
    first.release()
    fourth, seq, _ = reader._borrow_latest(3)
    assert fourth is not None and seq == 4
    assert reader._protected_slots_mask.value == 0b1110
    assert np.all(second.frame == 2)
    assert np.all(third.frame == 3)
    second.release()
    third.release()
    fourth.release()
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
