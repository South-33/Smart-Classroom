import json
import shutil
import time
import threading

import cv2

import numpy as np
import pytest

import pipeline.recording.writer as recording_writer
from pipeline.recording.writer import (
    DualPreviewRecorder,
    RecordingReviewSummary,
    passage_review_windows,
    load_manifest,
    FragmentedVideoWriter,
    _DurabilitySyncWorker,
    recover_fragmented_recording,
)
from pipeline.preview.ipc import PreviewFrame
from pipeline.recording.ipc import RecordingFrame


def test_review_summary_does_not_persist_generic_unknown_track_attendance() -> None:
    summary = RecordingReviewSummary(2.0)
    summary.observe(0, {
        "A": {"tracks": [{"track_id": 7, "is_known": False}]},
        "B": {"tracks": []},
    }, at_seconds=0.0)
    summary.observe(1, {
        "A": {"tracks": [{"track_id": 7, "is_known": False}]},
        "B": {"tracks": [{"track_id": 8, "is_known": False}]},
    }, at_seconds=0.5)
    summary.observe(2, {
        "A": {"tracks": [{"track_id": 7, "is_known": True, "label": "Alice"}]},
        "B": {"tracks": []},
    }, at_seconds=1.0)
    summary.observe(6, {
        "A": {"tracks": [{"track_id": 9, "is_known": False}]},
        "B": {"tracks": []},
    }, at_seconds=3.0)

    payload = summary.payload()

    assert payload["version"] >= 9
    assert "unknown_track_count" not in payload
    assert "unnamed_activity" not in payload["cameras"]["A"]
    assert "unnamed_activity" not in payload["cameras"]["B"]
    assert payload["known_labels"] == ["Alice"]


def test_durability_sync_runs_off_the_recording_drain_thread(tmp_path, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    calls = []

    def blocked_fsync(fd):
        calls.append((threading.current_thread().name, fd))
        entered.set()
        assert release.wait(timeout=5)

    monkeypatch.setattr(recording_writer.os, "fsync", blocked_fsync)
    path = tmp_path / "samples.jsonl"
    worker = _DurabilitySyncWorker()
    with path.open("w") as handle:
        worker.request((handle.fileno(),), ())
        assert entered.wait(timeout=5)
        assert not worker._pending.done()
        release.set()
        worker.finish()

    assert calls
    assert calls[0][0].startswith("RecordingDurability")


def test_durability_sync_coalesces_instead_of_blocking_writer_thread(tmp_path, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    second_returned = threading.Event()
    fsync_calls = 0

    def blocked_fsync(_fd):
        nonlocal fsync_calls
        fsync_calls += 1
        entered.set()
        assert release.wait(timeout=5)

    monkeypatch.setattr(recording_writer.os, "fsync", blocked_fsync)
    path = tmp_path / "samples.jsonl"
    worker = _DurabilitySyncWorker()
    with path.open("w") as handle:
        request = ((handle.fileno(),), ())
        worker.request(*request)
        assert entered.wait(timeout=5)

        thread = threading.Thread(
            target=lambda: (worker.request(*request), second_returned.set()),
            daemon=True,
        )
        thread.start()
        assert second_returned.wait(timeout=1.0)
        release.set()
        thread.join(timeout=5)
        worker.finish()
    assert fsync_calls == 1


def test_durability_sync_failure_is_not_hidden(tmp_path, monkeypatch):
    def failed_fsync(_fd):
        raise OSError("disk sync failed")

    monkeypatch.setattr(recording_writer.os, "fsync", failed_fsync)
    path = tmp_path / "samples.jsonl"
    worker = _DurabilitySyncWorker()
    with path.open("w") as handle:
        worker.request((handle.fileno(),), ())
        with pytest.raises(RuntimeError, match="disk sync failed"):
            worker.finish()


def test_default_recorder_queue_absorbs_burst_of_paired_samples(tmp_path):
    recorder = DualPreviewRecorder(tmp_path)
    assert recorder._queue_size == 32
    assert DualPreviewRecorder(tmp_path, queue_size=4)._queue_size == 4


def test_queue_peak_survives_immediate_consumer_dequeue():
    work_queue = recording_writer._PairQueue(maxsize=2)
    pair = (_preview("A", 1, 1000), _preview("B", 1, 1100), {})
    assert work_queue.put(pair, timeout=0)
    assert work_queue.get() is pair
    work_queue.close()
    assert work_queue.get() is None
    assert work_queue.peak == 1


def test_close_wakes_idle_writer_without_a_dummy_pair():
    work_queue = recording_writer._PairQueue(maxsize=1)
    result = []
    consumer = threading.Thread(target=lambda: result.append(work_queue.get()), daemon=True)
    consumer.start()
    work_queue.close()
    consumer.join(timeout=1)
    assert result == [None]
    assert work_queue.peak == 0


def test_close_wakes_waiting_producer_but_drains_accepted_pair():
    work_queue = recording_writer._PairQueue(maxsize=1)
    pair = (_preview("A", 1, 1000), _preview("B", 1, 1100), {})
    assert work_queue.put(pair, timeout=0)
    accepted = []
    producer = threading.Thread(
        target=lambda: accepted.append(work_queue.put(pair, timeout=5)), daemon=True
    )
    producer.start()
    work_queue.close()
    producer.join(timeout=1)
    assert accepted == [False]
    assert work_queue.get() is pair
    assert work_queue.get() is None
    assert work_queue.peak == 1


def test_full_queue_keeps_stop_request_after_caller_times_out(tmp_path, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    recorder = DualPreviewRecorder(tmp_path, queue_size=1)

    class DelayedWriter:
        def write(self, _frame):
            entered.set()
            assert release.wait(3)

        def close_input(self):
            pass

        def release(self):
            pass

    def open_writer(item):
        path = recorder.session_dir / f"camera_{item.slot_id.lower()}.mp4"
        path.touch()
        return DelayedWriter(), path

    monkeypatch.setattr(recorder, "_open_writer", open_writer)
    monkeypatch.setattr(recording_writer, "RECORDER_THREAD_STOP_TIMEOUT_SECONDS", 0.02)
    recorder.start()
    try:
        assert recorder.submit(_preview("A", 1, 1000), _preview("B", 1, 1100))
        assert entered.wait(1)
        assert recorder.submit(_preview("A", 2, 2000), _preview("B", 2, 2100))
        with pytest.raises(RuntimeError, match="did not stop cleanly"):
            recorder.stop()
        assert not recorder.submit(_preview("A", 3, 3000), _preview("B", 3, 3100))
        release.set()
        recorder._thread.join(timeout=1)
        assert not recorder.active
        recorder.stop()
        assert recorder.written_pairs == 2
        assert recorder.error is None
        assert load_manifest(recorder.session_dir)["paired_samples"] == 2
    finally:
        release.set()
        if recorder._thread is not None:
            recorder._thread.join(timeout=1)
            recorder.stop()


def test_queue_pressure_reads_peak_before_submit_counter_catches_up(tmp_path):
    recorder = DualPreviewRecorder(tmp_path, queue_size=8)
    work_queue = recording_writer._PairQueue(maxsize=8)
    pair = (_preview("A", 1, 1000), _preview("B", 1, 1100), {})
    assert work_queue.put(pair, timeout=0)
    recorder._queue = work_queue
    assert recorder._queue_high_watermark == 0
    assert recorder.queue_pressure == {
        "capacity": 8, "high_watermark": 1, "full_events": 0,
    }


def test_eight_pair_queue_keeps_independent_frame_snapshots(tmp_path):
    from pipeline.recording.ipc import RecordingFrame

    snapshots = []
    for index in range(8):
        owned = bytes([index + 1]) * (24 * 32 * 3)
        array = np.frombuffer(owned, dtype=np.uint8).reshape(24, 32, 3)
        snapshots.append(RecordingFrame(
            slot_id="A", sequence=index, frame_index=index,
            captured_at_ns=index, published_at_ns=index,
            frame=array, metadata={},
        ))
    assert len({id(item.frame.base) for item in snapshots}) == 8
    assert all(not item.frame.flags.writeable for item in snapshots)
    assert [int(item.frame[0, 0, 0]) for item in snapshots] == list(range(1, 9))


def test_queue_pressure_resets_for_next_session(tmp_path, monkeypatch):
    recorder = DualPreviewRecorder(tmp_path, queue_size=2)
    entered = threading.Event()
    release = threading.Event()

    class BlockedWriter(_FakeWriter):
        def write(self, frame):
            if not entered.is_set():
                entered.set()
                assert release.wait(timeout=5)
            super().write(frame)

    def open_writer(item):
        path = recorder.session_dir / f"camera_{item.slot_id.lower()}.mp4"
        path.touch()
        return BlockedWriter(), path

    monkeypatch.setattr(recorder, "_open_writer", open_writer)
    recorder.start()
    try:
        assert recorder.submit(_preview("A", 0, 1), _preview("B", 0, 1))
        assert entered.wait(timeout=5)
        for sequence in range(1, 4):
            recorder.submit(_preview("A", sequence, sequence + 1),
                            _preview("B", sequence, sequence + 1))
        assert recorder.queue_pressure == {"capacity": 2, "high_watermark": 2, "full_events": 1}
    finally:
        release.set()
        recorder.stop()

    recorder.start()
    try:
        assert recorder.queue_pressure == {"capacity": 2, "high_watermark": 0, "full_events": 0}
        assert recorder.dropped_pairs == 0
    finally:
        recorder.stop()


@pytest.mark.parametrize("capacity,expected_drops", [(4, 3), (8, 0)])
def test_bounded_encoder_stall_queue_capacity_preserves_paired_order(
    tmp_path, monkeypatch, capacity, expected_drops,
):
    recorder = DualPreviewRecorder(tmp_path, queue_size=capacity)
    blocked = threading.Event()
    release = threading.Event()

    class StalledWriter(_FakeWriter):
        def write(self, frame):
            if not blocked.is_set():
                blocked.set()
                assert release.wait(timeout=5)
            super().write(frame)

    def open_writer(item):
        path = recorder.session_dir / f"camera_{item.slot_id.lower()}.mp4"
        path.touch()
        return StalledWriter(), path

    monkeypatch.setattr(recorder, "_open_writer", open_writer)
    session = recorder.start()
    try:
        assert recorder.submit(_preview("A", 0, 100), _preview("B", 0, 100))
        assert blocked.wait(timeout=5)
        accepted = [i for i in range(1, 8) if recorder.submit(
            _preview("A", i, i * 100), _preview("B", i, i * 100)
        )]
    finally:
        release.set()
        recorder.stop()
    assert recorder.dropped_pairs == expected_drops
    assert recorder.queue_pressure == {
        "capacity": capacity, "high_watermark": min(capacity, 7),
        "full_events": expected_drops,
    }
    assert recorder.written_pairs == 8 - expected_drops
    manifest = json.loads((session / "manifest.json").read_text())
    assert manifest["writer_queue_pressure"] == {
        "capacity": capacity,
        "high_watermark": min(capacity, 7),
        "full_events": expected_drops,
    }
    indices = [json.loads(line)["sample_index"] for line in
               (session / "samples.jsonl").read_text().splitlines()]
    assert indices == list(range(8 - expected_drops))
    assert accepted == list(range(1, 8 - expected_drops))


class _FakeWriter:
    def __init__(self) -> None:
        self.frames = 0

    def write(self, _frame: np.ndarray) -> None:
        self.frames += 1

    def release(self) -> None:
        pass


def _preview(slot: str, sequence: int, captured_at_ns: int) -> PreviewFrame:
    return PreviewFrame(
        slot_id=slot,
        sequence=sequence,
        frame_index=sequence // 2,
        captured_at_ns=captured_at_ns,
        published_at_ns=captured_at_ns + 1,
        frame=np.full((24, 32, 3), sequence, dtype=np.uint8),
    )


def _recording_frame(
    slot: str,
    sequence: int,
    captured_at_ns: int,
    *,
    available: bool,
) -> RecordingFrame:
    frame_index = sequence // 2
    run_id = "run-123"
    return RecordingFrame(
        slot_id=slot,
        sequence=sequence,
        frame_index=frame_index,
        captured_at_ns=captured_at_ns,
        published_at_ns=captured_at_ns + 1,
        frame=np.full((18, 32, 3), sequence, dtype=np.uint8),
        metadata={
            "source_frame_size": [1920, 1080],
            "tracks": [{"track_id": 99}],
            "request_token": 77,
            "recording_available": available,
            "recording_unavailable_reason": None if available else "low_light",
            "detector_signal": {
                "enabled": True,
                "usable": available,
                "luma": 24.0 if available else 8.5,
                "contrast": 14.0 if available else 3.0,
            },
            "engine_run_id": run_id,
            "frame_key": f"{run_id}:{slot}:{frame_index}",
            "dispatch_id": f"{run_id}:42",
            "tracker_lifecycle": {
                "active_track_ids": [99],
                "lost_track_ids": [41],
            },
            "exposure": {
                "gain": 300,
                "shutter": 80,
                "firmware_low_light": False,
                "metered_luma": 226.81234,
                "clipped_fraction": 0.53726,
                "ignored_internal_field": "not persisted",
            },
            "detections": [[1, 2, 3, 4, .9, 0]],
        },
    )


def test_recorder_persists_frame_identity_and_availability_metadata(tmp_path, monkeypatch):
    recorder = DualPreviewRecorder(tmp_path, queue_size=2)

    def open_writer(item):
        path = recorder.session_dir / f"camera_{item.slot_id.lower()}.mp4"
        path.touch()
        return _FakeWriter(), path

    monkeypatch.setattr(recorder, "_open_writer", open_writer)
    session_dir = recorder.start()
    assert recorder.submit(
        _recording_frame("A", 10, 1_000, available=False),
        _recording_frame("B", 12, 1_100, available=True),
        tracks={"A": {"frame_size": [1920, 1080], "tracks": []}, "B": {}},
    )
    recorder.stop()

    manifest = load_manifest(session_dir)
    assert manifest["source_frame_sizes"] == {"A": [1920, 1080], "B": [1920, 1080]}
    sample = json.loads(
        (session_dir / manifest["samples_file"]).read_text(encoding="utf-8").splitlines()[0]
    )

    assert sample["A"] == {
        "sequence": 10,
        "frame_index": 5,
        "captured_at_ns": 1_000,
        "published_at_ns": 1_001,
        "source_frame_size": [1920, 1080],
        "engine_run_id": "run-123",
        "frame_key": "run-123:A:5",
        "dispatch_id": "run-123:42",
        "recording_available": False,
        "recording_unavailable_reason": "low_light",
        "detector_signal": {
            "enabled": True,
            "usable": False,
            "luma": 8.5,
            "contrast": 3.0,
        },
        "tracker_lifecycle": {
            "active_track_ids": [99],
            "lost_track_ids": [41],
        },
        "exposure": {
            "gain": 300,
            "shutter": 80,
            "firmware_low_light": False,
            "metered_luma": 226.8123,
            "clipped_fraction": 0.5373,
        },
        "detections": [[1, 2, 3, 4, .9, 0]],
    }
    assert sample["B"]["recording_available"] is True
    assert "tracks" not in sample["A"]
    assert "request_token" not in sample["A"]


def test_recorder_keeps_only_new_pairs_and_writes_manifest(tmp_path, monkeypatch):
    recorder = DualPreviewRecorder(tmp_path, queue_size=2)

    def open_writer(item):
        path = recorder.session_dir / f"camera_{item.slot_id.lower()}.mp4"
        path.touch()
        return _FakeWriter(), path

    monkeypatch.setattr(recorder, "_open_writer", open_writer)
    session_dir = recorder.start(camera_metadata={"A": {"role": "inside"}})
    assert recorder.submit(
        _preview("A", 2, 1_000),
        _preview("B", 2, 1_100),
        tracks={
            "A": {
                "matched": True,
                "tracks": [
                    {
                        "track_id": 7,
                        "passage_identity": {
                            "event_id": "passage-3",
                            "label": "Alice",
                            "status": "provisional",
                            "confidence": 0.91,
                        },
                    }
                ],
            },
            "B": {},
        },
    )
    assert not recorder.submit(_preview("A", 2, 1_000), _preview("B", 2, 1_100))
    assert recorder.submit(_preview("A", 4, 2_000), _preview("B", 4, 2_300))
    recorder.stop()

    manifest = load_manifest(session_dir)
    assert manifest["state"] == "complete"
    assert manifest["paired_samples"] == 2
    assert manifest["cameras"]["A"]["role"] == "inside"
    assert manifest["videos"] == {"A": "camera_a.mp4", "B": "camera_b.mp4"}
    assert manifest["review_summary"]["has_people"] is True
    assert manifest["review_summary"]["peak_people"] == 1
    assert manifest["review_summary"]["cameras"]["A"]["unique_tracks"] == 1
    assert manifest["samples_file"] == "samples.jsonl"
    samples = (session_dir / manifest["samples_file"]).read_text(encoding="utf-8").splitlines()
    assert len(samples) == 2
    saved_track = json.loads(samples[0])["tracks"]["A"]["tracks"][0]
    assert saved_track["track_id"] == 7
    assert saved_track["passage_identity"] == {
        "event_id": "passage-3",
        "label": "Alice",
        "status": "provisional",
        "confidence": 0.91,
    }


def test_paired_recorder_sends_eof_to_both_encoders_before_waiting(tmp_path, monkeypatch):
    recorder = DualPreviewRecorder(tmp_path, queue_size=2)
    shutdown_order: list[str] = []

    class OrderedWriter:
        def __init__(self, slot: str) -> None:
            self.slot = slot

        def write(self, _frame: np.ndarray) -> None:
            pass

        def close_input(self) -> None:
            shutdown_order.append(f"close:{self.slot}")

        def release(self) -> None:
            shutdown_order.append(f"release:{self.slot}")

    def open_writer(item):
        path = recorder.session_dir / f"camera_{item.slot_id.lower()}.mp4"
        path.touch()
        return OrderedWriter(item.slot_id), path

    monkeypatch.setattr(recorder, "_open_writer", open_writer)
    recorder.start()
    assert recorder.submit(_preview("A", 2, 1_000), _preview("B", 2, 1_100))

    recorder.stop()

    assert shutdown_order == ["close:A", "close:B", "release:A", "release:B"]


def test_ffmpeg_executable_uses_pinned_jetson_runtime(monkeypatch) -> None:
    class FakeImageioFfmpeg:
        @staticmethod
        def get_ffmpeg_exe() -> str:
            return "/opt/smartcampus/ffmpeg7"

    monkeypatch.setattr(recording_writer.sys, "platform", "linux")
    monkeypatch.setattr(recording_writer.platform, "machine", lambda: "aarch64")
    monkeypatch.setitem(
        recording_writer.sys.modules,
        "imageio_ffmpeg",
        FakeImageioFfmpeg(),
    )

    assert recording_writer._ffmpeg_executable() == "/opt/smartcampus/ffmpeg7"


def test_ffmpeg_executable_keeps_system_binary_off_jetson(monkeypatch) -> None:
    monkeypatch.setattr(recording_writer.sys, "platform", "win32")

    assert recording_writer._ffmpeg_executable() == "ffmpeg"


def test_encoder_stop_timeout_starts_when_eof_is_sent(monkeypatch) -> None:
    class Stdin:
        closed = False

        def close(self) -> None:
            self.closed = True

    class Stderr:
        def read(self) -> bytes:
            return b""

        def close(self) -> None:
            pass

    class Process:
        def __init__(self) -> None:
            self.stdin = Stdin()
            self.stderr = Stderr()
            self.wait_timeouts: list[float] = []

        def wait(self, *, timeout: float) -> int:
            self.wait_timeouts.append(timeout)
            return 0

    clock = iter((10.0, 12.0))
    monkeypatch.setattr(recording_writer.time, "monotonic", lambda: next(clock))
    process = Process()
    writer = FragmentedVideoWriter.__new__(FragmentedVideoWriter)
    writer._process = process
    writer._input_closed_at = None

    writer.close_input()
    writer.release()

    assert process.wait_timeouts == [pytest.approx(3.0)]


def test_review_summary_keeps_first_passage_time_while_identity_updates() -> None:
    summary = RecordingReviewSummary(4.0)
    first = {
        "passage": {
            "last_event": {
                "event_id": "event-1",
                "direction": "entry",
                "status": "confirmed",
                "timestamp_ms": 99_500.0,
                "identity_label": None,
                "source": {"slot_id": "B", "camera_role": "outside"},
                "arrival": {"slot_id": "A", "camera_role": "inside"},
            }
        }
    }
    summary.observe(0, first, captured_at_ns=100_000_000_000)

    resolved = json.loads(json.dumps(first))
    resolved["passage"]["last_event"]["identity_label"] = "Alice"
    summary.observe(4, resolved, captured_at_ns=101_000_000_000)

    payload = summary.payload()
    event = payload["passage_events"][0]
    assert event["sample_index"] == 0
    assert event["at_seconds"] == pytest.approx(-0.5)
    assert event["identity_label"] == "Alice"

    conflicted = json.loads(json.dumps(resolved))
    conflicted["passage"]["last_event"]["identity_label"] = None
    summary.observe(8, conflicted, captured_at_ns=102_000_000_000)

    event = summary.payload()["passage_events"][0]
    assert event["sample_index"] == 0
    assert event["identity_label"] is None


def test_review_summary_consumes_the_recent_passage_event_ring() -> None:
    summary = RecordingReviewSummary(4.0)
    first = {
        "event_id": "event-1",
        "direction": "entry",
        "status": "confirmed",
        "timestamp_ms": 100_000.0,
        "source": {"slot_id": "B", "camera_role": "outside"},
        "arrival": {"slot_id": "A", "camera_role": "inside"},
    }
    second = {
        "event_id": "event-2",
        "direction": "exit",
        "status": "confirmed",
        "timestamp_ms": 100_100.0,
        "source": {"slot_id": "A", "camera_role": "inside"},
        "arrival": {"slot_id": "B", "camera_role": "outside"},
    }

    summary.observe(
        0,
        {"passage": {"events": [first, second], "last_event": second}},
        captured_at_ns=100_200_000_000,
    )

    assert [event["event_id"] for event in summary.payload()["passage_events"]] == [
        "event-1",
        "event-2",
    ]


def test_review_summary_ignores_stale_events_from_recent_passage_ring() -> None:
    summary = RecordingReviewSummary(4.0)
    stale = {
        "event_id": "old-event",
        "direction": "entry",
        "status": "confirmed",
        "timestamp_ms": 90_000.0,
    }
    current = {
        "event_id": "current-event",
        "direction": "exit",
        "status": "confirmed",
        "timestamp_ms": 100_000.0,
    }

    summary.observe(
        0,
        {"passage": {"events": [stale, current], "last_event": current}},
        captured_at_ns=100_200_000_000,
    )

    events = summary.payload()["passage_events"]
    assert [event["event_id"] for event in events] == ["current-event"]
    assert events[0]["at_seconds"] == pytest.approx(-0.2)


def test_review_summary_compacts_accepted_known_presence() -> None:
    summary = RecordingReviewSummary(2.0)
    accepted = {
        "A": {
            "tracks": [{
                "track_id": 7,
                "is_known": True,
                "label": "Alice",
                "decision_status": "accepted",
                "decision_label": "Alice",
                "decision_score": 0.91,
            }]
        }
    }
    summary.observe(4, accepted)
    summary.observe(8, accepted)

    payload = summary.payload()
    assert payload["known_presence"] == [{
        "identity_label": "Alice",
        "camera": "A",
        "first_at_seconds": 2.0,
        "last_at_seconds": 4.0,
        "first_confidence": 0.91,
        "last_confidence": 0.91,
        "samples": 2,
    }]


def test_review_summary_records_bottom_contact_from_bbox_only() -> None:
    summary = RecordingReviewSummary(10.0)
    summary.observe(0, {
        "A": {
            "frame_size": [1920, 1080],
            "tracks": [{
                "track_id": 1,
                "bbox": [100, 400, 300, 1080],
                "pose_keypoints": [[200, 920, 0.9]],
            }],
        },
        "B": {
            "frame_size": [1920, 1080],
            "tracks": [{
                "track_id": 2,
                "bbox": [100, 200, 300, 600],
                "pose_keypoints": [[200, 1080, 0.8]],
            }],
        },
    }, at_seconds=1.25)

    payload = summary.payload()
    assert payload["cameras"]["A"]["has_bottom_contact"] is True
    assert payload["cameras"]["B"]["has_bottom_contact"] is False
    assert payload["cameras"]["A"]["samples_with_bottom_contact"] == 1
    assert payload["cameras"]["B"]["samples_with_bottom_contact"] == 0
    assert payload["cameras"]["A"]["first_bottom_contact_at_seconds"] == pytest.approx(1.25)
    assert payload["cameras"]["B"]["max_bottom_ratio"] == pytest.approx(600 / 1080, abs=1e-6)


def test_recorder_recovers_when_sequence_resets(tmp_path, monkeypatch):
    recorder = DualPreviewRecorder(tmp_path, queue_size=8)

    def open_writer(item):
        path = recorder.session_dir / f"camera_{item.slot_id.lower()}.mp4"
        path.touch()
        return _FakeWriter(), path

    monkeypatch.setattr(recorder, "_open_writer", open_writer)
    session_dir = recorder.start()
    assert recorder.submit(_preview("A", 2, 1_000), _preview("B", 2, 1_100))
    assert recorder.submit(_preview("A", 4, 2_000), _preview("B", 4, 2_300))
    assert recorder.submit(_preview("A", 2, 3_000), _preview("B", 2, 3_100))
    assert recorder.submit(_preview("A", 4, 4_000), _preview("B", 4, 4_100))
    recorder.stop()

    manifest = load_manifest(session_dir)
    assert manifest["state"] == "complete"
    assert manifest["paired_samples"] == 4


def test_recorder_downscales_saved_video_but_keeps_source_geometry(tmp_path, monkeypatch):
    recorder = DualPreviewRecorder(tmp_path, queue_size=4, output_size=(16, 12))
    written_shapes: dict[str, list[tuple[int, ...]]] = {"A": [], "B": []}

    class ShapeWriter:
        def __init__(self, slot_id: str) -> None:
            self.slot_id = slot_id

        def write(self, frame: np.ndarray) -> None:
            written_shapes[self.slot_id].append(frame.shape)

        def release(self) -> None:
            pass

    def open_writer(item):
        path = recorder.session_dir / f"camera_{item.slot_id.lower()}.mp4"
        path.touch()
        return ShapeWriter(item.slot_id), path

    monkeypatch.setattr(recorder, "_open_writer", open_writer)
    session_dir = recorder.start()
    assert recorder.submit(_preview("A", 2, 1_000), _preview("B", 2, 1_100))
    recorder.stop()

    assert written_shapes == {"A": [(12, 16, 3)], "B": [(12, 16, 3)]}
    manifest = load_manifest(session_dir)
    assert manifest["saved_video_size"] == [16, 12]
    assert manifest["source_frame_sizes"] == {"A": [32, 24], "B": [32, 24]}
    assert manifest["sample_coordinate_space"] == "source_frame_pixels"


def test_recorder_rejects_partial_or_nonpositive_output_size(tmp_path):
    with pytest.raises(ValueError, match="output_size dimensions must be positive"):
        DualPreviewRecorder(tmp_path, output_size=(16, 0))


def test_doorway_windows_use_source_time_for_proximity_and_frame_indices_for_video() -> None:
    summary = RecordingReviewSummary(10.0)
    person = {"frame_size": [100, 100], "tracks": [{"track_id": 1, "bbox": [0, 0, 90, 100]}]}
    for index in range(250):
        at = index * .3 if index <= 100 else 30 + (index - 100) * .5 if index <= 200 else 80 + (index - 200) * 3
        summary.observe(index, {}, at_seconds=at)
    summary.observe(100, {"A": person}, at_seconds=30.0)
    summary.observe(104, {"B": person}, at_seconds=32.0)
    summary.observe(200, {"A": person}, at_seconds=80.0)
    summary.observe(210, {"B": person}, at_seconds=110.0)
    windows = passage_review_windows(summary.payload(), fps=10.0, duration_seconds=25.0)
    assert windows == [{"start_seconds": 9.4, "end_seconds": 10.9}]
    assert passage_review_windows({"cameras": {"A": {}, "B": {}}}, fps=10, duration_seconds=25) is None


def test_stationary_bottom_contact_does_not_select_five_minutes() -> None:
    summary = RecordingReviewSummary(1)
    person = {"frame_size": [100, 100], "tracks": [{"track_id": 1, "bbox": [0, 0, 90, 100]}]}
    for index in range(300):
        summary.observe(index, {"A": person, "B": person}, at_seconds=index)
    windows = passage_review_windows(summary.payload(), fps=1, duration_seconds=300)
    assert windows == [{"start_seconds": 0, "end_seconds": 3}, {"start_seconds": 297, "end_seconds": 300}]


def test_one_sided_contact_near_file_edge_is_retained_for_adjacent_review() -> None:
    summary = RecordingReviewSummary(1)
    person = {"frame_size": [100, 100], "tracks": [{"track_id": 1, "bbox": [0, 0, 90, 100]}]}
    for index in range(300):
        summary.observe(index, {"A": person} if index in (100, 298) else {}, at_seconds=index)
    payload = summary.payload()
    assert payload["boundary_context_required"] is True
    assert passage_review_windows(payload, fps=1, duration_seconds=300) == [{"start_seconds": 296, "end_seconds": 300}]


def test_motion_within_a_long_lived_track_keeps_the_doorway_window() -> None:
    summary = RecordingReviewSummary(1)
    for index in range(300):
        x = 20 if 150 <= index < 160 else 0
        person = {"frame_size": [100, 100], "tracks": [{"track_id": 1, "bbox": [x, 0, 90, 100]}]}
        summary.observe(index, {"A": person, "B": person}, at_seconds=index)
    windows = passage_review_windows(summary.payload(), fps=1, duration_seconds=300)
    assert any(row["start_seconds"] <= 150 < row["end_seconds"] for row in windows)
    assert any(row["start_seconds"] <= 160 < row["end_seconds"] for row in windows)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="recording requires ffmpeg")
def test_interrupted_append_keeps_both_cameras_and_metadata_on_one_decodable_prefix(tmp_path) -> None:
    manifest = {"target_fps": 10, "paired_samples": 35}
    for slot in ("a", "b"):
        writer = FragmentedVideoWriter(tmp_path / f"camera_{slot}.mp4", 10, (96, 54))
        for index in range(35):
            writer.write(np.full((54, 96, 3), index * 5, dtype=np.uint8))
        writer._process.stdin.flush()
        time.sleep(.1)
        writer._process.kill()
        writer._process.wait()
        writer._process.stdin.close()
        writer._process.stderr.close()
    for name in ("samples.jsonl", "timing.jsonl"):
        (tmp_path / name).write_text("".join(json.dumps({"sample_index": index}) + "\n" for index in range(35)))
    recover_fragmented_recording(tmp_path, manifest)
    assert 0 < manifest["paired_samples"] < 35
    for slot in ("a", "b"):
        capture = cv2.VideoCapture(str(tmp_path / f"camera_{slot}.mp4"))
        decoded = 0
        while capture.read()[0]:
            decoded += 1
        capture.release()
        assert decoded == manifest["paired_samples"]
    for name in ("samples.jsonl", "timing.jsonl"):
        assert len((tmp_path / name).read_text().splitlines()) == manifest["paired_samples"]


def test_compact_sample_tracks_dedups_passage_ring_and_omits_null_track_fields() -> None:
    from pipeline.recording.writer import _compact_sample_tracks

    emitted: dict[str, dict] = {}
    stale_event = {
        "event_id": "passage:stale:0",
        "direction": "entry",
        "status": "confirmed",
        "timestamp_ms": 1_000.0,
    }
    live_event = {
        "event_id": "passage:live:1",
        "direction": "entry",
        "status": "provisional",
        "timestamp_ms": 100_000.0,
    }
    base_tracks = {
        "A": {
            "tracks": [{"track_id": 1, "label": "Alice", "candidate_label": None}],
        },
        "B": {"tracks": []},
        "passage": {"events": [stale_event, live_event]},
    }

    first = _compact_sample_tracks(
        base_tracks,
        sample_at_seconds=0.0,
        captured_at_ns=100_000_000_000,
        emitted_passages=emitted,
    )
    assert first["A"]["tracks"] == [{"track_id": 1, "label": "Alice"}]
    assert [ev["event_id"] for ev in first["passage"]["events"]] == ["passage:live:1"]

    second = _compact_sample_tracks(
        base_tracks,
        sample_at_seconds=0.1,
        captured_at_ns=100_100_000_000,
        emitted_passages=emitted,
    )
    assert "passage" not in second

    updated_event = {**live_event, "status": "confirmed", "identity_label": "Alice"}
    third = _compact_sample_tracks(
        {**base_tracks, "passage": {"events": [stale_event, updated_event]}},
        sample_at_seconds=0.2,
        captured_at_ns=100_200_000_000,
        emitted_passages=emitted,
    )
    assert third["passage"]["events"] == [updated_event]
