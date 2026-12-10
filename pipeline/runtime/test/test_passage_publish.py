from __future__ import annotations

import threading
import time

from pipeline.runtime.passage_publish import (
    PassageObservationBatch,
    PassageProcessWorker,
    PassageWorker,
    PassageStreamObservation,
)
from pipeline.runtime.types import PersonTrack


class _Runtime:
    def __init__(self) -> None:
        self.frames: list[int] = []
        self.advances: list[float] = []
        self.calls: list[object] = []

    def observe_stream(self, **kwargs) -> None:
        self.frames.append(int(kwargs["frame_index"]))
        self.calls.append(kwargs)

    def advance(self, timestamp_ms: float) -> None:
        self.advances.append(float(timestamp_ms))
        self.calls.append(timestamp_ms)

    def snapshot(self) -> dict[str, object]:
        return {
            "enabled": True,
            "mode": "scene_crossing",
            "candidate_id": "candidate",
            "frames": list(self.frames),
        }


def _batch(frame_index: int, *, submitted_at: float | None = None) -> PassageObservationBatch:
    timestamp_ms = frame_index * 33.0
    return PassageObservationBatch(
        streams=(
            PassageStreamObservation(
                slot_id="A",
                camera_role="outside",
                timestamp_ms=timestamp_ms,
                frame_index=frame_index,
                frame_size=(1920, 1080),
                person_tracks=(PersonTrack(frame_index, (1, 2, 3, 4), 0.9),),
                tracker_lifecycle={"active_track_ids": (frame_index,), "lost_track_ids": ()},
            ),
        ),
        advance_timestamp_ms=timestamp_ms,
        submitted_at=time.monotonic() if submitted_at is None else submitted_at,
    )


def _wait_until(predicate, *, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition did not become true")


def test_worker_processes_fifo_and_publishes_health() -> None:
    runtime = _Runtime()
    replay_runtime = _Runtime()
    batches = [_batch(1), _batch(2)]
    batches[0] = PassageObservationBatch(
        streams=batches[0].streams + (PassageStreamObservation(
            slot_id="B", camera_role="inside", timestamp_ms=31.0, frame_index=3,
            frame_size=(960, 540), person_tracks=(),
            tracker_lifecycle={"active_track_ids": (), "lost_track_ids": (7,)},
        ),),
        advance_timestamp_ms=33.0, submitted_at=batches[0].submitted_at,
    )
    worker = PassageWorker(runtime, max_pending_batches=4)
    worker.start()
    try:
        for batch in batches:
            batch.apply(replay_runtime)
            worker.submit(batch)
        _wait_until(lambda: worker.snapshot()["worker"]["processed_batches"] == 2)

        snapshot = worker.snapshot()
        assert runtime.frames == [1, 3, 2]
        assert runtime.advances == [33.0, 66.0]
        assert snapshot["frames"] == [1, 3, 2]
        assert runtime.calls == replay_runtime.calls
        assert runtime.calls[1]["tracker_lifecycle"]["lost_track_ids"] == (7,)
        assert runtime.calls[2] == 33.0  # Advance only after both cameras.
        assert snapshot["worker"]["dropped_batches"] == 0
        assert snapshot["worker"]["compute_ms"]["lifetime_count"] == 2
    finally:
        worker.close()


def test_process_worker_preserves_fifo_and_publishes_health() -> None:
    worker = PassageProcessWorker(_Runtime, max_pending_batches=4)
    worker.start()
    try:
        worker.submit(_batch(1))
        worker.submit(_batch(2))
        _wait_until(
            lambda: worker.snapshot()["worker"]["processed_batches"] == 2,
            timeout=3.0,
        )

        snapshot = worker.snapshot()
        assert snapshot["frames"] == [1, 2]
        assert snapshot["worker"]["submitted_batches"] == 2
        assert snapshot["worker"]["processed_batches"] == 2
        assert snapshot["worker"]["dropped_batches"] == 0
        assert snapshot["worker"]["queue_depth"] == 0
        assert snapshot["worker"]["compute_ms"]["lifetime_count"] == 2
        assert snapshot["worker"]["state"] == "running"
    finally:
        worker.close()


def test_worker_drops_oldest_instead_of_blocking_submitter() -> None:
    entered = threading.Event()
    release = threading.Event()

    class BlockingRuntime(_Runtime):
        def observe_stream(self, **kwargs) -> None:
            entered.set()
            release.wait(timeout=1.0)
            super().observe_stream(**kwargs)

    runtime = BlockingRuntime()
    worker = PassageWorker(runtime, max_pending_batches=2)
    worker.start()
    try:
        worker.submit(_batch(1))
        assert entered.wait(timeout=1.0)
        worker.submit(_batch(2))
        worker.submit(_batch(3))
        worker.submit(_batch(4))
        snapshot = worker.snapshot()
        assert snapshot["worker"]["dropped_batches"] == 1
        assert snapshot["worker"]["queue_depth"] == 2
        release.set()
        _wait_until(lambda: worker.snapshot()["worker"]["processed_batches"] == 3)
        assert runtime.frames == [1, 3, 4]
    finally:
        release.set()
        worker.close()


def test_worker_failure_is_reported_without_blocking_camera_submitter() -> None:
    class BrokenRuntime(_Runtime):
        def observe_stream(self, **kwargs) -> None:
            raise RuntimeError("candidate failed")

    worker = PassageWorker(BrokenRuntime())
    worker.start()
    try:
        worker.submit(_batch(1))
        _wait_until(lambda: worker.snapshot()["worker"]["state"] == "failed")
        snapshot = worker.snapshot()
        assert snapshot["worker"]["error"] == "RuntimeError: candidate failed"
        worker.submit(_batch(2))
        assert snapshot["worker"]["processed_batches"] == 0
    finally:
        worker.close()


class _EventEmittingRuntime(_Runtime):
    def __init__(self) -> None:
        super().__init__()
        self._events: list[dict[str, object]] = []

    def advance(self, timestamp_ms: float) -> None:
        super().advance(timestamp_ms)
        if len(self.advances) in {1, 3}:
            self._events.append({"event_id": f"ev:{len(self._events) + 1}", "ts": timestamp_ms})

    def snapshot(self) -> dict[str, object]:
        base = super().snapshot()
        base["events"] = list(self._events)
        base["event_history_total"] = len(self._events)
        return base


def test_process_worker_reuses_unchanged_events_and_delivers_updates() -> None:
    worker = PassageProcessWorker(_EventEmittingRuntime, startup_timeout=10.0)
    worker.start()
    try:
        assert worker.snapshot()["events"] == []
        worker.submit(_batch(1))
        _wait_until(lambda: worker.snapshot()["worker"]["processed_batches"] == 1)
        assert [e["event_id"] for e in worker.snapshot()["events"]] == ["ev:1"]
        # Frame 2 emits no new event: events list must stay intact via unchanged path.
        worker.submit(_batch(2))
        _wait_until(lambda: worker.snapshot()["worker"]["processed_batches"] == 2)
        assert [e["event_id"] for e in worker.snapshot()["events"]] == ["ev:1"]
        # Frame 3 emits a second event: update must arrive immediately.
        worker.submit(_batch(3))
        _wait_until(lambda: worker.snapshot()["worker"]["processed_batches"] == 3)
        assert [e["event_id"] for e in worker.snapshot()["events"]] == ["ev:1", "ev:2"]
    finally:
        worker.close()
