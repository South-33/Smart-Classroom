from __future__ import annotations

import threading
import time

from smartcampus.runtime.passage_publish import (
    PassageObservationBatch,
    PassageQualificationWorker,
    PassageStreamObservation,
)
from smartcampus.types import PersonTrack


class _Runtime:
    def __init__(self) -> None:
        self.frames: list[int] = []
        self.advances: list[float] = []

    def observe_stream(self, **kwargs) -> None:
        self.frames.append(int(kwargs["frame_index"]))

    def advance(self, timestamp_ms: float) -> None:
        self.advances.append(float(timestamp_ms))

    def snapshot(self) -> dict[str, object]:
        return {
            "enabled": True,
            "mode": "active_residual",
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


def test_qualification_worker_processes_fifo_and_publishes_health() -> None:
    runtime = _Runtime()
    worker = PassageQualificationWorker(runtime, max_pending_batches=4)
    worker.start()
    try:
        worker.submit(_batch(1))
        worker.submit(_batch(2))
        _wait_until(lambda: worker.snapshot()["qualification_worker"]["processed_batches"] == 2)

        snapshot = worker.snapshot()
        assert runtime.frames == [1, 2]
        assert runtime.advances == [33.0, 66.0]
        assert snapshot["qualification_only"] is True
        assert snapshot["frames"] == [1, 2]
        assert snapshot["qualification_worker"]["dropped_batches"] == 0
        assert snapshot["qualification_worker"]["compute_ms"]["lifetime_count"] == 2
    finally:
        worker.close()


def test_qualification_worker_drops_oldest_instead_of_blocking_submitter() -> None:
    entered = threading.Event()
    release = threading.Event()

    class BlockingRuntime(_Runtime):
        def observe_stream(self, **kwargs) -> None:
            entered.set()
            release.wait(timeout=1.0)
            super().observe_stream(**kwargs)

    runtime = BlockingRuntime()
    worker = PassageQualificationWorker(runtime, max_pending_batches=2)
    worker.start()
    try:
        worker.submit(_batch(1))
        assert entered.wait(timeout=1.0)
        worker.submit(_batch(2))
        worker.submit(_batch(3))
        worker.submit(_batch(4))
        snapshot = worker.snapshot()
        assert snapshot["qualification_worker"]["dropped_batches"] == 1
        assert snapshot["qualification_worker"]["queue_depth"] == 2
        release.set()
        _wait_until(lambda: worker.snapshot()["qualification_worker"]["processed_batches"] == 3)
        assert runtime.frames == [1, 3, 4]
    finally:
        release.set()
        worker.close()


def test_qualification_worker_failure_is_observational_not_raised_to_submitter() -> None:
    class BrokenRuntime(_Runtime):
        def observe_stream(self, **kwargs) -> None:
            raise RuntimeError("candidate failed")

    worker = PassageQualificationWorker(BrokenRuntime())
    worker.start()
    try:
        worker.submit(_batch(1))
        _wait_until(lambda: worker.snapshot()["qualification_worker"]["state"] == "failed")
        snapshot = worker.snapshot()
        assert snapshot["qualification_worker"]["error"] == "RuntimeError: candidate failed"
        worker.submit(_batch(2))
        assert snapshot["qualification_worker"]["processed_batches"] == 0
    finally:
        worker.close()
