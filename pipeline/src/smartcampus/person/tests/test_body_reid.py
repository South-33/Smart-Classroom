from __future__ import annotations

import numpy as np

from smartcampus.continuity import ContinuityOwner, ContinuityStream
from smartcampus.person.body_reid import BodyReidQueue
from smartcampus.types import PersonTrack


def _track(track_id: int, x: int = 0) -> PersonTrack:
    return PersonTrack(
        track_id=track_id,
        bbox=(x, 0, x + 40, 80),
        confidence=0.9,
        class_id=0,
        class_name="person",
    )


def _update(owner: ContinuityOwner, timestamp_ms: float, *tracks: PersonTrack):
    return owner.observe(
        (
            ContinuityStream(
                slot_id="A",
                camera_role="inside",
                frame_index=int(timestamp_ms),
                timestamp_ms=timestamp_ms,
                frame_size=(200, 100),
                tracks=tuple(tracks),
            ),
        )
    )


def _cropper(_frame: np.ndarray, bbox) -> np.ndarray:
    value = int(bbox[0]) % 255
    return np.full((256, 128, 3), value, dtype=np.uint8)


def test_body_reid_queue_is_refresh_bounded_and_does_not_keep_full_frames() -> None:
    owner = ContinuityOwner()
    queue = BodyReidQueue(refresh_ms=500.0, max_request_age_ms=250.0, max_pending=4)
    frame = np.zeros((100, 200, 3), dtype=np.uint8)

    first = _update(owner, 0.0, _track(1, 10))
    assert queue.observe(
        first, frames_by_slot={"A": frame}, cropper=_cropper, max_new_requests=2
    ) == 1
    request = queue.pop_batch(now_ms=0.0, max_batch_size=2)[0]
    assert request.crop.shape == (256, 128, 3)
    assert not np.shares_memory(request.crop, frame)
    queue.mark_completed(request)

    assert queue.observe(
        _update(owner, 400.0, _track(1, 20)),
        frames_by_slot={"A": frame},
        cropper=_cropper,
        max_new_requests=2,
    ) == 0
    assert queue.observe(
        _update(owner, 500.0, _track(1, 30)),
        frames_by_slot={"A": frame},
        cropper=_cropper,
        max_new_requests=2,
    ) == 1


def test_body_reid_pending_request_refreshes_only_after_it_is_stale() -> None:
    owner = ContinuityOwner()
    queue = BodyReidQueue(refresh_ms=100.0, max_request_age_ms=200.0, max_pending=4)
    frame = np.zeros((100, 200, 3), dtype=np.uint8)

    assert queue.observe(
        _update(owner, 0.0, _track(1, 10)),
        frames_by_slot={"A": frame},
        cropper=_cropper,
        max_new_requests=2,
    ) == 1
    assert queue.observe(
        _update(owner, 100.0, _track(1, 20)),
        frames_by_slot={"A": frame},
        cropper=_cropper,
        max_new_requests=2,
    ) == 0
    assert queue.observe(
        _update(owner, 250.0, _track(1, 30)),
        frames_by_slot={"A": frame},
        cropper=_cropper,
        max_new_requests=2,
    ) == 1
    assert queue.replaced_stale == 1
    request = queue.pop_batch(now_ms=250.0, max_batch_size=1)[0]
    assert request.timestamp_ms == 250.0
    assert int(request.crop[0, 0, 0]) == 30


def test_body_reid_queue_drops_stale_work_before_gpu_service() -> None:
    owner = ContinuityOwner()
    queue = BodyReidQueue(refresh_ms=100.0, max_request_age_ms=100.0, max_pending=4)
    frame = np.zeros((100, 200, 3), dtype=np.uint8)

    queue.observe(
        _update(owner, 0.0, _track(1)),
        frames_by_slot={"A": frame},
        cropper=_cropper,
        max_new_requests=2,
    )

    assert queue.pop_batch(now_ms=101.0, max_batch_size=2) == ()
    assert queue.pending_count == 0
    assert queue.dropped_stale == 1


def test_body_reid_queue_prioritizes_never_sampled_tracks_and_is_capacity_bounded() -> None:
    owner = ContinuityOwner()
    queue = BodyReidQueue(refresh_ms=1.0, max_request_age_ms=500.0, max_pending=2)
    frame = np.zeros((100, 200, 3), dtype=np.uint8)

    update = _update(owner, 0.0, _track(1, 10), _track(2, 20), _track(3, 30))
    assert queue.observe(
        update,
        frames_by_slot={"A": frame},
        cropper=_cropper,
        max_new_requests=3,
    ) == 2
    assert queue.pending_count == 2
    assert queue.dropped_capacity == 1
    batch = queue.pop_batch(now_ms=0.0, max_batch_size=2)
    assert [request.raw_track_id for request in batch] == [1, 2]
    snapshot = queue.snapshot()
    assert snapshot["pending"] == 0
    assert snapshot["dropped_capacity"] == 1
    assert snapshot["max_pending"] == 2


def test_unobserved_camera_does_not_forget_body_reid_refresh_history() -> None:
    owner = ContinuityOwner()
    queue = BodyReidQueue(refresh_ms=2_000.0, max_request_age_ms=250.0, max_pending=4)
    frame = np.zeros((100, 200, 3), dtype=np.uint8)

    first = owner.observe(
        (
            ContinuityStream(
                slot_id="B",
                camera_role="outside",
                frame_index=1,
                timestamp_ms=0.0,
                frame_size=(200, 100),
                tracks=(_track(7, 20),),
            ),
        )
    )
    assert queue.observe(
        first, frames_by_slot={"B": frame}, cropper=_cropper, max_new_requests=2
    ) == 1
    request = queue.pop_batch(now_ms=0.0, max_batch_size=1)[0]
    queue.mark_completed(request)

    skipped_b = owner.observe(
        (
            ContinuityStream(
                slot_id="A",
                camera_role="inside",
                frame_index=2,
                timestamp_ms=1_000.0,
                frame_size=(200, 100),
                tracks=(),
            ),
        )
    )
    assert queue.observe(
        skipped_b, frames_by_slot={"A": frame}, cropper=_cropper, max_new_requests=2
    ) == 0

    resumed_b = owner.observe(
        (
            ContinuityStream(
                slot_id="B",
                camera_role="outside",
                frame_index=3,
                timestamp_ms=1_100.0,
                frame_size=(200, 100),
                tracks=(_track(7, 25),),
            ),
        )
    )
    assert queue.observe(
        resumed_b, frames_by_slot={"B": frame}, cropper=_cropper, max_new_requests=2
    ) == 0


def test_body_reid_crop_preparation_is_bounded_per_observation() -> None:
    owner = ContinuityOwner()
    queue = BodyReidQueue(refresh_ms=500.0, max_request_age_ms=250.0, max_pending=16)
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    calls: list[int] = []

    def cropper(source: np.ndarray, bbox) -> np.ndarray:
        calls.append(int(bbox[0]))
        return _cropper(source, bbox)

    update = _update(
        owner,
        0.0,
        _track(1, 10),
        _track(2, 20),
        _track(3, 30),
        _track(4, 40),
        _track(5, 50),
    )
    assert queue.observe(
        update,
        frames_by_slot={"A": frame},
        cropper=cropper,
        max_new_requests=2,
    ) == 2
    assert len(calls) == 2
    assert queue.pending_count == 2
