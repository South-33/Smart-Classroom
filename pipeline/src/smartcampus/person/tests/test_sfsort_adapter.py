from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from smartcampus.person.sfsort_adapter import SFSORTTracker


def _args() -> SimpleNamespace:
    return SimpleNamespace(
        track_high_thresh=0.30,
        new_track_thresh=0.30,
        track_low_thresh=0.05,
        match_th_first=0.67,
        match_th_second=0.30,
        dynamic_tuning=False,
        marginal_timeout=45,
        central_timeout=45,
        frame_width=1920,
        frame_height=1080,
        horizontal_margin=None,
        vertical_margin=None,
    )


def test_sfsort_adapter_exposes_production_track_state_contract() -> None:
    tracker = SFSORTTracker(args=_args())
    detections = np.asarray(
        [[100.0, 120.0, 240.0, 420.0, 0.92, 0.0]],
        dtype=np.float32,
    )

    tracked = tracker.update(detections)

    assert tracked.shape == (1, 8)
    state = tracker.tracked_stracks[0]
    assert np.allclose(state.xyxy, detections[0, :4])
    assert state.frame_id == tracker.frame_id
    assert state.end_frame == tracker.frame_id
    assert state.is_activated is True
    assert state.score == np.float32(0.92)


def test_sfsort_adapter_keeps_recent_lost_state_compatible() -> None:
    tracker = SFSORTTracker(args=_args())
    tracker.update(
        np.asarray([[100.0, 120.0, 240.0, 420.0, 0.92, 0.0]], dtype=np.float32)
    )

    tracker.update(np.empty((0, 6), dtype=np.float32))

    assert tracker.tracked_stracks == []
    assert len(tracker.lost_stracks) == 1
    state = tracker.lost_stracks[0]
    assert np.allclose(state.xyxy, [100.0, 120.0, 240.0, 420.0])
    assert state.end_frame == 1
    assert state.is_activated is True
    assert state.score == np.float32(0.92)


def test_sfsort_adapter_preserves_current_detection_indices() -> None:
    tracker = SFSORTTracker(args=_args())
    first = np.asarray(
        [
            [100.0, 120.0, 240.0, 420.0, 0.91, 0.0],
            [600.0, 130.0, 760.0, 430.0, 0.88, 0.0],
        ],
        dtype=np.float32,
    )
    tracker.update(first)
    second = np.asarray(
        [
            [602.0, 130.0, 762.0, 430.0, 0.77, 0.0],
            [102.0, 120.0, 242.0, 420.0, 0.82, 0.0],
        ],
        dtype=np.float32,
    )

    tracked = tracker.update(second)

    assert tracked.shape == (2, 8)
    for row in tracked:
        detection_index = int(row[7])
        assert np.allclose(row[:4], second[detection_index, :4])
        assert row[5] == second[detection_index, 4]
        assert row[6] == second[detection_index, 5]
