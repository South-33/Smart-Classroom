from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from smartcampus.person.sfsort_adapter import SFSORTTracker
from smartcampus.person.vendor.sfsort import SFSORT


def _args() -> SimpleNamespace:
    return SimpleNamespace(
        track_high_thresh=0.30,
        new_track_thresh=0.30,
        track_low_thresh=0.05,
        match_th_first=0.67,
        match_th_second=0.30,
        track_first_margin=0.005,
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


def test_sfsort_low_score_detection_recovers_existing_track_without_spawning_one() -> None:
    tracker = SFSORTTracker(args=_args())
    low = np.asarray([[100.0, 120.0, 240.0, 420.0, 0.10, 0.0]], dtype=np.float32)

    assert tracker.update(low).shape == (0, 8)

    high = np.asarray([[100.0, 120.0, 240.0, 420.0, 0.92, 0.0]], dtype=np.float32)
    started = tracker.update(high)
    assert started.shape == (1, 8)
    track_id = int(started[0, 4])

    recovered = tracker.update(low)
    assert recovered.shape == (1, 8)
    assert int(recovered[0, 4]) == track_id
    assert recovered[0, 5] == np.float32(0.10)


def test_sfsort_unmatched_low_score_detection_keeps_old_track_lost() -> None:
    tracker = SFSORTTracker(args=_args())
    started = tracker.update(
        np.asarray([[100.0, 120.0, 240.0, 420.0, 0.92, 0.0]], dtype=np.float32)
    )
    track_id = int(started[0, 4])

    unrelated_low = np.asarray(
        [[900.0, 700.0, 1040.0, 1000.0, 0.10, 0.0]],
        dtype=np.float32,
    )
    assert tracker.update(unrelated_low).shape == (0, 8)
    assert tracker.tracked_stracks == []
    assert [int(track.track_id) for track in tracker.lost_stracks] == [track_id]


def test_sfsort_duplicate_person_candidates_do_not_spawn_or_steal_ids() -> None:
    tracker = SFSORTTracker(args=_args())
    first = np.asarray(
        [
            [568.125, 501.75, 814.5, 854.25, 0.92, 0.0],
            [567.75, 499.5, 810.0, 859.5, 0.78, 0.0],
            [570.0, 500.25, 775.5, 776.25, 0.66, 0.0],
        ],
        dtype=np.float32,
    )

    started = tracker.update(first)

    assert started.shape == (1, 8)
    track_id = int(started[0, 4])

    next_frame = np.asarray(
        [
            [594.0, 496.125, 738.0, 837.0, 0.49, 0.0],
            [592.125, 498.0, 744.75, 1016.25, 0.42, 0.0],
            [591.375, 497.25, 747.75, 1042.5, 0.36, 0.0],
        ],
        dtype=np.float32,
    )
    tracked = tracker.update(next_frame)

    assert tracked.shape == (1, 8)
    assert int(tracked[0, 4]) == track_id
    assert len(tracker.tracked_stracks) == 1


def test_sfsort_reciprocal_first_only_locks_clear_local_pair() -> None:
    cost = np.asarray(
        [
            [0.100, 0.108],
            [0.106, 0.300],
        ],
        dtype=np.float64,
    )

    normal, _, _ = SFSORT.linear_assignment(cost, 0.67)
    reciprocal, _, _ = SFSORT.linear_assignment_track_first(cost, 0.67, 0.005)
    too_strict, _, _ = SFSORT.linear_assignment_track_first(cost, 0.67, 0.007)

    assert {tuple(row) for row in normal} == {(0, 1), (1, 0)}
    assert {tuple(row) for row in reciprocal} == {(0, 0), (1, 1)}
    assert {tuple(row) for row in too_strict} == {(0, 1), (1, 0)}


def test_sfsort_exposes_reciprocal_association_margin() -> None:
    tracker = SFSORTTracker(args=_args())
    tracker.update(
        np.asarray(
            [
                [100.0, 100.0, 220.0, 420.0, 0.9, 0.0],
                [500.0, 100.0, 620.0, 420.0, 0.9, 0.0],
            ],
            dtype=np.float32,
        )
    )

    tracker.update(
        np.asarray(
            [
                [105.0, 100.0, 225.0, 420.0, 0.9, 0.0],
                [495.0, 100.0, 615.0, 420.0, 0.9, 0.0],
            ],
            dtype=np.float32,
        )
    )

    assert len(tracker.tracked_stracks) == 2
    for state in tracker.tracked_stracks:
        assert state.association_stage == "high"
        assert state.association_cost is not None
        assert state.association_margin is not None
        assert state.association_margin > 0.0
        assert state.association_reciprocal is True


def test_sfsort_marks_uncontested_match_without_fake_infinite_margin() -> None:
    tracker = SFSORTTracker(args=_args())
    tracker.update(
        np.asarray([[100.0, 100.0, 220.0, 420.0, 0.9, 0.0]], dtype=np.float32)
    )
    tracker.update(
        np.asarray([[104.0, 100.0, 224.0, 420.0, 0.9, 0.0]], dtype=np.float32)
    )

    state = tracker.tracked_stracks[0]
    assert state.association_stage == "high"
    assert state.association_margin is None
    assert state.association_reciprocal is True


def test_sfsort_separate_person_still_starts_a_new_track() -> None:
    tracker = SFSORTTracker(args=_args())
    started = tracker.update(
        np.asarray([[100.0, 120.0, 240.0, 420.0, 0.92, 0.0]], dtype=np.float32)
    )
    first_id = int(started[0, 4])

    tracked = tracker.update(
        np.asarray(
            [
                [102.0, 120.0, 242.0, 420.0, 0.91, 0.0],
                [700.0, 120.0, 850.0, 430.0, 0.88, 0.0],
            ],
            dtype=np.float32,
        )
    )

    assert tracked.shape == (2, 8)
    ids = {int(row[4]) for row in tracked}
    assert first_id in ids
    assert len(ids) == 2

def test_sfsort_nested_person_candidate_does_not_replace_full_body_track() -> None:
    tracker = SFSORTTracker(args=_args())
    started = tracker.update(
        np.asarray([[593.0, 510.0, 748.0, 996.0, 0.44, 0.0]], dtype=np.float32)
    )
    track_id = int(started[0, 4])

    duplicate_frame = np.asarray(
        [
            [584.0, 512.0, 750.0, 998.0, 0.344, 0.0],
            [592.0, 510.0, 723.0, 786.0, 0.502, 0.0],
        ],
        dtype=np.float32,
    )
    tracked = tracker.update(duplicate_frame)
    assert tracked.shape == (1, 8)
    assert int(tracked[0, 4]) == track_id

    low_full_body_high_nested = np.asarray(
        [
            [581.0, 512.0, 716.0, 785.0, 0.674, 0.0],
            [572.0, 516.0, 754.0, 997.0, 0.173, 0.0],
        ],
        dtype=np.float32,
    )
    recovered = tracker.update(low_full_body_high_nested)
    assert recovered.shape == (1, 8)
    assert int(recovered[0, 4]) == track_id
    assert len(tracker.tracked_stracks) == 1

def test_sfsort_recovers_same_raw_id_after_short_detector_gap() -> None:
    tracker = SFSORTTracker(args=_args())
    started = tracker.update(
        np.asarray([[100.0, 100.0, 220.0, 420.0, 0.90, 0.0]], dtype=np.float32)
    )
    track_id = int(started[0, 4])

    for _ in range(10):
        assert tracker.update(np.empty((0, 6), dtype=np.float32)).shape == (0, 8)

    recovered = tracker.update(
        np.asarray([[112.0, 100.0, 232.0, 420.0, 0.90, 0.0]], dtype=np.float32)
    )

    assert recovered.shape == (1, 8)
    assert int(recovered[0, 4]) == track_id
    assert tracker.lost_stracks == []


def test_sfsort_crossing_warns_before_any_raw_id_swap() -> None:
    tracker = SFSORTTracker(args=_args())
    identity_safety_margin = 0.175
    warning_seen = False
    swap_seen = False

    for step in range(9):
        first_x = 100.0 + 45.0 * step
        second_x = 500.0 - 45.0 * step
        detections = np.asarray(
            [
                [first_x, 100.0, first_x + 100.0, 400.0, 0.90, 0.0],
                [second_x, 100.0, second_x + 100.0, 400.0, 0.90, 0.0],
            ],
            dtype=np.float32,
        )
        tracked = tracker.update(detections)
        assert tracked.shape == (2, 8)
        assert {int(row[4]) for row in tracked} == {0, 1}

        margins = [
            state.association_margin
            for state in tracker.tracked_stracks
            if state.association_margin is not None
        ]
        if margins and min(margins) <= identity_safety_margin:
            warning_seen = True

        row_for_first_raw_id = next(row for row in tracked if int(row[4]) == 0)
        if int(row_for_first_raw_id[7]) != 0:
            swap_seen = True
            assert warning_seen, (
                "SFSORT raw identity changed physical trajectories before its association "
                "diagnostics gave recognition a chance to fail closed"
            )
            break

    # This symmetric geometry currently causes a raw-ID swap. If a future
    # tracker improvement avoids it entirely, that is also safe and this test
    # should keep passing without forcing the old failure mode to remain.
    if swap_seen:
        assert warning_seen
