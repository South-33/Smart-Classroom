from __future__ import annotations

import numpy as np

from smartcampus.person.ultralytics_batched import split_prepared_end2end_rows


def test_prepared_detector_keeps_display_evidence_out_of_person_tracker() -> None:
    rows = np.asarray(
        [
            [10, 10, 100, 200, 0.90, 0],
            [15, 20, 90, 130, 0.88, 67],
            [20, 30, 110, 140, 0.75, 63],
            [30, 40, 120, 150, 0.70, 62],
            [40, 50, 130, 160, 0.99, 2],
            [50, 60, 140, 170, 0.10, 67],
        ],
        dtype=np.float32,
    )

    people, auxiliary = split_prepared_end2end_rows(rows, confidence=0.18)

    assert people.shape == (1, 6)
    assert int(people[0, 5]) == 0
    assert auxiliary.shape == (3, 6)
    assert {int(value) for value in auxiliary[:, 5]} == {62, 63, 67}


def test_prepared_detector_keeps_low_score_people_for_tracker_recovery_only() -> None:
    rows = np.asarray(
        [
            [10, 10, 100, 200, 0.90, 0],
            [12, 12, 102, 202, 0.10, 0],
            [15, 20, 90, 130, 0.10, 67],
            [20, 30, 110, 140, 0.25, 67],
        ],
        dtype=np.float32,
    )

    people, auxiliary = split_prepared_end2end_rows(
        rows,
        confidence=0.18,
        person_confidence=0.05,
    )

    assert people.shape == (2, 6)
    assert sorted(float(row[4]) for row in people) == [np.float32(0.10), np.float32(0.90)]
    assert auxiliary.shape == (1, 6)
    assert auxiliary[0, 4] == np.float32(0.25)


def test_overlapping_recovery_boxes_do_not_create_false_identity_ambiguity() -> None:
    from types import SimpleNamespace
    from smartcampus.person.sfsort_adapter import SFSORTTracker
    from smartcampus.types import PersonTrack, track_association_is_ambiguous

    tracker = SFSORTTracker(args=SimpleNamespace())
    tracker.update(np.asarray([[523.875, 736.5, 957.75, 1075.5, .90, 0]], dtype=np.float32))
    rows = np.asarray([
        [523.875, 736.5, 957.75, 1075.5, .176, 0],
        [556.5, 741.75, 955.5, 1080, .125, 0],
        [1200, 100, 1300, 300, .10, 0],
        [550, 750, 850, 1050, .80, 67],
    ], dtype=np.float32)
    people, auxiliary = split_prepared_end2end_rows(
        rows, confidence=.18, person_confidence=.05, person_iou=.78,
    )
    assert people.shape == (2, 6)
    assert auxiliary.shape == (1, 6)
    tracker.update(people)
    state = tracker.tracked_stracks[0]
    track = PersonTrack(
        state.track_id, tuple(state.bbox), state.score,
        association_stage=state.association_stage,
        association_margin=state.association_margin,
        association_reciprocal=state.association_reciprocal,
    )
    assert not track_association_is_ambiguous(track, minimum_margin=.175)
