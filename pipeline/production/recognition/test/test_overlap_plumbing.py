"""Exact face-safety overlap membership for small and crowded scenes."""

import numpy as np

from pipeline.production.recognition.live import (
    BODY_CROP_OVERLAP_RATIO,
    RecognitionPipeline,
    _intersection_over_smaller,
)
from pipeline.production.types import PersonTrack


def _reference(tracks: list[PersonTrack]) -> set[int]:
    result: set[int] = set()
    for index, first in enumerate(tracks):
        for second in tracks[index + 1 :]:
            if _intersection_over_smaller(first.bbox, second.bbox) < BODY_CROP_OVERLAP_RATIO:
                continue
            result.add(first.track_id)
            result.add(second.track_id)
    return result


def test_dense_body_overlap_matches_scalar_reference() -> None:
    rng = np.random.default_rng(20261008)
    for n in (0, 1, 2, 3, 4, 7, 8, 9, 12, 15, 16, 17, 30, 50, 60):
        for _ in range(45):
            tracks = []
            for index in range(n):
                x1, y1 = (int(value) for value in rng.integers(-100, 1100, size=2))
                width, height = (int(value) for value in rng.integers(-1, 200, size=2))
                tracks.append(
                    PersonTrack(
                        track_id=index + 1,
                        bbox=(x1, y1, x1 + width, y1 + height),
                        confidence=0.9,
                    )
                )
            assert RecognitionPipeline._overlapping_track_ids(tracks) == _reference(tracks)
            full = _reference(tracks)
            for interested_count in (0, 1, 2, 3, max(0, n // 2), n):
                interested = {track.track_id for track in tracks[:interested_count]}
                assert RecognitionPipeline._overlapping_track_ids(
                    tracks, interested_ids=interested,
                ) == full & interested


def test_dense_overlap_handles_identical_nested_and_degenerate_boxes() -> None:
    bboxes = [
        (100, 100, 400, 400), (100, 100, 400, 400),
        (200, 200, 300, 300), (300, 300, 500, 500),
        (0, 0, 10, 10), (10, 10, 100, 100),
        (5, 5, 5, 40), (10, 10, 40, 10),
        (1000, 1000, 1100, 1100), (1050, 1050, 1120, 1120),
    ]
    tracks = [
        PersonTrack(track_id=i, bbox=bbox, confidence=0.9)
        for i, bbox in enumerate(bboxes)
    ]
    assert RecognitionPipeline._overlapping_track_ids(tracks) == _reference(tracks)
    for interested in ({0}, {0, 1}, {0, 1, 2}, {7}, {9}):
        assert RecognitionPipeline._overlapping_track_ids(
            tracks, interested_ids=interested,
        ) == _reference(tracks) & interested


def test_locked_subset_preserves_original_overlap_with_duplicate_test_ids() -> None:
    # Production tracker IDs are unique, but the helper must also preserve
    # its existing answer for test doubles that carry duplicate integer IDs.
    tracks = [
        PersonTrack(4, (10, 10, 90, 90), .9),
        PersonTrack(4, (10, 10, 90, 90), .9),
        PersonTrack(5, (300, 300, 400, 400), .9),
    ]
    assert RecognitionPipeline._overlapping_track_ids(
        tracks, interested_ids={4},
    ) == _reference(tracks) & {4}
