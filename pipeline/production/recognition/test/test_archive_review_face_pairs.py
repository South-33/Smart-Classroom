from __future__ import annotations

import numpy as np
import pytest

from pipeline.production.recognition.experiment.archive_review_face_pairs import (
    _coverage_summary,
    _best_fragment_samples,
    conservative_bidirectional_score,
)


def test_conservative_bidirectional_score_uses_weaker_direction() -> None:
    left = np.asarray([[1.0, 0.0], [0.8, 0.6]], dtype=np.float32)
    right = np.asarray([[1.0, 0.0]], dtype=np.float32)
    # left->right medians the two available scores (1.0 and 0.8) => 0.9;
    # right->left has one best score => 1.0. Conservative result is 0.9.
    assert conservative_bidirectional_score(left, right) == pytest.approx(0.9)


def test_conservative_bidirectional_score_rejects_empty_or_mismatched_inputs() -> None:
    with pytest.raises(ValueError):
        conservative_bidirectional_score(
            np.empty((0, 2), dtype=np.float32),
            np.ones((1, 2), dtype=np.float32),
        )
    with pytest.raises(ValueError):
        conservative_bidirectional_score(
            np.ones((1, 2), dtype=np.float32),
            np.ones((1, 3), dtype=np.float32),
        )


def test_best_fragment_samples_prefers_head_pose_with_temporal_spread() -> None:
    rows = {}
    for index in range(12):
        confidence = 0.9 if index in {2, 6, 10} else 0.2
        rows[index] = {
            "tracks": {
                "A": {
                    "tracks": [{
                        "track_id": 7,
                        "pose_keypoints": [
                            [0.0, 0.0, confidence],
                            [0.0, 0.0, confidence],
                            [0.0, 0.0, confidence],
                        ],
                    }],
                },
            },
        }
    assert _best_fragment_samples(
        rows,
        slot="A",
        track_id=7,
        start=0,
        end=11,
        limit=3,
    ) == [2, 6, 10]


def test_coverage_summary_keeps_gate_failures_separate_from_identity_scores() -> None:
    events = [
        {
            "fragments": [
                {"usable": 3, "rejections": {"Pose face keypoints below confidence": 1}},
                {"usable": 2, "rejections": {"Pose face keypoints below confidence": 2}},
            ],
        },
        {
            "fragments": [
                {"usable": 1, "rejections": {"Pose eyes too close": 1}},
                {"usable": 0, "rejections": {"Pose face keypoints below confidence": 4}},
            ],
        },
    ]
    summary = _coverage_summary(events, minimum_embeddings_per_fragment=3)
    assert summary["fragments_total"] == 4
    assert summary["fragments_with_any_embedding"] == 3
    assert summary["fragments_meeting_minimum"] == 1
    assert summary["event_coverage"] == {
        "all_fragments_at_least_1": 1,
        "all_fragments_at_least_2": 1,
        "all_fragments_at_least_3": 0,
    }
    assert summary["rejections"] == {
        "Pose face keypoints below confidence": 7,
        "Pose eyes too close": 1,
    }
