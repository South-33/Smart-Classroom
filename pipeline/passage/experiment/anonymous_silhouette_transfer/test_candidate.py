"""No actor identity or future frame may leak into silhouette event features."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline.passage.experiment.anonymous_silhouette_transfer.candidate import (
    _fit, _predict, anonymous_occupancy, causal_features, propose_events,
)


def test_union_forgets_actor_ownership_and_handles_occluded_masks(tmp_path: Path):
    first = np.zeros((240, 320), dtype=np.uint8)
    second = first.copy()
    first[10:70, 30:90] = 255
    second[50:100, 70:130] = 255
    manifest = {"source_frames": 2, "actor_count": 2, "actor_masks": []}
    for role in ("inside", "outside"):
        for frame in range(2):
            for i, value in enumerate((first, second)):
                filename = f"{role}-{frame}-actor-{i}.png"
                assert cv2.imwrite(str(tmp_path / filename), value)
                manifest["actor_masks"].append(dict(
                    role=role, source_frame=frame, path=filename,
                    actor_id=f"synthetic-{i}",
                ))
    baseline = anonymous_occupancy(tmp_path, manifest)
    assert baseline.shape == (2, 2, 3, 3)
    assert baseline.max() > 0
    for row in manifest["actor_masks"]:
        row["actor_id"] = "swapped-placeholder"
    assert np.array_equal(anonymous_occupancy(tmp_path, manifest), baseline)
    # Swapping record order never changes the unowned pixel-union feature.
    manifest["actor_masks"] = list(reversed(manifest["actor_masks"]))
    assert np.array_equal(anonymous_occupancy(tmp_path, manifest), baseline)


def test_causal_history_does_not_see_next_frame():
    occ = np.zeros((33, 2, 3, 3), dtype=np.float64)
    occ[:26, 0, 1, 1] = 0.2
    features_before, times_before = causal_features(occ, 15.0)
    occ[25:, 0, 1, 1] = 1.0
    features_after, times_after = causal_features(occ, 15.0)
    np.testing.assert_array_equal(times_after, times_before)
    np.testing.assert_array_equal(features_before[0], features_after[0])
    assert not np.array_equal(features_before[1], features_after[1])
    with pytest.raises(ValueError, match="too low"):
        causal_features(occ, 2.0)


def test_refractory_suppresses_fragments_but_not_later_physical_event():
    times = np.array([1200, 1333, 1467, 1733, 2900], dtype=np.float64)
    scores = np.array([0.9, 0.91, 0.92, 0.1, 0.8])
    assert propose_events(times, scores, 0.7) == [
        {"direction": "entry", "timestamp_ms": 1200.0},
        {"direction": "entry", "timestamp_ms": 2900.0},
    ]


def test_small_regularized_logistic_head_separates_synthetic_signal():
    positives = np.array([[1.0, 0.0]] * 6)
    negatives = np.array([[0.0, 1.0]] * 18)
    training = [{"features": np.concatenate((positives, negatives)),
                 "targets": np.r_[np.ones(len(positives)),
                                   np.zeros(len(negatives))]}]
    fitted = _fit(training)
    scores = _predict(np.array([[1.0, 0.0], [0.0, 1.0]]), fitted)
    assert 0.5 < scores[0] <= 1.0
    assert 0.0 <= scores[1] < 0.5
