from __future__ import annotations

from pathlib import Path

import numpy as np

from smartcampus.doorway_motion import (
    _strict_action_threshold,
    _thresholded_predictions,
    OnnxMotionClassifier,
    calibrate_paired_thresholds,
    motion_matrix_from_samples,
    predict_motion,
)


def _sample(*, role: str, label: str) -> dict:
    return {
        "params": {
            "camera_role": role,
            "motion_label": label,
            "frame_width": 100,
            "frame_height": 100,
            "fps": 10.0,
            "forced_tail_dropout": False,
        },
        "frames": [
            {
                "frame_index": index,
                "timestamp_ms": index * 100.0,
                "track_id": 7,
                "bbox_xyxy": [30 + index, 20 + index, 60 + index, 80 + index],
                "visible_fraction": 1.0,
            }
            for index in range(5)
        ],
    }


def test_motion_matrix_keeps_only_requested_camera_role() -> None:
    rows, targets = motion_matrix_from_samples(
        [
            _sample(role="hall_facing", label="outside_approach"),
            _sample(role="inside_facing", label="inside_arrival_away"),
        ],
        role="hall_facing",
    )

    assert rows.shape[0] == 1
    assert targets.tolist() == [0]


def test_strict_action_threshold_has_zero_validation_false_positives() -> None:
    labels = np.asarray([0, 0, 1, 1, 4], dtype=np.int64)
    probabilities = np.asarray(
        [
            [0.98, 0.01, 0.00, 0.00, 0.01],
            [0.88, 0.04, 0.02, 0.01, 0.05],
            [0.92, 0.04, 0.01, 0.01, 0.02],
            [0.20, 0.70, 0.02, 0.01, 0.07],
            [0.30, 0.05, 0.03, 0.02, 0.60],
        ],
        dtype=np.float64,
    )

    threshold = _strict_action_threshold(labels, probabilities, action_index=0)
    predictions = _thresholded_predictions(
        probabilities,
        threshold=threshold,
        unknown_index=4,
        action_index=0,
    )

    assert threshold > 0.92
    assert not np.any((predictions == 0) & (labels != 0))


def test_action_abstention_does_not_erase_non_action_predictions() -> None:
    probabilities = np.asarray(
        [
            [0.80, 0.10, 0.04, 0.02, 0.04],
            [0.10, 0.55, 0.10, 0.05, 0.20],
        ],
        dtype=np.float64,
    )

    predictions = _thresholded_predictions(
        probabilities,
        threshold=0.90,
        unknown_index=4,
        action_index=0,
    )

    assert predictions.tolist() == [4, 1]


def test_predict_motion_abstains_only_from_low_confidence_action() -> None:
    class FakeModel:
        def __init__(self, probabilities: list[float]) -> None:
            self.probabilities = probabilities

        def predict_proba(self, _features):
            return np.asarray([self.probabilities], dtype=np.float64)

    payload = {
        "role": "hall_facing",
        "labels": (
            "outside_approach",
            "outside_pass_by",
            "outside_retreat",
            "outside_wait",
            "outside_unknown",
        ),
        "unknown_label": "outside_unknown",
        "decision_threshold": 0.90,
        "model": FakeModel([0.80, 0.10, 0.04, 0.02, 0.04]),
    }
    sample = _sample(role="hall_facing", label="outside_approach")

    abstained = predict_motion(payload, sample)
    payload["model"] = FakeModel([0.10, 0.70, 0.08, 0.04, 0.08])
    pass_by = predict_motion(payload, sample)

    assert abstained.raw_label == "outside_approach"
    assert abstained.label == "outside_unknown"
    assert pass_by.label == "outside_pass_by"


def test_paired_calibration_preserves_recall_while_removing_final_false_entries() -> None:
    class BatchModel:
        def __init__(self, probabilities: list[list[float]]) -> None:
            self.probabilities = probabilities

        def predict_proba(self, _features):
            return np.asarray(self.probabilities, dtype=np.float64)

    outside_payload = {
        "role": "hall_facing",
        "labels": (
            "outside_approach",
            "outside_pass_by",
            "outside_retreat",
            "outside_wait",
            "outside_unknown",
        ),
        "model": BatchModel(
            [
                [0.80, 0.05, 0.05, 0.05, 0.05],
                [0.90, 0.03, 0.02, 0.02, 0.03],
                [0.85, 0.04, 0.03, 0.03, 0.05],
                [0.20, 0.60, 0.05, 0.05, 0.10],
            ]
        ),
    }
    inside_payload = {
        "role": "inside_facing",
        "labels": (
            "inside_arrival_away",
            "inside_away_existing",
            "inside_toward_door",
            "inside_pass_by",
            "inside_wait",
            "inside_unknown",
        ),
        "model": BatchModel(
            [
                [0.80, 0.04, 0.04, 0.04, 0.04, 0.04],
                [0.70, 0.06, 0.06, 0.06, 0.06, 0.06],
                [0.60, 0.08, 0.08, 0.08, 0.08, 0.08],
                [0.20, 0.50, 0.05, 0.05, 0.05, 0.15],
            ]
        ),
    }
    episodes = [
        {
            "label": label,
            "path_type": route,
            "outside_sample": _sample(role="hall_facing", label="outside_unknown"),
            "inside_sample": _sample(role="inside_facing", label="inside_unknown"),
        }
        for label, route in (
            ("entry", "direct_entry"),
            ("entry", "queued_entry"),
            ("not_entry", "track_loss_before_commit"),
            ("not_entry", "walk_past_near"),
        )
    ]

    report = calibrate_paired_thresholds(outside_payload, inside_payload, episodes)

    assert report["false_positives"] == 0
    assert report["true_positives"] == 2
    assert report["physical_recall"] == 1.0
    assert report["inside_threshold"] > 0.60
    assert report["per_effective_fps"]["10"]["false_entries"] == 0
    assert report["per_dropout"]["complete_track"]["true_positives"] == 2


def test_tracked_onnx_motion_models_load_with_distinct_camera_roles() -> None:
    outside = OnnxMotionClassifier(Path("data/models/doorway_motion_outside_v1.onnx"))
    inside = OnnxMotionClassifier(Path("data/models/doorway_motion_inside_v1.onnx"))

    assert outside.role == "hall_facing"
    assert outside.action_label == "outside_approach"
    assert 0.0 < outside.decision_threshold <= 1.0
    assert inside.role == "inside_facing"
    assert inside.action_label == "inside_arrival_away"
    assert 0.0 < inside.decision_threshold <= 1.0
