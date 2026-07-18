from __future__ import annotations

import joblib
import json
import numpy as np
import pytest

from smartcampus.doorway_sim import SimConfig, default_scene, generate_samples
from smartcampus.entry_classifier import (
    FEATURE_NAMES,
    evaluate_inside_entry_confirmation,
    features_from_sample,
    hybrid_policy_predictions,
    predict_entry_probability,
    predict_track_boxes,
    train_entry_classifier,
)


def test_features_from_sample_has_stable_shape() -> None:
    sample = generate_samples(default_scene(), SimConfig(count=1, seed=101))[0]

    features = features_from_sample(
        {
            "label": sample.label,
            "frames": [
                {
                    "bbox_xyxy": None if frame.bbox_xyxy is None else list(frame.bbox_xyxy),
                    "visible_fraction": frame.visible_fraction,
                    "track_id": frame.track_id,
                    "frame_index": frame.frame_index,
                    "timestamp_ms": frame.timestamp_ms,
                }
                for frame in sample.frames
            ],
        }
    )

    assert features.shape == (len(FEATURE_NAMES),)
    assert features.dtype.kind == "f"


def test_train_entry_classifier_writes_model_and_report(tmp_path) -> None:
    samples = generate_samples(default_scene(), SimConfig(count=260, seed=44, entry_fraction=0.5))
    payloads = [
        {
            "sample_id": sample.sample_id,
            "label": sample.label,
            "negative_subtype": sample.negative_subtype,
            "frames": [
                {
                    "bbox_xyxy": None if frame.bbox_xyxy is None else list(frame.bbox_xyxy),
                    "visible_fraction": frame.visible_fraction,
                    "track_id": frame.track_id,
                    "frame_index": frame.frame_index,
                    "timestamp_ms": frame.timestamp_ms,
                }
                for frame in sample.frames
            ],
        }
        for sample in samples
    ]

    result = train_entry_classifier(payloads, model_path=tmp_path / "entry.joblib", report_path=tmp_path / "report.json", seed=4)

    assert result.model_path.exists()
    assert result.report_path.exists()
    assert result.accuracy >= 0.7
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["hybrid_policy_report"]["coverage"] >= 0.0
    assert report["recommended_policy"]["entry_min_floor_commit_margin"] < 0.0
    model_payload = joblib.load(result.model_path)
    assert model_payload["recommended_not_entry_threshold"] == 0.03
    probability = predict_entry_probability(model_payload, payloads[0])
    assert 0.0 <= probability <= 1.0
    prediction = predict_track_boxes(
        model_payload,
        [(100, 120, 180, 320), (120, 130, 230, 420), None, (130, 140, 320, 640)],
        frame_width=1280,
        frame_height=720,
        fps=30.0,
    )
    assert prediction.label in {"entry", "not_entry", "unknown"}
    assert 0.0 <= prediction.probability <= 1.0
    assert 0.0 <= prediction.visible_ratio <= 1.0
    assert prediction.reason


def test_inside_confirmation_requires_model_presence_consensus_or_stable_geometry() -> None:
    features = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    index = {name: position for position, name in enumerate(FEATURE_NAMES)}
    features[index["visible_tail_ratio"]] = 0.0
    features[index["max_area"]] = 0.12

    retreat = evaluate_inside_entry_confirmation(0.99, features)

    assert retreat.confirmed is False

    features[index["visible_tail_ratio"]] = 0.3
    persistent = evaluate_inside_entry_confirmation(0.51, features)

    assert persistent.confirmed is True
    assert persistent.model_with_persistent_presence is True

    features[index["visible_tail_ratio"]] = 0.9
    features[index["floor_last_committed"]] = 1.0
    features[index["floor_tail_commit_ratio"]] = 1.0
    features[index["floor_last_commit_margin"]] = 0.2
    geometry = evaluate_inside_entry_confirmation(0.1, features)

    assert geometry.confirmed is True
    assert geometry.stable_geometry_commit is True


def test_inside_confirmation_rejects_person_that_never_reaches_near_camera_size() -> None:
    features = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    index = {name: position for position, name in enumerate(FEATURE_NAMES)}
    features[index["visible_tail_ratio"]] = 1.0
    features[index["max_area"]] = 0.04
    features[index["floor_last_committed"]] = 1.0
    features[index["floor_tail_commit_ratio"]] = 1.0
    features[index["floor_last_commit_margin"]] = 0.2

    result = evaluate_inside_entry_confirmation(0.99, features, min_peak_area_fraction=0.08)

    assert result.confirmed is False
    assert result.size_committed is False
    assert result.peak_area == pytest.approx(0.04)


def test_hybrid_entry_policy_rejects_track_that_disappears_in_tail() -> None:
    features = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    index = {name: position for position, name in enumerate(FEATURE_NAMES)}
    features[index["visible_ratio"]] = 0.88
    features[index["visible_tail_ratio"]] = 0.098
    features[index["max_area"]] = 0.87
    features[index["floor_max_commit_margin"]] = 1.12

    prediction = hybrid_policy_predictions(
        features,
        [0.85],
        entry_threshold=0.5,
        min_visible_ratio=0.1,
        entry_min_visible_tail_ratio=0.2,
        entry_min_peak_area=0.04,
        entry_min_floor_commit_margin=-1.2,
    )

    assert prediction.tolist() == [-1]
