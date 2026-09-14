from __future__ import annotations

import copy

import numpy as np
import torch

from pipeline.validation.experiments.passage_research.synthetic_scene_event_model import (
    CLASS_TO_INDEX,
    FeatureConfig,
    SceneEventTCN,
    _match_world_events,
    build_dense_targets,
    build_scene_features,
    runtime_camera_source_pair_complete,
    scene_timestamps,
)


def _runtime_record() -> dict:
    return {
        "sample_id": "world-1",
        "runtime": {
            "fps": 30.0,
            "frame_count": 7,
            "observations": [
                {
                    "slot_id": "camera_a",
                    "camera_role": "inside",
                    "local_track_id": 41,
                    "timestamp_ms": frame * 1000.0 / 30.0,
                    "frame_index": frame,
                    "bbox": [100 + frame * 2, 100, 200 + frame * 2, 300],
                    "frame_size": [640, 480],
                    "detection_confidence": 0.8,
                    "association": {
                        "stage": "first",
                        "cost": 0.1,
                        "margin": 0.2,
                        "reciprocal": True,
                    },
                }
                for frame in range(7)
            ],
        },
    }


def test_scene_features_use_runtime_only_and_not_numeric_track_identity() -> None:
    config = FeatureConfig(sample_hz=15.0)
    record = _runtime_record()
    first, first_times = build_scene_features(record, config=config)
    changed = copy.deepcopy(record)
    for observation in changed["runtime"]["observations"]:
        observation["local_track_id"] += 9000
    second, second_times = build_scene_features(changed, config=config)
    np.testing.assert_allclose(first, second)
    np.testing.assert_allclose(first_times, second_times)
    assert first.shape[1] == config.feature_count


def test_scene_timestamps_matches_feature_builder_clock() -> None:
    config = FeatureConfig(sample_hz=15.0)
    record = _runtime_record()

    _features, feature_times = build_scene_features(record, config=config)

    np.testing.assert_array_equal(scene_timestamps(record, config=config), feature_times)


def test_camera_source_pair_contract_distinguishes_healthy_empty_from_missing() -> None:
    frame_count = 7
    nominal = [frame * 1000.0 / 30.0 for frame in range(frame_count)]
    record = {
        "sample_id": "healthy-empty",
        "runtime": {
            "fps": 30.0,
            "frame_count": frame_count,
            "camera_source_timestamps_ms": {"inside": nominal, "outside": nominal},
            "observations": [],
        },
    }
    assert runtime_camera_source_pair_complete(record) is True
    missing = copy.deepcopy(record)
    missing["runtime"]["camera_source_timestamps_ms"]["outside"] = []
    assert runtime_camera_source_pair_complete(missing) is False


def test_dense_targets_keep_close_events_distinct() -> None:
    config = FeatureConfig(sample_hz=15.0, decision_delay_ms=1000.0)
    timestamps = np.arange(0.0, 3000.0, 1000.0 / 15.0, dtype=np.float32)
    labels = {
        "sample_id": "close-world",
        "labels": {
            "events": [
                {"actor_id": "a", "occurrence": 0, "direction": "entry", "timestamp_ms": 1000.0},
                {"actor_id": "b", "occurrence": 0, "direction": "entry", "timestamp_ms": 1084.0},
            ]
        },
    }
    targets, event_steps = build_dense_targets(timestamps, labels, config=config)
    assert event_steps[0] != event_steps[1]
    assert targets[event_steps[0]] == CLASS_TO_INDEX["entry"]
    assert targets[event_steps[1]] == CLASS_TO_INDEX["entry"]


def test_scene_tcn_is_causal() -> None:
    torch.manual_seed(7)
    model = SceneEventTCN(input_size=12, hidden_size=8).eval()
    prefix = torch.randn(1, 20, 12)
    first = torch.cat([prefix, torch.zeros(1, 10, 12)], dim=1)
    second = torch.cat([prefix, torch.randn(1, 10, 12) * 100.0], dim=1)
    with torch.no_grad():
        first_logits = model(first)
        second_logits = model(second)
    torch.testing.assert_close(first_logits[:, :20], second_logits[:, :20])


def test_scene_event_scorer_exposes_every_unsafe_pulse() -> None:
    truth = [
        {"actor_id": "a", "occurrence": 0, "direction": "entry", "timestamp_ms": 1000.0},
        {"actor_id": "b", "occurrence": 0, "direction": "exit", "timestamp_ms": 2000.0},
    ]
    predictions = [
        {"direction": "entry", "timestamp_ms": 1000.0},
        {"direction": "entry", "timestamp_ms": 1010.0},
        {"direction": "entry", "timestamp_ms": 2000.0},
        {"direction": "exit", "timestamp_ms": 4000.0},
    ]
    score = _match_world_events(truth, predictions, tolerance_ms=250.0)
    assert score == {
        "correct": 1,
        "missed": 1,
        "predicted": 4,
        "wrong_direction": 1,
        "duplicate": 1,
        "invented": 1,
    }
