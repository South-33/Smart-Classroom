from __future__ import annotations

import copy

import numpy as np
import torch

from pipeline.validation.experiments.passage_research.synthetic_scene_event_model import FeatureConfig
from pipeline.validation.experiments.passage_research.synthetic_tracklet_relation_toggle_model import (
    GLOBAL_FEATURE_DIM,
    PAIR_FEATURE_DIM,
    RelationSceneToggleGRU,
    build_relation_sequence,
)


def _observation(
    role: str,
    track_id: int,
    frame_index: int,
    *,
    cx: float,
    cy: float,
) -> dict:
    width, height = 1000, 500
    box_width, box_height = 100, 160
    center_x, center_y = cx * width, cy * height
    return {
        "slot_id": "A" if role == "inside" else "B",
        "camera_role": role,
        "local_track_id": track_id,
        "timestamp_ms": frame_index * 100.0,
        "frame_index": frame_index,
        "bbox": [
            int(center_x - box_width / 2),
            int(center_y - box_height / 2),
            int(center_x + box_width / 2),
            int(center_y + box_height / 2),
        ],
        "frame_size": [width, height],
        "detection_confidence": 0.9,
        "association": {
            "stage": "high",
            "cost": 0.1,
            "margin": 0.3,
            "reciprocal": True,
        },
    }


def _runtime(sample_id: str, observations: list[dict]) -> dict:
    frame_count = 12
    return {
        "schema_version": 3,
        "sample_id": sample_id,
        "runtime": {
            "fps": 10.0,
            "frame_count": frame_count,
            "camera_source_timestamps_ms": {
                "inside": [float(index * 100.0) for index in range(frame_count)],
                "outside": [float(index * 100.0 + 3.0) for index in range(frame_count)],
            },
            "observations": observations,
        },
    }


def _primary_runtime() -> dict:
    return _runtime(
        "primary",
        [
            _observation("outside", 20, 0, cx=0.80, cy=0.55),
            _observation("outside", 20, 2, cx=0.72, cy=0.54),
            _observation("outside", 20, 4, cx=0.64, cy=0.53),
            _observation("inside", 10, 6, cx=0.42, cy=0.50),
            _observation("inside", 10, 8, cx=0.35, cy=0.49),
            _observation("inside", 10, 10, cx=0.28, cy=0.48),
        ],
    )


def _donor_runtime() -> dict:
    return _runtime(
        "donor",
        [
            _observation("outside", 99, 6, cx=0.20, cy=0.30),
            _observation("outside", 99, 8, cx=0.25, cy=0.32),
            _observation("outside", 99, 10, cx=0.30, cy=0.34),
        ],
    )


def _config() -> FeatureConfig:
    return FeatureConfig(sample_hz=5.0, history_ms=1000.0, decision_delay_ms=0.0)


def test_relation_sequence_is_runtime_only_and_observation_order_invariant() -> None:
    runtime = _primary_runtime()
    shuffled = copy.deepcopy(runtime)
    shuffled["runtime"]["observations"] = list(reversed(shuffled["runtime"]["observations"]))

    first = build_relation_sequence(runtime, config=_config())
    second = build_relation_sequence(shuffled, config=_config())

    assert first.scene_features.shape[1] == _config().feature_count
    assert first.pair_features.shape[2] == PAIR_FEATURE_DIM
    assert first.global_features.shape[1] == GLOBAL_FEATURE_DIM
    assert first.pair_mask.any()
    np.testing.assert_allclose(first.scene_features, second.scene_features)
    np.testing.assert_allclose(first.pair_features, second.pair_features)
    np.testing.assert_array_equal(first.pair_mask, second.pair_mask)
    np.testing.assert_allclose(first.global_features, second.global_features)


def test_unrelated_outside_donor_preserves_primary_inside_scene_and_changes_relations() -> None:
    normal = build_relation_sequence(_primary_runtime(), config=_config())
    mismatch = build_relation_sequence(
        _primary_runtime(),
        config=_config(),
        outside_record=_donor_runtime(),
    )

    half = normal.scene_features.shape[1] // 2
    np.testing.assert_allclose(normal.scene_features[:, :half], mismatch.scene_features[:, :half])
    assert not np.allclose(normal.scene_features[:, half:], mismatch.scene_features[:, half:])
    assert not np.array_equal(normal.pair_mask, mismatch.pair_mask) or not np.allclose(
        normal.pair_features,
        mismatch.pair_features,
    )


def test_relation_pooling_is_permutation_invariant() -> None:
    torch.manual_seed(17)
    model = RelationSceneToggleGRU(scene_dim=264)
    model.eval()
    scene = torch.randn(1, 4, 264)
    pairs = torch.randn(1, 4, 3, PAIR_FEATURE_DIM)
    mask = torch.ones(1, 4, 3, dtype=torch.bool)
    globals_ = torch.randn(1, 4, GLOBAL_FEATURE_DIM)
    permutation = torch.tensor([2, 0, 1])

    with torch.no_grad():
        first = model(scene, pairs, mask, globals_)
        second = model(scene, pairs[:, :, permutation], mask[:, :, permutation], globals_)

    torch.testing.assert_close(first, second)


def test_relation_model_handles_ticks_without_cross_camera_pairs() -> None:
    torch.manual_seed(23)
    model = RelationSceneToggleGRU(scene_dim=264)
    scene = torch.zeros(2, 5, 264)
    pairs = torch.zeros(2, 5, 1, PAIR_FEATURE_DIM)
    mask = torch.zeros(2, 5, 1, dtype=torch.bool)
    globals_ = torch.zeros(2, 5, GLOBAL_FEATURE_DIM)

    logits = model(scene, pairs, mask, globals_)

    assert logits.shape == (2, 5, 5)
    assert torch.isfinite(logits).all()
