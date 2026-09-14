from __future__ import annotations

import numpy as np

from pipeline.validation.experiments.passage_research.synthetic_appearance_sidecar import (
    AppearanceSidecar,
)
from pipeline.validation.experiments.passage_research.synthetic_appearance_witness import (
    AppearanceWitnessConfig,
    WITNESS_FEATURE_NAMES,
)
from pipeline.validation.experiments.passage_research.synthetic_appearance_witness_toggle_model import (
    AppearanceWitnessDataset,
    _collate_rows,
    train_model,
)
from pipeline.validation.experiments.passage_research.synthetic_scene_event_model import (
    CacheData,
    FeatureConfig,
)


def _runtime_world(sample_id: str, *, outside_x: int) -> dict:
    observations = [
        {
            "slot_id": "A",
            "camera_role": "inside",
            "local_track_id": 1,
            "timestamp_ms": 0.0,
            "frame_index": 0,
            "bbox": [10, 10, 40, 90],
            "frame_size": [100, 100],
            "detection_confidence": 0.9,
            "association": {"cost": 0.1, "margin": 0.2, "reciprocal": True},
        },
        {
            "slot_id": "B",
            "camera_role": "outside",
            "local_track_id": 2,
            "timestamp_ms": 0.0,
            "frame_index": 0,
            "bbox": [outside_x, 10, outside_x + 30, 90],
            "frame_size": [100, 100],
            "detection_confidence": 0.9,
            "association": {"cost": 0.1, "margin": 0.2, "reciprocal": True},
        },
    ]
    return {
        "sample_id": sample_id,
        "runtime": {
            "fps": 10.0,
            "frame_count": 4,
            "camera_source_timestamps_ms": {
                "inside": [0.0, 100.0, 200.0, 300.0],
                "outside": [0.0, 100.0, 200.0, 300.0],
            },
            "observations": observations,
        },
    }


def _cache() -> CacheData:
    runtime_records = [
        _runtime_world("world-a", outside_x=10),
        _runtime_world("world-b", outside_x=60),
    ]
    label_records = [
        {"sample_id": "world-a", "diagnostics": {"family": "unit"}, "labels": {"events": []}},
        {"sample_id": "world-b", "diagnostics": {"family": "unit"}, "labels": {"events": []}},
    ]
    return CacheData(
        manifest={
            "schema_version": 3,
            "split": "unit",
            "cache_order": {"name": "sample_id_sha256_v1"},
            "runtime_boundary": {"camera_source_timestamps_per_frame": True},
            "files": {
                "runtime": {"content_sha256": "runtime"},
                "labels": {"content_sha256": "labels"},
            },
        },
        runtime_records=runtime_records,
        label_records=label_records,
    )


def _sidecar() -> AppearanceSidecar:
    # world-a is a perfect cross-camera appearance match. world-b's outside
    # vector is orthogonal, so world-a's mismatch witness must lose that match.
    return AppearanceSidecar(
        sample_ids=("world-a", "world-b"),
        offsets=np.asarray([0, 2, 4], dtype=np.int64),
        slot_codes=np.asarray([0, 1, 0, 1], dtype=np.uint8),
        local_track_ids=np.asarray([1, 2, 1, 2], dtype=np.int32),
        frame_indices=np.asarray([0, 0, 0, 0], dtype=np.int32),
        timestamps_ms=np.asarray([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        embeddings=np.asarray(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        ),
        manifest={
            "source_cache": {},
            "measured_appearance_bank": {},
            "scheduler": {},
            "runtime_boundary": {},
            "files": {},
        },
    )


def test_dataset_swaps_both_outside_scene_and_appearance_witness() -> None:
    scene_config = FeatureConfig(sample_hz=10.0)
    dataset = AppearanceWitnessDataset(
        _cache(),
        _sidecar(),
        scene_config=scene_config,
        witness_config=AppearanceWitnessConfig(),
    )
    row = dataset[0]
    best_index = scene_config.feature_count + WITNESS_FEATURE_NAMES.index(
        "best_cross_gallery_cosine"
    )
    assert row.normal[0, best_index] == 1.0
    assert row.mismatch[0, best_index] == 0.0
    # Camera A scene half remains primary, while Camera B's half comes from the donor.
    half = scene_config.feature_count // 2
    np.testing.assert_allclose(row.normal[:, :half], row.mismatch[:, :half])
    assert not np.allclose(row.normal[:, half : scene_config.feature_count], row.mismatch[:, half : scene_config.feature_count])


def test_collate_and_one_epoch_training_keep_expected_input_contract() -> None:
    cache = _cache()
    sidecar = _sidecar()
    scene_config = FeatureConfig(sample_hz=10.0)
    witness_config = AppearanceWitnessConfig()
    dataset = AppearanceWitnessDataset(
        cache,
        sidecar,
        scene_config=scene_config,
        witness_config=witness_config,
    )
    batch = _collate_rows([dataset[0], dataset[1]])
    assert batch["normal"].shape[-1] == scene_config.feature_count + len(WITNESS_FEATURE_NAMES)
    assert batch["mismatch"].shape == batch["normal"].shape
    model, stats = train_model(
        cache,
        sidecar,
        scene_config=scene_config,
        witness_config=witness_config,
        epochs=1,
        batch_size=2,
        learning_rate=1e-3,
        seed=7,
        hidden_size=8,
    )
    assert model.gru.input_size == scene_config.feature_count + len(WITNESS_FEATURE_NAMES)
    assert stats["dataset"]["worlds"] == 2
    assert stats["loss"] == "half_full_state_cross_entropy_plus_half_unrelated_camera_initial_cross_entropy"
