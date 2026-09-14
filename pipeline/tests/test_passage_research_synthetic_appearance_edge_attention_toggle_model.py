from __future__ import annotations

import copy

import numpy as np
import torch

from pipeline.validation.experiments.passage_research.synthetic_appearance_edge_attention_toggle_model import (
    APPEARANCE_EDGE_FEATURE_NAMES,
    EDGE_FEATURE_DIM,
    GLOBAL_FEATURE_DIM,
    MOTION_PAIR_FEATURE_DIM,
    EdgeAttentionSceneToggleGRU,
    EdgeAttentionToggleDataset,
    _appearance_edge_features,
    _collate_rows,
    _initial_targets_like,
    train_model,
)
from pipeline.validation.experiments.passage_research.synthetic_appearance_sidecar import (
    AppearanceSidecar,
)
from pipeline.validation.experiments.passage_research.synthetic_appearance_witness import (
    AppearanceWitnessConfig,
    _GalleryState,
)
from pipeline.validation.experiments.passage_research.synthetic_scene_event_model import (
    CacheData,
    FeatureConfig,
)
from pipeline.validation.experiments.passage_research.synthetic_scene_toggle_event_model import (
    STATE_TO_INDEX,
)


def _gallery(vectors: np.ndarray, last_seen_ms: float) -> _GalleryState:
    values = np.asarray(vectors, dtype=np.float32)
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    return _GalleryState(exemplars=[row.copy() for row in values], last_seen_ms=last_seen_ms)


def test_edge_attention_is_invariant_to_pair_order() -> None:
    torch.manual_seed(7)
    model = EdgeAttentionSceneToggleGRU(scene_dim=8)
    model.eval()
    scene = torch.randn(1, 3, 8)
    edges = torch.randn(1, 3, 4, EDGE_FEATURE_DIM)
    mask = torch.tensor(
        [[[True, True, True, False], [True, True, False, False], [False, False, False, False]]]
    )
    globals_ = torch.randn(1, 3, GLOBAL_FEATURE_DIM)
    permutation = torch.tensor([2, 0, 3, 1])

    with torch.no_grad():
        original = model(scene, edges, mask, globals_)
        permuted = model(
            scene,
            edges[:, :, permutation],
            mask[:, :, permutation],
            globals_,
        )

    torch.testing.assert_close(original, permuted, rtol=1e-6, atol=1e-6)


def test_pair_appearance_features_are_orthogonal_rotation_invariant() -> None:
    config = AppearanceWitnessConfig()
    inside_vectors = np.asarray([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]], dtype=np.float32)
    outside_vectors = np.asarray([[0.95, 0.05, 0.0], [0.8, 0.2, 0.0]], dtype=np.float32)
    rotation = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    original = _appearance_edge_features(
        _gallery(inside_vectors, 900.0),
        _gallery(outside_vectors, 950.0),
        inside_tick_ms=1000.0,
        outside_tick_ms=1000.0,
        config=config,
    )
    rotated = _appearance_edge_features(
        _gallery(inside_vectors @ rotation, 900.0),
        _gallery(outside_vectors @ rotation, 950.0),
        inside_tick_ms=1000.0,
        outside_tick_ms=1000.0,
        config=config,
    )

    np.testing.assert_allclose(original, rotated, rtol=1e-6, atol=1e-6)
    assert original.shape == (len(APPEARANCE_EDGE_FEATURE_NAMES),)
    assert original[0] == 1.0


def test_missing_appearance_is_explicit_zero_not_an_edge_veto() -> None:
    features = _appearance_edge_features(
        None,
        _gallery(np.asarray([[1.0, 0.0]], dtype=np.float32), 1000.0),
        inside_tick_ms=1000.0,
        outside_tick_ms=1000.0,
        config=AppearanceWitnessConfig(),
    )

    np.testing.assert_array_equal(features, np.zeros_like(features))


def test_fail_closed_targets_preserve_padding() -> None:
    targets = torch.tensor(
        [[STATE_TO_INDEX["initial"], STATE_TO_INDEX["odd_entry"], -100]],
        dtype=torch.int64,
    )

    result = _initial_targets_like(targets)

    assert result.tolist() == [[STATE_TO_INDEX["initial"], STATE_TO_INDEX["initial"], -100]]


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


def test_dataset_swaps_outside_scene_motion_and_appearance_as_one_edge_set() -> None:
    config = FeatureConfig(sample_hz=10.0, history_ms=1000.0, decision_delay_ms=0.0)
    dataset = EdgeAttentionToggleDataset(
        _cache(),
        _sidecar(),
        config=config,
        appearance_config=AppearanceWitnessConfig(),
    )
    row = dataset[0]
    half = config.feature_count // 2
    availability_index = MOTION_PAIR_FEATURE_DIM
    cosine_index = availability_index + APPEARANCE_EDGE_FEATURE_NAMES.index("gallery_cosine")

    np.testing.assert_allclose(row.normal.scene_features[:, :half], row.mismatch.scene_features[:, :half])
    assert not np.allclose(row.normal.scene_features[:, half:], row.mismatch.scene_features[:, half:])
    assert row.normal.edge_mask.any()
    assert row.mismatch.edge_mask.any()
    assert row.normal.edge_features[0, 0, availability_index] == 1.0
    assert row.mismatch.edge_features[0, 0, availability_index] == 1.0
    assert row.normal.edge_features[0, 0, cosine_index] == 1.0
    assert row.mismatch.edge_features[0, 0, cosine_index] == 0.0
    assert not np.allclose(
        row.normal.edge_features[..., :MOTION_PAIR_FEATURE_DIM],
        row.mismatch.edge_features[..., :MOTION_PAIR_FEATURE_DIM],
    )


def test_collate_and_one_epoch_training_keep_edge_set_contract() -> None:
    cache = _cache()
    sidecar = _sidecar()
    config = FeatureConfig(sample_hz=10.0, history_ms=1000.0, decision_delay_ms=0.0)
    appearance_config = AppearanceWitnessConfig()
    dataset = EdgeAttentionToggleDataset(
        cache,
        sidecar,
        config=config,
        appearance_config=appearance_config,
    )
    batch = _collate_rows([dataset[0], dataset[1]])

    assert batch["normal_edges"].shape[-1] == EDGE_FEATURE_DIM
    assert batch["normal_globals"].shape[-1] == GLOBAL_FEATURE_DIM
    assert batch["normal_mask"].dtype == torch.bool
    model, stats = train_model(
        cache,
        sidecar,
        config=config,
        appearance_config=appearance_config,
        epochs=1,
        batch_size=2,
        learning_rate=1e-3,
        seed=7,
        hidden_size=8,
    )

    assert stats["dataset"]["worlds"] == 2
    assert stats["dataset"]["maximum_edges_per_tick"] == 1
    assert stats["parameter_count"] == sum(parameter.numel() for parameter in model.parameters())
    assert np.isfinite(stats["history"][0]["loss"])


def test_numeric_local_track_id_renaming_does_not_change_runtime_features() -> None:
    cache = _cache()
    sidecar = _sidecar()
    config = FeatureConfig(sample_hz=10.0, history_ms=1000.0, decision_delay_ms=0.0)
    appearance_config = AppearanceWitnessConfig()
    baseline = EdgeAttentionToggleDataset(
        cache,
        sidecar,
        config=config,
        appearance_config=appearance_config,
    )[0]

    renamed_cache = copy.deepcopy(cache)
    for runtime_record in renamed_cache.runtime_records:
        for row in runtime_record["runtime"]["observations"]:
            row["local_track_id"] = 101 if row["camera_role"] == "inside" else 202
    renamed_sidecar = AppearanceSidecar(
        sample_ids=sidecar.sample_ids,
        offsets=sidecar.offsets.copy(),
        slot_codes=sidecar.slot_codes.copy(),
        local_track_ids=np.asarray([101, 202, 101, 202], dtype=np.int32),
        frame_indices=sidecar.frame_indices.copy(),
        timestamps_ms=sidecar.timestamps_ms.copy(),
        embeddings=sidecar.embeddings.copy(),
        manifest=sidecar.manifest,
    )
    renamed = EdgeAttentionToggleDataset(
        renamed_cache,
        renamed_sidecar,
        config=config,
        appearance_config=appearance_config,
    )[0]

    np.testing.assert_allclose(baseline.normal.scene_features, renamed.normal.scene_features)
    np.testing.assert_allclose(baseline.normal.edge_features, renamed.normal.edge_features)
    np.testing.assert_array_equal(baseline.normal.edge_mask, renamed.normal.edge_mask)
    np.testing.assert_allclose(baseline.normal.global_features, renamed.normal.global_features)
