from __future__ import annotations

from pathlib import Path

import pytest
import torch

from smartcampus.passage.scene_cardinality import (
    ACTIVITY_PAD_TICKS,
    CHECKPOINT_VERSION,
    CONFIDENCE_THRESHOLD,
    COUNT_CLASSES,
    COUNT_SEMANTICS,
    FRAME_META_DIM,
    FUSION,
    HYBRID_CHECKPOINT_VERSION,
    HYBRID_RESCUE_POLICY,
    LEGACY_COUNT_CLASSES,
    LEGACY_CHECKPOINT_VERSION,
    LEGACY_TEMPORAL_NORMALIZATION,
    MAX_PEOPLE,
    PERSON_DIM,
    RESCUE_POLICY,
    SAMPLE_HZ,
    TEMPORAL_NORMALIZATION,
    TOTAL_CHECKPOINT_VERSION,
    TOTAL_RESCUE_POLICY,
    V2_CHECKPOINT_VERSION,
    V2_COUNT_SEMANTICS,
    CausalConvBlock,
    SceneCardinalityModel,
    SceneCardinalityResult,
    SceneCardinalityRuntime,
    SceneTotalCardinalityModel,
    load_scene_cardinality_checkpoint,
    load_scene_hybrid_cardinality_checkpoint,
    load_scene_total_cardinality_checkpoint,
)


def _cardinality_checkpoint(
    path: Path,
    *,
    temporal_normalization: str = TEMPORAL_NORMALIZATION,
) -> Path:
    model = SceneCardinalityModel()
    torch.save(
        {
            "checkpoint_version": CHECKPOINT_VERSION,
            "rescue_policy": RESCUE_POLICY,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "architecture": {
                "camera_local": True,
                "anonymous_probability_fusion": True,
                "person_dim": PERSON_DIM,
                "max_people": MAX_PEOPLE,
                "frame_meta_dim": FRAME_META_DIM,
                "count_classes": COUNT_CLASSES,
                "count_semantics": list(COUNT_SEMANTICS),
                "sample_hz": SAMPLE_HZ,
                "activity_pad_ticks": ACTIVITY_PAD_TICKS,
                "fusion": FUSION,
                "temporal_normalization": temporal_normalization,
            },
            "training": {"data_policy": "synthetic_only"},
            "state_dict": model.state_dict(),
        },
        path,
    )
    return path


def _total_cardinality_checkpoint(path: Path) -> Path:
    model = SceneTotalCardinalityModel(
        temporal_normalization=LEGACY_TEMPORAL_NORMALIZATION
    )
    torch.save(
        {
            "checkpoint_version": TOTAL_CHECKPOINT_VERSION,
            "rescue_policy": TOTAL_RESCUE_POLICY,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "architecture": {
                "camera_local": True,
                "anonymous_probability_fusion": True,
                "person_dim": PERSON_DIM,
                "max_people": MAX_PEOPLE,
                "frame_meta_dim": FRAME_META_DIM,
                "total_count_classes": [0, 1, 2],
                "sample_hz": SAMPLE_HZ,
                "activity_pad_ticks": ACTIVITY_PAD_TICKS,
                "fusion": FUSION,
                "temporal_normalization": "groupnorm1",
            },
            "training": {
                "data_policy": "synthetic_only",
                "window_policy": "production_lifecycle",
            },
            "state_dict": model.state_dict(),
        },
        path,
    )
    return path


def _hybrid_cardinality_checkpoint(path: Path) -> Path:
    directional = SceneCardinalityModel(
        temporal_normalization=LEGACY_TEMPORAL_NORMALIZATION,
        count_classes=LEGACY_COUNT_CLASSES,
    )
    total = SceneTotalCardinalityModel(
        temporal_normalization=LEGACY_TEMPORAL_NORMALIZATION
    )
    torch.save(
        {
            "checkpoint_version": HYBRID_CHECKPOINT_VERSION,
            "rescue_policy": HYBRID_RESCUE_POLICY,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "architecture": {
                "camera_local": True,
                "anonymous_probability_fusion": True,
                "person_dim": PERSON_DIM,
                "max_people": MAX_PEOPLE,
                "frame_meta_dim": FRAME_META_DIM,
                "count_classes": LEGACY_COUNT_CLASSES,
                "total_count_classes": [0, 1, 2],
                "sample_hz": SAMPLE_HZ,
                "activity_pad_ticks": ACTIVITY_PAD_TICKS,
                "fusion": FUSION,
                "directional_temporal_normalization": "groupnorm1",
                "total_temporal_normalization": "groupnorm1",
            },
            "training": {"data_policy": "synthetic_only"},
            "directional_state_dict": directional.state_dict(),
            "total_state_dict": total.state_dict(),
        },
        path,
    )
    return path


def test_scene_cardinality_checkpoint_binds_exact_temporal_architecture(tmp_path: Path) -> None:
    model, metadata, sha256 = load_scene_cardinality_checkpoint(
        _cardinality_checkpoint(tmp_path / "cardinality.pt")
    )

    assert isinstance(model, SceneCardinalityModel)
    assert all(
        isinstance(block, CausalConvBlock) and isinstance(block.norm, torch.nn.GroupNorm)
        for block in model.temporal
    )
    assert metadata["architecture"]["temporal_normalization"] == TEMPORAL_NORMALIZATION
    assert metadata["architecture"]["count_semantics"] == list(COUNT_SEMANTICS)
    runtime = SceneCardinalityRuntime(checkpoint_path=tmp_path / "cardinality.pt")
    assert runtime.directional_overflow_class == 3
    assert len(sha256) == 64


def test_scene_cardinality_checkpoint_rejects_normalization_skew(tmp_path: Path) -> None:
    path = _cardinality_checkpoint(
        tmp_path / "cardinality.pt",
        temporal_normalization="groupnorm1",
    )

    with pytest.raises(ValueError, match="temporal_normalization"):
        load_scene_cardinality_checkpoint(path)


def test_scene_cardinality_legacy_checkpoint_keeps_legacy_normalization(
    tmp_path: Path,
) -> None:
    model = SceneCardinalityModel(
        temporal_normalization=LEGACY_TEMPORAL_NORMALIZATION,
        count_classes=LEGACY_COUNT_CLASSES,
    )
    path = tmp_path / "legacy-cardinality.pt"
    torch.save(
        {
            "checkpoint_version": LEGACY_CHECKPOINT_VERSION,
            "rescue_policy": RESCUE_POLICY,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "architecture": {
                "camera_local": True,
                "anonymous_probability_fusion": True,
                "person_dim": PERSON_DIM,
                "max_people": MAX_PEOPLE,
                "frame_meta_dim": FRAME_META_DIM,
                "count_classes": LEGACY_COUNT_CLASSES,
                "sample_hz": SAMPLE_HZ,
                "activity_pad_ticks": ACTIVITY_PAD_TICKS,
                "fusion": FUSION,
                "temporal_normalization": LEGACY_TEMPORAL_NORMALIZATION,
            },
            "training": {"data_policy": "synthetic_only"},
            "state_dict": model.state_dict(),
        },
        path,
    )

    loaded, metadata, _sha256 = load_scene_cardinality_checkpoint(path)

    assert metadata["checkpoint_version"] == LEGACY_CHECKPOINT_VERSION
    assert all(
        block.temporal_normalization == LEGACY_TEMPORAL_NORMALIZATION
        for block in loaded.temporal
    )


def test_scene_cardinality_v2_checkpoint_keeps_two_plus_contract(tmp_path: Path) -> None:
    model = SceneCardinalityModel(
        temporal_normalization=TEMPORAL_NORMALIZATION,
        count_classes=LEGACY_COUNT_CLASSES,
    )
    path = tmp_path / "v2-cardinality.pt"
    torch.save(
        {
            "checkpoint_version": V2_CHECKPOINT_VERSION,
            "rescue_policy": RESCUE_POLICY,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "architecture": {
                "camera_local": True,
                "anonymous_probability_fusion": True,
                "person_dim": PERSON_DIM,
                "max_people": MAX_PEOPLE,
                "frame_meta_dim": FRAME_META_DIM,
                "count_classes": LEGACY_COUNT_CLASSES,
                "count_semantics": list(V2_COUNT_SEMANTICS),
                "sample_hz": SAMPLE_HZ,
                "activity_pad_ticks": ACTIVITY_PAD_TICKS,
                "fusion": FUSION,
                "temporal_normalization": TEMPORAL_NORMALIZATION,
            },
            "training": {"data_policy": "synthetic_only"},
            "state_dict": model.state_dict(),
        },
        path,
    )

    loaded, metadata, _sha256 = load_scene_cardinality_checkpoint(path)
    runtime = SceneCardinalityRuntime(checkpoint_path=path)

    assert loaded.count_classes == LEGACY_COUNT_CLASSES
    assert metadata["checkpoint_version"] == V2_CHECKPOINT_VERSION
    assert runtime.directional_overflow_class == 2


def test_scene_cardinality_logits_ignore_masked_trailing_padding() -> None:
    torch.manual_seed(42)
    model = SceneCardinalityModel().eval()
    people = torch.rand(1, 20, MAX_PEOPLE, PERSON_DIM)
    people_mask = torch.zeros(1, 20, MAX_PEOPLE, dtype=torch.bool)
    people_mask[:, :, 0] = True
    frame_meta = torch.rand(1, 20, FRAME_META_DIM)
    valid = torch.ones(1, 20, dtype=torch.bool)
    lengths = torch.tensor([20], dtype=torch.long)

    with torch.inference_mode():
        unpadded = model(people, people_mask, frame_meta, valid, lengths)
        padded = model(
            torch.cat((people, torch.zeros(1, 60, MAX_PEOPLE, PERSON_DIM)), dim=1),
            torch.cat(
                (people_mask, torch.zeros(1, 60, MAX_PEOPLE, dtype=torch.bool)), dim=1
            ),
            torch.cat((frame_meta, torch.zeros(1, 60, FRAME_META_DIM)), dim=1),
            torch.cat((valid, torch.zeros(1, 60, dtype=torch.bool)), dim=1),
            lengths,
        )

    assert torch.allclose(unpadded, padded, atol=1e-6, rtol=1e-6)


def test_scene_cardinality_result_exposes_total_count_agreement_score() -> None:
    result = SceneCardinalityResult(
        counts=(1, 1),
        confidence=(0.7, 0.8),
        camera_count=2,
        probabilities=((0.2, 0.7, 0.1), (0.1, 0.8, 0.1)),
    )

    assert result.total_score(2) == pytest.approx(0.59)
    assert result.total_score(-1) == 0.0
    assert result.total_score(5) == 0.0


def test_scene_total_cardinality_checkpoint_has_versioned_contract(tmp_path: Path) -> None:
    path = _total_cardinality_checkpoint(tmp_path / "total-cardinality.pt")
    model, metadata, sha256 = load_scene_total_cardinality_checkpoint(path)
    runtime = SceneCardinalityRuntime(checkpoint_path=path)

    assert isinstance(model, SceneTotalCardinalityModel)
    assert metadata["checkpoint_version"] == TOTAL_CHECKPOINT_VERSION
    assert metadata["training"]["window_policy"] == "production_lifecycle"
    assert runtime.mode == "total"
    assert len(sha256) == 64


def test_scene_hybrid_cardinality_checkpoint_binds_both_heads(tmp_path: Path) -> None:
    path = _hybrid_cardinality_checkpoint(tmp_path / "hybrid-cardinality.pt")
    directional, total, metadata, sha256 = load_scene_hybrid_cardinality_checkpoint(path)
    runtime = SceneCardinalityRuntime(checkpoint_path=path)

    assert isinstance(directional, SceneCardinalityModel)
    assert isinstance(total, SceneTotalCardinalityModel)
    assert metadata["checkpoint_version"] == HYBRID_CHECKPOINT_VERSION
    assert runtime.mode == "hybrid"
    assert runtime.total_model is not None
    assert len(sha256) == 64
