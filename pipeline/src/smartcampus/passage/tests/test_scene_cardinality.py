from __future__ import annotations

from pathlib import Path

import pytest
import torch

from smartcampus.passage.scene_cardinality import (
    ACTIVITY_PAD_TICKS,
    CHECKPOINT_VERSION,
    CONFIDENCE_THRESHOLD,
    COUNT_CLASSES,
    FRAME_META_DIM,
    FUSION,
    HYBRID_CHECKPOINT_VERSION,
    HYBRID_RESCUE_POLICY,
    MAX_PEOPLE,
    PERSON_DIM,
    RESCUE_POLICY,
    SAMPLE_HZ,
    TOTAL_CHECKPOINT_VERSION,
    TOTAL_RESCUE_POLICY,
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
    temporal_normalization: str = "groupnorm1",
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
    model = SceneTotalCardinalityModel()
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
    directional = SceneCardinalityModel()
    total = SceneTotalCardinalityModel()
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
                "count_classes": COUNT_CLASSES,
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
    assert metadata["architecture"]["temporal_normalization"] == "groupnorm1"
    assert len(sha256) == 64


def test_scene_cardinality_checkpoint_rejects_normalization_skew(tmp_path: Path) -> None:
    path = _cardinality_checkpoint(
        tmp_path / "cardinality.pt",
        temporal_normalization="per_timestep_layernorm",
    )

    with pytest.raises(ValueError, match="temporal_normalization"):
        load_scene_cardinality_checkpoint(path)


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
