from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import numpy as np

from pipeline.production.recognition.provisional_gallery import GalleryPolicy
from pipeline.production.recognition.shadow_gallery import ShadowFaceGalleryStore
from pipeline.production.recognition.shadow_profiles import (
    build_shadow_encounters,
    shadow_profile_report,
)


def _record(
    store: ShadowFaceGalleryStore,
    *,
    observation_index: int,
    epoch: int | None,
    vector: list[float],
    decision_status: str = "unknown",
    best_score: float | None = 0.1,
    ambiguous: bool = False,
    pad_status: str = "live",
) -> None:
    assert store.record(
        run_id="run",
        slot_id="A",
        camera_role="inside",
        track_id=epoch or 99,
        track_epoch_frame_index=epoch,
        frame_index=100 + observation_index,
        timestamp_ms=1_000.0 + observation_index * 500.0,
        embedding=np.asarray(vector, dtype=np.float32),
        embedding_norm=20.0,
        pad_status=pad_status,
        pad_live_score=0.99,
        pad_spoof_score=0.01,
        decision_status=decision_status,
        decision_label="private-decision-name",
        best_label="private-candidate-name",
        best_score=best_score,
        second_label="private-runner-up",
        second_score=0.02,
        margin=None if best_score is None else best_score - 0.02,
        face_bbox=(10, 20, 110, 140),
        track_bbox=(0, 0, 140, 300),
        pose_direction=("FRONT", "LEFT", "RIGHT")[observation_index % 3],
        quality_metrics={"laplacian_var": 60.0 + observation_index},
        association_ambiguous=ambiguous,
    )


def test_shadow_profile_report_builds_epoch_scoped_review_suggestions_without_private_data(
    tmp_path: Path,
) -> None:
    path = tmp_path / "shadow.sqlite3"
    store = ShadowFaceGalleryStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.0,
        max_observations=100,
        require_live_pad=False,
    )
    index = 0
    groups = {
        10: [[1, 0, 0], [0.99, 0.08, 0], [0.99, -0.08, 0]],
        20: [[0.99, 0.02, 0], [0.98, 0.10, 0], [0.99, -0.06, 0]],
        30: [[0, 1, 0], [0.08, 0.99, 0], [-0.08, 0.99, 0]],
    }
    for epoch, vectors in groups.items():
        for vector in vectors:
            _record(
                store,
                observation_index=index,
                epoch=epoch,
                vector=vector,
            )
            index += 1
    # These rows must never become profile evidence.
    _record(store, observation_index=index, epoch=None, vector=[1, 0, 0])
    index += 1
    _record(
        store,
        observation_index=index,
        epoch=40,
        vector=[1, 0, 0],
        ambiguous=True,
    )
    index += 1
    _record(
        store,
        observation_index=index,
        epoch=50,
        vector=[1, 0, 0],
        decision_status="hold",
    )
    store.flush()

    policy = GalleryPolicy(
        enrolled_hold_threshold=0.42,
        minimum_sample_median_similarity=0.4,
        trusted_anchor_budget=3,
        minimum_sample_gap_ms=0,
        duplicate_similarity=0.99999,
    )
    report = shadow_profile_report(path, policy=policy)
    encoded = json.dumps(report)
    assert report["diagnostics"]["encounters"] == 3
    assert report["diagnostics"]["full_anchor_encounters"] == 3
    assert report["diagnostics"]["internally_consistent_encounters"] == 3
    assert report["diagnostics"]["skipped"]["legacy_without_epoch"] == 1
    assert report["diagnostics"]["skipped"]["association_ambiguous"] == 1
    assert report["diagnostics"]["skipped"]["official_identity_not_clear"] == 1
    assert report["suggestions"][0]["score"] > 0.98
    assert report["suggestions"][0]["runner_up_margin"] is not None
    assert report["suggestions"][0]["runner_up_margin"] > 0.5
    assert report["safety"]["internal_consistency_gate_enabled"] is True
    assert report["safety"]["automatic_linking"] is False
    assert report["safety"]["legacy_track_rows_used"] is False
    assert "private-decision-name" not in encoded
    assert "private-candidate-name" not in encoded
    assert "private-runner-up" not in encoded
    assert '"embedding":' not in encoded.casefold()


def test_shadow_profile_builder_rejects_non_current_schema(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as database:
        database.execute(
            "CREATE TABLE observations (observation_id TEXT PRIMARY KEY, run_id TEXT)"
        )
        database.commit()
    policy = GalleryPolicy(enrolled_hold_threshold=0.42)
    try:
        build_shadow_encounters(path, policy=policy)
    except ValueError as exc:
        assert "epoch-aware/current enough" in str(exc)
    else:
        raise AssertionError("old shadow schema must not build provisional profiles")


def test_shadow_profile_report_disables_suggestions_without_explicit_consistency_floor(
    tmp_path: Path,
) -> None:
    path = tmp_path / "shadow.sqlite3"
    store = ShadowFaceGalleryStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.0,
        max_observations=100,
        require_live_pad=False,
    )
    index = 0
    for epoch, vectors in {
        10: [[1, 0], [0.99, 0.08], [0.99, -0.08]],
        20: [[0.99, 0.02], [0.98, 0.10], [0.99, -0.06]],
    }.items():
        for vector in vectors:
            _record(store, observation_index=index, epoch=epoch, vector=vector)
            index += 1
    store.flush()
    report = shadow_profile_report(
        path,
        policy=GalleryPolicy(
            enrolled_hold_threshold=0.42,
            minimum_sample_gap_ms=0,
            duplicate_similarity=0.99999,
        ),
    )
    assert report["suggestions"] == []
    assert report["diagnostics"]["internally_consistent_encounters"] is None
    assert report["safety"]["internal_consistency_gate_enabled"] is False


def test_shadow_profile_report_blocks_clean_majority_from_mixed_encounter(
    tmp_path: Path,
) -> None:
    path = tmp_path / "shadow.sqlite3"
    store = ShadowFaceGalleryStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.0,
        max_observations=100,
        require_live_pad=False,
    )
    index = 0
    clean = [[1, 0, 0], [0.99, 0.05, 0], [0.99, -0.05, 0]]
    mixed = [
        [1, 0.02, 0], [1, -0.03, 0], [0.99, 0.05, 0],
        [0.99, -0.04, 0], [1, 0.07, 0],
        [0, 1, 0.02], [0, 1, -0.03], [0, 0.99, 0.05],
    ]
    for vector in clean:
        _record(store, observation_index=index, epoch=10, vector=vector)
        index += 1
    for vector in mixed:
        _record(store, observation_index=index, epoch=20, vector=vector)
        index += 1
    store.flush()
    report = shadow_profile_report(
        path,
        policy=GalleryPolicy(
            enrolled_hold_threshold=0.42,
            minimum_sample_median_similarity=0.4,
            max_samples_per_encounter=8,
            trusted_anchor_budget=3,
            minimum_sample_gap_ms=0,
            duplicate_similarity=0.999999,
        ),
    )
    assert report["suggestions"] == []
    mixed_row = next(row for row in report["encounters"] if row["sample_count"] == 8)
    assert mixed_row["trusted_pairwise_min"] > 0.99
    assert mixed_row["minimum_sample_median_similarity"] < 0.1
