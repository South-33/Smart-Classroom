from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline.production.recognition.shadow_encounters import shadow_encounter_diagnostics
from pipeline.production.recognition.shadow_gallery import ShadowFaceGalleryStore
from pipeline.production.recognition.shadow_review import shadow_review_links


def _record(
    store: ShadowFaceGalleryStore,
    *,
    epoch: int,
    frame: int,
    timestamp_ms: float,
    vector: list[float],
    ambiguous: bool = False,
) -> None:
    assert store.record(
        run_id="private-run",
        slot_id="A",
        camera_role="inside",
        track_id=79,
        track_epoch_frame_index=epoch,
        frame_index=frame,
        timestamp_ms=timestamp_ms,
        embedding=np.asarray(vector, dtype=np.float32),
        embedding_norm=20.0,
        pad_status="live",
        pad_live_score=0.99,
        pad_spoof_score=0.01,
        decision_status="unknown",
        decision_label="private-name",
        best_label="private-nearest-name",
        best_score=0.2,
        second_label="private-runner-up",
        second_score=0.1,
        margin=0.1,
        face_bbox=(10, 20, 90, 120),
        track_bbox=(0, 0, 120, 300),
        pose_direction="FRONT",
        quality_metrics={"laplacian_var": 80.0},
        association_ambiguous=ambiguous,
    )


def test_shadow_encounters_split_reused_track_epochs_and_hide_identity_data(tmp_path: Path) -> None:
    path = tmp_path / "shadow.sqlite3"
    store = ShadowFaceGalleryStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.25,
        max_observations=100,
        require_live_pad=True,
    )
    for index, vector in enumerate(([1, 0, 0], [0.99, 0.05, 0], [0.98, 0.1, 0])):
        _record(store, epoch=100, frame=110 + index, timestamp_ms=1_000 + index * 300, vector=list(vector))
    for index, vector in enumerate(([0, 1, 0], [0.05, 0.99, 0], [0.1, 0.98, 0])):
        _record(store, epoch=200, frame=210 + index, timestamp_ms=3_000 + index * 300, vector=list(vector))
    store.flush()

    report = shadow_encounter_diagnostics(path)
    encoded = json.dumps(report)
    assert report["observations"] == 6
    assert report["encounters"] == 2
    assert report["track_epoch_aware"] is True
    assert report["structurally_reviewable_encounters"] == 2
    assert {row["track_epoch_frame_index"] for row in report["items"]} == {100, 200}
    assert all(row["internal_pairwise_similarity"]["median"] > 0.99 for row in report["items"])
    assert "private-name" not in encoded
    assert "private-nearest-name" not in encoded
    assert "private-runner-up" not in encoded
    assert '"embedding"' not in encoded.casefold()


def test_shadow_encounter_ambiguity_blocks_structural_reviewability(tmp_path: Path) -> None:
    path = tmp_path / "shadow.sqlite3"
    store = ShadowFaceGalleryStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.25,
        max_observations=100,
        require_live_pad=True,
    )
    _record(store, epoch=300, frame=310, timestamp_ms=1_000, vector=[1, 0], ambiguous=False)
    _record(store, epoch=300, frame=311, timestamp_ms=1_300, vector=[1, 0.01], ambiguous=True)
    _record(store, epoch=300, frame=312, timestamp_ms=1_600, vector=[1, 0.02], ambiguous=False)
    store.flush()

    report = shadow_encounter_diagnostics(path)
    assert report["ambiguous_encounters"] == 1
    assert report["structurally_reviewable_encounters"] == 0
    assert report["items"][0]["review_blockers"] == ["association_ambiguous"]


def test_shadow_encounter_requires_multiple_observations_before_review(tmp_path: Path) -> None:
    path = tmp_path / "shadow.sqlite3"
    store = ShadowFaceGalleryStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.25,
        max_observations=100,
        require_live_pad=True,
    )
    _record(store, epoch=400, frame=410, timestamp_ms=1_000, vector=[1, 0])
    store.flush()
    report = shadow_encounter_diagnostics(path, min_observations_for_review=3)
    assert report["singleton_encounters"] == 1
    assert report["structurally_reviewable_encounters"] == 0
    assert report["items"][0]["review_blockers"] == ["too_few_observations"]


def test_shadow_review_and_encounter_diagnostics_share_encounter_id(tmp_path: Path) -> None:
    path = tmp_path / "shadow.sqlite3"
    store = ShadowFaceGalleryStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.25,
        max_observations=100,
        require_live_pad=True,
    )
    _record(store, epoch=500, frame=510, timestamp_ms=1_000, vector=[1, 0])
    store.flush()

    diagnostics = shadow_encounter_diagnostics(path, min_observations_for_review=1)
    review = shadow_review_links(path, tmp_path / "recordings")
    assert diagnostics["items"][0]["encounter_id"] == review["items"][0]["encounter_id"]


def test_shadow_encounter_reports_full_bimodal_consistency_not_just_majority_cluster(tmp_path: Path) -> None:
    path = tmp_path / "shadow.sqlite3"
    store = ShadowFaceGalleryStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.25,
        max_observations=100,
        require_live_pad=True,
    )
    majority = ([1, 0.02, 0], [1, -0.03, 0], [0.99, 0.05, 0], [0.99, -0.04, 0], [1, 0.07, 0])
    minority = ([0, 1, 0.02], [0, 1, -0.03], [0, 0.99, 0.05])
    for index, vector in enumerate((*majority, *minority)):
        _record(
            store,
            epoch=500,
            frame=510 + index,
            timestamp_ms=1_000 + index * 300,
            vector=list(vector),
        )
    store.flush()

    report = shadow_encounter_diagnostics(path)
    consistency = report["items"][0]["internal_pairwise_similarity"]
    assert consistency is not None
    # The full encounter exposes the mixed-person geometry even though a
    # majority-only anchor selector could choose three mutually consistent rows.
    assert consistency["median"] < 0.2
    assert consistency["max"] > 0.99
