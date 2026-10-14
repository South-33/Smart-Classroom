from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from pipeline.production.recognition.shadow_gallery import ShadowFaceGalleryStore


def _record(
    store: ShadowFaceGalleryStore,
    *,
    timestamp_ms: float,
    track_id: int = 7,
    track_epoch_frame_index: int | None = 1,
    frame_index: int = 10,
    pad_status: str = "live",
    best_label: str | None = "candidate",
    decision_status: str = "unknown",
) -> bool:
    return store.record(
        run_id="run-a",
        slot_id="A",
        camera_role="inside",
        track_id=track_id,
        track_epoch_frame_index=track_epoch_frame_index,
        frame_index=frame_index,
        timestamp_ms=timestamp_ms,
        embedding=np.array([1.0, 2.0, 3.0], dtype=np.float32),
        embedding_norm=12.5,
        pad_status=pad_status,
        pad_live_score=0.99,
        pad_spoof_score=0.01,
        decision_status=decision_status,
        decision_label=None,
        best_label=best_label,
        best_score=0.31,
        second_label="other",
        second_score=0.11,
        margin=0.20,
        face_bbox=(10, 20, 80, 100),
        track_bbox=(0, 10, 120, 260),
        pose_direction="FRONT",
        quality_metrics={"laplacian_var": 81.5},
        association_ambiguous=False,
    )


def test_shadow_store_requires_live_pad_and_rate_limits_tracks(tmp_path: Path) -> None:
    store = ShadowFaceGalleryStore(
        tmp_path / "gallery.sqlite3",
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=1.5,
        max_observations=100,
        require_live_pad=True,
    )
    assert _record(store, timestamp_ms=1_000.0, pad_status="ambiguous") is False
    assert _record(store, timestamp_ms=2_000.0) is True
    assert _record(store, timestamp_ms=2_500.0, frame_index=11) is False
    # A changed recognition signature is evidence worth retaining immediately;
    # otherwise a confident tracker ID switch could be hidden by sampling.
    assert _record(
        store,
        timestamp_ms=2_600.0,
        frame_index=12,
        best_label="different-candidate",
    ) is True
    assert _record(store, timestamp_ms=2_500.0, track_id=8, frame_index=11) is True
    assert _record(store, timestamp_ms=4_200.0, frame_index=13, best_label="different-candidate") is True
    status = store.status()
    assert status["recorded"] == 4
    assert status["skipped_pad"] == 1
    assert status["skipped_rate"] == 1
    assert status["pending"] == 4


def test_shadow_store_persists_vectors_not_pixels_and_prunes_old_rows(tmp_path: Path) -> None:
    path = tmp_path / "gallery.sqlite3"
    store = ShadowFaceGalleryStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.25,
        max_observations=100,
        require_live_pad=False,
    )
    for index in range(105):
        assert _record(
            store,
            timestamp_ms=float(index * 1_000),
            track_id=index,
            frame_index=index,
            pad_status="untested",
        )
    # The pending queue is bounded to the same retention budget, so an
    # oversized pre-flush burst keeps the newest 100 rows rather than writing
    # 105 only to delete the oldest five immediately afterward.
    assert store.status()["pending"] == 100
    assert store.status()["dropped_pending"] == 5
    assert store.flush() == 100
    assert store.status()["persisted"] == 100

    with sqlite3.connect(path) as database:
        columns = [str(row[1]) for row in database.execute("PRAGMA table_info(observations)")]
        assert "embedding" in columns
        assert not any(word in name.casefold() for name in columns for word in ("crop", "image", "jpeg", "pixel"))
        row = database.execute(
            "SELECT frame_index, embedding, embedding_dim, quality_json, face_bbox_json "
            "FROM observations ORDER BY rowid ASC LIMIT 1"
        ).fetchone()
        assert row is not None
        # Five oldest rows were pruned.
        assert row[0] == 5
        assert len(row[1]) == 3 * 4
        assert row[2] == 3
        assert json.loads(row[3]) == {"laplacian_var": 81.5}
        assert json.loads(row[4]) == [10, 20, 80, 100]

    # Retention must remain exact under steady-state incremental flushes, not
    # only when one oversized initial batch is trimmed.
    for index in range(105, 110):
        assert _record(
            store,
            timestamp_ms=float(index * 1_000),
            track_id=index,
            frame_index=index,
            pad_status="untested",
        )
        assert store.flush() == 1
    assert store.status()["persisted"] == 100
    with sqlite3.connect(path) as database:
        count, oldest, newest = database.execute(
            "SELECT COUNT(*), MIN(frame_index), MAX(frame_index) FROM observations"
        ).fetchone()
    assert count == 100
    assert oldest == 10
    assert newest == 109


def test_shadow_store_pseudonymizes_recognition_names_at_rest(tmp_path: Path) -> None:
    path = tmp_path / "gallery.sqlite3"
    store = ShadowFaceGalleryStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.25,
        max_observations=100,
        require_live_pad=True,
    )
    assert store.record(
        run_id="run-a",
        slot_id="A",
        camera_role="inside",
        track_id=7,
        track_epoch_frame_index=1,
        frame_index=10,
        timestamp_ms=1_000.0,
        embedding=np.array([1.0, 2.0, 3.0], dtype=np.float32),
        embedding_norm=12.5,
        pad_status="live",
        pad_live_score=0.99,
        pad_spoof_score=0.01,
        decision_status="accepted",
        decision_label="Private Person",
        best_label="Private Person",
        best_score=0.72,
        second_label="Other Private Person",
        second_score=0.11,
        margin=0.61,
        face_bbox=(10, 20, 80, 100),
        track_bbox=(0, 10, 120, 260),
        pose_direction="FRONT",
        quality_metrics={"laplacian_var": 81.5},
        association_ambiguous=False,
    )
    store.flush()
    with sqlite3.connect(path) as database:
        decision, best, second = database.execute(
            "SELECT decision_label,best_label,second_label FROM observations"
        ).fetchone()
    assert decision == best
    assert decision.startswith("sha256:")
    assert second.startswith("sha256:")
    assert "Private Person" not in decision
    assert "Other Private Person" not in second


def test_shadow_store_migrates_legacy_literal_labels_to_pseudonyms(tmp_path: Path) -> None:
    path = tmp_path / "gallery.sqlite3"
    store = ShadowFaceGalleryStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.25,
        max_observations=100,
        require_live_pad=True,
    )
    assert _record(store, timestamp_ms=1_000.0)
    store.flush()
    store.close()
    with sqlite3.connect(path) as database:
        database.execute(
            "UPDATE observations SET decision_label='Legacy Person',"
            "best_label='Legacy Person',second_label='Legacy Other'"
        )
        database.execute("PRAGMA user_version=2")
        database.commit()

    reopened = ShadowFaceGalleryStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.25,
        max_observations=100,
        require_live_pad=True,
    )
    reopened.close()
    with sqlite3.connect(path) as database:
        decision, best, second = database.execute(
            "SELECT decision_label,best_label,second_label FROM observations"
        ).fetchone()
        version = database.execute("PRAGMA user_version").fetchone()[0]
    assert version == 3
    assert decision == best
    assert decision.startswith("sha256:")
    assert second.startswith("sha256:")
    assert "Legacy" not in decision + second


def test_shadow_store_deduplicates_exact_source_observation(tmp_path: Path) -> None:
    path = tmp_path / "gallery.sqlite3"
    first = ShadowFaceGalleryStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.25,
        max_observations=100,
        require_live_pad=False,
    )
    assert _record(first, timestamp_ms=1_000.0, frame_index=42)
    first.flush()
    first.close()

    second = ShadowFaceGalleryStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.25,
        max_observations=100,
        require_live_pad=False,
    )
    assert _record(second, timestamp_ms=1_000.0, frame_index=42)
    second.flush()
    with sqlite3.connect(path) as database:
        assert database.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 1


def test_shadow_store_preserves_recognition_epoch_for_reused_track_ids(tmp_path: Path) -> None:
    path = tmp_path / "gallery.sqlite3"
    store = ShadowFaceGalleryStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.25,
        max_observations=100,
        require_live_pad=True,
    )
    assert _record(
        store,
        timestamp_ms=1_000.0,
        track_id=79,
        track_epoch_frame_index=100,
        frame_index=110,
    )
    assert _record(
        store,
        timestamp_ms=3_000.0,
        track_id=79,
        track_epoch_frame_index=200,
        frame_index=210,
    )
    store.flush()
    with sqlite3.connect(path) as database:
        assert database.execute(
            "SELECT COUNT(DISTINCT track_epoch_frame_index) FROM observations "
            "WHERE run_id = 'run-a' AND slot_id = 'A' AND track_id = 79"
        ).fetchone()[0] == 2


def test_new_track_epoch_bypasses_prior_epoch_rate_limit(tmp_path: Path) -> None:
    store = ShadowFaceGalleryStore(
        tmp_path / "gallery.sqlite3",
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=1.5,
        max_observations=100,
        require_live_pad=True,
    )
    assert _record(
        store,
        timestamp_ms=1_000.0,
        track_id=79,
        track_epoch_frame_index=100,
        frame_index=110,
    )
    # Same numeric tracker ID, same recognition signature, but a new gallery
    # epoch must retain its first evidence even inside the normal sample gap.
    assert _record(
        store,
        timestamp_ms=1_100.0,
        track_id=79,
        track_epoch_frame_index=200,
        frame_index=210,
    )
    assert store.status()["recorded"] == 2
    assert store.status()["skipped_rate"] == 0


def test_shadow_store_bounds_rate_limit_metadata_to_retention_capacity(tmp_path: Path) -> None:
    store = ShadowFaceGalleryStore(
        tmp_path / "gallery.sqlite3",
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=1.5,
        max_observations=3,
        require_live_pad=True,
    )
    for index in range(8):
        assert _record(
            store,
            timestamp_ms=float(index * 2_000),
            track_id=index,
            track_epoch_frame_index=100 + index,
            frame_index=200 + index,
        )
    assert store.status()["rate_limit_keys"] == 3
    assert len(store._last_signature_by_track) == 3


def test_shadow_store_bounds_pending_rows_to_retention_capacity(tmp_path: Path) -> None:
    store = ShadowFaceGalleryStore(
        tmp_path / "gallery.sqlite3",
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.0,
        max_observations=3,
        require_live_pad=True,
    )
    for index in range(5):
        assert _record(
            store,
            timestamp_ms=float(index * 1_000),
            track_id=index,
            track_epoch_frame_index=index,
            frame_index=index,
        )
    status = store.status()
    assert status["pending"] == 3
    assert status["dropped_pending"] == 2
    assert [row.frame_index for row in store._pending] == [2, 3, 4]


def test_shadow_store_failed_flush_requeue_stays_bounded(tmp_path: Path, monkeypatch) -> None:
    store = ShadowFaceGalleryStore(
        tmp_path / "gallery.sqlite3",
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.0,
        max_observations=3,
        require_live_pad=True,
    )
    for index in range(3):
        assert _record(
            store,
            timestamp_ms=float(index * 1_000),
            track_id=index,
            track_epoch_frame_index=index,
            frame_index=index,
        )

    def failing_connect():
        # Simulate new observations arriving while the status thread has the
        # original batch detached for a SQLite flush that ultimately fails.
        for index in (3, 4):
            assert _record(
                store,
                timestamp_ms=float(index * 1_000),
                track_id=index,
                track_epoch_frame_index=index,
                frame_index=index,
            )
        raise OSError("simulated SQLite outage")

    monkeypatch.setattr(store, "_connect", failing_connect)
    with pytest.raises(OSError, match="simulated SQLite outage"):
        store.flush()
    status = store.status()
    assert status["pending"] == 3
    assert status["dropped_pending"] == 2
    assert [row.frame_index for row in store._pending] == [2, 3, 4]


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes are not meaningful on Windows")
def test_shadow_store_keeps_biometric_database_owner_only(tmp_path: Path) -> None:
    path = tmp_path / "gallery.sqlite3"
    store = ShadowFaceGalleryStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.25,
        max_observations=100,
        require_live_pad=True,
    )
    assert _record(store, timestamp_ms=1_000.0)
    store.flush()
    assert path.stat().st_mode & 0o777 == 0o600
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(path) + suffix)
        if sidecar.exists():
            assert sidecar.stat().st_mode & 0o777 == 0o600
