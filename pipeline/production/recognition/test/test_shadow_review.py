from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3

import numpy as np

from pipeline.production.recognition.shadow_gallery import ShadowFaceGalleryStore
from pipeline.production.recognition.shadow_review import shadow_review_links


def _record(
    store: ShadowFaceGalleryStore,
    *,
    track_id: int,
    frame_index: int,
    timestamp_ms: float,
    track_epoch_frame_index: int = 1,
) -> None:
    assert store.record(
        run_id="engine-run-private",
        slot_id="A",
        camera_role="inside",
        track_id=track_id,
        track_epoch_frame_index=track_epoch_frame_index,
        frame_index=frame_index,
        timestamp_ms=timestamp_ms,
        embedding=np.ones(512, dtype=np.float32),
        embedding_norm=22.0,
        pad_status="live",
        pad_live_score=0.99,
        pad_spoof_score=0.01,
        decision_status="unknown",
        decision_label="private-decision-name",
        best_label="private-candidate-name",
        best_score=0.31,
        second_label="private-runner-up",
        second_score=0.10,
        margin=0.21,
        face_bbox=(10, 20, 90, 120),
        track_bbox=(0, 0, 120, 300),
        pose_direction="FRONT",
        quality_metrics={"laplacian_var": 80.0},
        association_ambiguous=False,
    )


def test_shadow_review_links_exact_and_near_frames_without_identity_data(tmp_path: Path) -> None:
    db = tmp_path / "shadow.sqlite3"
    store = ShadowFaceGalleryStore(
        db,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.25,
        max_observations=100,
        require_live_pad=True,
    )
    _record(store, track_id=7, frame_index=100, timestamp_ms=1_000.0)
    _record(store, track_id=8, frame_index=108, timestamp_ms=2_000.0)
    store.flush()
    local_epoch = datetime(
        2026, 10, 14, 12, 0, tzinfo=timezone(timedelta(hours=7))
    ).timestamp()
    with sqlite3.connect(db) as database:
        database.execute("UPDATE observations SET created_at = ?", (local_epoch,))
        database.commit()

    recordings = tmp_path / "recordings"
    session = recordings / "20261014_example"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(
        json.dumps({"target_fps": 2}), encoding="utf-8"
    )
    rows = [
        {
            "sample_index": 0,
            "A": {
                "engine_run_id": "engine-run-private",
                "frame_index": 100,
            },
            "B": {},
        },
        {
            "sample_index": 4,
            "A": {
                "engine_run_id": "engine-run-private",
                "frame_index": 110,
            },
            "B": {},
        },
    ]
    (session / "samples.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )

    report = shadow_review_links(db, recordings, max_source_frame_delta=5)
    encoded = json.dumps(report)
    assert report["observations"] == 2
    assert report["linked"] == 2
    assert report["exact"] == 1
    assert report["near"] == 1
    assert report["unlinked"] == 0
    assert {item["recording"]["state"] for item in report["items"]} == {"exact", "near"}
    near = next(item for item in report["items"] if item["recording"]["state"] == "near")
    assert near["recording"]["source_frame_delta"] == 2
    assert near["recording"]["sample_index"] == 4
    assert near["recording"]["at_seconds"] == 2.0
    assert report["items"][0]["face_side_px"] == 80
    assert "private-decision-name" not in encoded
    assert "private-candidate-name" not in encoded
    assert "private-runner-up" not in encoded
    assert '"embedding":' not in encoded.casefold()


def test_shadow_review_refuses_far_navigation_frame(tmp_path: Path) -> None:
    db = tmp_path / "shadow.sqlite3"
    store = ShadowFaceGalleryStore(
        db,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.25,
        max_observations=100,
        require_live_pad=True,
    )
    _record(store, track_id=7, frame_index=100, timestamp_ms=1_000.0)
    store.flush()
    local_epoch = datetime(
        2026, 10, 14, 12, 0, tzinfo=timezone(timedelta(hours=7))
    ).timestamp()
    with sqlite3.connect(db) as database:
        database.execute("UPDATE observations SET created_at = ?", (local_epoch,))
        database.commit()

    session = tmp_path / "recordings" / "20261014_far"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(json.dumps({"target_fps": 2}), encoding="utf-8")
    (session / "samples.jsonl").write_text(
        json.dumps({
            "sample_index": 0,
            "A": {"engine_run_id": "engine-run-private", "frame_index": 200},
            "B": {},
        }) + "\n",
        encoding="utf-8",
    )

    report = shadow_review_links(db, tmp_path / "recordings", max_source_frame_delta=30)
    assert report["linked"] == 0
    assert report["unlinked"] == 1
    assert report["items"][0]["recording"] is None


def test_shadow_review_uses_manifest_run_id_to_skip_unrelated_sidecars(tmp_path: Path) -> None:
    db = tmp_path / "shadow.sqlite3"
    store = ShadowFaceGalleryStore(
        db,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.25,
        max_observations=100,
        require_live_pad=True,
    )
    _record(store, track_id=7, frame_index=100, timestamp_ms=1_000.0)
    store.flush()
    local_epoch = datetime(
        2026, 10, 14, 12, 0, tzinfo=timezone(timedelta(hours=7))
    ).timestamp()
    with sqlite3.connect(db) as database:
        database.execute("UPDATE observations SET created_at = ?", (local_epoch,))
        database.commit()

    recordings = tmp_path / "recordings"
    unrelated = recordings / "20261014_000000_unrelated"
    unrelated.mkdir(parents=True)
    (unrelated / "manifest.json").write_text(json.dumps({
        "target_fps": 2,
        "metadata": {"engine_run_id": "different-run"},
    }), encoding="utf-8")
    # If the sidecar were scanned despite its manifest, it would look like an
    # exact match and win by session ordering. The manifest must exclude it.
    (unrelated / "samples.jsonl").write_text(json.dumps({
        "sample_index": 0,
        "A": {"engine_run_id": "engine-run-private", "frame_index": 100},
        "B": {},
    }) + "\n", encoding="utf-8")

    target = recordings / "20261014_120000_target"
    target.mkdir(parents=True)
    (target / "manifest.json").write_text(json.dumps({
        "target_fps": 2,
        "metadata": {"engine_run_id": "engine-run-private"},
    }), encoding="utf-8")
    (target / "samples.jsonl").write_text(json.dumps({
        "sample_index": 2,
        "A": {"engine_run_id": "engine-run-private", "frame_index": 100},
        "B": {},
    }) + "\n", encoding="utf-8")

    report = shadow_review_links(db, recordings, max_source_frame_delta=0)
    assert report["exact"] == 1
    assert report["items"][0]["recording"]["session"] == target.name
    assert report["items"][0]["recording"]["sample_index"] == 2
