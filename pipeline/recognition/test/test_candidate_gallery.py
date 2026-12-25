from __future__ import annotations

from contextlib import closing
import sqlite3
import json
import math
import random
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pipeline.recognition.candidate_gallery import (
    CandidateFaceStore,
    CaptureDecision,
    apply_candidate_review_action,
    candidate_face_image,
    candidate_profile_export,
    candidate_review_payload,
    delete_candidate_profile,
    read_source_confirmations,
    record_source_confirmations,
)


def _face(value: int) -> np.ndarray:
    texture = np.random.default_rng(value).integers(-45, 46, (112, 112))
    gray = np.clip(40 + value % 150 + texture, 0, 255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def _record(
    store: CandidateFaceStore,
    *,
    track_id: int,
    frame_index: int,
    timestamp_ms: float,
    vector: list[float],
    face_value: int,
    run_id: str = "run-1",
    pad_status: str = "live",
    decision_status: str = "unknown",
    best_score: float | None = 0.1,
    ambiguous: bool = False,
    quality_metrics: dict | None = None,
    face: np.ndarray | None = None,
    face_bbox=(10, 10, 90, 90),
    track_bbox=(0, 0, 120, 280),
    scene=None,
) -> CaptureDecision:
    return store.record(
        run_id=run_id,
        slot_id="A",
        camera_role="inside",
        track_id=track_id,
        track_epoch_frame_index=100 + track_id,
        frame_index=frame_index,
        timestamp_ms=timestamp_ms,
        embedding=np.asarray(vector, dtype=np.float32),
        embedding_norm=20.0,
        aligned_face=_face(face_value) if face is None else face,
        pad_status=pad_status,
        pad_live_score=0.99,
        decision_status=decision_status,
        best_score=best_score,
        face_bbox=face_bbox,
        track_bbox=track_bbox,
        quality_metrics={"inter_eye_distance_px": 40, **(quality_metrics or {})},
        association_ambiguous=ambiguous,
        scene=scene,
    )


def _store(path) -> CandidateFaceStore:
    return CandidateFaceStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=1.0,
        max_captures=100,
        max_captures_per_encounter=3,
    )


def test_frozen_yield_counts_only_distinct_on_body_identity_pairs(tmp_path, monkeypatch, capsys) -> None:
    from datetime import datetime, timezone
    import sys
    from pipeline.recognition.capture_yield import main, measure_capture_yield
    from pipeline.recognition.freeze_half_sample import freeze_half_sample

    path = tmp_path / "source.sqlite3"
    store = _store(path)
    for track in range(1, 7):
        for offset in (0, 1):
            assert _record(
                store, track_id=track, frame_index=track * 10 + offset,
                timestamp_ms=1000 + 1200 * offset, vector=[1, 0],
                face_value=60 + track + (offset if track != 2 else 0),
            )
    store.close()
    with sqlite3.connect(path) as db:
        db.execute("UPDATE captures SET created_at=100")
        db.execute("UPDATE captures SET embedding_norm=18 WHERE track_id=3")
        db.execute("UPDATE captures SET track_bbox_json='[100,0,200,200]' WHERE frame_index=41")
        db.execute("UPDATE captures SET created_at=99 WHERE frame_index=50")
        db.execute("UPDATE captures SET created_at=120 WHERE frame_index=61")
    registry = tmp_path / "registry.json"
    registry.write_text('{"stores":[]}', encoding="utf-8")
    status = tmp_path / "status.json"
    status.write_text("{}", encoding="utf-8")
    packet = tmp_path / "frozen"
    freeze_half_sample(
        source_gallery=path, registry_path=registry, status_path=status, output_dir=packet,
        start=datetime.fromtimestamp(100, timezone.utc), end=datetime.fromtimestamp(120, timezone.utc),
    )
    before = {p.name: p.read_bytes() for p in packet.iterdir()}
    monkeypatch.setattr(sys, "argv", ["capture_yield", str(packet)])
    main()
    output = capsys.readouterr().out
    assert "run-1" not in output and str(packet) not in output
    counts = json.loads(output)
    assert counts["boundary_epochs_excluded"] == 2
    assert counts["by_camera_role"]["inside"] == {
        "epochs": 4, "raw_pairs": 4, "no_usable_crop": 1, "usable_pairs": 1,
        "usable_pair_fraction": .25, "first_to_second_fraction": pytest.approx(1 / 3),
    }
    assert counts["by_camera_role"]["outside"]["usable_pair_fraction"] is None
    assert before == {p.name: p.read_bytes() for p in packet.iterdir()}
    wal = packet / "gallery-full.sqlite3-wal"
    wal.write_bytes(b"later write")
    with pytest.raises(ValueError, match="nonempty WAL"):
        measure_capture_yield(packet)
    (packet / "gallery-full.sqlite3").write_bytes(b"replaced backup")
    with pytest.raises(ValueError, match="digest mismatch"):
        measure_capture_yield(packet)


def _write_registry(path, vectors: list[list[float]]) -> None:
    path.write_text(
        json.dumps({
            "stores": [{
                "embedding_backend": "adaface-test-rgb-v1",
                "identities": [
                    {
                        "label": f"known-{index}",
                        "enabled": True,
                        "embeddings": [vector],
                    }
                    for index, vector in enumerate(vectors)
                ],
            }],
        }),
        encoding="utf-8",
    )


def test_review_uses_default_full_and_half_competition_without_persisting_links(tmp_path) -> None:
    path = tmp_path / "candidate_faces.sqlite3"
    registry = tmp_path / "enrollment_registry.json"
    _write_registry(registry, [[1.0, 0.0]])
    store = _store(path)

    for index in (1, 2):
        assert _record(
            store,
            track_id=1,
            frame_index=index,
            timestamp_ms=index * 1000,
            vector=[1.0, 0.0],
            face_value=20 + index,
        )
    for index in (1, 2, 3):
        assert _record(
            store,
            track_id=2,
            frame_index=10 + index,
            timestamp_ms=10000 + index * 1000,
            vector=[0.0, 1.0],
            face_value=40 + index,
        )
    assert _record(
        store,
        track_id=3,
        frame_index=30,
        timestamp_ms=20000,
        vector=[0.0, 1.0],
        face_value=60,
    )
    store.flush()
    store.close()

    report = candidate_review_payload(path)
    assert report["grouping_role"] == "suggestion_only"
    assert report["automatic_linking"] is False
    assert report["lifecycle"] == {
        "candidate_id": "adaface-staged-provisional-v5",
        "full_profiles_loaded": 1,
        "half_profiles": 1,
        "locked_half_profiles": 1,
        "persisted": False,
    }
    assert len(report["lifecycle_profiles"]) == 1
    profile = report["lifecycle_profiles"][0]
    assert profile["lifecycle_state"] == "locked"
    assert profile["capture_count"] == 4
    assert len(profile["encounter_ids"]) == 2
    assert report["review_store"]["review_actions"] == 0
    assert report["review_store"]["linked_profiles"] == 0

    _write_registry(registry, [[1.0, 0.0], [0.0, 1.0]])
    refreshed = candidate_review_payload(path)
    assert refreshed["lifecycle"]["full_profiles_loaded"] == 2
    assert refreshed["lifecycle"]["half_profiles"] == 0
    assert refreshed["lifecycle_profiles"] == []


def test_review_v2_allows_registry_before_first_full_enrollment(tmp_path) -> None:
    path = tmp_path / "candidate_faces.sqlite3"
    (tmp_path / "enrollment_registry.json").write_text(
        json.dumps({"stores": []}),
        encoding="utf-8",
    )
    store = _store(path)
    for index in (1, 2):
        assert _record(
            store,
            track_id=1,
            frame_index=index,
            timestamp_ms=index * 1000,
            vector=[0.0, 1.0],
            face_value=70 + index,
        )
    store.flush()
    store.close()

    report = candidate_review_payload(path)
    assert report["grouping_role"] == "suggestion_only"
    assert report["lifecycle"]["full_profiles_loaded"] == 0
    assert report["lifecycle"]["half_profiles"] == 1
    assert len(report["lifecycle_profiles"]) == 1


def test_writer_persists_stable_half_lifecycle_across_restart_and_registry_change(tmp_path) -> None:
    path = tmp_path / "candidate_faces.sqlite3"
    registry = tmp_path / "enrollment_registry.json"
    _write_registry(registry, [])
    store = CandidateFaceStore(
        path,
        backend_id="adaface-test-rgb-v1",
        lifecycle_refresh_seconds=0.0,
        min_interval_seconds=0.0,
        max_captures=100,
        max_captures_per_encounter=3,
    )
    for index in (1, 2):
        assert _record(
            store,
            track_id=1,
            frame_index=index,
            timestamp_ms=index * 1000,
            vector=[0.0, 1.0],
            face_value=80 + index,
        )
    store.flush()
    report = candidate_review_payload(path)
    assert report["lifecycle"]["persisted"] is True
    assert report["lifecycle"]["half_profiles"] == 1
    root = report["lifecycle_profiles"][0]["encounter_ids"][0]
    stable_id = report["lifecycle_profiles"][0]["profile_id"]
    assert stable_id == f"half:{root}"
    state_path = tmp_path / "half_lifecycle_state.json"
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["lifecycle"]["half_profile_states"][0]["profile_id"] == stable_id
    assert saved["lifecycle"]["half_profile_states"][0]["root_encounter_id"] == root
    timings = store.status()["lifecycle"]
    assert timings["last_refresh_at"] >= round(saved["generated_at"], 3)
    assert timings["last_refresh_ms"] >= 0
    store.close()

    reopened = CandidateFaceStore(
        path,
        backend_id="adaface-test-rgb-v1",
        lifecycle_refresh_seconds=0.0,
    )
    restarted = candidate_review_payload(path)
    assert restarted["lifecycle"]["persisted"] is True
    assert restarted["lifecycle_profiles"][0]["profile_id"] == stable_id

    _write_registry(registry, [[0.0, 1.0]])
    stale = candidate_review_payload(path)
    assert stale["lifecycle"]["persisted"] is False
    assert stale["lifecycle"]["full_profiles_loaded"] == 1
    assert stale["lifecycle"]["half_profiles"] == 0
    assert reopened.refresh_lifecycle_state(force=True) is True
    refreshed = candidate_review_payload(path)
    assert refreshed["lifecycle"]["persisted"] is True
    assert refreshed["lifecycle"]["half_profiles"] == 0
    reopened.close()


@pytest.mark.parametrize("reviewed", [False, True])
def test_review_and_automatic_protection_survive_supersession_independently(tmp_path, reviewed) -> None:
    path = tmp_path / "candidate_faces.sqlite3"
    registry = tmp_path / "enrollment_registry.json"
    _write_registry(registry, [])
    store = CandidateFaceStore(
        path, backend_id="adaface-test-rgb-v1", max_captures=4,
        max_captures_per_encounter=2, lifecycle_refresh_seconds=0.0,
    )
    for track in (1, 2):
        for offset in (0, 1):
            assert _record(
                store, track_id=track, frame_index=track * 10 + offset,
                timestamp_ms=track * 10000 + offset * 2000, face_value=70 + track * 2 + offset,
                vector=[1, 0] if track == 1 else [0, 1],
            )
    store.flush()
    assert store.status()["protected_encounters"] == 2
    if reviewed:
        ids = [row["encounter_id"] for row in candidate_review_payload(path)["encounters"]]
        apply_candidate_review_action(path, "cannot_link", *ids)
        store.flush(force_lifecycle=True)
        assert store.initial_capture_interval(3, 103, run_id="run-1", slot_id="A") is None

    _write_registry(registry, [[1, 0], [0, 1]])
    store.flush(force_lifecycle=True)
    assert store.status()["lifecycle"]["half_profiles"] == 0
    assert store.status()["protected_encounters"] == (2 if reviewed else 0)
    accepted = _record(
        store, track_id=3, frame_index=30, timestamp_ms=30000,
        face_value=90, vector=[-1, 0],
    )
    assert accepted.status == ("capacity" if reviewed else "queued")
    store.close()
    with closing(sqlite3.connect(path)) as db:
        tracks = {r[0] for r in db.execute("SELECT DISTINCT track_id FROM captures")}
        assert (tracks == {1, 2}) if reviewed else (3 in tracks)


@pytest.mark.parametrize("change", ["name", "delete"])
def test_source_change_during_routing_cannot_publish_an_old_projection(tmp_path, monkeypatch, change) -> None:
    from pipeline.recognition import candidate_gallery as gallery

    path = tmp_path / "candidate_faces.sqlite3"
    registry = tmp_path / "enrollment_registry.json"
    _write_registry(registry, [])
    store = _store(path)
    for n in (1, 2):
        assert _record(
            store, track_id=1, frame_index=n, timestamp_ms=n * 2000,
            vector=[1, 0], face_value=80 + n,
        )
    original = gallery._derive_lifecycle_state

    def edit_during_replay(rows, registry_path, **kwargs):
        result = original(rows, registry_path, **kwargs)
        if change == "name":
            _write_registry(registry, [[1, 0]])
        else:
            apply_candidate_review_action(path, "delete", rows[0]["encounter_id"])
        return result

    with monkeypatch.context() as patch:
        patch.setattr(gallery, "_derive_lifecycle_state", edit_during_replay)
        store.flush(force_lifecycle=True)
    assert not store.status()["lifecycle"]["persisted"]
    assert store.status()["protected_encounters"] == 0
    if change == "name":
        assert candidate_review_payload(path)["lifecycle"]["half_profiles"] == 0
    store.flush(force_lifecycle=True)
    assert store.status()["lifecycle"]["persisted"] is True
    if change == "name":
        assert candidate_review_payload(path)["lifecycle"]["persisted"] is True
    else:
        assert not candidate_review_payload(path)["available"]
    assert store.status()["lifecycle"]["half_profiles"] == 0
    store.close()


def test_empty_wal_from_read_only_access_does_not_rebuild_lifecycle(tmp_path) -> None:
    path = tmp_path / "candidate_faces.sqlite3"
    _write_registry(tmp_path / "enrollment_registry.json", [])
    store = CandidateFaceStore(path, backend_id="adaface-test-rgb-v1", lifecycle_refresh_seconds=0)
    wal = tmp_path / "candidate_faces.sqlite3-wal"
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as reader:
        assert reader.execute("SELECT count(*) FROM captures").fetchone()[0] == 0
        # SQLite can create a zero-byte WAL even when only opening a reader.
        wal.touch()
        assert wal.stat().st_size == 0
        assert not store.refresh_lifecycle_state()
        with closing(sqlite3.connect(path)) as writer:
            writer.execute("PRAGMA user_version=1")
            assert wal.stat().st_size > 0
            assert store.refresh_lifecycle_state()
    store.close()


def test_persisted_provisional_root_is_protected_at_retention_cap(tmp_path) -> None:
    path = tmp_path / "candidate_faces.sqlite3"
    registry = tmp_path / "enrollment_registry.json"
    _write_registry(registry, [])
    store = CandidateFaceStore(
        path,
        backend_id="adaface-test-rgb-v1",
        lifecycle_refresh_seconds=0.0,
        min_interval_seconds=0.0,
        max_captures=4,
        max_captures_per_encounter=2,
    )
    for index in (1, 2):
        assert _record(
            store,
            track_id=1,
            frame_index=index,
            timestamp_ms=index * 1000,
            vector=[1.0, 0.0],
            face_value=90 + index,
        )
    for track, vector in ((2, [0.0, 1.0]), (3, [-1.0, 0.0])):
        assert _record(
            store,
            track_id=track,
            frame_index=track * 10,
            timestamp_ms=track * 10000,
            vector=vector,
            face_value=90 + track,
        )
    store.flush()
    before = candidate_review_payload(path)
    provisional = before["lifecycle_profiles"][0]
    assert provisional["lifecycle_state"] == "provisional"
    root = provisional["encounter_ids"][0]
    assert before["lifecycle"]["persisted"] is True

    assert _record(
        store,
        track_id=4,
        frame_index=40,
        timestamp_ms=40000,
        vector=[0.0, -1.0],
        face_value=94,
    )
    store.flush()
    after = candidate_review_payload(path)
    remaining = {row["encounter_id"] for row in after["encounters"]}
    assert root in remaining
    assert any(profile["profile_id"] == f"half:{root}" for profile in after["lifecycle_profiles"])
    assert after["review_store"]["captures"] <= 4
    store.close()


def test_saved_scene_is_shared_exported_and_released_with_its_last_capture(tmp_path, monkeypatch):
    import weakref
    from pipeline.recognition.live import CaptureScene
    from pipeline.recognition.label_audit import prepare_review, audit_labels

    path = tmp_path / 'faces.sqlite3'
    store = _store(path)
    scene = CaptureScene(np.full((180, 320, 3), 73, dtype=np.uint8), (720, 1280))
    raw_scene = weakref.ref(scene.image)
    encode = cv2.imencode
    jpeg_calls = []

    def counted_encode(extension, *args):
        if extension == '.jpg':
            jpeg_calls.append(extension)
        return encode(extension, *args)

    monkeypatch.setattr(cv2, 'imencode', counted_encode)
    for track in (1, 2):
        assert _record(store, track_id=track, frame_index=25, timestamp_ms=1000,
                       vector=[1, 0], face_value=60 + track, scene=scene)
    assert jpeg_calls == []
    assert store.flush() == 2
    assert jpeg_calls == ['.jpg']
    assert raw_scene() is None
    with sqlite3.connect(path) as database:
        saved = database.execute('SELECT source_width,source_height,jpeg FROM capture_scenes').fetchall()
        assert len(saved) == 1 and saved[0][:2] == (1280, 720)
        assert np.allclose(cv2.imdecode(np.frombuffer(saved[0][2], dtype=np.uint8), 1), 73, atol=1)
    packet = tmp_path / 'review'
    assert prepare_review(path, packet)['context_images'] == 2
    viewer = json.loads((packet / 'review-index.json').read_bytes())
    contexts = [item['context'] for group in viewer['groups'] for item in group['items']]
    assert contexts[0]['scene'] == contexts[1]['scene']
    assert all(c['exact_exposure'] and c['recorded_frame_key'] == 'run-1:A:25' for c in contexts)
    assert all((packet / c['person']).is_file() for c in contexts)
    assert len(audit_labels(packet)['pending_items']) == 2
    with sqlite3.connect(path) as database:
        first = database.execute('SELECT capture_id FROM captures LIMIT 1').fetchone()[0]
        database.execute('DELETE FROM captures WHERE capture_id=?', (first,))
        assert database.execute('SELECT COUNT(*) FROM capture_scenes').fetchone()[0] == 1
        database.execute('DELETE FROM captures')
        assert database.execute('SELECT COUNT(*) FROM capture_scenes').fetchone()[0] == 0
    store.close()


def test_candidate_audit_reports_retained_source_freshness_and_scene_coverage(tmp_path) -> None:
    from pipeline.recognition.live import CaptureScene
    from pipeline.recognition.pilot_gallery_eval import candidate_diagnostics
    from pipeline.recording.library import SITE_TIME_ZONE
    from datetime import datetime

    path = tmp_path / "faces.sqlite3"
    store = _store(path)
    overview = CaptureScene(np.full((36, 64, 3), 72, dtype=np.uint8), (720, 1280))
    for track in (1, 2):
        assert _record(store, track_id=track, frame_index=25, timestamp_ms=1000,
                       vector=[1, 0], face_value=60 + track, scene=overview)
    assert _record(store, track_id=3, frame_index=40, timestamp_ms=3000,
                   vector=[1, 0], face_value=65)
    store.flush()
    store.close()

    with sqlite3.connect(path) as database:
        saved_at = database.execute("SELECT MAX(created_at) FROM captures").fetchone()[0]
        newest_scene = database.execute(
            "SELECT MAX(created_at) FROM captures WHERE frame_index=25"
        ).fetchone()[0]
    coverage = candidate_diagnostics(path)["source_coverage"]
    assert coverage["latest_retained_save_at"] == datetime.fromtimestamp(saved_at, SITE_TIME_ZONE).isoformat()
    assert coverage["latest_scene_backed_save_at"] == datetime.fromtimestamp(newest_scene, SITE_TIME_ZONE).isoformat()
    assert sum(coverage["retained_saves_by_site_day"].values()) == 3
    assert coverage["scene_backed_captures"] == 2
    assert coverage["scene_frames"] == 1
    assert coverage["orphan_scene_frames"] == 0

    with sqlite3.connect(path) as database:
        database.execute(
            "INSERT INTO capture_scenes "
            "(run_id,slot_id,frame_index,source_width,source_height,jpeg,sha256) "
            "VALUES (?,?,?,?,?,?,?)",
            ("stale-run", "B", 900, 64, 36, b"no-image", "not-verified"),
        )
    with_orphan = candidate_diagnostics(path)["source_coverage"]
    assert with_orphan["orphan_scene_frames"] == 1
    assert with_orphan["scene_backed_captures"] == 2

    with sqlite3.connect(path) as database:
        database.execute("DROP TABLE capture_scenes")
    legacy = candidate_diagnostics(path)["source_coverage"]
    assert legacy["scene_backed_captures"] == 0
    assert legacy["scene_frames"] == 0
    assert legacy["latest_scene_backed_save_at"] is None


@pytest.mark.parametrize("source_timestamp", [None, 2000.0])
def test_live_and_replay_candidate_capture_keeps_source_pixels_and_clock(tmp_path, source_timestamp) -> None:
    from pipeline.recognition.live import FaceCandidate, IdentityEvidence
    from pipeline.runtime.types import FaceObservation, PersonTrack

    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    face = _face(61)
    points = np.asarray([[30, 40], [70, 40], [50, 60]], dtype=np.float32)
    track = PersonTrack(track_id=7, bbox=(0, 0, 120, 280), confidence=.9,
                        class_id=0, class_name="person")
    state = IdentityEvidence(unknown_label="Anonymous", locked_label="Already enrolled",
                             pad_status="ambiguous", pad_last_live_score=.6,
                             decision_status="accepted", last_match_score=.9,
                             last_face_bbox=(0, 0, 30, 30))
    detection = SimpleNamespace(aligned=face, bbox=(10, 10, 90, 90), confidence=.95, source_landmarks=points,
                                metrics={"inter_eye_distance_px": 40})
    candidate = FaceCandidate(track=track, evidence=state, detection=detection,
                              frame_index=25, track_epoch_frame_index=20, timestamp_ms=source_timestamp,
                              pad_status="live", pad_live_score=.99)
    observation = FaceObservation(embedding=np.asarray([1, 0], dtype=np.float32),
                                  confidence=.95, bbox=state.last_face_bbox,
                                  blur_score=50, brightness_score=100, crop=face)
    assert store.record_candidate(candidate, observation, run_id="replay-or-live", slot_id="A",
                                  camera_role="inside", fallback_timestamp_ms=1000)
    store.flush()
    payload = candidate_review_payload(path)
    capture = payload["encounters"][0]["captures"][0]
    saved = candidate_face_image(path, capture["capture_id"])
    assert saved is not None and np.array_equal(cv2.imdecode(np.frombuffer(saved[0], dtype=np.uint8), cv2.IMREAD_COLOR), face)
    with sqlite3.connect(path) as database:
        timestamp, frame, metrics = database.execute("SELECT timestamp_ms,frame_index,quality_json FROM captures").fetchone()
    assert timestamp == (1000 if source_timestamp is None else source_timestamp)
    assert frame == 25 and json.loads(metrics)["source_face_landmarks"] == points.tolist()
    assert state.face_capture["source_frame_index"] == 25
    assert state.face_capture["source_timestamp_ms"] == (1000 if source_timestamp is None else source_timestamp)
    assert state.face_capture["status"] == "queued"
    assert state.face_capture["pad_status"] == "live" and state.face_capture["pad_live_score"] == .99
    assert state.face_capture["quality"]["eligible"]
    assert state.face_capture["quality"]["native_face_side_px"] == 80
    assert state.face_capture["seed_reference_count"] == 0
    assert state.face_capture["seed_similarity_min"] is None
    assert state.second_capture_due == (20, (1000 if source_timestamp is None else source_timestamp) + 1000)
    assert "Already enrolled" not in json.dumps(payload)

    expected_queued = state.queued_source()
    expected_due = state.second_capture_due
    for bad_clock in (math.nan, math.inf, -math.inf):
        for candidate_clock, fallback_clock in ((bad_clock, 1000), (None, bad_clock)):
            candidate.timestamp_ms = candidate_clock
            decision = store.record_candidate(
                candidate, observation, run_id="replay-or-live", slot_id="A",
                camera_role="inside", fallback_timestamp_ms=fallback_clock,
            )
            assert decision.status == "invalid_timestamp"
            assert state.face_capture["source_timestamp_ms"] is None
            assert state.queued_source() == expected_queued
            assert state.second_capture_due == expected_due
            json.dumps(state.face_capture, allow_nan=False)
    assert store.flush() == 0

    candidate.detection = None
    assert not store.record_candidate(candidate, observation, run_id="replay-or-live", slot_id="A",
                                      camera_role="inside", fallback_timestamp_ms=3000)


def test_late_capture_after_retirement_still_triggers_recorder(tmp_path) -> None:
    from pipeline.recognition.identity import EnrollmentStore
    from pipeline.recognition.live import FaceCandidate, RecognitionPipeline
    from pipeline.recording.recorder import useful_face_capture_epochs
    from pipeline.runtime.config import AppConfig
    from pipeline.runtime.types import FaceObservation, PersonTrack

    store = _store(tmp_path / "faces.sqlite3")
    pipeline = RecognitionPipeline(AppConfig(), EnrollmentStore(), SimpleNamespace(backend_id=store.backend_id))
    track = PersonTrack(track_id=7, bbox=(0, 0, 120, 280), confidence=.9,
                        class_id=0, class_name="person")
    state = pipeline._state_for(track)
    state.first_seen_frame_index = 12
    detection = SimpleNamespace(aligned=_face(61), bbox=(10, 10, 90, 90), confidence=.95,
                                source_landmarks=None, metrics={"inter_eye_distance_px": 40})
    candidate = FaceCandidate(track=track, evidence=state, detection=detection,
                              frame_index=25, track_epoch_frame_index=20, timestamp_ms=1000,
                              pad_status="live", pad_live_score=.99)
    observation = FaceObservation(embedding=np.asarray([1, 0], dtype=np.float32),
                                  confidence=.95, bbox=detection.bbox,
                                  blur_score=50, brightness_score=100, crop=detection.aligned)

    def status():
        return {"streams": {"B": {"tracks": [], "recognition_progress": pipeline.progress_snapshot(now_ms=1200)}}}

    pipeline._retire_missing_tracks([], timestamp_ms=1100)
    before = status()
    pipeline.resolve_candidate(candidate, observation)
    assert store.record_candidate(candidate, observation, run_id="run-1", slot_id="B",
                                  camera_role="outside", fallback_timestamp_ms=1200)
    assert useful_face_capture_epochs(status()) == {("B", 7, 20)}
    assert not useful_face_capture_epochs(before)
    assert 7 not in pipeline.states
    store.close()


def test_capture_decisions_explain_rejected_sources_without_saving_pixels(tmp_path) -> None:
    store = _store(tmp_path / "faces.sqlite3")
    def record(frame, timestamp, **kwargs):
        return _record(store, track_id=1, frame_index=frame, timestamp_ms=timestamp,
                       vector=kwargs.pop("vector", [1, 0]), face_value=80, **kwargs)
    assert record(1, 1000).status == "queued"
    rate = record(2, 1100)
    assert not rate and rate.status == "rate" and rate.quality["eligible"]
    quality = record(3, 2000, face=np.full((112, 112, 3), 100, dtype=np.uint8))
    assert not quality and quality.status == "quality" and "Low sharpness" in quality.quality["defects"]
    pad = record(4, 3000, pad_status="ambiguous")
    assert not pad and pad.status == "pad" and pad.quality is None
    inconsistent = record(5, 4000, vector=[0, 1])
    assert not inconsistent and inconsistent.status == "inconsistent" and inconsistent.quality["eligible"]
    store.close()
    assert store.status()["persisted"] == 1


def test_rejected_pad_candidate_reports_seed_similarity_without_retention(tmp_path) -> None:
    from pipeline.recognition.live import FaceCandidate, IdentityEvidence
    from pipeline.runtime.types import FaceObservation, PersonTrack

    store = _store(tmp_path / "faces.sqlite3")
    track = PersonTrack(
        track_id=7,
        bbox=(0, 0, 120, 280),
        confidence=.9,
        class_id=0,
        class_name="person",
    )
    state = IdentityEvidence(
        unknown_label="Anonymous",
        decision_status="unknown",
        last_match_score=.1,
    )
    detection = SimpleNamespace(
        aligned=_face(90),
        bbox=(10, 10, 90, 90),
        confidence=.95,
        source_landmarks=None,
        metrics={"inter_eye_distance_px": 40},
    )

    def record(frame: int, timestamp_ms: float, vector, pad_status: str) -> CaptureDecision:
        candidate = FaceCandidate(
            track=track,
            evidence=state,
            detection=detection,
            frame_index=frame,
            track_epoch_frame_index=107,
            timestamp_ms=timestamp_ms,
            pad_status=pad_status,
            pad_live_score=.99 if pad_status == "live" else .92,
        )
        observation = FaceObservation(
            embedding=np.asarray(vector, dtype=np.float32),
            confidence=.95,
            bbox=detection.bbox,
            blur_score=50,
            brightness_score=100,
            crop=detection.aligned,
        )
        return store.record_candidate(
            candidate,
            observation,
            run_id="run-1",
            slot_id="A",
            camera_role="inside",
            fallback_timestamp_ms=timestamp_ms,
        )

    assert record(1, 1000, [1, 0], "live")
    assert state.face_capture["seed_reference_count"] == 0
    assert state.face_capture["last_queued_source_frame_index"] == 1
    assert state.face_capture["last_queued_source_timestamp_ms"] == 1000
    assert state.face_capture["last_queued_track_epoch_frame_index"] == 107
    assert record(2, 2000, [1, 0], "live")
    assert state.face_capture["seed_reference_count"] == 1
    assert state.face_capture["seed_similarity_min"] == pytest.approx(1.0)
    assert state.face_capture["last_queued_source_frame_index"] == 2
    assert state.face_capture["last_queued_source_timestamp_ms"] == 2000

    rejected = record(3, 3000, [.8, .6], "ambiguous")
    assert rejected.status == "pad"
    assert state.face_capture["status"] == "pad"
    assert state.face_capture["seed_reference_count"] == 2
    assert state.face_capture["seed_similarity_min"] == pytest.approx(.8)
    assert state.face_capture["last_queued_source_frame_index"] == 2
    assert state.face_capture["last_queued_source_timestamp_ms"] == 2000
    assert state.face_capture["last_queued_track_epoch_frame_index"] == 107
    assert store.status()["persisted"] == 0
    assert store.status()["pending"] == 2
    store.flush()
    assert store.status()["persisted"] == 2
    store.close()


def test_quality_reviews_remain_source_bound_and_do_not_label_identities(tmp_path) -> None:
    from pipeline.recognition.pilot_gallery_eval import candidate_diagnostics

    path = tmp_path / "faces.sqlite3"
    store = _store(path)
    for index in range(1, 8):
        assert _record(store, track_id=index, frame_index=index, timestamp_ms=index * 1000,
                       vector=[1, 0], face_value=75 + index)
    store.close()
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("SELECT capture_id,face_sha256 FROM captures ORDER BY rowid").fetchall()
        for capture_id, _sha in rows[3:6]:
            metrics = json.loads(db.execute("SELECT quality_json FROM captures WHERE capture_id=?", (capture_id,)).fetchone()[0])
            metrics["aligned_min_half_luma"] = 5
            db.execute("UPDATE captures SET quality_json=? WHERE capture_id=?", (json.dumps(metrics), capture_id))
        db.commit()
    reviews = tmp_path / "quality.jsonl"
    judgments = [dict(capture_id=rows[0][0], source_face_sha256=rows[0][1], verdict="reject", defects=["occlusion"]),
                 dict(capture_id=rows[1][0], source_face_sha256=rows[1][1], verdict="uncertain", defects=["uncertain"]),
                 dict(capture_id=rows[2][0], source_face_sha256=rows[2][1], verdict="usable", defects=[]),
                 dict(capture_id=rows[3][0], source_face_sha256=rows[3][1], verdict="reject", defects=["lighting"]),
                 dict(capture_id=rows[4][0], source_face_sha256=rows[4][1], verdict="usable", defects=[]),
                 dict(capture_id=rows[5][0], source_face_sha256=rows[5][1], verdict="uncertain", defects=["uncertain"])]
    reviews.write_text("\n".join(json.dumps(item) for item in judgments), encoding="utf-8")
    before = path.read_bytes()
    report = candidate_diagnostics(path, quality_reviews=reviews)
    quality = report["image_quality_review"]
    assert quality["reviewed_captures"] == 6 and quality["unreviewed_captures"] == 1
    assert len(quality["gate_disagreements"]) == 2
    assert quality["gate_review_counts"] == {
        "accepted": {"usable": 1, "reject": 1, "uncertain": 1},
        "rejected": {"usable": 1, "reject": 1, "uncertain": 1},
    }
    assert quality["per_camera_gate_review_counts"] == {"inside": quality["gate_review_counts"]}
    assert quality["gate_accepted_review_reject_defects"] == {"occlusion": 1}
    assert report["labelled_people"] == 0 and report["identity_accuracy_established"] is False
    assert path.read_bytes() == before
    for mutation in ({"source_face_sha256": "changed"}, {"person_id": "identity-label"}, {"capture_id": "unknown"},
                     {"verdict": {}}, {"defects": [{}]}):
        reviews.write_text(json.dumps({**judgments[0], **mutation}), encoding="utf-8")
        with pytest.raises(ValueError):
            candidate_diagnostics(path, quality_reviews=reviews)
    reviews.write_text("\n".join([json.dumps(judgments[0])] * 2), encoding="utf-8")
    with pytest.raises(ValueError, match="repeated"):
        candidate_diagnostics(path, quality_reviews=reviews)


def test_missing_color_measurement_is_refreshed_once_without_changing_sources(tmp_path, monkeypatch) -> None:
    from pipeline.recognition import candidate_gallery

    path = tmp_path / "faces.sqlite3"
    store = _store(path)
    assert _record(store, track_id=1, frame_index=1, timestamp_ms=1000, vector=[1, 0], face_value=61)
    store.close()
    with closing(sqlite3.connect(path)) as db:
        original = db.execute("SELECT face_png,face_sha256,embedding FROM captures").fetchone()
        metrics = json.loads(db.execute("SELECT quality_json FROM captures").fetchone()[0])
        metrics.pop("aligned_chroma_noise_ratio")
        db.execute("UPDATE captures SET quality_json=?", (json.dumps(metrics),))
        db.commit()
    store = _store(path)
    store.close()
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT face_png,face_sha256,embedding FROM captures").fetchone() == original
        measured = json.loads(db.execute("SELECT quality_json FROM captures").fetchone()[0])
    assert measured["aligned_chroma_noise_ratio"] == 0

    def unexpected_remeasurement(_image):
        raise AssertionError("Current measurements must be reused after reopening")

    monkeypatch.setattr(candidate_gallery, "measure_aligned_face", unexpected_remeasurement)
    _store(path).close()


def test_candidate_store_keeps_exact_model_input_for_known_and_unknown_people(tmp_path) -> None:
    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    assert not _record(
        store,
        track_id=1,
        frame_index=1,
        timestamp_ms=1_000,
        vector=[1, 0, 0],
        face_value=10,
        pad_status="spoof",
    )
    assert _record(
        store,
        track_id=2,
        frame_index=2,
        timestamp_ms=2_000,
        vector=[1, 0, 0],
        face_value=20,
        decision_status="accepted",
    )
    assert _record(
        store,
        track_id=3,
        frame_index=3,
        timestamp_ms=3_000,
        vector=[1, 0, 0],
        face_value=30,
        best_score=0.45,
    )
    assert not _record(
        store,
        track_id=1,
        frame_index=4,
        timestamp_ms=4_000,
        vector=[1, 0, 0],
        face_value=40,
        ambiguous=True,
    )
    expected = _face(50)
    assert _record(
        store,
        track_id=1,
        frame_index=5,
        timestamp_ms=5_000,
        vector=[1, 0, 0],
        face_value=50,
    )
    store.flush()

    payload = candidate_review_payload(path)
    assert payload["available"] is True
    assert len(payload["encounters"]) == 3
    capture = next(item for item in payload["encounters"] if item["track_id"] == 1)["captures"][0]
    stored = candidate_face_image(path, capture["capture_id"])
    assert stored is not None
    encoded, sha256 = stored
    decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    np.testing.assert_array_equal(decoded, expected)
    assert capture["face_sha256"] == sha256
    assert all(
        "embedding" not in item
        for encounter in payload["encounters"]
        for item in encounter["captures"]
    )
    assert "private-name" not in str(payload)
    assert store.status()["capture_scope"] == "all_people"
    assert path.stat().st_size > 0


def test_candidate_store_keeps_three_spaced_faces_per_encounter(tmp_path) -> None:
    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    assert _record(
        store,
        track_id=7,
        frame_index=1,
        timestamp_ms=1_000,
        vector=[1, 0],
        face_value=10,
    )
    assert not _record(
        store,
        track_id=7,
        frame_index=2,
        timestamp_ms=1_500,
        vector=[1, 0],
        face_value=20,
    )
    assert _record(
        store,
        track_id=7,
        frame_index=3,
        timestamp_ms=2_000,
        vector=[1, 0],
        face_value=30,
    )
    assert _record(
        store,
        track_id=7,
        frame_index=4,
        timestamp_ms=3_000,
        vector=[1, 0],
        face_value=40,
    )
    assert not _record(
        store,
        track_id=7,
        frame_index=5,
        timestamp_ms=4_000,
        vector=[1, 0],
        face_value=50,
    )
    store.flush()
    payload = candidate_review_payload(path)
    assert payload["review_store"]["captures"] == 3
    assert payload["encounters"][0]["capture_count"] == 3
    assert store.status()["skipped_rate"] == 1
    assert store.status()["skipped_no_improvement"] == 1


def test_failed_png_encode_keeps_pending_capture_for_retry(tmp_path, monkeypatch) -> None:
    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    assert _record(
        store,
        track_id=4,
        frame_index=1,
        timestamp_ms=1_000,
        vector=[1.0, 0.0],
        face_value=45,
    )
    original = cv2.imencode
    monkeypatch.setattr(cv2, "imencode", lambda *_args, **_kwargs: (False, None))
    with pytest.raises(RuntimeError, match="encode candidate face PNG"):
        store.flush()
    assert store.status()["pending"] == 1

    monkeypatch.setattr(cv2, "imencode", original)
    assert store.flush() == 1
    assert candidate_review_payload(path)["review_store"]["captures"] == 1


def test_single_capture_encounters_remain_unconfirmed(tmp_path) -> None:
    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    assert _record(
        store,
        track_id=1,
        frame_index=1,
        timestamp_ms=1_000,
        vector=[1.0, 0.0, 0.0],
        face_value=10,
    )
    assert _record(
        store,
        track_id=2,
        frame_index=2,
        timestamp_ms=2_000,
        vector=[0.99, 0.05, 0.0],
        face_value=20,
    )
    assert _record(
        store,
        track_id=3,
        frame_index=3,
        timestamp_ms=3_000,
        vector=[0.0, 1.0, 0.0],
        face_value=30,
    )
    store.flush()
    payload = candidate_review_payload(path)
    by_track = {row["track_id"]: row for row in payload["encounters"]}
    assert len(payload["profiles"]) == 3
    assert all(not profile["suggested_group"] for profile in payload["profiles"])
    assert by_track[1]["profile_size"] == 1
    assert payload["automatic_linking"] is False
    assert payload["grouping_role"] == "suggestion_only"


def test_review_actions_are_explicit_reversible_and_delete_pixels(tmp_path) -> None:
    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    for track_id, vector in (
        (1, [1.0, 0.0]),
        (2, [0.99, 0.05]),
        (3, [0.0, 1.0]),
    ):
        assert _record(
            store,
            track_id=track_id,
            frame_index=track_id,
            timestamp_ms=track_id * 1_000,
            vector=vector,
            face_value=track_id * 20,
        )
    store.flush()
    payload = candidate_review_payload(path)
    by_track = {row["track_id"]: row for row in payload["encounters"]}
    first = by_track[1]["encounter_id"]
    repeat = by_track[2]["encounter_id"]
    different = by_track[3]["encounter_id"]

    apply_candidate_review_action(path, "link", first, repeat)
    linked = candidate_review_payload(path)
    linked_by_id = {row["encounter_id"]: row for row in linked["encounters"]}
    assert linked_by_id[first]["profile_id"] == linked_by_id[repeat]["profile_id"]
    assert linked_by_id[first]["profile_size"] == 2

    apply_candidate_review_action(path, "cannot_link", first, different)
    separated = candidate_review_payload(path)
    separated_by_id = {row["encounter_id"]: row for row in separated["encounters"]}
    assert separated_by_id[first]["cannot_link_count"] == 1
    assert all(
        not {first, different}.issubset(profile["encounter_ids"])
        for profile in separated["profiles"]
    )

    with pytest.raises(ValueError, match="different-person"):
        apply_candidate_review_action(path, "link", repeat, different)

    apply_candidate_review_action(path, "allow_link", first, different)
    apply_candidate_review_action(path, "split", repeat)
    split = candidate_review_payload(path)
    split_by_id = {row["encounter_id"]: row for row in split["encounters"]}
    assert split_by_id[first]["profile_id"] != split_by_id[repeat]["profile_id"]

    capture_id = split_by_id[different]["captures"][0]["capture_id"]
    apply_candidate_review_action(path, "delete", different)
    assert candidate_face_image(path, capture_id) is None
    with sqlite3.connect(path) as database:
        assert database.execute(
            "SELECT COUNT(*) FROM captures WHERE encounter_id=?",
            (different,),
        ).fetchone()[0] == 0
        assert database.execute(
            "SELECT COUNT(*) FROM deleted_encounters WHERE encounter_id=?",
            (different,),
        ).fetchone()[0] == 1
        assert database.execute(
            "SELECT COUNT(*) FROM review_actions "
            "WHERE encounter_id=? OR other_encounter_id=?",
            (different, different),
        ).fetchone()[0] == 0


def test_corrupted_face_bytes_are_rejected_before_serving_or_promotion(tmp_path) -> None:
    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    for track_id in (1, 2):
        assert _record(
            store,
            track_id=track_id,
            frame_index=track_id,
            timestamp_ms=track_id * 1_000,
            vector=[1.0, track_id * 0.01],
            face_value=track_id * 30,
        )
    store.flush()
    review = candidate_review_payload(path)
    first, second = [item["encounter_id"] for item in review["encounters"]]
    capture_id = review["encounters"][0]["captures"][0]["capture_id"]
    apply_candidate_review_action(path, "link", first, second)

    with sqlite3.connect(path) as database:
        database.execute(
            "UPDATE captures SET face_png=? WHERE capture_id=?",
            (b"not-the-saved-face", capture_id),
        )
        database.commit()

    with pytest.raises(ValueError, match="integrity verification"):
        candidate_face_image(path, capture_id)
    with pytest.raises(ValueError, match="integrity verification"):
        candidate_profile_export(path, first)


def test_live_store_refreshes_external_delete_tombstone_without_pending_rows(tmp_path) -> None:
    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    assert _record(
        store,
        track_id=9,
        frame_index=1,
        timestamp_ms=1_000,
        vector=[1.0, 0.0],
        face_value=70,
    )
    store.flush()
    encounter_id = candidate_review_payload(path)["encounters"][0]["encounter_id"]
    apply_candidate_review_action(path, "delete", encounter_id)

    assert store.flush() == 0
    assert not _record(
        store,
        track_id=9,
        frame_index=2,
        timestamp_ms=3_000,
        vector=[1.0, 0.0],
        face_value=80,
    )


def test_review_ranking_ignores_incompatible_embedding_backend(tmp_path) -> None:
    path = tmp_path / "candidates.sqlite3"
    first = CandidateFaceStore(
        path,
        backend_id="adaface-one-rgb-v1",
        min_interval_seconds=0.0,
        max_captures=100,
        max_captures_per_encounter=3,
    )
    assert _record(
        first,
        track_id=1,
        frame_index=1,
        timestamp_ms=1_000,
        vector=[1.0, 0.0],
        face_value=10,
    )
    first.flush()
    first.close()

    second = CandidateFaceStore(
        path,
        backend_id="adaface-two-rgb-v1",
        min_interval_seconds=0.0,
        max_captures=100,
        max_captures_per_encounter=3,
    )
    assert _record(
        second,
        track_id=2,
        frame_index=2,
        timestamp_ms=2_000,
        vector=[1.0, 0.0, 0.0],
        face_value=20,
        run_id="run-2",
    )
    second.flush()

    payload = candidate_review_payload(path)
    assert len(payload["encounters"]) == 2
    assert len(payload["profiles"]) == 2
    assert all(len(profile["encounter_ids"]) == 1 for profile in payload["profiles"])


def test_reviewed_evidence_is_protected_when_retention_is_full(tmp_path) -> None:
    path = tmp_path / "candidates.sqlite3"
    store = CandidateFaceStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.0,
        max_captures=2,
        max_captures_per_encounter=1,
    )
    for track_id in (1, 2):
        assert _record(
            store,
            track_id=track_id,
            frame_index=track_id,
            timestamp_ms=track_id * 1_000,
            vector=[1.0, float(track_id) * 0.01],
            face_value=track_id * 20,
        )
    store.flush()
    ids = [
        encounter["encounter_id"]
        for encounter in candidate_review_payload(path)["encounters"]
    ]
    apply_candidate_review_action(path, "link", ids[0], ids[1])
    assert store.flush() == 0
    assert store.initial_capture_interval(3, 103, run_id="run-1", slot_id="A") is None

    assert not _record(
        store,
        track_id=3,
        frame_index=3,
        timestamp_ms=3_000,
        vector=[0.0, 1.0],
        face_value=60,
    )
    assert store.status()["skipped_capacity"] == 1
    assert {
        encounter["encounter_id"]
        for encounter in candidate_review_payload(path)["encounters"]
    } == set(ids)


def test_promotion_export_requires_review_and_preserves_bounded_source_faces(tmp_path) -> None:
    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    for track_id, base in ((1, 10), (2, 40)):
        for offset in range(3):
            assert _record(
                store,
                track_id=track_id,
                frame_index=track_id * 10 + offset,
                timestamp_ms=track_id * 10_000 + offset * 1_000,
                vector=[1.0, track_id * 0.01, offset * 0.01],
                face_value=base + offset,
            )
    store.flush()
    by_track = {
        encounter["track_id"]: encounter
        for encounter in candidate_review_payload(path)["encounters"]
    }
    first = by_track[1]["encounter_id"]
    second = by_track[2]["encounter_id"]
    with pytest.raises(ValueError, match="at least two encounters"):
        candidate_profile_export(path, first)

    apply_candidate_review_action(path, "link", first, second)
    exported = candidate_profile_export(path, first, max_samples=4)
    assert exported["backend_id"] == "adaface-test-rgb-v1"
    assert set(exported["encounter_ids"]) == {first, second}
    assert len(exported["samples"]) == 4
    assert {sample["encounter_id"] for sample in exported["samples"]}.issubset({first, second})
    assert all(sample["quality"]["quality_score"] > 0 for sample in exported["samples"])
    assert delete_candidate_profile(path, first) == 6
    with sqlite3.connect(path) as database:
        assert database.execute("SELECT COUNT(*) FROM captures").fetchone()[0] == 0
        assert database.execute("SELECT COUNT(*) FROM review_actions").fetchone()[0] == 0
        assert database.execute("SELECT COUNT(*) FROM deleted_encounters").fetchone()[0] == 2


@pytest.mark.parametrize("flush_before_replacement", [False, True])
def test_better_sample_replaces_only_a_nonseed_source(tmp_path, flush_before_replacement) -> None:
    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    for index in range(1, 4):
        assert _record(
            store, track_id=1, frame_index=index, timestamp_ms=index * 1000,
            vector=[1, 0], face_value=index * 10,
            quality_metrics={"laplacian_var": 10, "mean_luma": 20, "capture_view": "center"},
        )
    if flush_before_replacement:
        store.flush()
    assert _record(
        store, track_id=1, frame_index=4, timestamp_ms=4000,
        vector=[1, 0], face_value=80,
        quality_metrics={"laplacian_var": 120, "mean_luma": 135, "capture_view": "center"},
    )
    store.flush()
    with sqlite3.connect(path) as database:
        assert database.execute("SELECT frame_index FROM captures ORDER BY frame_index").fetchall() == [(1,), (2,), (4,)]
    assert store.status()["replaced"] == 1
    assert store.status()["encounters"] == 1
    assert store.status()["persisted"] == 3


def test_face_must_belong_to_its_tracked_body_before_seeding(tmp_path) -> None:
    store = _store(tmp_path / "candidates.sqlite3")
    # A background face above a foreground person's body must not become
    # that track's seed. A partially clipped face centered inside is valid.
    for face_bbox in ((10, 10, 90, 90), (10, 60, 90, 140), (10, 240, 90, 320), None):
        decision = _record(
            store, track_id=1, frame_index=1, timestamp_ms=1000,
            vector=[1, 0], face_value=40, track_bbox=(0, 110, 120, 280),
            face_bbox=face_bbox,
        )
        assert decision.status == "association"
    assert store.status()["pending"] == 0
    assert store.status()["skipped_ambiguous"] == 4
    for body in ((0, 0, math.inf, 100), (False, 0, 90, 90), (0, 0, None, 200)):
        assert _record(
            store, track_id=1, frame_index=1, timestamp_ms=1000,
            vector=[1, 0], face_value=40, track_bbox=body,
        ).status == "association"
    assert _record(
        store, track_id=1, frame_index=2, timestamp_ms=1001,
        vector=[0, 1], face_value=60, track_bbox=(0, 50, 120, 280),
    )
    store.close()
    assert store.status()["persisted"] == 1


@pytest.mark.parametrize("vector", [[0, 0], [float("nan"), 1], [float("inf"), 0]])
def test_bad_embedding_cannot_abort_or_seed_collection(tmp_path, vector) -> None:
    store = _store(tmp_path / "candidates.sqlite3")
    assert _record(
        store, track_id=1, frame_index=1, timestamp_ms=1000, vector=vector, face_value=40,
    ).status == "invalid_embedding"
    assert not store.status()["pending"]
    store.close()


def test_tracker_continuity_does_not_admit_a_contradictory_face(tmp_path) -> None:
    store = _store(tmp_path / "candidates.sqlite3")
    for index in (1, 2):
        assert _record(store, track_id=1, frame_index=index, timestamp_ms=index * 1000, vector=[1, 0], face_value=index * 10)
    assert not _record(store, track_id=1, frame_index=3, timestamp_ms=3000, vector=[0, 1], face_value=30)
    assert store.status()["skipped_inconsistent"] == 1


def test_store_owns_initial_collection_progress_and_deletion(tmp_path) -> None:
    path = tmp_path / "faces.sqlite3"
    store = _store(path)
    def interval(epoch=101):
        return store.initial_capture_interval(1, epoch, run_id="run-1", slot_id="A")
    assert interval() == 1
    assert not _record(store, track_id=1, frame_index=0, timestamp_ms=0,
                       vector=[1, 0], face_value=10, pad_status="spoof")
    assert interval() == 1
    for index in (1, 2):
        assert _record(store, track_id=1, frame_index=index, timestamp_ms=index*1000,
                       vector=[1, 0], face_value=index*20)
    assert interval() == 1
    assert _record(store, track_id=1, frame_index=3, timestamp_ms=3000,
                   vector=[1, 0], face_value=60)
    assert interval() is None
    assert interval(epoch=102) == 1
    store.flush()
    encounter = candidate_review_payload(path)["encounters"][0]["encounter_id"]
    apply_candidate_review_action(path, "delete", encounter)
    store.flush()
    assert interval() is None
    store.close()


@pytest.mark.parametrize("defect", ["small", "blurred", "dark", "washed_out", "edge"])
def test_unusable_pixels_cannot_become_an_immutable_seed(tmp_path, defect) -> None:
    store = _store(tmp_path / "faces.sqlite3")
    face = _face(80)
    metrics = {"laplacian_var": 1000, "mean_luma": 135}
    if defect == "small":
        metrics["min_face_side_px"] = 45
    elif defect == "blurred":
        face = cv2.GaussianBlur(face, (21, 21), 5)
    elif defect == "dark":
        face = (face * 0.1).astype(np.uint8)
    elif defect == "washed_out":
        face[:] = 255
    else:
        metrics["edge_touch_ratio"] = 0.01
    assert not _record(store, track_id=1, frame_index=1, timestamp_ms=1000,
                       vector=[1, 0], face_value=80, face=face, quality_metrics=metrics)
    assert store.status()["skipped_quality"] == 1
    assert store.status()["quality_rejections"]
    expected_defect = {"small": "Small native face", "blurred": "Low sharpness",
                       "dark": "Low light", "washed_out": "Clipped lighting", "edge": "Frame edge"}[defect]
    assert store.status()["quality_rejections"]["A"][expected_defect] == 1
    assert store.status()["pending"] == 0
    assert _record(store, track_id=1, frame_index=2, timestamp_ms=2000,
                   vector=[0, 1], face_value=80)
    store.close()


def test_saved_poor_quality_faces_cannot_be_promoted_or_suggest_a_group(tmp_path) -> None:
    path = tmp_path / "faces.sqlite3"
    store = _store(path)
    for index in (1, 2):
        assert _record(store, track_id=1, frame_index=index, timestamp_ms=index * 1000,
                       vector=[1, 0], face_value=index * 20)
        assert _record(store, track_id=2, frame_index=10 + index, timestamp_ms=10000 + index * 1000,
                       vector=[1, 0], face_value=60 + index * 20)
    store.close()
    with sqlite3.connect(path) as database, database:
        for capture_id, raw in database.execute("SELECT capture_id,quality_json FROM captures WHERE track_id=1").fetchall():
            metrics = json.loads(raw)
            metrics["aligned_min_half_luma"] = 5
            database.execute("UPDATE captures SET quality_json=? WHERE capture_id=?", (json.dumps(metrics), capture_id))
    report = candidate_review_payload(path)
    assert len(report["profiles"]) == 2
    profile = next(profile for profile in report["profiles"] if profile["usable_capture_count"] == 0)
    assert profile["ready_to_review"] is False
    assert profile["coverage_complete"] is False
    assert profile["usable_capture_count"] == 0
    assert report["review_store"]["captures"] == 4
    with pytest.raises(ValueError, match="fail capture quality"):
        candidate_profile_export(path, profile["encounter_id"], confirmed_encounter_ids=profile["encounter_ids"])


def test_naming_uses_only_the_operator_confirmed_source_snapshot(tmp_path) -> None:
    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    for index in (1, 2):
        assert _record(store, track_id=1, frame_index=index, timestamp_ms=index * 1000, vector=[1, 0], face_value=index * 10)
    store.flush()
    encounter = candidate_review_payload(path)["encounters"][0]
    identifier = encounter["encounter_id"]
    source_ids = [capture["capture_id"] for capture in encounter["captures"]]
    profile = candidate_profile_export(path, identifier, confirmed_encounter_ids=[identifier], capture_ids=source_ids)
    assert len(profile["samples"]) == 2
    with pytest.raises(ValueError, match="samples changed"):
        candidate_profile_export(path, identifier, confirmed_encounter_ids=[identifier], capture_ids=[*source_ids, "stale-source"])


def test_persisted_lifecycle_naming_requires_its_exact_sources_without_using_review_labels(tmp_path) -> None:
    path = tmp_path / "candidate_faces.sqlite3"
    registry = tmp_path / "enrollment_registry.json"
    _write_registry(registry, [])
    store = CandidateFaceStore(
        path,
        backend_id="adaface-test-rgb-v1",
        lifecycle_refresh_seconds=0.0,
        min_interval_seconds=0.0,
        max_captures=100,
        max_captures_per_encounter=3,
    )
    for track, indices in ((1, (1, 2)), (2, (1, 2, 3))):
        for index in indices:
            assert _record(
                store,
                track_id=track,
                frame_index=track * 10 + index,
                timestamp_ms=track * 10000 + index * 1000,
                vector=[1.0, 0.0],
                face_value=40 + track * 10 + index,
            )
    store.flush()
    report = candidate_review_payload(path)
    assert report["lifecycle"]["persisted"] is True
    profile = report["lifecycle_profiles"][0]
    assert profile["lifecycle_state"] == "locked"
    members = profile["encounter_ids"]
    assert len(members) == 2
    source_ids = [
        capture["capture_id"]
        for encounter in report["encounters"]
        if encounter["encounter_id"] in members
        for capture in encounter["captures"]
        if capture["eligible"]
    ]

    apply_candidate_review_action(path, "cannot_link", members[0], members[1])
    options = dict(
        confirmed_encounter_ids=members,
        lifecycle_profile_id=profile["profile_id"],
        registry_path=registry,
    )
    exported = candidate_profile_export(path, members[0], capture_ids=source_ids, **options)
    assert exported["profile_id"] == profile["profile_id"]
    assert set(exported["encounter_ids"]) == set(members)
    assert len(exported["reviewed_source_sha256s"]) == len(source_ids)

    with pytest.raises(ValueError, match="source faces changed"):
        candidate_profile_export(path, members[0], capture_ids=source_ids[:-1], **options)

    _write_registry(registry, [[1.0, 0.0]])
    with pytest.raises(ValueError, match="lifecycle state changed"):
        candidate_profile_export(path, members[0], capture_ids=source_ids, **options)

    # Same count, IDs and last row. The second encounter no longer belongs.
    _write_registry(registry, [])
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE captures SET embedding=? WHERE encounter_id=?",
                   (np.array([0, 1], dtype="<f4").tobytes(), members[1]))
    with pytest.raises(ValueError, match="lifecycle state changed"):
        candidate_profile_export(path, members[0], capture_ids=source_ids, **options)
    assert len(candidate_review_payload(path)["lifecycle_profiles"]) == 2
    store.close()


@pytest.mark.parametrize("legacy_mismatch", [False, True])
def test_automatic_naming_uses_the_same_identity_evidence_as_routing(tmp_path, legacy_mismatch) -> None:
    path = tmp_path / "candidate_faces.sqlite3"
    registry = tmp_path / "enrollment_registry.json"
    _write_registry(registry, [])
    store = CandidateFaceStore(
        path, backend_id="adaface-test-rgb-v1",
        lifecycle_refresh_seconds=0, min_interval_seconds=0,
        max_captures=100, max_captures_per_encounter=5,
    )
    # The third view passes the 0.50 storage gate but not the 0.60
    # chronological seed check. The fourth has a low norm or
    # is legacy evidence assigned to the wrong tracked body.
    for index, (view, similarity) in enumerate(
        [("center", 1), ("center", 1), ("left", 0.55), ("right", 1)], start=1,
    ):
        assert _record(
            store, track_id=1, frame_index=index, timestamp_ms=index * 1000,
            vector=[similarity, math.sqrt(1 - similarity ** 2)],
            face_value=30 + index * 15, quality_metrics={"capture_view": view},
        )
    store.close()
    with closing(sqlite3.connect(path)) as db:
        if legacy_mismatch:
            db.execute("UPDATE captures SET track_bbox_json='[0,110,120,280]' WHERE frame_index=4")
        else:
            db.execute("UPDATE captures SET embedding_norm=19 WHERE frame_index=4")
        db.commit()
    # Recompute from the saved gallery, not from the writer's queue.
    reopened = CandidateFaceStore(path, backend_id="adaface-test-rgb-v1")
    reopened.close()
    report = candidate_review_payload(path)
    [profile] = report["lifecycle_profiles"]
    [encounter] = report["encounters"]
    captures = encounter["captures"]
    source_ids = [c["capture_id"] for c in captures[:2]]
    all_ids = [c["capture_id"] for c in captures]
    assert len(captures) == 4 and all(c["eligible"] for c in captures)
    assert profile["usable_capture_count"] == 2
    assert set(profile["selected_capture_ids"]) == set(source_ids)
    assert all(slot["capture_id"] is None for slot in profile["slots"] if slot["view"] != "center")
    assert not profile["coverage_complete"]
    options = dict(
        confirmed_encounter_ids=profile["encounter_ids"],
        lifecycle_profile_id=profile["profile_id"], registry_path=registry,
    )
    with pytest.raises(ValueError, match="source faces changed"):
        candidate_profile_export(path, profile["encounter_id"], capture_ids=source_ids, **options)
    automatic = candidate_profile_export(path, profile["encounter_id"], capture_ids=all_ids, **options)
    assert {sample["capture_id"] for sample in automatic["samples"]} == set(source_ids)
    # The operator still reviews and confirms the full displayed snapshot.
    assert len(automatic["reviewed_source_sha256s"]) == len(all_ids)
    manual = candidate_profile_export(
        path, profile["encounter_id"], confirmed_encounter_ids=profile["encounter_ids"],
        capture_ids=all_ids,
    )
    assert len(manual["samples"]) == 4


def test_naming_receipts_cover_exact_reviewed_sources_beyond_export_limit(tmp_path) -> None:
    path = tmp_path / "faces.sqlite3"
    store = _store(path)
    for track in (1, 2, 3):
        for index in (1, 2):
            assert _record(store, track_id=track, frame_index=track * 10 + index,
                           timestamp_ms=track * 10000 + index * 1000,
                           vector=[1, 0], face_value=track * 20 + index)
    store.flush()
    encounters = candidate_review_payload(path)["encounters"]
    members = [row["encounter_id"] for row in encounters]
    source_ids = [capture["capture_id"] for row in encounters for capture in row["captures"]]
    exported = candidate_profile_export(path, members[0], confirmed_encounter_ids=members, capture_ids=source_ids)
    assert len(exported["samples"]) == 5
    assert len(exported["reviewed_source_sha256s"]) == 6
    legacy = candidate_profile_export(path, members[0], confirmed_encounter_ids=members)
    assert len(legacy["reviewed_source_sha256s"]) == 5
    assert _record(store, track_id=3, frame_index=33, timestamp_ms=33000, vector=[1, 0], face_value=83)
    store.flush()
    publication = {"backend_id": store.backend_id, "source_session_id": "published-session",
                   "source_media_manifest_hash": "a" * 64,
                   "reviewed_source_sha256s": exported["reviewed_source_sha256s"]}
    record_source_confirmations(path, publication)
    with sqlite3.connect(path) as database:
        database.execute("CREATE TRIGGER fail_release BEFORE DELETE ON captures BEGIN SELECT RAISE(ABORT,'release failed'); END")
    with pytest.raises(sqlite3.IntegrityError, match="release failed"):
        delete_candidate_profile(path, members[0], confirmed_encounter_ids=members)
    with sqlite3.connect(path) as database:
        assert len(read_source_confirmations(database)) == 6
        assert database.execute("SELECT COUNT(*) FROM captures").fetchone()[0] == 7
        database.execute("DROP TRIGGER fail_release")
    record_source_confirmations(path, publication)
    assert delete_candidate_profile(path, members[0], confirmed_encounter_ids=members) == 7
    assert delete_candidate_profile(path, members[0], confirmed_encounter_ids=members) == 0
    with sqlite3.connect(path) as database:
        receipts = read_source_confirmations(database)
    assert {row["source_face_sha256"] for row in receipts} == set(exported["reviewed_source_sha256s"])
    assert len(receipts) == 6
    assert all(set(row) == {"backend_id", "source_face_sha256", "source_session_id",
                            "source_media_manifest_hash", "confirmed_at"} for row in receipts)
    store.close()


def test_unexported_but_reviewed_pixels_need_integrity_verification(tmp_path) -> None:
    path = tmp_path / "faces.sqlite3"
    store = _store(path)
    for track in (1, 2, 3):
        for index in (1, 2):
            assert _record(store, track_id=track, frame_index=track * 10 + index,
                           timestamp_ms=track * 10000 + index * 1000,
                           vector=[1, 0], face_value=track * 20 + index)
    store.close()
    encounters = candidate_review_payload(path)["encounters"]
    members = [row["encounter_id"] for row in encounters]
    ids = [capture["capture_id"] for row in encounters for capture in row["captures"]]
    exported = candidate_profile_export(path, members[0], confirmed_encounter_ids=members, capture_ids=ids)
    unexported = next(identifier for identifier in ids if identifier not in {sample["capture_id"] for sample in exported["samples"]})
    with sqlite3.connect(path) as database:
        database.execute("UPDATE captures SET face_png=? WHERE capture_id=?", (b"corrupt", unexported))
    with pytest.raises(ValueError, match="integrity verification"):
        candidate_profile_export(path, members[0], confirmed_encounter_ids=members, capture_ids=ids)


def test_separation_undoes_reviewed_links_and_blocks_future_suggestions(tmp_path) -> None:
    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    for track in (1, 2):
        for index in (1, 2):
            assert _record(store, track_id=track, frame_index=track * 10 + index, timestamp_ms=track * 10000 + index * 1000, vector=[1, 0], face_value=track * 30 + index)
    store.flush()
    identifiers = [row["encounter_id"] for row in candidate_review_payload(path)["encounters"]]
    apply_candidate_review_action(path, "link", *identifiers)
    apply_candidate_review_action(path, "separate", *identifiers)
    report = candidate_review_payload(path)
    assert report["review_store"]["profiles"] == 2
    assert len(report["profiles"]) == 2
    assert report["review_store"]["cannot_link_pairs"] == 1


def test_pending_capture_cannot_recreate_an_externally_deleted_encounter(tmp_path) -> None:
    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    assert _record(store, track_id=1, frame_index=1, timestamp_ms=1000, vector=[1, 0], face_value=10)
    store.flush()
    identifier = candidate_review_payload(path)["encounters"][0]["encounter_id"]
    assert _record(store, track_id=1, frame_index=2, timestamp_ms=2000, vector=[1, 0], face_value=20)
    apply_candidate_review_action(path, "delete", identifier)
    store.flush()
    assert candidate_review_payload(path)["review_store"]["captures"] == 0
    assert store.status()["pending"] == 0


def test_candidate_audit_uses_independent_cross_visit_labels_only(tmp_path) -> None:
    from pipeline.recognition.pilot_gallery_eval import candidate_diagnostics

    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    for track, vector in ((1, [1, 0]), (2, [1, 0]), (3, [0, 1])):
        for index in (1, 2):
            assert _record(store, track_id=track, frame_index=track * 10 + index, timestamp_ms=track * 10000 + index * 1000, vector=vector, face_value=track * 30 + index)
    store.flush()
    report = candidate_review_payload(path)
    labels = tmp_path / "private-labels.jsonl"
    labels.write_text("\n".join(json.dumps({
        "encounter_id": encounter["encounter_id"],
        "person_id": "private-person-one" if encounter["track_id"] in (1, 2) else "private-person-two",
        "visit_id": "return" if encounter["track_id"] == 2 else "first",
        "reviewed": True,
        "source_face_sha256": [capture["face_sha256"] for capture in encounter["captures"]],
    }) for encounter in report["encounters"]), encoding="utf-8")
    audit = candidate_diagnostics(path, labels)
    assert audit["independent_cross_visit_pairs"] == {"correct_return_pairs": 1, "correct_separations": 2}
    assert audit["labelled_visits"] == 3
    assert audit["labelled_people"] == 2
    assert audit["profiles_with_conflicting_reviewed_people"] == 0
    assert audit["reviewed_people_split_across_profiles"] == 0
    assert audit["fully_reviewed_automatic_profiles"] == 2
    assert audit["partly_reviewed_automatic_profiles"] == 0
    assert audit["fully_reviewed_pure_ready_profiles"] == 2
    assert audit["reviewed_pair_join_precision"] == 1
    assert audit["reviewed_cross_visit_pair_recall"] == 1
    assert "private-person" not in str(audit)
    assert audit["identity_accuracy_established"] is False

    failures = tmp_path / "failure-labels.jsonl"
    failures.write_text("\n".join(json.dumps({
        "encounter_id": encounter["encounter_id"],
        "person_id": "one" if encounter["track_id"] in (1, 3) else "two",
        "visit_id": "return" if encounter["track_id"] == 3 else "first",
        "reviewed": True,
        "source_face_sha256": [capture["face_sha256"] for capture in encounter["captures"]],
    }) for encounter in report["encounters"]), encoding="utf-8")
    failed = candidate_diagnostics(path, failures)
    assert failed["independent_cross_visit_pairs"] == {
        "wrong_person_joins": 1, "missed_return_pairs": 1, "correct_separations": 1,
    }
    assert failed["profiles_with_conflicting_reviewed_people"] == 1
    assert failed["reviewed_people_split_across_profiles"] == 1
    assert failed["reviewed_pair_join_precision"] == 0
    assert failed["reviewed_cross_visit_pair_recall"] == 0

    original_labels = labels.read_text(encoding="utf-8").splitlines()
    partial = tmp_path / "partial.jsonl"
    unbound = json.loads(original_labels[0])
    del unbound["source_face_sha256"]
    partial.write_text(json.dumps(unbound), encoding="utf-8")
    with pytest.raises(ValueError, match="source images"):
        candidate_diagnostics(path, partial)
    partial.write_text(next(line for line in original_labels if json.loads(line)["encounter_id"] ==
                            next(row["encounter_id"] for row in report["encounters"] if row["track_id"] == 1)), encoding="utf-8")
    incomplete = candidate_diagnostics(path, partial)
    assert incomplete["partly_reviewed_automatic_profiles"] == 1
    assert incomplete["fully_reviewed_pure_ready_profiles"] == 0
    assert incomplete["reviewed_pair_join_precision"] is None

    mixed_labels = [json.loads(line) for line in original_labels]
    mixed_labels[0] = {"encounter_id": mixed_labels[0]["encounter_id"], "mixed": True, "reviewed": True,
                       "source_face_sha256": mixed_labels[0]["source_face_sha256"]}
    partial.write_text("\n".join(json.dumps(row) for row in mixed_labels), encoding="utf-8")
    assert candidate_diagnostics(path, partial)["independently_mixed_encounters"] == 1
    mixed_labels[0]["source_face_sha256"] = ["changed-pixels"]
    partial.write_text("\n".join(json.dumps(row) for row in mixed_labels), encoding="utf-8")
    with pytest.raises(ValueError, match="source images changed"):
        candidate_diagnostics(path, partial)

    identifiers = {row["track_id"]: row["encounter_id"] for row in report["encounters"]}
    apply_candidate_review_action(path, "link", identifiers[1], identifiers[3],
                                 confirmed_encounter_ids=list(identifiers.values()))
    assert len(candidate_review_payload(path)["profiles"]) == 1
    assert candidate_diagnostics(path, labels) == audit
    assert candidate_diagnostics(path, failures) == failed

    missing = {"encounter_id": "not-retained", "person_id": "private-missing",
               "visit_id": "first", "reviewed": True, "source_face_sha256": ["a" * 64]}
    with labels.open("a", encoding="utf-8") as stream:
        stream.write("\n" + json.dumps(missing))
    assert candidate_diagnostics(path, labels)["labels_without_current_sources"] == 1
    with labels.open("a", encoding="utf-8") as stream:
        stream.write("\n" + json.dumps({**missing, "person_id": "conflicting-label"}))
    with pytest.raises(ValueError, match="conflicting identity truth"):
        candidate_diagnostics(path, labels)

    labels.write_text("\n".join(original_labels), encoding="utf-8")
    assert _record(store, track_id=1, frame_index=13, timestamp_ms=13000,
                   vector=[1, 0], face_value=33, quality_metrics={"capture_view": "left"})
    store.flush()
    with pytest.raises(ValueError, match="source images changed"):
        candidate_diagnostics(path, labels)
    store.close()


@pytest.mark.parametrize("mixed_within_encounter", [False, True])
def test_crop_label_packet_scores_current_groups_without_inventing_visits(tmp_path, mixed_within_encounter) -> None:
    import hashlib
    from pipeline.recognition.candidate_gallery import _capture_rows
    from pipeline.recognition.pilot_gallery_eval import candidate_diagnostics

    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    for track in (1, 2):
        for index in (1, 2):
            assert _record(store, track_id=track, frame_index=track * 10 + index,
                           timestamp_ms=track * 10000 + index * 1000,
                           vector=[1, 0], face_value=track * 30 + index)
    store.flush()
    with sqlite3.connect(path) as database:
        database.row_factory = sqlite3.Row
        rows = _capture_rows(database)
    packet = tmp_path / "packet"
    packet.mkdir()
    frozen = tmp_path / "frozen-items.json"
    items = [{"item_id": row["capture_id"], "source_sha256": row["face_sha256"],
              "group_id": f"frozen-track-{row['track_id']}"} for row in rows]
    frozen.write_text(json.dumps(items), encoding="utf-8")
    manifest = packet / "manifest.json"
    manifest.write_text(json.dumps({"version": 1, "items": items,
        "sources": {"../frozen-items.json": hashlib.sha256(frozen.read_bytes()).hexdigest()}}), encoding="utf-8")
    (packet / "labels.jsonl").write_text("".join(json.dumps({
        "item_id": row["capture_id"], "source_sha256": row["face_sha256"],
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "label": f"person-{2 if mixed_within_encounter and row['frame_index'] == 12 else row['track_id']}",
    }) + "\n" for row in rows), encoding="utf-8")
    before = path.read_bytes()
    audit = candidate_diagnostics(path, crop_labels=packet)
    assert audit["profiles"] == 1
    assert audit["labelled_visits"] == 0
    assert audit["reviewed_cross_visit_pair_recall"] is None
    assert audit["identity_accuracy_established"] is False
    assert len(audit["supplied_crop_label_audit"]["mixed_groups"]) == 1
    assert audit["supplied_crop_label_audit"]["assignment_basis"] == "current_predictions"
    expected_mixed = [{"encounter_id": str(rows[0]["encounter_id"]),
                       "labels": ["person-1", "person-2"], "unresolved_items": 0}] if mixed_within_encounter else []
    assert audit["supplied_crop_label_audit"]["mixed_encounters"] == expected_mixed
    assert path.read_bytes() == before
    store.close()


def test_human_review_packet_freezes_all_exact_pixels_and_resumes_without_source_store(tmp_path) -> None:
    import hashlib
    from pipeline.recognition.label_audit import prepare_review, audit_labels

    source = tmp_path / "candidates.sqlite3"
    store = _store(source)
    for track in (1, 2):
        for index in (1, 2):
            assert _record(store, track_id=track, frame_index=track * 10 + index,
                           timestamp_ms=track * 10000 + index * 1000,
                           vector=[1, 0] if track == 1 else [0, 1], face_value=track * 30 + index)
    store.close()
    before = source.read_bytes()
    packet = tmp_path / "human-review"
    result = prepare_review(source, packet)
    assert result["crops"] == 4 and result["groups"] == 2
    assert source.read_bytes() == before
    with closing(sqlite3.connect(source)) as database:
        saved = dict(database.execute("SELECT capture_id,face_png FROM captures"))
    display = json.loads((packet / "review-index.json").read_bytes())
    draft = json.loads((packet / "answers.json").read_bytes())
    assert draft["manifest_sha256"] == result["manifest_sha256"]
    assert draft["human_attestation"] is False
    assert len(draft["decisions"]) == 4
    assert all(row["status"] == "pending" and row["label"] is None for row in draft["decisions"])
    for item in (item for group in display["groups"] for item in group["items"]):
        assert (packet / item["image"]).read_bytes() == saved[item["item_id"]]
        assert hashlib.sha256(saved[item["item_id"]]).hexdigest() == item["source_sha256"]
    with pytest.raises(ValueError, match="already exists"):
        prepare_review(source, packet)
    source.unlink()
    audit = audit_labels(packet)
    assert audit["review_status"] == "unreviewed"
    assert audit["labeled_items"] == 0 and len(audit["pending_items"]) == 4
    assert audit["label_evidence"]["human_review_attested"] is False
    image = packet / display["groups"][0]["items"][0]["image"]
    image.write_bytes(b"changed pixels")
    with pytest.raises(ValueError, match="source file changed"):
        audit_labels(packet)


def test_review_batches_do_not_reveal_automatic_identity_joins(tmp_path) -> None:
    from pipeline.recognition.label_audit import prepare_review

    source = tmp_path / "candidates.sqlite3"
    store = _store(source)
    for track in (1, 2):
        for index in (1, 2):
            assert _record(store, track_id=track, frame_index=track * 10 + index,
                           timestamp_ms=track * 10000 + index * 1000,
                           vector=[1, 0], face_value=track * 30 + index)
    store.close()
    packet = tmp_path / "review"
    result = prepare_review(source, packet)
    assert result["groups"] == 2 and result["batches"] == 2
    manifest = json.loads((packet / "manifest.json").read_bytes())
    assert manifest["grouping_basis"] == "source_encounters"
    assert len({item["group_id"] for item in manifest["items"]}) == 2
    display = json.loads((packet / "review-index.json").read_bytes())
    assert [group["code"] for group in display["groups"]] == ["B001", "B002"]
    assert all(len({item["encounter_id"] for item in group["items"]}) == 1 for group in display["groups"])
    assert all(item["quality"] is None for item in json.loads((packet / "answers.json").read_bytes())["decisions"])


def test_capture_progress_counts_distinct_eligible_pixels_not_rows_or_people(tmp_path) -> None:
    from pipeline.recognition.pilot_gallery_eval import candidate_diagnostics

    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    for track, pixels in ((1, (61, 61)), (2, (71, 72)), (3, (81,))):
        for index, value in enumerate(pixels, 1):
            assert _record(store, track_id=track, frame_index=track * 10 + index,
                           timestamp_ms=track * 10000 + index * 1000,
                           vector=[1, 0], face_value=value)
    store.flush()
    with sqlite3.connect(path) as database:
        database.execute("UPDATE captures SET quality_json='{}' WHERE track_id=3")
    before = path.read_bytes()
    audit = candidate_diagnostics(path)
    assert audit["captures"] == 5
    assert audit["distinct_eligible_sources_per_encounter"] == {0: 1, 1: 1, 2: 1}
    assert audit["profiles_with_eligible_captures"] == 2
    assert audit["profiles_ready_to_review"] == 1
    assert audit["grouping_decisions"]["admission_counts"] == {
        "insufficient_distinct_sources": 1, "no_compatible_root": 1, "ineligible_source": 1,
    }
    assert audit["grouping_decisions"]["recheck_counts"] == {}
    assert len(audit["grouping_decisions"]["components"]) == 3
    assert audit["reviewed_cross_visit_pair_recall"] is None
    assert path.read_bytes() == before


def test_candidate_audit_does_not_create_a_missing_database(tmp_path) -> None:
    from pipeline.recognition.pilot_gallery_eval import candidate_diagnostics

    missing = tmp_path / "missing.sqlite3"
    with pytest.raises(sqlite3.OperationalError):
        candidate_diagnostics(missing)
    assert not missing.exists()


def test_candidate_return_replay_does_not_use_future_visits_or_repairs(tmp_path) -> None:
    from pipeline.recognition.pilot_gallery_eval import candidate_diagnostics

    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    for track in (1, 2, 3, 4):
        for index in (1, 2):
            assert _record(store, track_id=track, frame_index=track * 10 + index,
                           timestamp_ms=track * 10000 + index * 1000,
                           vector=[1, 0], face_value=50 + track * 5 + index)
    store.flush()
    report = candidate_review_payload(path)
    labels = tmp_path / "labels.jsonl"
    labels.write_text("\n".join(json.dumps({
        "encounter_id": row["encounter_id"], "reviewed": True,
        "person_id": "P1" if row["track_id"] < 4 else "P2",
        "visit_id": str(row["track_id"]),
        "source_face_sha256": [capture["face_sha256"] for capture in row["captures"]],
    }) for row in report["encounters"]), encoding="utf-8")
    audit = candidate_diagnostics(path, labels)
    replay = audit["chronological_retained_source_replay"]
    assert audit["profiles_with_conflicting_reviewed_people"] == 1
    assert replay["captured_return_visits"] == 2
    assert replay["correct_return_visit_fraction"] == 1
    assert replay["pure_useful_fraction_by_third_visit"] == 1
    assert replay["failure_cases"] == [{
        "encounter_ids": [row["encounter_id"] for row in report["encounters"] if row["track_id"] == 4],
        "retained_source_prefix": 8, "reason": "wrong_person_first_visit",
    }]
    identifiers = {row["track_id"]: row["encounter_id"] for row in report["encounters"]}
    apply_candidate_review_action(path, "cannot_link", identifiers[1], identifiers[4])
    assert candidate_diagnostics(path, labels) == audit


def test_retention_cannot_turn_an_admitted_member_into_an_identity_bridge(tmp_path) -> None:
    path = tmp_path / "faces.sqlite3"
    store = CandidateFaceStore(path, backend_id="adaface-test-rgb-v1",
                               min_interval_seconds=1, max_captures=6,
                               max_captures_per_encounter=2)
    for track, angle in ((1, 0), (2, 30), (3, 80)):
        for index in (1, 2):
            radians = math.radians(angle + index - 1)
            assert _record(store, track_id=track, frame_index=track * 10 + index,
                           timestamp_ms=track * 10000 + index * 1000,
                           vector=[math.cos(radians), math.sin(radians)], face_value=track * 30 + index)
    store.flush()
    with closing(sqlite3.connect(path)) as database:
        database.execute("UPDATE captures SET created_at=timestamp_ms/1000")
        database.commit()
    before = candidate_review_payload(path)
    assert sorted(len(profile["encounter_ids"]) for profile in before["profiles"]) == [1, 2]
    expected = {row["encounter_id"] for row in before["encounters"] if row["track_id"] == 3}

    for index in (1, 2):
        radians = math.radians(180 + index - 1)
        assert _record(store, track_id=4, frame_index=40 + index, timestamp_ms=40000 + index * 1000,
                       vector=[math.cos(radians), math.sin(radians)], face_value=120 + index)
    store.flush()
    after = candidate_review_payload(path)
    expected.update(row["encounter_id"] for row in after["encounters"] if row["track_id"] == 4)
    assert {row["encounter_id"] for row in after["encounters"]} == expected
    assert all(len(profile["encounter_ids"]) == 1 for profile in after["profiles"])
    assert store.status()["persisted"] <= 6
    store.close()


def test_retention_leaves_room_for_new_visits_without_repeated_eviction(tmp_path) -> None:
    path = tmp_path / "faces.sqlite3"
    store = CandidateFaceStore(path, backend_id="adaface-test-rgb-v1",
                               min_interval_seconds=1, max_captures=20,
                               max_captures_per_encounter=2)

    def visit(track):
        for index in (1, 2):
            assert _record(store, track_id=track, frame_index=track * 10 + index,
                           timestamp_ms=track * 10000 + index * 1000,
                           vector=np.eye(12, dtype=np.float32)[track - 1].tolist(),
                           face_value=60 + track + index)

    for track in range(1, 11):
        visit(track)
    store.flush()
    visit(11)
    store.flush()
    first = candidate_review_payload(path)
    assert first["review_store"]["captures"] == 18
    assert all(row["track_id"] not in (1, 2) for row in first["encounters"])
    retained = {row["encounter_id"] for row in first["encounters"]}
    visit(12)
    store.flush()
    after = candidate_review_payload(path)
    assert after["review_store"]["captures"] == 20
    assert retained <= {row["encounter_id"] for row in after["encounters"]}
    assert all(row["capture_count"] == 2 for row in after["encounters"])


def test_retention_preserves_possible_half_lifecycle_root_and_lock_evidence(tmp_path) -> None:
    path = tmp_path / "faces.sqlite3"
    store = CandidateFaceStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.0,
        max_captures=8,
        max_captures_per_encounter=3,
    )

    for index in (1, 2, 3):
        assert _record(
            store,
            track_id=1,
            frame_index=index,
            timestamp_ms=index * 1000,
            vector=[1.0, 0.0],
            face_value=50 + index,
        )
    assert _record(
        store,
        track_id=2,
        frame_index=20,
        timestamp_ms=4000,
        vector=[0.5, math.sqrt(0.75)],
        face_value=60,
    )
    for track in (3, 4, 5, 6):
        angle = math.radians(80 + track * 10)
        assert _record(
            store,
            track_id=track,
            frame_index=track * 10,
            timestamp_ms=(track + 2) * 1000,
            vector=[math.cos(angle), math.sin(angle)],
            face_value=60 + track,
        )
    store.flush()
    before = candidate_review_payload(path)
    protected = {
        row["track_id"]: row["encounter_id"]
        for row in before["encounters"]
        if row["track_id"] in (1, 2)
    }
    assert set(protected) == {1, 2}
    with sqlite3.connect(path) as database:
        database.execute("UPDATE captures SET created_at=timestamp_ms/1000")
        database.commit()

    assert _record(
        store,
        track_id=7,
        frame_index=70,
        timestamp_ms=9000,
        vector=[-1.0, 0.0],
        face_value=77,
    )
    store.flush()

    after = candidate_review_payload(path)
    remaining = {row["encounter_id"] for row in after["encounters"]}
    assert protected[1] in remaining
    assert protected[2] in remaining
    assert after["review_store"]["captures"] <= 8
    store.close()


def test_writer_reuses_unchanged_samples_but_observes_external_edits(tmp_path, monkeypatch) -> None:
    from pipeline.recognition import candidate_gallery

    path = tmp_path / "faces.sqlite3"
    store = CandidateFaceStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=1.0,
        max_captures=100,
        max_captures_per_encounter=4,
    )
    for index, view in enumerate(("center", "left", "right"), start=1):
        assert _record(store, track_id=1, frame_index=index, timestamp_ms=index * 1000,
                       vector=[1, 0], face_value=60 + index,
                       quality_metrics={"capture_view": view})
    store.flush()
    assert store.initial_capture_interval(1, 101, run_id="run-1", slot_id="A") is None
    with closing(sqlite3.connect(path)) as db:
        originals = {row[0] for row in db.execute("SELECT capture_id FROM captures")}
    measured = []
    original_quality = candidate_gallery.capture_quality

    def quality(row):
        measured.append(row["capture_id"])
        return original_quality(row)

    monkeypatch.setattr(candidate_gallery, "capture_quality", quality)
    assert _record(store, track_id=2, frame_index=20, timestamp_ms=10000, vector=[0, 1], face_value=70)
    store.flush()
    assert not originals.intersection(measured)
    with closing(sqlite3.connect(path)) as db:
        identifier, raw = db.execute("SELECT capture_id,quality_json FROM captures ORDER BY rowid LIMIT 1").fetchone()
        metrics = json.loads(raw)
        metrics["aligned_laplacian_var"] = 0
        db.execute("UPDATE captures SET quality_json=?,embedding=? WHERE capture_id=?",
                   (json.dumps(metrics), np.array([0, 1], dtype="<f4").tobytes(), identifier))
        db.commit()
    store.flush()
    assert identifier in measured
    assert store.initial_capture_interval(1, 101, run_id="run-1", slot_id="A") == 1
    assert not _record(store, track_id=1, frame_index=30, timestamp_ms=20000, vector=[1, 0], face_value=80)
    assert store.status()["skipped_inconsistent"] == 1


def test_same_person_review_combines_every_confirmed_profile_member_atomically(tmp_path) -> None:
    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    for track in range(1, 5):
        for index in (1, 2):
            assert _record(store, track_id=track, frame_index=track * 10 + index,
                           timestamp_ms=track * 10000 + index * 1000,
                           vector=[1, 0] if track <= 2 else [0, 1], face_value=track * 30 + index)
    store.flush()
    report = candidate_review_payload(path)
    assert len(report["profiles"]) == 2
    identifiers = [row["encounter_id"] for row in report["encounters"]]
    apply_candidate_review_action(path, "link", *identifiers[:2], confirmed_encounter_ids=identifiers)
    report = candidate_review_payload(path)
    assert len(report["profiles"]) == 1
    assert set(report["profiles"][0]["encounter_ids"]) == set(identifiers)
    assert report["review_store"]["linked_profiles"] == 1


def test_same_person_review_rejects_a_conflicting_member_without_partial_links(tmp_path) -> None:
    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    for track in range(1, 5):
        assert _record(store, track_id=track, frame_index=track, timestamp_ms=track * 10000,
                       vector=[1, 0], face_value=track * 30)
    store.flush()
    identifiers = [row["encounter_id"] for row in candidate_review_payload(path)["encounters"]]
    apply_candidate_review_action(path, "cannot_link", *identifiers[-2:])
    with pytest.raises(ValueError, match="different-person"):
        apply_candidate_review_action(path, "link", *identifiers[:2], confirmed_encounter_ids=identifiers)
    report = candidate_review_payload(path)
    assert report["review_store"]["review_actions"] == 1
    assert report["review_store"]["linked_profiles"] == 0


def test_retention_uses_exact_lifecycle_protection_when_registry_is_available(tmp_path) -> None:
    registry_path = tmp_path / "enrollment_registry.json"
    _write_registry(registry_path, [[1.0, 0.0, 0.0]])
    path = tmp_path / "candidate_faces.sqlite3"
    store = CandidateFaceStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.0,
        max_captures=6,
        max_captures_per_encounter=3,
        registry_path=registry_path,
    )
    for index in (1, 2, 3):
        assert _record(
            store,
            track_id=1,
            frame_index=index,
            timestamp_ms=index * 1000,
            vector=[1.0, 0.0, 0.0],
            face_value=50 + index,
        )
    for index in (1, 2):
        assert _record(
            store,
            track_id=2,
            frame_index=10 + index,
            timestamp_ms=10000 + index * 1000,
            vector=[0.0, 1.0, 0.0],
            face_value=70 + index,
        )
    store.flush(force_lifecycle=True)
    assert store.status()["protected_encounters"] == 1
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE captures SET created_at=timestamp_ms/1000")
        db.commit()

    for index in (1, 2):
        assert _record(
            store,
            track_id=3,
            frame_index=20 + index,
            timestamp_ms=20000 + index * 1000,
            vector=[0.0, 0.0, 1.0],
            face_value=90 + index,
        )
    store.flush(force_lifecycle=True)
    report = candidate_review_payload(path, registry_path=registry_path)
    remaining_tracks = {row["track_id"] for row in report["encounters"]}
    assert remaining_tracks == {2, 3}
    assert report["review_store"]["captures"] == 4
    assert report["lifecycle"]["half_profiles"] == 2
    store.close()


def test_retention_retires_oldest_unreviewed_provisional_before_dropping_new_captures(tmp_path) -> None:
    registry_path = tmp_path / "enrollment_registry.json"
    _write_registry(registry_path, [])
    path = tmp_path / "candidate_faces.sqlite3"
    store = CandidateFaceStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.0,
        max_captures=6,
        max_captures_per_encounter=2,
        registry_path=registry_path,
    )
    basis = np.eye(4, dtype=np.float32)
    for track in (1, 2, 3):
        for index in (1, 2):
            assert _record(
                store,
                track_id=track,
                frame_index=track * 10 + index,
                timestamp_ms=track * 10000 + index * 1000,
                vector=basis[track - 1].tolist(),
                face_value=50 + track * 10 + index,
            )
    store.flush(force_lifecycle=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE captures SET created_at=timestamp_ms/1000")
        db.commit()

    enc_by_track = {
        row["track_id"]: row["encounter_id"]
        for row in candidate_review_payload(path, registry_path=registry_path)["encounters"]
    }
    apply_candidate_review_action(path, "cannot_link", enc_by_track[1], enc_by_track[3])

    for index in (1, 2):
        assert _record(
            store,
            track_id=4,
            frame_index=40 + index,
            timestamp_ms=40000 + index * 1000,
            vector=basis[3].tolist(),
            face_value=110 + index,
        )
    store.flush(force_lifecycle=True)
    report = candidate_review_payload(path, registry_path=registry_path)
    remaining_tracks = {row["track_id"] for row in report["encounters"]}
    assert remaining_tracks == {1, 3, 4}
    assert report["review_store"]["captures"] == 6
    store.close()


def test_retention_retires_stale_provisionals_with_headroom(tmp_path) -> None:
    registry_path = tmp_path / "enrollment_registry.json"
    _write_registry(registry_path, [])
    path = tmp_path / "candidate_faces.sqlite3"
    store = CandidateFaceStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.0,
        max_captures=20,
        max_captures_per_encounter=2,
        registry_path=registry_path,
    )
    basis = np.eye(12, dtype=np.float32)
    for track in range(1, 11):
        for index in (1, 2):
            assert _record(
                store,
                track_id=track,
                frame_index=track * 10 + index,
                timestamp_ms=track * 10000 + index * 1000,
                vector=basis[track - 1].tolist(),
                face_value=40 + track * 10 + index,
            )
    store.flush(force_lifecycle=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE captures SET created_at=timestamp_ms/1000")
        db.commit()

    # Exceed cap by 2 (22 > 20): target = excess (2) + 10% headroom (2) = 4.
    for index in (1, 2):
        assert _record(
            store,
            track_id=11,
            frame_index=110 + index,
            timestamp_ms=110000 + index * 1000,
            vector=basis[10].tolist(),
            face_value=160 + index,
        )
    store.flush(force_lifecycle=True)
    after_evict = store.status()
    assert after_evict["persisted"] == 18
    assert after_evict["last_flush"]["evicted"] == 4
    assert after_evict["last_flush"]["evict_ms"] > 0.0

    # Next 2 captures fit in the restored headroom without re-running eviction.
    for index in (1, 2):
        assert _record(
            store,
            track_id=12,
            frame_index=120 + index,
            timestamp_ms=120000 + index * 1000,
            vector=basis[11].tolist(),
            face_value=180 + index,
        )
    store.flush(force_lifecycle=True)
    after_headroom = store.status()
    assert after_headroom["persisted"] == 20
    assert after_headroom["last_flush"]["evicted"] == 0
    assert after_headroom["last_flush"]["evict_ms"] == 0.0
    store.close()


def test_delete_action_removes_all_confirmed_profile_encounters_atomically(tmp_path) -> None:
    path = tmp_path / "candidates.sqlite3"
    store = _store(path)
    for track in (1, 2, 3):
        assert _record(
            store,
            track_id=track,
            frame_index=track * 10,
            timestamp_ms=track * 10000,
            vector=[1, 0] if track <= 2 else [0, 1],
            face_value=50 + track * 10,
        )
    store.flush()
    enc_by_track = {
        row["track_id"]: row["encounter_id"]
        for row in candidate_review_payload(path)["encounters"]
    }
    with pytest.raises(ValueError, match="no longer available"):
        apply_candidate_review_action(
            path,
            "delete",
            enc_by_track[1],
            confirmed_encounter_ids=[enc_by_track[1], "missing-encounter"],
        )
    assert len(candidate_review_payload(path)["encounters"]) == 3

    result = apply_candidate_review_action(
        path,
        "delete",
        enc_by_track[1],
        confirmed_encounter_ids=[enc_by_track[1], enc_by_track[2]],
    )
    assert result["confirmed_encounter_ids"] == sorted([enc_by_track[1], enc_by_track[2]])
    after = candidate_review_payload(path)
    assert {row["encounter_id"] for row in after["encounters"]} == {enc_by_track[3]}
    assert after["review_store"]["deleted_encounters"] == 2


def test_burst_interval_captures_second_crop_and_new_view_while_throttling_same_view(tmp_path) -> None:
    path = tmp_path / "burst.sqlite3"
    store = CandidateFaceStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.35,
        burst_interval_seconds=0.10,
        max_captures=100,
        max_captures_per_encounter=5,
    )
    assert _record(
        store, track_id=1, frame_index=1, timestamp_ms=1_000,
        vector=[1.0, 0.0], face_value=20, quality_metrics={"capture_view": "center"},
    )
    too_fast = _record(
        store, track_id=1, frame_index=2, timestamp_ms=1_050,
        vector=[1.0, 0.0], face_value=25, quality_metrics={"capture_view": "center"},
    )
    assert too_fast.status == "rate"
    assert _record(
        store, track_id=1, frame_index=3, timestamp_ms=1_120,
        vector=[1.0, 0.0], face_value=30, quality_metrics={"capture_view": "center"},
    )
    same_view_fast = _record(
        store, track_id=1, frame_index=4, timestamp_ms=1_250,
        vector=[1.0, 0.0], face_value=35, quality_metrics={"capture_view": "center"},
    )
    assert same_view_fast.status == "rate"
    assert _record(
        store, track_id=1, frame_index=5, timestamp_ms=1_250,
        vector=[1.0, 0.0], face_value=40, quality_metrics={"capture_view": "left"},
    )
    assert store.needed_capture_views(1, 101, run_id="run-1", slot_id="A") == frozenset({"right"})
    store.close()


def test_initial_capture_interval_uses_burst_before_two_crops(tmp_path) -> None:
    store = CandidateFaceStore(
        tmp_path / "interval.sqlite3",
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.35,
        burst_interval_seconds=0.10,
        max_captures=100,
        max_captures_per_encounter=5,
    )
    assert store.initial_capture_interval(1, 101, run_id="run-1", slot_id="A") == pytest.approx(0.10)
    assert _record(
        store, track_id=1, frame_index=1, timestamp_ms=1_000,
        vector=[1.0, 0.0], face_value=20, quality_metrics={"capture_view": "center"},
    )
    assert store.initial_capture_interval(1, 101, run_id="run-1", slot_id="A") == pytest.approx(0.10)
    assert _record(
        store, track_id=1, frame_index=2, timestamp_ms=1_120,
        vector=[1.0, 0.0], face_value=25, quality_metrics={"capture_view": "center"},
    )
    assert store.initial_capture_interval(1, 101, run_id="run-1", slot_id="A") == pytest.approx(0.35)
    store.close()


def test_unseen_view_replaces_redundant_duplicate_at_encounter_cap(tmp_path) -> None:
    store = CandidateFaceStore(
        tmp_path / "redundant.sqlite3",
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.35,
        burst_interval_seconds=0.10,
        max_captures=100,
        max_captures_per_encounter=3,
    )
    for idx, ts in enumerate((1_000, 1_150, 1_600), start=1):
        assert _record(
            store, track_id=1, frame_index=idx, timestamp_ms=ts,
            vector=[1.0, 0.0], face_value=20 + idx * 5, quality_metrics={"capture_view": "center"},
        )
    assert store.needed_capture_views(1, 101, run_id="run-1", slot_id="A") == frozenset({"left", "right"})
    assert store.initial_capture_interval(1, 101, run_id="run-1", slot_id="A") is None
    left_decision = _record(
        store, track_id=1, frame_index=4, timestamp_ms=1_750,
        vector=[1.0, 0.0], face_value=45, quality_metrics={"capture_view": "left"},
    )
    assert left_decision.status == "queued"
    assert store.needed_capture_views(1, 101, run_id="run-1", slot_id="A") == frozenset()
    assert store.initial_capture_interval(1, 101, run_id="run-1", slot_id="A") is None
    right_decision = _record(
        store, track_id=1, frame_index=5, timestamp_ms=2_200,
        vector=[1.0, 0.0], face_value=50, quality_metrics={"capture_view": "right"},
    )
    assert right_decision.status == "encounter_full"
    store.close()


def test_only_a_new_view_can_replace_a_better_redundant_capture(tmp_path) -> None:
    with closing(_store(tmp_path / "faces.sqlite3")) as store:
        def capture(index, view):
            return _record(
                store, track_id=1, frame_index=index, timestamp_ms=index * 1000,
                vector=[1, 0], face_value=61, quality_metrics={"capture_view": view},
            )

        for index, view in enumerate(("center", "left", "left"), start=1):
            assert capture(index, view).status == "queued"
        assert capture(4, "center").status == "no_improvement"
        assert capture(5, "right").status == "queued"
        store.flush()
        with closing(sqlite3.connect(store.path)) as db:
            frames = db.execute("SELECT frame_index FROM captures ORDER BY rowid").fetchall()
        assert frames == [(1,), (2,), (5,)]


def test_duplicate_source_does_not_use_a_pending_or_persisted_slot(tmp_path) -> None:
    with closing(_store(tmp_path / "faces.sqlite3")) as store:
        def capture(index, timestamp):
            return _record(
                store, track_id=1, frame_index=index, timestamp_ms=timestamp,
                vector=[1, 0], face_value=61,
            )

        assert capture(1, 1000).status == "queued"
        assert capture(1, 5000).status == "duplicate"
        assert store.flush() == 1
        assert capture(1, 6000).status == "duplicate"
        assert capture(2, 7000).status == "queued"
        assert store.flush() == 1
        with closing(sqlite3.connect(store.path)) as db:
            frames = db.execute("SELECT frame_index, timestamp_ms FROM captures ORDER BY rowid").fetchall()
        assert frames == [(1, 1000.0), (2, 7000.0)]


def test_candidate_store_randomized_capture_stream_preserves_bounds_and_seeds(tmp_path) -> None:
    rng = random.Random(314159)
    max_per_enc = 4
    max_total = 18
    with closing(CandidateFaceStore(
        tmp_path / "fuzz.sqlite",
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.5,
        max_captures=max_total,
        max_captures_per_encounter=max_per_enc,
    )) as store:
        base_vecs = {
            tid: np.random.default_rng(100 + tid).standard_normal(16).tolist()
            for tid in range(1, 6)
        }
        first_two_seeds: dict[str, list[str]] = {}
        ts = 1000.0
        for step in range(1, 90):
            ts += rng.choice([50.0, 200.0, 600.0, 1200.0])
            tid = rng.randint(1, 5)
            frame_idx = rng.choice([step, max(1, step - 1)])
            view = rng.choice(["center", "left", "right", "unknown"])
            ied = rng.choice([30, 40, 55, 70])
            _record(
                store, track_id=tid, frame_index=frame_idx, timestamp_ms=ts,
                vector=base_vecs[tid], face_value=step,
                quality_metrics={"inter_eye_distance_px": ied, "capture_view": view},
            )
            for enc_id, samples in store._samples_by_encounter.items():
                assert len(samples) <= max_per_enc
                ids_now = [sample["capture_id"] for sample in samples]
                assert len(ids_now) == len(set(ids_now))
                if len(ids_now) >= 2:
                    assert ids_now[:2] == first_two_seeds.setdefault(enc_id, ids_now[:2])
            if step % 20 == 0:
                store.flush()
                total_persisted = sum(len(s) for s in store._samples_by_encounter.values())
                assert total_persisted <= max_total

        store.flush()
        total_persisted = sum(len(s) for s in store._samples_by_encounter.values())
        assert total_persisted <= max_total
        for enc_id, samples in store._samples_by_encounter.items():
            assert len(samples) <= max_per_enc
            assert store._encounter_counts[enc_id] == len(samples)
