from __future__ import annotations

import sqlite3

import cv2
import numpy as np
import pytest

from pipeline.production.recognition.candidate_gallery import (
    CandidateFaceStore,
    apply_candidate_review_action,
    candidate_face_image,
    candidate_profile_export,
    candidate_review_payload,
    delete_candidate_profile,
)


def _face(value: int) -> np.ndarray:
    image = np.zeros((112, 112, 3), dtype=np.uint8)
    image[:, :, 0] = value
    image[20:92, 20:92, 1] = min(255, value + 20)
    image[40:72, 40:72, 2] = min(255, value + 40)
    return image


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
) -> bool:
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
        aligned_face=_face(face_value),
        pad_status=pad_status,
        pad_live_score=0.99,
        decision_status=decision_status,
        best_score=best_score,
        face_bbox=(10, 10, 90, 90),
        track_bbox=(0, 0, 120, 280),
        quality_metrics={"laplacian_var": 80.0, "mean_luma": 110.0},
        association_ambiguous=ambiguous,
    )


def _store(path) -> CandidateFaceStore:
    return CandidateFaceStore(
        path,
        backend_id="adaface-test-rgb-v1",
        enrolled_hold_threshold=0.4,
        min_interval_seconds=1.0,
        max_captures=100,
        max_captures_per_encounter=3,
    )


def test_candidate_store_keeps_exact_model_input_and_only_clear_unknowns(tmp_path) -> None:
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
    assert not _record(
        store,
        track_id=1,
        frame_index=2,
        timestamp_ms=2_000,
        vector=[1, 0, 0],
        face_value=20,
        decision_status="accepted",
    )
    assert not _record(
        store,
        track_id=1,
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
    assert len(payload["encounters"]) == 1
    capture = payload["encounters"][0]["captures"][0]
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
    assert store.status()["skipped_encounter_full"] == 1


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


def test_retrieval_ranks_candidates_but_never_links_automatically(tmp_path) -> None:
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
    assert by_track[1]["candidate_encounter_ids"][0] == by_track[2]["encounter_id"]
    assert by_track[1]["profile_size"] == 1
    assert payload["automatic_linking"] is False
    assert payload["similarity_role"] == "retrieval_only"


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
    assert different not in separated_by_id[first]["candidate_encounter_ids"]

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

    # The engine status publisher calls flush even when there is no new batch.
    # That refreshes review/tombstone state written by the dashboard process.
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
        enrolled_hold_threshold=0.4,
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
        enrolled_hold_threshold=0.4,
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
    assert all(
        encounter["candidate_encounter_ids"] == []
        for encounter in payload["encounters"]
    )


def test_reviewed_evidence_is_protected_when_retention_is_full(tmp_path) -> None:
    path = tmp_path / "candidates.sqlite3"
    store = CandidateFaceStore(
        path,
        backend_id="adaface-test-rgb-v1",
        enrolled_hold_threshold=0.4,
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


def test_promotion_export_requires_linked_encounters_and_round_robins_faces(tmp_path) -> None:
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
    assert [sample["encounter_id"] for sample in exported["samples"]] == [
        min(first, second),
        max(first, second),
        min(first, second),
        max(first, second),
    ]
    assert delete_candidate_profile(path, first) == 6
    with sqlite3.connect(path) as database:
        assert database.execute("SELECT COUNT(*) FROM captures").fetchone()[0] == 0
        assert database.execute("SELECT COUNT(*) FROM review_actions").fetchone()[0] == 0
        assert database.execute("SELECT COUNT(*) FROM deleted_encounters").fetchone()[0] == 2
