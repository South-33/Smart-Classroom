from __future__ import annotations

import numpy as np
import pytest

from pipeline.production.recognition.identity import (
    EnrollmentRegistry,
    EnrollmentSample,
    EnrollmentStore,
    build_embedding_model_manifest,
)


def test_match_without_enrollment_returns_explicit_status() -> None:
    store = EnrollmentStore([])

    result = store.match(np.array([1.0, 0.0], dtype=np.float32), 0.5, "insightface-buffalo_l")

    assert result.status == "no_enrollment"
    assert result.best_label is None
    assert result.best_score is None
    assert result.second_label is None
    assert result.second_score is None
    assert result.score_margin is None
    assert result.accepted_label is None
    assert result.is_known is False


def test_match_below_threshold_keeps_best_candidate_visible() -> None:
    store = EnrollmentStore([], embedding_backend="insightface-buffalo_l")
    store.add("alice", [np.array([1.0, 0.0], dtype=np.float32)], "insightface-buffalo_l")

    result = store.match(np.array([0.6, 0.8], dtype=np.float32), 0.9, "insightface-buffalo_l")

    assert result.status == "below_threshold"
    assert result.best_label == "alice"
    assert result.best_score == pytest.approx(0.6)
    assert result.second_label is None
    assert result.second_score is None
    assert result.score_margin is None
    assert result.accepted_label is None
    assert result.is_known is False


def test_match_detects_backend_mismatch() -> None:
    store = EnrollmentStore([], embedding_backend="insightface-buffalo_l")
    store.add("alice", [np.array([1.0, 0.0], dtype=np.float32)], "insightface-buffalo_l")

    result = store.match(np.array([1.0, 0.0], dtype=np.float32), 0.5, "opencv-yunet-sface")

    assert result.status == "incompatible_backend"
    assert result.best_label is None
    assert result.best_score is None
    assert result.second_label is None
    assert result.second_score is None
    assert result.score_margin is None


def test_match_exposes_second_best_and_margin() -> None:
    store = EnrollmentStore([], embedding_backend="insightface-buffalo_l")
    store.add("alice", [np.array([1.0, 0.0], dtype=np.float32)], "insightface-buffalo_l")
    store.add("bob", [np.array([0.8, 0.2], dtype=np.float32)], "insightface-buffalo_l")

    result = store.match(np.array([0.9, 0.1], dtype=np.float32), 0.5, "insightface-buffalo_l")

    assert result.best_label == "alice"
    assert result.second_label == "bob"
    assert result.best_score == pytest.approx(0.9938837)
    assert result.second_score == pytest.approx(0.9909924)
    assert result.score_margin == pytest.approx(result.best_score - result.second_score)


def test_match_uses_distinct_labels_for_second_best() -> None:
    store = EnrollmentStore([], embedding_backend="insightface-buffalo_l")
    store.add(
        "south",
        [
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.98, 0.02], dtype=np.float32)
        ],
        "insightface-buffalo_l"
    )
    store.add("guest", [np.array([0.7, 0.3], dtype=np.float32)], "insightface-buffalo_l")

    result = store.match(np.array([0.99, 0.01], dtype=np.float32), 0.5, "insightface-buffalo_l")

    assert result.best_label == "south"
    assert result.second_label == "guest"
    assert result.best_score == pytest.approx(0.9999489)
    assert result.second_score == pytest.approx(0.9230770)
    assert result.score_margin == pytest.approx(result.best_score - result.second_score)


def test_rename_rejects_an_existing_identity_label() -> None:
    store = EnrollmentStore([], embedding_backend="adaface-test")
    store.add("alice", [np.array([1.0, 0.0], dtype=np.float32)], "adaface-test")
    store.add("bob", [np.array([0.0, 1.0], dtype=np.float32)], "adaface-test")

    with pytest.raises(ValueError, match="already exists"):
        store.rename("alice", "bob")

    assert [summary["label"] for summary in store.summaries()] == ["alice", "bob"]


def test_store_revision_tracks_identity_mutations() -> None:
    store = EnrollmentStore([], embedding_backend="adaface-test")
    assert store.revision == 0

    store.add("alice", [np.array([1.0, 0.0], dtype=np.float32)], "adaface-test")
    assert store.revision == 1
    store.rename("alice", "alicia")
    assert store.revision == 2
    store.delete("alicia")
    assert store.revision == 3
    assert store.labels() == []


def test_disabled_identity_is_removed_from_live_matcher_without_deleting_vectors() -> None:
    store = EnrollmentStore([], embedding_backend="adaface-test")
    store.add("alice", [np.array([1.0, 0.0], dtype=np.float32)], "adaface-test")

    assert store.set_enabled("alice", False) is True
    assert store.identity_count() == 1
    assert store.enabled_identity_count() == 0
    assert store.identity_states() == [
        {"label": "alice", "enabled": False, "embedding_count": 1}
    ]
    assert store.match(np.array([1.0, 0.0], dtype=np.float32), 0.5, "adaface-test").status == "no_enrollment"

    assert store.set_enabled("alice", True) is True
    result = store.match(np.array([1.0, 0.0], dtype=np.float32), 0.5, "adaface-test")
    assert result.accepted_label == "alice"


def test_identity_enabled_state_persists_and_legacy_records_default_enabled(tmp_path) -> None:
    path = tmp_path / "enrollment.json"
    store = EnrollmentStore([], embedding_backend="adaface-test")
    store.add("alice", [np.array([1.0, 0.0], dtype=np.float32)], "adaface-test")
    store.set_enabled("alice", False)
    store.save(path)

    reloaded = EnrollmentStore.load(path)
    assert reloaded.identity_states()[0]["enabled"] is False

    payload = reloaded.to_payload()
    payload["identities"][0].pop("enabled")
    legacy = EnrollmentStore.from_payload(payload)
    assert legacy.identity_states()[0]["enabled"] is True


def test_identity_role_persists_and_reenrollment_preserves_it(tmp_path) -> None:
    store = EnrollmentStore([], embedding_backend="adaface-test-rgb-v1")
    store.add("alice", [np.array([1.0, 0.0], dtype=np.float32)], "adaface-test-rgb-v1")
    assert store.set_role("alice", "teacher") is True
    path = tmp_path / "identities.json"
    store.save(path)

    reloaded = EnrollmentStore.load(path)
    assert reloaded.identity_states()[0]["role"] == "teacher"

    reloaded.replace_samples(
        "alice",
        [EnrollmentSample(embedding=np.array([0.0, 1.0], dtype=np.float32))],
        "adaface-test-rgb-v1",
    )
    assert reloaded.identity_states()[0]["role"] == "teacher"


def test_identity_can_be_student_and_admin_at_the_same_time(tmp_path) -> None:
    store = EnrollmentStore([], embedding_backend="adaface-test-rgb-v1")
    store.add("alice", [np.array([1.0, 0.0], dtype=np.float32)], "adaface-test-rgb-v1")

    assert store.set_roles("alice", ["admin", "student"]) is True
    assert store.identity_states()[0]["roles"] == ["student", "admin"]
    # Keep the legacy scalar for older clients while roles[] is the source of truth.
    assert store.identity_states()[0]["role"] == "student"

    path = tmp_path / "identities.json"
    store.save(path)
    reloaded = EnrollmentStore.load(path)
    assert reloaded.identity_states()[0]["roles"] == ["student", "admin"]

    reloaded.replace_samples(
        "alice",
        [EnrollmentSample(embedding=np.array([0.0, 1.0], dtype=np.float32))],
        "adaface-test-rgb-v1",
    )
    assert reloaded.identity_states()[0]["roles"] == ["student", "admin"]


def test_identity_supports_staff_role() -> None:
    store = EnrollmentStore([], embedding_backend="adaface-test")
    store.add("alice", [np.array([1.0], dtype=np.float32)], "adaface-test")

    assert store.set_roles("alice", ["staff", "admin"]) is True
    assert store.identity_states()[0]["roles"] == ["staff", "admin"]


def test_identity_role_rejects_unknown_values() -> None:
    store = EnrollmentStore([], embedding_backend="adaface-test")
    store.add("alice", [np.array([1.0], dtype=np.float32)], "adaface-test")

    with pytest.raises(ValueError, match="Identity role"):
        store.set_role("alice", "guest")

    with pytest.raises(ValueError, match="Identity role"):
        store.set_roles("alice", ["student", "guest"])


def test_reenrollment_preserves_identity_enabled_state() -> None:
    store = EnrollmentStore([], embedding_backend="adaface-test-rgb-v1")
    store.replace_samples(
        "alice",
        [EnrollmentSample(embedding=np.array([1.0, 0.0], dtype=np.float32))],
        "adaface-test-rgb-v1",
    )
    store.set_enabled("alice", False)

    store.replace_samples(
        "alice",
        [EnrollmentSample(embedding=np.array([0.0, 1.0], dtype=np.float32))],
        "adaface-test-rgb-v1",
    )

    assert store.identity_states() == [
        {"label": "alice", "enabled": False, "embedding_count": 1}
    ]
    assert np.allclose(store.records[0].embeddings[0], [0.0, 1.0])


def test_registry_loads_legacy_store_and_persists_multiple_backends(tmp_path) -> None:
    legacy_path = tmp_path / "active_enrollment.json"
    registry_path = tmp_path / "enrollment_registry.json"

    legacy_store = EnrollmentStore([], embedding_backend="insightface-buffalo_l")
    legacy_store.add("alice", [np.array([1.0, 0.0], dtype=np.float32)], "insightface-buffalo_l")
    legacy_store.save(legacy_path)

    registry = EnrollmentRegistry.load(registry_path, legacy_path=legacy_path)

    assert registry.get_store("insightface-buffalo_l").summaries() == [{"label": "alice", "embedding_count": 1}]

    opencv_store = EnrollmentStore([], embedding_backend="opencv-yunet-sface")
    opencv_store.add("bob", [np.array([0.0, 1.0], dtype=np.float32)], "opencv-yunet-sface")
    registry.replace_store(opencv_store)
    registry.save(registry_path)

    reloaded = EnrollmentRegistry.load(registry_path)

    assert reloaded.get_store("insightface-buffalo_l").summaries() == [{"label": "alice", "embedding_count": 1}]
    assert reloaded.get_store("opencv-yunet-sface").summaries() == [{"label": "bob", "embedding_count": 1}]


def test_registry_replace_store_preserves_live_reference() -> None:
    backend = "adaface-test"
    live_store = EnrollmentStore([], embedding_backend=backend)
    live_store.add("old", [np.array([1.0, 0.0], dtype=np.float32)], backend)
    registry = EnrollmentRegistry({backend: live_store})
    imported_store = EnrollmentStore([], embedding_backend=backend)
    imported_store.add("new", [np.array([0.0, 1.0], dtype=np.float32)], backend)

    resolved = registry.replace_store(imported_store)

    assert resolved is live_store
    assert registry.get_store(backend) is live_store
    assert live_store.summaries() == [{"label": "new", "embedding_count": 1}]


def test_enrollment_store_persists_optional_sample_metadata(tmp_path) -> None:
    path = tmp_path / "enrollment.json"
    store = EnrollmentStore([], embedding_backend="adaface-test")
    store.upsert_samples(
        "South",
        [
            EnrollmentSample(
                embedding=np.array([1.0, 0.0], dtype=np.float32),
                quality_score=0.91,
                usefulness=0.88,
                embedding_norm=27.5,
                pose_bucket="frontal",
                face_size=96,
                frame_index=12,
                timestamp_ms=400.0,
                source_track_id=3,
                bucket="frontal",
                face_confidence=0.94,
                blur_score=120.0,
                brightness_score=131.0,
                diversity_score=0.2,
            )
        ],
        "adaface-test",
    )

    store.save(path)
    reloaded = EnrollmentStore.load(path)
    sample = reloaded.records[0].samples[0]

    assert reloaded.records[0].embeddings[0].tolist() == [1.0, 0.0]
    assert sample.pose_bucket == "frontal"
    assert sample.embedding_norm == 27.5
    assert sample.face_size == 96


def test_store_persists_model_manifest_and_source_provenance(tmp_path) -> None:
    path = tmp_path / "enrollment.json"
    store = EnrollmentStore(
        [],
        embedding_backend="adaface-test-rgb-v1",
        model_manifest=build_embedding_model_manifest(
            backend_namespace="adaface-test-rgb-v1",
            model_path=None,
            embedding_dimension=2,
            source_media_manifest_hash="manifest-hash",
        ),
    )
    store.upsert_samples(
        "alice",
        [
            EnrollmentSample(
                embedding=np.array([1.0, 0.0], dtype=np.float32),
                source_session_id="session-1",
                source_object_key="enrollment/session-1/000.jpg",
                source_sha256="a" * 64,
            ),
            EnrollmentSample(
                embedding=np.array([0.9, 0.1], dtype=np.float32),
                is_template=True,
            ),
        ],
        "adaface-test-rgb-v1",
    )

    store.save(path)
    reloaded = EnrollmentStore.load(path)

    assert reloaded.model_manifest["inputColorSpace"] == "RGB"
    assert reloaded.model_manifest["sourceMediaManifestHash"] == "manifest-hash"
    assert reloaded.records[0].samples[0].source_session_id == "session-1"
    assert reloaded.records[0].samples[1].is_template is True


def test_snapshot_keeps_legacy_single_centroid_matcher_behavior() -> None:
    store = EnrollmentStore([], embedding_backend="adaface-test-rgb-v1")
    store.replace_samples(
        "alice",
        [
            EnrollmentSample(embedding=np.array([1.0, 0.0], dtype=np.float32)),
            EnrollmentSample(embedding=np.array([0.9, 0.1], dtype=np.float32), is_template=True),
        ],
        "adaface-test-rgb-v1",
    )

    snapshot = store.snapshot()

    assert len(snapshot.identities[0][1]) == 2


def test_snapshot_activates_only_multiple_derived_templates() -> None:
    store = EnrollmentStore([], embedding_backend="adaface-test-rgb-v1")
    store.replace_samples(
        "alice",
        [
            EnrollmentSample(embedding=np.array([1.0, 0.0], dtype=np.float32)),
            EnrollmentSample(embedding=np.array([0.0, 1.0], dtype=np.float32)),
            EnrollmentSample(embedding=np.array([0.8, 0.2], dtype=np.float32), is_template=True),
            EnrollmentSample(embedding=np.array([0.2, 0.8], dtype=np.float32), is_template=True),
        ],
        "adaface-test-rgb-v1",
    )

    snapshot = store.snapshot()
    active = snapshot.identities[0][1]

    assert len(active) == 2
    assert np.allclose(active[0], [0.8, 0.2])
    assert np.allclose(active[1], [0.2, 0.8])


def test_replace_samples_does_not_carry_forward_previous_enrollment() -> None:
    store = EnrollmentStore([], embedding_backend="adaface-test-rgb-v1")
    store.upsert_samples(
        "alice",
        [EnrollmentSample(embedding=np.array([1.0, 0.0], dtype=np.float32))],
        "adaface-test-rgb-v1",
    )

    store.replace_samples(
        "alice",
        [
            EnrollmentSample(embedding=np.array([0.0, 1.0], dtype=np.float32)),
            EnrollmentSample(embedding=np.array([0.1, 0.9], dtype=np.float32), is_template=True),
        ],
        "adaface-test-rgb-v1",
    )

    assert len(store.records) == 1
    assert np.allclose(store.records[0].embeddings, [[0.0, 1.0], [0.1, 0.9]])
    assert [sample.is_template for sample in store.records[0].samples or []] == [False, True]
