from __future__ import annotations

import numpy as np

from smartcampus.guest_memory import GuestMemoryConfig, GuestMemoryStore, GuestProfile, GuestSample, sample_usefulness


def _embedding(x: float, y: float = 0.0) -> np.ndarray:
    value = np.asarray([x, y], dtype=np.float32)
    return value / np.linalg.norm(value)


def _sample(
    embedding: np.ndarray,
    *,
    frame_index: int = 0,
    timestamp_ms: float = 0.0,
    usefulness: float = 0.9,
) -> GuestSample:
    return GuestSample(
        embedding=embedding,
        quality_score=0.9,
        usefulness=usefulness,
        liveness_status="live",
        liveness_score=0.9,
        embedding_norm=None,
        pose_bucket="frontal",
        face_size=96,
        frame_index=frame_index,
        timestamp_ms=timestamp_ms,
        source_track_id=1,
    )


def test_sample_usefulness_rejects_uncertain_liveness() -> None:
    live = sample_usefulness(
        quality_score=0.9,
        detection_score=0.9,
        face_size=96,
        liveness_status="live",
        liveness_score=0.9,
        pose_bucket="frontal",
    )
    uncertain = sample_usefulness(
        quality_score=0.9,
        detection_score=0.9,
        face_size=96,
        liveness_status="uncertain",
        liveness_score=0.2,
        pose_bucket="frontal",
    )

    assert live > 0.8
    assert uncertain < live


def test_guest_memory_reuses_matching_profile_and_rejects_duplicate_growth() -> None:
    store = GuestMemoryStore(config=GuestMemoryConfig(enabled=True, usable_min_samples=2, usable_strength=50.0))

    first = store.remember(_sample(_embedding(1.0), timestamp_ms=0.0), embedding_backend="adaface")
    duplicate = store.remember(_sample(_embedding(1.0), frame_index=1, timestamp_ms=500.0), embedding_backend="adaface")
    shifted = store.remember(_sample(_embedding(0.96, 0.2), frame_index=2, timestamp_ms=1200.0), embedding_backend="adaface")

    assert first.label == "Guest-0001"
    assert duplicate.label == "Guest-0001"
    assert duplicate.status == "matched"
    assert shifted.label == "Guest-0001"
    assert shifted.status == "updated"
    assert len(store.profiles) == 1
    assert len(store.profiles[0].samples) == 2


def test_guest_memory_creates_new_profile_for_far_embedding() -> None:
    store = GuestMemoryStore(config=GuestMemoryConfig(enabled=True))

    first = store.remember(_sample(_embedding(1.0), timestamp_ms=0.0), embedding_backend="adaface")
    second = store.remember(_sample(_embedding(0.0, 1.0), timestamp_ms=1000.0), embedding_backend="adaface")

    assert first.label == "Guest-0001"
    assert second.label == "Guest-0002"
    assert len(store.profiles) == 2


def test_guest_memory_prunes_expired_profiles() -> None:
    store = GuestMemoryStore(config=GuestMemoryConfig(enabled=True, retention_minutes=0.01))
    store.remember(_sample(_embedding(1.0), timestamp_ms=0.0), embedding_backend="adaface")

    store.prune_expired(1000.0)

    assert store.profiles == []


def test_resolved_guest_profile_stops_matching_as_separate_identity() -> None:
    store = GuestMemoryStore(config=GuestMemoryConfig(enabled=True))
    first = store.remember(_sample(_embedding(1.0), timestamp_ms=0.0), embedding_backend="adaface")

    assert first.guest_id == "Guest-0001"
    assert store.resolve("Guest-0001", "South", 500.0) is True

    match = store.match(_embedding(1.0), "adaface")

    assert match.status == "no_guest_memory"
    assert store.profiles[0].resolved_label == "South"


def test_matching_guest_profile_can_be_resolved_to_enrollment() -> None:
    store = GuestMemoryStore(config=GuestMemoryConfig(enabled=True, assign_threshold=0.54))
    store.remember(_sample(_embedding(1.0), timestamp_ms=0.0), embedding_backend="adaface")
    store.remember(_sample(_embedding(0.0, 1.0), timestamp_ms=1000.0), embedding_backend="adaface")

    resolved_id = store.resolve_matching(
        _embedding(0.98, 0.1),
        "adaface",
        "South",
        1500.0,
        threshold=0.8,
    )

    assert resolved_id == "Guest-0001"
    assert store.profiles[0].resolved_label == "South"
    assert store.profiles[1].resolved_label is None


def test_all_matching_guest_fragments_can_be_resolved_to_enrollment() -> None:
    store = GuestMemoryStore(config=GuestMemoryConfig(enabled=True, assign_threshold=0.54))
    store.remember(_sample(_embedding(1.0), timestamp_ms=0.0), embedding_backend="adaface")
    store.profiles.append(
        GuestProfile(
            guest_id="Guest-0002",
            samples=[_sample(_embedding(0.98, 0.1), timestamp_ms=1000.0)],
            created_at_ms=1000.0,
            last_seen_ms=1000.0,
        )
    )
    store.remember(_sample(_embedding(0.0, 1.0), timestamp_ms=2000.0), embedding_backend="adaface")

    resolved_ids = store.resolve_matching_all(
        _embedding(1.0),
        "adaface",
        "South",
        2500.0,
        threshold=0.8,
    )

    assert resolved_ids == ["Guest-0001", "Guest-0002"]
    assert store.profiles[0].resolved_label == "South"
    assert store.profiles[1].resolved_label == "South"
    assert store.profiles[2].resolved_label is None


def test_guest_memory_default_does_not_collect_embeddings() -> None:
    store = GuestMemoryStore(config=GuestMemoryConfig())

    decision = store.remember(_sample(_embedding(1.0)), embedding_backend="adaface")

    assert decision.status == "disabled"
    assert decision.guest_id is None
    assert store.profiles == []
