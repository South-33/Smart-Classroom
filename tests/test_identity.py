from __future__ import annotations

import numpy as np

from smartcampus.identity import EnrollmentRegistry, EnrollmentStore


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
    assert result.best_score is not None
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
    assert result.best_score is not None
    assert result.second_score is not None
    assert result.score_margin is not None
    assert result.score_margin >= 0.0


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
    assert result.best_score is not None
    assert result.second_score is not None
    assert result.score_margin is not None
    assert result.score_margin >= 0.0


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
