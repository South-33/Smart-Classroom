from __future__ import annotations

import os
import numpy as np
import pytest

from pipeline.production.recognition.provisional_gallery import (
    EncounterBuilder,
    GalleryPolicy,
    ShadowObservation,
    TrackEpoch,
)
from pipeline.production.recognition.provisional_review_store import (
    ProvisionalReviewStore,
    ReviewAction,
    build_review_gallery,
    replay_review_topology,
)


def _policy() -> GalleryPolicy:
    return GalleryPolicy(
        enrolled_hold_threshold=0.42,
        minimum_sample_median_similarity=0.4,
        trusted_anchor_budget=3,
        minimum_sample_gap_ms=0,
        duplicate_similarity=0.99999,
    )


def _encounter(encounter_id: str, epoch_index: int, base: np.ndarray):
    policy = _policy()
    epoch = TrackEpoch(
        "run",
        "A",
        epoch_index,
        epoch_index,
        "adaface-test-rgb-v1",
    )
    builder = EncounterBuilder(policy, epoch)
    offsets = (
        np.array([0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 0.05], dtype=np.float32),
        np.array([0.0, 0.0, -0.05], dtype=np.float32),
    )
    for index, offset in enumerate(offsets):
        assert builder.add(ShadowObservation(
            observation_id=f"{encounter_id}-{index}",
            epoch=epoch,
            embedding=base + offset,
            frame_index=index,
            timestamp_ms=1_000 + index * 500,
            pad_status="live",
            official_status="unknown",
            official_best_score=0.1,
            association_ambiguous=False,
            quality_score=0.8,
            pose_bucket=("front", "left", "right")[index],
            face_side_px=100,
            embedding_norm=20.0,
        ))
    return builder.finalize(encounter_id=encounter_id)


def test_review_store_freezes_only_small_anchor_payload_and_is_immutable(tmp_path) -> None:
    store = ProvisionalReviewStore(tmp_path / "review.sqlite3")
    encounter = _encounter("e1", 1, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    assert store.save_encounter(encounter)
    assert store.save_encounter(encounter) is False

    loaded = store.load_saved_encounters(backend_id="adaface-test-rgb-v1")
    assert len(loaded) == 1
    restored = loaded[0]
    assert restored.encounter_id == "e1"
    assert restored.observed_sample_count == 3
    assert restored.samples == ()
    assert restored.trusted_sample_ids == encounter.trusted_sample_ids
    assert restored.trusted_provenance == encounter.trusted_provenance
    assert restored.minimum_sample_median_similarity == pytest.approx(
        encounter.minimum_sample_median_similarity
    )
    assert restored.sample_median_similarity_p25 == pytest.approx(
        encounter.sample_median_similarity_p25
    )
    for actual, expected in zip(restored.trusted_anchors, encounter.trusted_anchors):
        np.testing.assert_allclose(actual, expected)
        assert actual.flags.writeable is False

    # Same ID with different evidence cannot silently replace the reviewed anchor.
    changed = _encounter("e1", 1, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    with pytest.raises(ValueError, match="immutable"):
        store.save_encounter(changed)
    assert store.status()["stores_face_pixels"] is False
    assert store.status()["stores_identity_names"] is False


def test_review_actions_are_reversible_and_replayable(tmp_path) -> None:
    store = ProvisionalReviewStore(tmp_path / "review.sqlite3")
    first = _encounter("e1", 1, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    second = _encounter("e2", 2, np.array([0.99, 0.03, 0.0], dtype=np.float32))
    third = _encounter("e3", 3, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    for encounter in (first, second, third):
        store.save_encounter(encounter)

    store.append_action("link", "e2", other_encounter_id="e1", action_id="link-1")
    gallery, report = build_review_gallery(
        [],
        policy=_policy(),
        store=store,
        backend_id="adaface-test-rgb-v1",
    )
    assert report["action_replay"]["invalid_actions"] == []
    assert gallery.encounter_profile["e1"] == gallery.encounter_profile["e2"]
    assert gallery.profiles[gallery.encounter_profile["e1"]].trusted_encounter_id == "e1"

    store.append_action("trust", "e2", other_encounter_id="e1", action_id="trust-1")
    store.append_action("split", "e2", action_id="split-1")
    store.append_action("cannot_link", "e1", other_encounter_id="e2", action_id="deny-1")
    gallery, _report = build_review_gallery(
        [],
        policy=_policy(),
        store=store,
        backend_id="adaface-test-rgb-v1",
    )
    assert gallery.encounter_profile["e1"] != gallery.encounter_profile["e2"]
    assert frozenset(("e1", "e2")) in gallery.cannot_link
    assert all(
        suggestion.trusted_encounter_id != "e1"
        for suggestion in gallery.suggestions("e2")
    )

    store.append_action("allow_link", "e1", other_encounter_id="e2", action_id="allow-1")
    store.append_action("link", "e2", other_encounter_id="e1", action_id="link-2")
    gallery, report = build_review_gallery(
        [],
        policy=_policy(),
        store=store,
        backend_id="adaface-test-rgb-v1",
    )
    assert report["action_replay"]["invalid_actions"] == []
    assert gallery.encounter_profile["e1"] == gallery.encounter_profile["e2"]


def test_readonly_topology_replay_matches_review_action_invariants() -> None:
    def action(
        sequence: int,
        name: str,
        first: str,
        second: str | None = None,
    ) -> ReviewAction:
        return ReviewAction(
            action_id=f"action-{sequence}",
            sequence=sequence,
            created_at=float(sequence),
            action=name,
            encounter_id=first,
            other_encounter_id=second,
        )

    topology = replay_review_topology(
        {"e1", "e2", "e3"},
        [
            action(1, "link", "e2", "e1"),
            action(2, "cannot_link", "e1", "e2"),  # invalid while linked
            action(3, "split", "e2"),
            action(4, "cannot_link", "e1", "e2"),
            action(5, "link", "e2", "e1"),  # blocked by cannot-link
            action(6, "allow_link", "e1", "e2"),
            action(7, "link", "e2", "e1"),
            action(8, "trust", "e2", "e1"),
            action(9, "link", "missing", "e1"),  # stale deleted evidence
        ],
    )
    assert topology["profiles"] == [("e1", "e2"), ("e3",)]
    assert topology["cannot_link_pairs"] == []
    assert topology["action_replay"] == {
        "actions": 9,
        "applied": 6,
        "noop": 0,
        "stale": 1,
        "invalid": 2,
    }


def test_readonly_topology_replay_matches_gallery_replay(tmp_path) -> None:
    store = ProvisionalReviewStore(tmp_path / "review.sqlite3")
    encounters = (
        _encounter("e1", 1, np.array([1.0, 0.0, 0.0], dtype=np.float32)),
        _encounter("e2", 2, np.array([0.99, 0.03, 0.0], dtype=np.float32)),
        _encounter("e3", 3, np.array([0.0, 1.0, 0.0], dtype=np.float32)),
    )
    for encounter in encounters:
        store.save_encounter(encounter)
    actions = (
        ("link", "e2", "e1"),
        ("cannot_link", "e1", "e2"),  # invalid while linked
        ("split", "e2", None),
        ("cannot_link", "e1", "e2"),
        ("link", "e2", "e1"),  # invalid because cannot-link is active
        ("allow_link", "e1", "e2"),
        ("link", "e2", "e1"),
        ("trust", "e2", "e1"),
    )
    for index, (name, first, second) in enumerate(actions, start=1):
        store.append_action(
            name,
            first,
            other_encounter_id=second,
            action_id=f"action-{index}",
        )

    gallery, report = build_review_gallery(
        [],
        policy=_policy(),
        store=store,
        backend_id="adaface-test-rgb-v1",
    )
    topology = replay_review_topology(
        {encounter.encounter_id for encounter in encounters},
        store.actions(),
    )
    actual_profiles = sorted(
        tuple(sorted(profile.encounter_ids))
        for profile in gallery.profiles.values()
    )
    actual_cannot_link = sorted(
        tuple(sorted(pair))
        for pair in gallery.cannot_link
    )
    assert topology["profiles"] == actual_profiles
    assert topology["cannot_link_pairs"] == actual_cannot_link
    assert topology["action_replay"]["actions"] == report["action_replay"]["actions"]
    assert topology["action_replay"]["applied"] == report["action_replay"]["applied"]
    assert topology["action_replay"]["noop"] == report["action_replay"]["noops"]
    assert topology["action_replay"]["stale"] == len(
        report["action_replay"]["stale_action_ids"]
    )
    assert topology["action_replay"]["invalid"] == len(
        report["action_replay"]["invalid_actions"]
    )


def test_stale_actions_are_reported_when_reviewed_evidence_is_deleted(tmp_path) -> None:
    store = ProvisionalReviewStore(tmp_path / "review.sqlite3")
    first = _encounter("e1", 1, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    second = _encounter("e2", 2, np.array([0.99, 0.03, 0.0], dtype=np.float32))
    store.save_encounter(first)
    store.save_encounter(second)
    store.append_action("link", "e2", other_encounter_id="e1", action_id="link-private")
    assert store.delete_saved_encounter("e2")

    _gallery, report = build_review_gallery(
        [],
        policy=_policy(),
        store=store,
        backend_id="adaface-test-rgb-v1",
    )
    assert report["action_replay"]["stale_action_ids"] == ["link-private"]
    assert store.status()["saved_encounters"] == 1
    assert store.status()["deleted_encounters"] == 1


def test_deleted_encounter_cannot_rehydrate_from_current_shadow_evidence(tmp_path) -> None:
    store = ProvisionalReviewStore(tmp_path / "review.sqlite3")
    first = _encounter("e1", 1, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    second = _encounter("e2", 2, np.array([0.99, 0.03, 0.0], dtype=np.float32))
    store.save_encounter(first)
    store.save_encounter(second)
    store.append_action("link", "e2", other_encounter_id="e1", action_id="link-private")
    assert store.delete_saved_encounter("e2")

    gallery, report = build_review_gallery(
        [second],
        policy=_policy(),
        store=store,
        backend_id="adaface-test-rgb-v1",
    )
    assert "e2" not in gallery.encounters
    assert report["suppressed_deleted_encounters"] == 1
    assert report["action_replay"]["stale_action_ids"] == ["link-private"]
    with pytest.raises(ValueError, match="tombstoned"):
        store.save_encounter(second)


def test_review_actions_require_frozen_durable_encounters(tmp_path) -> None:
    store = ProvisionalReviewStore(tmp_path / "review.sqlite3")
    first = _encounter("e1", 1, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    second = _encounter("e2", 2, np.array([0.99, 0.03, 0.0], dtype=np.float32))
    store.save_encounter(first)
    with pytest.raises(ValueError, match="frozen durable"):
        store.append_action("link", "e2", other_encounter_id="e1")
    store.save_encounter(second)
    action = store.append_action("link", "e2", other_encounter_id="e1")
    assert action.action == "link"


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes are not meaningful on Windows")
def test_review_store_keeps_durable_biometrics_owner_only(tmp_path) -> None:
    path = tmp_path / "review.sqlite3"
    store = ProvisionalReviewStore(path)
    store.save_encounter(
        _encounter("e1", 1, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    )
    assert path.stat().st_mode & 0o777 == 0o600
    for suffix in ("-wal", "-shm"):
        sidecar = type(path)(str(path) + suffix)
        if sidecar.exists():
            assert sidecar.stat().st_mode & 0o777 == 0o600
