from __future__ import annotations

import json

import numpy as np
import pytest

from pipeline.production.recognition.provisional_gallery import (
    conservative_encounter_similarity,
    EncounterBuilder,
    GalleryPolicy,
    ProvisionalGallery,
    ShadowObservation,
    TrackEpoch,
)


def _epoch(index: int = 1) -> TrackEpoch:
    return TrackEpoch("run", "A", 7, index)


def _observation(
    values: list[float],
    *,
    observation_id: str,
    timestamp_ms: float,
    frame_index: int,
    epoch: TrackEpoch | None = None,
    pad_status: str = "live",
    official_status: str = "unknown",
    official_best_score: float | None = 0.1,
    association_ambiguous: bool = False,
    quality: float = 0.8,
    pose: str = "front",
    face_side: int = 100,
) -> ShadowObservation:
    return ShadowObservation(
        observation_id=observation_id,
        epoch=epoch or _epoch(),
        embedding=np.asarray(values, dtype=np.float32),
        frame_index=frame_index,
        timestamp_ms=timestamp_ms,
        pad_status=pad_status,
        official_status=official_status,
        official_best_score=official_best_score,
        association_ambiguous=association_ambiguous,
        quality_score=quality,
        pose_bucket=pose,
        face_side_px=face_side,
        embedding_norm=20.0,
    )


def _encounter(
    encounter_id: str,
    vectors: list[list[float]],
    *,
    epoch_index: int,
    policy: GalleryPolicy,
):
    builder = EncounterBuilder(policy, _epoch(epoch_index))
    for index, values in enumerate(vectors):
        assert builder.add(_observation(
            values,
            observation_id=f"{encounter_id}-{index}",
            timestamp_ms=1_000.0 + index * 500.0,
            frame_index=index + 1,
            epoch=_epoch(epoch_index),
            pose=("front", "left", "right")[index % 3],
            quality=0.9 - index * 0.01,
        ))
    return builder.finalize(encounter_id=encounter_id)


def test_builder_rejects_evidence_that_can_poison_an_unknown_profile() -> None:
    policy = GalleryPolicy(enrolled_hold_threshold=0.42, minimum_sample_gap_ms=0)
    builder = EncounterBuilder(policy, _epoch())

    assert not builder.add(_observation(
        [1, 0], observation_id="pad", timestamp_ms=1, frame_index=1,
        pad_status="ambiguous",
    ))
    assert not builder.add(_observation(
        [1, 0], observation_id="known", timestamp_ms=2, frame_index=2,
        official_status="hold",
    ))
    assert not builder.add(_observation(
        [1, 0], observation_id="near", timestamp_ms=3, frame_index=3,
        official_best_score=0.42,
    ))
    assert not builder.add(_observation(
        [1, 0], observation_id="ambiguous", timestamp_ms=4, frame_index=4,
        association_ambiguous=True,
    ))
    # Face size is provenance/ranking metadata, not a second acceptance gate.
    # The live pose/PAD/AdaFace path already decided this embedding was usable.
    assert builder.add(_observation(
        [0, 1], observation_id="small", timestamp_ms=5, frame_index=5,
        face_side=20,
    ))
    assert builder.rejections == {
        "pad_not_live": 1,
        "official_identity_not_clear": 1,
        "too_close_to_official_gallery": 1,
        "association_ambiguous": 1,
    }


def test_builder_is_epoch_scoped_and_deduplicates_near_identical_samples() -> None:
    policy = GalleryPolicy(
        enrolled_hold_threshold=0.42,
        minimum_sample_gap_ms=0,
        duplicate_similarity=0.98,
    )
    builder = EncounterBuilder(policy, _epoch(1))
    assert builder.add(_observation(
        [1, 0, 0], observation_id="a", timestamp_ms=1_000, frame_index=1,
        quality=0.7,
    ))
    assert not builder.add(_observation(
        [0.999, 0.01, 0], observation_id="b", timestamp_ms=1_500, frame_index=2,
        quality=0.6,
    ))
    assert builder.add(_observation(
        [0.999, 0.01, 0], observation_id="c", timestamp_ms=2_000, frame_index=3,
        quality=0.9,
    ))
    assert [sample.observation_id for sample in builder.samples] == ["c"]
    with pytest.raises(ValueError, match="another track epoch"):
        builder.add(_observation(
            [1, 0, 0], observation_id="other", timestamp_ms=3_000, frame_index=4,
            epoch=_epoch(2),
        ))


def test_trusted_anchor_selection_does_not_let_one_quality_outlier_own_reference() -> None:
    policy = GalleryPolicy(
        enrolled_hold_threshold=0.42,
        trusted_anchor_budget=3,
        minimum_sample_gap_ms=0,
        duplicate_similarity=0.9999,
    )
    builder = EncounterBuilder(policy, _epoch())
    cluster = [
        [1.0, 0.0, 0.0],
        [0.98, 0.12, 0.0],
        [0.97, -0.14, 0.0],
        [0.96, 0.05, 0.08],
    ]
    for index, vector in enumerate(cluster):
        assert builder.add(_observation(
            vector,
            observation_id=f"good-{index}",
            timestamp_ms=index * 500.0,
            frame_index=index,
            quality=0.7,
            pose=("front", "left", "right", "front")[index],
        ))
    assert builder.add(_observation(
        [0.0, 1.0, 0.0],
        observation_id="high-quality-outlier",
        timestamp_ms=2_500.0,
        frame_index=10,
        quality=1.0,
        pose="up",
        face_side=180,
    ))
    encounter = builder.finalize(encounter_id="e")
    assert encounter.anchor_count == 3
    assert "high-quality-outlier" not in encounter.trusted_sample_ids
    assert encounter.trusted_pairwise_min is not None
    assert encounter.trusted_pairwise_min > 0.9
    assert len(encounter.trusted_provenance) == 3
    assert tuple(item.observation_id for item in encounter.trusted_provenance) == encounter.trusted_sample_ids


def test_similarity_only_suggests_and_never_auto_links_or_expands_anchors() -> None:
    policy = GalleryPolicy(
        enrolled_hold_threshold=0.42,
        minimum_sample_median_similarity=0.4,
        trusted_anchor_budget=3,
        minimum_sample_gap_ms=0,
        duplicate_similarity=0.99999,
    )
    gallery = ProvisionalGallery(policy)
    first = _encounter(
        "first",
        [[1, 0, 0], [0.98, 0.12, 0], [0.98, -0.12, 0]],
        epoch_index=1,
        policy=policy,
    )
    repeat = _encounter(
        "repeat",
        [[0.99, 0.04, 0], [0.98, 0.10, 0], [0.98, -0.09, 0]],
        epoch_index=2,
        policy=policy,
    )
    p1 = gallery.add_encounter(first, profile_id="p1")
    p2 = gallery.add_encounter(repeat, profile_id="p2")
    suggestion = gallery.suggestions("repeat")[0]
    assert p1 == "p1" and p2 == "p2"
    assert suggestion.profile_id == "p1"
    assert suggestion.score > 0.98
    assert gallery.encounter_profile["repeat"] == "p2"
    original_ids = first.trusted_sample_ids

    gallery.link_encounter("repeat", "p1")
    assert gallery.profiles["p1"].trusted_encounter_id == "first"
    assert gallery.encounters["first"].trusted_sample_ids == original_ids
    assert set(gallery.profiles["p1"].encounter_ids) == {"first", "repeat"}


def test_encounter_score_is_conservative_in_both_directions() -> None:
    policy = GalleryPolicy(
        enrolled_hold_threshold=0.42,
        trusted_anchor_budget=3,
        minimum_sample_gap_ms=0,
        duplicate_similarity=0.99999,
    )
    concentrated = _encounter(
        "concentrated",
        [[1, 0], [0.999, 0.04], [0.999, -0.04]],
        epoch_index=1,
        policy=policy,
    )
    broad = _encounter(
        "broad",
        [[1, 0], [0.8, 0.6], [0.8, -0.6]],
        epoch_index=2,
        policy=policy,
    )
    from pipeline.production.recognition.provisional_gallery import encounter_similarity

    forward = encounter_similarity(concentrated, broad)
    reverse = encounter_similarity(broad, concentrated)
    assert conservative_encounter_similarity(concentrated, broad) == pytest.approx(
        min(forward, reverse)
    )


def test_link_is_reversible_and_cannot_link_blocks_review_suggestion() -> None:
    policy = GalleryPolicy(
        enrolled_hold_threshold=0.42,
        minimum_sample_median_similarity=0.4,
        trusted_anchor_budget=3,
        minimum_sample_gap_ms=0,
        duplicate_similarity=0.99999,
    )
    gallery = ProvisionalGallery(policy)
    first = _encounter(
        "e1", [[1, 0], [0.99, 0.08], [0.99, -0.08]],
        epoch_index=1, policy=policy,
    )
    second = _encounter(
        "e2", [[0.99, 0.02], [0.98, 0.10], [0.99, -0.06]],
        epoch_index=2, policy=policy,
    )
    gallery.add_encounter(first, profile_id="p1")
    gallery.add_encounter(second, profile_id="p2")
    gallery.mark_cannot_link("e1", "e2")
    assert gallery.suggestions("e2") == []
    with pytest.raises(ValueError, match="cannot-link"):
        gallery.link_encounter("e2", "p1")

    # A separate clean pair can be explicitly linked and split again.
    third = _encounter(
        "e3", [[0, 1], [0.08, 0.99], [-0.08, 0.99]],
        epoch_index=3, policy=policy,
    )
    gallery.add_encounter(third, profile_id="p3")
    gallery.link_encounter("e3", "p1")
    assert gallery.encounter_profile["e3"] == "p1"
    with pytest.raises(ValueError, match="split encounters"):
        gallery.mark_cannot_link("e1", "e3")
    split = gallery.unlink_encounter("e3", new_profile_id="p4")
    assert split == "p4"
    assert gallery.encounter_profile["e3"] == "p4"


def test_profiles_with_incomplete_anchor_budget_do_not_get_scoring_advantage() -> None:
    policy = GalleryPolicy(
        enrolled_hold_threshold=0.42,
        minimum_sample_median_similarity=0.4,
        trusted_anchor_budget=3,
        minimum_sample_gap_ms=0,
        duplicate_similarity=0.99999,
    )
    gallery = ProvisionalGallery(policy)
    sparse = _encounter("sparse", [[1, 0]], epoch_index=1, policy=policy)
    full = _encounter(
        "full", [[0.99, 0.02], [0.98, 0.10], [0.99, -0.06]],
        epoch_index=2, policy=policy,
    )
    gallery.add_encounter(sparse, profile_id="sparse-profile")
    gallery.add_encounter(full, profile_id="full-profile")
    assert gallery.suggestions("full") == []
    assert gallery.suggestions("sparse") == []


def test_snapshot_never_serializes_embedding_vectors() -> None:
    policy = GalleryPolicy(
        enrolled_hold_threshold=0.42,
        trusted_anchor_budget=3,
        minimum_sample_gap_ms=0,
        duplicate_similarity=0.99999,
    )
    gallery = ProvisionalGallery(policy)
    gallery.add_encounter(
        _encounter(
            "e1", [[1, 0], [0.99, 0.08], [0.99, -0.08]],
            epoch_index=1, policy=policy,
        ),
        profile_id="p1",
    )
    encoded = json.dumps(gallery.snapshot())
    assert "embedding" not in encoded.casefold()
    assert "[1.0, 0.0]" not in encoded
    assert '"automatic_linking": false' in encoded
    assert '"automatic_profile_merge": false' in encoded


def test_suggestions_stay_disabled_until_internal_consistency_floor_is_explicit() -> None:
    policy = GalleryPolicy(
        enrolled_hold_threshold=0.42,
        trusted_anchor_budget=3,
        minimum_sample_gap_ms=0,
        duplicate_similarity=0.99999,
    )
    gallery = ProvisionalGallery(policy)
    gallery.add_encounter(
        _encounter(
            "first", [[1, 0], [0.99, 0.08], [0.99, -0.08]],
            epoch_index=1, policy=policy,
        ),
        profile_id="p1",
    )
    gallery.add_encounter(
        _encounter(
            "repeat", [[0.99, 0.02], [0.98, 0.10], [0.99, -0.06]],
            epoch_index=2, policy=policy,
        ),
        profile_id="p2",
    )
    assert gallery.suggestions("repeat") == []


def test_mixed_encounter_cannot_suggest_from_clean_majority_anchors() -> None:
    policy = GalleryPolicy(
        enrolled_hold_threshold=0.42,
        minimum_sample_median_similarity=0.4,
        max_samples_per_encounter=8,
        trusted_anchor_budget=3,
        minimum_sample_gap_ms=0,
        duplicate_similarity=0.999999,
    )
    gallery = ProvisionalGallery(policy)
    clean = _encounter(
        "clean",
        [[1, 0, 0], [0.99, 0.05, 0], [0.99, -0.05, 0]],
        epoch_index=1,
        policy=policy,
    )
    mixed = _encounter(
        "mixed",
        [
            [1, 0.02, 0], [1, -0.03, 0], [0.99, 0.05, 0],
            [0.99, -0.04, 0], [1, 0.07, 0],
            [0, 1, 0.02], [0, 1, -0.03], [0, 0.99, 0.05],
        ],
        epoch_index=2,
        policy=policy,
    )
    assert mixed.trusted_pairwise_min is not None and mixed.trusted_pairwise_min > 0.99
    assert mixed.minimum_sample_median_similarity is not None
    assert mixed.minimum_sample_median_similarity < 0.1
    gallery.add_encounter(clean, profile_id="clean-profile")
    gallery.add_encounter(mixed, profile_id="mixed-profile")
    assert gallery.suggestions("mixed") == []
    gallery.link_encounter("mixed", "clean-profile")
    with pytest.raises(ValueError, match="internal-consistency"):
        gallery.set_trusted_encounter("clean-profile", "mixed")
