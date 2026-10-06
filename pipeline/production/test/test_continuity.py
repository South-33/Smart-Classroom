from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest

from pipeline.production.continuity import ContinuityOwner, ContinuityStream
from pipeline.production.types import PersonTrack


def _track(
    track_id: int,
    bbox: tuple[int, int, int, int],
    *,
    confidence: float = 0.9,
    stage: str | None = None,
    cost: float | None = None,
    margin: float | None = None,
    reciprocal: bool | None = None,
    pose: bool = False,
) -> PersonTrack:
    return PersonTrack(
        track_id=track_id,
        bbox=bbox,
        confidence=confidence,
        class_id=0,
        class_name="person",
        pose_keypoints=((100.0, 100.0, 0.9),) if pose else None,
        association_stage=stage,
        association_cost=cost,
        association_margin=margin,
        association_reciprocal=reciprocal,
    )


def _stream(
    slot_id: str,
    role: str,
    frame_index: int,
    timestamp_ms: float,
    *tracks: PersonTrack,
) -> ContinuityStream:
    return ContinuityStream(
        slot_id=slot_id,
        camera_role=role,  # type: ignore[arg-type]
        frame_index=frame_index,
        timestamp_ms=timestamp_ms,
        frame_size=(1_000, 1_000),
        tracks=tuple(tracks),
    )


def test_tracklet_exposes_normalized_motion_and_raw_tracker_certainty() -> None:
    owner = ContinuityOwner(run_id="test")
    owner.observe(
        (
            _stream(
                "A",
                "inside",
                1,
                0.0,
                _track(7, (100, 200, 300, 600), stage="new"),
            ),
        )
    )
    update = owner.observe(
        (
            _stream(
                "A",
                "inside",
                2,
                100.0,
                _track(
                    7,
                    (200, 200, 500, 700),
                    confidence=0.8,
                    stage="high",
                    cost=0.2,
                    margin=0.05,
                    reciprocal=False,
                ),
            ),
        )
    )

    assert update.observed_slots == ("A",)
    assert update.sources[0].timestamp_ms == 100.0
    assert len(update.tracks) == 1
    track = update.tracks[0]
    assert track.continuity_id == "continuity:test:0"
    assert track.visible
    assert track.center_x == pytest.approx(0.35)
    assert track.center_y == pytest.approx(0.45)
    assert track.box_width == pytest.approx(0.30)
    assert track.box_height == pytest.approx(0.50)
    assert track.foot_y == pytest.approx(0.70)
    assert track.velocity_x_per_s == pytest.approx(1.5)
    assert track.velocity_y_per_s == pytest.approx(0.5)
    assert track.scale_change_per_s == pytest.approx(1.0)
    assert track.age_ms == pytest.approx(100.0)
    assert track.observations == 2
    assert track.tracker_confidence == pytest.approx(0.8)
    assert track.association_stage == "high"
    assert track.association_cost == pytest.approx(0.2)
    assert track.association_margin == pytest.approx(0.05)
    assert track.association_reciprocal is False


def test_recent_pose_halo_uses_capture_time_and_expires_without_coasting_people() -> None:
    owner = ContinuityOwner(recent_pose_halo_ms=200.0, missing_retention_ms=500.0)

    current = owner.observe(
        (_stream("A", "inside", 1, 1_000.0, _track(7, (100, 100, 400, 900), pose=True)),)
    ).tracks[0]
    assert current.pose_present is True
    assert current.recent_pose is True
    assert current.pose_age_ms == pytest.approx(0.0)

    one_dropout = owner.observe(
        (_stream("A", "inside", 2, 1_100.0, _track(7, (100, 100, 400, 900))),)
    ).tracks[0]
    assert one_dropout.pose_present is False
    assert one_dropout.recent_pose is True
    assert one_dropout.pose_age_ms == pytest.approx(100.0)

    boundary = owner.observe(
        (_stream("A", "inside", 3, 1_200.0, _track(7, (100, 100, 400, 900))),)
    ).tracks[0]
    assert boundary.recent_pose is True
    assert boundary.pose_age_ms == pytest.approx(200.0)

    expired = owner.observe(
        (_stream("A", "inside", 4, 1_200.001, _track(7, (100, 100, 400, 900))),)
    ).tracks[0]
    assert expired.pose_present is False
    assert expired.recent_pose is False
    assert expired.pose_age_ms == pytest.approx(200.001)

    refreshed = owner.observe(
        (_stream("A", "inside", 5, 1_250.0, _track(7, (100, 100, 400, 900), pose=True)),)
    ).tracks[0]
    assert refreshed.pose_present is True
    assert refreshed.recent_pose is True
    assert refreshed.pose_age_ms == pytest.approx(0.0)

    missing = owner.observe((_stream("A", "inside", 6, 1_300.0),)).tracks[0]
    assert missing.visible is False
    assert missing.pose_present is False
    assert missing.recent_pose is False
    assert missing.pose_age_ms is None

    returned_without_pose = owner.observe(
        (_stream("A", "inside", 7, 1_350.0, _track(7, (100, 100, 400, 900))),)
    ).tracks[0]
    assert returned_without_pose.visible is True
    assert returned_without_pose.recent_pose is False
    assert returned_without_pose.pose_age_ms is None


def test_recent_pose_halo_rejects_non_positive_ttl() -> None:
    with pytest.raises(ValueError, match="recent_pose_halo_ms"):
        ContinuityOwner(recent_pose_halo_ms=0.0)


def test_observed_disappearance_is_retained_but_reappearance_starts_new_visible_run() -> None:
    owner = ContinuityOwner(missing_retention_ms=500.0)
    first = owner.observe(
        (_stream("B", "outside", 1, 0.0, _track(3, (500, 200, 800, 900))),)
    )
    continuity_id = first.tracks[0].continuity_id

    missing = owner.observe((_stream("B", "outside", 2, 200.0),))
    assert len(missing.tracks) == 1
    assert not missing.tracks[0].visible
    assert missing.tracks[0].missing_ms == pytest.approx(200.0)

    returned = owner.observe(
        (_stream("B", "outside", 3, 300.0, _track(3, (510, 200, 810, 900))),)
    )
    assert returned.tracks[0].visible
    assert returned.tracks[0].missing_ms == 0.0
    assert returned.tracks[0].continuity_id == continuity_id
    assert returned.tracks[0].visibility_age_ms == 0.0
    assert returned.tracks[0].visibility_observations == 1
    assert returned.tracks[0].observations == 2


def test_uninterrupted_raw_track_keeps_same_continuity_tracklet() -> None:
    owner = ContinuityOwner(missing_retention_ms=500.0)
    first = owner.observe(
        (_stream("B", "outside", 1, 0.0, _track(3, (500, 200, 800, 900))),)
    )
    continuity_id = first.tracks[0].continuity_id

    next_update = owner.observe(
        (_stream("B", "outside", 2, 33.0, _track(3, (510, 200, 810, 900))),)
    )
    assert next_update.tracks[0].continuity_id == continuity_id
    assert next_update.tracks[0].visibility_observations == 2
    assert next_update.tracks[0].observations == 2


def test_unobserved_camera_is_not_converted_into_missing_evidence() -> None:
    owner = ContinuityOwner(missing_retention_ms=100.0)
    owner.observe((_stream("B", "outside", 1, 0.0, _track(3, (500, 200, 800, 900))),))

    skipped = owner.observe((_stream("A", "inside", 2, 500.0),))
    assert skipped.observed_slots == ("A",)
    assert skipped.tracks == ()

    resumed = owner.observe(
        (_stream("B", "outside", 3, 533.0, _track(3, (500, 200, 800, 900))),)
    )
    assert len(resumed.tracks) == 1
    assert resumed.tracks[0].continuity_id == "continuity:0"


def test_expired_tracklet_is_dropped_instead_of_guessing_a_relink() -> None:
    owner = ContinuityOwner(missing_retention_ms=100.0)
    first = owner.observe(
        (_stream("A", "inside", 1, 0.0, _track(1, (100, 100, 400, 900))),)
    )
    first_id = first.tracks[0].continuity_id

    expired = owner.observe((_stream("A", "inside", 2, 150.0),))
    assert expired.tracks == ()

    replacement = owner.observe(
        (_stream("A", "inside", 3, 200.0, _track(2, (100, 100, 400, 900))),)
    )
    assert len(replacement.tracks) == 1
    assert replacement.tracks[0].continuity_id != first_id


def test_clear_drops_all_short_lived_state() -> None:
    owner = ContinuityOwner()
    owner.observe((_stream("A", "inside", 1, 0.0, _track(1, (100, 100, 400, 900))),))
    owner.clear()
    update = owner.observe((_stream("A", "inside", 2, 10.0),))
    assert update.tracks == ()


def test_body_embeddings_stay_private_and_publish_only_soft_cross_camera_relations() -> None:
    owner = ContinuityOwner(run_id="body")
    first = owner.observe(
        (
            _stream("A", "inside", 1, 0.0, _track(1, (100, 100, 400, 900))),
            _stream("B", "outside", 1, 0.0, _track(2, (500, 100, 800, 900))),
        )
    )
    inside_id = next(track.continuity_id for track in first.tracks if track.slot_id == "A")
    outside_id = next(track.continuity_id for track in first.tracks if track.slot_id == "B")

    assert owner.record_body_embedding(
        inside_id,
        timestamp_ms=0.0,
        embedding=np.asarray([1.0, 0.0], dtype=np.float32),
    )
    assert owner.record_body_embedding(
        outside_id,
        timestamp_ms=0.0,
        embedding=np.asarray([0.8, 0.6], dtype=np.float32),
    )

    relations = owner.body_relations(timestamp_ms=50.0)
    assert len(relations) == 1
    relation = relations[0]
    assert relation.inside_continuity_id == inside_id
    assert relation.outside_continuity_id == outside_id
    assert relation.similarity == pytest.approx(0.8)
    assert relation.inside_embedding_age_ms == pytest.approx(50.0)
    assert relation.outside_embedding_age_ms == pytest.approx(50.0)
    assert relation.inside_observation_age_ms == pytest.approx(50.0)
    assert relation.outside_observation_age_ms == pytest.approx(50.0)
    assert relation.inside_embedding_samples == 1
    assert relation.outside_embedding_samples == 1
    assert not any("embedding" in name and name.endswith("vector") for name in asdict(relation))
    assert "similarity" in asdict(relation)

    next_update = owner.observe(
        (
            _stream("A", "inside", 2, 100.0, _track(1, (100, 100, 400, 900))),
            _stream("B", "outside", 2, 100.0, _track(2, (500, 100, 800, 900))),
        )
    )
    assert next_update.body_relations == owner.body_relations(timestamp_ms=100.0)


def test_body_evidence_survives_short_track_memory_but_late_results_cannot_rebind() -> None:
    owner = ContinuityOwner(
        missing_retention_ms=100.0,
        body_evidence_retention_ms=1_000.0,
    )
    first = owner.observe(
        (_stream("A", "inside", 1, 0.0, _track(7, (100, 100, 400, 900))),)
    )
    first_id = first.tracks[0].continuity_id
    assert owner.record_body_embedding(first_id, timestamp_ms=0.0, embedding=[1.0, 0.0])

    expired = owner.observe((_stream("A", "inside", 2, 150.0),))
    assert expired.tracks == ()
    assert owner.continuity_id_for_raw("A", 7) is None
    assert not owner.record_body_embedding(first_id, timestamp_ms=0.0, embedding=[1.0, 0.0])

    outside = owner.observe(
        (_stream("B", "outside", 3, 200.0, _track(3, (500, 100, 800, 900))),)
    )
    outside_id = outside.tracks[0].continuity_id
    assert owner.record_body_embedding(outside_id, timestamp_ms=200.0, embedding=[1.0, 0.0])

    relation = owner.body_relations(timestamp_ms=200.0)[0]
    assert relation.inside_continuity_id == first_id
    assert relation.outside_continuity_id == outside_id
    assert relation.similarity == pytest.approx(1.0)
    assert relation.inside_observation_age_ms == pytest.approx(200.0)

    replacement = owner.observe(
        (_stream("A", "inside", 4, 250.0, _track(7, (120, 100, 420, 900))),)
    )
    replacement_id = replacement.tracks[0].continuity_id
    assert replacement_id != first_id
    assert owner.continuity_id_for_raw("A", 7) == replacement_id
    assert not owner.record_body_embedding(first_id, timestamp_ms=250.0, embedding=[1.0, 0.0])


def test_body_gallery_and_relation_set_are_hard_bounded() -> None:
    owner = ContinuityOwner(
        body_gallery_size=2,
        max_body_tracklets_per_role=2,
    )
    update = owner.observe(
        (
            _stream(
                "A",
                "inside",
                1,
                0.0,
                *(_track(track_id, (100, 100, 400, 900)) for track_id in (1, 2, 3)),
            ),
            _stream(
                "B",
                "outside",
                1,
                0.0,
                *(_track(track_id, (500, 100, 800, 900)) for track_id in (4, 5, 6)),
            ),
        )
    )
    by_raw = {(track.slot_id, track.raw_track_id): track.continuity_id for track in update.tracks}
    for index, ((slot_id, raw_track_id), continuity_id) in enumerate(sorted(by_raw.items())):
        assert owner.record_body_embedding(
            continuity_id,
            timestamp_ms=0.0,
            embedding=[1.0, float(index + 1)],
        )
        assert owner.record_body_embedding(
            continuity_id,
            timestamp_ms=0.0,
            embedding=[1.0, float(index + 2)],
        )
        assert owner.record_body_embedding(
            continuity_id,
            timestamp_ms=0.0,
            embedding=[1.0, float(index + 3)],
        )

    relations = owner.body_relations(timestamp_ms=0.0)
    assert len(relations) == 4
    assert all(relation.inside_embedding_samples == 2 for relation in relations)
    assert all(relation.outside_embedding_samples == 2 for relation in relations)


def test_body_evidence_expires_without_creating_a_hard_link() -> None:
    owner = ContinuityOwner(body_evidence_retention_ms=100.0)
    update = owner.observe(
        (
            _stream("A", "inside", 1, 0.0, _track(1, (100, 100, 400, 900))),
            _stream("B", "outside", 1, 0.0, _track(2, (500, 100, 800, 900))),
        )
    )
    for track in update.tracks:
        assert owner.record_body_embedding(
            track.continuity_id,
            timestamp_ms=0.0,
            embedding=[1.0, 0.0],
        )
    assert owner.body_relations(timestamp_ms=100.0)
    assert owner.body_relations(timestamp_ms=100.001) == ()
