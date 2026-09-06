import pytest

from smartcampus.passage.logic import (
    HandoffTransitionDetector,
    HandoffZone,
    MotionEvidence,
    PassagePolicy,
    PassageReconciler,
    TrackObservation,
    doorway_position_from_image,
    recording_doorway_relevant,
)


def _evidence(
    role: str,
    state: str,
    timestamp_ms: float,
    *,
    track_id: int = 1,
    position: float | None = 0.5,
    label: str | None = None,
) -> MotionEvidence:
    return MotionEvidence(
        slot_id="A" if role == "inside" else "B",
        camera_role=role,  # type: ignore[arg-type]
        track_id=track_id,
        timestamp_ms=timestamp_ms,
        state=state,  # type: ignore[arg-type]
        confidence=0.9,
        doorway_position=position,
        identity_label=label,
        identity_confident=label is not None,
    )


def _reconciler(*, shadow_only: bool = False) -> PassageReconciler:
    return PassageReconciler(
        PassagePolicy(
            enabled=True,
            shadow_only=shadow_only,
            minimum_transition_ms=100,
            maximum_transition_ms=2_000,
            pending_ttl_ms=3_000,
        )
    )


def test_outside_approach_then_inside_emergence_confirms_entry() -> None:
    reconciler = _reconciler(shadow_only=True)

    assert reconciler.observe(_evidence("outside", "approach_handoff", 1_000, label="John")) == ()
    events = reconciler.observe(_evidence("inside", "emerge_handoff", 1_600, track_id=42))

    assert len(events) == 1
    assert events[0].direction == "entry"
    assert events[0].status == "confirmed"
    assert events[0].identity_label == "John"
    assert reconciler.snapshot()["occupancy"]["total"] == 0


def test_production_run_scope_prevents_passage_id_collisions() -> None:
    first = PassageReconciler(
        PassagePolicy(enabled=True, shadow_only=True),
        run_id="engine-a",
    )
    second = PassageReconciler(
        PassagePolicy(enabled=True, shadow_only=True),
        run_id="engine-b",
    )

    first.observe(_evidence("outside", "approach_handoff", 1_000))
    second.observe(_evidence("outside", "approach_handoff", 1_000))

    assert first._pending[0].event_id == "passage:engine-a:0"
    assert second._pending[0].event_id == "passage:engine-b:0"
    assert first.snapshot()["run_id"] == "engine-a"


def test_late_identity_update_increments_event_revision_without_changing_id() -> None:
    reconciler = _reconciler(shadow_only=True)
    reconciler.observe(_evidence("outside", "approach_handoff", 1_000))
    emitted = reconciler.observe(_evidence("inside", "emerge_handoff", 1_600, track_id=42))
    original = emitted[0]

    assert reconciler.resolve_identity("A", 42, "Alice", timestamp_ms=2_000)
    revised = reconciler.events[0]

    assert revised.event_id == original.event_id
    assert revised.revision > original.revision
    assert revised.identity_label == "Alice"


def test_named_handoff_soft_links_only_the_exact_unidentified_arrival_track() -> None:
    reconciler = _reconciler(shadow_only=False)

    reconciler.observe(_evidence("outside", "approach_handoff", 1_000, label="John"))
    reconciler.observe(_evidence("inside", "emerge_handoff", 1_600, track_id=42))

    assert reconciler.track_identity_link("A", 42) == {
        "event_id": "passage-0",
        "label": "John",
        "confidence": 0.9,
        "linked_at_ms": 1600.0,
        "last_seen_at_ms": 1600.0,
        "status": "provisional",
        "observed_label": None,
        "resolved_at_ms": None,
    }
    assert reconciler.track_identity_link("B", 1) is None


def test_exact_track_face_evidence_verifies_or_conflicts_with_soft_identity() -> None:
    verified = _reconciler(shadow_only=True)
    verified.observe(_evidence("outside", "approach_handoff", 1_000, label="John"))
    verified.observe(_evidence("inside", "emerge_handoff", 1_600, track_id=42))

    assert verified.resolve_identity("A", 42, "John", timestamp_ms=2_000)
    assert verified.track_identity_link("A", 42)["status"] == "verified"
    assert verified.track_identity_link("A", 42)["observed_label"] == "John"

    conflict = _reconciler(shadow_only=True)
    conflict.observe(_evidence("outside", "approach_handoff", 1_000, label="John"))
    conflict.observe(_evidence("inside", "emerge_handoff", 1_600, track_id=42))

    assert conflict.resolve_identity("A", 42, "Jane", timestamp_ms=2_000)
    assert conflict.track_identity_link("A", 42)["status"] == "conflict"
    assert conflict.track_identity_link("A", 42)["observed_label"] == "Jane"
    assert conflict.events[0].identity_label is None


def test_soft_identity_lives_only_while_its_exact_track_is_active() -> None:
    reconciler = _reconciler(shadow_only=True)
    reconciler.observe(_evidence("outside", "approach_handoff", 1_000, label="John"))
    reconciler.observe(_evidence("inside", "emerge_handoff", 1_600, track_id=42))

    reconciler.retain_identity_links({("A", 42)}, timestamp_ms=2_000)
    assert reconciler.track_identity_link("A", 42) is not None

    reconciler.retain_identity_links(set(), timestamp_ms=3_900)
    assert reconciler.track_identity_link("A", 42) is not None

    reconciler.retain_identity_links(set(), timestamp_ms=4_100)
    assert reconciler.track_identity_link("A", 42) is None


def test_soft_identity_does_not_age_while_its_camera_is_unobserved() -> None:
    reconciler = _reconciler(shadow_only=True)
    reconciler.observe(_evidence("outside", "approach_handoff", 1_000, label="John"))
    reconciler.observe(_evidence("inside", "emerge_handoff", 1_600, track_id=42))

    reconciler.retain_identity_links(
        set(),
        timestamp_ms=20_000,
        observed_slots={"B"},
    )
    assert reconciler.track_identity_link("A", 42) is not None

    reconciler.retain_identity_links(
        set(),
        timestamp_ms=20_001,
        observed_slots={"A", "B"},
    )
    assert reconciler.track_identity_link("A", 42) is None


def test_inside_evidence_can_arrive_before_earlier_timestamped_outside_evidence() -> None:
    reconciler = _reconciler()

    assert reconciler.observe(_evidence("inside", "emerge_handoff", 1_600, track_id=42)) == ()
    events = reconciler.observe(_evidence("outside", "approach_handoff", 1_000, label="John"))

    assert len(events) == 1
    assert events[0].direction == "entry"


def test_repeated_emergence_does_not_duplicate_a_confirmed_event() -> None:
    reconciler = _reconciler()

    reconciler.observe(_evidence("outside", "approach_handoff", 1_000))
    reconciler.observe(_evidence("inside", "emerge_handoff", 1_600, track_id=42))
    assert reconciler.observe(_evidence("inside", "emerge_handoff", 1_700, track_id=42)) == ()
    assert len([event for event in reconciler.events if event.status == "confirmed"]) == 1


def test_crowded_passage_batch_uses_global_pairing_instead_of_greedy_order() -> None:
    reconciler = _reconciler(shadow_only=True)

    # Two people approach the inside handoff edge. The first outside arrival
    # is geometrically compatible with both, but slightly prefers source 2.
    # The second arrival can only match source 2. A greedy first-arrival match
    # would therefore strand one real exit.
    assert reconciler.observe(
        _evidence(
            "inside",
            "approach_handoff",
            1_000,
            track_id=1,
            position=0.10,
        )
    ) == ()
    assert reconciler.observe(
        _evidence(
            "inside",
            "approach_handoff",
            1_000,
            track_id=2,
            position=0.50,
        )
    ) == ()

    events = reconciler.observe_many(
        (
            _evidence(
                "outside",
                "emerge_handoff",
                1_500,
                track_id=11,
                position=0.35,
            ),
            _evidence(
                "outside",
                "emerge_handoff",
                1_600,
                track_id=12,
                position=0.55,
            ),
        )
    )

    confirmed = [event for event in events if event.status == "confirmed"]
    assert len(confirmed) == 2
    assert {
        (event.source.track_id, event.arrival.track_id)
        for event in confirmed
        if event.arrival is not None
    } == {(1, 11), (2, 12)}
    assert reconciler.snapshot()["pending"] == 0


def test_crowded_passage_batch_can_pair_two_fresh_crossings_together() -> None:
    reconciler = _reconciler(shadow_only=True)

    events = reconciler.observe_many(
        (
            _evidence("inside", "approach_handoff", 1_000, track_id=1, position=0.10),
            _evidence("inside", "approach_handoff", 1_020, track_id=2, position=0.50),
            _evidence("outside", "emerge_handoff", 1_500, track_id=11, position=0.12),
            _evidence("outside", "emerge_handoff", 1_540, track_id=12, position=0.52),
        )
    )

    confirmed = [event for event in events if event.status == "confirmed"]
    assert len(confirmed) == 2
    assert {
        (event.source.track_id, event.arrival.track_id)
        for event in confirmed
        if event.arrival is not None
    } == {(1, 11), (2, 12)}


def test_consumed_track_can_reverse_direction_and_cross_again() -> None:
    reconciler = _reconciler()

    reconciler.observe(_evidence("inside", "approach_handoff", 1_000))
    reconciler.observe(_evidence("outside", "emerge_handoff", 1_300, track_id=9))
    reconciler.observe(_evidence("outside", "approach_handoff", 1_900, track_id=9))
    reconciler.observe(_evidence("inside", "emerge_handoff", 2_200, track_id=12))

    confirmed = [event.direction for event in reconciler.events if event.status == "confirmed"]
    assert confirmed == ["exit", "entry"]


def test_inside_approach_then_outside_emergence_confirms_exit() -> None:
    reconciler = _reconciler()

    reconciler.observe(_evidence("inside", "approach_handoff", 1_000, label="John"))
    events = reconciler.observe(_evidence("outside", "emerge_handoff", 1_600, track_id=42))

    assert len(events) == 1
    assert events[0].direction == "exit"
    assert events[0].identity_label == "John"


def test_mismatched_named_evidence_never_confirms_handoff() -> None:
    reconciler = _reconciler()

    reconciler.observe(_evidence("outside", "approach_handoff", 1_000, label="John"))
    events = reconciler.observe(_evidence("inside", "emerge_handoff", 1_600, label="Jane"))

    assert events == ()
    assert reconciler.snapshot()["pending"] == 2


def test_track_loss_or_pass_by_never_creates_an_event() -> None:
    reconciler = _reconciler()

    assert reconciler.observe(_evidence("outside", "pass_by", 1_000)) == ()
    expired = reconciler.observe(_evidence("outside", "other", 5_000))

    assert expired == ()
    assert reconciler.events == ()


def test_lateral_distance_rejects_incompatible_handoff() -> None:
    reconciler = _reconciler()

    reconciler.observe(_evidence("outside", "approach_handoff", 1_000, position=0.0))
    assert reconciler.observe(_evidence("inside", "emerge_handoff", 1_500, position=1.0)) == ()


def test_confirmed_anonymous_entry_can_be_resolved_by_later_identity() -> None:
    reconciler = _reconciler(shadow_only=False)

    reconciler.observe(_evidence("outside", "approach_handoff", 1_000))
    reconciler.observe(_evidence("inside", "emerge_handoff", 1_600, track_id=4))

    assert reconciler.snapshot()["occupancy"] == {
        "total": 0,
        "named": [],
        "named_details": [],
        "anonymous": 0,
        "uncertain": [],
    }
    assert reconciler.resolve_identity("A", 4, "John", timestamp_ms=1_700)
    assert reconciler.events[0].identity_label == "John"
    assert reconciler.events[0].arrival is not None
    assert reconciler.events[0].arrival.identity_label == "John"
    assert reconciler.snapshot()["occupancy"] == {
        "total": 1,
        "named": ["John"],
        "named_details": [
            {
                "label": "John",
                "confidence": 0.9,
                "source": "handoff",
                "last_seen_at_ms": 1600.0,
            }
        ],
        "anonymous": 0,
        "uncertain": [],
    }


def test_identity_seen_before_crossing_is_attached_to_later_event() -> None:
    reconciler = _reconciler(shadow_only=False)

    assert reconciler.resolve_identity("A", 7, "John", timestamp_ms=900)
    reconciler.observe(_evidence("inside", "approach_handoff", 1_000, track_id=7))
    events = reconciler.observe(
        _evidence("outside", "emerge_handoff", 1_600, track_id=9)
    )

    assert len(events) == 1
    assert events[0].direction == "exit"
    assert events[0].identity_label == "John"
    assert events[0].source.identity_label == "John"


def test_shadow_passage_history_can_gain_identity_without_changing_occupancy() -> None:
    reconciler = _reconciler(shadow_only=True)

    reconciler.observe(_evidence("outside", "approach_handoff", 1_000, track_id=3))
    reconciler.observe(_evidence("inside", "emerge_handoff", 1_600, track_id=4))

    assert reconciler.resolve_identity("A", 4, "John", timestamp_ms=1_700)
    assert reconciler.events[0].identity_label == "John"
    assert reconciler.snapshot()["occupancy"]["total"] == 0


def test_inside_identity_fallback_adds_a_named_occupant_without_a_crossing() -> None:
    reconciler = _reconciler(shadow_only=False)

    assert reconciler.ensure_inside_identity(
        "John",
        timestamp_ms=2_000,
        confidence=0.88,
        arrival_slot_id="A",
        arrival_track_id=7,
    )
    assert not reconciler.ensure_inside_identity(
        "John",
        timestamp_ms=2_100,
        confidence=0.90,
        arrival_slot_id="A",
        arrival_track_id=7,
    )
    occupancy = reconciler.snapshot()["occupancy"]
    assert occupancy["total"] == 1
    assert occupancy["named"] == ["John"]
    assert occupancy["named_details"][0]["confidence"] == 0.9


def test_outside_identity_sighting_clears_stale_named_presence() -> None:
    reconciler = _reconciler(shadow_only=False)
    reconciler.ensure_inside_identity(
        "John",
        timestamp_ms=2_000,
        confidence=0.9,
        arrival_slot_id="A",
        arrival_track_id=7,
    )

    assert reconciler.ensure_outside_identity("John")
    assert reconciler.snapshot()["occupancy"] == {
        "total": 0,
        "named": [],
        "named_details": [],
        "anonymous": 0,
        "uncertain": [],
    }


def test_outside_identity_sighting_never_removes_anonymous_occupant() -> None:
    reconciler = _reconciler(shadow_only=False)
    reconciler.observe(_evidence("outside", "approach_handoff", 1_000))
    reconciler.observe(_evidence("inside", "emerge_handoff", 1_600, track_id=4))

    assert not reconciler.ensure_outside_identity("John")
    assert reconciler.snapshot()["occupancy"] == {
        "total": 0,
        "named": [],
        "named_details": [],
        "anonymous": 0,
        "uncertain": [],
    }


def test_pending_handoff_expires_without_changing_occupancy() -> None:
    reconciler = _reconciler(shadow_only=False)

    reconciler.observe(_evidence("outside", "approach_handoff", 1_000))
    events = reconciler.observe(_evidence("outside", "other", 5_000))

    assert len(events) == 1
    assert events[0].status == "expired"
    assert reconciler.snapshot()["occupancy"]["total"] == 0


def test_pending_handoff_expires_when_time_advances_in_a_quiet_scene() -> None:
    reconciler = _reconciler(shadow_only=False)

    reconciler.observe(_evidence("outside", "approach_handoff", 1_000))
    events = reconciler.advance(5_000)

    assert len(events) == 1
    assert events[0].status == "expired"
    assert reconciler.snapshot()["pending"] == 0
    assert reconciler.snapshot()["occupancy"]["total"] == 0


def test_doorway_coordinate_is_calculated_in_the_camera_image_plane() -> None:
    line = (0.2, 0.8, 0.8, 0.8)

    assert doorway_position_from_image((150, 300, 250, 800), (1_000, 1_000), line) == 0.0
    assert doorway_position_from_image((750, 300, 850, 800), (1_000, 1_000), line) == 1.0
    assert doorway_position_from_image((450, 300, 550, 800), (1_000, 1_000), line) == pytest.approx(0.5)


def _track(
    role: str,
    track_id: int,
    timestamp_ms: float,
    bbox: tuple[int, int, int, int],
) -> TrackObservation:
    return TrackObservation(
        slot_id="A" if role == "inside" else "B",
        camera_role=role,  # type: ignore[arg-type]
        track_id=track_id,
        timestamp_ms=timestamp_ms,
        frame_index=round(timestamp_ms / 33.3),
        bbox=bbox,
        frame_size=(1_000, 1_000),
    )


def test_handoff_transition_detector_uses_stable_zone_endpoints() -> None:
    detector = HandoffTransitionDetector(
        {
            "inside": HandoffZone(0.0, 0.45, minimum_box_height=0.50),
            "outside": HandoffZone(0.60, 1.0, minimum_box_height=0.50),
        },
        missing_after_ms=200.0,
        minimum_observations=3,
    )
    track = _track("outside", 4, 1_000, (650, 100, 950, 1_000))

    assert detector.observe([track], timestamp_ms=1_000) == ()
    assert detector.observe(
        [_track("outside", 4, 1_033, track.bbox)],
        timestamp_ms=1_033,
    ) == ()
    emerged = detector.observe(
        [_track("outside", 4, 1_066, track.bbox)],
        timestamp_ms=1_066,
    )
    assert [item.state for item in emerged] == ["emerge_handoff"]

    assert detector.observe([], timestamp_ms=1_200) == ()
    approach = detector.observe([], timestamp_ms=1_300)
    assert [item.state for item in approach] == ["approach_handoff"]


def test_handoff_transition_detector_does_not_retire_unobserved_camera_tracks() -> None:
    detector = HandoffTransitionDetector(
        {
            "inside": HandoffZone(0.0, 0.45, minimum_box_height=0.50),
            "outside": HandoffZone(0.60, 1.0, minimum_box_height=0.50),
        },
        missing_after_ms=200.0,
        minimum_observations=3,
    )
    inside = _track("inside", 4, 1_000, (50, 350, 350, 1_000))

    for timestamp_ms in (1_000, 1_033, 1_066):
        observation = _track("inside", 4, timestamp_ms, inside.bbox)
        detector.observe(
            [observation],
            timestamp_ms=timestamp_ms,
            observed_slots={"A", "B"},
        )

    # Camera A is signal-gated here. Even a long wall-clock gap must not be
    # interpreted as the person leaving through the handoff zone.
    assert detector.observe(
        [],
        timestamp_ms=2_000,
        observed_slots={"B"},
    ) == ()

    # Once A is genuinely processed again and the track is absent, the saved
    # endpoint can become approach evidence using its original capture time.
    approach = detector.observe(
        [],
        timestamp_ms=2_001,
        observed_slots={"A", "B"},
    )
    assert [item.state for item in approach] == ["approach_handoff"]
    assert approach[0].timestamp_ms == 1_066


def test_handoff_transition_detector_recovers_from_partial_first_arrival_box() -> None:
    detector = HandoffTransitionDetector(
        {
            "inside": HandoffZone(0.0, 0.45, minimum_box_height=0.50),
            "outside": HandoffZone(0.60, 1.0, minimum_box_height=0.50),
        },
        missing_after_ms=220.0,
        minimum_observations=3,
    )

    assert detector.observe(
        [_track("inside", 4, 1_000, (50, 600, 350, 1_000))],
        timestamp_ms=1_000,
    ) == ()
    assert detector.observe(
        [_track("inside", 4, 1_066, (50, 400, 350, 1_000))],
        timestamp_ms=1_066,
    ) == ()
    emerged = detector.observe(
        [_track("inside", 4, 1_132, (50, 350, 350, 1_000))],
        timestamp_ms=1_132,
    )

    assert [item.state for item in emerged] == ["emerge_handoff"]
    assert emerged[0].timestamp_ms == 1_066


def test_handoff_transition_detector_rejects_a_late_move_into_the_zone() -> None:
    detector = HandoffTransitionDetector(
        {
            "inside": HandoffZone(0.0, 0.45, minimum_box_height=0.50),
            "outside": HandoffZone(0.60, 1.0, minimum_box_height=0.50),
        },
        missing_after_ms=220.0,
        minimum_observations=3,
    )

    assert detector.observe(
        [_track("inside", 4, 1_000, (500, 350, 800, 1_000))],
        timestamp_ms=1_000,
    ) == ()
    assert detector.observe(
        [_track("inside", 4, 1_300, (50, 350, 350, 1_000))],
        timestamp_ms=1_300,
    ) == ()
    assert detector.observe(
        [_track("inside", 4, 1_333, (50, 350, 350, 1_000))],
        timestamp_ms=1_333,
    ) == ()


def test_handoff_transition_detector_rejects_small_edge_track() -> None:
    detector = HandoffTransitionDetector(
        {
            "inside": HandoffZone(0.0, 0.45, minimum_box_height=0.50),
            "outside": HandoffZone(0.60, 1.0, minimum_box_height=0.50),
        },
        minimum_observations=1,
    )
    small = _track("outside", 4, 1_000, (700, 500, 900, 900))

    assert detector.observe([small], timestamp_ms=1_000) == ()
    assert detector.flush(2_000) == ()


def test_event_history_stays_bounded() -> None:
    reconciler = _reconciler()

    for index in range(600):
        base_ms = 1_000.0 + index * 10_000.0
        reconciler.observe(
            _evidence("outside", "approach_handoff", base_ms, track_id=index * 2)
        )
        reconciler.observe(
            _evidence("inside", "emerge_handoff", base_ms + 500, track_id=index * 2 + 1)
        )

    events = reconciler.events
    assert len(events) == 500
    assert reconciler.snapshot()["event_history_total"] == 600
    # The oldest crossings were dropped; the newest are intact.
    assert events[-1].timestamp_ms == 1_000.0 + 599 * 10_000.0 + 500
    assert all(event.status == "confirmed" for event in events)


def test_repeated_identity_resolution_does_not_rewalk_history() -> None:
    reconciler = _reconciler(shadow_only=True)

    reconciler.observe(_evidence("outside", "approach_handoff", 1_000))
    reconciler.observe(_evidence("inside", "emerge_handoff", 1_600, track_id=4))

    assert reconciler.resolve_identity("A", 4, "John", timestamp_ms=1_700)
    history_after_first = reconciler.events
    assert history_after_first[0].identity_label == "John"

    # The engine repeats this call for every accepted snapshot while the
    # person stays visible; a repeat must be a cheap no-op.
    assert not reconciler.resolve_identity("A", 4, "John", timestamp_ms=1_800)
    assert reconciler.events == history_after_first


def test_recording_doorway_relevant_is_bidirectional_but_rejects_outside_walkby():
    frame = (1000, 1000)
    assert recording_doorway_relevant("inside", (100, 350, 450, 1000), frame)
    assert recording_doorway_relevant("inside", (100, 500, 300, 800), frame, has_pose=True)
    assert recording_doorway_relevant("outside", (600, 500, 900, 1000), frame)
    assert not recording_doorway_relevant("outside", (50, 500, 350, 1000), frame)
    assert not recording_doorway_relevant("outside", (600, 600, 900, 900), frame)
