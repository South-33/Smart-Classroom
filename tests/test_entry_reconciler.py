from __future__ import annotations

from smartcampus.entry_reconciler import (
    CONFIRMED,
    EXPIRED,
    PENDING,
    PROVISIONAL,
    REJECTED,
    DoorEntryReconciler,
    EntryHypothesis,
    PresenceObservation,
    ReconcilerConfig,
    identity_key_from_snapshot,
)


def _hypothesis(**overrides) -> EntryHypothesis:
    payload = {
        "camera_id": "room-a:outside_cam",
        "track_id": 11,
        "timestamp_ms": 60_000.0,
        "frame_index": 100,
        "confidence": 0.82,
        "identity_key": "student:south",
        "label": "South",
        "evidence": "partial doorway commit; track lost before deterministic confirmation",
    }
    payload.update(overrides)
    return EntryHypothesis(**payload)


def _observation(**overrides) -> PresenceObservation:
    payload = {
        "camera_id": "room-a:inside_cam",
        "camera_role": "inside_cam",
        "track_id": 21,
        "timestamp_ms": 120_000.0,
        "frame_index": 320,
        "confidence": 0.92,
        "identity_key": "student:south",
        "label": "South",
        "evidence": "inside camera accepted face identity",
        "doorway_arrival": True,
    }
    payload.update(overrides)
    return PresenceObservation(**payload)


def test_pending_entry_becomes_provisional_then_confirmed_after_settlement() -> None:
    reconciler = DoorEntryReconciler(ReconcilerConfig(provisional_settlement_ms=10_000.0))
    pending = reconciler.add_entry_hypothesis(_hypothesis())

    assert pending is not None
    assert pending.status == PENDING

    updated = reconciler.observe_presence(_observation())

    assert [event.event_id for event in updated] == [pending.event_id]
    assert updated[0].status == PROVISIONAL
    assert updated[0].confidence > 0.95
    assert updated[0].confirmed_by_camera_id == "room-a:inside_cam"
    assert updated[0].evidence[-1]["kind"] == "inside_provisional_confirmation"
    assert reconciler.pending_events() == []

    finalized = reconciler.finalize_provisional(130_001.0)

    assert finalized == [updated[0]]
    assert updated[0].status == CONFIRMED
    assert updated[0].evidence[-1]["kind"] == "settled_confirmation"
    assert reconciler.confirmed_events() == [updated[0]]


def test_late_inside_observation_does_not_confirm_pending_entry() -> None:
    reconciler = DoorEntryReconciler(ReconcilerConfig(inside_confirm_window_ms=30_000.0))
    pending = reconciler.add_entry_hypothesis(_hypothesis(timestamp_ms=60_000.0))

    updated = reconciler.observe_presence(_observation(timestamp_ms=120_001.0))

    assert updated == []
    assert pending is not None
    assert pending.status == PENDING


def test_medium_confidence_entry_needs_close_inside_arrival() -> None:
    reconciler = DoorEntryReconciler(ReconcilerConfig(medium_inside_confirm_window_ms=20_000.0))
    pending = reconciler.add_entry_hypothesis(_hypothesis(confidence=0.52, timestamp_ms=60_000.0))

    updated = reconciler.observe_presence(_observation(timestamp_ms=95_000.0))

    assert updated == []
    assert pending is not None
    assert pending.status == PENDING


def test_generic_inside_presence_does_not_confirm_entry() -> None:
    reconciler = DoorEntryReconciler()
    pending = reconciler.add_entry_hypothesis(_hypothesis())

    updated = reconciler.observe_presence(_observation(doorway_arrival=False))

    assert updated == []
    assert pending is not None
    assert pending.status == PENDING


def test_unidentified_doorway_candidate_blocks_nearby_inside_confirmation() -> None:
    reconciler = DoorEntryReconciler(ReconcilerConfig(min_confirmable_pending_confidence=0.5))
    false_identified = reconciler.add_entry_hypothesis(_hypothesis(confidence=0.62, timestamp_ms=60_000.0))
    unknown = reconciler.add_entry_hypothesis(
        _hypothesis(
            track_id=12,
            confidence=0.70,
            identity_key=None,
            label="Guest",
            timestamp_ms=70_000.0,
        )
    )

    updated = reconciler.observe_presence(_observation(timestamp_ms=82_000.0))

    assert false_identified is not None
    assert unknown is not None
    assert updated == []
    assert false_identified.status == PENDING
    assert unknown.status == PENDING


def test_lower_confidence_same_identity_candidate_blocks_ambiguous_match() -> None:
    reconciler = DoorEntryReconciler(
        ReconcilerConfig(min_confirmable_pending_confidence=0.5, identity_episode_merge_ms=5_000.0)
    )
    earlier = reconciler.add_entry_hypothesis(_hypothesis(confidence=0.60, timestamp_ms=60_000.0))
    later = reconciler.add_entry_hypothesis(_hypothesis(track_id=12, confidence=0.62, timestamp_ms=70_000.0))

    updated = reconciler.observe_presence(_observation(timestamp_ms=90_000.0))

    assert earlier is not None
    assert later is not None
    assert later is not earlier
    assert updated == []
    assert earlier.status == PENDING
    assert later.status == PENDING


def test_same_identity_doorway_hypotheses_merge_into_one_episode() -> None:
    reconciler = DoorEntryReconciler(ReconcilerConfig(min_confirmable_pending_confidence=0.5))
    first = reconciler.add_entry_hypothesis(_hypothesis(confidence=0.52, timestamp_ms=60_000.0))
    second = reconciler.add_entry_hypothesis(_hypothesis(track_id=12, confidence=0.70, timestamp_ms=90_000.0))

    updated = reconciler.observe_presence(_observation(timestamp_ms=100_000.0))

    assert first is not None
    assert second is first
    assert first.confidence > 0.8
    assert updated == [first]
    assert first.status == PROVISIONAL
    assert any(item["kind"] == "merged_doorway_hypothesis" for item in first.evidence)


def test_outside_observation_rejects_provisional_entry_before_settlement() -> None:
    reconciler = DoorEntryReconciler(ReconcilerConfig(provisional_settlement_ms=60_000.0))
    pending = reconciler.add_entry_hypothesis(_hypothesis())
    provisional = reconciler.observe_presence(_observation(timestamp_ms=80_000.0))

    rejected = reconciler.observe_presence(
        _observation(
            camera_id="room-a:outside_cam",
            camera_role="outside_cam",
            timestamp_ms=90_000.0,
            confidence=0.91,
        )
    )

    assert pending is not None
    assert provisional == [pending]
    assert rejected == [pending]
    assert pending.status == REJECTED
    assert pending.evidence[-1]["kind"] == "outside_rejection"


def test_already_inside_identity_does_not_confirm_later_doorway_hypothesis() -> None:
    reconciler = DoorEntryReconciler(ReconcilerConfig(inside_presence_stale_ms=60_000.0))
    assert reconciler.observe_presence(_observation(timestamp_ms=55_000.0)) == []
    pending = reconciler.add_entry_hypothesis(_hypothesis(timestamp_ms=60_000.0))

    updated = reconciler.observe_presence(_observation(timestamp_ms=75_000.0))

    assert updated == []
    assert pending is not None
    assert pending.status == PENDING


def test_different_identity_does_not_confirm_pending_entry() -> None:
    reconciler = DoorEntryReconciler()
    pending = reconciler.add_entry_hypothesis(_hypothesis(identity_key="student:south"))

    updated = reconciler.observe_presence(_observation(identity_key="student:north", label="North"))

    assert updated == []
    assert pending is not None
    assert pending.status == PENDING
    assert reconciler.pending_events() == [pending]


def test_unidentified_pending_entry_stays_unresolved() -> None:
    reconciler = DoorEntryReconciler()
    pending = reconciler.add_entry_hypothesis(_hypothesis(identity_key=None, label="Guest"))

    updated = reconciler.observe_presence(_observation(identity_key="student:south"))

    assert updated == []
    assert pending is not None
    assert pending.status == PENDING
    assert pending.identity_key is None


def test_inside_arrival_can_resolve_unidentified_doorway_hypothesis() -> None:
    reconciler = DoorEntryReconciler()
    pending = reconciler.add_entry_hypothesis(
        _hypothesis(identity_key=None, label="Guest", confidence=0.58, timestamp_ms=60_000.0)
    )

    updated = reconciler.observe_presence(_observation(timestamp_ms=75_000.0))

    assert pending is not None
    assert updated == [pending]
    assert pending.status == PROVISIONAL
    assert pending.identity_key == "student:south"
    assert pending.label == "South"
    assert any(item["kind"] == "anonymous_identity_handoff" for item in pending.evidence)


def test_outside_observation_can_reject_anonymous_handoff_before_settlement() -> None:
    reconciler = DoorEntryReconciler(ReconcilerConfig(provisional_settlement_ms=60_000.0))
    pending = reconciler.add_entry_hypothesis(
        _hypothesis(identity_key=None, label="Guest", confidence=0.58, timestamp_ms=60_000.0)
    )
    provisional = reconciler.observe_presence(_observation(timestamp_ms=75_000.0))

    rejected = reconciler.observe_presence(
        _observation(
            camera_id="room-a:outside_cam",
            camera_role="outside_cam",
            timestamp_ms=80_000.0,
            confidence=0.91,
        )
    )

    assert pending is not None
    assert provisional == [pending]
    assert rejected == [pending]
    assert pending.status == REJECTED


def test_outside_observation_can_reject_recent_pending_entry() -> None:
    reconciler = DoorEntryReconciler()
    pending = reconciler.add_entry_hypothesis(_hypothesis())

    rejected = reconciler.observe_presence(
        _observation(
            camera_id="room-a:outside_cam",
            camera_role="outside_cam",
            timestamp_ms=62_000.0,
            confidence=0.91,
        )
    )

    assert pending is not None
    assert rejected == [pending]
    assert pending.status == REJECTED
    assert pending.rejected_by_camera_id == "room-a:outside_cam"
    assert pending.evidence[-1]["kind"] == "outside_rejection"


def test_stale_pending_entry_expires_without_a_matching_inside_observation() -> None:
    reconciler = DoorEntryReconciler(ReconcilerConfig(confirmation_window_ms=1_000.0))
    pending = reconciler.add_entry_hypothesis(_hypothesis(timestamp_ms=10_000.0))

    expired = reconciler.expire_stale(11_500.0)

    assert pending is not None
    assert expired == [pending]
    assert pending.status == EXPIRED
    assert pending.evidence[-1]["kind"] == "expired"


def test_motion_handoff_confirms_one_anonymous_approach() -> None:
    reconciler = DoorEntryReconciler(ReconcilerConfig(motion_handoff_window_ms=8_000.0))
    pending = reconciler.add_entry_hypothesis(
        _hypothesis(identity_key=None, label="Unknown", timestamp_ms=10_000.0)
    )

    updated = reconciler.observe_doorway_arrival(
        _observation(
            identity_key=None,
            label="Unknown",
            timestamp_ms=14_000.0,
            track_id=31,
        )
    )

    assert pending is not None
    assert updated == [pending]
    assert pending.status == CONFIRMED
    assert pending.confirmed_by_track_id == 31
    assert pending.evidence[-1]["kind"] == "inside_motion_confirmation"


def test_paired_motion_can_keep_weak_hall_evidence_without_weakening_legacy_gate() -> None:
    reconciler = DoorEntryReconciler()

    assert reconciler.add_entry_hypothesis(_hypothesis(confidence=0.02)) is None
    pending = reconciler.add_entry_hypothesis(
        _hypothesis(
            confidence=0.02,
            source="paired_motion",
            identity_key=None,
            label="Unknown",
            timestamp_ms=10_000.0,
        )
    )
    updated = reconciler.observe_doorway_arrival(
        _observation(identity_key=None, label="Unknown", timestamp_ms=14_000.0, track_id=31)
    )

    assert pending is not None
    assert pending.source == "paired_motion"
    assert pending.evidence[0]["kind"] == "outside_motion_approach"
    assert updated == [pending]
    assert pending.status == CONFIRMED


def test_track_loss_alone_never_confirms_motion_entry() -> None:
    reconciler = DoorEntryReconciler(
        ReconcilerConfig(confirmation_window_ms=8_000.0, motion_handoff_window_ms=8_000.0)
    )
    pending = reconciler.add_entry_hypothesis(
        _hypothesis(identity_key=None, label="Unknown", timestamp_ms=10_000.0)
    )

    expired = reconciler.expire_stale(18_001.0)

    assert pending is not None
    assert expired == [pending]
    assert pending.status == EXPIRED
    assert reconciler.confirmed_events() == []


def test_inside_arrival_without_pending_approach_never_counts() -> None:
    reconciler = DoorEntryReconciler()

    assert reconciler.observe_doorway_arrival(_observation(track_id=31)) == []
    assert reconciler.confirmed_events() == []


def test_one_inside_track_cannot_confirm_two_pending_approaches() -> None:
    reconciler = DoorEntryReconciler()
    first = reconciler.add_entry_hypothesis(
        _hypothesis(track_id=11, identity_key=None, label="Unknown", timestamp_ms=10_000.0)
    )
    second = reconciler.add_entry_hypothesis(
        _hypothesis(track_id=12, identity_key=None, label="Unknown", timestamp_ms=11_000.0)
    )
    arrival = _observation(
        identity_key=None,
        label="Unknown",
        timestamp_ms=14_000.0,
        track_id=31,
    )

    assert reconciler.observe_doorway_arrival(arrival) == [first]
    assert reconciler.observe_doorway_arrival(arrival) == []
    assert first is not None and first.status == CONFIRMED
    assert second is not None and second.status == PENDING


def test_queue_arrivals_consume_pending_approaches_fifo_once_each() -> None:
    reconciler = DoorEntryReconciler()
    first = reconciler.add_entry_hypothesis(
        _hypothesis(track_id=11, identity_key=None, label="Unknown", timestamp_ms=10_000.0)
    )
    second = reconciler.add_entry_hypothesis(
        _hypothesis(track_id=12, identity_key=None, label="Unknown", timestamp_ms=11_000.0)
    )

    first_update = reconciler.observe_doorway_arrival(
        _observation(identity_key=None, label="Unknown", timestamp_ms=13_000.0, track_id=31)
    )
    second_update = reconciler.observe_doorway_arrival(
        _observation(identity_key=None, label="Unknown", timestamp_ms=15_000.0, track_id=32)
    )

    assert first_update == [first]
    assert second_update == [second]
    assert len(reconciler.confirmed_events()) == 2


def test_motion_handoff_rejects_conflicting_known_identity() -> None:
    reconciler = DoorEntryReconciler()
    pending = reconciler.add_entry_hypothesis(
        _hypothesis(identity_key="student:south", timestamp_ms=10_000.0)
    )

    updated = reconciler.observe_doorway_arrival(
        _observation(identity_key="student:north", timestamp_ms=14_000.0, track_id=31)
    )

    assert updated == []
    assert pending is not None and pending.status == PENDING


def test_low_confidence_hypothesis_is_dropped() -> None:
    reconciler = DoorEntryReconciler(ReconcilerConfig(min_pending_confidence=0.3))

    assert reconciler.add_entry_hypothesis(_hypothesis(confidence=0.12)) is None
    assert reconciler.pending_events() == []


def test_weak_pending_hypothesis_is_not_confirmed_by_inside_presence() -> None:
    reconciler = DoorEntryReconciler(ReconcilerConfig(min_confirmable_pending_confidence=0.45))
    pending = reconciler.add_entry_hypothesis(_hypothesis(confidence=0.34))

    updated = reconciler.observe_presence(_observation())

    assert updated == []
    assert pending is not None
    assert pending.status == PENDING


def test_high_confidence_entry_stays_pending_when_direct_confirmation_is_disabled() -> None:
    reconciler = DoorEntryReconciler(ReconcilerConfig(direct_confirm_threshold=0.96))

    event = reconciler.add_entry_hypothesis(_hypothesis(confidence=0.99))

    assert event is not None
    assert event.status == PENDING
    assert reconciler.confirmed_events() == []


def test_direct_high_confidence_entry_is_confirmed_immediately() -> None:
    reconciler = DoorEntryReconciler(ReconcilerConfig(direct_confirm_threshold=0.96, allow_direct_confirmation=True))

    event = reconciler.add_entry_hypothesis(_hypothesis(confidence=0.99))

    assert event is not None
    assert event.status == CONFIRMED
    assert reconciler.confirmed_events() == [event]


def test_identity_key_from_snapshot_prefers_strong_identity_then_guest_memory() -> None:
    assert identity_key_from_snapshot(decision_label="South", guest_memory_id="g1", label="Guest 1") == "student:South"
    assert identity_key_from_snapshot(decision_label=None, guest_memory_id="g1", label="Guest 1") == "guest:g1"
    assert identity_key_from_snapshot(decision_label=None, guest_memory_id=None, label="South") == "student:South"
    assert identity_key_from_snapshot(decision_label=None, guest_memory_id=None, label="Guest 4") is None
