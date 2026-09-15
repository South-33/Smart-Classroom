from __future__ import annotations

from types import SimpleNamespace

from pipeline.validation.continuity_rescue_replay_evidence import (
    ContinuityRescueReplayEvidence,
)


def _snapshot(
    track_id: int,
    timestamp_ms: float,
    *,
    accepted: str | None = None,
    sources: tuple[int, ...] = (),
    linked_source: int | None = None,
):
    return SimpleNamespace(
        track_id=track_id,
        timestamp_ms=timestamp_ms,
        bbox=(10, 20, 110, 220),
        decision_status="accepted" if accepted else "unknown",
        decision_label=accepted,
        appearance_recovery_source_track_ids=sources,
        appearance_identity_source_track_id=linked_source,
    )


def test_replay_evidence_finds_face_proven_cpu_abstention_without_labels() -> None:
    evidence = ContinuityRescueReplayEvidence()
    evidence.observe([[_snapshot(7, 100.0, accepted="Alice")], []])
    evidence.observe([[_snapshot(8, 150.0, sources=(7,))], []])
    evidence.observe([[_snapshot(8, 300.0, accepted="Alice")], []])

    payload = evidence.payload()

    assert payload["tracker_lineage"] == "current_production_tracker"
    assert payload["coverage"]["state"] == "later_face_proven_candidate_events"
    assert payload["coverage"]["track_observations"] == 3
    assert payload["coverage"]["accepted_face_truth_observations"] == 2
    assert payload["summary"]["promotion_eligible_residuals"] == 1
    assert payload["summary"]["hard_negatives"] == 0
    event = payload["events"][0]
    assert event["truth_source"] == "independent_later_face"
    assert event["truth_class"] == "same_person"
    assert event["cpu_appearance_outcome"] == "abstained"
    assert event["candidate_identity_token"] == event["source_identity_tokens"]["7"]
    assert "Alice" not in str(payload)


def test_replay_evidence_marks_wrong_link_and_hard_negative() -> None:
    evidence = ContinuityRescueReplayEvidence()
    evidence.observe(
        [[_snapshot(7, 100.0, accepted="Alice"), _snapshot(9, 100.0, accepted="Bob")], []]
    )
    evidence.observe(
        [[_snapshot(8, 150.0, sources=(7, 9), linked_source=7)], []]
    )
    evidence.observe([[_snapshot(8, 300.0, accepted="Bob")], []])

    payload = evidence.payload()
    event = payload["events"][0]
    assert event["truth_class"] == "same_person"
    assert event["cpu_appearance_outcome"] == "wrong_link"
    assert payload["summary"]["promotion_eligible_residuals"] == 1

    other = ContinuityRescueReplayEvidence()
    other.observe([[_snapshot(7, 100.0, accepted="Alice")], []])
    other.observe([[_snapshot(8, 150.0, sources=(7,))], []])
    other.observe([[_snapshot(8, 300.0, accepted="Bob")], []])
    other_payload = other.payload()
    assert other_payload["events"][0]["truth_class"] == "different_person"
    assert other_payload["summary"]["hard_negatives"] == 1


def test_same_cycle_face_does_not_count_as_independent_truth() -> None:
    evidence = ContinuityRescueReplayEvidence()
    evidence.observe([[_snapshot(7, 100.0, accepted="Alice")], []])
    evidence.observe(
        [[_snapshot(8, 150.0, accepted="Alice", sources=(7,))], []]
    )

    payload = evidence.payload()
    assert payload["coverage"]["state"] == "candidate_events_without_later_face_truth"
    assert payload["events"][0]["truth_source"] == "same_cycle_face"
    assert payload["summary"]["later_face_proven_events"] == 0
    assert payload["summary"]["promotion_eligible_residuals"] == 0


def test_replay_evidence_distinguishes_missing_tracks_and_missing_face_truth() -> None:
    empty = ContinuityRescueReplayEvidence().payload()
    assert empty["coverage"]["state"] == "no_current_tracks"

    tracks_only = ContinuityRescueReplayEvidence()
    tracks_only.observe([[_snapshot(7, 100.0)], []])
    tracks_payload = tracks_only.payload()
    assert tracks_payload["coverage"]["state"] == "current_tracks_without_face_truth"
    assert tracks_payload["coverage"]["track_observations"] == 1
    assert tracks_payload["coverage"]["accepted_face_truth_observations"] == 0

    truth_only = ContinuityRescueReplayEvidence()
    truth_only.observe([[_snapshot(7, 100.0, accepted="Alice")], []])
    truth_payload = truth_only.payload()
    assert truth_payload["coverage"]["state"] == "face_truth_observed_without_candidate_events"
    assert truth_payload["coverage"]["accepted_face_truth_track_count"] == 1
    assert "Alice" not in str(truth_payload)
