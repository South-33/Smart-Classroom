from __future__ import annotations

from types import SimpleNamespace

from pipeline.runtime.passage_identity import PassageIdentityResolver


def _snapshot(track_id: int, label: str, timestamp_ms: float, score: float = 0.9):
    return SimpleNamespace(
        track_id=track_id,
        timestamp_ms=timestamp_ms,
        decision_status="accepted",
        decision_label=label,
        decision_score=score,
    )


def _event(*, source_track: int | None, arrival_track: int | None) -> dict:
    source = {"slot_id": "B", "camera_role": "outside", "evidence_timestamp_ms": 1_000.0}
    arrival = {"slot_id": "A", "camera_role": "inside", "evidence_timestamp_ms": 1_500.0}
    if source_track is not None:
        source["track_id"] = source_track
    if arrival_track is not None:
        arrival["track_id"] = arrival_track
    return {
        "event_id": "passage:run:1",
        "direction": "entry",
        "status": "confirmed",
        "timestamp_ms": 1_250.0,
        "identity_label": None,
        "source": source,
        "arrival": arrival,
    }


def test_resolves_from_one_exact_endpoint_track_when_other_camera_has_no_identity() -> None:
    resolver = PassageIdentityResolver()
    resolver.observe("B", [_snapshot(7, "Visal", 950.0)], now_ms=1_000.0)

    resolved = resolver.resolve_event(_event(source_track=7, arrival_track=None))

    assert resolved["identity_label"] == "Visal"
    assert resolved["identity_source"] == "passage_endpoint_tracks"
    assert resolved["identity_confidence"] == 0.9


def test_agreeing_endpoint_identities_resolve_one_passage() -> None:
    resolver = PassageIdentityResolver()
    resolver.observe("B", [_snapshot(7, "Vimol", 950.0, 0.88)], now_ms=1_000.0)
    resolver.observe("A", [_snapshot(12, "Vimol", 1_520.0, 0.84)], now_ms=1_520.0)

    resolved = resolver.resolve_event(_event(source_track=7, arrival_track=12))

    assert resolved["identity_label"] == "Vimol"
    assert resolved["identity_confidence"] == 0.84


def test_conflicting_endpoint_identities_stay_unnamed() -> None:
    resolver = PassageIdentityResolver()
    resolver.observe("B", [_snapshot(7, "Visal", 950.0)], now_ms=1_000.0)
    resolver.observe("A", [_snapshot(12, "Vimol", 1_520.0)], now_ms=1_520.0)

    resolved = resolver.resolve_event(_event(source_track=7, arrival_track=12))

    assert resolved["identity_label"] is None
    assert "identity_source" not in resolved


def test_nearby_but_different_track_does_not_name_passage() -> None:
    resolver = PassageIdentityResolver()
    resolver.observe("B", [_snapshot(99, "Visal", 950.0)], now_ms=1_000.0)

    resolved = resolver.resolve_event(_event(source_track=7, arrival_track=12))

    assert resolved["identity_label"] is None


def test_count_only_support_without_endpoint_track_stays_unnamed() -> None:
    resolver = PassageIdentityResolver()
    resolver.observe("B", [_snapshot(7, "Visal", 950.0)], now_ms=1_000.0)

    resolved = resolver.resolve_event(_event(source_track=None, arrival_track=None))

    assert resolved["identity_label"] is None


def test_pending_endpoint_and_conflict_cannot_turn_into_one_sided_match() -> None:
    resolver = PassageIdentityResolver()
    snapshot = {"events": [_event(source_track=7, arrival_track=12)]}
    resolver.observe("B", [_snapshot(7, "First", 950.)], now_ms=1_000.)
    pending = _snapshot(12, "Unverified", 1_520.)
    pending.decision_status, pending.face_work_status = "hold", "waiting_id"
    resolver.observe("A", [pending], now_ms=1_520.)
    assert resolver.resolve_snapshot(snapshot)["events"][0]["identity_label"] is None
    resolver.observe("A", [_snapshot(12, "Other", 1_600.)], now_ms=1_600.)
    assert resolver.resolve_snapshot(snapshot)["events"][0]["identity_label"] is None
    resolver.observe("B", [], now_ms=16_100.)
    assert resolver.resolve_snapshot(snapshot)["events"][0]["identity_label"] is None


def test_accepted_late_match_survives_evidence_expiry_only_while_retained() -> None:
    resolver = PassageIdentityResolver()
    event = _event(source_track=7, arrival_track=12)
    snapshot = {"events": [event], "last_event": event}
    assert resolver.resolve_snapshot(snapshot)["last_event"]["identity_label"] is None
    resolver.observe("A", [_snapshot(12, "Sample", 1_800.)], now_ms=1_800.)
    assert resolver.resolve_snapshot(snapshot)["last_event"]["identity_label"] == "Sample"
    resolver.observe("A", [], now_ms=22_000.)
    assert resolver.resolve_snapshot(snapshot)["events"][0]["identity_label"] == "Sample"
    resolver.resolve_snapshot({"events": []})
    assert resolver.resolve_snapshot(snapshot)["events"][0]["identity_label"] is None


def test_ambiguous_or_contradictory_single_track_does_not_qualify() -> None:
    resolver = PassageIdentityResolver()
    event = _event(source_track=7, arrival_track=None)
    uncertain = _snapshot(7, "Sample", 990.)
    uncertain.association_ambiguous = True
    resolver.observe("B", [uncertain], now_ms=990.)
    assert resolver.resolve_event(event)["identity_label"] is None
    resolver.observe("B", [_snapshot(7, "One", 980.), _snapshot(7, "Two", 999.)], now_ms=1_000.)
    assert resolver.resolve_event(event)["identity_label"] is None


def _dual_event(
    event_id: str,
    direction: str,
    src_slot: str,
    src_track: int,
    src_ts: float,
    arr_slot: str,
    arr_track: int,
    arr_ts: float,
) -> dict:
    return {
        "event_id": event_id,
        "direction": direction,
        "status": "confirmed",
        "reason": "dual_corroborated",
        "timestamp_ms": arr_ts,
        "identity_label": None,
        "source": {"slot_id": src_slot, "track_id": src_track, "evidence_timestamp_ms": src_ts},
        "arrival": {"slot_id": arr_slot, "track_id": arr_track, "evidence_timestamp_ms": arr_ts},
    }


def test_dual_corroborated_reversal_inherits_one_causal_hop_when_tracks_are_clean() -> None:
    resolver = PassageIdentityResolver()
    resolver.observe("A", [_snapshot(7849, "Visal", 10_000.0, 0.62)], now_ms=10_000.0)
    exit_ev = _dual_event("run:112", "exit", "A", 7849, 10_100.0, "B", 7853, 10_400.0)
    reentry_ev = _dual_event("run:113", "entry", "B", 7853, 12_400.0, "A", 7854, 12_800.0)
    third_ev = _dual_event("run:114", "exit", "A", 7854, 14_000.0, "B", 7860, 14_300.0)

    resolved = resolver.resolve_snapshot({"events": [exit_ev, reentry_ev, third_ev]})
    assert resolved["events"][0]["identity_label"] == "Visal"
    assert resolved["events"][0]["identity_source"] == "passage_endpoint_tracks"
    assert resolved["events"][1]["identity_label"] == "Visal"
    assert resolved["events"][1]["identity_source"] == "passage_endpoint_handoff"
    # Strict 1-hop limit: handoff-resolved event does not propagate a second hop.
    assert resolved["events"][2]["identity_label"] is None


def test_ambiguous_or_conflicting_track_blocks_causal_handoff() -> None:
    # Case 1: arrival track had association_ambiguous -> no handoff.
    resolver = PassageIdentityResolver()
    resolver.observe("A", [_snapshot(7849, "Visal", 10_000.0, 0.62)], now_ms=10_000.0)
    ambig_b = _snapshot(7853, "", 10_400.0, 0.0)
    ambig_b.decision_status = "unknown"
    ambig_b.association_ambiguous = True
    resolver.observe("B", [ambig_b], now_ms=10_400.0)
    exit_ev = _dual_event("run:112", "exit", "A", 7849, 10_100.0, "B", 7853, 10_400.0)
    reentry_ev = _dual_event("run:113", "entry", "B", 7853, 12_400.0, "A", 7854, 12_800.0)
    resolved = resolver.resolve_snapshot({"events": [exit_ev, reentry_ev]})
    assert resolved["events"][0]["identity_label"] == "Visal"
    assert resolved["events"][1]["identity_label"] is None

    # Case 2: direct conflicting face evidence on reversal's arrival -> stays unnamed.
    resolver2 = PassageIdentityResolver()
    resolver2.observe("A", [_snapshot(7849, "Visal", 10_000.0, 0.62)], now_ms=10_000.0)
    resolver2.observe("A", [_snapshot(7854, "Dalinn", 12_900.0, 0.70)], now_ms=12_900.0)
    resolved2 = resolver2.resolve_snapshot({"events": [exit_ev, reentry_ev]})
    assert resolved2["events"][0]["identity_label"] == "Visal"
    assert resolved2["events"][1]["identity_label"] is None


def test_constant_label_evidence_coalesces_without_growing_per_frame() -> None:
    resolver = PassageIdentityResolver()
    for i in range(100):
        resolver.observe("A", [_snapshot(10, "Dalinn", 1_000.0 + i * 33.0, 0.65)], now_ms=1_000.0 + i * 33.0)
    assert len(resolver._evidence[("A", 10)]) == 2
    resolved = resolver.resolve_event(_event(source_track=None, arrival_track=10))
    assert resolved["identity_label"] == "Dalinn"
