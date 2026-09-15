from __future__ import annotations

from pipeline.validation.experiments.passage_research.trace_harness import (
    _DestinationContinuityFreshnessReconciler,
    _frame_sizes,
    _normalized_ground_truth,
    destination_clears_doorway_side,
    diagnose_truths,
    replay_trace,
    replay_trace_with_destination_border_clearance,
)
from smartcampus.passage.logic import (
    HandoffZone,
    MotionEvidence,
    PassagePolicy,
    TrackObservation,
)


FRAME_SIZES = {"inside": (1000, 1000), "outside": (1000, 1000)}
ZONES = {
    "inside": HandoffZone(0.0, 0.45, minimum_box_height=0.50),
    "outside": HandoffZone(0.55, 1.0, minimum_box_height=0.50),
}
POLICY = PassagePolicy(
    enabled=True,
    shadow_only=True,
    minimum_transition_ms=0.0,
    maximum_transition_ms=2500.0,
    minimum_confidence=0.70,
    pending_ttl_ms=4000.0,
)


def _row(index: int, a_tracks: list[dict], b_tracks: list[dict]) -> dict:
    return {
        "pair_index": index,
        "timestamp_ms": index * 100.0,
        "A": {"frame_index": index, "tracks": a_tracks},
        "B": {"frame_index": index, "tracks": b_tracks},
    }


def _track(track_id: int, bbox: tuple[int, int, int, int]) -> dict:
    return {"track_id": track_id, "bbox": list(bbox), "confidence": 0.9}


def test_frame_sizes_accept_current_profiler_receipt_shape() -> None:
    report = {
        "videos": ["camera_a.mp4", "camera_b.mp4"],
        "input_videos": [
            {"width": 960, "height": 540},
            {"width": 1280, "height": 720},
        ],
    }

    assert _frame_sizes(report) == {
        "inside": (960, 540),
        "outside": (1280, 720),
    }


def test_normalized_ground_truth_reuses_archival_utc_conversion() -> None:
    truth = {
        "windows": [
            {
                "window_id": "window-1",
                "anchor_session_id": "session-1",
                "exhaustive": True,
                "crossings": [
                    {
                        "truth_id": "exit-1",
                        "direction": "exit",
                        "time_window_utc": [
                            "2026-01-01T00:00:01+00:00",
                            "2026-01-01T00:00:02+00:00",
                        ],
                    }
                ],
            }
        ]
    }
    manifest = {
        "session_id": "session-1",
        "started_at": "2026-01-01T00:00:00+00:00",
    }

    normalized = _normalized_ground_truth(truth, manifest=manifest)

    assert normalized["events"] == [
        {
            "event_id": "exit-1",
            "direction": "exit",
            "start_seconds": 1.0,
            "end_seconds": 2.0,
            "review_note": None,
        }
    ]


def test_frozen_trace_replay_matches_exit() -> None:
    inside = _track(1, (50, 100, 400, 950))
    outside = _track(2, (600, 100, 950, 950))
    rows = [
        _row(0, [inside], []),
        _row(1, [inside], []),
        _row(2, [inside], []),
        _row(3, [], []),
        _row(4, [], []),
        _row(5, [], []),
        _row(6, [], [outside]),
        _row(7, [], [outside]),
        _row(8, [], [outside]),
    ]

    observations, evidence, confirmed = replay_trace(
        trace_rows=rows,
        frame_sizes=FRAME_SIZES,
        zones=ZONES,
        policy=POLICY,
    )
    diagnoses = diagnose_truths(
        ground_truth={
            "events": [
                {
                    "event_id": "exit-1",
                    "direction": "exit",
                    "start_seconds": 0.2,
                    "end_seconds": 0.9,
                }
            ]
        },
        observations=observations,
        evidence=evidence,
        confirmed_events=confirmed,
        zones=ZONES,
        policy=POLICY,
    )

    assert diagnoses[0]["first_lost_stage"] == "matched"
    assert [item["direction"] for item in confirmed] == ["exit"]


def test_diagnosis_reports_zone_failure_before_reconciliation() -> None:
    inside = _track(1, (50, 100, 400, 950))
    outside_too_small = _track(2, (600, 650, 950, 950))
    rows = [
        _row(0, [inside], []),
        _row(1, [inside], []),
        _row(2, [inside], []),
        _row(3, [], []),
        _row(4, [], []),
        _row(5, [], []),
        _row(6, [], [outside_too_small]),
        _row(7, [], [outside_too_small]),
        _row(8, [], [outside_too_small]),
    ]

    observations, evidence, confirmed = replay_trace(
        trace_rows=rows,
        frame_sizes=FRAME_SIZES,
        zones=ZONES,
        policy=POLICY,
    )
    diagnoses = diagnose_truths(
        ground_truth={
            "events": [
                {
                    "event_id": "exit-1",
                    "direction": "exit",
                    "start_seconds": 0.2,
                    "end_seconds": 0.9,
                }
            ]
        },
        observations=observations,
        evidence=evidence,
        confirmed_events=confirmed,
        zones=ZONES,
        policy=POLICY,
    )

    assert not confirmed
    assert diagnoses[0]["first_lost_stage"] == "endpoint_generation_zone"
    assert diagnoses[0]["arrival_tracks"][0]["zone_observations_first_220ms"] == 0


def _evidence(
    *,
    slot_id: str,
    role: str,
    track_id: int,
    timestamp_ms: float,
    state: str,
) -> MotionEvidence:
    return MotionEvidence(
        slot_id=slot_id,
        camera_role=role,  # type: ignore[arg-type]
        track_id=track_id,
        timestamp_ms=timestamp_ms,
        state=state,  # type: ignore[arg-type]
        confidence=0.95,
    )


def test_destination_continuity_freshness_rejects_only_preexisting_arrival() -> None:
    reconciler = _DestinationContinuityFreshnessReconciler(POLICY)
    approach = _evidence(
        slot_id="A",
        role="inside",
        track_id=1,
        timestamp_ms=1_200.0,
        state="approach_handoff",
    )
    stale_arrival = _evidence(
        slot_id="B",
        role="outside",
        track_id=2,
        timestamp_ms=1_600.0,
        state="emerge_handoff",
    )
    reconciler.remember_destination_birth(
        stale_arrival,
        continuity_id="continuity:stale",
        first_seen_ms=200.0,
    )

    assert reconciler._pair_cost("exit", approach, stale_arrival) is None
    assert reconciler.rejected_pairs[0]["reason"] == (
        "destination_continuity_predates_source_endpoint"
    )

    fresh_arrival = _evidence(
        slot_id="B",
        role="outside",
        track_id=3,
        timestamp_ms=1_600.0,
        state="emerge_handoff",
    )
    reconciler.remember_destination_birth(
        fresh_arrival,
        continuity_id="continuity:fresh",
        first_seen_ms=1_500.0,
    )

    assert reconciler._pair_cost("exit", approach, fresh_arrival) is not None


def test_destination_continuity_freshness_does_not_dedup_source_lineage() -> None:
    reconciler = _DestinationContinuityFreshnessReconciler(POLICY)
    first_source = _evidence(
        slot_id="B",
        role="outside",
        track_id=7,
        timestamp_ms=1_000.0,
        state="approach_handoff",
    )
    second_source_same_raw = _evidence(
        slot_id="B",
        role="outside",
        track_id=7,
        timestamp_ms=1_300.0,
        state="approach_handoff",
    )
    first_arrival = _evidence(
        slot_id="A",
        role="inside",
        track_id=10,
        timestamp_ms=1_100.0,
        state="emerge_handoff",
    )
    second_arrival = _evidence(
        slot_id="A",
        role="inside",
        track_id=11,
        timestamp_ms=1_400.0,
        state="emerge_handoff",
    )
    reconciler.remember_destination_birth(
        first_arrival,
        continuity_id="continuity:first-arrival",
        first_seen_ms=1_050.0,
    )
    reconciler.remember_destination_birth(
        second_arrival,
        continuity_id="continuity:second-arrival",
        first_seen_ms=1_350.0,
    )

    assert reconciler._pair_cost("entry", first_source, first_arrival) is not None
    assert reconciler._pair_cost("entry", second_source_same_raw, second_arrival) is not None


def test_destination_border_clearance_uses_fixed_raster_edge_convention() -> None:
    def observation(role: str, bbox: tuple[int, int, int, int]) -> TrackObservation:
        return TrackObservation(
            slot_id="A" if role == "inside" else "B",
            camera_role=role,  # type: ignore[arg-type]
            track_id=1,
            timestamp_ms=0.0,
            frame_index=0,
            bbox=bbox,
            frame_size=(1000, 1000),
        )

    assert not destination_clears_doorway_side(observation("inside", (0, 0, 400, 900)))
    assert not destination_clears_doorway_side(observation("inside", (1, 0, 400, 900)))
    assert destination_clears_doorway_side(observation("inside", (2, 0, 400, 900)))
    assert not destination_clears_doorway_side(observation("outside", (600, 0, 1000, 900)))
    assert not destination_clears_doorway_side(observation("outside", (600, 0, 999, 900)))
    assert destination_clears_doorway_side(observation("outside", (600, 0, 998, 900)))


def test_destination_border_clearance_delays_pair_until_arrival_enters_frame() -> None:
    inside = _track(1, (50, 100, 400, 950))
    outside_edge = _track(2, (600, 100, 999, 950))
    outside_clear = _track(2, (600, 100, 900, 950))
    rows = [
        _row(0, [inside], []),
        _row(1, [inside], []),
        _row(2, [inside], []),
        _row(3, [], []),
        _row(4, [], []),
        _row(5, [], []),
        _row(6, [], [outside_edge]),
        _row(7, [], [outside_edge]),
        _row(8, [], [outside_edge]),
        _row(9, [], [outside_clear]),
    ]

    _observations, _evidence, confirmed, rejected = (
        replay_trace_with_destination_border_clearance(
            trace_rows=rows,
            frame_sizes=FRAME_SIZES,
            zones=ZONES,
            policy=POLICY,
        )
    )

    assert not rejected
    assert [event["direction"] for event in confirmed] == ["exit"]
    assert confirmed[0]["timestamp_ms"] == 600.0
    assert confirmed[0]["confirmation_timestamp_ms"] == 900.0


def test_destination_border_clearance_rejects_border_only_arrival_on_retirement() -> None:
    inside = _track(1, (50, 100, 400, 950))
    outside_edge = _track(2, (600, 100, 999, 950))
    rows = [
        _row(0, [inside], []),
        _row(1, [inside], []),
        _row(2, [inside], []),
        _row(3, [], []),
        _row(4, [], []),
        _row(5, [], []),
        _row(6, [], [outside_edge]),
        _row(7, [], [outside_edge]),
        _row(8, [], [outside_edge]),
        _row(9, [], []),
        _row(10, [], []),
        _row(11, [], []),
    ]

    _observations, _evidence, confirmed, rejected = (
        replay_trace_with_destination_border_clearance(
            trace_rows=rows,
            frame_sizes=FRAME_SIZES,
            zones=ZONES,
            policy=POLICY,
        )
    )

    assert not confirmed
    assert [item["reason"] for item in rejected] == [
        "destination_retired_before_border_clearance"
    ]

