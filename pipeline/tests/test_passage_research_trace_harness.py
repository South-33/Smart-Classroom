from __future__ import annotations

from pipeline.validation.experiments.passage_research.trace_harness import (
    diagnose_truths,
    replay_trace,
)
from smartcampus.passage.logic import HandoffZone, PassagePolicy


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

