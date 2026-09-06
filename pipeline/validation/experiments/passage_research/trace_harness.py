from __future__ import annotations

import argparse
import dataclasses
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from smartcampus.passage.logic import (
    HandoffTransitionDetector,
    HandoffZone,
    MotionEvidence,
    PassagePolicy,
    PassageReconciler,
    TrackObservation,
)


ROLE_BY_SLOT = {"A": "inside", "B": "outside"}
SLOT_BY_ROLE = {value: key for key, value in ROLE_BY_SLOT.items()}
EXPECTED_ENDPOINTS = {
    "entry": (("outside", "approach_handoff"), ("inside", "emerge_handoff")),
    "exit": (("inside", "approach_handoff"), ("outside", "emerge_handoff")),
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_trace(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _zones(config: dict[str, Any]) -> dict[str, HandoffZone]:
    section = config["passage"]["handoff_zones"]
    return {
        role: HandoffZone(
            float(values[0]),
            float(values[1]),
            minimum_foot_y=float(values[2]),
            maximum_foot_y=float(values[3]),
            minimum_box_height=float(values[4]),
        )
        for role, values in section.items()
    }


def _policy(config: dict[str, Any]) -> PassagePolicy:
    section = config["passage"]
    return PassagePolicy(
        enabled=True,
        shadow_only=True,
        minimum_transition_ms=float(section["minimum_transition_ms"]),
        maximum_transition_ms=float(section["maximum_transition_ms"]),
        maximum_lateral_delta=float(section["maximum_lateral_delta"]),
        minimum_confidence=float(section["minimum_confidence"]),
        pending_ttl_ms=float(section["pending_ttl_ms"]),
    )


def _frame_sizes(replay_report: dict[str, Any]) -> dict[str, tuple[int, int]]:
    videos = replay_report["videos"]
    return {
        "inside": (int(videos["inside"]["width"]), int(videos["inside"]["height"])),
        "outside": (int(videos["outside"]["width"]), int(videos["outside"]["height"])),
    }


def _observations_for_row(
    row: dict[str, Any], frame_sizes: dict[str, tuple[int, int]]
) -> list[TrackObservation]:
    observations: list[TrackObservation] = []
    timestamp_ms = float(row["timestamp_ms"])
    for slot_id, role in ROLE_BY_SLOT.items():
        slot = row[slot_id]
        for track in slot.get("tracks") or ():
            observations.append(
                TrackObservation(
                    slot_id=slot_id,
                    camera_role=role,  # type: ignore[arg-type]
                    track_id=int(track["track_id"]),
                    timestamp_ms=timestamp_ms,
                    frame_index=int(slot["frame_index"]),
                    bbox=tuple(int(value) for value in track["bbox"]),
                    frame_size=frame_sizes[role],
                    pose_keypoints=track.get("pose_keypoints"),
                    pose_direction=track.get("pose_direction"),
                )
            )
    return observations


def _evidence_payload(item: MotionEvidence) -> dict[str, Any]:
    return {
        "slot_id": item.slot_id,
        "camera_role": item.camera_role,
        "track_id": item.track_id,
        "timestamp_ms": round(item.timestamp_ms, 3),
        "state": item.state,
        "confidence": round(item.confidence, 5),
        "doorway_position": item.doorway_position,
    }


def _event_payload(event: Any) -> dict[str, Any]:
    payload = dataclasses.asdict(event)
    return payload


def replay_trace(
    *,
    trace_rows: Iterable[dict[str, Any]],
    frame_sizes: dict[str, tuple[int, int]],
    zones: dict[str, HandoffZone],
    policy: PassagePolicy,
) -> tuple[list[TrackObservation], list[MotionEvidence], list[dict[str, Any]]]:
    """Replay frozen tracker output through today's unchanged passage classes."""

    detector = HandoffTransitionDetector(zones)
    reconciler = PassageReconciler(policy)
    all_observations: list[TrackObservation] = []
    all_evidence: list[MotionEvidence] = []
    last_timestamp = 0.0

    for row in trace_rows:
        timestamp_ms = float(row["timestamp_ms"])
        last_timestamp = max(last_timestamp, timestamp_ms)
        observations = _observations_for_row(row, frame_sizes)
        all_observations.extend(observations)
        evidences = detector.observe(
            observations,
            timestamp_ms=timestamp_ms,
            observed_slots=ROLE_BY_SLOT,
        )
        all_evidence.extend(evidences)
        reconciler.advance(timestamp_ms)
        reconciler.observe_many(evidences)

    flushed = detector.flush(last_timestamp + detector.missing_after_ms)
    all_evidence.extend(flushed)
    reconciler.observe_many(flushed)
    reconciler.advance(last_timestamp + policy.pending_ttl_ms + detector.missing_after_ms + 1.0)
    confirmed = [_event_payload(event) for event in reconciler.events if event.status == "confirmed"]
    return all_observations, all_evidence, confirmed


def _endpoint_candidates(
    evidence: Iterable[MotionEvidence],
    *,
    role: str,
    state: str,
    start_ms: float,
    end_ms: float,
) -> list[MotionEvidence]:
    return sorted(
        (
            item
            for item in evidence
            if item.camera_role == role
            and item.state == state
            and start_ms <= item.timestamp_ms <= end_ms
        ),
        key=lambda item: item.timestamp_ms,
    )


def _track_summaries(
    observations: Iterable[TrackObservation],
    *,
    role: str,
    zone: HandoffZone,
    start_ms: float,
    end_ms: float,
    missing_after_ms: float = 220.0,
) -> list[dict[str, Any]]:
    by_track: dict[tuple[str, int], list[TrackObservation]] = defaultdict(list)
    for item in observations:
        if item.camera_role == role and start_ms <= item.timestamp_ms <= end_ms:
            by_track[(item.slot_id, item.track_id)].append(item)

    summaries: list[dict[str, Any]] = []
    for (slot_id, track_id), items in by_track.items():
        items.sort(key=lambda item: item.timestamp_ms)
        first = items[0]
        starting = [item for item in items if item.timestamp_ms - first.timestamp_ms <= missing_after_ms]
        zone_starting = [item for item in starting if zone.contains(item)]
        zone_all = [item for item in items if zone.contains(item)]
        summaries.append(
            {
                "slot_id": slot_id,
                "track_id": track_id,
                "first_ms": round(first.timestamp_ms, 3),
                "last_ms": round(items[-1].timestamp_ms, 3),
                "observations_in_window": len(items),
                "observations_first_220ms": len(starting),
                "zone_observations_first_220ms": len(zone_starting),
                "zone_observations_in_window": len(zone_all),
                "first_zone_ms": None if not zone_all else round(zone_all[0].timestamp_ms, 3),
                "last_is_in_zone": zone.contains(items[-1]),
            }
        )
    return sorted(summaries, key=lambda item: (item["first_ms"], item["track_id"]))


def _matching_confirmed_event(
    events: Iterable[dict[str, Any]], event: dict[str, Any]
) -> dict[str, Any] | None:
    start_ms = float(event["start_seconds"]) * 1000.0
    end_ms = float(event["end_seconds"]) * 1000.0
    matches = [
        item
        for item in events
        if item["direction"] == event["direction"]
        and start_ms <= float(item["timestamp_ms"]) <= end_ms
    ]
    if not matches:
        return None
    midpoint = (start_ms + end_ms) * 0.5
    return min(matches, key=lambda item: abs(float(item["timestamp_ms"]) - midpoint))


def diagnose_truths(
    *,
    ground_truth: dict[str, Any],
    observations: list[TrackObservation],
    evidence: list[MotionEvidence],
    confirmed_events: list[dict[str, Any]],
    zones: dict[str, HandoffZone],
    policy: PassagePolicy,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for truth in ground_truth.get("events") or ():
        direction = str(truth["direction"])
        source_spec, arrival_spec = EXPECTED_ENDPOINTS[direction]
        start_ms = float(truth["start_seconds"]) * 1000.0
        end_ms = float(truth["end_seconds"]) * 1000.0
        source_role, source_state = source_spec
        arrival_role, arrival_state = arrival_spec

        source_candidates = _endpoint_candidates(
            evidence,
            role=source_role,
            state=source_state,
            start_ms=start_ms - policy.maximum_transition_ms,
            end_ms=end_ms,
        )
        arrival_candidates = _endpoint_candidates(
            evidence,
            role=arrival_role,
            state=arrival_state,
            start_ms=start_ms - 250.0,
            end_ms=end_ms + 250.0,
        )
        matched_event = _matching_confirmed_event(confirmed_events, truth)

        track_window_start = start_ms - 500.0
        track_window_end = end_ms + 500.0
        source_tracks = _track_summaries(
            observations,
            role=source_role,
            zone=zones[source_role],
            start_ms=track_window_start,
            end_ms=track_window_end,
        )
        arrival_tracks = _track_summaries(
            observations,
            role=arrival_role,
            zone=zones[arrival_role],
            start_ms=track_window_start,
            end_ms=track_window_end,
        )

        if matched_event is not None:
            first_lost_stage = "matched"
        elif not arrival_tracks:
            first_lost_stage = "observation"
        elif not arrival_candidates:
            stable_arrival = any(item["observations_first_220ms"] >= 3 for item in arrival_tracks)
            first_lost_stage = "endpoint_generation_zone" if stable_arrival else "track_continuity"
        elif not source_candidates:
            if source_tracks:
                first_lost_stage = "endpoint_generation_zone"
            else:
                first_lost_stage = "compatible_counterpart"
        else:
            first_lost_stage = "reconciliation"

        results.append(
            {
                "event_id": truth.get("event_id"),
                "direction": direction,
                "truth_window_ms": [start_ms, end_ms],
                "first_lost_stage": first_lost_stage,
                "matched_event": matched_event,
                "source_expected": {"role": source_role, "state": source_state},
                "arrival_expected": {"role": arrival_role, "state": arrival_state},
                "source_evidence": [_evidence_payload(item) for item in source_candidates],
                "arrival_evidence": [_evidence_payload(item) for item in arrival_candidates],
                "source_tracks": source_tracks,
                "arrival_tracks": arrival_tracks,
            }
        )
    return results


def build_report(
    *,
    trace_path: Path,
    replay_report_path: Path,
    ground_truth_path: Path,
    config_path: Path,
) -> dict[str, Any]:
    replay_report = _load_json(replay_report_path)
    ground_truth = _load_json(ground_truth_path)
    config = _load_json(config_path)
    trace_rows = _load_trace(trace_path)
    zones = _zones(config)
    policy = _policy(config)
    observations, evidence, confirmed = replay_trace(
        trace_rows=trace_rows,
        frame_sizes=_frame_sizes(replay_report),
        zones=zones,
        policy=policy,
    )
    diagnoses = diagnose_truths(
        ground_truth=ground_truth,
        observations=observations,
        evidence=evidence,
        confirmed_events=confirmed,
        zones=zones,
        policy=policy,
    )

    original_score = replay_report.get("score") or {}
    stage_counts = Counter(item["first_lost_stage"] for item in diagnoses)
    return {
        "schema_version": 1,
        "purpose": "research-only frozen-tracker replay through current production passage classes",
        "inputs": {
            "trace": str(trace_path),
            "replay_report": str(replay_report_path),
            "ground_truth": str(ground_truth_path),
            "config": str(config_path),
        },
        "production_policy_snapshot": {
            "zones": {role: dataclasses.asdict(zone) for role, zone in zones.items()},
            "passage": dataclasses.asdict(policy),
        },
        "frozen_trace": {
            "rows": len(trace_rows),
            "observations": len(observations),
            "original_matched_events": original_score.get("matched_events"),
            "original_precision": original_score.get("precision"),
            "original_recall": original_score.get("recall"),
        },
        "current_passage_replay": {
            "evidence_count": len(evidence),
            "confirmed_events": confirmed,
            "matched_truths": sum(item["first_lost_stage"] == "matched" for item in diagnoses),
            "stage_counts": dict(stage_counts),
        },
        "truth_diagnostics": diagnoses,
        "evidence": [_evidence_payload(item) for item in evidence],
        "evidence_limit": (
            "Detector/tracker observations are frozen development evidence. This run isolates passage "
            "state and reconciliation behavior; it is not a fresh detector replay or held-out certification."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--replay-report", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(
        trace_path=args.trace,
        replay_report_path=args.replay_report,
        ground_truth_path=args.ground_truth,
        config_path=args.config,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["current_passage_replay"], indent=2))


if __name__ == "__main__":
    main()

