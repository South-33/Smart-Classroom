from __future__ import annotations

import argparse
import dataclasses
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from smartcampus.continuity import ContinuityOwner, ContinuityUpdate
from smartcampus.passage.logic import (
    HandoffTransitionDetector,
    HandoffZone,
    MotionEvidence,
    PassagePolicy,
    PassageReconciler,
    TrackObservation,
)
from smartcampus.passage.production_profile import PRODUCTION_PASSAGE_PROFILE
from smartcampus.passage.v30 import EndpointEnvelopeTransitionDetector

from .spent_trace_passage_replay import (
    archival_truth_for_session,
    continuity_streams_from_trace_row,
    score_interval_events,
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


def _normalized_ground_truth(
    ground_truth: dict[str, Any],
    *,
    manifest: dict[str, Any] | None,
) -> dict[str, Any]:
    """Accept both legacy relative truth and current exhaustive UTC truth."""

    if "events" in ground_truth:
        return ground_truth
    if manifest is None:
        raise ValueError("UTC archival truth requires the matching session manifest")
    return archival_truth_for_session(ground_truth, manifest=manifest)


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
    pairing = PRODUCTION_PASSAGE_PROFILE["passage_pairing"]
    return PassagePolicy(
        enabled=True,
        shadow_only=bool(section.get("shadow_only", False)),
        minimum_transition_ms=float(pairing["minimum_transition_ms"]),
        maximum_transition_ms=float(pairing["maximum_transition_ms"]),
        maximum_lateral_delta=float(pairing["maximum_lateral_delta"]),
        minimum_confidence=float(pairing["minimum_confidence"]),
        pending_ttl_ms=float(pairing["pending_ttl_ms"]),
    )


def _production_transition_detector(
    zones: dict[str, HandoffZone],
) -> EndpointEnvelopeTransitionDetector:
    """Materialize the frozen production V32 endpoint detector semantics."""

    endpoint = PRODUCTION_PASSAGE_PROFILE["endpoint_detector"]
    return EndpointEnvelopeTransitionDetector(
        history_window_ms=float(endpoint["history_window_ms"]),
        missing_after_ms=float(endpoint["missing_after_ms"]),
        minimum_observations=int(endpoint["minimum_observations"]),
        emerge_min_height=float(endpoint["emerge_any_role"]["minimum_max_box_height"]),
        emerge_min_foot_y=float(endpoint["emerge_any_role"]["minimum_max_foot_y"]),
        inside_approach_min_height=float(
            endpoint["inside_approach"]["minimum_max_box_height"]
        ),
        inside_approach_min_foot_y=float(
            endpoint["inside_approach"]["minimum_max_foot_y"]
        ),
        inside_approach_min_box_aspect_ratio=float(
            endpoint["inside_approach"].get("minimum_box_aspect_ratio", 0.0)
        ),
        inside_approach_min_last_box_aspect_ratio=float(
            endpoint["inside_approach"].get("minimum_last_box_aspect_ratio", 0.0)
        ),
        outside_approach_min_height=float(
            endpoint["outside_approach"]["minimum_max_box_height"]
        ),
        outside_approach_min_foot_y=float(
            endpoint["outside_approach"]["minimum_max_foot_y"]
        ),
        outside_approach_min_center_x=float(
            endpoint["outside_approach"]["minimum_max_center_x"]
        ),
        fallback_zones=zones,
    )


def _frame_sizes(replay_report: dict[str, Any]) -> dict[str, tuple[int, int]]:
    videos = replay_report.get("videos")
    if isinstance(videos, dict):
        return {
            "inside": (int(videos["inside"]["width"]), int(videos["inside"]["height"])),
            "outside": (int(videos["outside"]["width"]), int(videos["outside"]["height"])),
        }

    # Current profiler receipts keep display paths in ``videos`` and put the
    # reproducible media dimensions in ordered A/B ``input_videos`` metadata.
    input_videos = replay_report.get("input_videos")
    if isinstance(input_videos, list) and len(input_videos) == 2:
        return {
            "inside": (int(input_videos[0]["width"]), int(input_videos[0]["height"])),
            "outside": (int(input_videos[1]["width"]), int(input_videos[1]["height"])),
        }
    raise ValueError("replay report does not contain two-camera frame dimensions")


def _observations_for_row(
    row: dict[str, Any], frame_sizes: dict[str, tuple[int, int]]
) -> tuple[float, list[TrackObservation]]:
    """Adapt tracker rows through the same boundary used by spent replay."""

    decision_ms, _streams, observations = _streams_and_observations_for_row(
        row,
        frame_sizes,
    )
    return decision_ms, observations


def _streams_and_observations_for_row(
    row: Mapping[str, Any], frame_sizes: dict[str, tuple[int, int]]
) -> tuple[float, tuple[Any, ...], list[TrackObservation]]:
    """Parse one tracker row once for both continuity and endpoint replay."""

    decision_ms, streams = continuity_streams_from_trace_row(row)
    observations: list[TrackObservation] = []
    for stream in streams:
        nested_tracks = row.get("tracks")
        nested_payload = (
            nested_tracks.get(stream.slot_id)
            if isinstance(nested_tracks, dict)
            else None
        )
        direct_payload = row.get(stream.slot_id)
        has_explicit_frame_size = (
            isinstance(nested_payload, dict) and nested_payload.get("frame_size") is not None
        ) or (
            isinstance(direct_payload, dict) and direct_payload.get("frame_size") is not None
        )
        frame_size = (
            stream.frame_size
            if has_explicit_frame_size
            else frame_sizes[stream.camera_role]
        )
        for track in stream.tracks:
            observations.append(
                TrackObservation(
                    slot_id=stream.slot_id,
                    camera_role=stream.camera_role,
                    track_id=int(track.track_id),
                    timestamp_ms=float(stream.timestamp_ms),
                    frame_index=int(stream.frame_index),
                    bbox=tuple(int(value) for value in track.bbox),
                    frame_size=frame_size,
                )
            )
    return decision_ms, streams, observations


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


def _evidence_key(evidence: MotionEvidence) -> tuple[str, int, str, float]:
    return (
        str(evidence.slot_id),
        int(evidence.track_id),
        str(evidence.state),
        float(evidence.timestamp_ms),
    )


class _DestinationContinuityFreshnessReconciler(PassageReconciler):
    """Research-only veto for arrivals whose continuity predates departure.

    The guard intentionally says nothing about source-lineage reuse.  V31
    showed that one raw source ID can span multiple physical people.  This
    narrower check asks only whether the *proposed destination endpoint* was
    already one live/recoverable continuity token before the source endpoint.
    The token is bounded by ``ContinuityOwner``'s normal missing retention, so
    a raw tracker ID reused after that token expires is not poisoned forever.
    """

    def __init__(self, policy: PassagePolicy) -> None:
        super().__init__(policy)
        self._destination_births: dict[
            tuple[str, int, str, float], tuple[str, float]
        ] = {}
        self._rejected_pairs: dict[tuple[Any, ...], dict[str, Any]] = {}

    @property
    def rejected_pairs(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._rejected_pairs.values())

    def bind_continuity(
        self,
        evidences: Iterable[MotionEvidence],
        update: ContinuityUpdate,
    ) -> None:
        tracks = {
            (track.slot_id, int(track.raw_track_id)): track
            for track in update.tracks
        }
        for evidence in evidences:
            if evidence.state != "emerge_handoff":
                continue
            track = tracks.get((evidence.slot_id, int(evidence.track_id)))
            if track is None:
                continue
            first_seen_ms = float(track.last_observed_at_ms) - float(track.age_ms)
            self._destination_births[_evidence_key(evidence)] = (
                str(track.continuity_id),
                first_seen_ms,
            )

    def remember_destination_birth(
        self,
        evidence: MotionEvidence,
        *,
        continuity_id: str,
        first_seen_ms: float,
    ) -> None:
        """Focused-test hook for the parameter-free semantic rule."""

        if evidence.state != "emerge_handoff":
            raise ValueError("destination continuity can bind only to emerge evidence")
        self._destination_births[_evidence_key(evidence)] = (
            str(continuity_id),
            float(first_seen_ms),
        )

    def _pair_cost(
        self,
        direction: str,
        first: MotionEvidence,
        second: MotionEvidence,
    ) -> float | None:
        base = super()._pair_cost(direction, first, second)  # type: ignore[arg-type]
        if base is None:
            return None
        approach, emerge = (
            (first, second)
            if first.state == "approach_handoff"
            else (second, first)
        )
        lineage = self._destination_births.get(_evidence_key(emerge))
        if lineage is None:
            return base
        continuity_id, first_seen_ms = lineage
        if first_seen_ms >= float(approach.timestamp_ms) - 1e-9:
            return base
        rejection_key = (
            direction,
            approach.slot_id,
            int(approach.track_id),
            float(approach.timestamp_ms),
            emerge.slot_id,
            int(emerge.track_id),
            float(emerge.timestamp_ms),
            continuity_id,
        )
        self._rejected_pairs.setdefault(
            rejection_key,
            {
                "reason": "destination_continuity_predates_source_endpoint",
                "direction": str(direction),
                "source": _evidence_payload(approach),
                "arrival": _evidence_payload(emerge),
                "arrival_continuity_id": continuity_id,
                "arrival_continuity_first_seen_ms": first_seen_ms,
            },
        )
        return None


def _replay_trace_core(
    *,
    trace_rows: Iterable[dict[str, Any]],
    frame_sizes: dict[str, tuple[int, int]],
    policy: PassagePolicy,
    detector: HandoffTransitionDetector | EndpointEnvelopeTransitionDetector,
    reconciler: PassageReconciler,
    continuity: ContinuityOwner | None = None,
) -> tuple[list[TrackObservation], list[MotionEvidence], list[dict[str, Any]]]:
    all_observations: list[TrackObservation] = []
    all_evidence: list[MotionEvidence] = []
    last_timestamp = 0.0

    for row in trace_rows:
        timestamp_ms, streams, observations = _streams_and_observations_for_row(
            row,
            frame_sizes,
        )
        update = None if continuity is None else continuity.observe(streams)
        last_timestamp = max(last_timestamp, timestamp_ms)
        all_observations.extend(observations)
        evidences = detector.observe(
            observations,
            timestamp_ms=timestamp_ms,
            observed_slots=ROLE_BY_SLOT,
        )
        all_evidence.extend(evidences)
        if (
            update is not None
            and isinstance(reconciler, _DestinationContinuityFreshnessReconciler)
        ):
            reconciler.bind_continuity(evidences, update)
        reconciler.advance(timestamp_ms)
        reconciler.observe_many(evidences)

    flushed = detector.flush(last_timestamp + detector.missing_after_ms)
    all_evidence.extend(flushed)
    reconciler.observe_many(flushed)
    reconciler.advance(last_timestamp + policy.pending_ttl_ms + detector.missing_after_ms + 1.0)
    confirmed = [_event_payload(event) for event in reconciler.events if event.status == "confirmed"]
    return all_observations, all_evidence, confirmed


def replay_trace(
    *,
    trace_rows: Iterable[dict[str, Any]],
    frame_sizes: dict[str, tuple[int, int]],
    zones: dict[str, HandoffZone],
    policy: PassagePolicy,
    transition_detector: HandoffTransitionDetector | EndpointEnvelopeTransitionDetector | None = None,
) -> tuple[list[TrackObservation], list[MotionEvidence], list[dict[str, Any]]]:
    """Replay frozen tracker output through today's unchanged passage classes."""

    detector = transition_detector or HandoffTransitionDetector(zones)
    reconciler = PassageReconciler(policy)
    return _replay_trace_core(
        trace_rows=trace_rows,
        frame_sizes=frame_sizes,
        policy=policy,
        detector=detector,
        reconciler=reconciler,
    )


def replay_trace_with_destination_continuity_freshness(
    *,
    trace_rows: Iterable[dict[str, Any]],
    frame_sizes: dict[str, tuple[int, int]],
    zones: dict[str, HandoffZone],
    policy: PassagePolicy,
    transition_detector: HandoffTransitionDetector | EndpointEnvelopeTransitionDetector | None = None,
) -> tuple[
    list[TrackObservation],
    list[MotionEvidence],
    list[dict[str, Any]],
    tuple[dict[str, Any], ...],
]:
    """Replay one parameter-free destination-continuity freshness screen."""

    detector = transition_detector or HandoffTransitionDetector(zones)
    reconciler = _DestinationContinuityFreshnessReconciler(policy)
    replayed = _replay_trace_core(
        trace_rows=trace_rows,
        frame_sizes=frame_sizes,
        policy=policy,
        detector=detector,
        reconciler=reconciler,
        continuity=ContinuityOwner(run_id="trace-harness-freshness"),
    )
    return (*replayed, reconciler.rejected_pairs)


def destination_clears_doorway_side(observation: TrackObservation) -> bool:
    """Return whether a destination box has become interior to its camera.

    Passage traces store integer ``PersonTrack`` boxes after detector/tracker
    coordinates have been clamped and rounded.  The exact clamp coordinate and
    the adjacent last raster coordinate are therefore both treated as boundary
    contact.  This is a fixed quantization convention, not a learned margin.

    The installed topology puts the doorway on camera A's left image side and
    camera B's right image side.  A physical arrival that never leaves that
    border is not yet evidence that the person entered the destination view.
    """

    width, _height = observation.frame_size
    if width <= 1:
        return False
    x1, _y1, x2, _y2 = observation.bbox
    if observation.camera_role == "inside":
        return int(x1) > 1
    if observation.camera_role == "outside":
        return int(x2) < int(width) - 1
    raise ValueError(f"unsupported camera role: {observation.camera_role}")


def replay_trace_with_destination_border_clearance(
    *,
    trace_rows: Iterable[dict[str, Any]],
    frame_sizes: dict[str, tuple[int, int]],
    zones: dict[str, HandoffZone],
    policy: PassagePolicy,
    transition_detector: HandoffTransitionDetector | EndpointEnvelopeTransitionDetector | None = None,
) -> tuple[
    list[TrackObservation],
    list[MotionEvidence],
    list[dict[str, Any]],
    tuple[dict[str, Any], ...],
]:
    """Replay raw endpoint pairing with causal destination border clearance.

    ``emerge_handoff`` evidence is withheld, rather than paired and filtered
    afterward, until the same camera-local track becomes fully interior on the
    doorway side.  This preserves the reconciler's normal one-to-one matching:
    a border-only destination cannot consume a source that a later valid
    arrival should receive.

    A withheld emergence is bounded by the detector's existing local-track
    retirement gap and by the passage policy's existing pending TTL.  No new
    time constant or identity relation is introduced.
    """

    detector = transition_detector or HandoffTransitionDetector(zones)
    reconciler = PassageReconciler(policy)
    all_observations: list[TrackObservation] = []
    all_evidence: list[MotionEvidence] = []
    blocked: dict[tuple[str, int], dict[str, Any]] = {}
    rejected: list[dict[str, Any]] = []
    confirmation_ms_by_event_id: dict[str, float] = {}
    last_timestamp = 0.0

    def reject_blocked(key: tuple[str, int], *, now_ms: float, reason: str) -> None:
        state = blocked.pop(key, None)
        if state is None:
            return
        rejected.append(
            {
                "reason": reason,
                "arrival": _evidence_payload(state["evidence"]),
                "last_observed_at_ms": float(state["last_observed_at_ms"]),
                "rejected_at_ms": float(now_ms),
            }
        )

    def observe_reconciler(
        evidences: Iterable[MotionEvidence],
        *,
        confirmation_ms: float,
    ) -> None:
        batch = tuple(evidences)
        if not batch:
            return
        for event in reconciler.observe_many(batch):
            if event.status == "confirmed":
                confirmation_ms_by_event_id[event.event_id] = float(confirmation_ms)

    for row in trace_rows:
        timestamp_ms, _streams, observations = _streams_and_observations_for_row(
            row,
            frame_sizes,
        )
        last_timestamp = max(last_timestamp, timestamp_ms)
        all_observations.extend(observations)
        active = {(item.slot_id, int(item.track_id)): item for item in observations}

        released: list[MotionEvidence] = []
        for key, state in list(blocked.items()):
            if timestamp_ms - float(state["evidence"].timestamp_ms) > policy.pending_ttl_ms:
                reject_blocked(
                    key,
                    now_ms=timestamp_ms,
                    reason="destination_border_clearance_pending_ttl_expired",
                )
                continue
            observation = active.get(key)
            if observation is not None:
                state["last_observed_at_ms"] = float(observation.timestamp_ms)
                if destination_clears_doorway_side(observation):
                    released.append(state["evidence"])
                    blocked.pop(key, None)
                continue
            if timestamp_ms - float(state["last_observed_at_ms"]) >= detector.missing_after_ms:
                reject_blocked(
                    key,
                    now_ms=timestamp_ms,
                    reason="destination_retired_before_border_clearance",
                )

        evidences = detector.observe(
            observations,
            timestamp_ms=timestamp_ms,
            observed_slots=ROLE_BY_SLOT,
        )
        all_evidence.extend(evidences)
        ready: list[MotionEvidence] = list(released)
        for evidence in evidences:
            if evidence.state != "emerge_handoff":
                ready.append(evidence)
                continue
            key = (evidence.slot_id, int(evidence.track_id))
            observation = active.get(key)
            if observation is not None and destination_clears_doorway_side(observation):
                ready.append(evidence)
                continue
            blocked[key] = {
                "evidence": evidence,
                "last_observed_at_ms": float(
                    evidence.timestamp_ms if observation is None else observation.timestamp_ms
                ),
            }

        reconciler.advance(timestamp_ms)
        observe_reconciler(ready, confirmation_ms=timestamp_ms)

    flush_timestamp = last_timestamp + detector.missing_after_ms
    for key in list(blocked):
        reject_blocked(
            key,
            now_ms=flush_timestamp,
            reason="destination_retired_before_border_clearance",
        )
    flushed = detector.flush(flush_timestamp)
    all_evidence.extend(flushed)
    reconciler.advance(flush_timestamp)
    observe_reconciler(flushed, confirmation_ms=flush_timestamp)
    reconciler.advance(last_timestamp + policy.pending_ttl_ms + detector.missing_after_ms + 1.0)

    confirmed: list[dict[str, Any]] = []
    for event in reconciler.events:
        if event.status != "confirmed":
            continue
        payload = _event_payload(event)
        payload["confirmation_timestamp_ms"] = confirmation_ms_by_event_id.get(
            event.event_id,
            float(event.timestamp_ms),
        )
        payload["confirmation_reason"] = "destination_cleared_doorway_side_image_border"
        confirmed.append(payload)
    return all_observations, all_evidence, confirmed, tuple(rejected)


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
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    replay_report = _load_json(replay_report_path)
    raw_ground_truth = _load_json(ground_truth_path)
    manifest = None if manifest_path is None else _load_json(manifest_path)
    ground_truth = _normalized_ground_truth(raw_ground_truth, manifest=manifest)
    config = _load_json(config_path)
    trace_rows = _load_trace(trace_path)
    zones = _zones(config)
    policy = _policy(config)
    observations, evidence, confirmed = replay_trace(
        trace_rows=trace_rows,
        frame_sizes=_frame_sizes(replay_report),
        zones=zones,
        policy=policy,
        transition_detector=_production_transition_detector(zones),
    )
    (
        freshness_observations,
        freshness_evidence,
        freshness_confirmed,
        freshness_rejections,
    ) = replay_trace_with_destination_continuity_freshness(
        trace_rows=trace_rows,
        frame_sizes=_frame_sizes(replay_report),
        zones=zones,
        policy=policy,
        transition_detector=_production_transition_detector(zones),
    )
    diagnoses = diagnose_truths(
        ground_truth=ground_truth,
        observations=observations,
        evidence=evidence,
        confirmed_events=confirmed,
        zones=zones,
        policy=policy,
    )
    freshness_diagnoses = diagnose_truths(
        ground_truth=ground_truth,
        observations=freshness_observations,
        evidence=freshness_evidence,
        confirmed_events=freshness_confirmed,
        zones=zones,
        policy=policy,
    )

    original_score = replay_report.get("score") or {}
    stage_counts = Counter(item["first_lost_stage"] for item in diagnoses)
    score = score_interval_events(confirmed, ground_truth)
    freshness_stage_counts = Counter(
        item["first_lost_stage"] for item in freshness_diagnoses
    )
    freshness_score = score_interval_events(freshness_confirmed, ground_truth)
    return {
        "schema_version": 1,
        "purpose": (
            "research-only raw-tracker control through the frozen production endpoint envelope "
            "and plain timestamp pairing; this is not a full V32 replay"
        ),
        "inputs": {
            "trace": str(trace_path),
            "replay_report": str(replay_report_path),
            "ground_truth": str(ground_truth_path),
            "manifest": None if manifest_path is None else str(manifest_path),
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
        "endpoint_pairing_baseline": {
            "evidence_count": len(evidence),
            "confirmed_events": confirmed,
            "matched_truths": sum(item["first_lost_stage"] == "matched" for item in diagnoses),
            "stage_counts": dict(stage_counts),
            "score": score,
        },
        "destination_continuity_freshness_screen": {
            "qualification_eligible": False,
            "rule": (
                "reject an otherwise-compatible pair only when the proposed destination "
                "ContinuityOwner token was born before the source approach endpoint"
            ),
            "continuity_missing_retention_ms": 2_000.0,
            "source_lineage_dedup": False,
            "personvit_occurrence_gate": False,
            "evidence_count": len(freshness_evidence),
            "confirmed_events": freshness_confirmed,
            "rejected_pairs": list(freshness_rejections),
            "matched_truths": sum(
                item["first_lost_stage"] == "matched"
                for item in freshness_diagnoses
            ),
            "stage_counts": dict(freshness_stage_counts),
            "score": freshness_score,
            "historical_distinction": (
                "Unlike rejected V31, this screen never treats a consumed source raw ID "
                "as occurrence identity. Unlike V21/V32, appearance cannot veto occurrence."
            ),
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
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(
        trace_path=args.trace,
        replay_report_path=args.replay_report,
        ground_truth_path=args.ground_truth,
        config_path=args.config,
        manifest_path=args.manifest,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["endpoint_pairing_baseline"], indent=2))


if __name__ == "__main__":
    main()

