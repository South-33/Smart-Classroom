"""Label-redacted continuity evidence from current-production replay snapshots."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable


class ContinuityRescueReplayEvidence:
    """Accumulate replay-only continuity opportunities without persisting names."""

    def __init__(self) -> None:
        self._accepted: dict[tuple[int, int], list[tuple[float, str]]] = defaultdict(list)
        self._events: dict[tuple[int, int], dict[str, Any]] = {}
        self._track_observations_by_stream: dict[int, int] = defaultdict(int)
        self._track_ids_by_stream: dict[int, set[int]] = defaultdict(set)
        self._accepted_observations_by_stream: dict[int, int] = defaultdict(int)
        self._accepted_track_ids_by_stream: dict[int, set[int]] = defaultdict(set)

    def observe(self, snapshots_by_stream: Iterable[Iterable[Any]]) -> None:
        streams = [list(snapshots) for snapshots in snapshots_by_stream]
        for stream_index, snapshots in enumerate(streams):
            for snapshot in snapshots:
                track_id = int(snapshot.track_id)
                self._track_observations_by_stream[stream_index] += 1
                self._track_ids_by_stream[stream_index].add(track_id)
                if (
                    str(getattr(snapshot, "decision_status", "") or "").casefold()
                    == "accepted"
                    and str(getattr(snapshot, "decision_label", "") or "").strip()
                ):
                    self._accepted_observations_by_stream[stream_index] += 1
                    self._accepted_track_ids_by_stream[stream_index].add(track_id)
                    self._accepted[(stream_index, track_id)].append(
                        (
                            float(snapshot.timestamp_ms),
                            str(snapshot.decision_label).strip(),
                        )
                    )

        for stream_index, snapshots in enumerate(streams):
            for snapshot in snapshots:
                source_ids = tuple(
                    sorted(
                        {
                            int(value)
                            for value in (
                                getattr(snapshot, "appearance_recovery_source_track_ids", ())
                                or ()
                            )
                        }
                    )
                )
                if not source_ids:
                    continue
                key = (stream_index, int(snapshot.track_id))
                timestamp_ms = float(snapshot.timestamp_ms)
                event = self._events.get(key)
                if event is None:
                    event = {
                        "stream": stream_index,
                        "candidate_track_id": int(snapshot.track_id),
                        "source_track_ids": set(),
                        "candidate_first_ms": timestamp_ms,
                        "candidate_last_ms": timestamp_ms,
                        "candidate_bbox": [int(value) for value in snapshot.bbox],
                        "appearance_links": [],
                        "face_proofs": [],
                    }
                    self._events[key] = event
                event["source_track_ids"].update(source_ids)
                event["candidate_first_ms"] = min(event["candidate_first_ms"], timestamp_ms)
                event["candidate_last_ms"] = max(event["candidate_last_ms"], timestamp_ms)
                linked_source = getattr(snapshot, "appearance_identity_source_track_id", None)
                if linked_source is not None:
                    event["appearance_links"].append((timestamp_ms, int(linked_source)))

        for stream_index, snapshots in enumerate(streams):
            for snapshot in snapshots:
                key = (stream_index, int(snapshot.track_id))
                event = self._events.get(key)
                if event is None:
                    continue
                label = str(getattr(snapshot, "decision_label", "") or "").strip()
                if (
                    str(getattr(snapshot, "decision_status", "") or "").casefold()
                    == "accepted"
                    and label
                ):
                    event["face_proofs"].append((float(snapshot.timestamp_ms), label))

    def payload(self) -> dict[str, Any]:
        raw_events = [self._finalize_event(event) for event in self._events.values()]
        labels = sorted(
            {
                label
                for event in raw_events
                for label in [
                    *(event["_source_labels"].values()),
                    event["_candidate_label"],
                ]
                if label
            }
        )
        tokens = {label: f"identity_{index:03d}" for index, label in enumerate(labels, 1)}
        for event in raw_events:
            source_labels = event.pop("_source_labels")
            candidate_label = event.pop("_candidate_label")
            event["source_identity_tokens"] = {
                str(track_id): tokens[label]
                for track_id, label in source_labels.items()
                if label in tokens
            }
            event["candidate_identity_token"] = (
                None if candidate_label is None else tokens.get(candidate_label)
            )

        later = [
            event for event in raw_events if event["truth_source"] == "independent_later_face"
        ]
        track_observations = sum(self._track_observations_by_stream.values())
        unique_track_count = sum(len(values) for values in self._track_ids_by_stream.values())
        accepted_face_truth_observations = sum(self._accepted_observations_by_stream.values())
        accepted_face_truth_track_count = sum(
            len(values) for values in self._accepted_track_ids_by_stream.values()
        )
        coverage_state = (
            "no_current_tracks"
            if track_observations == 0
            else "current_tracks_without_face_truth"
            if accepted_face_truth_observations == 0
            else "face_truth_observed_without_candidate_events"
            if not raw_events
            else "later_face_proven_candidate_events"
            if later
            else "candidate_events_without_later_face_truth"
        )
        return {
            "schema_version": 1,
            "mode": "current_tracker_continuity_rescue_replay_evidence",
            "qualification_eligible": False,
            "tracker_lineage": "current_production_tracker",
            "coverage": {
                "state": coverage_state,
                "track_observations": track_observations,
                "unique_track_count": unique_track_count,
                "accepted_face_truth_observations": accepted_face_truth_observations,
                "accepted_face_truth_track_count": accepted_face_truth_track_count,
                "track_observations_by_stream": {
                    str(stream): int(count)
                    for stream, count in sorted(self._track_observations_by_stream.items())
                },
                "unique_track_count_by_stream": {
                    str(stream): len(values)
                    for stream, values in sorted(self._track_ids_by_stream.items())
                },
                "accepted_face_truth_observations_by_stream": {
                    str(stream): int(count)
                    for stream, count in sorted(self._accepted_observations_by_stream.items())
                },
                "accepted_face_truth_track_count_by_stream": {
                    str(stream): len(values)
                    for stream, values in sorted(self._accepted_track_ids_by_stream.items())
                },
                "interpretation": (
                    "Zero candidate events are informative only when current replay produced "
                    "accepted face truth. Runs without current face truth are retained as "
                    "coverage diagnostics, not negative continuity evidence."
                ),
            },
            "events": sorted(
                raw_events,
                key=lambda event: (
                    int(event["stream"]),
                    float(event["candidate_first_ms"]),
                    int(event["candidate_track_id"]),
                ),
            ),
            "summary": {
                "candidate_events": len(raw_events),
                "later_face_proven_events": len(later),
                "same_person": sum(event["truth_class"] == "same_person" for event in later),
                "different_person": sum(
                    event["truth_class"] == "different_person" for event in later
                ),
                "cpu_abstentions": sum(
                    event["cpu_appearance_outcome"] == "abstained" for event in later
                ),
                "cpu_wrong_links": sum(
                    event["cpu_appearance_outcome"] == "wrong_link" for event in later
                ),
                "promotion_eligible_residuals": sum(
                    event["truth_class"] == "same_person"
                    and event["cpu_appearance_outcome"] in {"abstained", "wrong_link"}
                    for event in later
                ),
                "hard_negatives": sum(
                    event["truth_class"] == "different_person" for event in later
                ),
            },
        }

    def _finalize_event(self, event: dict[str, Any]) -> dict[str, Any]:
        first_ms = float(event["candidate_first_ms"])
        source_labels: dict[int, str] = {}
        for source_id in sorted(event["source_track_ids"]):
            eligible = [
                (timestamp_ms, label)
                for timestamp_ms, label in self._accepted.get(
                    (int(event["stream"]), int(source_id)), ()
                )
                if timestamp_ms <= first_ms
            ]
            if eligible:
                source_labels[int(source_id)] = max(eligible, key=lambda item: item[0])[1]

        later_proofs = [
            proof for proof in event["face_proofs"] if float(proof[0]) > first_ms
        ]
        same_cycle = [
            proof for proof in event["face_proofs"] if float(proof[0]) == first_ms
        ]
        proof = (
            min(later_proofs, key=lambda item: float(item[0]))
            if later_proofs
            else min(same_cycle, key=lambda item: float(item[0]))
            if same_cycle
            else None
        )
        proof_ms = None if proof is None else float(proof[0])
        candidate_label = None if proof is None else str(proof[1])
        truth_source = (
            "unproven"
            if proof is None
            else "independent_later_face"
            if proof_ms is not None and proof_ms > first_ms
            else "same_cycle_face"
        )
        source_label_set = set(source_labels.values())
        truth_class = "unproven"
        if candidate_label is not None and source_label_set:
            truth_class = (
                "same_person" if candidate_label in source_label_set else "different_person"
            )

        proof_limit = float("inf") if proof_ms is None else proof_ms
        links = [
            (timestamp_ms, source_id)
            for timestamp_ms, source_id in event["appearance_links"]
            if first_ms <= float(timestamp_ms) <= proof_limit
        ]
        linked_source_id = None if not links else int(min(links, key=lambda item: item[0])[1])
        cpu_outcome = "abstained" if linked_source_id is None else "linked"
        if linked_source_id is not None and candidate_label is not None:
            linked_label = source_labels.get(linked_source_id)
            if linked_label is not None and linked_label != candidate_label:
                cpu_outcome = "wrong_link"

        return {
            "stream": int(event["stream"]),
            "candidate_track_id": int(event["candidate_track_id"]),
            "source_track_ids": sorted(int(value) for value in event["source_track_ids"]),
            "geometry_eligible": True,
            "candidate_first_ms": first_ms,
            "candidate_last_ms": float(event["candidate_last_ms"]),
            "candidate_bbox": list(event["candidate_bbox"]),
            "face_proof_ms": proof_ms,
            "face_proof_delay_ms": (
                None if proof_ms is None else round(proof_ms - first_ms, 3)
            ),
            "truth_source": truth_source,
            "truth_class": truth_class,
            "cpu_appearance_outcome": cpu_outcome,
            "cpu_linked_source_track_id": linked_source_id,
            "_source_labels": dict(source_labels),
            "_candidate_label": candidate_label,
        }
