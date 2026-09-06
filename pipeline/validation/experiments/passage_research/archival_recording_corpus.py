from __future__ import annotations

"""Build a weak-label passage corpus from automatic recorder history.

This is development tooling, not an acceptance scorer.  It deliberately uses
the production RecordingLibrary catalog so stale/group-inherited passage rows
are filtered with the same footage-ownership rules as the recording browser.
Old production passage decisions are retained only as weak labels.  Ambiguous,
unconfirmed, low-cadence, or inconsistent cases are routed to manual review.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from smartcampus.runtime.recording_browser import RecordingLibrary


AUTO_WEAK_MIN_CONFIDENCE = 0.90
AUTO_WEAK_MIN_FPS = 10.0


def _epoch(value: object) -> float | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _iso(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat(timespec="milliseconds")


def _number(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _event_payload(event: Mapping[str, Any]) -> tuple[str, str, str, float | None, str | None, str | None]:
    confidence = event.get("confidence")
    return (
        str(event.get("event_id") or "").strip(),
        str(event.get("direction") or "").casefold(),
        str(event.get("status") or "").casefold(),
        None if confidence in (None, "") else _number(confidence),
        None if event.get("source_camera") in (None, "") else str(event.get("source_camera")),
        None if event.get("arrival_camera") in (None, "") else str(event.get("arrival_camera")),
    )


def _merge_intervals(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    ordered = sorted((float(a), float(b)) for a, b in intervals if b >= a)
    merged: list[list[float]] = []
    for start, stop in ordered:
        if not merged or start > merged[-1][1] + 1e-6:
            merged.append([start, stop])
        else:
            merged[-1][1] = max(merged[-1][1], stop)
    return [(start, stop) for start, stop in merged]


def build_corpus(catalogs: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Return a group-aware archive index from production recording catalogs."""

    sessions: dict[str, dict[str, Any]] = {}
    for catalog in catalogs:
        for raw in catalog.get("recordings") or []:
            if not isinstance(raw, Mapping):
                continue
            session_id = str(raw.get("session_id") or "").strip()
            if not session_id or session_id in sessions:
                continue
            start = _epoch(raw.get("started_at"))
            duration = max(0.0, _number(raw.get("duration_seconds")))
            stop = _epoch(raw.get("finished_at"))
            if stop is None and start is not None:
                stop = start + duration
            group_id = str(raw.get("event_group_id") or "").strip()
            retention = str(raw.get("retention_class") or "background").casefold()
            group_key = group_id if group_id else f"session:{session_id}"
            events = [dict(event) for event in (raw.get("passage_events") or []) if isinstance(event, Mapping)]
            sessions[session_id] = {
                "session_id": session_id,
                "group_key": group_key,
                "event_group_id": group_id or None,
                "retention_class": retention,
                "started_at": raw.get("started_at"),
                "finished_at": raw.get("finished_at"),
                "start_epoch": start,
                "stop_epoch": stop,
                "duration_seconds": duration,
                "target_fps": _number(raw.get("target_fps")),
                "paired_samples": int(raw.get("paired_samples") or 0),
                "dropped_pairs": int(raw.get("dropped_pairs") or 0),
                "peak_people": int(raw.get("peak_people") or 0),
                "has_people": bool(raw.get("has_people")),
                "playable": bool(raw.get("playable")),
                "health_reasons": [str(v) for v in (raw.get("health_reasons") or [])],
                "passage_events": events,
            }

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for session in sessions.values():
        groups[session["group_key"]].append(session)

    group_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    people_without_passage: list[dict[str, Any]] = []

    for group_key, members in groups.items():
        members.sort(key=lambda item: (item["start_epoch"] is None, item["start_epoch"] or 0.0, item["session_id"]))
        event_copies: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        coverage: list[tuple[float, float]] = []
        for session in members:
            if session["start_epoch"] is not None and session["stop_epoch"] is not None:
                coverage.append((session["start_epoch"], session["stop_epoch"]))
            for event in session["passage_events"]:
                event_id = str(event.get("event_id") or "").strip()
                if event_id:
                    event_copies[event_id].append((session, event))

        merged_coverage = _merge_intervals(coverage)
        coverage_seconds = sum(stop - start for start, stop in merged_coverage)
        group_event_rows: list[dict[str, Any]] = []

        for event_id, copies in sorted(event_copies.items()):
            payloads = {_event_payload(event) for _, event in copies}
            semantic_payloads = {(p[1], p[2]) for p in payloads}
            direction_values = sorted({p[1] for p in payloads if p[1]})
            status_values = sorted({p[2] for p in payloads if p[2]})
            confidences = [p[3] for p in payloads if p[3] is not None]
            occurrence_epochs: list[float] = []
            for session, event in copies:
                if session["start_epoch"] is None or event.get("at_seconds") in (None, ""):
                    continue
                occurrence_epochs.append(session["start_epoch"] + _number(event.get("at_seconds")))

            consistent = len(semantic_payloads) == 1
            direction = direction_values[0] if len(direction_values) == 1 else ""
            status = status_values[0] if len(status_values) == 1 else ""
            confidence = max(confidences) if confidences else None
            local_fps = max(session["target_fps"] for session, _ in copies)
            local_peak = max(session["peak_people"] for session, _ in copies)
            occurrence_spread = (
                max(occurrence_epochs) - min(occurrence_epochs) if len(occurrence_epochs) >= 2 else 0.0
            )

            review_reasons: list[str] = []
            if not consistent:
                review_reasons.append("inconsistent_old_production_payload")
            if status != "confirmed":
                review_reasons.append("old_production_not_confirmed")
            if confidence is None or confidence < AUTO_WEAK_MIN_CONFIDENCE:
                review_reasons.append("old_production_confidence_below_auto_weak_threshold")
            if local_fps < AUTO_WEAK_MIN_FPS:
                review_reasons.append("event_local_cadence_below_10fps")
            if occurrence_spread > 0.75:
                review_reasons.append("event_occurrence_time_inconsistent_across_copies")
            if any(session["health_reasons"] for session, _ in copies):
                review_reasons.append("recording_health_warning")
            if not any(session["playable"] for session, _ in copies):
                review_reasons.append("event_media_not_playable")

            high_confidence_weak = not review_reasons
            row = {
                "weak_event_key": f"{group_key}::{event_id}",
                "group_key": group_key,
                "event_group_id": members[0]["event_group_id"],
                "event_id": event_id,
                "direction": direction or None,
                "status": status or None,
                "confidence": None if confidence is None else round(confidence, 6),
                "old_production_payload_consistent": consistent,
                "copy_count": len(copies),
                "event_session_ids": sorted({session["session_id"] for session, _ in copies}),
                "event_local_max_fps": local_fps,
                "event_local_peak_people": local_peak,
                "occurrence_utc": _iso(sum(occurrence_epochs) / len(occurrence_epochs)) if occurrence_epochs else None,
                "occurrence_spread_seconds": round(occurrence_spread, 6),
                "weak_label_tier": (
                    "high_confidence_replay_priority"
                    if high_confidence_weak
                    else "manual_review"
                ),
                "truth_eligible_without_video_review": False,
                "video_review_required_for_truth": True,
                "review_reasons": review_reasons,
            }
            event_rows.append(row)
            group_event_rows.append(row)

        group_row = {
            "group_key": group_key,
            "event_group_id": members[0]["event_group_id"],
            "session_ids": [member["session_id"] for member in members],
            "sessions": [
                {
                    "session_id": member["session_id"],
                    "started_at": member["started_at"],
                    "duration_seconds": member["duration_seconds"],
                    "target_fps": member["target_fps"],
                    "peak_people": member["peak_people"],
                    "has_people": member["has_people"],
                    "playable": member["playable"],
                    "retention_class": member["retention_class"],
                    "dropped_pairs": member["dropped_pairs"],
                }
                for member in members
            ],
            "session_count": len(members),
            "started_at": _iso(min((a for a, _ in coverage), default=None)),
            "finished_at": _iso(max((b for _, b in coverage), default=None)),
            "coverage_seconds": round(coverage_seconds, 3),
            "fps_values": sorted({member["target_fps"] for member in members}),
            "max_fps": max((member["target_fps"] for member in members), default=0.0),
            "max_peak_people": max((member["peak_people"] for member in members), default=0),
            "paired_samples": sum(member["paired_samples"] for member in members),
            "dropped_pairs": sum(member["dropped_pairs"] for member in members),
            "event_count": len(group_event_rows),
            "high_confidence_replay_priority_count": sum(
                row["weak_label_tier"] == "high_confidence_replay_priority"
                for row in group_event_rows
            ),
            "manual_review_event_count": sum(row["weak_label_tier"] == "manual_review" for row in group_event_rows),
        }
        group_rows.append(group_row)

        if not group_event_rows and any(member["has_people"] for member in members):
            people_without_passage.append(
                {
                    **group_row,
                    "review_priority": (
                        3 * group_row["max_peak_people"]
                        + min(group_row["coverage_seconds"], 120.0) / 20.0
                        + min(group_row["max_fps"], 15.0) / 5.0
                    ),
                    "review_reason": "people_visible_without_footage_backed_old_production_passage",
                }
            )

    event_rows.sort(
        key=lambda row: (
            row["weak_label_tier"] != "manual_review",
            -row["event_local_peak_people"],
            -(row["confidence"] or 0.0),
            row["weak_event_key"],
        )
    )
    group_rows.sort(key=lambda row: (row["started_at"] or "", row["group_key"]))
    people_without_passage.sort(
        key=lambda row: (-row["review_priority"], row["started_at"] or "", row["group_key"])
    )

    fps_counter = Counter(session["target_fps"] for session in sessions.values())
    event_status = Counter(row["status"] or "unknown" for row in event_rows)
    event_direction = Counter(row["direction"] or "unknown" for row in event_rows)
    return {
        "schema_version": 1,
        "purpose": "development-only archival real passage corpus; old production decisions are weak labels, never ground truth",
        "policy": {
            "event_identity": "event_group_id + event_id; bare event_id is not globally unique",
            "high_confidence_replay_priority_min_confidence": AUTO_WEAK_MIN_CONFIDENCE,
            "high_confidence_replay_priority_min_event_local_fps": AUTO_WEAK_MIN_FPS,
            "high_confidence_replay_priority_requires": [
                "footage-backed production catalog event",
                "confirmed old production status",
                "consistent direction/status across copies in the same event group",
                "confidence at or above threshold",
                "event-local recording cadence at or above threshold",
                "event occurrence timestamps agree within 0.75 seconds",
                "no recorder health warning on event-bearing copies",
                "at least one event-bearing copy remains playable",
            ],
            "manual_review_rule": (
                "all old-production decisions remain weak labels; the high-confidence tier is only a replay/review "
                "priority. Every event must be independently video-reviewed before it can become development truth"
            ),
        },
        "summary": {
            "sessions": len(sessions),
            "groups": len(group_rows),
            "groups_with_events": sum(row["event_count"] > 0 for row in group_rows),
            "footage_backed_weak_events": len(event_rows),
            "high_confidence_replay_priority_events": sum(
                row["weak_label_tier"] == "high_confidence_replay_priority"
                for row in event_rows
            ),
            "manual_review_events": sum(row["weak_label_tier"] == "manual_review" for row in event_rows),
            "people_without_passage_groups": len(people_without_passage),
            "session_fps_distribution": {str(key): value for key, value in sorted(fps_counter.items())},
            "weak_event_status_distribution": dict(sorted(event_status.items())),
            "weak_event_direction_distribution": dict(sorted(event_direction.items())),
        },
        "events": event_rows,
        "groups": group_rows,
        "people_without_passage_review_pool": people_without_passage,
    }


def build_from_library(library: RecordingLibrary, *, days: list[str] | None = None) -> dict[str, Any]:
    selected_days = days or sorted(library.list_days(limit=366))
    catalogs = [library.list_day(day) for day in selected_days]
    result = build_corpus(catalogs)
    result["source"] = {
        "recording_root": str(library.root()),
        "days": selected_days,
        "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(timespec="seconds"),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording-root", type=Path)
    parser.add_argument("--day", action="append", dest="days")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    library = RecordingLibrary(root=args.recording_root)
    try:
        corpus = build_from_library(library, days=args.days)
    finally:
        library.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(corpus, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(corpus["summary"], indent=2))


if __name__ == "__main__":
    main()
