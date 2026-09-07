from __future__ import annotations

"""Turn the archival weak-label corpus into a durable passage-development dataset.

The corpus may use old production passage output for prioritization, but physical
truth remains a separate paired-video-only ledger.  This module is deliberately
candidate-agnostic after the review queue is built: labels are never inferred
from passage output and existing reviewed labels survive future queue rebuilds.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


REVIEW_BUCKETS = (
    "confirmed_entry",
    "confirmed_exit",
    "expired_entry",
    "expired_exit",
    "people_without_passage",
)
MIN_NO_PASSAGE_HIGH_RATE_SECONDS = 10.0


def _number(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _aware_utc(value: object) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"timezone-aware datetime required: {value}")
    return parsed.astimezone(timezone.utc)


def _utc_window(value: object) -> list[str]:
    if isinstance(value, str):
        parts = value.split("/", 1)
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        raise ValueError(f"time window must be a two-item sequence or start/end string: {value}")
    if len(parts) != 2:
        raise ValueError(f"time window must contain exactly two endpoints: {value}")
    start, end = (_aware_utc(endpoint) for endpoint in parts)
    if end < start:
        raise ValueError(f"time window ends before it starts: {value}")
    return [start.isoformat(), end.isoformat()]


def _selection_metadata(item: Mapping[str, Any]) -> dict[str, Any]:
    kind = str(item.get("kind") or "")
    if kind == "weak_event":
        source = "old_production_weak_event"
    elif kind == "people_without_passage":
        source = "old_production_no_passage_pool"
    else:
        source = "unknown_archive_queue"
    return {
        "selection_source": source,
        "selection_output_independent": False,
        "independent_validation_eligible": False,
        "acceptance_eligible": False,
        "queue_bucket": item.get("bucket"),
        "event_session_ids": list(item.get("event_session_ids") or []),
        "weak_label_hint": dict(item.get("weak_label") or {}) or None,
    }


def _group_index(corpus: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(row.get("group_key")): dict(row)
        for row in corpus.get("groups") or []
        if isinstance(row, Mapping) and row.get("group_key")
    }


def _event_bucket(event: Mapping[str, Any]) -> str | None:
    status = str(event.get("status") or "").casefold()
    direction = str(event.get("direction") or "").casefold()
    if status not in {"confirmed", "expired"} or direction not in {"entry", "exit"}:
        return None
    return f"{status}_{direction}"


def _priority_for_event(event: Mapping[str, Any], group: Mapping[str, Any]) -> float:
    peak = int(group.get("max_peak_people") or event.get("event_local_peak_people") or 0)
    fps = max(_number(group.get("max_fps")), _number(event.get("event_local_max_fps")))
    confidence = _number(event.get("confidence"))
    status = str(event.get("status") or "").casefold()
    score = peak * 12.0 + min(fps, 15.0) * 0.5 + confidence * 4.0
    if peak >= 2:
        score += 20.0
    if status == "expired":
        # Expired hypotheses are especially useful for separating real misses
        # from correct noncrossing suppression.
        score += 8.0
    if int(group.get("event_count") or 0) >= 2:
        score += 5.0
    if int(group.get("dropped_pairs") or 0) > 0:
        score -= 30.0
    return score


def _priority_for_no_passage(group: Mapping[str, Any]) -> float:
    peak = int(group.get("max_peak_people") or 0)
    fps = _number(group.get("max_fps"))
    high_rate = _high_rate_review_summary(group)
    score = (
        _number(group.get("review_priority"))
        + peak * 10.0
        + min(fps, 15.0) * 0.5
        + min(float(high_rate["max_session_seconds"]), 60.0) * 0.25
    )
    if peak >= 2:
        score += 20.0
    if int(group.get("dropped_pairs") or 0) > 0:
        score -= 30.0
    return score


def _high_rate_review_summary(group: Mapping[str, Any]) -> dict[str, Any]:
    sessions = [
        session
        for session in group.get("sessions") or []
        if bool(session.get("playable")) and _number(session.get("target_fps")) >= 10.0
    ]
    sessions.sort(
        key=lambda session: (
            -_number(session.get("duration_seconds")),
            str(session.get("session_id") or ""),
        )
    )
    return {
        "session_ids": [str(session.get("session_id")) for session in sessions if session.get("session_id")],
        "coverage_seconds": round(sum(_number(session.get("duration_seconds")) for session in sessions), 3),
        "max_session_seconds": round(
            max((_number(session.get("duration_seconds")) for session in sessions), default=0.0),
            3,
        ),
        "preferred_session_id": None if not sessions else sessions[0].get("session_id"),
    }


def _event_review_item(
    event: Mapping[str, Any],
    group: Mapping[str, Any],
    bucket: str,
) -> dict[str, Any]:
    weak_key = str(event.get("weak_event_key") or "")
    return {
        "review_id": f"event:{weak_key}",
        "bucket": bucket,
        "kind": "weak_event",
        "priority": round(_priority_for_event(event, group), 4),
        "group_key": group.get("group_key"),
        "event_group_id": group.get("event_group_id"),
        "session_ids": list(group.get("session_ids") or []),
        "event_session_ids": list(event.get("event_session_ids") or []),
        "event_local_max_fps": event.get("event_local_max_fps"),
        "event_local_peak_people": event.get("event_local_peak_people"),
        "started_at": group.get("started_at"),
        "coverage_seconds": group.get("coverage_seconds"),
        "max_fps": group.get("max_fps"),
        "max_peak_people": group.get("max_peak_people"),
        "dropped_pairs": group.get("dropped_pairs"),
        "weak_label": {
            "event_id": event.get("event_id"),
            "direction": event.get("direction"),
            "status": event.get("status"),
            "confidence": event.get("confidence"),
            "occurrence_utc": event.get("occurrence_utc"),
            "tier": event.get("weak_label_tier"),
        },
        "truth_contract": "review paired camera_a.mp4 + camera_b.mp4 + timing.jsonl only",
    }


def _no_passage_review_item(group: Mapping[str, Any]) -> dict[str, Any]:
    group_key = str(group.get("group_key") or "")
    high_rate = _high_rate_review_summary(group)
    return {
        "review_id": f"group:{group_key}",
        "bucket": "people_without_passage",
        "kind": "people_without_passage",
        "priority": round(_priority_for_no_passage(group), 4),
        "group_key": group_key,
        "event_group_id": group.get("event_group_id"),
        "session_ids": list(group.get("session_ids") or []),
        "started_at": group.get("started_at"),
        "coverage_seconds": group.get("coverage_seconds"),
        "max_fps": group.get("max_fps"),
        "max_peak_people": group.get("max_peak_people"),
        "dropped_pairs": group.get("dropped_pairs"),
        "high_rate_review_session_ids": high_rate["session_ids"],
        "high_rate_coverage_seconds": high_rate["coverage_seconds"],
        "max_high_rate_session_seconds": high_rate["max_session_seconds"],
        "preferred_review_session_id": high_rate["preferred_session_id"],
        "weak_label": None,
        "truth_contract": "review paired camera_a.mp4 + camera_b.mp4 + timing.jsonl only",
    }


def build_review_queue(corpus: Mapping[str, Any], *, limit: int = 250) -> dict[str, Any]:
    """Build a stratified, deterministic real-video review queue."""
    if limit <= 0:
        raise ValueError("review queue limit must be positive")
    groups = _group_index(corpus)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for raw_event in corpus.get("events") or []:
        if not isinstance(raw_event, Mapping):
            continue
        bucket = _event_bucket(raw_event)
        if bucket is None:
            continue
        group = groups.get(str(raw_event.get("group_key") or ""))
        if group is None:
            continue
        # Review only footage that has useful cadence and at least one playable
        # session. Low-rate history remains in the corpus for mechanism mining.
        if _number(raw_event.get("event_local_max_fps")) < 10.0:
            continue
        if not any(bool(session.get("playable")) for session in group.get("sessions") or []):
            continue
        buckets[bucket].append(_event_review_item(raw_event, group, bucket))

    for raw_group in corpus.get("people_without_passage_review_pool") or []:
        if not isinstance(raw_group, Mapping) or _number(raw_group.get("max_fps")) < 10.0:
            continue
        high_rate = _high_rate_review_summary(raw_group)
        if float(high_rate["max_session_seconds"]) < MIN_NO_PASSAGE_HIGH_RATE_SECONDS:
            continue
        buckets["people_without_passage"].append(_no_passage_review_item(raw_group))

    for rows in buckets.values():
        rows.sort(key=lambda row: (-float(row["priority"]), str(row["review_id"])))

    quota = max(1, limit // len(REVIEW_BUCKETS))
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    for bucket in REVIEW_BUCKETS:
        for row in buckets.get(bucket, [])[:quota]:
            selected.append(row)
            selected_ids.add(str(row["review_id"]))

    if len(selected) < limit:
        remainder = [
            row
            for bucket in REVIEW_BUCKETS
            for row in buckets.get(bucket, [])
            if str(row["review_id"]) not in selected_ids
        ]
        remainder.sort(key=lambda row: (-float(row["priority"]), str(row["review_id"])))
        for row in remainder[: limit - len(selected)]:
            selected.append(row)
            selected_ids.add(str(row["review_id"]))

    selected.sort(
        key=lambda row: (
            REVIEW_BUCKETS.index(str(row["bucket"])),
            -float(row["priority"]),
            str(row["review_id"]),
        )
    )
    counts = Counter(str(row["bucket"]) for row in selected)
    return {
        "schema_version": 1,
        "purpose": "stratified paired-video truth review queue for archival passage development",
        "truth_boundary": (
            "weak production labels are queue hints only; physical truth must come from paired video plus timing"
        ),
        "source_corpus_summary": dict(corpus.get("summary") or {}),
        "requested_limit": limit,
        "selected_count": len(selected),
        "selected_by_bucket": {bucket: counts.get(bucket, 0) for bucket in REVIEW_BUCKETS},
        "available_by_bucket": {bucket: len(buckets.get(bucket, [])) for bucket in REVIEW_BUCKETS},
        "items": selected,
    }


def _new_label(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "review_id": item["review_id"],
        "group_key": item.get("group_key"),
        "session_ids": list(item.get("session_ids") or []),
        **_selection_metadata(item),
        "status": "pending",
        "truth_source": "paired_video_and_timing_only",
        "crossings": [],
        "noncrossing": None,
        "crowding": None,
        "review_confidence": None,
        "truth_window_start_utc": None,
        "truth_window_end_utc": None,
        "exhaustive_for_crossing_truth": False,
        "notes": "",
        "updated_at": None,
    }


def read_label_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if raw:
                row = json.loads(raw)
                if not isinstance(row, dict) or not row.get("review_id"):
                    raise ValueError("label ledger row is missing review_id")
                rows.append(row)
    return rows


def merge_label_ledger(
    queue: Mapping[str, Any], existing: Iterable[Mapping[str, Any]] = ()
) -> list[dict[str, Any]]:
    """Preserve durable truth while keeping pending work aligned with this queue."""
    queue_items = {
        str(item.get("review_id") or ""): item
        for item in queue.get("items") or []
        if isinstance(item, Mapping) and item.get("review_id")
    }
    by_id: dict[str, dict[str, Any]] = {}
    for raw in existing:
        review_id = str(raw.get("review_id") or "")
        if not review_id:
            continue
        if str(raw.get("status") or "") == "pending" and review_id not in queue_items:
            continue
        if review_id:
            by_id[review_id] = dict(raw)
    for review_id, item in queue_items.items():
        if review_id and review_id not in by_id:
            by_id[review_id] = _new_label(item)
        elif review_id:
            for key, value in _selection_metadata(item).items():
                by_id[review_id].setdefault(key, value)
    return [by_id[key] for key in sorted(by_id)]


def write_label_ledger(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), separators=(",", ":")) + "\n")
    temporary.replace(path)


def update_label(
    path: Path,
    *,
    review_id: str,
    crossings: list[Mapping[str, Any]],
    noncrossing: bool,
    crowding: str,
    review_confidence: str,
    truth_window_start_utc: str | None = None,
    truth_window_end_utc: str | None = None,
    exhaustive_for_crossing_truth: bool = False,
    notes: str = "",
) -> dict[str, Any]:
    """Atomically replace one pending/reviewed row with paired-video truth."""
    if crowding not in {"easy", "crowded", "unknown"}:
        raise ValueError("crowding must be easy, crowded, or unknown")
    if review_confidence not in {"high", "medium", "low"}:
        raise ValueError("review confidence must be high, medium, or low")
    if noncrossing and crossings:
        raise ValueError("a review row cannot be both noncrossing and contain crossings")
    if (truth_window_start_utc is None) != (truth_window_end_utc is None):
        raise ValueError("truth review window requires both start and end")
    review_window = None
    if truth_window_start_utc is not None and truth_window_end_utc is not None:
        review_window = _utc_window([truth_window_start_utc, truth_window_end_utc])
    if exhaustive_for_crossing_truth and review_window is None:
        raise ValueError("exhaustive truth requires an explicit reviewed time window")
    normalized_crossings = [_normalize_crossing(row) for row in crossings]
    if review_window is not None:
        review_start, review_end = (_aware_utc(value) for value in review_window)
        for crossing in normalized_crossings:
            crossing_window = crossing.get("time_window_utc")
            if crossing_window is None:
                continue
            crossing_start, crossing_end = (_aware_utc(value) for value in crossing_window)
            if crossing_start < review_start or crossing_end > review_end:
                raise ValueError("crossing truth falls outside the reviewed time window")
    rows = read_label_ledger(path)
    matches = [index for index, row in enumerate(rows) if str(row.get("review_id")) == review_id]
    if len(matches) != 1:
        raise KeyError(f"review_id must identify exactly one ledger row: {review_id}")
    index = matches[0]
    updated = dict(rows[index])
    updated.update(
        {
            "status": "reviewed",
            "truth_source": "paired_video_and_timing_only",
            "crossings": normalized_crossings,
            "noncrossing": bool(noncrossing),
            "crowding": crowding,
            "review_confidence": review_confidence,
            "truth_window_start_utc": None if review_window is None else review_window[0],
            "truth_window_end_utc": None if review_window is None else review_window[1],
            "exhaustive_for_crossing_truth": bool(exhaustive_for_crossing_truth),
            "notes": str(notes),
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    rows[index] = updated
    write_label_ledger(path, rows)
    return updated


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _session_to_group(corpus: Mapping[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for group in corpus.get("groups") or []:
        if not isinstance(group, Mapping) or not group.get("group_key"):
            continue
        group_key = str(group["group_key"])
        for session_id in group.get("session_ids") or []:
            result[str(session_id)] = group_key
    return result


def _event_group_to_group(corpus: Mapping[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for group in corpus.get("groups") or []:
        if not isinstance(group, Mapping) or not group.get("group_key"):
            continue
        event_group_id = str(group.get("event_group_id") or "")
        if event_group_id:
            result[event_group_id] = str(group["group_key"])
    return result


def _truth_provenance(path: Path, truth: Mapping[str, Any]) -> dict[str, Any]:
    review_protocol = truth.get("review_protocol")
    review_protocol = review_protocol if isinstance(review_protocol, Mapping) else {}
    frozen = any(
        bool(value)
        for key, value in truth.items()
        if str(key).startswith("frozen_before_")
    )
    return {
        "source_truth_id": str(truth.get("truth_id") or path.stem),
        "source_truth_path": str(path),
        "source_truth_sha256": _sha256(path),
        "frozen_before_candidate_replay": frozen,
        "candidate_blind": bool(
            truth.get("candidate_blind", review_protocol.get("candidate_blind", False))
        ),
        "acceptance_eligible": bool(truth.get("acceptance_eligible", False)),
    }


def _normalize_crossing(row: Mapping[str, Any]) -> dict[str, Any]:
    result = {
        "truth_id": row.get("truth_id"),
        "actor": row.get("actor"),
        "direction": row.get("direction"),
        "review_note": row.get("review_note"),
    }
    if row.get("time_window_utc") is not None:
        result["time_window_utc"] = _utc_window(row.get("time_window_utc"))
    elif row.get("time_window_local") is not None:
        result["time_window_utc"] = _utc_window(row.get("time_window_local"))
        result["time_window_local"] = row.get("time_window_local")
    return result


def _optional_utc(value: object) -> str | None:
    if value in (None, ""):
        return None
    return _aware_utc(value).isoformat()


def import_reviewed_truth(
    corpus: Mapping[str, Any], truth_paths: Iterable[Path]
) -> list[dict[str, Any]]:
    """Import prior paired-video truth as provenance-tagged development labels.

    Supported historical truth shapes are the exhaustive ``windows`` format
    and the earlier top-level ``crossings``/``noncrossing_targets`` format.
    Each source unit remains separate. Overlapping source units are marked so
    downstream scoring can avoid double-counting them.
    """
    session_to_group = _session_to_group(corpus)
    event_group_to_group = _event_group_to_group(corpus)
    imported: list[dict[str, Any]] = []
    seen_sessions: dict[str, str] = {}

    for path in truth_paths:
        truth = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(truth, Mapping):
            raise ValueError(f"truth file is not a JSON object: {path}")
        provenance = _truth_provenance(path, truth)
        truth_id = str(provenance["source_truth_id"])

        windows = truth.get("windows")
        if isinstance(windows, list):
            for order, raw_window in enumerate(windows):
                if not isinstance(raw_window, Mapping):
                    continue
                anchor = str(raw_window.get("anchor_session_id") or "")
                event_group_id = str(raw_window.get("event_group_id") or "")
                group_key = event_group_to_group.get(event_group_id) or session_to_group.get(anchor)
                crossings = [
                    _normalize_crossing(row)
                    for row in raw_window.get("crossings") or []
                    if isinstance(row, Mapping)
                ]
                review_id = f"seed:{truth_id}:{raw_window.get('window_id') or order}"
                imported.append(
                    {
                        "review_id": review_id,
                        "group_key": group_key,
                        "session_ids": [anchor] if anchor else [],
                        "status": "reviewed",
                        "truth_source": "paired_video_and_timing_only",
                        "crossings": crossings,
                        "noncrossing": not crossings,
                        "crowding": str(raw_window.get("easy_or_crowded") or "unknown"),
                        "review_confidence": "high" if raw_window.get("exhaustive") else "medium",
                        "notes": str(raw_window.get("review_note") or ""),
                        "updated_at": None,
                        "challenge": raw_window.get("challenge"),
                        "truth_window_start_utc": raw_window.get("window_start_utc"),
                        "truth_window_end_utc": raw_window.get("window_end_utc"),
                        "exhaustive_for_crossing_truth": bool(raw_window.get("exhaustive")),
                        "overlaps_imported_review_id": seen_sessions.get(anchor),
                        **provenance,
                    }
                )
                if anchor:
                    seen_sessions.setdefault(anchor, review_id)
            continue

        units: list[Mapping[str, Any]] = []
        raw_units = truth.get("units")
        if isinstance(raw_units, list):
            units.extend(row for row in raw_units if isinstance(row, Mapping))
        raw_unit = truth.get("unit")
        if isinstance(raw_unit, Mapping):
            units.append(raw_unit)
        if units:
            for order, raw_unit in enumerate(units):
                session_ids = [str(value) for value in raw_unit.get("session_ids") or []]
                candidate_groups = {
                    session_to_group[session_id]
                    for session_id in session_ids
                    if session_id in session_to_group
                }
                group_key = next(iter(candidate_groups)) if len(candidate_groups) == 1 else None
                crossings = [
                    _normalize_crossing(row)
                    for row in raw_unit.get("crossings") or []
                    if isinstance(row, Mapping)
                ]
                unit_id = str(raw_unit.get("unit_id") or order)
                review_id = f"seed:{truth_id}:unit:{unit_id}"
                overlap = next(
                    (seen_sessions[session_id] for session_id in session_ids if session_id in seen_sessions),
                    None,
                )
                imported.append(
                    {
                        "review_id": review_id,
                        "group_key": group_key,
                        "session_ids": session_ids,
                        "status": "reviewed",
                        "truth_source": "paired_video_and_timing_only",
                        "crossings": crossings,
                        "noncrossing": not crossings,
                        "crowding": str(raw_unit.get("easy_or_crowded") or "unknown"),
                        "review_confidence": (
                            "high"
                            if raw_unit.get("exhaustive_for_crossing_truth")
                            else "medium"
                        ),
                        "notes": str(raw_unit.get("review_note") or ""),
                        "updated_at": None,
                        "target_fps": raw_unit.get("target_fps"),
                        "truth_window_start_utc": _optional_utc(
                            raw_unit.get("window_start_utc")
                            or raw_unit.get("capture_started_at_utc")
                            or raw_unit.get("capture_started_at_local")
                            or raw_unit.get("review_started_at_utc")
                        ),
                        "truth_window_end_utc": _optional_utc(
                            raw_unit.get("window_end_utc")
                            or raw_unit.get("capture_finished_at_utc")
                            or raw_unit.get("capture_finished_at_local")
                            or raw_unit.get("review_finished_at_utc")
                        ),
                        "exhaustive_for_crossing_truth": bool(
                            raw_unit.get("exhaustive_for_crossing_truth")
                        ),
                        "overlaps_imported_review_id": overlap,
                        **provenance,
                    }
                )
                for session_id in session_ids:
                    seen_sessions.setdefault(session_id, review_id)
            continue

        for order, raw_crossing in enumerate(truth.get("crossings") or []):
            if not isinstance(raw_crossing, Mapping):
                continue
            anchor = str(raw_crossing.get("anchor_session_id") or "")
            event_group_id = str(raw_crossing.get("event_group_id") or "")
            group_key = event_group_to_group.get(event_group_id) or session_to_group.get(anchor)
            crossing = _normalize_crossing(raw_crossing)
            review_id = f"seed:{truth_id}:crossing:{raw_crossing.get('truth_id') or order}"
            imported.append(
                {
                    "review_id": review_id,
                    "group_key": group_key,
                    "session_ids": [anchor] if anchor else [],
                    "status": "reviewed",
                    "truth_source": "paired_video_and_timing_only",
                    "crossings": [crossing],
                    "noncrossing": False,
                    "crowding": str(raw_crossing.get("easy_or_crowded") or ("crowded" if int(raw_crossing.get("peak_people") or 0) >= 2 else "easy")),
                    "review_confidence": str(raw_crossing.get("review_confidence") or "high"),
                    "notes": str(raw_crossing.get("review_note") or ""),
                    "updated_at": None,
                    "truth_window_start_utc": crossing.get("time_window_utc", [None, None])[0],
                    "truth_window_end_utc": crossing.get("time_window_utc", [None, None])[1],
                    "exhaustive_for_crossing_truth": False,
                    "overlaps_imported_review_id": seen_sessions.get(anchor),
                    **provenance,
                }
            )
            if anchor:
                seen_sessions.setdefault(anchor, review_id)

        for order, raw_negative in enumerate(truth.get("noncrossing_targets") or []):
            if not isinstance(raw_negative, Mapping):
                continue
            anchor = str(raw_negative.get("session_id") or "")
            event_group_id = str(raw_negative.get("event_group_id") or "")
            group_key = event_group_to_group.get(event_group_id) or session_to_group.get(anchor)
            review_id = f"seed:{truth_id}:noncrossing:{anchor or order}"
            imported.append(
                {
                    "review_id": review_id,
                    "group_key": group_key,
                    "session_ids": [anchor] if anchor else [],
                    "status": "reviewed",
                    "truth_source": "paired_video_and_timing_only",
                    "crossings": [],
                    "noncrossing": True,
                    "crowding": "crowded" if int(raw_negative.get("peak_people") or 0) >= 2 else "unknown",
                    "review_confidence": "high",
                    "notes": str(raw_negative.get("review_note") or ""),
                    "updated_at": None,
                    "challenge": raw_negative.get("challenge"),
                    "truth_window_start_utc": None,
                    "truth_window_end_utc": None,
                    "exhaustive_for_crossing_truth": False,
                    "overlaps_imported_review_id": seen_sessions.get(anchor),
                    **provenance,
                }
            )
            if anchor:
                seen_sessions.setdefault(anchor, review_id)
    return imported


def merge_seed_truth(
    labels: Iterable[Mapping[str, Any]], seeds: Iterable[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Append imported reviewed truth without overwriting an existing row."""
    by_id = {str(row.get("review_id")): dict(row) for row in labels if row.get("review_id")}
    for raw in seeds:
        review_id = str(raw.get("review_id") or "")
        if review_id and review_id not in by_id:
            by_id[review_id] = dict(raw)
    return [by_id[key] for key in sorted(by_id)]


def _peak_bucket(value: int) -> str:
    if value <= 0:
        return "0"
    if value == 1:
        return "1"
    if value == 2:
        return "2"
    return "3_plus"


def _mechanisms(group: Mapping[str, Any], events: list[Mapping[str, Any]]) -> list[str]:
    result: list[str] = []
    if int(group.get("max_peak_people") or 0) >= 2:
        result.append("multi_person_overlap")
    if len(events) >= 2:
        result.append("multiple_handoff_hypotheses")
    if any(str(event.get("status") or "").casefold() == "expired" for event in events):
        result.append("handoff_expiry_or_noncrossing")
    if not events:
        result.append("visible_person_without_passage")
    if int(group.get("dropped_pairs") or 0) > 0:
        result.append("recording_gap_or_drop")
    if not result:
        result.append("clean_single_passage")
    return result


def build_synthetic_reference(
    corpus: Mapping[str, Any],
    queue: Mapping[str, Any],
    *,
    labels: Iterable[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Export empirical archive mechanisms to guide synthetic stress generation."""
    events_by_group: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for event in corpus.get("events") or []:
        if isinstance(event, Mapping):
            events_by_group[str(event.get("group_key") or "")].append(event)

    peak_counts: Counter[str] = Counter()
    fps_counts: Counter[str] = Counter()
    mechanism_counts: Counter[str] = Counter()
    group_count = 0
    for group in corpus.get("groups") or []:
        if not isinstance(group, Mapping):
            continue
        group_count += 1
        peak_counts[_peak_bucket(int(group.get("max_peak_people") or 0))] += 1
        fps_counts[str(_number(group.get("max_fps")))] += 1
        for mechanism in _mechanisms(group, events_by_group.get(str(group.get("group_key") or ""), [])):
            mechanism_counts[mechanism] += 1

    reference_cases = []
    for item in queue.get("items") or []:
        group_key = str(item.get("group_key") or "")
        group = _group_index(corpus).get(group_key, {})
        reference_cases.append(
            {
                "review_id": item.get("review_id"),
                "group_key": group_key,
                "session_ids": list(item.get("session_ids") or []),
                "max_peak_people": item.get("max_peak_people"),
                "max_fps": item.get("max_fps"),
                "mechanisms": _mechanisms(group, events_by_group.get(group_key, [])),
            }
        )

    reviewed = [
        dict(row)
        for row in labels
        if str(row.get("status") or "") == "reviewed"
        and str(row.get("truth_source") or "") == "paired_video_and_timing_only"
        and not row.get("overlaps_imported_review_id")
    ]
    reviewed_crossings = [
        crossing
        for row in reviewed
        for crossing in row.get("crossings") or []
        if isinstance(crossing, Mapping)
    ]
    reviewed_directions = Counter(str(row.get("direction") or "unknown") for row in reviewed_crossings)
    reviewed_crowding = Counter(str(row.get("crowding") or "unknown") for row in reviewed)
    reviewed_noncrossing = sum(bool(row.get("noncrossing")) for row in reviewed)

    return {
        "schema_version": 1,
        "purpose": "empirical installed-camera reference for synthetic passage stress generation",
        "warning": (
            "mechanisms and frequencies are development references, not physical truth; use reviewed ledger labels "
            "when assigning synthetic scenario truth"
        ),
        "archive_group_count": group_count,
        "peak_people_distribution": dict(sorted(peak_counts.items())),
        "max_fps_distribution": dict(sorted(fps_counts.items(), key=lambda item: _number(item[0]))),
        "mechanism_prevalence": dict(sorted(mechanism_counts.items())),
        "weak_event_status_distribution": dict(
            sorted(Counter(str(event.get("status") or "unknown") for event in corpus.get("events") or []).items())
        ),
        "weak_event_direction_distribution": dict(
            sorted(Counter(str(event.get("direction") or "unknown") for event in corpus.get("events") or []).items())
        ),
        "reviewed_truth": {
            "review_units": len(reviewed),
            "crossings": len(reviewed_crossings),
            "noncrossing_units": reviewed_noncrossing,
            "direction_distribution": dict(sorted(reviewed_directions.items())),
            "crowding_distribution": dict(sorted(reviewed_crowding.items())),
        },
        "review_reference_cases": reference_cases,
    }


def build_dataset_artifacts(
    corpus: Mapping[str, Any],
    *,
    output_dir: Path,
    queue_limit: int = 250,
    truth_paths: Iterable[Path] = (),
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    queue = build_review_queue(corpus, limit=queue_limit)
    queue_path = output_dir / "review_queue.json"
    labels_path = output_dir / "labels.jsonl"
    synthetic_path = output_dir / "synthetic_reference.json"
    queue_path.write_text(json.dumps(queue, indent=2) + "\n", encoding="utf-8")
    labels = merge_label_ledger(queue, read_label_ledger(labels_path))
    seeds = import_reviewed_truth(corpus, truth_paths)
    labels = merge_seed_truth(labels, seeds)
    write_label_ledger(labels_path, labels)
    synthetic = build_synthetic_reference(corpus, queue, labels=labels)
    synthetic_path.write_text(json.dumps(synthetic, indent=2) + "\n", encoding="utf-8")
    return {
        "review_queue": str(queue_path),
        "labels": str(labels_path),
        "synthetic_reference": str(synthetic_path),
        "selected_count": queue["selected_count"],
        "selected_by_bucket": queue["selected_by_bucket"],
        "label_rows": len(labels),
        "seed_truth_rows": len(seeds),
        "reviewed_rows": sum(str(row.get("status") or "") == "reviewed" for row in labels),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--queue-limit", type=int, default=250)
    parser.add_argument(
        "--truth",
        type=Path,
        action="append",
        default=[],
        help="Prior paired-video truth JSON to import as development truth. Repeatable.",
    )
    args = parser.parse_args()
    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    summary = build_dataset_artifacts(
        corpus,
        output_dir=args.output_dir,
        queue_limit=args.queue_limit,
        truth_paths=args.truth,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
