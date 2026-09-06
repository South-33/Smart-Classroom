"""Replay frozen V20 on exhaustively reviewed archival real windows.

This is a development evaluator, not the controlled-real acceptance gate. Old
production events may be used to locate interesting archive windows, but the
truth consumed here must be frozen from synchronized saved video before V20 is
run. Every confirmed V20 event inside a reviewed window is therefore scored.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .real_recording_candidate_replay import (
    ReplayUnit,
    SavedCycle,
    Session,
    _clock_mapping,
    _load_sessions,
    _sha256,
    _window_cycles,
)
from .real_recording_v8_replay import (
    _load_embedding_cache,
    _replay_unit_v8,
    build_embedding_cache_for_units,
)


UTC = timezone.utc


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"timezone-aware datetime required: {value}")
    return parsed.astimezone(UTC)


def _interval_overlap(first: Sequence[str], second: Sequence[str]) -> bool:
    a0, a1 = (_parse_time(str(value)) for value in first)
    b0, b1 = (_parse_time(str(value)) for value in second)
    return max(a0, b0) <= min(a1, b1)


def _review_clock_points(cycles: Sequence[SavedCycle]) -> dict[str, list[tuple[float, float]]]:
    """Map each camera capture timestamp to the exact saved-video review clock.

    Old recorder generations did not persist ``timing.jsonl``. Their MP4 files
    still contain one frame per ``samples.jsonl`` row, so manual review uses the
    saved frame index at the declared writer FPS. Actual capture cadence can be
    slower or bursty, which makes one constant wall-minus-monotonic offset
    invalid. This map preserves V20's original monotonic timing while translating
    its source/arrival endpoints back onto the same frame clock used to label the
    video.
    """

    points: dict[str, list[tuple[float, float]]] = {"A": [], "B": []}
    for cycle in cycles:
        wall_epoch = cycle.wall_time.timestamp()
        for slot in ("A", "B"):
            camera = cycle.row.get(slot) or {}
            captured_at_ns = camera.get("captured_at_ns")
            if captured_at_ns is None:
                continue
            points[slot].append((float(captured_at_ns) / 1_000_000.0, wall_epoch))
    for slot in points:
        points[slot].sort(key=lambda item: item[0])
    return points


def _interpolate_review_epoch(points: Sequence[tuple[float, float]], timestamp_ms: float) -> float:
    if not points:
        raise RuntimeError("legacy review-clock mapping has no camera capture points")
    times = [item[0] for item in points]
    index = bisect_left(times, float(timestamp_ms))
    if index < len(points) and abs(points[index][0] - float(timestamp_ms)) <= 1e-6:
        return points[index][1]
    if index == 0 or index == len(points):
        raise RuntimeError(
            f"event timestamp {timestamp_ms:.3f} ms falls outside legacy review-clock coverage"
        )
    left_time, left_wall = points[index - 1]
    right_time, right_wall = points[index]
    if right_time <= left_time:
        raise RuntimeError("legacy review-clock capture timestamps are not strictly increasing")
    weight = (float(timestamp_ms) - left_time) / (right_time - left_time)
    return left_wall + weight * (right_wall - left_wall)


def _event_review_clock_interval(
    event: Mapping[str, Any],
    points: Mapping[str, Sequence[tuple[float, float]]],
) -> list[str]:
    endpoints: list[float] = []
    for key in ("source", "arrival"):
        endpoint = event.get(key)
        if not isinstance(endpoint, Mapping):
            continue
        slot = str(endpoint.get("slot_id") or "").upper()
        timestamp_ms = endpoint.get("timestamp_ms")
        if slot not in points or timestamp_ms is None:
            raise RuntimeError(f"candidate event has incomplete {key} endpoint for review-clock mapping")
        endpoints.append(_interpolate_review_epoch(points[slot], float(timestamp_ms)))
    if not endpoints:
        raise RuntimeError("candidate event has no timestamped endpoint for review-clock mapping")
    return [
        datetime.fromtimestamp(min(endpoints), tz=UTC).isoformat(),
        datetime.fromtimestamp(max(endpoints), tz=UTC).isoformat(),
    ]


def _remap_report_to_legacy_review_clock(
    report: dict[str, Any],
    cycles: Sequence[SavedCycle],
) -> None:
    points = _review_clock_points(cycles)
    for collection in ("confirmed_events", "all_events"):
        for event in report.get(collection) or []:
            event["constant_offset_wall_interval_utc"] = list(event["wall_interval_utc"])
            event["wall_interval_utc"] = _event_review_clock_interval(event, points)
    report["scoring_clock"] = {
        "kind": "legacy_saved_video_frame_clock",
        "acceptance_eligible": False,
        "semantics": (
            "V20 runs on original captured_at_ns monotonic timestamps; event endpoints are then "
            "interpolated onto the saved MP4/sample-index clock used for candidate-blind video truth"
        ),
    }


def _uses_legacy_review_clock(cycles: Sequence[SavedCycle], maximum_span_ms: float) -> bool:
    mapping = _clock_mapping(cycles)
    if mapping["span_ms"] <= float(maximum_span_ms):
        return False
    session_paths = {cycle.session_path for cycle in cycles}
    if any((path / "timing.jsonl").is_file() for path in session_paths):
        raise RuntimeError(
            f"clock mapping span {mapping['span_ms']:.3f} ms exceeds frozen {maximum_span_ms:.3f} ms gate "
            "despite recorder timing.jsonl; legacy frame-clock fallback is not allowed"
        )
    return True


def _saved_track_replay_fidelity(cycles: Sequence[SavedCycle]) -> dict[str, Any]:
    """Check that every saved video pair has exact per-camera track metadata.

    V20 archive replay intentionally reuses the tracks persisted beside each
    recorder frame instead of rerunning detector/SFSORT. A ``matched=false``
    row means those tracks were not captured for that exact saved frame. Even a
    visually dense MP4 can therefore be unusable as saved-track replay evidence.
    Fail closed rather than turning recorder metadata holes into candidate
    misses or synthetic track retirements.
    """

    if not cycles:
        raise RuntimeError("replay window contains no saved cycles")
    slots: dict[str, dict[str, Any]] = {}
    for slot in ("A", "B"):
        missing: list[dict[str, Any]] = []
        rows_with_tracks = 0
        observations = 0
        for cycle in cycles:
            payload = ((cycle.row.get("tracks") or {}).get(slot) or {})
            if not bool(payload.get("matched")):
                if len(missing) < 12:
                    missing.append(
                        {
                            "session_id": cycle.session_id,
                            "sample_index": int(cycle.sample_index),
                            "wall_time": cycle.wall_time.isoformat(),
                        }
                    )
                continue
            tracks = list(payload.get("tracks") or [])
            if tracks:
                rows_with_tracks += 1
                observations += len(tracks)
        matched_cycles = len(cycles) - sum(
            1
            for cycle in cycles
            if not bool((((cycle.row.get("tracks") or {}).get(slot) or {}).get("matched")))
        )
        slots[slot] = {
            "saved_cycles": len(cycles),
            "exact_track_metadata_cycles": matched_cycles,
            "exact_track_metadata_fraction": matched_cycles / len(cycles),
            "cycles_with_tracks": rows_with_tracks,
            "track_observations": observations,
            "missing_exact_metadata_cycles": len(cycles) - matched_cycles,
            "first_missing_exact_metadata": missing,
        }
    eligible = all(row["missing_exact_metadata_cycles"] == 0 for row in slots.values())
    return {
        "eligible": eligible,
        "requirement": (
            "tracks.<slot>.matched must be true for both cameras on every saved pair in an exhaustive "
            "window; empty exact track lists are valid, unmatched metadata is not"
        ),
        "saved_cycles": len(cycles),
        "slots": slots,
    }


def _build_units(truth: Mapping[str, Any], sessions: Mapping[str, Session]) -> list[ReplayUnit]:
    units: list[ReplayUnit] = []
    for window in truth.get("windows") or []:
        if not bool(window.get("exhaustive")):
            raise RuntimeError(f"review window is not exhaustive: {window.get('window_id')}")
        group_id = str(window["event_group_id"])
        if not any(session.group_id == group_id for session in sessions.values()):
            raise RuntimeError(f"review window group is absent from media root: {group_id}")
        crossings = tuple(str(item["truth_id"]) for item in (window.get("crossings") or []))
        units.append(
            ReplayUnit(
                unit_id=str(window["window_id"]),
                group_id=group_id,
                window_start=_parse_time(str(window["window_start_utc"])),
                window_end=_parse_time(str(window["window_end_utc"])),
                positive_truth_ids=crossings,
                negative_session_ids=(),
            )
        )
    if not units:
        raise RuntimeError("archival truth contains no reviewed windows")
    return units


def _score_windows(truth: Mapping[str, Any], reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    truth_windows = {str(item["window_id"]): item for item in (truth.get("windows") or [])}
    matches: list[dict[str, Any]] = []
    false_events: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    by_window: list[dict[str, Any]] = []
    total_truth = 0
    total_events = 0

    for report in reports:
        window_id = str(report["unit"]["unit_id"])
        window = truth_windows[window_id]
        truths = list(window.get("crossings") or [])
        events = list(report.get("confirmed_events") or [])
        total_truth += len(truths)
        total_events += len(events)
        remaining = set(range(len(events)))
        local_matches: list[dict[str, Any]] = []
        local_misses: list[dict[str, Any]] = []

        for crossing in truths:
            truth_interval = crossing["time_window_utc"]
            direction = str(crossing["direction"])
            candidates = [
                index
                for index in remaining
                if str(events[index].get("direction")) == direction
                and _interval_overlap(events[index]["wall_interval_utc"], truth_interval)
            ]
            if not candidates:
                miss = {
                    "window_id": window_id,
                    "truth_id": crossing["truth_id"],
                    "direction": direction,
                    "time_window_utc": truth_interval,
                }
                misses.append(miss)
                local_misses.append(miss)
                continue
            chosen = min(candidates)
            remaining.remove(chosen)
            match = {
                "window_id": window_id,
                "truth_id": crossing["truth_id"],
                "event_index": chosen,
                "direction": direction,
                "event": events[chosen],
            }
            matches.append(match)
            local_matches.append(match)

        local_false: list[dict[str, Any]] = []
        for index in sorted(remaining):
            event = events[index]
            wrong_direction_truth_ids = [
                str(crossing["truth_id"])
                for crossing in truths
                if str(event.get("direction")) != str(crossing["direction"])
                and _interval_overlap(event["wall_interval_utc"], crossing["time_window_utc"])
            ]
            false_event = {
                "window_id": window_id,
                "event_index": index,
                "classification": "wrong_direction" if wrong_direction_truth_ids else "extra_or_invented",
                "overlapping_opposite_truth_ids": wrong_direction_truth_ids,
                "event": event,
            }
            false_events.append(false_event)
            local_false.append(false_event)

        by_window.append(
            {
                "window_id": window_id,
                "truth_crossings": len(truths),
                "candidate_events": len(events),
                "matches": local_matches,
                "misses": local_misses,
                "false_events": local_false,
            }
        )

    true_positive = len(matches)
    false_positive = len(false_events)
    recall = true_positive / total_truth if total_truth else 1.0
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 1.0
    return {
        "truth_crossings": total_truth,
        "candidate_confirmed_events": total_events,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": len(misses),
        "recall": recall,
        "precision": precision,
        "wrong_direction_events": sum(item["classification"] == "wrong_direction" for item in false_events),
        "wrong_person_events": None,
        "wrong_person_review_required": bool(total_events),
        "matches": matches,
        "misses": misses,
        "false_events": false_events,
        "by_window": by_window,
    }


def _event_signature(window_id: str, event_index: int, event: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "window_id": str(window_id),
        "event_index": int(event_index),
        "direction": str(event.get("direction") or ""),
        "wall_interval_utc": [str(value) for value in (event.get("wall_interval_utc") or [])],
        "source_slot": str((event.get("source") or {}).get("slot_id") or ""),
        "source_track_id": int((event.get("source") or {}).get("track_id") or 0),
        "arrival_slot": str((event.get("arrival") or {}).get("slot_id") or ""),
        "arrival_track_id": int((event.get("arrival") or {}).get("track_id") or 0),
    }


def _apply_linkage_review(
    score: dict[str, Any],
    linkage_review: Mapping[str, Any],
    *,
    truth_sha256: str,
    candidate_sha256: str,
    cache_sha256: str,
) -> None:
    bindings = linkage_review.get("bindings") or {}
    if str(bindings.get("truth_sha256") or "") != truth_sha256:
        raise RuntimeError("linkage review truth SHA does not match replay truth")
    if str(bindings.get("candidate_sha256") or "") != candidate_sha256:
        raise RuntimeError("linkage review candidate SHA does not match replay candidate")
    if str(bindings.get("embedding_cache_sha256") or "") != cache_sha256:
        raise RuntimeError("linkage review embedding-cache SHA does not match replay cache")

    expected = {
        (
            str(item["window_id"]),
            int(item["event_index"]),
        ): _event_signature(str(item["window_id"]), int(item["event_index"]), item["event"])
        for item in list(score.get("matches") or []) + list(score.get("false_events") or [])
    }
    reviewed: dict[tuple[str, int], Mapping[str, Any]] = {}
    for item in linkage_review.get("events") or []:
        key = (str(item["window_id"]), int(item["event_index"]))
        if key in reviewed:
            raise RuntimeError(f"duplicate linkage review event: {key}")
        reviewed[key] = item
    if set(reviewed) != set(expected):
        missing = sorted(set(expected) - set(reviewed))
        extra = sorted(set(reviewed) - set(expected))
        raise RuntimeError(f"linkage review event universe mismatch: missing={missing}, extra={extra}")

    wrong_person = 0
    for key, expected_signature in expected.items():
        item = reviewed[key]
        if dict(item.get("event_signature") or {}) != expected_signature:
            raise RuntimeError(f"linkage review event signature mismatch: {key}")
        if not bool(item.get("same_physical_person")):
            wrong_person += 1
    score["wrong_person_events"] = wrong_person
    score["wrong_person_review_required"] = False
    score["linkage_review_complete"] = True


def evaluate(
    *,
    media_root: Path,
    truth_path: Path,
    base_plan_path: Path,
    candidate_path: Path,
    config_path: Path,
    model_path: Path,
    cache_path: Path,
    linkage_review_path: Path | None = None,
    rebuild_cache: bool = False,
    cache_batch_size: int = 64,
) -> dict[str, Any]:
    truth = json.loads(truth_path.read_text(encoding="utf-8-sig"))
    plan = json.loads(base_plan_path.read_text(encoding="utf-8-sig"))
    candidate = json.loads(candidate_path.read_text(encoding="utf-8-sig"))
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if not truth.get("frozen_before_candidate_replay"):
        raise RuntimeError("archival truth artifact is not frozen before candidate replay")
    if not truth.get("candidate_blind"):
        raise RuntimeError("archival truth was not reviewed candidate-blind")
    if not candidate.get("do_not_tune_on_transfer"):
        raise RuntimeError("candidate is not frozen")

    sessions = _load_sessions(media_root)
    units = _build_units(truth, sessions)
    truth_sha256 = _sha256(truth_path)
    candidate_sha256 = _sha256(candidate_path)

    sessions_by_group: dict[str, list[Session]] = defaultdict(list)
    for session in sessions.values():
        sessions_by_group[session.group_id].append(session)
    cycles_by_unit: dict[str, list[SavedCycle]] = {}
    saved_track_fidelity: list[dict[str, Any]] = []
    for unit in units:
        cycles = _window_cycles(
            sessions_by_group[unit.group_id],
            start=unit.window_start,
            end=unit.window_end,
        )
        cycles_by_unit[unit.unit_id] = cycles
        saved_track_fidelity.append(
            {
                "window_id": unit.unit_id,
                **_saved_track_replay_fidelity(cycles),
            }
        )
    invalid_windows = [row["window_id"] for row in saved_track_fidelity if not row["eligible"]]
    if invalid_windows:
        return {
            "schema_version": 1,
            "evaluation_id": "archival_real_v20_development_replay",
            "purpose": "development-only V20 replay on candidate-blind exhaustively reviewed archival windows",
            "acceptance_eligible": False,
            "replay_eligible": False,
            "replay_ineligibility_reason": (
                "saved-track replay requires exact track metadata for every saved A/B pair; "
                f"unmatched recorder metadata exists in windows {invalid_windows}. Rerun detector/SFSORT from "
                "the saved video or select a dense-metadata recording before scoring V20"
            ),
            "truth": {
                "path": str(truth_path),
                "sha256": truth_sha256,
                "windows": len(truth.get("windows") or []),
                "crossings": sum(
                    len(item.get("crossings") or []) for item in (truth.get("windows") or [])
                ),
            },
            "candidate": {
                "path": str(candidate_path),
                "sha256": candidate_sha256,
                "candidate_id": candidate["candidate_id"],
            },
            "saved_track_fidelity": saved_track_fidelity,
            "embedding_cache": None,
            "embedding_cache_build": None,
            "linkage_review": None,
            "units": [],
            "score": None,
            "fidelity_limits": list(plan["fidelity_limits_known_before_scoring"]),
            "legacy_review_clock_windows": [],
        }

    cache_build = None
    if rebuild_cache or not cache_path.is_file():
        cache_build = build_embedding_cache_for_units(
            media_root=media_root,
            units=units,
            model_path=model_path,
            cache_path=cache_path,
            batch_size=cache_batch_size,
        )
    embedding_cache, cache_metadata = _load_embedding_cache(cache_path, model_path=model_path)

    maximum_span_ms = float(plan["replay_scoring"]["maximum_allowed_clock_offset_span_ms"])
    reports: list[dict[str, Any]] = []
    legacy_clock_windows: list[str] = []
    for unit in units:
        group_sessions = sessions_by_group[unit.group_id]
        cycles = cycles_by_unit[unit.unit_id]
        legacy_review_clock = _uses_legacy_review_clock(cycles, maximum_span_ms)
        report = _replay_unit_v8(
            unit,
            group_sessions=group_sessions,
            plan=plan,
            candidate=candidate,
            config=config,
            embedding_cache=embedding_cache,
            enforce_clock_span=not legacy_review_clock,
        )
        if legacy_review_clock:
            _remap_report_to_legacy_review_clock(report, cycles)
            legacy_clock_windows.append(unit.unit_id)
        else:
            report["scoring_clock"] = {
                "kind": "observed_or_constant_wall_clock",
                "acceptance_eligible": False,
            }
        reports.append(report)
    score = _score_windows(truth, reports)
    linkage_review = None
    if linkage_review_path is not None:
        linkage_review = json.loads(linkage_review_path.read_text(encoding="utf-8-sig"))
        _apply_linkage_review(
            score,
            linkage_review,
            truth_sha256=truth_sha256,
            candidate_sha256=candidate_sha256,
            cache_sha256=str(cache_metadata["sha256"]),
        )

    return {
        "schema_version": 1,
        "evaluation_id": "archival_real_v20_development_replay",
        "purpose": "development-only V20 replay on candidate-blind exhaustively reviewed archival windows",
        "acceptance_eligible": False,
        "replay_eligible": True,
        "acceptance_ineligibility_reason": "archive windows were selected using old production weak labels and have one review pass; controlled-real V3 remains the acceptance gate",
        "truth": {
            "path": str(truth_path),
            "sha256": truth_sha256,
            "windows": len(truth.get("windows") or []),
            "crossings": sum(len(item.get("crossings") or []) for item in (truth.get("windows") or [])),
        },
        "candidate": {
            "path": str(candidate_path),
            "sha256": candidate_sha256,
            "candidate_id": candidate["candidate_id"],
        },
        "embedding_cache": cache_metadata,
        "embedding_cache_build": cache_build,
        "linkage_review": (
            None
            if linkage_review_path is None
            else {
                "path": str(linkage_review_path),
                "sha256": _sha256(linkage_review_path),
                "events": len(linkage_review.get("events") or []),
            }
        ),
        "units": reports,
        "score": score,
        "saved_track_fidelity": saved_track_fidelity,
        "fidelity_limits": list(plan["fidelity_limits_known_before_scoring"])
        + (
            [
                "Some legacy archive windows lack timing.jsonl. For those development-only windows V20 still runs on original captured_at_ns timing, while scoring maps emitted endpoints onto the saved-video frame clock used for manual truth. These windows are not acceptance evidence."
            ]
            if legacy_clock_windows
            else []
        ),
        "legacy_review_clock_windows": legacy_clock_windows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument(
        "--base-plan",
        type=Path,
        default=Path("pipeline/validation/experiments/passage_research/frozen/installed_camera_replay_plan_v1.json"),
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        default=Path("pipeline/validation/experiments/passage_research/frozen/candidate_first_fragment_proxy_v20.json"),
    )
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("output/soma_personvit/personvit_vits16_ain_unified_aug_n.onnx"),
    )
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--linkage-review", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--cache-batch-size", type=int, default=64)
    args = parser.parse_args()
    report = evaluate(
        media_root=args.media_root,
        truth_path=args.truth,
        base_plan_path=args.base_plan,
        candidate_path=args.candidate,
        config_path=args.config,
        model_path=args.model,
        cache_path=args.cache,
        linkage_review_path=args.linkage_review,
        rebuild_cache=args.rebuild_cache,
        cache_batch_size=args.cache_batch_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"score": report["score"], "cache": report["embedding_cache"]}, indent=2))


if __name__ == "__main__":
    main()
