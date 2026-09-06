"""Protocol-safe acceptance scoring for the frozen controlled real passage holdout.

The controlled holdout differs from the older Sep-4 development replay in two
important ways:

* every crossing/noncrossing bout is reviewed exhaustively before candidate
  replay, so every unmatched confirmed candidate event is a false event; and
* wrong-person linkage is prediction-specific and must be reviewed after truth
  is frozen.  A run cannot pass until every emitted event has that linkage
  review.

Replay itself is delegated to ``real_recording_v8_replay`` because that module
contains the frozen V20 raw-lineage endpoint behavior and cached PersonViT path.
Production code and root configuration are not changed by this evaluator.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .real_recording_candidate_replay import (
    Session,
    _interval,
    _load_sessions,
    _make_units,
    _overlaps,
    _parse_datetime,
    _sha256,
)
from .real_recording_v8_replay import (
    _load_embedding_cache,
    _replay_unit_v8,
    build_embedding_cache,
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _event_key(unit: Mapping[str, Any], event: Mapping[str, Any]) -> str:
    return f"{unit['unit_id']}::{event['event_id']}"


def _validate_capture_rates(
    *,
    acceptance_plan: Mapping[str, Any],
    truth: Mapping[str, Any],
    sessions: Mapping[str, Session],
) -> dict[str, Any]:
    minimum_fps = float(
        (acceptance_plan.get("capture_precondition") or {}).get("minimum_saved_fps") or 0.0
    )
    if minimum_fps <= 0.0:
        return {"minimum_saved_fps": None, "checked_sessions": []}

    session_ids = {
        str(item["anchor_session_id"])
        for item in truth.get("crossings") or []
        if item.get("anchor_session_id")
    }
    session_ids.update(
        str(item["session_id"])
        for item in truth.get("noncrossing_targets") or []
        if item.get("session_id")
    )
    checked: list[dict[str, Any]] = []
    low_rate: list[dict[str, Any]] = []
    for session_id in sorted(session_ids):
        if session_id not in sessions:
            raise RuntimeError(f"truth references missing recording session: {session_id}")
        fps = float(sessions[session_id].fps)
        row = {"session_id": session_id, "target_fps": fps}
        checked.append(row)
        if fps + 1e-6 < minimum_fps:
            low_rate.append(row)
    if low_rate:
        raise RuntimeError(
            f"controlled holdout contains recording sessions below {minimum_fps:g} FPS: {low_rate}"
        )
    return {"minimum_saved_fps": minimum_fps, "checked_sessions": checked}


def validate_frozen_inputs(
    *,
    acceptance_plan_path: Path,
    replay_plan_path: Path,
    candidate_path: Path,
    truth_path: Path | None = None,
) -> dict[str, Any]:
    """Validate protocol invariants before any candidate scoring is consumed."""

    plan = _read_json(acceptance_plan_path)
    replay_plan = _read_json(replay_plan_path)
    candidate = _read_json(candidate_path)
    plan_sha = _sha256(acceptance_plan_path)
    candidate_sha = _sha256(candidate_path)

    if not plan.get("created_before_capture"):
        raise RuntimeError("acceptance plan is not marked created before capture")
    if not all(bool(value) for value in (plan.get("production_constraints") or {}).values()):
        raise RuntimeError("acceptance plan does not preserve all production constraints")
    planned_candidate = plan.get("candidate") or {}
    if candidate.get("candidate_id") != planned_candidate.get("candidate_id"):
        raise RuntimeError("candidate id does not match controlled acceptance plan")
    if candidate_sha != str(planned_candidate.get("sha256") or ""):
        raise RuntimeError("candidate sha256 does not match controlled acceptance plan")
    if not planned_candidate.get("frozen") or not planned_candidate.get("no_tuning_from_this_capture"):
        raise RuntimeError("controlled acceptance plan does not freeze candidate selection")
    if not candidate.get("do_not_tune_on_transfer"):
        raise RuntimeError("candidate is not marked do-not-tune")
    if candidate.get("production_changes_allowed") is not False:
        raise RuntimeError("candidate must remain research-only for controlled acceptance")

    if "geometry" not in replay_plan or "replay_scoring" not in replay_plan:
        raise RuntimeError("replay support plan is missing frozen geometry/scoring fidelity settings")

    result: dict[str, Any] = {
        "plan_id": plan["plan_id"],
        "acceptance_plan_sha256": plan_sha,
        "candidate_id": candidate["candidate_id"],
        "candidate_sha256": candidate_sha,
        "replay_plan_sha256": _sha256(replay_plan_path),
        "truth_ready": False,
    }
    if truth_path is None:
        return result

    truth = _read_json(truth_path)
    truth_sha = _sha256(truth_path)
    if not truth.get("frozen_before_candidate_replay"):
        raise RuntimeError("truth artifact is not frozen before candidate replay")
    if truth.get("acceptance_plan_id") != plan["plan_id"]:
        raise RuntimeError("truth artifact is bound to a different acceptance plan")
    if truth.get("acceptance_plan_sha256") != plan_sha:
        raise RuntimeError("truth artifact does not match the frozen acceptance-plan bytes")
    if not truth.get("candidate_blind_review"):
        raise RuntimeError("truth artifact is not marked candidate-blind")
    if int(truth.get("review_passes_completed") or 0) < 2:
        raise RuntimeError("controlled truth requires two completed blind review passes")
    if not truth.get("exhaustive_within_scored_units"):
        raise RuntimeError("controlled truth must be exhaustive within every scored replay unit")

    planned_bouts = {int(item["bout"]) for item in plan["script"]}
    completed_bouts = {int(value) for value in truth.get("completed_bouts") or []}
    if completed_bouts != planned_bouts:
        missing = sorted(planned_bouts - completed_bouts)
        extra = sorted(completed_bouts - planned_bouts)
        raise RuntimeError(f"controlled capture bouts incomplete; missing={missing}, extra={extra}")

    crossings = list(truth.get("crossings") or [])
    noncrossings = list(truth.get("noncrossing_targets") or [])
    acceptance = plan["acceptance"]
    if len(crossings) < int(acceptance["minimum_true_crossings"]):
        raise RuntimeError("truth does not meet minimum controlled crossing coverage")
    if len(noncrossings) < int(acceptance["minimum_crowded_noncrossing_bouts"]):
        raise RuntimeError("truth does not meet minimum crowded noncrossing coverage")

    for crossing in crossings:
        if crossing.get("direction") not in {"entry", "exit"}:
            raise RuntimeError(f"invalid crossing direction: {crossing.get('direction')}")
        if not crossing.get("truth_id") or not crossing.get("anchor_session_id"):
            raise RuntimeError("every crossing needs truth_id and anchor_session_id")
        _interval(str(crossing["time_window_local"]))
        if not crossing.get("slice"):
            raise RuntimeError("every controlled crossing needs a slice label")
    for target in noncrossings:
        if not target.get("session_id"):
            raise RuntimeError("every controlled noncrossing target needs session_id")
        if not target.get("slice"):
            raise RuntimeError("every controlled noncrossing target needs a slice label")

    slices = {str(item["slice"]) for item in crossings + noncrossings}
    if acceptance.get("easy_entries_required") and "easy_entry" not in slices:
        raise RuntimeError("controlled truth is missing required easy-entry coverage")
    if acceptance.get("crowded_cases_required") and not any(item.startswith("crowded_") for item in slices):
        raise RuntimeError("controlled truth is missing required crowded coverage")

    result.update(
        {
            "truth_ready": True,
            "truth_sha256": truth_sha,
            "truth_crossings": len(crossings),
            "truth_noncrossing_targets": len(noncrossings),
            "truth_slices": sorted(slices),
        }
    )
    return result


def _match_reports(
    truth: Mapping[str, Any],
    unit_reports: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score an exhaustively reviewed controlled holdout one-to-one."""

    crossings = {str(item["truth_id"]): item for item in truth["crossings"]}
    matched_truth: set[str] = set()
    matched_events: set[tuple[int, int]] = set()
    matches: list[dict[str, Any]] = []

    for unit_index, report in enumerate(unit_reports):
        events = list(report["confirmed_events"])
        for truth_id in report["unit"]["positive_truth_ids"]:
            crossing = crossings[str(truth_id)]
            truth_interval = _interval(str(crossing["time_window_local"]))
            compatible: list[tuple[float, int, Mapping[str, Any]]] = []
            for event_index, event in enumerate(events):
                if (unit_index, event_index) in matched_events:
                    continue
                event_interval = (
                    _parse_datetime(event["wall_interval_utc"][0]),
                    _parse_datetime(event["wall_interval_utc"][1]),
                )
                if not _overlaps(event_interval, truth_interval):
                    continue
                if str(event["direction"]) != str(crossing["direction"]):
                    continue
                truth_mid = (truth_interval[0].timestamp() + truth_interval[1].timestamp()) * 0.5
                event_mid = (event_interval[0].timestamp() + event_interval[1].timestamp()) * 0.5
                compatible.append((abs(event_mid - truth_mid), event_index, event))
            if compatible:
                _, event_index, event = min(compatible, key=lambda item: (item[0], item[1]))
                matched_truth.add(str(truth_id))
                matched_events.add((unit_index, event_index))
                matches.append(
                    {
                        "truth_id": str(truth_id),
                        "slice": crossing["slice"],
                        "event_key": _event_key(report["unit"], event),
                        "event": event,
                    }
                )

    unmatched_events: list[dict[str, Any]] = []
    wrong_direction_events: list[dict[str, Any]] = []
    duplicate_events: list[dict[str, Any]] = []
    for unit_index, report in enumerate(unit_reports):
        for event_index, event in enumerate(report["confirmed_events"]):
            if (unit_index, event_index) in matched_events:
                continue
            event_interval = (
                _parse_datetime(event["wall_interval_utc"][0]),
                _parse_datetime(event["wall_interval_utc"][1]),
            )
            overlapping = [
                crossing
                for truth_id in report["unit"]["positive_truth_ids"]
                for crossing in [crossings[str(truth_id)]]
                if _overlaps(event_interval, _interval(str(crossing["time_window_local"])))
            ]
            payload = {
                "event_key": _event_key(report["unit"], event),
                "event": event,
            }
            if any(str(event["direction"]) != str(item["direction"]) for item in overlapping):
                payload["overlapping_truth_ids"] = [str(item["truth_id"]) for item in overlapping]
                wrong_direction_events.append(payload)
            elif overlapping:
                payload["overlapping_truth_ids"] = [str(item["truth_id"]) for item in overlapping]
                duplicate_events.append(payload)
            unmatched_events.append(payload)

    misses = sorted(set(crossings) - matched_truth)
    true_positive = len(matched_truth)
    false_positive = len(unmatched_events)
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, len(crossings))

    by_slice: dict[str, dict[str, int | float]] = {}
    slice_truth_ids: dict[str, set[str]] = defaultdict(set)
    for truth_id, crossing in crossings.items():
        slice_truth_ids[str(crossing["slice"])].add(truth_id)
    for slice_name, truth_ids in sorted(slice_truth_ids.items()):
        tp = len(truth_ids & matched_truth)
        by_slice[slice_name] = {
            "truth": len(truth_ids),
            "true_positive": tp,
            "false_negative": len(truth_ids) - tp,
            "recall": tp / max(1, len(truth_ids)),
        }

    return {
        "truth_crossings": len(crossings),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": len(misses),
        "precision": precision,
        "recall": recall,
        "matches": matches,
        "misses": misses,
        "unmatched_events": unmatched_events,
        "wrong_direction_events": wrong_direction_events,
        "duplicate_events": duplicate_events,
        "by_slice": by_slice,
    }


def _linkage_review_status(
    *,
    unit_reports: Sequence[Mapping[str, Any]],
    truth_sha256: str,
    candidate_sha256: str,
    linkage_review_path: Path | None,
) -> dict[str, Any]:
    expected_events = {
        _event_key(report["unit"], event)
        for report in unit_reports
        for event in report["confirmed_events"]
    }
    template = {
        "schema_version": 1,
        "truth_sha256": truth_sha256,
        "candidate_sha256": candidate_sha256,
        "review_complete": False,
        "links": [
            {
                "event_key": _event_key(report["unit"], event),
                "direction": event["direction"],
                "wall_interval_utc": event["wall_interval_utc"],
                "source": {
                    "slot_id": event["source"]["slot_id"],
                    "track_id": event["source"]["track_id"],
                },
                "arrival": None
                if event.get("arrival") is None
                else {
                    "slot_id": event["arrival"]["slot_id"],
                    "track_id": event["arrival"]["track_id"],
                },
                "same_physical_person": None,
                "review_note": "",
            }
            for report in unit_reports
            for event in report["confirmed_events"]
        ],
    }
    template["links"].sort(key=lambda item: item["event_key"])
    if linkage_review_path is None:
        return {
            "complete": not expected_events,
            "wrong_person_events": 0 if not expected_events else None,
            "template": template,
        }

    review = _read_json(linkage_review_path)
    if review.get("truth_sha256") != truth_sha256:
        raise RuntimeError("linkage review is bound to a different truth artifact")
    if review.get("candidate_sha256") != candidate_sha256:
        raise RuntimeError("linkage review is bound to a different candidate")
    if not review.get("review_complete"):
        raise RuntimeError("linkage review is not marked complete")
    rows = {str(item["event_key"]): item for item in review.get("links") or []}
    if set(rows) != expected_events:
        raise RuntimeError("linkage review does not cover exactly the emitted candidate events")
    if any(item.get("same_physical_person") not in {True, False} for item in rows.values()):
        raise RuntimeError("every linkage review row needs a boolean same_physical_person")
    wrong = sorted(key for key, item in rows.items() if item["same_physical_person"] is False)
    return {
        "complete": True,
        "wrong_person_events": len(wrong),
        "wrong_person_event_keys": wrong,
        "path": str(linkage_review_path),
        "sha256": _sha256(linkage_review_path),
        "template": template,
    }


def evaluate(
    *,
    media_root: Path,
    acceptance_plan_path: Path,
    replay_plan_path: Path,
    truth_path: Path,
    candidate_path: Path,
    config_path: Path,
    model_path: Path,
    cache_path: Path,
    linkage_review_path: Path | None = None,
    rebuild_cache: bool = False,
    cache_batch_size: int = 64,
) -> dict[str, Any]:
    protocol = validate_frozen_inputs(
        acceptance_plan_path=acceptance_plan_path,
        replay_plan_path=replay_plan_path,
        candidate_path=candidate_path,
        truth_path=truth_path,
    )
    acceptance_plan = _read_json(acceptance_plan_path)
    replay_plan = _read_json(replay_plan_path)
    truth = _read_json(truth_path)
    candidate = _read_json(candidate_path)
    config = _read_json(config_path)

    sessions = _load_sessions(media_root)
    capture_rate = _validate_capture_rates(
        acceptance_plan=acceptance_plan,
        truth=truth,
        sessions=sessions,
    )
    units = _make_units(truth, sessions)
    cache_build = None
    if rebuild_cache or not cache_path.is_file():
        cache_build = build_embedding_cache(
            media_root=media_root,
            truth_path=truth_path,
            model_path=model_path,
            cache_path=cache_path,
            batch_size=cache_batch_size,
        )
    embedding_cache, cache_metadata = _load_embedding_cache(cache_path, model_path=model_path)
    sessions_by_group: dict[str, list[Session]] = defaultdict(list)
    for session in sessions.values():
        sessions_by_group[session.group_id].append(session)
    reports = [
        _replay_unit_v8(
            unit,
            group_sessions=sessions_by_group[unit.group_id],
            plan=replay_plan,
            candidate=candidate,
            config=config,
            embedding_cache=embedding_cache,
        )
        for unit in units
    ]
    score = _match_reports(truth, reports)
    linkage = _linkage_review_status(
        unit_reports=reports,
        truth_sha256=protocol["truth_sha256"],
        candidate_sha256=protocol["candidate_sha256"],
        linkage_review_path=linkage_review_path,
    )

    acceptance = acceptance_plan["acceptance"]
    checks: dict[str, bool | None] = {
        "minimum_true_crossings": score["truth_crossings"] >= int(acceptance["minimum_true_crossings"]),
        "minimum_crowded_noncrossing_bouts": len(truth["noncrossing_targets"])
        >= int(acceptance["minimum_crowded_noncrossing_bouts"]),
        "recall_min": score["recall"] >= float(acceptance["recall_min"]),
        "precision_min": score["precision"] >= float(acceptance["precision_min"]),
        "wrong_direction_events_max": len(score["wrong_direction_events"])
        <= int(acceptance["wrong_direction_events_max"]),
        "wrong_person_events_max": None
        if not linkage["complete"]
        else int(linkage["wrong_person_events"]) <= int(acceptance["wrong_person_events_max"]),
    }
    complete = all(value is not None for value in checks.values())
    passed = all(bool(value) for value in checks.values()) if complete else None

    return {
        "schema_version": 1,
        "evaluation_id": acceptance_plan["plan_id"],
        "purpose": acceptance_plan["purpose"],
        "acceptance_eligible": True,
        "protocol": protocol,
        "candidate": {
            "path": str(candidate_path),
            "sha256": protocol["candidate_sha256"],
            "candidate_id": candidate["candidate_id"],
        },
        "truth": {
            "path": str(truth_path),
            "sha256": protocol["truth_sha256"],
            "crossings": len(truth["crossings"]),
            "noncrossing_targets": len(truth["noncrossing_targets"]),
        },
        "capture_rate": capture_rate,
        "embedding_cache": cache_metadata,
        "embedding_cache_build": cache_build,
        "units": reports,
        "score": score,
        "linkage_review": linkage,
        "acceptance_checks": checks,
        "acceptance_complete": complete,
        "pass": passed,
        "fidelity_limits": list(replay_plan["fidelity_limits_known_before_scoring"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--acceptance-plan",
        type=Path,
        default=Path("output/experiments/passage_research/sep06_controlled_real_acceptance_v2_plan.json"),
    )
    parser.add_argument(
        "--replay-plan",
        type=Path,
        default=Path("output/experiments/passage_research/sep04_real_pilot_v1_plan.json"),
        help="Frozen installed-camera geometry and replay clock-fidelity settings used by V20.",
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        default=Path("output/experiments/passage_research/candidate_first_fragment_proxy_v20_frozen.json"),
    )
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("output/soma_personvit/personvit_vits16_ain_unified_aug_n.onnx"),
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("output/experiments/passage_research/sep06_controlled_real_v20_personvit_cache.npz"),
    )
    parser.add_argument("--linkage-review", type=Path)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--cache-batch-size", type=int, default=64)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()

    if args.preflight:
        report = validate_frozen_inputs(
            acceptance_plan_path=args.acceptance_plan,
            replay_plan_path=args.replay_plan,
            candidate_path=args.candidate,
            truth_path=args.truth,
        )
    else:
        if args.truth is None or args.media_root is None or args.output is None:
            parser.error("scoring requires --truth, --media-root, and --output")
        report = evaluate(
            media_root=args.media_root,
            acceptance_plan_path=args.acceptance_plan,
            replay_plan_path=args.replay_plan,
            truth_path=args.truth,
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

    if args.preflight:
        summary = report
    else:
        summary = {
            key: report.get(key)
            for key in (
                "evaluation_id",
                "protocol",
                "score",
                "acceptance_checks",
                "acceptance_complete",
                "pass",
            )
            if key in report
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
