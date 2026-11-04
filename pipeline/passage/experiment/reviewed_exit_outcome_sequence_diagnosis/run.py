"""Compare reviewed exit observation sequences for P065 matches versus misses.

Reviewed data are diagnosis-only. This helper does not select synthetic parameters,
model weights, thresholds, decoder settings, or acceptance gates. It compares all
reviewed exit truths on the accepted fixed-camera P065 report using the subject
track fragments already stored in reviewed labels.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Sequence

from pipeline.passage.experiment.observation_sequence_fidelity.run import (
    OFFSETS_MS,
    _close_neighbor,
    _event_mid_ms,
    _fragment_track_ids,
    _mapped_real_session,
    _subject_profile,
)
from pipeline.passage.training.source_binding import sha256_file

ROOT = Path(__file__).resolve().parents[4]
REPORT = ROOT / "pipeline/passage/output/tmp/p065-fixed-camera-integrity.json"
MANIFEST = ROOT / "pipeline/passage/review/labels/passage_current_real_benchmark.json"
OBS_HELPER = ROOT / "pipeline/passage/experiment/observation_sequence_fidelity/run.py"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/reviewed-exit-outcome-sequence-diagnosis-20261104.json"
P065 = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"

EXPECTED_P065 = "77dd5dfa8ae9e2f34c614df9c659668f2cfdbee78c5c360da4d03056cb67faf3"
EXPECTED_REPORT = "01372cc8e1dce72fa5e40ad2fbc88b42bcb8c8920b9133544a018cd51ed6a932"
EXPECTED_MANIFEST = "4ee86e65a5a1c698534e9778dc79cb627d8aa95e4b95bf5c90646bfca4691611"


def _median(values: Iterable[float | int | None]) -> float | None:
    rows = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return None if not rows else float(median(rows))


def _metric(profile: Mapping[str, Any], logical_role: str, offset_ms: float, key: str) -> float | None:
    role = profile.get(f"{logical_role}_role")
    if role not in {"inside", "outside"}:
        return None
    for row in profile.get("roles", {}).get(str(role), {}).get("trajectory", ()):
        if abs(float(row["offset_ms"]) - float(offset_ms)) > 1e-9:
            continue
        metrics = row.get("metrics")
        return None if not isinstance(metrics, Mapping) else float(metrics[key])
    return None


def _normalized_source_width(profile: Mapping[str, Any], offset_ms: float) -> float | None:
    baseline = _metric(profile, "source", -1500.0, "bbox_width")
    value = _metric(profile, "source", offset_ms, "bbox_width")
    if baseline is None or value is None or baseline <= 1e-9:
        return None
    return value / baseline


def _gap(profile: Mapping[str, Any]) -> float | None:
    source = profile.get("source_last_relative_ms")
    destination = profile.get("destination_first_relative_ms")
    if source is None or destination is None:
        return None
    return float(destination) - float(source)


def _aggregate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    annotated = [row for row in rows if bool(row["annotated"])]
    both = [
        row for row in annotated
        if int(row["profile"].get("source_track_count") or 0) > 0
        and int(row["profile"].get("destination_track_count") or 0) > 0
    ]
    gaps = [_gap(row["profile"]) for row in both]
    gaps = [float(v) for v in gaps if v is not None]
    trajectory: list[dict[str, Any]] = []
    for offset in OFFSETS_MS:
        item: dict[str, Any] = {"offset_ms": float(offset)}
        for logical_role in ("source", "destination"):
            for metric in (
                "bbox_width",
                "bbox_height",
                "detector_confidence",
                "pose_mean_confidence",
                "pose_visible_fraction",
            ):
                values = [
                    _metric(row["profile"], logical_role, offset, metric)
                    for row in annotated
                ]
                clean = [float(v) for v in values if v is not None]
                item[f"{logical_role}_{metric}_support"] = len(clean)
                item[f"{logical_role}_{metric}_median"] = _median(clean)
        normalized = [
            _normalized_source_width(row["profile"], offset)
            for row in annotated
        ]
        normalized = [float(v) for v in normalized if v is not None]
        item["source_width_over_minus1500_support"] = len(normalized)
        item["source_width_over_minus1500_median"] = _median(normalized)
        trajectory.append(item)
    dense = [row for row in annotated if int(row["profile"]["scene_peak_people"]["either"]) >= 5]
    dense_gaps = [
        _gap(row["profile"]) for row in dense
        if int(row["profile"].get("source_track_count") or 0) > 0
        and int(row["profile"].get("destination_track_count") or 0) > 0
    ]
    dense_gaps = [float(v) for v in dense_gaps if v is not None]
    return {
        "truths": len(rows),
        "annotated": len(annotated),
        "source_track_supported": sum(int(row["profile"].get("source_track_count") or 0) > 0 for row in annotated),
        "destination_track_supported": sum(int(row["profile"].get("destination_track_count") or 0) > 0 for row in annotated),
        "both_track_supported": len(both),
        "handoff_gap_supported": len(gaps),
        "handoff_gap_ms_median": _median(gaps),
        "overlap": sum(value < 0.0 for value in gaps),
        "long_overlap_ge_500ms": sum(value <= -500.0 for value in gaps),
        "scene_peak_people_median": _median(row["profile"]["scene_peak_people"]["either"] for row in annotated),
        "close_neighbor": sum(bool(row["close_neighbor"]) for row in annotated),
        "fragmented": sum(bool(row["fragmented"]) for row in annotated),
        "dense_peak_ge_5": len(dense),
        "dense_destination_track_supported": sum(int(row["profile"].get("destination_track_count") or 0) > 0 for row in dense),
        "dense_long_overlap_ge_500ms": sum(value <= -500.0 for value in dense_gaps),
        "dense_handoff_gap_supported": len(dense_gaps),
        "trajectory": trajectory,
    }


def _difference(matched: Mapping[str, Any], missed: Mapping[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for offset in OFFSETS_MS:
        left = next(row for row in matched["trajectory"] if float(row["offset_ms"]) == float(offset))
        right = next(row for row in missed["trajectory"] if float(row["offset_ms"]) == float(offset))
        local: dict[str, Any] = {"offset_ms": float(offset)}
        for key in (
            "source_width_over_minus1500_median",
            "source_bbox_width_median",
            "source_bbox_height_median",
            "source_detector_confidence_median",
            "source_pose_mean_confidence_median",
            "source_pose_visible_fraction_median",
            "destination_bbox_width_median",
            "destination_detector_confidence_median",
        ):
            a, b = left.get(key), right.get(key)
            local[f"missed_{key}"] = b
            local[f"matched_{key}"] = a
            local[f"missed_minus_matched_{key}"] = None if a is None or b is None else float(b) - float(a)
        output[str(int(offset))] = local
    return output


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if sha256_file(P065) != EXPECTED_P065:
        raise RuntimeError("P065 changed")
    if sha256_file(REPORT) != EXPECTED_REPORT:
        raise RuntimeError("accepted fixed-camera report changed")
    if sha256_file(MANIFEST) != EXPECTED_MANIFEST:
        raise RuntimeError("reviewed manifest changed")

    report = json.loads(REPORT.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    meta_by_session = {str(row["session_id"]): row for row in manifest.get("sessions", ())}
    records: list[dict[str, Any]] = []

    for session_row in report.get("sessions", ()):
        session_id = str(session_row.get("session_id") or "")
        if session_id not in meta_by_session:
            ground_name = Path(str(session_row["ground_truth"])).name
            matches = [
                key for key, value in meta_by_session.items()
                if Path(str(value["ground_truth"])).name == ground_name
            ]
            if len(matches) != 1:
                raise RuntimeError(f"could not resolve reviewed session: {ground_name}")
            session_id = matches[0]
        truth, tape = _mapped_real_session(meta_by_session[session_id])
        events = tuple(truth.get("events") or ())
        matched_ids = {
            str(row["matched_truth_event_id"])
            for row in session_row.get("event_outcomes", ())
            if row.get("outcome") == "tp" and row.get("matched_truth_event_id")
        }
        missed_ids = {str(value) for value in session_row.get("missed_truth_event_ids", ())}
        for event in events:
            if str(event.get("direction")) != "exit":
                continue
            event_id = str(event["event_id"])
            if event_id in matched_ids:
                outcome = "matched"
            elif event_id in missed_ids:
                outcome = "missed"
            else:
                raise RuntimeError(f"reviewed exit has no P065 outcome: {session_id}:{event_id}")
            track_ids = _fragment_track_ids(event)
            profile = _subject_profile(
                observations=tape.observations,
                center_ms=_event_mid_ms(event),
                direction="exit",
                track_ids=track_ids,
            )
            records.append({
                "session_id": session_id,
                "event_id": event_id,
                "outcome": outcome,
                "annotated": any(track_ids.values()),
                "fragment_track_ids": {role: sorted(values) for role, values in track_ids.items()},
                "close_neighbor": _close_neighbor(event, events),
                "fragmented": any(len(values) > 1 for values in track_ids.values()),
                "profile": profile,
            })

    matched_rows = [row for row in records if row["outcome"] == "matched"]
    missed_rows = [row for row in records if row["outcome"] == "missed"]
    matched = _aggregate(matched_rows)
    missed = _aggregate(missed_rows)
    result = {
        "schema_version": 1,
        "kind": "passage_reviewed_exit_outcome_sequence_diagnosis",
        "date": "2026-11-04",
        "decision": "diagnosis_only_no_selection_authority",
        "reviewed_real_used": True,
        "production_action": "none_P065_retained",
        "policy": "All reviewed exits are compared descriptively after P065 outcomes are fixed. Reviewed values do not select or tune synthetic parameters, model weights, epochs, thresholds, decoder settings, settlement, camera calibration, or acceptance gates.",
        "bindings": {
            "p065_sha256": sha256_file(P065),
            "report_sha256": sha256_file(REPORT),
            "manifest_sha256": sha256_file(MANIFEST),
            "observation_sequence_helper_sha256": sha256_file(OBS_HELPER),
            "helper_sha256": sha256_file(Path(__file__)),
        },
        "population": {
            "exit_truths": len(records),
            "matched": len(matched_rows),
            "missed": len(missed_rows),
            "annotated": sum(bool(row["annotated"]) for row in records),
        },
        "matched": matched,
        "missed": missed,
        "trajectory_difference": _difference(matched, missed),
        "records": records,
        "interpretation_limit": "Associations describe accepted reviewed P065 outcomes; they are not causal estimates and are not generator targets. A synthetic follow-up must use independently justified physical ranges and fresh synthetic gates.",
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    result = _run()
    print(json.dumps({
        "population": result["population"],
        "matched": {k: v for k, v in result["matched"].items() if k != "trajectory"},
        "missed": {k: v for k, v in result["missed"].items() if k != "trajectory"},
        "trajectory_difference": result["trajectory_difference"],
        "result": str(RESULT),
    }, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
