"""Compare reviewed misses and controls from an already-scored historical replay.

Peak-relative edge inventories do not encode actual edge availability at
settlement. This diagnostic never estimates recoverable counts or tunes a decoder.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from pipeline.passage.training.source_binding import sha256_file

CLOSE_MS = 3000.0
EMPTY_KEYS = ("source_empty", "destination_empty", "source_delayed_empty", "destination_delayed_empty")


def endpoint_scope(row: dict) -> str:
    """Describe recorded peak-window evidence, not runtime eligibility."""
    source = row["source_departures"]
    destination = row["destination_arrivals"]
    if not source and not destination:
        return "neither_recorded"
    if not source:
        return "no_recorded_source"
    if not destination:
        return "no_recorded_destination"
    if min(float(e["timestamp_ms"]) for e in source) > max(float(e["timestamp_ms"]) for e in destination):
        return "recorded_edges_wrong_order"
    return "ordered_edges_recorded_eligibility_unknown"


def midpoint(event: dict) -> float:
    return 500 * (event["start_seconds"] + event["end_seconds"])


def close_to_tp(event: dict, truth: list[dict], tp: set[str]) -> bool:
    return any(other["event_id"] != event["event_id"]
               and other["event_id"] in tp
               and other["direction"] == event["direction"]
               and abs(midpoint(event) - midpoint(other)) <= CLOSE_MS
               for other in truth)


def expired_proposal(decisions: list[dict]) -> bool:
    def key(d):
        return (d["direction"], d["lane"], d["evidence_timestamp_ms"], d["decision_timestamp_ms"])
    deferred = {key(d) for d in decisions if d["status"] == "deferred"}
    expired = {key(d) for d in decisions if d["status"] == "expired"}
    return bool(deferred & expired)


def summarize(rows: list[dict]) -> dict:
    result = {}
    for group in ("close_fn", "nonclose_fn", "close_tp", "nonclose_tp"):
        v = [a for a in rows if a["group"] == group]
        c = dict(Counter(a["direction"] for a in v))
        for key in ("primary_above", "overflow_above", *EMPTY_KEYS):
            c[key] = sum(a[key] for a in v)
        c["either_peak_above"] = sum(a["primary_above"] or a["overflow_above"] for a in v)
        c["either_empty"] = sum(a["source_empty"] or a["destination_empty"] for a in v)
        c["both_roles_nonempty_both_windows"] = sum(not any(a[k] for k in EMPTY_KEYS) for a in v)
        c["n"] = len(v)
        if group.endswith("_fn"):
            c["both_endpoints"] = sum(a["source_endpoints"] > 0 and a["destination_endpoints"] > 0 for a in v)
            c["matching_decision"] = sum(bool(a["matching_decisions"]) for a in v)
            c["competing_decision"] = sum(bool(a["competing_decisions"]) for a in v)
            c["endpoint_scope"] = dict(Counter(a["endpoint_scope"] for a in v))
            c["above_no_matching"] = sum((a["primary_above"] or a["overflow_above"]) and not a["matching_decisions"] for a in v)
            c["expired_proposal"] = sum(expired_proposal(a["matching_decisions"]) for a in v)
        peaks = [a["primary_peak"] for a in v if a["primary_peak"] is not None]
        c["primary_peak_median"] = median(peaks) if peaks else None
        result[group] = c
    return result


def audit(report: Path) -> dict:
    """Use aggregate sessions only; bind truth files to the replay hashes."""
    replay = json.loads(report.read_text(encoding="utf-8-sig"))
    rows = []
    for session in replay["sessions"]:
        if not session.get("aggregate_metrics"):
            continue
        path = Path(session["ground_truth"])
        if sha256_file(path) != session["ground_truth_sha256"]:
            raise ValueError(f"changed truth file: {path}")
        truth = json.loads(path.read_text(encoding="utf-8-sig"))["events"]
        tp = {e["matched_truth_event_id"] for e in session["event_outcomes"] if e["outcome"] == "tp"}
        fn = set(session["missed_truth_event_ids"])
        if tp & fn or tp | fn != {e["event_id"] for e in truth}:
            raise ValueError(f"inconsistent truth outcomes: {path}")
        obs = {e["event_id"]: e for e in session["observation_diagnostics"]["truth_events"]}
        scores = {e["event_id"]: e["peak"] for e in session["score_diagnostics"]["truth_events"]}
        support = {e["event_id"]: e for e in session["support_diagnostics"]["truth_events"]}
        for event in truth:
            eid, direction = event["event_id"], event["direction"]
            source, destination = ("outside", "inside") if direction == "entry" else ("inside", "outside")
            proximity = "close" if close_to_tp(event, truth, tp) else "nonclose"
            group = f"{proximity}_{'fn' if eid in fn else 'tp'}"
            peak = scores[eid]
            overflow = peak.get("overflow_peak") if peak else None
            ev = obs[eid]["evidence_window"]
            delayed = obs[eid]["delayed_score_window"]
            row = {"session": session["session_id"], "event": eid, "group": group,
                   "direction": direction, "truth_sha256": session["ground_truth_sha256"],
                   "primary_above": bool(peak and peak["probability"] >= peak["threshold"]),
                   "overflow_above": bool(overflow and overflow["probability"] >= overflow["threshold"]),
                   "primary_peak": peak["probability"] if peak else None,
                   "source_empty": not ev[source]["samples_with_people"],
                   "destination_empty": not ev[destination]["samples_with_people"],
                   "source_delayed_empty": not delayed[source]["samples_with_people"],
                   "destination_delayed_empty": not delayed[destination]["samples_with_people"],
                   "source_max": ev[source]["max_people"], "destination_max": ev[destination]["max_people"],
                   "source_tracks": len(ev[source]["distinct_local_track_ids"]),
                   "destination_tracks": len(ev[destination]["distinct_local_track_ids"])}
            if eid in fn:
                u = support[eid]
                row.update(endpoint_scope=endpoint_scope(u),
                           source_endpoints=len(u["source_departures"]),
                           destination_endpoints=len(u["destination_arrivals"]),
                           matching_decisions=[{k: d.get(k) for k in ("direction", "status", "lane", "confidence", "evidence_timestamp_ms", "decision_timestamp_ms")} for d in u["matching_decisions"]],
                           competing_decisions=len(u["competing_decisions"]))
            rows.append(row)
    return {"scope": "historical_reviewed_diagnostic_only", "summary": summarize(rows),
            "rows": rows, "source_sha256": sha256_file(report)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.report)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
