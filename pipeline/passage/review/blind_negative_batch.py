"""Prepare and verify negative-only blind review batches, without reading predictions.

The coordinator chooses sessions from a frozen cohort and judges review eligibility.
Positive or uncertain reviews need explicit human/agent decisions, not this shortcut.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path

from pipeline.passage.training.source_binding import sha256_file


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inspect_negative(base: Path, session: str, geometry: dict, *, require_cached: bool = False,
                     end_frame: int | None = None) -> tuple[dict, dict]:
    """Return the exact bounded negative decision and its receipt-ready evidence."""
    require(geometry["session"] == session and geometry["visual_geometry_at_three_samples"] == "classroom_view_present",
            "session not geometry-qualified")
    require(Path(session).name == session and session not in {".", ".."}, "invalid session ID")
    folder = base / f"adjudicate-{session}"
    safe = base / f"safe-inspect-{session}.json"
    raw = folder / "raw.json"
    item, review = read(safe), read(raw)
    require(item["session_id"] == session and item["independent_audit_eligible"] is True and len(item["clips"]) == 1,
            "review inspection not qualified")
    clip = item["clips"][0]
    require(item["reviewed_media"] == [clip["media"]], "review media membership mismatch")
    require(sha256_file(folder / "review.mp4") == clip["sha256"], "review media digest mismatch")
    # Before saving, check the actual cached input too. Save retires this file.
    source = Path(clip["video"])
    require(not require_cached or source.is_file(), "cached review media missing before save")
    if source.exists():
        require(sha256_file(source) == clip["sha256"], "cached media digest mismatch")
    v = review["structured_output"]
    require(review["status"] == "SUCCESS" and v["reviewed_all"] is True and v["view_quality"] == "usable",
            "independent review incomplete or unusable")
    require(v["crossings"] == [] and v["unclear"] == [], "crossings or uncertainty require explicit review decisions")
    start, end = v["first_frame_observed"], v["last_frame_observed"]
    bounds = clip["bounds"]
    require(type(start) is int and type(end) is int and bounds["start_frame"] <= start < end <= bounds["end_frame"],
            "invalid inspected frame bounds")
    require(bounds["start_frame"] == 0 and bounds["end_frame"] + 1 == geometry["frames"]["a"] == geometry["frames"]["b"],
            "clip does not cover frozen source frame extent")
    cadence = item["source_cadence"]
    elapsed = cadence["elapsed_seconds"]
    require(cadence["verified"] is True and math.isfinite(elapsed) and elapsed > 0 and
            elapsed == geometry["source_seconds"], "source elapsed clock differs from frozen geometry")
    cameras = cadence["cameras"]
    require(set(cameras) == {"A", "B"} and all(
        c["verified"] is True and c["distinct_source_frames"] == geometry["frames"][k.lower()]
        and math.isfinite(c["max_source_gap_ms"]) and 0 <= c["max_source_gap_ms"] <= elapsed * 1000
        for k, c in cameras.items()), "inconsistent source clock or frame extent")
    inspected_end = end
    if end_frame is not None:
        require(type(end_frame) is int and start < end_frame < end, "tail exclusion must shorten inspected interval")
        end = end_frame
    decision = dict(session_id=session, media=clip["media"], reviewed_media=[clip["media"]],
                    decisions=[dict(truth="no_crossing", start_frame=start, end_frame=end)])
    evidence = dict(session=session, review_sha256=sha256_file(raw), safe_inspection_sha256=sha256_file(safe),
                    review_media_sha256=clip["sha256"], source_timing_sha256=geometry["source_timing_sha256"],
                    source_frames=geometry["frames"]["a"], source_elapsed_seconds=geometry["source_seconds"],
                    inspected_source_frame_bounds=[start, end], truth_crossings=0,
                    nontraversal_review_intervals=len(v["hard_negatives"]),
                    minimum_measured_source_fps=item["minimum_measured_source_fps"])
    require(math.isfinite(evidence["minimum_measured_source_fps"]) and evidence["minimum_measured_source_fps"] >= 10,
            "source cadence below audit floor")
    if end_frame is not None:
        evidence.update(independent_inspected_source_frame_bounds=[start, inspected_end],
                        deferred_tail_source_frame_bounds=[end + 1, inspected_end])
    return decision, evidence


def saved_evidence(row: dict, decision: dict, evidence: dict) -> dict:
    """Verify exact saved bounds, provenance and LF JSON; hash observation bytes only."""
    require(row["session_id"] == decision["session_id"] and row["split"] == "heldout" and row["aggregate_metrics"] is True,
            "saved heldout row not qualified")
    label = Path(row["ground_truth"])
    require(b"\r\n" not in label.read_bytes(), "saved truth must use canonical LF bytes")
    t = read(label)
    require(t["session_id"] == row["session_id"] and t["events"] == [] and len(t["hard_negative_intervals"]) == 1,
            "saved truth differs from negative-only review")
    require(t["review"]["candidate_output_opened_before_truth"] is False and
            t["review"]["selection_integrity"] == "candidate_blind_navigation", "saved truth provenance mismatch")
    n = t["hard_negative_intervals"][0]
    timing = n["details"]["review_timing"]
    require(timing["input_clock"] == "source_frames" and timing["media"] == decision["media"] and
            [timing["source_start_frame"], timing["source_end_frame"]] == evidence["inspected_source_frame_bounds"],
            "saved truth frame bounds or media differ")
    seconds = n["end_seconds"] - n["start_seconds"]
    span = (datetime.fromisoformat(timing["recorded_end_at"]) - datetime.fromisoformat(timing["recorded_start_at"])).total_seconds()
    require(math.isfinite(seconds) and seconds > 0 and span > 0, "invalid saved interval duration")
    observation = Path(row["trace_dir"])
    files = {f.name: sha256_file(f) for f in sorted(observation.iterdir()) if f.is_file()}
    require({"camera_A.samples.jsonl.gz", "camera_B.samples.jsonl.gz"} <= files.keys(), "missing paired observation files")
    return {**evidence, "truth_path": label.as_posix(), "truth_sha256": sha256_file(label),
            "labeled_media_seconds": round(seconds, 6), "recorded_timestamp_span_seconds": span,
            "observation_sha256": files}


def batch(base: Path, geometry_path: Path, diagnostic: Path, sessions: list[str],
          *, manifest: Path | None = None, decisions: Path | None = None, diagnostic_sha256: str | None = None,
          end_frames: dict[str, int] | None = None) -> dict:
    require(bool(sessions) and len(set(sessions)) == len(sessions), "missing or duplicate session IDs")
    end_frames = end_frames or {}
    require(set(end_frames) <= set(sessions), "tail exclusion for unselected session")
    diagnostic_digest = sha256_file(diagnostic)
    require(not set(sessions) & {r["session_id"] for r in read(diagnostic)["sessions"]}, "diagnostic overlap")
    geometry = {r["session"]: r for r in read(geometry_path)["sessions"]}
    checked = [inspect_negative(base, sid, geometry[sid], require_cached=manifest is None,
                                end_frame=end_frames.get(sid)) for sid in sessions]
    payload = {"sessions": [d for d, _ in checked]}
    if manifest is None:
        return payload
    require(decisions is not None and read(decisions) == payload, "save decisions differ from independent review")
    require(diagnostic_sha256 == diagnostic_digest, "diagnostic manifest changed since preparation")
    require(b"\r\n" not in manifest.read_bytes(), "heldout manifest must use canonical LF bytes")
    rows = read(manifest)["sessions"]
    require(len(rows) == len(sessions) and {r["session_id"] for r in rows} == set(sessions), "heldout membership mismatch")
    indexed = {r["session_id"]: r for r in rows}
    results = [saved_evidence(indexed[d["session_id"]], d, e) for d, e in checked]
    return dict(geometry_receipt_sha256=sha256_file(geometry_path), manifest_path=manifest.as_posix(),
                manifest_sha256=sha256_file(manifest), diagnostic_manifest_sha256=diagnostic_digest,
                save_decisions_sha256=sha256_file(decisions), sessions=results,
                totals=dict(sessions=len(results), truth_crossings=0,
                            labeled_media_seconds=round(sum(r["labeled_media_seconds"] for r in results), 6)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-root", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--session", action="append", required=True)
    parser.add_argument("--end-frame", action="append", nargs=2, metavar=("SESSION", "FRAME"), default=[],
                        help="explicit coordinator-approved earlier negative endpoint; retain inspected and deferred bounds")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--diagnostic-sha256")
    args = parser.parse_args()
    if (args.manifest is None) != (args.decisions is None) or (args.manifest is None) != (args.diagnostic_sha256 is None):
        parser.error("post-save verification requires --manifest, --decisions and --diagnostic-sha256 together")
    end_frames = {sid: int(frame) for sid, frame in args.end_frame}
    if len(end_frames) != len(args.end_frame):
        parser.error("duplicate --end-frame session")
    print(json.dumps(batch(args.review_root, args.geometry, args.diagnostic, args.session,
                           manifest=args.manifest, decisions=args.decisions,
                           diagnostic_sha256=args.diagnostic_sha256, end_frames=end_frames), indent=2))


if __name__ == "__main__":
    main()
