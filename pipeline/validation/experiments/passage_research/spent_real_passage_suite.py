"""Batch development replay over already-reviewed, already-spent real tracker traces.

This suite is intentionally not a qualification gate.  It makes the cheap
tracker-boundary loop repeatable across several independent real sessions so a
candidate cannot look good only because it was tuned to Session4 or one archive
window.  Synthetic stress remains separate, and untouched prospective evidence
remains reserved for promotion.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .spent_trace_passage_replay import _sha256, replay_spent_trace


@dataclass(frozen=True, slots=True)
class ReviewedSource:
    truth_path: Path
    media_root: Path


@dataclass(frozen=True, slots=True)
class ReviewedCase:
    truth_path: Path
    media_root: Path
    session_id: str
    window_id: str
    trace_path: Path
    manifest_path: Path
    truth: Mapping[str, Any]
    manifest: Mapping[str, Any]


def _read_json(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def parse_source(value: str) -> ReviewedSource:
    try:
        truth, media = value.split("::", maxsplit=1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "reviewed source must be TRUTH_JSON::MEDIA_ROOT"
        ) from exc
    source = ReviewedSource(Path(truth), Path(media))
    if not source.truth_path.is_file():
        raise argparse.ArgumentTypeError(f"truth file does not exist: {source.truth_path}")
    if not source.media_root.is_dir():
        raise argparse.ArgumentTypeError(f"media root does not exist: {source.media_root}")
    return source


def discover_reviewed_cases(source: ReviewedSource) -> list[ReviewedCase]:
    truth = _read_json(source.truth_path)
    windows = truth.get("windows") or ()
    if not isinstance(windows, Sequence):
        raise ValueError(f"truth windows must be a sequence: {source.truth_path}")

    cases: list[ReviewedCase] = []
    seen_sessions: set[str] = set()
    for window in windows:
        if not isinstance(window, Mapping) or not bool(window.get("exhaustive")):
            continue
        session_id = str(window.get("anchor_session_id") or "")
        window_id = str(window.get("window_id") or "")
        if not session_id:
            continue
        if session_id in seen_sessions:
            raise ValueError(
                f"spent suite requires one exhaustive reviewed window per session: {session_id}"
            )
        session_root = source.media_root / session_id
        trace_path = session_root / "samples.jsonl"
        manifest_path = session_root / "manifest.json"
        if not trace_path.is_file() or not manifest_path.is_file():
            continue
        manifest = _read_json(manifest_path)
        if str(manifest.get("session_id") or "") != session_id:
            raise ValueError(f"manifest session mismatch: {manifest_path}")
        seen_sessions.add(session_id)
        cases.append(
            ReviewedCase(
                truth_path=source.truth_path,
                media_root=source.media_root,
                session_id=session_id,
                window_id=window_id,
                trace_path=trace_path,
                manifest_path=manifest_path,
                truth=truth,
                manifest=manifest,
            )
        )
    return cases


def aggregate_case_scores(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    expected = sum(int(row["score"]["expected_events"]) for row in rows)
    matched = sum(int(row["score"]["matched_events"]) for row in rows)
    false_events = sum(len(row["score"]["false_events"]) for row in rows)
    missed = sum(len(row["score"]["missed_events"]) for row in rows)
    suppressed = sum(len(row.get("suppressed_startup_events") or ()) for row in rows)
    precision = matched / max(1, matched + false_events)
    recall = matched / max(1, expected)
    negative_rows = [row for row in rows if int(row["score"]["expected_events"]) == 0]
    negative_clean = sum(not row["score"]["false_events"] for row in negative_rows)
    return {
        "cases": len(rows),
        "truth_events": expected,
        "matched_events": matched,
        "missed_events": missed,
        "false_events": false_events,
        "suppressed_startup_events": suppressed,
        "precision": precision,
        "recall": recall,
        "f1": 2.0 * precision * recall / max(1e-12, precision + recall),
        "negative_cases": len(negative_rows),
        "negative_cases_with_zero_events": negative_clean,
    }


def run_suite(
    *,
    models: Sequence[Path],
    sources: Sequence[ReviewedSource],
    startup_warmup_ms: float = 0.0,
) -> dict[str, Any]:
    if startup_warmup_ms < 0.0:
        raise ValueError("startup_warmup_ms must be non-negative")
    cases = [case for source in sources for case in discover_reviewed_cases(source)]
    if not cases:
        raise ValueError("spent real suite discovered no replayable reviewed cases")

    model_rows: list[dict[str, Any]] = []
    for model_path in models:
        case_rows: list[dict[str, Any]] = []
        for case in cases:
            replay = replay_spent_trace(
                trace_path=case.trace_path,
                model_path=model_path,
                ground_truth=case.truth,
                manifest=case.manifest,
                manifest_path=case.manifest_path,
                startup_warmup_ms=startup_warmup_ms,
            )
            case_rows.append(
                {
                    "window_id": case.window_id,
                    "session_id": case.session_id,
                    "truth_path": str(case.truth_path),
                    "truth_sha256": _sha256(case.truth_path),
                    "trace_path": str(case.trace_path),
                    "trace_sha256": replay["trace"]["sha256"],
                    "trace_feature_contract": replay["trace"]["feature_contract"],
                    "manifest_path": str(case.manifest_path),
                    "manifest_sha256": replay["manifest"]["sha256"],
                    "reviewed_window": replay.get("reviewed_window"),
                    "events": replay["events"],
                    "suppressed_startup_events": replay["suppressed_startup_events"],
                    "score": replay["score"],
                }
            )
        model_rows.append(
            {
                "model_path": str(model_path),
                "model_sha256": _sha256(model_path),
                "model_metadata_sha256": _sha256(Path(f"{model_path}.json")),
                "aggregate": aggregate_case_scores(case_rows),
                "cases": case_rows,
            }
        )

    return {
        "schema_version": 1,
        "mode": "spent_reviewed_real_tracker_boundary_suite",
        "qualification_eligible": False,
        "startup_warmup_ms": startup_warmup_ms,
        "source_groups": [
            {
                "truth_path": str(source.truth_path),
                "truth_sha256": _sha256(source.truth_path),
                "media_root": str(source.media_root),
            }
            for source in sources
        ],
        "case_count": len(cases),
        "cases_with_complete_association_feature_contract": sum(
            bool(row["trace_feature_contract"]["association_feature_contract_complete"])
            for row in model_rows[0]["cases"]
        ),
        "cases_with_complete_feature_v2_tracker_contract": sum(
            bool(row["trace_feature_contract"]["feature_v2_tracker_contract_complete"])
            for row in model_rows[0]["cases"]
        ),
        "models": model_rows,
        "limitations": [
            "All cases are already-spent development evidence.",
            "Saved tracker rows may predate the current production tracker build.",
            "Detector and tracker inference are not rerun by this suite.",
            "Cases whose trace_feature_contract reports incomplete association keys are diagnostic only for feature-v2 because missing SFSORT association inputs replay as absent/zero.",
            "Prospective candidate-blind real evidence is still required for promotion.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, action="append", required=True)
    parser.add_argument(
        "--source",
        type=parse_source,
        action="append",
        required=True,
        help="Reviewed source as TRUTH_JSON::MEDIA_ROOT. May be repeated.",
    )
    parser.add_argument("--startup-warmup-ms", type=float, default=0.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_suite(
        models=args.model,
        sources=args.source,
        startup_warmup_ms=args.startup_warmup_ms,
    )
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
