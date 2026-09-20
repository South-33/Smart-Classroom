"""Aggregate a bounded, explicit installed-camera Passage development suite.

Any deliberately reviewed real session may be used to break the active model,
including material that originated in a historical pilot. Historical source files
remain untouched; the explicit development manifest owns how they are used here.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .installed_evaluation import evaluate_installed_traces


_REPO_ROOT = Path(__file__).resolve().parents[5]
_ALLOWED_SPLITS = {"development", "heldout", "diagnostic"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else (_REPO_ROOT / value)


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator <= 0 else round(numerator / denominator, 6)


def _summary_from_counts(*, tp: int, fp: int, fn: int, tn: int) -> dict[str, Any]:
    total = tp + fp + fn + tn
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = None
    if precision is not None and recall is not None and precision + recall > 0:
        f1 = round(2.0 * precision * recall / (precision + recall), 6)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "labelled_windows": total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": _safe_ratio(tp + tn, total),
    }


def _validate_session(row: Mapping[str, Any], *, manifest_path: Path) -> tuple[str, str, Path, Path]:
    session_id = str(row.get("session_id") or "").strip()
    split = str(row.get("split") or "").strip().lower()
    if not session_id:
        raise ValueError(f"benchmark session missing session_id in {manifest_path}")
    if split not in _ALLOWED_SPLITS:
        raise ValueError(f"benchmark session {session_id} has unsupported split {split!r}")
    trace_dir = _resolve(str(row.get("trace_dir") or ""))
    ground_truth = _resolve(str(row.get("ground_truth") or ""))
    if not trace_dir.is_dir():
        raise FileNotFoundError(f"benchmark trace directory is missing for {session_id}: {trace_dir}")
    if not ground_truth.is_file():
        raise FileNotFoundError(f"benchmark ground truth is missing for {session_id}: {ground_truth}")
    return session_id, split, trace_dir, ground_truth


def benchmark_installed_suite(
    *,
    manifest_path: Path,
    model_path: Path,
    max_sessions: int = 16,
) -> dict[str, Any]:
    """Score one explicit real-camera suite and preserve complete failure references."""
    if max_sessions <= 0 or max_sessions > 64:
        raise ValueError("max_sessions must be between 1 and 64")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, Mapping):
        raise ValueError("installed benchmark manifest must be a JSON object")
    raw_sessions = manifest.get("sessions") or []
    if not isinstance(raw_sessions, list) or not raw_sessions:
        raise ValueError("installed benchmark manifest requires sessions")
    if len(raw_sessions) > max_sessions:
        raise RuntimeError(
            f"installed benchmark manifest has {len(raw_sessions)} sessions, above bounded limit {max_sessions}"
        )
    if not model_path.is_file():
        raise FileNotFoundError(f"benchmark model is missing: {model_path}")

    totals = defaultdict(int)
    split_counts: dict[str, defaultdict[str, int]] = defaultdict(lambda: defaultdict(int))
    boundary_counts: dict[str, defaultdict[str, int]] = defaultdict(lambda: defaultdict(int))
    role_counts: dict[str, defaultdict[str, int]] = defaultdict(lambda: defaultdict(int))
    sessions: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    valid_event_sessions: list[dict[str, Any]] = []
    legacy_alignment_event_sessions: list[dict[str, Any]] = []

    for raw in raw_sessions:
        if not isinstance(raw, Mapping):
            raise ValueError("installed benchmark session rows must be objects")
        session_id, split, trace_dir, ground_truth = _validate_session(raw, manifest_path=manifest_path)
        report = evaluate_installed_traces(
            trace_dir=trace_dir,
            ground_truth_path=ground_truth,
            model_path=model_path,
        )
        metrics = dict(report.get("metrics") or {})
        session_counts = {
            key: int(metrics.get(key) or 0)
            for key in ("tp", "fp", "fn", "tn")
        }
        for key, value in session_counts.items():
            totals[key] += value
            split_counts[split][key] += value
        labelled = int(metrics.get("labelled_windows") or 0)
        sessions.append({
            "session_id": session_id,
            "split": split,
            "trace_dir": str(trace_dir),
            "ground_truth": str(ground_truth),
            "ground_truth_sha256": _sha256(ground_truth),
            "source_tags": list(raw.get("source_tags") or []),
            "metrics": _summary_from_counts(**session_counts),
            "truth_coverage": report.get("truth_coverage"),
            "cross_camera_timing_usable": bool((report.get("timing") or {}).get("cross_camera_timing_usable")),
        })
        if labelled != sum(session_counts.values()):
            raise RuntimeError(f"benchmark metric accounting mismatch for {session_id}")

        for window in report.get("windows") or []:
            if not isinstance(window, Mapping) or window.get("truth_label") not in (0, 1):
                continue
            truth_label = int(window["truth_label"])
            prediction = int(window.get("prediction") or 0)
            bucket = "tp" if truth_label == 1 and prediction == 1 else (
                "fn" if truth_label == 1 else ("fp" if prediction == 1 else "tn")
            )
            boundary_counts[str(window.get("boundary") or "unknown")][bucket] += 1
            role_counts[str(window.get("camera_role") or "unknown")][bucket] += 1
            if truth_label != prediction:
                failures.append({
                    "session_id": session_id,
                    "split": split,
                    "kind": bucket,
                    "evidence_id": window.get("evidence_id"),
                    "camera_role": window.get("camera_role"),
                    "boundary": window.get("boundary"),
                    "decision_timestamp_ms": window.get("decision_timestamp_ms"),
                    "evidence_timestamp_ms": window.get("evidence_timestamp_ms"),
                    "crossing_probability": window.get("crossing_probability"),
                    "feature_summary": window.get("feature_summary"),
                    "truth_positive_matches": window.get("truth_positive_matches") or [],
                    "truth_negative_matches": window.get("truth_negative_matches") or [],
                })

        event_metrics = report.get("settled_event_metrics")
        if isinstance(event_metrics, Mapping):
            valid_event_sessions.append({"session_id": session_id, "split": split, "metrics": dict(event_metrics)})
        legacy_diagnostic = report.get("legacy_alignment_event_diagnostic")
        if isinstance(legacy_diagnostic, Mapping):
            diagnostic_metrics = legacy_diagnostic.get("metrics")
            if isinstance(diagnostic_metrics, Mapping):
                legacy_alignment_event_sessions.append({
                    "session_id": session_id,
                    "split": split,
                    "evidence_scope": legacy_diagnostic.get("evidence_scope"),
                    "alignment": legacy_diagnostic.get("alignment"),
                    "metrics": dict(diagnostic_metrics),
                })

    failures.sort(key=lambda row: (str(row["split"]), str(row["session_id"]), float(row.get("decision_timestamp_ms") or 0.0)))
    return {
        "schema_version": 1,
        "purpose": "bounded installed-camera Passage development benchmark",
        "evidence_scope": "explicit reviewed-real development/heldout/diagnostic suite",
        "manifest": {"path": str(manifest_path), "sha256": _sha256(manifest_path)},
        "model": {"path": str(model_path), "sha256": _sha256(model_path)},
        "session_count": len(sessions),
        "overall": _summary_from_counts(**{key: int(totals[key]) for key in ("tp", "fp", "fn", "tn")}),
        "by_split": {
            split: _summary_from_counts(**{key: int(counts[key]) for key in ("tp", "fp", "fn", "tn")})
            for split, counts in sorted(split_counts.items())
        },
        "by_boundary": {
            boundary: _summary_from_counts(**{key: int(counts[key]) for key in ("tp", "fp", "fn", "tn")})
            for boundary, counts in sorted(boundary_counts.items())
        },
        "by_camera_role": {
            role: _summary_from_counts(**{key: int(counts[key]) for key in ("tp", "fp", "fn", "tn")})
            for role, counts in sorted(role_counts.items())
        },
        "sessions": sessions,
        "failures": failures,
        "settled_event_sessions": valid_event_sessions,
        "legacy_alignment_event_sessions": legacy_alignment_event_sessions,
        "event_aggregation_note": (
            "Event metrics are kept per-session because legacy recordings do not all share a validated A/B clock."
        ),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dev.ps1 validate passage benchmark-installed",
        description="Score one explicit bounded development/heldout real-camera Passage suite.",
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--max-sessions", type=int, default=16)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    result = benchmark_installed_suite(
        manifest_path=args.manifest,
        model_path=args.model,
        max_sessions=args.max_sessions,
    )
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
        print(json.dumps({
            "report": str(args.report.resolve()),
            "session_count": result["session_count"],
            "labelled_windows": result["overall"],
            "failure_count": len(result["failures"]),
            "next": "Read per-session event metrics and exact failures in the report; legacy timing diagnostics are separate.",
        }, indent=2))
    else:
        print(rendered)


if __name__ == "__main__":
    main()
