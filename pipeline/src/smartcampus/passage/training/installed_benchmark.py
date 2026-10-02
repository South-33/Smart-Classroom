"""Aggregate a bounded, explicit installed-camera Passage development suite.

Any deliberately reviewed real session may be used to break the active model,
including material that originated in a historical pilot. Historical source files
remain untouched; the explicit development manifest owns how they are used here.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .installed_evaluation import (
    evaluate_installed_scene_crossing,
    evaluate_installed_traces,
)
from .installed_replay import _recording_session_media, replay_installed_session
from .source_binding import sha256_file


_REPO_ROOT = Path(__file__).resolve().parents[5]
_ALLOWED_SPLITS = {"development", "heldout", "diagnostic"}
_CURRENT_REAL_MANIFEST = (
    _REPO_ROOT
    / "pipeline/validation/ground_truth/passage_current_real_benchmark.json"
)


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


def _event_summary_from_counts(
    *,
    tp: int,
    fp: int,
    fn: int,
    duplicates: int,
    wrong_direction: int,
    truth_events: int,
    emitted_events: int,
    unlabelled_emitted_events: int,
    ambiguous_emitted_events: int,
) -> dict[str, Any]:
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = None
    if precision is not None and recall is not None and precision + recall > 0:
        f1 = round(2.0 * precision * recall / (precision + recall), 6)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "duplicates": duplicates,
        "wrong_direction": wrong_direction,
        "truth_events": truth_events,
        "emitted_events": emitted_events,
        "unlabelled_emitted_events": unlabelled_emitted_events,
        "ambiguous_emitted_events": ambiguous_emitted_events,
        "precision_on_reviewed_event_coverage": precision,
        "recall": recall,
        "f1": f1,
    }


def _trace_cache_matches(*, report_path: Path, session_id: str, ground_truth: Path) -> bool:
    if not report_path.is_file():
        return False
    try:
        report = json.loads(report_path.read_text(encoding="utf-8-sig"))
        truth = json.loads(ground_truth.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, TypeError):
        return False
    if not isinstance(report, Mapping) or not isinstance(truth, Mapping):
        return False
    if str(report.get("session_id") or "") != session_id:
        return False
    sources = report.get("sources")
    expected_sources = truth.get("source_videos")
    if not isinstance(sources, Mapping) or not isinstance(expected_sources, Mapping):
        return False
    for role in ("inside", "outside"):
        actual = sources.get(role) if isinstance(sources.get(role), Mapping) else {}
        expected = expected_sources.get(role) if isinstance(expected_sources.get(role), Mapping) else {}
        if str(actual.get("sha256") or "") != str(expected.get("sha256") or ""):
            return False
    return True


def _ensure_trace(
    row: Mapping[str, Any],
    *,
    session_id: str,
    ground_truth: Path,
    trace_dir: Path,
) -> None:
    """Reuse only source-bound replay caches; regenerate stale caches when possible."""
    report_path = trace_dir / "report.json"
    if _trace_cache_matches(
        report_path=report_path,
        session_id=session_id,
        ground_truth=ground_truth,
    ):
        return
    source_dir_value = str(row.get("source_dir") or "").strip()
    if not source_dir_value:
        if trace_dir.is_dir():
            return
        raise FileNotFoundError(
            f"benchmark trace is missing for {session_id} and the manifest has no source_dir: {trace_dir}"
        )
    source_dir = _resolve(source_dir_value)
    if not source_dir.is_dir():
        raise FileNotFoundError(
            f"benchmark source recording is missing for {session_id}: {source_dir}"
        )
    inside_video, outside_video, resolved_session_id = _recording_session_media(source_dir)
    if resolved_session_id != session_id:
        raise ValueError(
            f"benchmark source session mismatch for {session_id}: {resolved_session_id!r}"
        )
    replay_installed_session(
        config_path=_REPO_ROOT / "config.json",
        inside_video=inside_video,
        outside_video=outside_video,
        ground_truth_path=ground_truth,
        output_dir=trace_dir,
    )


def _validate_session(
    row: Mapping[str, Any], *, manifest_path: Path, materialize_trace: bool = False
) -> tuple[str, str, Path, Path]:
    session_id = str(row.get("session_id") or "").strip()
    split = str(row.get("split") or "").strip().lower()
    if not session_id:
        raise ValueError(f"benchmark session missing session_id in {manifest_path}")
    if split not in _ALLOWED_SPLITS:
        raise ValueError(f"benchmark session {session_id} has unsupported split {split!r}")
    trace_dir = _resolve(str(row.get("trace_dir") or ""))
    ground_truth = _resolve(str(row.get("ground_truth") or ""))
    if not ground_truth.is_file():
        raise FileNotFoundError(f"benchmark ground truth is missing for {session_id}: {ground_truth}")
    if materialize_trace:
        _ensure_trace(
            row,
            session_id=session_id,
            ground_truth=ground_truth,
            trace_dir=trace_dir,
        )
    if not trace_dir.is_dir():
        raise FileNotFoundError(f"benchmark trace directory is missing for {session_id}: {trace_dir}")
    return session_id, split, trace_dir, ground_truth


def _aggregate_session_metrics(row: Mapping[str, Any], *, session_id: str) -> bool:
    value = row.get("aggregate_metrics", True)
    if not isinstance(value, bool):
        raise ValueError(
            f"benchmark session {session_id} aggregate_metrics must be a boolean"
        )
    return value


def benchmark_installed_suite(
    *,
    manifest_path: Path,
    model_path: Path,
    max_sessions: int = 16,
) -> dict[str, Any]:
    """Score one explicit real-camera suite and preserve complete failure references."""
    if max_sessions <= 0 or max_sessions > 4096:
        raise ValueError("max_sessions must be between 1 and 4096")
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
        session_id, split, trace_dir, ground_truth = _validate_session(raw, manifest_path=manifest_path, materialize_trace=True)
        aggregate_metrics = _aggregate_session_metrics(raw, session_id=session_id)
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
        if aggregate_metrics:
            for key, value in session_counts.items():
                totals[key] += value
                split_counts[split][key] += value
        labelled = int(metrics.get("labelled_windows") or 0)
        sessions.append({
            "session_id": session_id,
            "split": split,
            "trace_dir": str(trace_dir),
            "ground_truth": str(ground_truth),
            "ground_truth_sha256": sha256_file(ground_truth),
            "source_tags": list(raw.get("source_tags") or []),
            "aggregate_metrics": aggregate_metrics,
            "aggregation_note": raw.get("aggregation_note"),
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
        "evaluation_mode": "lifecycle",
        "evidence_scope": "explicit reviewed-real development/heldout/diagnostic suite",
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        "model": {"path": str(model_path), "sha256": sha256_file(model_path)},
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


def benchmark_installed_scene_crossing_suite(
    *,
    manifest_path: Path,
    model_path: Path,
    max_sessions: int = 16,
    fixed_feature_hz: float | None = None,
) -> dict[str, Any]:
    """Score one explicit real-camera suite with the complete joint-scene runtime."""
    if max_sessions <= 0 or max_sessions > 4096:
        raise ValueError("max_sessions must be between 1 and 4096")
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

    count_keys = (
        "tp",
        "fp",
        "fn",
        "duplicates",
        "wrong_direction",
        "truth_events",
        "emitted_events",
        "unlabelled_emitted_events",
        "ambiguous_emitted_events",
    )
    totals = defaultdict(int)
    split_counts: dict[str, defaultdict[str, int]] = defaultdict(lambda: defaultdict(int))
    sessions: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for raw in raw_sessions:
        if not isinstance(raw, Mapping):
            raise ValueError("installed benchmark session rows must be objects")
        session_id, split, trace_dir, ground_truth = _validate_session(
            raw,
            manifest_path=manifest_path,
            materialize_trace=True,
        )
        aggregate_metrics = _aggregate_session_metrics(raw, session_id=session_id)
        report = evaluate_installed_scene_crossing(
            trace_dir=trace_dir,
            ground_truth_path=ground_truth,
            model_path=model_path,
            fixed_feature_hz=fixed_feature_hz,
        )
        metrics = dict(report.get("metrics") or {})
        counts = {key: int(metrics.get(key) or 0) for key in count_keys}
        if aggregate_metrics:
            for key, value in counts.items():
                totals[key] += value
                split_counts[split][key] += value

        sessions.append({
            "session_id": session_id,
            "split": split,
            "trace_dir": str(trace_dir),
            "ground_truth": str(ground_truth),
            "ground_truth_sha256": sha256_file(ground_truth),
            "source_tags": list(raw.get("source_tags") or []),
            "aggregate_metrics": aggregate_metrics,
            "aggregation_note": raw.get("aggregation_note"),
            "evidence_scope": report.get("evidence_scope"),
            "cross_camera_timing_usable": bool(
                (report.get("timing") or {}).get("cross_camera_timing_usable")
            ),
            "metrics": _event_summary_from_counts(**counts),
            "observation_diagnostics": report.get("observation_diagnostics"),
            "score_diagnostics": report.get("score_diagnostics"),
            "missed_truth_event_ids": list(metrics.get("missed_truth_event_ids") or []),
        })

        for event in metrics.get("events") or []:
            if not isinstance(event, Mapping):
                continue
            outcome = str(event.get("outcome") or "")
            if outcome not in {"fp", "duplicate", "wrong_direction"}:
                continue
            failures.append({
                "session_id": session_id,
                "split": split,
                "kind": outcome,
                "direction": event.get("direction"),
                "emitted_at_ms": event.get("emitted_at_ms"),
                "evidence_ids": list(event.get("evidence_ids") or []),
                "evidence_timestamps_ms": list(event.get("evidence_timestamps_ms") or []),
                "status": event.get("status"),
                "positive_matches": list(event.get("positive_matches") or []),
                "wrong_direction_matches": list(event.get("wrong_direction_matches") or []),
                "negative_matches": list(event.get("negative_matches") or []),
            })
        for event_id in metrics.get("missed_truth_event_ids") or []:
            failures.append({
                "session_id": session_id,
                "split": split,
                "kind": "fn",
                "truth_event_id": str(event_id),
            })

    failures.sort(
        key=lambda row: (
            str(row["split"]),
            str(row["session_id"]),
            str(row["kind"]),
            float(row.get("emitted_at_ms") or 0.0),
            str(row.get("truth_event_id") or ""),
        )
    )
    return {
        "schema_version": 2,
        "purpose": "bounded installed-camera Passage development benchmark",
        "evaluation_mode": "scene_crossing",
        "evidence_scope": "explicit reviewed-real development/heldout/diagnostic suite",
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        "model": {"path": str(model_path), "sha256": sha256_file(model_path)},
        "fixed_feature_hz": fixed_feature_hz,
        "session_count": len(sessions),
        "aggregate_session_count": sum(
            1 for session in sessions if session["aggregate_metrics"]
        ),
        "overall": _event_summary_from_counts(
            **{key: int(totals[key]) for key in count_keys}
        ),
        "by_split": {
            split: _event_summary_from_counts(
                **{key: int(counts[key]) for key in count_keys}
            )
            for split, counts in sorted(split_counts.items())
        },
        "sessions": sessions,
        "failures": failures,
        "event_aggregation_note": (
            "Joint-scene event metrics are aggregated only across reviewed event coverage "
            "for manifest sessions with aggregate_metrics=true. Diagnostic-only sessions "
            "remain visible in per-session results and failures. Unlabelled emitted events "
            "remain separate and do not become false positives."
        ),
    }



def audit_installed_suite(
    *,
    manifest_path: Path,
    max_sessions: int = 4096,
) -> dict[str, Any]:
    """Validate benchmark provenance without loading or scoring a model."""
    if max_sessions <= 0 or max_sessions > 4096:
        raise ValueError("max_sessions must be between 1 and 4096")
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

    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    aggregate_events = 0
    aggregate_negative_intervals = 0
    all_events = 0
    all_negative_intervals = 0
    review_kinds: defaultdict[str, int] = defaultdict(int)
    reviewer_counts: defaultdict[str, int] = defaultdict(int)
    quality_tiers: defaultdict[str, int] = defaultdict(int)
    aggregate_quality_issue_count = 0

    for raw in raw_sessions:
        if not isinstance(raw, Mapping):
            raise ValueError("installed benchmark session rows must be objects")
        session_id = str(raw.get("session_id") or "").strip()
        split = str(raw.get("split") or "").strip().lower()
        if not session_id:
            errors.append("manifest row missing session_id")
            continue
        if split not in _ALLOWED_SPLITS:
            errors.append(f"{session_id}: unsupported split {split!r}")
        ground_truth = _resolve(str(raw.get("ground_truth") or ""))
        trace_dir = _resolve(str(raw.get("trace_dir") or ""))
        aggregate_metrics = _aggregate_session_metrics(raw, session_id=session_id)
        if not ground_truth.is_file():
            errors.append(f"{session_id}: ground truth missing: {ground_truth}")
            rows.append({"session_id": session_id, "split": split, "ground_truth_ok": False})
            continue
        truth = json.loads(ground_truth.read_text(encoding="utf-8-sig"))
        if not isinstance(truth, Mapping):
            errors.append(f"{session_id}: ground truth is not a JSON object")
            continue
        if str(truth.get("session_id") or "") != session_id:
            errors.append(
                f"{session_id}: ground-truth session_id mismatch {truth.get('session_id')!r}"
            )
        events = truth.get("events") or []
        negatives = truth.get("hard_negative_intervals") or []
        if not isinstance(events, list) or not isinstance(negatives, list):
            errors.append(f"{session_id}: events/hard_negative_intervals must be lists")
            events = []
            negatives = []
        all_events += len(events)
        all_negative_intervals += len(negatives)
        if aggregate_metrics:
            aggregate_events += len(events)
            aggregate_negative_intervals += len(negatives)

        review = truth.get("review") if isinstance(truth.get("review"), Mapping) else {}
        review_kind = str(review.get("kind") or "unrecorded")
        reviewer = str(review.get("reviewer") or review.get("reviewer_kind") or "unrecorded")
        candidate_output_opened = review.get("candidate_output_opened_before_truth")
        selection_integrity = str(review.get("selection_integrity") or "").strip() or None
        review_kinds[review_kind] += 1
        reviewer_counts[reviewer] += 1
        if review_kind == "unrecorded":
            warnings.append(f"{session_id}: review provenance is not recorded")

        source_videos = truth.get("source_videos") if isinstance(truth.get("source_videos"), Mapping) else {}
        expected_hashes: dict[str, str] = {}
        source_fps_values: list[float] = []
        source_duration_values: list[float] = []
        for role in ("inside", "outside"):
            meta = source_videos.get(role) if isinstance(source_videos.get(role), Mapping) else {}
            sha = str(meta.get("sha256") or "")
            if len(sha) != 64:
                errors.append(f"{session_id}: {role} source SHA-256 missing or invalid")
            else:
                expected_hashes[role] = sha
            if not meta.get("fps") or not meta.get("frames"):
                warnings.append(f"{session_id}: {role} source fps/frame count incomplete")
            else:
                fps = float(meta["fps"])
                frames = int(meta["frames"])
                source_fps_values.append(fps)
                if fps > 0 and frames > 0:
                    source_duration_values.append(frames / fps)

        source_duration = min(source_duration_values) if source_duration_values else None
        event_intervals: list[tuple[float, float, str]] = []
        event_ids: set[str] = set()
        for index, event in enumerate(events, start=1):
            if not isinstance(event, Mapping):
                errors.append(f"{session_id}: event {index} is not an object")
                continue
            event_id = str(event.get("event_id") or "").strip()
            if not event_id:
                errors.append(f"{session_id}: event {index} missing event_id")
            elif event_id in event_ids:
                errors.append(f"{session_id}: duplicate event_id {event_id!r}")
            else:
                event_ids.add(event_id)
            direction = str(event.get("direction") or "").strip().lower()
            if direction not in {"entry", "exit"}:
                errors.append(f"{session_id}: event {event_id or index} has invalid direction {direction!r}")
            try:
                start = float(event.get("start_seconds"))
                end = float(event.get("end_seconds"))
            except (TypeError, ValueError):
                errors.append(f"{session_id}: event {event_id or index} has invalid interval")
                continue
            if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
                errors.append(f"{session_id}: event {event_id or index} has invalid interval {start}-{end}")
                continue
            if source_duration is not None and end > source_duration + 1.0 / max(source_fps_values):
                errors.append(
                    f"{session_id}: event {event_id or index} ends outside source duration "
                    f"({end:.3f}s > {source_duration:.3f}s)"
                )
            event_intervals.append((start, end, event_id or f"event-{index}"))

        negative_intervals: list[tuple[float, float, int]] = []
        for index, negative in enumerate(negatives, start=1):
            if not isinstance(negative, Mapping):
                errors.append(f"{session_id}: hard-negative interval {index} is not an object")
                continue
            try:
                start = float(negative.get("start_seconds"))
                end = float(negative.get("end_seconds"))
            except (TypeError, ValueError):
                errors.append(f"{session_id}: hard-negative interval {index} is invalid")
                continue
            if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
                errors.append(f"{session_id}: hard-negative interval {index} is invalid: {start}-{end}")
                continue
            if source_duration is not None and end > source_duration + 1.0 / max(source_fps_values):
                errors.append(
                    f"{session_id}: hard-negative interval {index} ends outside source duration "
                    f"({end:.3f}s > {source_duration:.3f}s)"
                )
            negative_intervals.append((start, end, index))

        for neg_start, neg_end, neg_index in negative_intervals:
            for event_start, event_end, event_id in event_intervals:
                if max(neg_start, event_start) < min(neg_end, event_end):
                    errors.append(
                        f"{session_id}: hard-negative interval {neg_index} overlaps crossing {event_id}"
                    )

        minimum_source_fps = min(source_fps_values) if source_fps_values else None
        tags = {str(tag) for tag in (raw.get("source_tags") or [])}
        if candidate_output_opened is False and selection_integrity:
            quality_tier = "explicit_candidate_hidden"
        elif candidate_output_opened is False and (
            "blind_review" in tags or review_kind == "blind_field_review"
        ):
            quality_tier = "legacy_candidate_hidden"
        elif candidate_output_opened is False:
            quality_tier = "candidate_hidden_legacy_selection"
        elif candidate_output_opened is True:
            quality_tier = "candidate_seen"
        else:
            quality_tier = "candidate_blinding_unknown"
        quality_tiers[quality_tier] += 1

        aggregate_quality_issues: list[str] = []
        if aggregate_metrics:
            if candidate_output_opened is not False:
                aggregate_quality_issues.append("candidate_output_not_confirmed_hidden")
            if quality_tier == "candidate_hidden_legacy_selection":
                aggregate_quality_issues.append("selection_not_confirmed_candidate_blind")
            if minimum_source_fps is not None and minimum_source_fps < 10.0:
                aggregate_quality_issues.append("source_rate_below_10_fps")
            if aggregate_quality_issues:
                aggregate_quality_issue_count += 1
                errors.append(
                    f"{session_id}: aggregate benchmark quality contract failed: "
                    + ", ".join(aggregate_quality_issues)
                )

        source_dir_value = str(raw.get("source_dir") or "").strip()
        source_status = "unrecorded"
        if source_dir_value:
            source_dir = _resolve(source_dir_value)
            if source_dir.is_dir():
                source_status = "ready"
                try:
                    inside_video, outside_video, resolved_session_id = _recording_session_media(source_dir)
                    if resolved_session_id != session_id:
                        errors.append(
                            f"{session_id}: source_dir resolves session {resolved_session_id!r}"
                        )
                    for role, path in (("inside", inside_video), ("outside", outside_video)):
                        expected = expected_hashes.get(role)
                        if expected and sha256_file(path) != expected:
                            errors.append(f"{session_id}: {role} source_dir video hash differs from ground truth")
                except (OSError, ValueError, RuntimeError) as exc:
                    errors.append(f"{session_id}: source_dir validation failed: {exc}")
            else:
                source_status = "missing"
                warnings.append(f"{session_id}: source_dir is not materialized locally: {source_dir}")

        trace_status = "missing"
        trace_hash_match: bool | None = None
        report_path = trace_dir / "report.json"
        if report_path.is_file():
            trace_status = "ready"
            report = json.loads(report_path.read_text(encoding="utf-8-sig"))
            sources = report.get("sources") if isinstance(report, Mapping) else None
            if isinstance(sources, Mapping) and expected_hashes:
                comparisons = []
                for role, expected in expected_hashes.items():
                    meta = sources.get(role) if isinstance(sources.get(role), Mapping) else {}
                    actual = str(meta.get("sha256") or "")
                    comparisons.append(actual == expected)
                    if actual and actual != expected:
                        errors.append(f"{session_id}: {role} replay source hash differs from ground truth")
                trace_hash_match = all(comparisons) if comparisons else None
        elif trace_dir.is_dir():
            trace_status = "trace_dir_without_report"
            warnings.append(f"{session_id}: trace directory exists without report.json")
        else:
            if source_status == "ready":
                trace_status = "materializable"
            else:
                warnings.append(f"{session_id}: replay trace is not materialized locally")

        rows.append({
            "session_id": session_id,
            "split": split,
            "aggregate_metrics": aggregate_metrics,
            "events": len(events),
            "hard_negative_intervals": len(negatives),
            "review_kind": review_kind,
            "reviewer": reviewer,
            "candidate_output_opened_before_truth": candidate_output_opened,
            "selection_integrity": selection_integrity,
            "quality_tier": quality_tier,
            "aggregate_quality_eligible": not aggregate_quality_issues,
            "aggregate_quality_issues": aggregate_quality_issues,
            "minimum_source_fps": minimum_source_fps,
            "ground_truth": str(ground_truth),
            "ground_truth_sha256": sha256_file(ground_truth),
            "source_hashes_present": len(expected_hashes) == 2,
            "source_dir": str(raw.get("source_dir") or "") or None,
            "source_status": source_status,
            "trace_status": trace_status,
            "trace_source_hash_match": trace_hash_match,
            "source_tags": list(raw.get("source_tags") or []),
        })

    return {
        "schema_version": 1,
        "purpose": "Passage real-benchmark provenance audit",
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        "valid": not errors,
        "session_count": len(raw_sessions),
        "aggregate_session_count": sum(1 for row in rows if row.get("aggregate_metrics")),
        "all_truth_events": all_events,
        "aggregate_truth_events": aggregate_events,
        "all_hard_negative_intervals": all_negative_intervals,
        "aggregate_hard_negative_intervals": aggregate_negative_intervals,
        "review_kinds": dict(sorted(review_kinds.items())),
        "reviewers": dict(sorted(reviewer_counts.items())),
        "quality_tiers": dict(sorted(quality_tiers.items())),
        "aggregate_quality_issue_count": aggregate_quality_issue_count,
        "errors": errors,
        "warnings": warnings,
        "sessions": rows,
    }

def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dev.ps1 validate passage bench",
        description="Audit or score the canonical reviewed-real Passage benchmark.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=_CURRENT_REAL_MANIFEST,
        help="real benchmark manifest; defaults to the canonical reviewed suite",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="validate benchmark provenance and source bindings without loading a model",
    )
    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument("--model", type=Path, help="legacy lifecycle model")
    model_group.add_argument(
        "--scene-crossing-model",
        type=Path,
        help="joint-scene model; this is the normal Passage benchmark path",
    )
    parser.add_argument("--max-sessions", type=int, default=4096)
    parser.add_argument(
        "--fixed-feature-hz",
        type=float,
        help="evaluation-only fixed wall-clock advance rate for joint-scene replay",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="output report; defaults under output/passage",
    )
    args = parser.parse_args(argv)

    if args.audit:
        result = audit_installed_suite(
            manifest_path=args.manifest,
            max_sessions=args.max_sessions,
        )
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    selected_model = args.scene_crossing_model or args.model
    if selected_model is None:
        parser.error("benchmark scoring requires --scene-crossing-model or --model; use --audit for provenance only")
    if args.report is None:
        args.report = (
            _REPO_ROOT
            / "output/passage"
            / f"{selected_model.stem}-current-real-benchmark.json"
        )
    if args.scene_crossing_model is not None:
        result = benchmark_installed_scene_crossing_suite(
            manifest_path=args.manifest,
            model_path=args.scene_crossing_model,
            max_sessions=args.max_sessions,
            fixed_feature_hz=args.fixed_feature_hz,
        )
    else:
        if args.fixed_feature_hz is not None:
            parser.error("--fixed-feature-hz applies only to --scene-crossing-model")
        result = benchmark_installed_suite(
            manifest_path=args.manifest,
            model_path=args.model,
            max_sessions=args.max_sessions,
        )
    rendered = json.dumps(result, indent=2, sort_keys=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(rendered + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(args.report.resolve()),
        "session_count": result["session_count"],
        "overall": result["overall"],
        "failure_count": len(result["failures"]),
        "next": "Read per-session event metrics and exact failures in the report.",
    }, indent=2))


if __name__ == "__main__":
    main()
