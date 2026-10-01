from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence
from .metrics import probability_metrics

from ..track_sequence import (
    PassageRoutedTrackGRU,
    PassageTrackGRU,
    TRACK_STEP_DIM,
    TRACK_STEP_FEATURES,
    passage_crossing_prediction,
    pack_decision_context,
)
from ..pilot_runtime import load_track_checkpoint
from ..scene_crossing import DECISION_DELAY_MS, SceneCrossingRuntime
from .installed_replay import (
    _master_seconds_to_role_seconds,
    _role_seconds_to_master_seconds,
    _timing_report,
)
from .runtime_tape import (
    BoundaryPrediction,
    LifecycleWindow,
    RuntimeTape,
    SettledEvent,
    lifecycle_windows,
    recorded_runtime_tape,
    settle_boundary_predictions,
)
from .runtime_replay import replay_runtime_tape, settled_events_from_snapshot
from .source_binding import require_stable_source_binding, sha256_file, source_bindings

CAMERA_ROLES = {"A": "inside", "B": "outside"}
DEFAULT_SAMPLE_HZ = 10.0
DEFAULT_HISTORY_SECONDS = 5.0
DEFAULT_START_OBSERVE_SECONDS = 1.0
DEFAULT_MIN_SEQUENCE_STEPS = 2
DEFAULT_EVENT_SETTLEMENT_MS = 3_000.0

_FEATURE_INDEX = {name: index for index, name in enumerate(TRACK_STEP_FEATURES)}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def _endpoint_specs(event: Mapping[str, Any]) -> tuple[tuple[str, str, str], ...]:
    direction = str(event["direction"])
    if direction == "entry":
        return (("outside", "end", "source"), ("inside", "start", "destination"))
    if direction == "exit":
        return (("inside", "end", "source"), ("outside", "start", "destination"))
    raise ValueError(f"unsupported Passage direction: {direction!r}")


def _role_interval_seconds(
    row: Mapping[str, Any],
    *,
    role: str,
    truth: Mapping[str, Any],
) -> tuple[float, float]:
    return (
        _master_seconds_to_role_seconds(float(row["start_seconds"]), role=role, truth=truth),
        _master_seconds_to_role_seconds(float(row["end_seconds"]), role=role, truth=truth),
    )


def _label_window(window: LifecycleWindow, truth: Mapping[str, Any]) -> dict[str, Any]:
    evidence_seconds = float(window.evidence_timestamp_ms) / 1000.0
    positive_matches: list[dict[str, str]] = []
    for event in truth.get("events", []):
        for role, boundary, endpoint in _endpoint_specs(event):
            if role != window.camera_role or boundary != window.boundary:
                continue
            start_s, end_s = _role_interval_seconds(event, role=role, truth=truth)
            if start_s <= evidence_seconds <= end_s:
                positive_matches.append(
                    {
                        "event_id": str(event["event_id"]),
                        "direction": str(event["direction"]),
                        "endpoint": endpoint,
                    }
                )

    negative_matches: list[dict[str, Any]] = []
    for index, interval in enumerate(truth.get("hard_negative_intervals", [])):
        start_s, end_s = _role_interval_seconds(interval, role=window.camera_role, truth=truth)
        if start_s <= evidence_seconds <= end_s:
            negative_matches.append(
                {
                    "interval_index": index,
                    "description": str(interval.get("description", "")),
                }
            )

    if positive_matches and negative_matches:
        label: int | None = None
        status = "ambiguous_positive_and_negative_truth"
    elif len(positive_matches) > 1:
        label = None
        status = "ambiguous_multiple_positive_truth"
    elif positive_matches:
        label = 1
        status = "crossing"
    elif negative_matches:
        label = 0
        status = "not_crossing"
    else:
        label = None
        status = "unlabelled"

    return {
        "label": label,
        "status": status,
        "positive_matches": positive_matches,
        "negative_matches": negative_matches,
    }


def _load_checkpoint(
    path: Path,
) -> tuple[
    PassageTrackGRU | PassageRoutedTrackGRU,
    dict[str, Any],
]:
    model, metadata, _model_sha256 = load_track_checkpoint(path)
    return model, metadata


def _window_feature_summary(features: torch.Tensor) -> dict[str, Any]:
    """Summarize one lifecycle sequence into compact failure-analysis features.

    These values are diagnostics derived only from the model input tensor. They
    do not change inference, labels, thresholds, or event settlement.
    """
    if features.ndim != 2 or features.shape[0] < 1 or features.shape[1] != TRACK_STEP_DIM:
        raise ValueError(f"unexpected Passage feature tensor shape: {tuple(features.shape)}")

    def column(name: str) -> torch.Tensor:
        return features[:, _FEATURE_INDEX[name]].detach().to(dtype=torch.float32, device="cpu")

    def stats(name: str) -> dict[str, float]:
        values = column(name)
        return {
            "first": round(float(values[0]), 6),
            "last": round(float(values[-1]), 6),
            "min": round(float(values.min()), 6),
            "max": round(float(values.max()), 6),
            "mean": round(float(values.mean()), 6),
        }

    delta = column("delta_seconds")
    pose_present_indices = [_FEATURE_INDEX[f"pose_{index}_present"] for index in range(17)]
    pose_confidence_indices = [_FEATURE_INDEX[f"pose_{index}_confidence"] for index in range(17)]
    pose_present = features[:, pose_present_indices].detach().to(dtype=torch.float32, device="cpu")
    pose_confidence = features[:, pose_confidence_indices].detach().to(dtype=torch.float32, device="cpu")
    present_total = float(pose_present.sum())
    confidence_sum = float((pose_confidence * pose_present).sum())
    steps_with_pose = int((pose_present.sum(dim=1) > 0).sum().item())
    step_count = int(features.shape[0])

    first_cx = float(column("bbox_center_x")[0])
    last_cx = float(column("bbox_center_x")[-1])
    first_cy = float(column("bbox_center_y")[0])
    last_cy = float(column("bbox_center_y")[-1])
    return {
        "sequence_steps": step_count,
        "elapsed_seconds": round(float(delta.sum()), 6),
        "delta_seconds": stats("delta_seconds"),
        "bbox_center_x": stats("bbox_center_x"),
        "bbox_center_y": stats("bbox_center_y"),
        "bbox_width": stats("bbox_width"),
        "bbox_height": stats("bbox_height"),
        "bbox_bottom": stats("bbox_bottom"),
        "bbox_velocity_x": stats("bbox_velocity_x"),
        "bbox_velocity_y": stats("bbox_velocity_y"),
        "bbox_height_velocity": stats("bbox_height_velocity"),
        "detection_confidence": stats("detection_confidence"),
        "net_center_displacement": {
            "x": round(last_cx - first_cx, 6),
            "y": round(last_cy - first_cy, 6),
        },
        "pose": {
            "steps_with_any_pose": steps_with_pose,
            "step_coverage": round(steps_with_pose / step_count, 6),
            "keypoint_presence_fraction": round(present_total / (step_count * 17), 6),
            "mean_present_keypoint_confidence": (
                None if present_total <= 0 else round(confidence_sum / present_total, 6)
            ),
        },
    }


def _score_windows(
    windows: Sequence[LifecycleWindow],
    *,
    model: PassageTrackGRU | PassageRoutedTrackGRU,
) -> list[dict[str, Any]]:
    if not windows:
        return []
    sequences = [window.features for window in windows]
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    padded = pad_sequence(sequences, batch_first=True)
    context = torch.tensor(
        [pack_decision_context(window.boundary) for window in windows],
        dtype=torch.float32,
    )
    with torch.inference_mode():
        logits = model(padded, lengths, decision_context=context)
        probabilities = torch.softmax(logits, dim=-1)
    rows: list[dict[str, Any]] = []
    for window, row_logits, row_probabilities in zip(
        windows,
        logits.tolist(),
        probabilities.tolist(),
        strict=True,
    ):
        prediction = passage_crossing_prediction(
            model,
            row_probabilities[1],
            camera_role=window.camera_role,
            boundary=window.boundary,
        )
        rows.append(
            {
                "evidence_id": window.evidence_id,
                "slot_id": window.slot_id,
                "camera_role": window.camera_role,
                "local_track_id": int(window.local_track_id),
                "boundary": window.boundary,
                "evidence_timestamp_ms": round(float(window.evidence_timestamp_ms), 6),
                "decision_timestamp_ms": round(float(window.decision_timestamp_ms), 6),
                "evidence_frame_index": int(window.evidence_frame_index),
                "decision_frame_index": int(window.decision_frame_index),
                "sequence_steps": len(window.features),
                "feature_summary": _window_feature_summary(window.features),
                "prediction": int(prediction),
                "prediction_name": PassageTrackGRU.CLASS_NAMES[int(prediction)],
                "logits": [round(float(value), 6) for value in row_logits],
                "crossing_probability": round(float(row_probabilities[1]), 6),
            }
        )
    return rows


def _review_edge_tolerance_seconds(truth: Mapping[str, Any]) -> float:
    source_videos = truth.get("source_videos")
    if not isinstance(source_videos, Mapping):
        return 0.0
    frame_seconds = []
    for source in source_videos.values():
        if not isinstance(source, Mapping):
            continue
        fps = float(source.get("fps") or 0.0)
        if math.isfinite(fps) and fps > 0.0:
            frame_seconds.append(1.0 / fps)
    return max(frame_seconds, default=0.0)


def _settled_event_truth_status(
    event: SettledEvent,
    truth: Mapping[str, Any],
) -> dict[str, Any]:
    """Join reviewed truth to one already-settled anonymous event.

    Positive event intervals and hard-negative intervals are review coverage,
    not runtime inputs. Events outside both remain unlabelled rather than being
    silently treated as false positives.
    """

    evidence_seconds = [float(value) / 1000.0 for value in event.evidence_timestamps_ms]
    review_edge_tolerance_s = _review_edge_tolerance_seconds(truth)
    positive_matches: list[str] = []
    wrong_direction_matches: list[str] = []
    for truth_event in truth.get("events", []):
        start_s = float(truth_event["start_seconds"]) - review_edge_tolerance_s
        end_s = float(truth_event["end_seconds"]) + review_edge_tolerance_s
        if not any(start_s <= value <= end_s for value in evidence_seconds):
            continue
        event_id = str(truth_event["event_id"])
        if str(truth_event["direction"]) == event.direction:
            positive_matches.append(event_id)
        else:
            wrong_direction_matches.append(event_id)

    negative_matches: list[int] = []
    for index, interval in enumerate(truth.get("hard_negative_intervals", [])):
        start_s = float(interval["start_seconds"])
        end_s = float(interval["end_seconds"])
        if evidence_seconds and all(start_s <= value <= end_s for value in evidence_seconds):
            negative_matches.append(index)

    if len(positive_matches) > 1:
        status = "ambiguous_multiple_positive_truth"
    elif positive_matches:
        status = "positive_candidate"
    elif wrong_direction_matches:
        status = "wrong_direction_candidate"
    elif negative_matches:
        status = "reviewed_negative"
    else:
        status = "unlabelled"
    return {
        "status": status,
        "positive_matches": positive_matches,
        "wrong_direction_matches": wrong_direction_matches,
        "negative_matches": negative_matches,
        "review_edge_tolerance_ms": round(review_edge_tolerance_s * 1000.0, 6),
    }


def _score_settled_events(
    events: Sequence[SettledEvent],
    truth: Mapping[str, Any],
) -> dict[str, Any]:
    """Score settled events only where human review establishes event truth."""

    rows: list[dict[str, Any]] = []
    candidates_by_truth: defaultdict[str, list[int]] = defaultdict(list)
    for index, event in enumerate(events):
        truth_status = _settled_event_truth_status(event, truth)
        row = {
            "direction": event.direction,
            "emitted_at_ms": round(float(event.emitted_at_ms), 6),
            "evidence_ids": list(event.evidence_ids),
            "evidence_timestamps_ms": [round(float(value), 6) for value in event.evidence_timestamps_ms],
            "settlement": event.settlement,
            **truth_status,
        }
        rows.append(row)
        if truth_status["status"] == "positive_candidate":
            candidates_by_truth[truth_status["positive_matches"][0]].append(index)

    matched_event_indices: set[int] = set()
    matched_truth_ids: set[str] = set()
    duplicate_indices: set[int] = set()
    truth_by_id = {str(event["event_id"]): event for event in truth.get("events", [])}
    for event_id, candidate_indices in candidates_by_truth.items():
        truth_event = truth_by_id[event_id]
        midpoint_ms = 500.0 * (
            float(truth_event["start_seconds"]) + float(truth_event["end_seconds"])
        )
        winner = min(
            candidate_indices,
            key=lambda index: (
                min(
                    abs(float(value) - midpoint_ms)
                    for value in events[index].evidence_timestamps_ms
                ),
                float(events[index].emitted_at_ms),
                index,
            ),
        )
        matched_event_indices.add(winner)
        matched_truth_ids.add(event_id)
        duplicate_indices.update(index for index in candidate_indices if index != winner)

    false_event_indices = {
        index
        for index, row in enumerate(rows)
        if row["status"] in {"reviewed_negative", "wrong_direction_candidate"}
    } | duplicate_indices
    wrong_direction_indices = {
        index for index, row in enumerate(rows) if row["status"] == "wrong_direction_candidate"
    }
    unlabelled_indices = {
        index for index, row in enumerate(rows) if row["status"].startswith("unlabelled")
    }
    ambiguous_indices = {
        index for index, row in enumerate(rows) if row["status"].startswith("ambiguous_")
    }
    for index, row in enumerate(rows):
        if index in matched_event_indices:
            row["outcome"] = "tp"
        elif index in duplicate_indices:
            row["outcome"] = "duplicate"
        elif index in wrong_direction_indices:
            row["outcome"] = "wrong_direction"
        elif index in false_event_indices:
            row["outcome"] = "fp"
        elif index in ambiguous_indices:
            row["outcome"] = "ambiguous"
        else:
            row["outcome"] = "unlabelled"

    truth_events = list(truth.get("events", []))
    tp = len(matched_event_indices)
    fp = len(false_event_indices)
    fn = len(truth_events) - len(matched_truth_ids)
    scored_emitted = tp + fp
    return {
        "truth_events": len(truth_events),
        "emitted_events": len(events),
        "scored_emitted_events": scored_emitted,
        "unlabelled_emitted_events": len(unlabelled_indices),
        "ambiguous_emitted_events": len(ambiguous_indices),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "duplicates": len(duplicate_indices),
        "wrong_direction": len(wrong_direction_indices),
        "review_edge_tolerance_ms": round(
            _review_edge_tolerance_seconds(truth) * 1000.0,
            6,
        ),
        "precision_on_reviewed_event_coverage": (
            round(tp / scored_emitted, 6) if scored_emitted else None
        ),
        "recall": round(tp / len(truth_events), 6) if truth_events else None,
        "zero_reviewed_event_errors": fp == 0 and fn == 0,
        "events": rows,
        "missed_truth_event_ids": sorted(set(truth_by_id) - matched_truth_ids),
    }


def _metric_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    labelled = [row for row in rows if row.get("truth_label") in (0, 1)]
    tp = sum(row["truth_label"] == 1 and row["prediction"] == 1 for row in labelled)
    fp = sum(row["truth_label"] == 0 and row["prediction"] == 1 for row in labelled)
    tn = sum(row["truth_label"] == 0 and row["prediction"] == 0 for row in labelled)
    fn = sum(row["truth_label"] == 1 and row["prediction"] == 0 for row in labelled)
    by_boundary: dict[str, dict[str, int]] = {}
    for boundary in ("start", "end"):
        subset = [row for row in labelled if row["boundary"] == boundary]
        by_boundary[boundary] = {
            "labelled": len(subset),
            "tp": sum(row["truth_label"] == 1 and row["prediction"] == 1 for row in subset),
            "fp": sum(row["truth_label"] == 0 and row["prediction"] == 1 for row in subset),
            "tn": sum(row["truth_label"] == 0 and row["prediction"] == 0 for row in subset),
            "fn": sum(row["truth_label"] == 1 and row["prediction"] == 0 for row in subset),
        }
    return {
        "labelled_windows": len(labelled),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round((tp + tn) / len(labelled), 6) if labelled else None,
        "by_boundary": by_boundary,
        "zero_labelled_window_errors": bool(labelled) and fp == 0 and fn == 0,
        "calibration": probability_metrics(
            [float(row["crossing_probability"]) for row in labelled],
            [int(row["truth_label"]) for row in labelled],
        ),
    }


def _boundary_predictions(
    *,
    truth: Mapping[str, Any],
    windows: Sequence[LifecycleWindow],
    scored: Sequence[Mapping[str, Any]],
    normalize_legacy_to_master: bool,
) -> list[BoundaryPrediction]:
    predictions: list[BoundaryPrediction] = []
    for window, row in zip(windows, scored, strict=True):
        if int(row["prediction"]) != 1:
            continue
        evidence_ms = float(window.evidence_timestamp_ms)
        decision_ms = float(window.decision_timestamp_ms)
        if normalize_legacy_to_master:
            evidence_ms = 1000.0 * _role_seconds_to_master_seconds(
                evidence_ms / 1000.0,
                role=window.camera_role,
                truth=truth,
            )
            decision_ms = 1000.0 * _role_seconds_to_master_seconds(
                decision_ms / 1000.0,
                role=window.camera_role,
                truth=truth,
            )
        predictions.append(
            BoundaryPrediction(
                stream_id=str(truth.get("session_id", "")),
                evidence_id=window.evidence_id,
                camera_role=window.camera_role,
                local_track_id=window.local_track_id,
                boundary=window.boundary,
                evidence_timestamp_ms=evidence_ms,
                decision_timestamp_ms=decision_ms,
            )
        )
    return predictions


def evaluate_installed_traces(
    *,
    trace_dir: Path,
    ground_truth_path: Path,
    model_path: Path,
    start_observe_seconds: float | None = None,
) -> dict[str, Any]:
    runtime_source_sha256 = source_bindings(scored_runtime_only=True)
    model, checkpoint_metadata = _load_checkpoint(model_path)
    checkpoint_start_observe_seconds = float(
        checkpoint_metadata.get("start_observe_seconds", DEFAULT_START_OBSERVE_SECONDS)
    )
    resolved_start_observe_seconds = (
        checkpoint_start_observe_seconds
        if start_observe_seconds is None
        else float(start_observe_seconds)
    )
    if not 0.1 <= resolved_start_observe_seconds <= DEFAULT_HISTORY_SECONDS:
        raise ValueError(
            f"start_observe_seconds must be within 0.1..{DEFAULT_HISTORY_SECONDS}"
        )
    truth = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    if not isinstance(truth, Mapping):
        raise ValueError("installed Passage ground truth must be a JSON object")
    replay_report_binding = _require_replay_report_binding(
        trace_dir=trace_dir,
        truth=truth,
    )

    windows: list[LifecycleWindow] = []
    tapes: list[RuntimeTape] = []
    trace_bindings: dict[str, Any] = {}
    lifecycle_counters: dict[str, Any] = {}
    for slot_id, role in CAMERA_ROLES.items():
        trace_path = trace_dir / f"camera_{slot_id}.samples.jsonl.gz"
        if not trace_path.is_file():
            raise FileNotFoundError(f"missing installed Passage replay trace: {trace_path}")
        rows = _load_jsonl(trace_path)
        _require_complete_source_trace(
            rows,
            truth=truth,
            slot_id=slot_id,
            role=role,
            trace_path=trace_path,
        )
        tape = recorded_runtime_tape(rows, camera_roles={slot_id: role})
        tapes.append(tape)
        slot_windows, counters = lifecycle_windows(
            tape,
            sample_hz=DEFAULT_SAMPLE_HZ,
            history_seconds=DEFAULT_HISTORY_SECONDS,
            start_observe_seconds=resolved_start_observe_seconds,
            min_sequence_steps=DEFAULT_MIN_SEQUENCE_STEPS,
        )
        windows.extend(slot_windows)
        lifecycle_counters[slot_id] = counters
        trace_bindings[slot_id] = {
            "path": str(trace_path),
            "sha256": sha256_file(trace_path),
            "rows": len(rows),
            "windows": len(slot_windows),
        }

    windows.sort(
        key=lambda item: (
            item.decision_timestamp_ms,
            item.slot_id,
            item.local_track_id,
            item.boundary,
        )
    )
    timing = _timing_report(truth)
    scored = _score_windows(windows, model=model)

    truth_status_counts: Counter[str] = Counter()
    endpoint_match_counts: defaultdict[str, int] = defaultdict(int)
    for window, row in zip(windows, scored, strict=True):
        truth_row = _label_window(window, truth)
        truth_status_counts[str(truth_row["status"])] += 1
        row["truth_label"] = truth_row["label"]
        row["truth_status"] = truth_row["status"]
        row["truth_positive_matches"] = truth_row["positive_matches"]
        row["truth_negative_matches"] = truth_row["negative_matches"]
        row["correct"] = (
            None
            if truth_row["label"] is None
            else int(row["prediction"]) == int(truth_row["label"])
        )
        for match in truth_row["positive_matches"]:
            endpoint_match_counts[
                f"{match['event_id']}:{match['endpoint']}"
            ] += 1

    expected_endpoint_keys = [
        f"{event['event_id']}:{endpoint}"
        for event in truth.get("events", [])
        for _role, _boundary, endpoint in _endpoint_specs(event)
    ]
    endpoint_coverage = {
        key: endpoint_match_counts.get(key, 0)
        for key in expected_endpoint_keys
    }
    ambiguous_windows = sum(
        count
        for status, count in truth_status_counts.items()
        if status.startswith("ambiguous_")
    )
    unlabelled_windows = int(truth_status_counts.get("unlabelled", 0))
    metrics = _metric_summary(scored)
    settled_event_metrics: dict[str, Any] | None = None
    legacy_alignment_event_diagnostic: dict[str, Any] | None = None
    if timing.get("cross_camera_timing_usable"):
        predictions = _boundary_predictions(
            truth=truth,
            windows=windows,
            scored=scored,
            normalize_legacy_to_master=False,
        )
        settled_events = settle_boundary_predictions(
            predictions,
            settle_ms=DEFAULT_EVENT_SETTLEMENT_MS,
        )
        settled_event_metrics = _score_settled_events(settled_events, truth)
        timing = dict(timing)
        timing["cross_camera_settlement_performed"] = True
    elif str(timing.get("mode")) == "legacy_normalized_position":
        aligned_predictions = _boundary_predictions(
            truth=truth,
            windows=windows,
            scored=scored,
            normalize_legacy_to_master=True,
        )
        aligned_events = settle_boundary_predictions(
            aligned_predictions,
            settle_ms=DEFAULT_EVENT_SETTLEMENT_MS,
        )
        legacy_alignment_event_diagnostic = {
            "evidence_scope": "development diagnostic only; not capture-time or qualification evidence",
            "alignment": "legacy normalized frame position mapped onto the inside-video master timeline",
            "metrics": _score_settled_events(aligned_events, truth),
        }

    require_stable_source_binding(runtime_source_sha256, scored_runtime_only=True)
    return {
        "schema_version": 1,
        "purpose": "Score reviewed installed-camera Passage lifecycle windows with an explicit model checkpoint",
        "session_id": str(truth.get("session_id", "")),
        "privacy": "camera-local tracker IDs and bbox/pose sequence features only; no identity or cross-camera actor truth enters model inference",
        "review": dict(truth.get("review", {})) if isinstance(truth.get("review"), Mapping) else {},
        "timing": timing,
        "bindings": {
            "ground_truth": {
                "path": str(ground_truth_path),
                "sha256": sha256_file(ground_truth_path),
            },
            "model": {
                "path": str(model_path),
                "sha256": sha256_file(model_path),
                "metadata": checkpoint_metadata,
            },
            "replay_report": replay_report_binding,
            "traces": trace_bindings,
            "runtime_source_sha256": runtime_source_sha256,
        },
        "window_policy": {
            "sample_hz": DEFAULT_SAMPLE_HZ,
            "history_seconds": DEFAULT_HISTORY_SECONDS,
            "start_observe_seconds": resolved_start_observe_seconds,
            "checkpoint_start_observe_seconds": checkpoint_start_observe_seconds,
            "timing_override": start_observe_seconds is not None,
            "min_sequence_steps": DEFAULT_MIN_SEQUENCE_STEPS,
        },
        "lifecycle_counters": lifecycle_counters,
        "truth_coverage": {
            "runtime_windows": len(windows),
            "status_counts": dict(sorted(truth_status_counts.items())),
            "ambiguous_windows": ambiguous_windows,
            "unlabelled_windows": unlabelled_windows,
            "event_endpoint_window_counts": endpoint_coverage,
            "all_event_endpoints_observed_once": bool(endpoint_coverage)
            and all(count == 1 for count in endpoint_coverage.values()),
            "all_runtime_windows_labelled_unambiguously": bool(windows)
            and ambiguous_windows == 0
            and unlabelled_windows == 0,
        },
        "metrics": metrics,
        "settled_event_metrics": settled_event_metrics,
        "legacy_alignment_event_diagnostic": legacy_alignment_event_diagnostic,
        "windows": scored,
        "limits": [
            str((truth.get("review") or {}).get("limits") or "Only reviewed/labeled windows contribute to development metrics; unreviewed windows stay unlabelled."),
            (
                "Cross-camera anonymous settlement is scored because the truth receipt establishes a usable shared replay clock."
                if timing.get("cross_camera_timing_usable")
                else "Cross-camera settlement is not scored because the source pair lacks a validated shared replay clock."
            ),
            (
                "Legacy normalized-position material may include a separate non-certifying event diagnostic on the human-review alignment; it never upgrades the timing contract."
                if legacy_alignment_event_diagnostic is not None
                else "No legacy normalized-position event diagnostic was needed."
            ),
            "Argmax is evaluated unchanged from the supplied checkpoint; do not search a threshold on the same recording used to discover a failure.",
            "False-event precision uses only emitted events covered by reviewed positive or hard-negative truth; unreviewed emitted events remain explicitly unlabelled.",
        ],
    }


def _require_complete_source_trace(
    rows: Sequence[Mapping[str, Any]],
    *,
    truth: Mapping[str, Any],
    slot_id: str,
    role: str,
    trace_path: Path,
) -> None:
    """Reject interrupted or non-contiguous replay traces before real scoring."""

    source_videos = truth.get("source_videos")
    source = source_videos.get(role) if isinstance(source_videos, Mapping) else None
    if not isinstance(source, Mapping) or source.get("frames") is None:
        raise ValueError(
            f"installed Passage ground truth is missing source_videos.{role}.frames"
        )
    expected_frames = int(source["frames"])
    if len(rows) != expected_frames:
        raise ValueError(
            "installed Passage replay trace is incomplete: "
            f"camera={slot_id} role={role} expected_rows={expected_frames} "
            f"actual_rows={len(rows)} path={trace_path}"
        )
    for expected_index, row in enumerate(rows):
        camera_root = row.get(slot_id)
        camera_root = camera_root if isinstance(camera_root, Mapping) else {}
        actual_index = int(camera_root.get("frame_index", row.get("sample_index", -1)))
        if actual_index != expected_index:
            raise ValueError(
                "installed Passage replay trace is not contiguous: "
                f"camera={slot_id} role={role} expected_frame={expected_index} "
                f"actual_frame={actual_index} path={trace_path}"
            )


def _require_replay_report_binding(
    *,
    trace_dir: Path,
    truth: Mapping[str, Any],
) -> dict[str, str]:
    """Bind real scoring to the replay receipt and its exact reviewed sources."""

    report_path = trace_dir / "report.json"
    if not report_path.is_file():
        raise FileNotFoundError(
            f"missing installed Passage replay receipt: {report_path}"
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, Mapping):
        raise ValueError(f"installed Passage replay receipt must be a JSON object: {report_path}")

    truth_session_id = str(truth.get("session_id") or "")
    report_session_id = str(report.get("session_id") or "")
    if truth_session_id and report_session_id != truth_session_id:
        raise ValueError(
            "installed Passage replay receipt session mismatch: "
            f"truth={truth_session_id!r} receipt={report_session_id!r} path={report_path}"
        )

    truth_sources = truth.get("source_videos")
    report_sources = report.get("sources")
    if not isinstance(truth_sources, Mapping) or not isinstance(report_sources, Mapping):
        raise ValueError(
            f"installed Passage replay receipt is missing source bindings: {report_path}"
        )
    cameras = report.get("cameras")
    cameras = cameras if isinstance(cameras, Mapping) else {}
    for slot_id, role in CAMERA_ROLES.items():
        expected = truth_sources.get(role)
        actual = report_sources.get(role)
        if not isinstance(expected, Mapping) or not isinstance(actual, Mapping):
            raise ValueError(
                f"installed Passage replay receipt is missing {role} source binding: {report_path}"
            )
        expected_frames = int(expected.get("frames", -1))
        actual_frames = int(actual.get("frames", -1))
        if expected_frames < 0 or actual_frames != expected_frames:
            raise ValueError(
                "installed Passage replay receipt frame binding mismatch: "
                f"role={role} truth={expected_frames} receipt={actual_frames} path={report_path}"
            )
        expected_fps = float(expected.get("fps", 0.0))
        actual_fps = float(actual.get("fps", 0.0))
        if expected_fps <= 0.0 or not math.isclose(actual_fps, expected_fps, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(
                "installed Passage replay receipt FPS binding mismatch: "
                f"role={role} truth={expected_fps} receipt={actual_fps} path={report_path}"
            )
        expected_sha256 = str(expected.get("sha256") or "")
        actual_sha256 = str(actual.get("sha256") or "")
        if not expected_sha256 or actual_sha256 != expected_sha256:
            raise ValueError(
                "installed Passage replay receipt source hash mismatch: "
                f"role={role} path={report_path}"
            )
        camera = cameras.get(slot_id)
        if not isinstance(camera, Mapping):
            raise ValueError(
                f"installed Passage replay receipt is missing camera {slot_id}: {report_path}"
            )
        if int(camera.get("source_frames", -1)) != expected_frames:
            raise ValueError(
                "installed Passage replay receipt camera frame mismatch: "
                f"camera={slot_id} expected={expected_frames} path={report_path}"
            )
        if str(camera.get("trace_file") or "") != f"camera_{slot_id}.samples.jsonl.gz":
            raise ValueError(
                "installed Passage replay receipt trace binding mismatch: "
                f"camera={slot_id} path={report_path}"
            )

    return {"path": str(report_path), "sha256": sha256_file(report_path)}


def _combined_recorded_runtime_tape(
    *,
    trace_dir: Path,
    truth: Mapping[str, Any],
    normalize_legacy_to_master: bool,
) -> tuple[RuntimeTape, dict[str, Any]]:
    observations = []
    boundaries = []
    censored_births: set[tuple[str, int]] = set()
    camera_samples = []
    bindings: dict[str, Any] = {}
    for slot_id, role in CAMERA_ROLES.items():
        trace_path = trace_dir / f"camera_{slot_id}.samples.jsonl.gz"
        if not trace_path.is_file():
            raise FileNotFoundError(f"missing installed Passage replay trace: {trace_path}")
        rows = _load_jsonl(trace_path)
        _require_complete_source_trace(
            rows,
            truth=truth,
            slot_id=slot_id,
            role=role,
            trace_path=trace_path,
        )
        if normalize_legacy_to_master:
            rows = _legacy_master_aligned_rows(
                rows,
                slot_id=slot_id,
                role=role,
                truth=truth,
            )
        tape = recorded_runtime_tape(rows, camera_roles={slot_id: role})
        observations.extend(tape.observations)
        boundaries.extend(tape.boundaries)
        censored_births.update(tape.censored_births)
        camera_samples.extend(tape.camera_samples)
        bindings[slot_id] = {
            "path": str(trace_path),
            "sha256": sha256_file(trace_path),
            "rows": len(rows),
            "timestamps_normalized_to_master": normalize_legacy_to_master,
        }
    return (
        RuntimeTape(
            observations=tuple(observations),
            boundaries=tuple(boundaries),
            censored_births=frozenset(censored_births),
            camera_samples=tuple(camera_samples),
        ),
        bindings,
    )


def _legacy_master_aligned_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    slot_id: str,
    role: str,
    truth: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Resample one legacy camera trace onto the reviewed inside-video clock.

    Session4 was reviewed with normalized frame position, not a shared capture
    clock.  Joint-scene diagnostics must therefore replay the exact same offline
    alignment rather than merely relabel timestamps after source-frame batching.
    This helper is intentionally used only by the explicit legacy diagnostic
    path above.
    """

    source_by_frame: dict[int, Mapping[str, Any]] = {}
    for ordinal, row in enumerate(rows):
        track_root = row.get("tracks")
        track_root = track_root if isinstance(track_root, Mapping) else {}
        stream = track_root.get(slot_id)
        stream = stream if isinstance(stream, Mapping) else {}
        camera_root = row.get(slot_id)
        camera_root = camera_root if isinstance(camera_root, Mapping) else {}
        frame_index = int(
            stream.get(
                "frame_index",
                camera_root.get("frame_index", row.get("sample_index", ordinal)),
            )
        )
        source_by_frame[frame_index] = row

    master = truth["source_videos"]["inside"]
    source = truth["source_videos"][role]
    master_frames = int(master["frames"])
    master_fps = float(master["fps"])
    source_fps = float(source["fps"])
    output: list[dict[str, Any]] = []
    for master_index in range(master_frames):
        master_seconds = master_index / master_fps
        source_seconds = _master_seconds_to_role_seconds(
            master_seconds,
            role=role,
            truth=truth,
        )
        source_index = int(round(source_seconds * source_fps))
        raw = source_by_frame.get(source_index)
        if raw is None:
            raise ValueError(
                f"legacy Passage trace for camera {slot_id} is missing source frame "
                f"{source_index} required by master frame {master_index}"
            )

        row = deepcopy(dict(raw))
        timestamp_ms = master_seconds * 1_000.0
        captured_at_ns = int(round(timestamp_ms * 1_000_000.0))
        row["sample_index"] = master_index
        row["recorded_at_monotonic_ns"] = captured_at_ns

        camera_root = row.get(slot_id)
        if isinstance(camera_root, dict):
            camera_root["frame_index"] = master_index
            camera_root["captured_at_ns"] = captured_at_ns

        track_root = row.get("tracks")
        if isinstance(track_root, dict):
            stream = track_root.get(slot_id)
            if isinstance(stream, dict):
                stream["frame_index"] = master_index
                tracks = stream.get("tracks")
                if isinstance(tracks, list):
                    for track in tracks:
                        if not isinstance(track, dict):
                            continue
                        track["frame_index"] = master_index
                        track["timestamp_ms"] = timestamp_ms
        output.append(row)
    return output


def evaluate_installed_scene_crossing(
    *,
    trace_dir: Path,
    ground_truth_path: Path,
    model_path: Path,
    fixed_feature_hz: float | None = None,
) -> dict[str, Any]:
    runtime_source_sha256 = source_bindings(scored_runtime_only=True)
    truth = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    if not isinstance(truth, Mapping):
        raise ValueError("installed Passage ground truth must be a JSON object")
    replay_report_binding = _require_replay_report_binding(
        trace_dir=trace_dir,
        truth=truth,
    )
    timing = _timing_report(truth)
    normalize_legacy = False
    evidence_scope = "reviewed-real shared-clock evaluation"
    if not timing.get("cross_camera_timing_usable"):
        if str(timing.get("mode")) != "legacy_normalized_position":
            raise ValueError(
                "joint installed runtime evaluation requires usable cross-camera timing "
                "or the explicit legacy normalized-position diagnostic contract"
            )
        normalize_legacy = True
        evidence_scope = (
            "development diagnostic only; legacy normalized frame position mapped to "
            "the inside-video master timeline"
        )
    tape, trace_bindings = _combined_recorded_runtime_tape(
        trace_dir=trace_dir,
        truth=truth,
        normalize_legacy_to_master=normalize_legacy,
    )
    runtime = SceneCrossingRuntime(
        checkpoint_path=model_path,
        run_id=str(truth.get("session_id", "installed-scene-crossing")),
    )
    score_trace: list[dict[str, Any]] = []
    last_sample_total = -1

    def capture_scores(_timestamp_ms: float, snapshot: Mapping[str, Any]) -> None:
        nonlocal last_sample_total
        sample_total = int(snapshot.get("sample_total", 0))
        latest = snapshot.get("latest_scores")
        if sample_total == last_sample_total or not isinstance(latest, Mapping):
            return
        last_sample_total = sample_total
        score_trace.append(dict(latest))

    advance_period_ms = (
        None if fixed_feature_hz is None else 1_000.0 / float(fixed_feature_hz)
    )
    snapshot = replay_runtime_tape(
        runtime,
        tape,
        on_advance=capture_scores,
        advance_period_ms=advance_period_ms,
    )
    events = settled_events_from_snapshot(
        snapshot,
        stream_id=str(truth.get("session_id", "installed-scene-crossing")),
    )
    require_stable_source_binding(runtime_source_sha256, scored_runtime_only=True)
    return {
        "schema_version": 1,
        "purpose": "Evaluate complete anonymous joint-scene Passage runtime on reviewed installed traces",
        "session_id": str(truth.get("session_id", "")),
        "evidence_scope": evidence_scope,
        "privacy": (
            "camera-local SFSORT boxes/confidence, bbox-normalized pose/missingness, "
            "association diagnostics, camera role and timing only"
        ),
        "timing": timing,
        "bindings": {
            "ground_truth": {
                "path": str(ground_truth_path),
                "sha256": sha256_file(ground_truth_path),
            },
            "model": {"path": str(model_path), "sha256": sha256_file(model_path)},
            "replay_report": replay_report_binding,
            "traces": trace_bindings,
            "runtime_source_sha256": runtime_source_sha256,
        },
        "runtime": {
            "mode": snapshot.get("mode"),
            "fixed_feature_hz": fixed_feature_hz,
            "thresholds": snapshot.get("thresholds"),
            "sample_total": snapshot.get("sample_total"),
            "inference_total": snapshot.get("inference_total"),
            "inference_seconds": snapshot.get("inference_seconds"),
            "pending_boundary_evidence": snapshot.get("pending_boundary_evidence", 0),
            "event_support_policy": snapshot.get("event_support_policy"),
            "support_deferred_total": snapshot.get("support_deferred_total", 0),
            "support_confirmed_total": snapshot.get("support_confirmed_total", 0),
            "support_expired_total": snapshot.get("support_expired_total", 0),
            "counterflow_confirmed_total": snapshot.get("counterflow_confirmed_total", 0),
            "recent_support_decisions": list(
                snapshot.get("recent_support_decisions") or ()
            ),
            "recent_support_edges": list(snapshot.get("recent_support_edges") or ()),
            "active_track_buffers": snapshot.get("active_track_buffers", 0),
            "emitted_event_diagnostics": list(snapshot.get("events") or ()),
        },
        "metrics": _score_settled_events(events, truth),
        "score_diagnostics": _scene_crossing_score_diagnostics(
            score_trace,
            truth=truth,
            thresholds=runtime.thresholds,
        ),
        "observation_diagnostics": _scene_crossing_observation_diagnostics(
            tape,
            truth=truth,
        ),
        "limits": [
            "Reviewed truth is joined only after the runtime emits anonymous events.",
            "No seed, epoch, threshold or model weight is selected from this installed-camera result.",
            (
                "This session is diagnostic-only because the legacy camera pair is aligned by normalized frame position, not capture-time synchronization."
                if normalize_legacy
                else "The ground-truth timing receipt permits cross-camera event scoring."
            ),
            "Events outside reviewed positive or hard-negative intervals remain explicitly unlabelled.",
        ],
    }


def _scene_crossing_score_diagnostics(
    scores: Sequence[Mapping[str, Any]],
    *,
    truth: Mapping[str, Any],
    thresholds: Sequence[Any],
) -> dict[str, Any]:
    """Summarize fixed-checkpoint scores around reviewed real intervals."""

    delay_ms = float(DECISION_DELAY_MS)

    def threshold(*, lane_index: int, direction: str) -> float:
        direction_index = 0 if direction == "entry" else 1
        if thresholds and isinstance(thresholds[0], Sequence) and not isinstance(
            thresholds[0], (str, bytes)
        ):
            return float(thresholds[lane_index][direction_index])
        # Legacy single-lane diagnostics used one threshold per direction.
        return float(thresholds[direction_index])

    def peak(
        *,
        direction: str,
        start_seconds: float,
        end_seconds: float,
    ) -> dict[str, Any] | None:
        key = f"{direction}_probability"
        start_ms = 1_000.0 * float(start_seconds) + delay_ms
        end_ms = 1_000.0 * float(end_seconds) + delay_ms
        candidates = [
            row
            for row in scores
            if start_ms - 1e-9 <= float(row["timestamp_ms"]) <= end_ms + 1e-9
        ]
        if not candidates:
            return None
        winner = max(candidates, key=lambda row: float(row[key]))
        result = {
            "score_timestamp_ms": float(winner["timestamp_ms"]),
            "evidence_timestamp_ms": round(
                float(winner["timestamp_ms"]) - delay_ms, 3
            ),
            "probability": float(winner[key]),
            "threshold": threshold(lane_index=0, direction=direction),
            "inside_people": int(winner["inside_people"]),
            "outside_people": int(winner["outside_people"]),
        }
        overflow_key = f"{direction}_overflow_probability"
        overflow_candidates = [row for row in candidates if overflow_key in row]
        if overflow_candidates:
            overflow_winner = max(
                overflow_candidates,
                key=lambda row: float(row[overflow_key]),
            )
            result["overflow_peak"] = {
                "score_timestamp_ms": float(overflow_winner["timestamp_ms"]),
                "evidence_timestamp_ms": round(
                    float(overflow_winner["timestamp_ms"]) - delay_ms, 3
                ),
                "probability": float(overflow_winner[overflow_key]),
                "threshold": threshold(lane_index=1, direction=direction),
                "inside_people": int(overflow_winner["inside_people"]),
                "outside_people": int(overflow_winner["outside_people"]),
            }
        return result

    truth_rows = []
    for event in truth.get("events", []):
        direction = str(event["direction"])
        truth_rows.append(
            {
                "event_id": str(event["event_id"]),
                "direction": direction,
                "peak": peak(
                    direction=direction,
                    start_seconds=float(event["start_seconds"]),
                    end_seconds=float(event["end_seconds"]),
                ),
            }
        )

    negative_rows = []
    for index, interval in enumerate(truth.get("hard_negative_intervals", [])):
        negative_rows.append(
            {
                "interval_index": index,
                "description": str(interval.get("description", "")),
                "entry_peak": peak(
                    direction="entry",
                    start_seconds=float(interval["start_seconds"]),
                    end_seconds=float(interval["end_seconds"]),
                ),
                "exit_peak": peak(
                    direction="exit",
                    start_seconds=float(interval["start_seconds"]),
                    end_seconds=float(interval["end_seconds"]),
                ),
            }
        )
    return {
        "evidence_scope": "diagnostic_only_fixed_checkpoint_scores",
        "decision_delay_ms": delay_ms,
        "truth_events": truth_rows,
        "hard_negative_intervals": negative_rows,
    }


def _scene_crossing_observation_diagnostics(
    tape: RuntimeTape,
    *,
    truth: Mapping[str, Any],
) -> dict[str, Any]:
    """Summarize anonymous person-stack observability around reviewed intervals."""

    def summarize(start_ms: float, end_ms: float) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for role in CAMERA_ROLES.values():
            samples = [
                sample
                for sample in tape.camera_samples
                if sample.camera_role == role
                and start_ms - 1e-9 <= sample.timestamp_ms <= end_ms + 1e-9
            ]
            observations = [
                row
                for row in tape.observations
                if str(row["camera_role"]) == role
                and start_ms - 1e-9 <= float(row["timestamp_ms"]) <= end_ms + 1e-9
            ]
            occupied_frames = {
                (str(row["slot_id"]), int(row["frame_index"])) for row in observations
            }
            counts: Counter[tuple[str, int]] = Counter(
                (str(row["slot_id"]), int(row["frame_index"])) for row in observations
            )
            result[role] = {
                "camera_samples": len(samples),
                "samples_with_people": len(occupied_frames),
                "max_people": max(counts.values(), default=0),
                "distinct_local_track_ids": sorted(
                    {int(row["local_track_id"]) for row in observations}
                ),
                "first_observation_ms": (
                    round(min(float(row["timestamp_ms"]) for row in observations), 3)
                    if observations
                    else None
                ),
                "last_observation_ms": (
                    round(max(float(row["timestamp_ms"]) for row in observations), 3)
                    if observations
                    else None
                ),
            }
        return result

    def interval_row(
        *,
        start_seconds: float,
        end_seconds: float,
    ) -> dict[str, Any]:
        start_ms = 1_000.0 * float(start_seconds)
        end_ms = 1_000.0 * float(end_seconds)
        return {
            "evidence_window": summarize(start_ms, end_ms),
            "delayed_score_window": summarize(
                start_ms + float(DECISION_DELAY_MS),
                end_ms + float(DECISION_DELAY_MS),
            ),
        }

    return {
        "evidence_scope": "diagnostic_only_anonymous_person_stack",
        "truth_events": [
            {
                "event_id": str(event["event_id"]),
                "direction": str(event["direction"]),
                **interval_row(
                    start_seconds=float(event["start_seconds"]),
                    end_seconds=float(event["end_seconds"]),
                ),
            }
            for event in truth.get("events", [])
        ],
        "hard_negative_intervals": [
            {
                "interval_index": index,
                "description": str(interval.get("description", "")),
                **interval_row(
                    start_seconds=float(interval["start_seconds"]),
                    end_seconds=float(interval["end_seconds"]),
                ),
            }
            for index, interval in enumerate(truth.get("hard_negative_intervals", []))
        ],
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dev.ps1 validate passage score-real",
        description=(
            "Score saved installed-camera lifecycle traces with an explicit Passage model checkpoint. "
            "Ground truth is joined only after runtime windows are reconstructed."
        ),
    )
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument("--model", type=Path)
    model_group.add_argument(
        "--scene-crossing-model",
        type=Path,
        help="evaluate a complete joint-scene runtime instead of lifecycle windows",
    )
    parser.add_argument(
        "--start-observe-seconds",
        type=float,
        help=(
            "override the checkpoint-bound elapsed target-track evidence before a start "
            "decision; omitted uses checkpoint timing (legacy checkpoints imply 1.0 s)"
        ),
    )
    parser.add_argument(
        "--fixed-feature-hz",
        type=float,
        help="evaluation-only fixed wall-clock advance rate for joint-scene replay",
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    if args.scene_crossing_model is not None:
        if args.start_observe_seconds is not None:
            parser.error("--start-observe-seconds applies only to --model lifecycle evaluation")
        report = evaluate_installed_scene_crossing(
            trace_dir=args.trace_dir,
            ground_truth_path=args.ground_truth,
            model_path=args.scene_crossing_model,
            fixed_feature_hz=args.fixed_feature_hz,
        )
    else:
        if args.fixed_feature_hz is not None:
            parser.error("--fixed-feature-hz applies only to --scene-crossing-model")
        if args.model is None:
            raise RuntimeError("installed lifecycle model was not resolved")
        report = evaluate_installed_traces(
            trace_dir=args.trace_dir,
            ground_truth_path=args.ground_truth,
            model_path=args.model,
            start_observe_seconds=args.start_observe_seconds,
        )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
