from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence
from .metrics import probability_metrics

from ..track_sequence import (
    DECISION_CONTEXT_DIM,
    DECISION_CONTEXT_FEATURES,
    PassageRoutedTrackGRU,
    PassageTrackGRU,
    TRACK_STEP_DIM,
    TRACK_STEP_FEATURES,
    passage_crossing_prediction,
    pack_decision_context,
)
from ..legacy.context_sequence import (
    CONTEXT_FUTURE_SECONDS,
    CONTEXT_HISTORY_SECONDS,
    CONTEXT_SAMPLE_HZ,
    CONTEXT_STEP_DIM,
    CONTEXT_STEP_FEATURES,
    PassageContextGRU,
    build_context_sequence,
    mask_context_sequence,
)
from ..legacy.context_residual import PassageContextResidualGRU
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

CAMERA_ROLES = {"A": "inside", "B": "outside"}
DEFAULT_SAMPLE_HZ = 10.0
DEFAULT_HISTORY_SECONDS = 5.0
DEFAULT_START_OBSERVE_SECONDS = 1.0
DEFAULT_MIN_SEQUENCE_STEPS = 2
DEFAULT_EVENT_SETTLEMENT_MS = 3_000.0

_FEATURE_INDEX = {name: index for index, name in enumerate(TRACK_STEP_FEATURES)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    PassageTrackGRU | PassageRoutedTrackGRU | PassageContextGRU | PassageContextResidualGRU,
    dict[str, Any],
]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("Passage checkpoint must be a mapping")
    schema_version = int(payload.get("schema_version", 0))
    if schema_version not in {2, 3, 4, 5}:
        raise ValueError(f"unsupported Passage checkpoint schema: {schema_version}")
    expected = {
        "input_dim": TRACK_STEP_DIM,
        "decision_context_dim": DECISION_CONTEXT_DIM,
        "decision_context_features": list(DECISION_CONTEXT_FEATURES),
        "classes": list(PassageTrackGRU.CLASS_NAMES),
        "features": list(TRACK_STEP_FEATURES),
    }
    mismatches = {
        key: {"expected": value, "actual": payload.get(key)}
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Passage checkpoint contract mismatch: {mismatches}")
    decision_head = str(payload.get("decision_head", ""))
    if decision_head not in PassageTrackGRU.SUPPORTED_DECISION_HEADS:
        raise ValueError(f"unsupported Passage checkpoint decision head: {decision_head!r}")
    hidden_size = int(payload.get("hidden_size", 0))
    if hidden_size < 1:
        raise ValueError("Passage checkpoint hidden_size must be positive")
    start_observe_seconds = float(
        payload.get("start_observe_seconds", DEFAULT_START_OBSERVE_SECONDS)
    )
    if not 0.1 <= start_observe_seconds <= DEFAULT_HISTORY_SECONDS:
        raise ValueError(
            "Passage checkpoint start_observe_seconds must be within "
            f"0.1..{DEFAULT_HISTORY_SECONDS}"
        )
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, Mapping):
        raise ValueError("Passage checkpoint is missing state_dict")
    model: PassageTrackGRU | PassageRoutedTrackGRU | PassageContextGRU | PassageContextResidualGRU
    if schema_version == 2:
        feature_mode = str(payload.get("feature_mode", "bbox_pose"))
        if feature_mode not in PassageTrackGRU.FEATURE_MODES:
            raise ValueError(f"unsupported Passage checkpoint feature mode: {feature_mode!r}")
        model = PassageTrackGRU(
            hidden_size=hidden_size,
            decision_head=decision_head,
            feature_mode=feature_mode,
        )
    elif schema_version == 5:
        route = payload.get("route")
        if not isinstance(route, Mapping):
            raise ValueError("Passage routed checkpoint is missing route metadata")
        route_expected = {
            "camera_role": PassageRoutedTrackGRU.ROUTE_CAMERA_ROLE,
            "boundary": PassageRoutedTrackGRU.ROUTE_BOUNDARY,
        }
        if payload.get("model_kind") != "routed_track_gru":
            raise ValueError("Passage schema-5 checkpoint must use routed_track_gru")
        route_mismatches = {
            key: {"expected": value, "actual": route.get(key)}
            for key, value in route_expected.items()
            if route.get(key) != value
        }
        threshold = float(
            route.get(
                "decision_threshold",
                PassageRoutedTrackGRU.DECISION_THRESHOLD,
            )
        )
        if not 0.0 < threshold < 1.0:
            raise ValueError("Passage routed decision threshold must be within (0, 1)")
        if route_mismatches:
            raise ValueError(
                "Passage routed checkpoint contract mismatch: "
                f"{route_mismatches}"
            )
        for key in ("base_model_sha256", "inside_start_model_sha256"):
            if len(str(payload.get(key, ""))) != 64:
                raise ValueError(f"Passage routed checkpoint is missing {key}")
        base_feature_mode = str(payload.get("base_feature_mode", "bbox_pose"))
        inside_start_feature_mode = str(
            payload.get("inside_start_feature_mode", "bbox_pose")
        )
        for name, value in (
            ("base_feature_mode", base_feature_mode),
            ("inside_start_feature_mode", inside_start_feature_mode),
        ):
            if value not in PassageTrackGRU.FEATURE_MODES:
                raise ValueError(f"unsupported Passage checkpoint {name}: {value!r}")
        model = PassageRoutedTrackGRU(
            hidden_size=hidden_size,
            decision_head=decision_head,
            base_feature_mode=base_feature_mode,
            inside_start_feature_mode=inside_start_feature_mode,
            inside_start_threshold=threshold,
        )
    else:
        context_expected = {
            "context_input_dim": CONTEXT_STEP_DIM,
            "context_features": list(CONTEXT_STEP_FEATURES),
            "context_sample_hz": CONTEXT_SAMPLE_HZ,
            "context_history_seconds": CONTEXT_HISTORY_SECONDS,
            "context_future_seconds": CONTEXT_FUTURE_SECONDS,
        }
        context_mismatches = {
            key: {"expected": value, "actual": payload.get(key)}
            for key, value in context_expected.items()
            if payload.get(key) != value
        }
        if context_mismatches:
            raise ValueError(
                f"Passage context checkpoint contract mismatch: {context_mismatches}"
            )
        context_mode = str(payload.get("context_mode", ""))
        if context_mode not in {"target_camera", "both"}:
            raise ValueError(f"unsupported Passage checkpoint context mode: {context_mode!r}")
        context_hidden_size = int(payload.get("context_hidden_size", 0))
        if context_hidden_size < 1:
            raise ValueError("Passage checkpoint context_hidden_size must be positive")
        if schema_version == 3:
            if payload.get("model_kind") != "track_context_gru":
                raise ValueError("Passage schema-3 checkpoint must use track_context_gru")
            model = PassageContextGRU(
                hidden_size=hidden_size,
                context_hidden_size=context_hidden_size,
                context_mode=context_mode,  # type: ignore[arg-type]
            )
        else:
            residual_expected = {
                "model_kind": "track_context_residual_gru",
                "context_architecture": "residual",
                "local_model_frozen": True,
            }
            residual_mismatches = {
                key: {"expected": value, "actual": payload.get(key)}
                for key, value in residual_expected.items()
                if payload.get(key) != value
            }
            if residual_mismatches:
                raise ValueError(
                    f"Passage residual checkpoint contract mismatch: {residual_mismatches}"
                )
            base_model_sha256 = str(payload.get("base_model_sha256", ""))
            if len(base_model_sha256) != 64:
                raise ValueError("Passage residual checkpoint is missing base_model_sha256")
            local_model = PassageTrackGRU(hidden_size=hidden_size, decision_head=decision_head)
            model = PassageContextResidualGRU(
                local_model,
                context_hidden_size=context_hidden_size,
                context_mode=context_mode,  # type: ignore[arg-type]
                residual_boundary_mode=str(payload.get("residual_boundary_mode", "both")),
                freeze_local=True,
            )
    model.load_state_dict(state_dict)
    model.eval()
    metadata = {key: value for key, value in payload.items() if key != "state_dict"}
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
    model: PassageTrackGRU | PassageRoutedTrackGRU | PassageContextGRU | PassageContextResidualGRU,
    context_tape: RuntimeTape | None = None,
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
        if isinstance(model, (PassageContextGRU, PassageContextResidualGRU)):
            if context_tape is None:
                raise ValueError("Passage context checkpoint requires synchronized camera context")
            context_sequences = [
                mask_context_sequence(
                    build_context_sequence(context_tape, window),
                    target_camera_role=window.camera_role,
                    mode=model.context_mode,
                )
                for window in windows
            ]
            context_lengths = torch.tensor(
                [len(sequence) for sequence in context_sequences], dtype=torch.long
            )
            context_padded = pad_sequence(context_sequences, batch_first=True)
            logits = model(
                padded,
                lengths,
                decision_context=context,
                context_sequences=context_padded,
                context_lengths=context_lengths,
            )
        else:
            context_sequences = []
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
                "context_steps": (
                    len(context_sequences[len(rows)]) if context_sequences else 0
                ),
                "feature_summary": _window_feature_summary(window.features),
                "prediction": int(prediction),
                "prediction_name": PassageTrackGRU.CLASS_NAMES[int(prediction)],
                "logits": [round(float(value), 6) for value in row_logits],
                "crossing_probability": round(float(row_probabilities[1]), 6),
            }
        )
    return rows


def _merge_runtime_tapes(tapes: Sequence[RuntimeTape]) -> RuntimeTape:
    observations = sorted(
        (row for tape in tapes for row in tape.observations),
        key=lambda row: (
            float(row["timestamp_ms"]),
            str(row["slot_id"]),
            int(row["local_track_id"]),
        ),
    )
    boundaries = sorted(
        (boundary for tape in tapes for boundary in tape.boundaries),
        key=lambda boundary: (
            boundary.timestamp_ms,
            boundary.slot_id,
            boundary.local_track_id,
        ),
    )
    camera_samples = sorted(
        (sample for tape in tapes for sample in tape.camera_samples),
        key=lambda sample: (sample.timestamp_ms, sample.slot_id, sample.frame_index),
    )
    return RuntimeTape(
        tuple(observations),
        tuple(boundaries),
        frozenset(key for tape in tapes for key in tape.censored_births),
        tuple(camera_samples),
    )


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
    positive_matches: list[str] = []
    wrong_direction_matches: list[str] = []
    for truth_event in truth.get("events", []):
        start_s = float(truth_event["start_seconds"])
        end_s = float(truth_event["end_seconds"])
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

    windows: list[LifecycleWindow] = []
    tapes: list[RuntimeTape] = []
    trace_bindings: dict[str, Any] = {}
    lifecycle_counters: dict[str, Any] = {}
    for slot_id, role in CAMERA_ROLES.items():
        trace_path = trace_dir / f"camera_{slot_id}.samples.jsonl.gz"
        if not trace_path.is_file():
            raise FileNotFoundError(f"missing installed Passage replay trace: {trace_path}")
        rows = _load_jsonl(trace_path)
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
            "sha256": _sha256(trace_path),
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
    context_tape: RuntimeTape | None = None
    if isinstance(model, (PassageContextGRU, PassageContextResidualGRU)):
        if not timing.get("cross_camera_timing_usable"):
            raise ValueError(
                "Passage context checkpoint requires reviewed capture-time cross-camera alignment"
            )
        context_tape = _merge_runtime_tapes(tapes)
    scored = _score_windows(windows, model=model, context_tape=context_tape)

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
                "sha256": _sha256(ground_truth_path),
            },
            "model": {
                "path": str(model_path),
                "sha256": _sha256(model_path),
                "metadata": checkpoint_metadata,
            },
            "traces": trace_bindings,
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


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dev.ps1 validate passage evaluate-installed",
        description=(
            "Score saved installed-camera lifecycle traces with an explicit Passage model checkpoint. "
            "Ground truth is joined only after runtime windows are reconstructed."
        ),
    )
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--start-observe-seconds",
        type=float,
        help=(
            "override the checkpoint-bound elapsed target-track evidence before a start "
            "decision; omitted uses checkpoint timing (legacy checkpoints imply 1.0 s)"
        ),
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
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
