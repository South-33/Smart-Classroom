"""Diagnosis-only probe for P065 event semantics around relational residual evidence.

This replays the already-consumed temporal-presence training population. It
keeps the closed source-pair plus anonymous-destination representation exactly
and appends only the frozen P065 four-channel entry/exit waveform in six causal
time bins. The question is whether the existing event evidence explains the
crossing-like route activity. It does not select a production threshold or
create events. Tracker IDs are routing keys only; numeric values never enter
learned features.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch
from torch import nn

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import build_curriculum
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import sha256_file, source_bindings
from pipeline.passage.training.train import DEFAULT_EVENT_ASSOCIATION_MS, _match_events_to_truth

from . import route_data


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/burst-explained-activity-waveform-diagnosis-v1-freeze-20261105.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/burst-explained-activity-waveform-diagnosis-v1-smoke-20261105.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/burst-explained-activity-waveform-diagnosis-v1-result-20261105.json"
ANTECEDENT = ROOT / "pipeline/passage/benchmark/receipts/burst-pairwise-destination-presence-diagnosis-v1-20261105.json"

TECHNICAL_SEED = 2026120401
CONSUMED_TRAIN_SEED = 2026120211
CONSUMED_MODEL_SEED = 2026120213
SOURCE_COUNTS = {
    "continuous_stream": 24,
    "dense_crowd": 96,
    "handoff_robustness": 8,
    "local_multiplicity": 144,
    "multi_crossing": 144,
    "tangential_edge_transfer": 16,
}
SOURCE_FPS = (15.0, 20.0, 30.0)
PATTERN_SELECTION = {
    "multi_crossing": ("triple_exit_close", "triple_exit_staggered"),
    "local_multiplicity": ("local_double_exit", "local_exit_single_confuser"),
}
PROTOCOL = {
    "consumed_train_seed": CONSUMED_TRAIN_SEED,
    "consumed_model_seed": CONSUMED_MODEL_SEED,
    "source_counts": SOURCE_COUNTS,
    "source_fps": SOURCE_FPS,
    "history_ms": 1500.0,
    "wait_ms": 1500.0,
    "max_residual_events_per_burst": 2,
    "fit_fraction": 0.8,
    "optimizer_steps": 400,
    "learning_rate": 0.02,
    "weight_decay": 0.02,
    "camera_role": "inside",
    "pair_token_indices": {
        "cx": 0,
        "cy": 1,
        "width": 2,
        "height": 3,
        "motion_usable": 68,
        "dx": 70,
        "dy": 71,
    },
    "pair_descriptor": (
        "overlap_fraction",
        "start_gap_fraction",
        "end_gap_fraction",
        "mean_center_distance",
        "min_center_distance",
        "mean_abs_dx_difference",
        "mean_abs_dy_difference",
        "mean_velocity_dot",
        "mean_min_speed",
        "mean_abs_width_difference",
        "mean_abs_height_difference",
        "mean_pair_center_x",
        "mean_pair_center_y",
        "final_third_overlap_fraction",
    ),
    "pair_aggregation": ("min", "mean", "max"),
    "destination_features": (
        "outside_birth_count",
        "outside_loss_count",
        "outside_birth_pre_anchor_count",
        "outside_birth_post_anchor_count",
        "nearest_birth_abs_gap_fraction",
        "earliest_post_birth_gap_fraction",
        "mean_birth_confidence",
        "max_birth_confidence",
        "mean_birth_height",
        "max_birth_height",
        "mean_abs_normalized_vx",
        "max_abs_normalized_vx",
    ),
    "waveform_time_bins": 6,
    "waveform_channels": (
        "entry_primary",
        "entry_overflow",
        "exit_primary",
        "exit_overflow",
    ),
    "waveform_aggregation": "mean_per_bin_plus_global_max",
    "diagnosis_go_signal": {
        "validation_auroc_min": 0.90,
        "dense_validation_auroc_min": 0.90,
        "multi_validation_auroc_min": 0.90,
        "strict_zero_fp_true_positive_min": 2,
    },
}

PAIR_DESCRIPTOR_DIM = len(PROTOCOL["pair_descriptor"])
SOURCE_FEATURE_DIM = 2 + PAIR_DESCRIPTOR_DIM * 3 + 3
DESTINATION_FEATURE_DIM = len(PROTOCOL["destination_features"])
WAVEFORM_FEATURE_DIM = int(PROTOCOL["waveform_time_bins"]) * 4 + 4
FEATURE_DIM = SOURCE_FEATURE_DIM + DESTINATION_FEATURE_DIM + WAVEFORM_FEATURE_DIM


@dataclass(slots=True)
class BurstRow:
    world_id: str
    family: str
    pattern: str
    timestamps_ms: torch.Tensor
    people: torch.Tensor
    people_mask: torch.Tensor
    routes: torch.Tensor
    endpoint_edges: tuple[tuple[Any, ...], ...]
    logits: torch.Tensor
    interval_starts_ms: torch.Tensor
    interval_ends_ms: torch.Tensor
    owner_meta: torch.Tensor
    count_targets: torch.Tensor
    supervision: torch.Tensor


def _selected_items(seed: int, counts: Mapping[str, int]) -> tuple[tuple[Any, ...], dict[str, int]]:
    items = build_curriculum(
        split="burst-event-set-train",
        counts=route_data._counts(counts),
        base_seed=int(seed),
    )
    selected: list[Any] = []
    pattern_counts: Counter[tuple[str, str]] = Counter()
    for item in items:
        family = str(item.family)
        pattern = str(getattr(item.world, "pattern", "unknown"))
        allowed = PATTERN_SELECTION.get(family)
        if allowed is not None and pattern not in allowed:
            continue
        pattern_counts[(family, pattern)] += 1
        selected.append(training._apply_source_fps_domain_randomization(item, SOURCE_FPS))
    for key, expected in {
        ("multi_crossing", "triple_exit_close"): 24,
        ("multi_crossing", "triple_exit_staggered"): 24,
        ("local_multiplicity", "local_double_exit"): 24,
        ("local_multiplicity", "local_exit_single_confuser"): 24,
    }.items():
        if int(pattern_counts.get(key, 0)) != expected:
            raise RuntimeError(
                f"consumed temporal-gate population changed: {key}="
                f"{pattern_counts.get(key, 0)} expected={expected}"
            )
    return tuple(selected), {
        f"{family}:{pattern}": int(count)
        for (family, pattern), count in sorted(pattern_counts.items())
    }


def _decoded_exit_peaks(
    example: training.SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> list[dict[str, Any]]:
    probabilities = torch.sigmoid(logits.detach().cpu()).tolist()
    decoders = tuple(
        live.SceneCrossingDecoder(thresholds[lane], peak_prominence=peak_prominence)
        for lane in range(len(thresholds))
    )
    peaks: list[dict[str, Any]] = []
    for timestamp_ms, scores in zip(example.timestamps_ms.tolist(), probabilities, strict=True):
        for lane_index, decoder in enumerate(decoders):
            lane_scores = tuple(float(row[lane_index]) for row in scores)
            for decoded in decoder.observe_probabilities(timestamp_ms, lane_scores):
                if decoded.direction == "exit":
                    peaks.append(
                        {
                            "lane": int(lane_index),
                            "evidence_ms": float(decoded.evidence_timestamp_ms),
                            "decision_ms": float(decoded.decision_timestamp_ms),
                        }
                    )
    return sorted(peaks, key=lambda row: (row["decision_ms"], row["evidence_ms"], row["lane"]))


def _bursts(peaks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    index = 0
    previous_right = -float("inf")
    while index < len(peaks):
        anchor = peaks[index]
        decision_ms = float(anchor["decision_ms"])
        evidence_ms = float(anchor["evidence_ms"])
        deadline_ms = decision_ms + float(PROTOCOL["wait_ms"])
        grouped = []
        while index < len(peaks) and float(peaks[index]["decision_ms"]) <= deadline_ms + 1e-9:
            grouped.append(peaks[index])
            index += 1
        left_ms = max(previous_right, evidence_ms - float(PROTOCOL["history_ms"]))
        right_ms = evidence_ms + float(PROTOCOL["wait_ms"])
        output.append(
            {
                "anchor_evidence_ms": evidence_ms,
                "anchor_decision_ms": decision_ms,
                "readout_ms": deadline_ms,
                "left_ms": left_ms,
                "right_ms": right_ms,
                "decoded_peak_count": len(grouped),
            }
        )
        previous_right = right_ms
    return output


def _burst_schedule(
    example: training.SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
    matched_exit_keys: frozenset[Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    bursts = _bursts(
        _decoded_exit_peaks(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
        )
    )
    physical_exits = sorted(
        (
            float(truth.timestamp_ms),
            truth.key in example.observable_event_keys,
            truth.key not in matched_exit_keys,
        )
        for truth in example.truth_events
        if truth.direction == "exit"
    )
    starts: list[float] = []
    ends: list[float] = []
    owner_meta: list[list[float]] = []
    counts: list[int] = []
    supervision: list[bool] = []
    overflow = 0
    max_events = int(PROTOCOL["max_residual_events_per_burst"])
    normalizer = float(PROTOCOL["history_ms"]) + float(PROTOCOL["wait_ms"])
    for burst in bursts:
        start = float(burst["left_ms"])
        end = float(burst["right_ms"])
        readout = float(burst["readout_ms"])
        physical = [row for row in physical_exits if start < row[0] <= end + 1e-9]
        supervised = all(observable for _value, observable, _residual in physical)
        residual = [value for value, observable, missed in physical if observable and missed]
        overflow += int(supervised and len(residual) > max_events)
        starts.append(start)
        ends.append(end)
        owner_meta.append(
            [
                (readout - float(burst["anchor_evidence_ms"])) / normalizer,
                max(1e-6, end - start) / normalizer,
                float(burst["decoded_peak_count"]) / max_events,
            ]
        )
        counts.append(min(len(residual), max_events))
        supervision.append(supervised)
    return (
        torch.tensor(starts, dtype=torch.float32),
        torch.tensor(ends, dtype=torch.float32),
        torch.tensor(owner_meta, dtype=torch.float32).reshape(-1, 3),
        torch.tensor(counts, dtype=torch.long),
        torch.tensor(supervision, dtype=torch.bool),
        int(overflow),
    )


@torch.inference_mode()
def _prepare_world(
    base: live.SceneCrossingDirectionalModel,
    world: route_data.RoutedWorld,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> tuple[BurstRow, int]:
    example = route_data._example(world)
    logits = training._logits_for_examples(base, [example], device=torch.device("cpu"))[0]
    baseline_events = training._events_for_logits(
        example,
        logits,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
    )
    exit_truths = [truth for truth in example.truth_events if truth.direction == "exit"]
    exit_events = [event for event in baseline_events if event.direction == "exit"]
    _pairs, _matched_events, matched_truth = _match_events_to_truth(
        exit_events,
        exit_truths,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    matched_exit_keys = frozenset(exit_truths[index].key for index in matched_truth)
    starts, ends, owner_meta, counts, supervision, overflow = _burst_schedule(
        example,
        logits,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
        matched_exit_keys=matched_exit_keys,
    )
    return (
        BurstRow(
            world_id=world.world_id,
            family=world.family,
            pattern=world.pattern,
            timestamps_ms=world.timestamps_ms.cpu(),
            people=world.people.cpu(),
            people_mask=world.people_mask.cpu(),
            routes=world.routes.cpu(),
            endpoint_edges=world.endpoint_edges,
            logits=logits.detach().cpu(),
            interval_starts_ms=starts,
            interval_ends_ms=ends,
            owner_meta=owner_meta,
            count_targets=counts,
            supervision=supervision,
        ),
        overflow,
    )


def _pair_descriptors(row: BurstRow, burst_index: int) -> tuple[int, list[torch.Tensor]]:
    camera = list(live.CAMERA_ROLES).index(str(PROTOCOL["camera_role"]))
    start = float(row.interval_starts_ms[burst_index])
    end = float(row.interval_ends_ms[burst_index])
    width_ms = max(1e-6, end - start)
    indices = (
        (row.timestamps_ms >= start - 1e-9)
        & (row.timestamps_ms <= end + 1e-9)
    ).nonzero(as_tuple=False).flatten().tolist()
    if not indices:
        return 0, []

    by_route: dict[int, list[tuple[int, torch.Tensor]]] = defaultdict(list)
    for time_index in indices:
        valid = row.people_mask[time_index, camera]
        route_ids = row.routes[time_index, camera]
        for slot in valid.nonzero(as_tuple=False).flatten().tolist():
            route_id = int(route_ids[slot].item())
            if route_id < 0:
                continue
            by_route[route_id].append((time_index, row.people[time_index, camera, slot].float()))

    if len(by_route) < 2:
        return len(by_route), []

    route_frame: dict[int, dict[int, torch.Tensor]] = {
        route: {time_index: token for time_index, token in values}
        for route, values in by_route.items()
    }
    descriptors: list[torch.Tensor] = []
    route_ids = sorted(by_route)
    total_frames = float(len(indices))
    index_set = set(indices)
    final_third_start = start + width_ms * (2.0 / 3.0)
    for left_index, left_route in enumerate(route_ids):
        left_frames = route_frame[left_route]
        for right_route in route_ids[left_index + 1 :]:
            right_frames = route_frame[right_route]
            shared = sorted(index_set.intersection(left_frames, right_frames))
            if not shared:
                continue
            geometry: list[tuple[float, ...]] = []
            final_shared = 0
            for time_index in shared:
                left = left_frames[time_index]
                right = right_frames[time_index]
                cx_diff = abs(float(left[0] - right[0]))
                cy_diff = abs(float(left[1] - right[1]))
                distance = math.hypot(cx_diff, cy_diff)
                usable = min(float(left[68]), float(right[68])) > 0.5
                if usable:
                    ldx, ldy = float(left[70]), float(left[71])
                    rdx, rdy = float(right[70]), float(right[71])
                    dx_diff = abs(ldx - rdx)
                    dy_diff = abs(ldy - rdy)
                    velocity_dot = ldx * rdx + ldy * rdy
                    min_speed = min(math.hypot(ldx, ldy), math.hypot(rdx, rdy))
                else:
                    dx_diff = dy_diff = velocity_dot = min_speed = 0.0
                geometry.append(
                    (
                        distance,
                        dx_diff,
                        dy_diff,
                        velocity_dot,
                        min_speed,
                        abs(float(left[2] - right[2])),
                        abs(float(left[3] - right[3])),
                        0.5 * float(left[0] + right[0]),
                        0.5 * float(left[1] + right[1]),
                    )
                )
                if float(row.timestamps_ms[time_index]) >= final_third_start - 1e-9:
                    final_shared += 1
            values = torch.tensor(geometry, dtype=torch.float32)
            left_times = [float(row.timestamps_ms[index]) for index in left_frames]
            right_times = [float(row.timestamps_ms[index]) for index in right_frames]
            descriptor = torch.tensor(
                [
                    len(shared) / total_frames,
                    abs(min(left_times) - min(right_times)) / width_ms,
                    abs(max(left_times) - max(right_times)) / width_ms,
                    float(values[:, 0].mean()),
                    float(values[:, 0].min()),
                    float(values[:, 1].mean()),
                    float(values[:, 2].mean()),
                    float(values[:, 3].mean()),
                    float(values[:, 4].mean()),
                    float(values[:, 5].mean()),
                    float(values[:, 6].mean()),
                    float(values[:, 7].mean()),
                    float(values[:, 8].mean()),
                    final_shared / total_frames,
                ],
                dtype=torch.float32,
            )
            descriptors.append(descriptor)
    return len(by_route), descriptors


def _source_feature(row: BurstRow, burst_index: int) -> torch.Tensor:
    route_count, descriptors = _pair_descriptors(row, burst_index)
    pair_count = len(descriptors)
    output: list[float] = [float(route_count), float(pair_count)]
    if descriptors:
        values = torch.stack(descriptors)
        output.extend(values.min(0).values.tolist())
        output.extend(values.mean(0).tolist())
        output.extend(values.max(0).values.tolist())
    else:
        output.extend([0.0] * (PAIR_DESCRIPTOR_DIM * 3))
    output.extend(row.owner_meta[burst_index].tolist())
    result = torch.tensor(output, dtype=torch.float32)
    if result.numel() != SOURCE_FEATURE_DIM or not torch.isfinite(result).all():
        raise RuntimeError(
            f"source pairwise feature contract changed: {result.numel()} != {SOURCE_FEATURE_DIM}"
        )
    return result


def _destination_feature(row: BurstRow, burst_index: int) -> torch.Tensor:
    start = float(row.interval_starts_ms[burst_index])
    end = float(row.interval_ends_ms[burst_index])
    anchor = end - float(PROTOCOL["wait_ms"])
    normalizer = float(PROTOCOL["history_ms"]) + float(PROTOCOL["wait_ms"])
    outside_births: list[Any] = []
    outside_losses = 0
    for timestamp_ms, edges in zip(
        row.timestamps_ms.tolist(), row.endpoint_edges, strict=True
    ):
        timestamp = float(timestamp_ms)
        if timestamp <= start + 1e-9 or timestamp > end + 1e-9:
            continue
        for edge in edges:
            if str(edge.camera_role) != "outside":
                continue
            if str(edge.kind) == "birth":
                outside_births.append(edge)
            elif str(edge.kind) == "loss":
                outside_losses += 1
    pre = [edge for edge in outside_births if float(edge.timestamp_ms) <= anchor + 1e-9]
    post = [edge for edge in outside_births if float(edge.timestamp_ms) > anchor + 1e-9]
    if outside_births:
        abs_gaps = [abs(float(edge.timestamp_ms) - anchor) / normalizer for edge in outside_births]
        confidences = [float(edge.snapshot.confidence) for edge in outside_births]
        heights = [float(edge.snapshot.height) for edge in outside_births]
        normalized_vx = [
            abs(float(edge.snapshot.vx_750)) / max(float(edge.snapshot.height), 0.05)
            for edge in outside_births
        ]
        nearest_gap = min(abs_gaps)
        mean_confidence = sum(confidences) / len(confidences)
        max_confidence = max(confidences)
        mean_height = sum(heights) / len(heights)
        max_height = max(heights)
        mean_abs_vx = sum(normalized_vx) / len(normalized_vx)
        max_abs_vx = max(normalized_vx)
    else:
        nearest_gap = mean_confidence = max_confidence = 0.0
        mean_height = max_height = mean_abs_vx = max_abs_vx = 0.0
    earliest_post_gap = (
        min((float(edge.timestamp_ms) - anchor) / float(PROTOCOL["wait_ms"]) for edge in post)
        if post
        else 1.0
    )
    result = torch.tensor(
        [
            float(len(outside_births)),
            float(outside_losses),
            float(len(pre)),
            float(len(post)),
            float(nearest_gap),
            float(earliest_post_gap),
            float(mean_confidence),
            float(max_confidence),
            float(mean_height),
            float(max_height),
            float(mean_abs_vx),
            float(max_abs_vx),
        ],
        dtype=torch.float32,
    )
    if result.numel() != DESTINATION_FEATURE_DIM or not torch.isfinite(result).all():
        raise RuntimeError(
            f"destination feature contract changed: {result.numel()} != {DESTINATION_FEATURE_DIM}"
        )
    return result


def _waveform_feature(row: BurstRow, burst_index: int) -> torch.Tensor:
    """Summarize only frozen P065 event semantics available by burst readout."""

    if row.logits.ndim != 3 or tuple(row.logits.shape[1:]) != (
        len(live.DIRECTIONS),
        len(live.EVENT_LANES),
    ):
        raise RuntimeError(f"unexpected P065 waveform shape: {tuple(row.logits.shape)}")
    start = float(row.interval_starts_ms[burst_index])
    end = float(row.interval_ends_ms[burst_index])
    width_ms = max(1e-6, end - start)
    indices = (
        (row.timestamps_ms >= start - 1e-9)
        & (row.timestamps_ms <= end + 1e-9)
    ).nonzero(as_tuple=False).flatten().tolist()
    if not indices:
        raise RuntimeError("P065 waveform burst contains no feature ticks")

    bins = int(PROTOCOL["waveform_time_bins"])
    by_bin: list[list[int]] = [[] for _ in range(bins)]
    for time_index in indices:
        fraction = (float(row.timestamps_ms[time_index]) - start) / width_ms
        bin_index = min(bins - 1, max(0, int(fraction * bins)))
        by_bin[bin_index].append(time_index)

    probabilities = torch.sigmoid(row.logits.float())
    output: list[float] = []
    for frame_indices in by_bin:
        if frame_indices:
            values = probabilities[frame_indices].reshape(len(frame_indices), -1)
            output.extend(values.mean(0).tolist())
        else:
            output.extend([0.0] * 4)
    selected = probabilities[indices].reshape(len(indices), -1)
    output.extend(selected.max(0).values.tolist())
    result = torch.tensor(output, dtype=torch.float32)
    if result.numel() != WAVEFORM_FEATURE_DIM or not torch.isfinite(result).all():
        raise RuntimeError(
            f"waveform feature contract changed: {result.numel()} != {WAVEFORM_FEATURE_DIM}"
        )
    return result


def _feature(row: BurstRow, burst_index: int) -> torch.Tensor:
    result = torch.cat(
        (
            _source_feature(row, burst_index),
            _destination_feature(row, burst_index),
            _waveform_feature(row, burst_index),
        )
    )
    if result.numel() != FEATURE_DIM or not torch.isfinite(result).all():
        raise RuntimeError(
            f"combined feature contract changed: {result.numel()} != {FEATURE_DIM}"
        )
    return result


def _feature_rows(rows: Sequence[BurstRow]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in rows:
        targets = (row.count_targets > 0).to(torch.long)
        for index, supervised in enumerate(row.supervision.tolist()):
            if not supervised:
                continue
            output.append(
                {
                    "world_id": row.world_id,
                    "family": row.family,
                    "pattern": row.pattern,
                    "burst_index": index,
                    "target": int(targets[index].item()),
                    "residual_count": int(row.count_targets[index].item()),
                    "features": _feature(row, index),
                }
            )
    return output


def _split(rows: Sequence[BurstRow]) -> tuple[list[BurstRow], list[BurstRow]]:
    groups: dict[tuple[str, str], list[BurstRow]] = defaultdict(list)
    for row in rows:
        if bool(row.supervision.any()):
            groups[(row.family, row.pattern)].append(row)
    fit: list[BurstRow] = []
    validation: list[BurstRow] = []
    fraction = 1.0 - float(PROTOCOL["fit_fraction"])
    for key in sorted(groups):
        ordered = sorted(groups[key], key=lambda row: hashlib.sha256(row.world_id.encode()).hexdigest())
        if len(ordered) == 1:
            fit.extend(ordered)
            continue
        count = max(1, min(len(ordered) - 1, int(round(len(ordered) * fraction))))
        validation.extend(ordered[:count])
        fit.extend(ordered[count:])
    return fit, validation


def _population(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result = {
        "supervised": len(rows),
        "positive": sum(int(row["target"]) for row in rows),
    }
    result["negative"] = int(result["supervised"] - result["positive"])
    return result


class LinearProbe(nn.Module):
    def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("mean", mean.float().clone())
        self.register_buffer("std", std.float().clone())
        self.linear = nn.Linear(FEATURE_DIM, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear((features - self.mean) / self.std).squeeze(-1)


def _fit(fit_rows: Sequence[Mapping[str, Any]]) -> tuple[LinearProbe, list[dict[str, float]]]:
    features = torch.stack([row["features"] for row in fit_rows])
    targets = torch.tensor([float(row["target"]) for row in fit_rows])
    mean = features.mean(0)
    std = features.std(0, unbiased=False).clamp_min(1e-4)
    torch.manual_seed(CONSUMED_MODEL_SEED)
    random.seed(CONSUMED_MODEL_SEED)
    model = LinearProbe(mean, std)
    positive = float(targets.sum())
    negative = float(len(targets) - positive)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(PROTOCOL["learning_rate"]),
        weight_decay=float(PROTOCOL["weight_decay"]),
    )
    pos_weight = torch.tensor([negative / positive])
    history: list[dict[str, float]] = []
    for step in range(int(PROTOCOL["optimizer_steps"]) + 1):
        logits = model(features)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
        if step in {0, 50, 100, 200, 400}:
            history.append({"step": float(step), "loss": float(loss.item())})
        if step == int(PROTOCOL["optimizer_steps"]):
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model, history


@torch.inference_mode()
def _score(model: LinearProbe, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    features = torch.stack([row["features"] for row in rows])
    scores = torch.sigmoid(model(features)).tolist()
    return [
        {
            "world_id": row["world_id"],
            "family": row["family"],
            "pattern": row["pattern"],
            "target": int(row["target"]),
            "score": float(score),
        }
        for row, score in zip(rows, scores, strict=True)
    ]


def _auc(rows: Sequence[Mapping[str, Any]]) -> float | None:
    positive = [float(row["score"]) for row in rows if int(row["target"]) == 1]
    negative = [float(row["score"]) for row in rows if int(row["target"]) == 0]
    if not positive or not negative:
        return None
    wins = ties = 0.0
    for left in positive:
        for right in negative:
            wins += left > right
            ties += left == right
    return (wins + 0.5 * ties) / (len(positive) * len(negative))


def _ranking_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    positives = sorted((float(row["score"]) for row in rows if int(row["target"]) == 1), reverse=True)
    negatives = sorted((float(row["score"]) for row in rows if int(row["target"]) == 0), reverse=True)
    max_negative = max(negatives) if negatives else -float("inf")
    strict_tp = sum(score > max_negative for score in positives)
    return {
        "auroc": _auc(rows),
        "positive": len(positives),
        "negative": len(negatives),
        "max_negative_score": None if not negatives else max_negative,
        "max_zero_fp_true_positives_strict": strict_tp,
        "positive_scores_desc": positives,
        "top_negative_scores_desc": negatives[:8],
    }


def _build_rows(
    base: live.SceneCrossingDirectionalModel,
    *,
    seed: int,
    counts: Mapping[str, int],
    prove_feature_parity: bool = False,
) -> tuple[list[BurstRow], int, dict[str, int]]:
    items, patterns = _selected_items(seed, counts)
    thresholds, peak_prominence = training._decoder_settings_from_checkpoint(SOURCE)
    rows: list[BurstRow] = []
    overflow = 0
    started = time.perf_counter()
    for index, item in enumerate(items, start=1):
        world = route_data._routed_world_for_item(
            item,
            prove_feature_parity=(prove_feature_parity and index == 1),
        )
        row, extra = _prepare_world(
            base,
            world,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
        )
        rows.append(row)
        overflow += extra
        if index % 16 == 0 or index == len(items):
            print(
                json.dumps(
                    {
                        "phase": "explained_activity_waveform_diagnosis_build",
                        "completed": index,
                        "total": len(items),
                        "seconds": round(time.perf_counter() - started, 3),
                    }
                ),
                flush=True,
            )
    return rows, overflow, patterns


def _technical_smoke() -> dict[str, Any]:
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    counts = {
        "continuous_stream": 4,
        "dense_crowd": 8,
        "handoff_robustness": 2,
        "local_multiplicity": 12,
        "multi_crossing": 12,
        "tangential_edge_transfer": 4,
    }
    items = build_curriculum(
        split="explained-activity-waveform-smoke",
        counts=route_data._counts(counts),
        base_seed=TECHNICAL_SEED,
    )
    selected = [
        training._apply_source_fps_domain_randomization(item, SOURCE_FPS)
        for item in items
        if PATTERN_SELECTION.get(str(item.family), (str(getattr(item.world, "pattern", "unknown")),))
        and (
            str(item.family) not in PATTERN_SELECTION
            or str(getattr(item.world, "pattern", "unknown")) in PATTERN_SELECTION[str(item.family)]
        )
    ][:3]
    if not selected:
        raise RuntimeError("explained-activity waveform smoke selected no worlds")
    thresholds, peak_prominence = training._decoder_settings_from_checkpoint(SOURCE)
    checks = []
    for index, item in enumerate(selected):
        world = route_data._routed_world_for_item(item, prove_feature_parity=(index == 0))
        row, _overflow = _prepare_world(base, world, thresholds=thresholds, peak_prominence=peak_prominence)
        renumbered = route_data._renumber_world(world)
        rerow, _ = _prepare_world(base, renumbered, thresholds=thresholds, peak_prominence=peak_prominence)
        original = _feature_rows([row])
        changed = _feature_rows([rerow])
        if len(original) != len(changed):
            raise RuntimeError("route renumbering changed supervised burst count")
        max_error = 0.0
        for left, right in zip(original, changed, strict=True):
            max_error = max(max_error, float((left["features"] - right["features"]).abs().max().item()))
        if max_error != 0.0:
            raise RuntimeError(f"numeric route IDs leaked into features: error={max_error}")
        checks.append({"world_id": world.world_id, "feature_rows": len(original), "route_id_invariance_max_error": max_error})
    result = {
        "schema_version": 1,
        "kind": "passage_burst_explained_activity_waveform_diagnosis_v1_smoke",
        "date": "2026-11-05",
        "seed": TECHNICAL_SEED,
        "source_p065_sha256": source_sha,
        "owner_sources": source_bindings(scored_runtime_only=True),
        "helper_sha256": sha256_file(Path(__file__)),
        "route_data_sha256": sha256_file(Path(route_data.__file__)),
        "checks": checks,
        "policy": (
            "Technical only. Proves production-feature parity, numeric route-ID invariance, "
            "and finite frozen-P065 waveform features; no scientific conclusion."
        ),
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _freeze_payload() -> dict[str, Any]:
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    helper_sha = sha256_file(Path(__file__))
    route_sha = sha256_file(Path(route_data.__file__))
    if smoke.get("helper_sha256") != helper_sha or smoke.get("route_data_sha256") != route_sha:
        raise RuntimeError("explained-activity waveform smoke does not bind current helper")
    antecedent = json.loads(ANTECEDENT.read_text(encoding="utf-8"))
    if antecedent.get("validation", {}).get("auroc") != 0.8956228956228957:
        raise RuntimeError("source-plus-destination antecedent changed")
    return {
        "schema_version": 1,
        "kind": "passage_burst_explained_activity_waveform_diagnosis_v1_freeze",
        "date": "2026-11-05",
        "status": "frozen_before_consumed_population_diagnosis",
        "diagnosis_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": (
            "Does the frozen six-bin P065 entry/exit waveform explain the remaining "
            "continuous/multi confusers when appended to the unchanged source-pair plus "
            "anonymous-destination representation?"
        ),
        "protocol": PROTOCOL,
        "helper_sha256": helper_sha,
        "route_data_sha256": route_sha,
        "technical_smoke_sha256": sha256_file(SMOKE),
        "antecedent_sha256": sha256_file(ANTECEDENT),
        "antecedent_validation_auroc": 0.8956228956228957,
        "antecedent_dense_auroc": 0.9272727272727272,
        "antecedent_multi_auroc": 0.9047619047619048,
        "antecedent_strict_zero_fp_true_positives": 1,
        "owner_sources": source_bindings(scored_runtime_only=True),
        "interpretation": {
            "go": (
                "Only authorizes a separately frozen fresh-seed explained-activity presence gate. "
                "It does not authorize events, holdout, reviewed-real scoring, or production integration."
            ),
            "stop": (
                "Close raw P065 waveform context as the missing event-semantic information path. "
                "Do not tune bins, waveform channels, source/destination descriptors, loss, split, "
                "or go signal on the consumed validation population."
            ),
        },
    }


def _run() -> dict[str, Any]:
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    for key, value in {
        "helper_sha256": sha256_file(Path(__file__)),
        "route_data_sha256": sha256_file(Path(route_data.__file__)),
        "owner_sources": source_bindings(scored_runtime_only=True),
    }.items():
        if freeze.get(key) != value:
            raise RuntimeError(f"explained-activity waveform diagnosis freeze mismatch: {key}")
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    with exclusive_heavy_job(ROOT, action="burst-explained-activity-waveform-diagnosis-v1"):
        rows, overflow, patterns = _build_rows(
            base,
            seed=CONSUMED_TRAIN_SEED,
            counts=SOURCE_COUNTS,
            prove_feature_parity=True,
        )
        fit_rows, validation_rows = _split(rows)
        fit_features = _feature_rows(fit_rows)
        validation_features = _feature_rows(validation_rows)
        all_features = _feature_rows(rows)
        population = _population(all_features)
        fit_population = _population(fit_features)
        validation_population = _population(validation_features)
        expected = {
            "population": {"supervised": 189, "positive": 51, "negative": 138},
            "fit": {"supervised": 151, "positive": 40, "negative": 111},
            "validation": {"supervised": 38, "positive": 11, "negative": 27},
        }
        if population != expected["population"] or fit_population != expected["fit"] or validation_population != expected["validation"]:
            raise RuntimeError(
                f"consumed temporal-gate population did not reproduce: {population=} {fit_population=} {validation_population=}"
            )
        if overflow != 0:
            raise RuntimeError(f"unexpected residual overflow: {overflow}")
        model, history = _fit(fit_features)
        scored = _score(model, validation_features)
        validation = _ranking_summary(scored)
        by_family = {
            family: _ranking_summary([row for row in scored if row["family"] == family])
            for family in sorted({str(row["family"]) for row in scored})
        }
        go = (
            validation["auroc"] is not None
            and float(validation["auroc"]) >= float(PROTOCOL["diagnosis_go_signal"]["validation_auroc_min"])
            and by_family.get("dense_crowd", {}).get("auroc") is not None
            and float(by_family["dense_crowd"]["auroc"])
            >= float(PROTOCOL["diagnosis_go_signal"]["dense_validation_auroc_min"])
            and by_family.get("multi_crossing", {}).get("auroc") is not None
            and float(by_family["multi_crossing"]["auroc"])
            >= float(PROTOCOL["diagnosis_go_signal"]["multi_validation_auroc_min"])
            and int(validation["max_zero_fp_true_positives_strict"])
            >= int(PROTOCOL["diagnosis_go_signal"]["strict_zero_fp_true_positive_min"])
        )
        extremes = sorted(scored, key=lambda row: float(row["score"]), reverse=True)[:12]
    result = {
        "schema_version": 1,
        "kind": "passage_burst_explained_activity_waveform_diagnosis_v1_result",
        "date": "2026-11-05",
        "decision": (
            "authorize_fresh_explained_activity_waveform_gate"
            if go
            else "close_explained_activity_waveform_direction"
        ),
        "diagnosis_only": True,
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "source_p065_sha256": source_sha,
        "protocol": PROTOCOL,
        "pattern_population": patterns,
        "population": population,
        "fit_population": fit_population,
        "validation_population": validation_population,
        "training_history": history,
        "validation": validation,
        "by_family": by_family,
        "validation_extremes": extremes,
        "antecedent_validation_auroc": 0.8956228956228957,
        "antecedent_dense_auroc": 0.9272727272727272,
        "antecedent_multi_auroc": 0.9047619047619048,
        "antecedent_strict_zero_fp_true_positives": 1,
        "auroc_delta_vs_antecedent": (
            None if validation["auroc"] is None else float(validation["auroc"]) - 0.8956228956228957
        ),
        "helper_sha256": sha256_file(Path(__file__)),
        "route_data_sha256": sha256_file(Path(route_data.__file__)),
        "policy": (
            "Consumed-seed representation diagnosis only. Source-pair and anonymous-destination "
            "features remain unchanged; the only new information is the frozen P065 entry/exit "
            "waveform available by burst readout. No cross-camera identity match, threshold, event, "
            "count, time, holdout, reviewed-real selection, or production change."
        ),
    }
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--technical-smoke", action="store_true")
    parser.add_argument("--freeze-payload", action="store_true")
    args = parser.parse_args(argv)
    lower_current_process_priority()
    if args.technical_smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True))
        return
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True))
        return
    result = _run()
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "population": result["population"],
                "validation": result["validation"],
                "auroc_delta_vs_antecedent": result["auroc_delta_vs_antecedent"],
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
