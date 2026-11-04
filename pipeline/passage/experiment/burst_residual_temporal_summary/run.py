"""Fresh synthetic gate for coarse anonymous residual-presence evidence.

Frozen P065 exit peaks own the same bounded bursts used by the rejected
additive residual work. This experiment emits no event and predicts no event
time. A linear classifier sees only six fixed temporal bins of anonymous
person geometry/motion moments plus three frozen owner scalars and asks whether
P065 missed at least one observable exit in the burst. No tracker ID, route
ID, actor identity, cross-camera identity, reviewed-real value, or dev-selected
representation enters the model.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import hashlib
import json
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
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import sha256_file, source_bindings
from pipeline.passage.training.train import DEFAULT_EVENT_ASSOCIATION_MS, _match_events_to_truth

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/burst-residual-temporal-presence-gate-v1-freeze-20261105.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/burst-residual-temporal-presence-gate-v1-smoke-20261105.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/burst-residual-temporal-presence-gate-v1-result-20261105.json"
REP_DIAG = ROOT / "pipeline/passage/benchmark/receipts/burst-residual-representation-diagnosis-20261104.json"
ASSIGNMENT_DIAG = ROOT / "pipeline/passage/benchmark/receipts/burst-residual-v4-assignment-failure-diagnosis-20261104.json"
SELECTIVE_V2 = ROOT / "pipeline/passage/benchmark/receipts/burst-selective-replacement-gate-v2-result-20261104.json"
TOKEN_V2 = ROOT / "pipeline/passage/benchmark/receipts/burst-residual-token-query-v2-result-20261104.json"
OWNER = ROOT / "pipeline/passage/benchmark/receipts/pre-settlement-burst-stratified-census-20261104.json"
SUPERSEDED_SMOKE = ROOT / "pipeline/passage/benchmark/receipts/burst-residual-temporal-summary-v1-smoke-20261105.json"

TECHNICAL_SEED = 2026120201
PROTOCOL = {
    "train_seed": 2026120211,
    "dev_seed": 2026120212,
    "model_seed": 2026120213,
    "train_source_counts": {
        "multi_crossing": 144, "continuous_stream": 24, "local_multiplicity": 144,
        "handoff_robustness": 8, "dense_crowd": 96, "tangential_edge_transfer": 16,
    },
    "dev_source_counts": {
        "multi_crossing": 72, "continuous_stream": 24, "local_multiplicity": 72,
        "handoff_robustness": 8, "dense_crowd": 64, "tangential_edge_transfer": 16,
    },
    "source_fps": (15.0, 20.0, 30.0),
    "history_ms": 1500.0,
    "wait_ms": 1500.0,
    "max_residual_events_per_burst": 2,
    "time_bins": 6,
    "person_feature_indices": (0, 1, 2, 3, 70, 71, 72, 73),
    "fit_fraction": 0.8,
    "optimizer_steps": 400,
    "learning_rate": 0.02,
    "weight_decay": 0.02,
    "validation_false_positive_max": 0,
    "validation_true_positive_min": 2,
    "dataset_workers": 2,
    "cache_scale": 1e-9,
}
PATTERN_SELECTION = {
    "multi_crossing": ("triple_exit_close", "triple_exit_staggered"),
    "local_multiplicity": ("local_double_exit", "local_exit_single_confuser"),
}
# Keep the earlier selective-gate population floor exactly. A fresh population
# that does not satisfy it stops before independent-dev scoring.
POPULATION_GATE = {
    "train_supervised_min": 120, "train_positive_min": 24,
    "fit_positive_min": 16, "fit_negative_min": 60,
    "validation_positive_min": 4, "validation_negative_min": 12,
    "dev_supervised_min": 80, "dev_positive_min": 12,
    "dev_multi_positive_min": 10, "dev_triple_close_positive_min": 6,
    "overflow_bursts_max": 0,
}
# Keep the earlier selective-gate precision/recall bar exactly.
ACCEPTANCE = {
    "overall_precision_min": 0.95, "overall_false_positive_max": 1,
    "overall_recall_min": 0.40, "multi_recall_min": 0.45,
    "triple_close_recall_min": 0.50,
    "dense_false_positive_max": 0, "continuous_false_positive_max": 0,
    "local_false_positive_max": 0, "handoff_false_positive_max": 0,
    "tangential_false_positive_max": 0,
    "failure": (
        "Reject before event assignment, runtime integration, or holdout. Do not tune the "
        "threshold, temporal bins, feature set, loss weighting, family counts, burst owner, "
        "population gates, or consumed seeds on independent dev."
    ),
}
FEATURE_DIM = (
    int(PROTOCOL["time_bins"])
    * len(live.CAMERA_ROLES)
    * (2 + len(PROTOCOL["person_feature_indices"]))
    + 3
)


@dataclass(slots=True)
class BurstExample:
    example: training.SceneCrossingExample
    pattern: str


@dataclass(slots=True)
class BurstRow:
    world_id: str
    family: str
    pattern: str
    people: torch.Tensor
    mask: torch.Tensor
    timestamps_ms: torch.Tensor
    interval_starts_ms: torch.Tensor
    interval_ends_ms: torch.Tensor
    readout_ms: torch.Tensor
    owner_meta: torch.Tensor
    count_targets: torch.Tensor
    supervision: torch.Tensor


def _counts(values: Mapping[str, int]) -> CurriculumCounts:
    return CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        multi_crossing=int(values["multi_crossing"]),
        continuous_stream=int(values["continuous_stream"]),
        local_multiplicity=int(values["local_multiplicity"]),
        handoff_robustness=int(values["handoff_robustness"]),
        dense_crowd=int(values["dense_crowd"]),
        tangential_edge_transfer=int(values["tangential_edge_transfer"]),
    )


def _selected_items(prefix: str, *, seed: int) -> tuple[tuple[Any, ...], dict[str, int]]:
    values = PROTOCOL[f"{prefix}_source_counts"]
    items = build_curriculum(
        split=f"burst-event-set-{prefix}",
        counts=_counts(values),
        base_seed=int(seed),
    )
    selected = []
    pattern_counts = Counter()
    for item in items:
        family = str(item.family)
        pattern = str(getattr(item.world, "pattern", "unknown"))
        allowed = PATTERN_SELECTION.get(family)
        if allowed is not None and pattern not in allowed:
            continue
        pattern_counts[(family, pattern)] += 1
        selected.append(
            training._apply_source_fps_domain_randomization(item, PROTOCOL["source_fps"])
        )
    multiplier = 2 if prefix == "train" else 1
    for key, expected in {
        ("multi_crossing", "triple_exit_close"): 12 * multiplier,
        ("multi_crossing", "triple_exit_staggered"): 12 * multiplier,
        ("local_multiplicity", "local_double_exit"): 12 * multiplier,
        ("local_multiplicity", "local_exit_single_confuser"): 12 * multiplier,
    }.items():
        if int(pattern_counts.get(key, 0)) != expected:
            raise RuntimeError(
                f"source pattern population changed: {key}="
                f"{pattern_counts.get(key, 0)} expected={expected}"
            )
    return tuple(selected), {
        f"{family}:{pattern}": int(count)
        for (family, pattern), count in sorted(pattern_counts.items())
    }


def _cached_examples_for_items(
    *, split: str, seed: int, counts: Mapping[str, int], items: Sequence[Any]
) -> list[BurstExample]:
    examples = training.build_examples(
        split=str(split),
        scale=float(PROTOCOL["cache_scale"]),
        seed=int(seed),
        multi_crossing=int(counts["multi_crossing"]),
        continuous_stream=int(counts["continuous_stream"]),
        local_multiplicity=int(counts["local_multiplicity"]),
        handoff_robustness=int(counts["handoff_robustness"]),
        dense_crowd=int(counts["dense_crowd"]),
        tangential_edge_transfer=int(counts["tangential_edge_transfer"]),
        dataset_workers=int(PROTOCOL["dataset_workers"]),
        source_fps_values=PROTOCOL["source_fps"],
    )
    by_world = {example.world_id: example for example in examples}
    output = []
    for item in items:
        world_id = str(item.world.world_id)
        if world_id not in by_world:
            raise RuntimeError(f"cached temporal-gate example missing selected world: {world_id}")
        output.append(
            BurstExample(
                by_world[world_id],
                str(getattr(item.world, "pattern", "unknown")),
            )
        )
    return output


def _cached_selected_examples(prefix: str) -> tuple[list[BurstExample], dict[str, int]]:
    seed = int(PROTOCOL[f"{prefix}_seed"])
    items, pattern_population = _selected_items(prefix, seed=seed)
    return (
        _cached_examples_for_items(
            split=f"burst-event-set-{prefix}",
            seed=seed,
            counts=PROTOCOL[f"{prefix}_source_counts"],
            items=items,
        ),
        pattern_population,
    )


def _decoded_exit_peaks(
    example: training.SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds,
    peak_prominence: float,
) -> list[dict[str, Any]]:
    probabilities = torch.sigmoid(logits.detach().cpu()).tolist()
    decoders = tuple(
        live.SceneCrossingDecoder(thresholds[lane], peak_prominence=peak_prominence)
        for lane in range(len(thresholds))
    )
    peaks = []
    for timestamp_ms, scores in zip(
        example.timestamps_ms.tolist(), probabilities, strict=True
    ):
        for lane_index, decoder in enumerate(decoders):
            lane_scores = tuple(float(row[lane_index]) for row in scores)
            for decoded in decoder.observe_probabilities(timestamp_ms, lane_scores):
                if decoded.direction == "exit":
                    peaks.append(
                        {
                            "lane": lane_index,
                            "evidence_ms": float(decoded.evidence_timestamp_ms),
                            "decision_ms": float(decoded.decision_timestamp_ms),
                        }
                    )
    return sorted(
        peaks,
        key=lambda row: (row["decision_ms"], row["evidence_ms"], row["lane"]),
    )


def _bursts(peaks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output = []
    index = 0
    previous_right = -float("inf")
    while index < len(peaks):
        anchor = peaks[index]
        decision_ms = float(anchor["decision_ms"])
        evidence_ms = float(anchor["evidence_ms"])
        deadline_ms = decision_ms + float(PROTOCOL["wait_ms"])
        grouped = []
        while (
            index < len(peaks)
            and float(peaks[index]["decision_ms"]) <= deadline_ms + 1e-9
        ):
            grouped.append(peaks[index])
            index += 1
        left_ms = max(
            previous_right,
            evidence_ms - float(PROTOCOL["history_ms"]),
        )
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
    thresholds,
    peak_prominence: float,
    matched_exit_keys: frozenset[Any],
):
    timestamps = [float(value) for value in example.timestamps_ms.tolist()]
    if len(timestamps) < 2:
        raise RuntimeError("temporal gate example has fewer than two feature ticks")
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
    starts, ends, readouts, owner_meta, counts, supervision = [], [], [], [], [], []
    overflow = 0
    max_events = int(PROTOCOL["max_residual_events_per_burst"])
    normalizer = float(PROTOCOL["history_ms"]) + float(PROTOCOL["wait_ms"])
    for burst in bursts:
        start = float(burst["left_ms"])
        end = float(burst["right_ms"])
        readout = float(burst["readout_ms"])
        if end > readout + 1e-6:
            raise RuntimeError("burst feature interval extends beyond causal readout")
        physical = [
            row for row in physical_exits if start < row[0] <= end + 1e-9
        ]
        supervised = all(observable for _value, observable, _residual in physical)
        residual = [
            value
            for value, observable, missed in physical
            if observable and missed
        ]
        overflow += int(supervised and len(residual) > max_events)
        starts.append(start)
        ends.append(end)
        readouts.append(readout)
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
        torch.tensor(readouts, dtype=torch.float32),
        torch.tensor(owner_meta, dtype=torch.float32).reshape(-1, 3),
        torch.tensor(counts, dtype=torch.long),
        torch.tensor(supervision, dtype=torch.bool),
        overflow,
    )


@torch.inference_mode()
def _prepare_one(
    base: live.SceneCrossingDirectionalModel,
    wrapped: BurstExample,
    *,
    thresholds,
    peak_prominence: float,
) -> tuple[BurstRow, int]:
    example = wrapped.example
    logits = training._logits_for_examples(
        base, [example], device=torch.device("cpu")
    )[0]
    baseline_events = training._events_for_logits(
        example,
        logits,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
    )
    exit_truths = [
        truth for truth in example.truth_events if truth.direction == "exit"
    ]
    exit_events = [event for event in baseline_events if event.direction == "exit"]
    _pairs, _matched_events, matched_truth = _match_events_to_truth(
        exit_events,
        exit_truths,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    matched_exit_keys = frozenset(
        exit_truths[index].key for index in matched_truth
    )
    starts, ends, readouts, owner_meta, counts, supervision, overflow = (
        _burst_schedule(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
            matched_exit_keys=matched_exit_keys,
        )
    )
    return (
        BurstRow(
            world_id=example.world_id,
            family=example.family,
            pattern=wrapped.pattern,
            people=example.people.cpu(),
            mask=example.people_mask.cpu(),
            timestamps_ms=example.timestamps_ms.cpu(),
            interval_starts_ms=starts,
            interval_ends_ms=ends,
            readout_ms=readouts,
            owner_meta=owner_meta,
            count_targets=counts,
            supervision=supervision,
        ),
        int(overflow),
    )


@torch.inference_mode()
def _build_prepared(
    prefix: str,
    base: live.SceneCrossingDirectionalModel,
) -> tuple[list[BurstRow], int, dict[str, int]]:
    wrapped, pattern_population = _cached_selected_examples(prefix)
    thresholds, peak_prominence = training._decoder_settings_from_checkpoint(SOURCE)
    output, overflow = [], 0
    started = time.perf_counter()
    for index, row in enumerate(wrapped, start=1):
        prepared, extra = _prepare_one(
            base,
            row,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
        )
        output.append(prepared)
        overflow += extra
        if index % 16 == 0 or index == len(wrapped):
            print(
                json.dumps(
                    {
                        "phase": f"temporal_presence_{prefix}_prepare",
                        "completed": index,
                        "total": len(wrapped),
                        "seconds": round(time.perf_counter() - started, 3),
                    }
                ),
                flush=True,
            )
    return output, overflow, pattern_population


def _target(row: BurstRow) -> torch.Tensor:
    return (row.count_targets > 0).to(torch.float32)


def _gate_population(
    rows: Sequence[BurstRow],
    overflow: int = 0,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "worlds": len(rows),
        "supervised": 0,
        "positive": 0,
        "negative": 0,
        "overflow_bursts": int(overflow),
        "by_family": {},
        "by_pattern": {},
    }
    for group, accessor in (
        ("by_family", lambda row: row.family),
        ("by_pattern", lambda row: row.pattern),
    ):
        for name in sorted({accessor(row) for row in rows}):
            supervised = positive = 0
            for row in rows:
                if accessor(row) != name:
                    continue
                supervised += int(row.supervision.sum())
                positive += int(((_target(row) > 0.5) & row.supervision).sum())
            result[group][name] = {
                "supervised": supervised,
                "positive": positive,
                "negative": supervised - positive,
            }
    for row in rows:
        result["supervised"] += int(row.supervision.sum())
        result["positive"] += int(((_target(row) > 0.5) & row.supervision).sum())
    result["negative"] = int(result["supervised"] - result["positive"])
    return result


def _gate_split(
    rows: Sequence[BurstRow],
) -> tuple[list[BurstRow], list[BurstRow]]:
    groups: dict[tuple[str, str], list[BurstRow]] = defaultdict(list)
    for row in rows:
        if bool(row.supervision.any()):
            groups[(row.family, row.pattern)].append(row)
    fit, validation = [], []
    fraction = 1.0 - float(PROTOCOL["fit_fraction"])
    for key in sorted(groups):
        ordered = sorted(
            groups[key],
            key=lambda row: hashlib.sha256(row.world_id.encode()).hexdigest(),
        )
        if len(ordered) == 1:
            fit.extend(ordered)
            continue
        count = max(
            1,
            min(len(ordered) - 1, int(round(len(ordered) * fraction))),
        )
        validation.extend(ordered[:count])
        fit.extend(ordered[count:])
    if not fit or not validation:
        raise RuntimeError("temporal gate split produced an empty partition")
    return fit, validation


def _require_population(
    *,
    train: Mapping[str, Any],
    fit: Mapping[str, Any] | None = None,
    validation: Mapping[str, Any] | None = None,
    dev: Mapping[str, Any] | None = None,
) -> None:
    checks = {
        "train_supervised": int(train["supervised"])
        >= int(POPULATION_GATE["train_supervised_min"]),
        "train_positive": int(train["positive"])
        >= int(POPULATION_GATE["train_positive_min"]),
        "overflow": int(train["overflow_bursts"])
        <= int(POPULATION_GATE["overflow_bursts_max"]),
    }
    if fit is not None and validation is not None:
        checks.update(
            {
                "fit_positive": int(fit["positive"])
                >= int(POPULATION_GATE["fit_positive_min"]),
                "fit_negative": int(fit["negative"])
                >= int(POPULATION_GATE["fit_negative_min"]),
                "validation_positive": int(validation["positive"])
                >= int(POPULATION_GATE["validation_positive_min"]),
                "validation_negative": int(validation["negative"])
                >= int(POPULATION_GATE["validation_negative_min"]),
            }
        )
    if dev is not None:
        checks.update(
            {
                "dev_supervised": int(dev["supervised"])
                >= int(POPULATION_GATE["dev_supervised_min"]),
                "dev_positive": int(dev["positive"])
                >= int(POPULATION_GATE["dev_positive_min"]),
                "dev_multi_positive": int(
                    dev["by_family"].get("multi_crossing", {}).get("positive", 0)
                )
                >= int(POPULATION_GATE["dev_multi_positive_min"]),
                "dev_triple_close_positive": int(
                    dev["by_pattern"]
                    .get("triple_exit_close", {})
                    .get("positive", 0)
                )
                >= int(POPULATION_GATE["dev_triple_close_positive_min"]),
                "dev_overflow": int(dev["overflow_bursts"])
                <= int(POPULATION_GATE["overflow_bursts_max"]),
            }
        )
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"temporal presence population gate failed: {failed}")


def _temporal_summary(row: BurstRow, burst_index: int) -> torch.Tensor:
    bins = int(PROTOCOL["time_bins"])
    feature_indices = tuple(
        int(value) for value in PROTOCOL["person_feature_indices"]
    )
    start = float(row.interval_starts_ms[burst_index])
    end = float(row.interval_ends_ms[burst_index])
    width = max(1e-6, end - start)
    time_indices = (
        (row.timestamps_ms >= start - 1e-9)
        & (row.timestamps_ms <= end + 1e-9)
    ).nonzero(as_tuple=False).flatten().tolist()
    by_bin: list[list[int]] = [[] for _ in range(bins)]
    for time_index in time_indices:
        slot = min(
            bins - 1,
            max(
                0,
                int(
                    (
                        (float(row.timestamps_ms[time_index]) - start)
                        / width
                    )
                    * bins
                ),
            ),
        )
        by_bin[slot].append(time_index)
    output: list[float] = []
    for frame_indices in by_bin:
        for camera in range(len(live.CAMERA_ROLES)):
            frame_rows = []
            for time_index in frame_indices:
                valid = row.mask[time_index, camera]
                if bool(valid.any()):
                    people = row.people[time_index, camera][valid][
                        :, feature_indices
                    ].float()
                    frame_rows.append(
                        torch.tensor(
                            [float(len(people)), *people.mean(0).tolist()]
                        )
                    )
                else:
                    frame_rows.append(torch.zeros(1 + len(feature_indices)))
            if frame_rows:
                values = torch.stack(frame_rows)
                output.extend(values.mean(0).tolist())
                output.append(float(values[:, 0].max()))
            else:
                output.extend([0.0] * (2 + len(feature_indices)))
    output.extend(row.owner_meta[burst_index].tolist())
    result = torch.tensor(output, dtype=torch.float32)
    if result.numel() != FEATURE_DIM:
        raise RuntimeError(
            f"temporal summary width changed: {result.numel()} != {FEATURE_DIM}"
        )
    return result


def _feature_rows(rows: Sequence[BurstRow]) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        target = _target(row)
        for index, supervised in enumerate(row.supervision.tolist()):
            if not supervised:
                continue
            output.append(
                {
                    "world_id": row.world_id,
                    "family": row.family,
                    "pattern": row.pattern,
                    "burst_index": index,
                    "target": int(target[index].item()),
                    "residual_count": int(row.count_targets[index].item()),
                    "features": _temporal_summary(row, index),
                }
            )
    return output


class TemporalPresenceGate(nn.Module):
    def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("mean", mean.clone().float())
        self.register_buffer("std", std.clone().float())
        self.linear = nn.Linear(FEATURE_DIM, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear((features - self.mean) / self.std).squeeze(-1)


def _fit_gate(
    fit_rows: Sequence[Mapping[str, Any]],
) -> tuple[TemporalPresenceGate, list[dict[str, float]]]:
    features = torch.stack([row["features"] for row in fit_rows])
    targets = torch.tensor([float(row["target"]) for row in fit_rows])
    mean = features.mean(0)
    std = features.std(0, unbiased=False).clamp_min(1e-4)
    torch.manual_seed(int(PROTOCOL["model_seed"]))
    random.seed(int(PROTOCOL["model_seed"]))
    model = TemporalPresenceGate(mean, std)
    positive = float(targets.sum())
    negative = float(len(targets) - positive)
    if positive <= 0 or negative <= 0:
        raise RuntimeError("fit population lacks one class")
    pos_weight = torch.tensor([negative / positive])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(PROTOCOL["learning_rate"]),
        weight_decay=float(PROTOCOL["weight_decay"]),
    )
    history = []
    for step in range(int(PROTOCOL["optimizer_steps"]) + 1):
        logits = model(features)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=pos_weight,
        )
        if step in {0, 50, 100, 200, int(PROTOCOL["optimizer_steps"])}:
            history.append({"step": step, "loss": float(loss.detach())})
        if step == int(PROTOCOL["optimizer_steps"]):
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval(), history


@torch.inference_mode()
def _scores(
    model: TemporalPresenceGate,
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        score = float(torch.sigmoid(model(row["features"].unsqueeze(0)))[0])
        output.append(
            {key: value for key, value in row.items() if key != "features"}
            | {"score": score}
        )
    return output


def _classification_metrics(
    rows: Sequence[Mapping[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for row in rows:
        predicted = float(row["score"]) >= float(threshold)
        target = bool(row["target"])
        if predicted and target:
            tp += 1
        elif predicted:
            fp += 1
        elif target:
            fn += 1
        else:
            tn += 1
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
        "predicted_positive": tp + fp,
        "positive": tp + fn,
        "negative": fp + tn,
    }


def _select_validation_threshold(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[float, dict[str, Any]]:
    valid = []
    for threshold in sorted(
        {float(row["score"]) for row in rows},
        reverse=True,
    ):
        metrics = _classification_metrics(rows, threshold)
        if (
            metrics["fp"] <= int(PROTOCOL["validation_false_positive_max"])
            and metrics["tp"] >= int(PROTOCOL["validation_true_positive_min"])
        ):
            valid.append((float(metrics["recall"]), threshold, metrics))
    if not valid:
        raise RuntimeError(
            "validation has no zero-FP threshold with required true positives"
        )
    _recall, threshold, metrics = max(valid, key=lambda row: (row[0], row[1]))
    return threshold, metrics


def _group_metrics(
    rows: Sequence[Mapping[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    result = {
        "overall": _classification_metrics(rows, threshold),
        "by_family": {},
        "by_pattern": {},
    }
    for family in sorted({str(row["family"]) for row in rows}):
        result["by_family"][family] = _classification_metrics(
            [row for row in rows if row["family"] == family],
            threshold,
        )
    for pattern in sorted({str(row["pattern"]) for row in rows}):
        result["by_pattern"][pattern] = _classification_metrics(
            [row for row in rows if row["pattern"] == pattern],
            threshold,
        )
    return result


def _accept(metrics: Mapping[str, Any]) -> dict[str, Any]:
    overall = metrics["overall"]
    multi = metrics["by_family"].get("multi_crossing", {})
    triple = metrics["by_pattern"].get("triple_exit_close", {})
    checks = {
        "overall_precision": float(overall.get("precision", 0.0))
        >= float(ACCEPTANCE["overall_precision_min"]),
        "overall_false_positive": int(overall.get("fp", 0))
        <= int(ACCEPTANCE["overall_false_positive_max"]),
        "overall_recall": float(overall.get("recall", 0.0))
        >= float(ACCEPTANCE["overall_recall_min"]),
        "multi_recall": float(multi.get("recall", 0.0))
        >= float(ACCEPTANCE["multi_recall_min"]),
        "triple_close_recall": float(triple.get("recall", 0.0))
        >= float(ACCEPTANCE["triple_close_recall_min"]),
    }
    for family, key in (
        ("dense_crowd", "dense_false_positive_max"),
        ("continuous_stream", "continuous_false_positive_max"),
        ("local_multiplicity", "local_false_positive_max"),
        ("handoff_robustness", "handoff_false_positive_max"),
        ("tangential_edge_transfer", "tangential_false_positive_max"),
    ):
        checks[f"{family}_false_positive"] = int(
            metrics["by_family"].get(family, {}).get("fp", 0)
        ) <= int(ACCEPTANCE[key])
    return {"pass": all(checks.values()), "checks": checks}


def _auc(rows: Sequence[Mapping[str, Any]]) -> float | None:
    positive = [float(row["score"]) for row in rows if row["target"]]
    negative = [float(row["score"]) for row in rows if not row["target"]]
    if not positive or not negative:
        return None
    wins = sum(
        1.0 if p > n else 0.5 if p == n else 0.0
        for p in positive
        for n in negative
    )
    return wins / (len(positive) * len(negative))


def _model_payload(model: TemporalPresenceGate) -> dict[str, Any]:
    return {
        "mean": [float(value) for value in model.mean.tolist()],
        "std": [float(value) for value in model.std.tolist()],
        "weight": [
            float(value) for value in model.linear.weight[0].detach().tolist()
        ],
        "bias": float(model.linear.bias[0].detach()),
    }


def _antecedents() -> dict[str, Any]:
    rep = json.loads(REP_DIAG.read_text(encoding="utf-8"))
    assignment = json.loads(ASSIGNMENT_DIAG.read_text(encoding="utf-8"))
    selective = json.loads(SELECTIVE_V2.read_text(encoding="utf-8"))
    token = json.loads(TOKEN_V2.read_text(encoding="utf-8"))
    owner = json.loads(OWNER.read_text(encoding="utf-8"))
    superseded = json.loads(SUPERSEDED_SMOKE.read_text(encoding="utf-8"))
    if (
        rep.get("decision") != "diagnosis_only_no_candidate"
        or float(rep["results"]["temporal"]["dev_auroc"]["multi_crossing"])
        < 0.8
    ):
        raise RuntimeError("temporal representation antecedent changed")
    if (
        assignment.get("decision")
        != "residual_count_discrimination_is_primary_v4_precision_failure"
    ):
        raise RuntimeError("V4 count-discrimination diagnosis changed")
    if (
        selective.get("decision") != "reject_before_runtime_integration"
        or selective.get("failure_stage") != "dev_generation"
    ):
        raise RuntimeError("selective V2 population stop changed")
    if (
        token.get("decision") != "reject_before_runtime_integration"
        or int(token["acceptance"]["multi_crossing_tp_gain"]) != 0
    ):
        raise RuntimeError("token-query V2 closure changed")
    if owner.get("decision") != "burst_anchor_information_pass":
        raise RuntimeError("burst owner antecedent changed")
    if (
        superseded.get("seed") != 2026120200
        or superseded.get("kind") != "passage_burst_residual_temporal_summary_v1_smoke"
    ):
        raise RuntimeError("superseded temporal-summary technical smoke changed")
    return {
        "representation_diagnosis_sha256": sha256_file(REP_DIAG),
        "representation_temporal_auroc": rep["results"]["temporal"]["dev_auroc"],
        "v4_assignment_diagnosis_sha256": sha256_file(ASSIGNMENT_DIAG),
        "selective_v2_result_sha256": sha256_file(SELECTIVE_V2),
        "token_query_v2_result_sha256": sha256_file(TOKEN_V2),
        "qualified_owner_sha256": sha256_file(OWNER),
        "superseded_technical_seed_2026120200_sha256": sha256_file(SUPERSEDED_SMOKE),
        "superseded_technical_seed_disposition": "consumed_by_predecessor_helper_do_not_reuse",
    }


def _freeze_payload() -> dict[str, Any]:
    if not SMOKE.is_file():
        raise FileNotFoundError(
            "temporal-presence technical smoke must exist before freeze"
        )
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    helper = sha256_file(Path(__file__))
    owners = source_bindings(scored_runtime_only=True)
    if (
        smoke.get("seed") != TECHNICAL_SEED
        or smoke.get("helper_sha256") != helper
    ):
        raise RuntimeError("temporal-presence smoke does not bind current helper")
    if smoke.get("owner_sources") != owners:
        raise RuntimeError("temporal-presence smoke source binding changed")
    return {
        "schema_version": 1,
        "kind": "passage_burst_residual_temporal_presence_gate_v1_freeze",
        "date": "2026-11-05",
        "status": "frozen_before_fresh_train_or_dev_generation",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": (
            "Can a six-bin anonymous temporal moment summary identify P065 "
            "residual-positive owned bursts at the prior selective gate's "
            "high-precision operating contract?"
        ),
        "production_baseline": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(SOURCE),
        },
        "distinction": {
            "old_selective_gate": (
                "Keeps its population and precision/recall gates, but replaces "
                "the rejected routed/pooled representation with fixed anonymous "
                "temporal moments. It does not increase family counts or lower minimums."
            ),
            "token_query_v2": (
                "The full anonymous token-query representation did not discriminate "
                "positive bursts. This gate uses the coarse temporal ordering that "
                "independently improved consumed-population AUROC and predicts presence only."
            ),
            "count_first_pointer": (
                "This gate emits no event, count, time, pointer, or post-filter. "
                "Passing would authorize a separate fresh assignment experiment only."
            ),
        },
        "identity_policy": (
            "No tracker ID, route ID, actor identity, Recognition identity, or "
            "cross-camera identity enters features or labels."
        ),
        "selection": (
            "Fit one fixed linear model on the fit partition for 400 full-batch "
            "AdamW steps. Select only an operating threshold on the train-internal "
            "validation partition requiring zero FP and at least two TP; generate "
            "independent dev only afterward."
        ),
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": ACCEPTANCE,
        "antecedents": _antecedents(),
        "technical_seed": TECHNICAL_SEED,
        "technical_smoke": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
        "technical_smoke_sha256": sha256_file(SMOKE),
        "helper_sha256": helper,
        "owner_sources": owners,
        "if_passes": (
            "Authorize one separately frozen fresh synthetic event-assignment "
            "experiment using this representation; do not run holdout or "
            "reviewed-real from the gate alone."
        ),
        "if_fails": ACCEPTANCE["failure"],
    }


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(f"refusing to overwrite {SMOKE}")
    counts = CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        multi_crossing=24,
        continuous_stream=4,
        local_multiplicity=24,
        handoff_robustness=4,
        dense_crowd=8,
        tangential_edge_transfer=4,
    )
    items = build_curriculum(
        split="burst-residual-temporal-presence-smoke",
        counts=counts,
        base_seed=TECHNICAL_SEED,
    )
    wanted_patterns = {
        ("multi_crossing", "triple_exit_close"),
        ("multi_crossing", "triple_exit_staggered"),
        ("local_multiplicity", "local_double_exit"),
        ("local_multiplicity", "local_exit_single_confuser"),
    }
    wanted_context = {
        "continuous_stream",
        "dense_crowd",
        "handoff_robustness",
        "tangential_edge_transfer",
    }
    selected = []
    seen_patterns = set()
    seen_context = set()
    for item in items:
        family = str(item.family)
        pattern = str(getattr(item.world, "pattern", "unknown"))
        key = (family, pattern)
        if key in wanted_patterns and key not in seen_patterns:
            selected.append(item)
            seen_patterns.add(key)
        elif family in wanted_context and family not in seen_context:
            selected.append(item)
            seen_context.add(family)
    if seen_patterns != wanted_patterns or seen_context != wanted_context:
        raise RuntimeError(
            "technical smoke did not find every retained pattern/context family"
        )
    selected = [
        training._apply_source_fps_domain_randomization(
            item,
            PROTOCOL["source_fps"],
        )
        for item in selected
    ]
    owners = source_bindings(scored_runtime_only=True)
    with exclusive_heavy_job(
        ROOT,
        action="burst-residual-temporal-presence-v1-smoke",
    ):
        wrapped = [
            BurstExample(
                training._example_for_item(item),
                str(getattr(item.world, "pattern", "unknown")),
            )
            for item in selected
        ]
        base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
        thresholds, prominence = training._decoder_settings_from_checkpoint(SOURCE)
        prepared = []
        for row in wrapped:
            value, _overflow = _prepare_one(
                base,
                row,
                thresholds=thresholds,
                peak_prominence=prominence,
            )
            prepared.append(value)
    feature_rows = _feature_rows(prepared)
    if not feature_rows:
        raise RuntimeError("temporal-presence smoke produced no supervised burst")
    first_row = next(row for row in prepared if bool(row.supervision.any()))
    burst_index = int(first_row.supervision.nonzero(as_tuple=False)[0])
    original = _temporal_summary(first_row, burst_index)
    permuted = replace(
        first_row,
        people=first_row.people.flip(2),
        mask=first_row.mask.flip(2),
    )
    changed = _temporal_summary(permuted, burst_index)
    permutation_error = float((original - changed).abs().max())
    fake = [
        {"score": 0.9, "target": 1},
        {"score": 0.8, "target": 1},
        {"score": 0.7, "target": 0},
        {"score": 0.1, "target": 0},
    ]
    threshold, metrics = _select_validation_threshold(fake)
    finite = bool(
        torch.isfinite(torch.stack([row["features"] for row in feature_rows])).all()
    )
    result = {
        "schema_version": 1,
        "kind": "passage_burst_residual_temporal_presence_gate_v1_smoke",
        "date": "2026-11-05",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "worlds": len(prepared),
        "feature_dim": FEATURE_DIM,
        "feature_rows": len(feature_rows),
        "features_finite": finite,
        "person_slot_permutation_max_error": permutation_error,
        "threshold_selection_exercised": {
            "threshold": threshold,
            "metrics": metrics,
        },
        "source_p065_sha256": source_sha,
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_sources": owners,
        "policy": (
            "Technical mechanics only; no population qualification, model "
            "selection, independent-dev scoring, event output, holdout, or reviewed-real use."
        ),
    }
    if not finite or permutation_error > 1e-7:
        raise RuntimeError("temporal-presence smoke feature invariance failed")
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def _write_rejection(
    *,
    stage: str,
    error: Exception,
    train=None,
    fit=None,
    validation=None,
    threshold=None,
    validation_metrics=None,
    dev=None,
) -> dict[str, Any]:
    result = {
        "schema_version": 1,
        "kind": "passage_burst_residual_temporal_presence_gate_v1_result",
        "date": "2026-11-05",
        "decision": "reject_before_event_assignment",
        "failure_stage": stage,
        "failure": {"type": type(error).__name__, "message": str(error)},
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance_gate": ACCEPTANCE,
        "train_population": train,
        "fit_population": fit,
        "validation_population": validation,
        "validation_threshold": threshold,
        "validation_metrics": validation_metrics,
        "dev_population": dev,
        "seed_disposition": {
            f"train_seed_{PROTOCOL['train_seed']}": (
                "consumed_if_generation_started_do_not_reuse"
            ),
            f"dev_seed_{PROTOCOL['dev_seed']}": (
                "consumed_if_generation_started_otherwise_retired_do_not_reuse"
            ),
            f"model_seed_{PROTOCOL['model_seed']}": (
                "consumed_if_training_started_otherwise_retired_do_not_reuse"
            ),
        },
        "helper_sha256": sha256_file(Path(__file__)),
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing freeze: {FREEZE}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = json.loads(json.dumps(_freeze_payload()))
    for key in (
        "protocol",
        "population_gate",
        "acceptance",
        "antecedents",
        "technical_smoke_sha256",
        "helper_sha256",
        "owner_sources",
    ):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"temporal-presence freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if (
        smoke.get("seed") != TECHNICAL_SEED
        or smoke.get("helper_sha256") != freeze["helper_sha256"]
    ):
        raise RuntimeError("temporal-presence smoke not bound")
    base, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha != freeze["production_baseline"]["sha256"]:
        raise RuntimeError("P065 changed after freeze")
    train_pop = fit_pop = validation_pop = dev_pop = None
    threshold = validation_metrics = None
    train_patterns = dev_patterns = None
    stage = "train_generation"
    with exclusive_heavy_job(
        ROOT,
        action="burst-residual-temporal-presence-v1",
    ):
        try:
            train_rows, train_overflow, train_patterns = _build_prepared(
                "train",
                base,
            )
            train_pop = _gate_population(train_rows, train_overflow)
            _require_population(train=train_pop)
            stage = "fit_validation_split"
            fit_rows, validation_rows = _gate_split(train_rows)
            fit_pop = _gate_population(fit_rows)
            validation_pop = _gate_population(validation_rows)
            _require_population(
                train=train_pop,
                fit=fit_pop,
                validation=validation_pop,
            )
            stage = "training"
            fit_features = _feature_rows(fit_rows)
            validation_features = _feature_rows(validation_rows)
            model, history = _fit_gate(fit_features)
            stage = "validation_threshold"
            validation_scores = _scores(model, validation_features)
            threshold, validation_metrics = _select_validation_threshold(
                validation_scores
            )
            stage = "dev_generation"
            dev_rows, dev_overflow, dev_patterns = _build_prepared("dev", base)
            dev_pop = _gate_population(dev_rows, dev_overflow)
            _require_population(
                train=train_pop,
                fit=fit_pop,
                validation=validation_pop,
                dev=dev_pop,
            )
            if (
                source_bindings(scored_runtime_only=True)
                != freeze["owner_sources"]
            ):
                raise RuntimeError(
                    "Passage scored sources changed during temporal-presence run"
                )
            stage = "independent_dev_scoring"
            dev_scores = _scores(model, _feature_rows(dev_rows))
            metrics = _group_metrics(dev_scores, float(threshold))
            acceptance = _accept(metrics)
        except Exception as error:
            return _write_rejection(
                stage=stage,
                error=error,
                train=train_pop,
                fit=fit_pop,
                validation=validation_pop,
                threshold=threshold,
                validation_metrics=validation_metrics,
                dev=dev_pop,
            )
    auc = {"overall": _auc(dev_scores)}
    for family in sorted({row["family"] for row in dev_scores}):
        auc[f"family:{family}"] = _auc(
            [row for row in dev_scores if row["family"] == family]
        )
    for pattern in ("triple_exit_close", "local_double_exit"):
        auc[f"pattern:{pattern}"] = _auc(
            [row for row in dev_scores if row["pattern"] == pattern]
        )
    result = {
        "schema_version": 1,
        "kind": "passage_burst_residual_temporal_presence_gate_v1_result",
        "date": "2026-11-05",
        "decision": (
            "temporal_presence_gate_pass"
            if acceptance["pass"]
            else "reject_before_event_assignment"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "source_model_sha256": source_sha,
        "thresholds_unchanged": metadata["thresholds"],
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance_gate": ACCEPTANCE,
        "train_population": train_pop,
        "fit_population": fit_pop,
        "validation_population": validation_pop,
        "dev_population": dev_pop,
        "train_pattern_population": train_patterns,
        "dev_pattern_population": dev_patterns,
        "training_history": history,
        "validation_threshold": threshold,
        "validation_metrics": validation_metrics,
        "dev_metrics": metrics,
        "dev_auroc": auc,
        "acceptance": acceptance,
        "frozen_gate": _model_payload(model),
        "dev_scores": dev_scores,
        "helper_sha256": sha256_file(Path(__file__)),
        "seed_disposition": {
            f"train_seed_{PROTOCOL['train_seed']}": "consumed_do_not_reuse",
            f"dev_seed_{PROTOCOL['dev_seed']}": "consumed_do_not_reuse",
            f"model_seed_{PROTOCOL['model_seed']}": "consumed_do_not_reuse",
        },
        "policy": (
            "Synthetic-only residual-presence information gate. Emits no "
            "event/count/time and changes no P065 output. Threshold selected "
            "only on train-internal validation before independent dev. No "
            "reviewed-real use or holdout."
        ),
    }
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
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
                "failure_stage": result.get("failure_stage"),
                "validation_threshold": result.get("validation_threshold"),
                "dev_population": result.get("dev_population"),
                "dev_metrics": result.get("dev_metrics"),
                "acceptance": result.get("acceptance"),
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
