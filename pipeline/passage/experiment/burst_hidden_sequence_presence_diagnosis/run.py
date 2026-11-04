"""Diagnosis-only burst presence probe over frozen P065 hidden sequences.

This replays the already-consumed temporal-presence training population and
asks whether the frozen P065 exit expert retains burst-cardinality information
before its event head/decoder.  It uses no tracker identity, route identity,
cross-camera identity, reviewed-real data, threshold search, or event output.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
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
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/burst-hidden-sequence-presence-diagnosis-v1-smoke-20261105.json"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/burst-hidden-sequence-presence-diagnosis-v1-freeze-20261105.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/burst-hidden-sequence-presence-diagnosis-v1-result-20261105.json"
TEMPORAL_ANTECEDENT = ROOT / "pipeline/passage/benchmark/receipts/burst-residual-temporal-presence-gate-v1-validation-diagnosis-20261105.json"
WAVEFORM_ANTECEDENT = ROOT / "pipeline/passage/benchmark/receipts/burst-explained-activity-waveform-diagnosis-v1-result-20261105.json"
OWNERSHIP_ANTECEDENT = ROOT / "pipeline/passage/benchmark/receipts/burst-event-explained-route-failure-diagnosis-20261105.json"

TECHNICAL_SEED = 2026120411
CONSUMED_TRAIN_SEED = 2026120211
CONSUMED_MODEL_SEED = 2026120213
SOURCE_COUNTS = {
    "multi_crossing": 144,
    "continuous_stream": 24,
    "local_multiplicity": 144,
    "handoff_robustness": 8,
    "dense_crowd": 96,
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
    "hidden_time_bins": 6,
    "hidden_dim": live.JOINT_DIM,
    "projection_dim": 16,
    "optimizer_steps": 400,
    "learning_rate": 0.01,
    "weight_decay": 0.02,
    "dataset_workers": 2,
    "cache_scale": 1e-9,
    "diagnosis_go_signal": {
        "validation_auroc_min": 0.90,
        "dense_validation_auroc_min": 0.85,
        "local_validation_auroc_min": 0.90,
        "multi_validation_auroc_min": 0.90,
        "strict_zero_fp_true_positive_min": 2,
    },
}


@dataclass(slots=True)
class WrappedExample:
    example: training.SceneCrossingExample
    pattern: str


@dataclass(slots=True)
class BurstRow:
    world_id: str
    family: str
    pattern: str
    timestamps_ms: torch.Tensor
    hidden: torch.Tensor
    interval_starts_ms: torch.Tensor
    interval_ends_ms: torch.Tensor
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


def _selected_items(*, seed: int, counts: Mapping[str, int], split: str) -> tuple[tuple[Any, ...], dict[str, int]]:
    items = build_curriculum(split=split, counts=_counts(counts), base_seed=int(seed))
    selected = []
    pattern_counts: Counter[tuple[str, str]] = Counter()
    for item in items:
        family = str(item.family)
        pattern = str(getattr(item.world, "pattern", "unknown"))
        allowed = PATTERN_SELECTION.get(family)
        if allowed is not None and pattern not in allowed:
            continue
        pattern_counts[(family, pattern)] += 1
        selected.append(training._apply_source_fps_domain_randomization(item, SOURCE_FPS))
    return tuple(selected), {
        f"{family}:{pattern}": int(count)
        for (family, pattern), count in sorted(pattern_counts.items())
    }


def _cached_selected_examples() -> tuple[list[WrappedExample], dict[str, int]]:
    items, pattern_population = _selected_items(
        seed=CONSUMED_TRAIN_SEED,
        counts=SOURCE_COUNTS,
        split="burst-event-set-train",
    )
    expected = {
        "multi_crossing:triple_exit_close": 24,
        "multi_crossing:triple_exit_staggered": 24,
        "local_multiplicity:local_double_exit": 24,
        "local_multiplicity:local_exit_single_confuser": 24,
    }
    for key, value in expected.items():
        if int(pattern_population.get(key, 0)) != value:
            raise RuntimeError(f"consumed pattern population changed: {key}={pattern_population.get(key, 0)} expected={value}")
    examples = training.build_examples(
        split="burst-event-set-train",
        scale=float(PROTOCOL["cache_scale"]),
        seed=CONSUMED_TRAIN_SEED,
        multi_crossing=SOURCE_COUNTS["multi_crossing"],
        continuous_stream=SOURCE_COUNTS["continuous_stream"],
        local_multiplicity=SOURCE_COUNTS["local_multiplicity"],
        handoff_robustness=SOURCE_COUNTS["handoff_robustness"],
        dense_crowd=SOURCE_COUNTS["dense_crowd"],
        tangential_edge_transfer=SOURCE_COUNTS["tangential_edge_transfer"],
        dataset_workers=int(PROTOCOL["dataset_workers"]),
        source_fps_values=SOURCE_FPS,
    )
    by_world = {example.world_id: example for example in examples}
    output = []
    for item in items:
        world_id = str(item.world.world_id)
        if world_id not in by_world:
            raise RuntimeError(f"cached hidden-sequence example missing selected world: {world_id}")
        output.append(WrappedExample(by_world[world_id], str(getattr(item.world, "pattern", "unknown"))))
    return output, pattern_population


def _decoded_exit_peaks(
    example: training.SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> list[dict[str, float | int]]:
    probabilities = torch.sigmoid(logits.detach().cpu()).tolist()
    decoders = tuple(
        live.SceneCrossingDecoder(thresholds[lane], peak_prominence=peak_prominence)
        for lane in range(len(thresholds))
    )
    peaks: list[dict[str, float | int]] = []
    for timestamp_ms, scores in zip(example.timestamps_ms.tolist(), probabilities, strict=True):
        for lane_index, decoder in enumerate(decoders):
            lane_scores = tuple(float(row[lane_index]) for row in scores)
            for decoded in decoder.observe_probabilities(timestamp_ms, lane_scores):
                if decoded.direction == "exit":
                    peaks.append({
                        "lane": lane_index,
                        "evidence_ms": float(decoded.evidence_timestamp_ms),
                        "decision_ms": float(decoded.decision_timestamp_ms),
                    })
    return sorted(peaks, key=lambda row: (float(row["decision_ms"]), float(row["evidence_ms"]), int(row["lane"])))


def _bursts(peaks: Sequence[Mapping[str, Any]]) -> list[dict[str, float | int]]:
    output = []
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
        output.append({
            "anchor_evidence_ms": evidence_ms,
            "anchor_decision_ms": decision_ms,
            "left_ms": left_ms,
            "right_ms": right_ms,
            "decoded_peak_count": len(grouped),
        })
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
    bursts = _bursts(_decoded_exit_peaks(example, logits, thresholds=thresholds, peak_prominence=peak_prominence))
    physical_exits = sorted(
        (
            float(truth.timestamp_ms),
            truth.key in example.observable_event_keys,
            truth.key not in matched_exit_keys,
        )
        for truth in example.truth_events
        if truth.direction == "exit"
    )
    starts, ends, owner_meta, counts, supervision = [], [], [], [], []
    overflow = 0
    normalizer = float(PROTOCOL["history_ms"]) + float(PROTOCOL["wait_ms"])
    max_events = int(PROTOCOL["max_residual_events_per_burst"])
    for burst in bursts:
        start = float(burst["left_ms"])
        end = float(burst["right_ms"])
        physical = [row for row in physical_exits if start < row[0] <= end + 1e-9]
        supervised = all(observable for _value, observable, _residual in physical)
        residual = [value for value, observable, missed in physical if observable and missed]
        overflow += int(supervised and len(residual) > max_events)
        starts.append(start)
        ends.append(end)
        owner_meta.append([
            (float(burst["anchor_decision_ms"]) + float(PROTOCOL["wait_ms"]) - float(burst["anchor_evidence_ms"])) / normalizer,
            max(1e-6, end - start) / normalizer,
            float(burst["decoded_peak_count"]) / max_events,
        ])
        counts.append(min(len(residual), max_events))
        supervision.append(supervised)
    return (
        torch.tensor(starts, dtype=torch.float32),
        torch.tensor(ends, dtype=torch.float32),
        torch.tensor(owner_meta, dtype=torch.float32).reshape(-1, 3),
        torch.tensor(counts, dtype=torch.long),
        torch.tensor(supervision, dtype=torch.bool),
        overflow,
    )


@torch.inference_mode()
def _prepare_one(
    base: live.SceneCrossingDirectionalModel,
    wrapped: WrappedExample,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> tuple[BurstRow, int]:
    example = wrapped.example
    logits = training._logits_for_examples(base, [example], device=torch.device("cpu"))[0]
    hidden = base.exit_expert._forward_hidden(
        example.people.unsqueeze(0),
        example.people_mask.unsqueeze(0),
        example.camera_meta.unsqueeze(0),
    )[0].detach().cpu()
    if hidden.shape != (len(example.timestamps_ms), live.JOINT_DIM):
        raise RuntimeError(f"unexpected exit hidden shape: {tuple(hidden.shape)}")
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
    return BurstRow(
        world_id=example.world_id,
        family=example.family,
        pattern=wrapped.pattern,
        timestamps_ms=example.timestamps_ms.cpu(),
        hidden=hidden,
        interval_starts_ms=starts,
        interval_ends_ms=ends,
        owner_meta=owner_meta,
        count_targets=counts,
        supervision=supervision,
    ), overflow


@torch.inference_mode()
def _build_rows(base: live.SceneCrossingDirectionalModel) -> tuple[list[BurstRow], int, dict[str, int]]:
    wrapped, pattern_population = _cached_selected_examples()
    thresholds, peak_prominence = training._decoder_settings_from_checkpoint(SOURCE)
    rows, overflow = [], 0
    started = time.perf_counter()
    for index, item in enumerate(wrapped, start=1):
        row, extra = _prepare_one(base, item, thresholds=thresholds, peak_prominence=peak_prominence)
        rows.append(row)
        overflow += extra
        if index % 16 == 0 or index == len(wrapped):
            print(json.dumps({
                "phase": "hidden_sequence_build",
                "completed": index,
                "total": len(wrapped),
                "seconds": round(time.perf_counter() - started, 3),
            }), flush=True)
    return rows, overflow, pattern_population


def _target(row: BurstRow) -> torch.Tensor:
    return (row.count_targets > 0).to(torch.float32)


def _split(rows: Sequence[BurstRow]) -> tuple[list[BurstRow], list[BurstRow]]:
    groups: dict[tuple[str, str], list[BurstRow]] = defaultdict(list)
    for row in rows:
        if bool(row.supervision.any()):
            groups[(row.family, row.pattern)].append(row)
    fit, validation = [], []
    validation_fraction = 1.0 - float(PROTOCOL["fit_fraction"])
    for key in sorted(groups):
        ordered = sorted(groups[key], key=lambda row: hashlib.sha256(row.world_id.encode()).hexdigest())
        if len(ordered) == 1:
            fit.extend(ordered)
            continue
        count = max(1, min(len(ordered) - 1, int(round(len(ordered) * validation_fraction))))
        validation.extend(ordered[:count])
        fit.extend(ordered[count:])
    if not fit or not validation:
        raise RuntimeError("hidden-sequence split produced an empty partition")
    return fit, validation


def _hidden_bins(row: BurstRow, burst_index: int) -> torch.Tensor:
    bins = int(PROTOCOL["hidden_time_bins"])
    start = float(row.interval_starts_ms[burst_index])
    end = float(row.interval_ends_ms[burst_index])
    width = max(1e-6, end - start)
    output = []
    for bin_index in range(bins):
        left = start + width * bin_index / bins
        right = start + width * (bin_index + 1) / bins
        mask = (row.timestamps_ms >= left - 1e-9) & (
            row.timestamps_ms <= right + 1e-9 if bin_index == bins - 1 else row.timestamps_ms < right - 1e-9
        )
        indices = mask.nonzero(as_tuple=False).flatten()
        if len(indices):
            output.append(row.hidden[indices].float().mean(0))
        else:
            output.append(torch.zeros(live.JOINT_DIM, dtype=torch.float32))
    result = torch.stack(output)
    if result.shape != (bins, live.JOINT_DIM) or not torch.isfinite(result).all():
        raise RuntimeError(f"hidden-bin contract changed: shape={tuple(result.shape)}")
    return result


def _feature_rows(rows: Sequence[BurstRow]) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        target = _target(row)
        for index, supervised in enumerate(row.supervision.tolist()):
            if not supervised:
                continue
            output.append({
                "world_id": row.world_id,
                "family": row.family,
                "pattern": row.pattern,
                "burst_index": index,
                "target": int(target[index].item()),
                "residual_count": int(row.count_targets[index].item()),
                "hidden_bins": _hidden_bins(row, index),
                "owner_meta": row.owner_meta[index].float(),
            })
    return output


def _population(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    positive = sum(int(row["target"]) for row in rows)
    return {"supervised": len(rows), "positive": positive, "negative": len(rows) - positive}


class HiddenSequencePresenceGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(live.JOINT_DIM, int(PROTOCOL["projection_dim"]))
        self.output = nn.Linear(
            int(PROTOCOL["hidden_time_bins"]) * int(PROTOCOL["projection_dim"]) + 3,
            1,
        )

    def forward(self, hidden_bins: torch.Tensor, owner_meta: torch.Tensor) -> torch.Tensor:
        projected = torch.relu(self.projection(hidden_bins))
        flattened = projected.flatten(start_dim=-2)
        return self.output(torch.cat((flattened, owner_meta), dim=-1)).squeeze(-1)


def _fit(rows: Sequence[Mapping[str, Any]]) -> tuple[HiddenSequencePresenceGate, list[dict[str, float]]]:
    hidden = torch.stack([row["hidden_bins"] for row in rows])
    owner = torch.stack([row["owner_meta"] for row in rows])
    targets = torch.tensor([float(row["target"]) for row in rows], dtype=torch.float32)
    positive = float(targets.sum())
    negative = float(len(targets) - positive)
    if positive <= 0 or negative <= 0:
        raise RuntimeError("hidden-sequence fit population lacks one class")
    torch.manual_seed(CONSUMED_MODEL_SEED)
    random.seed(CONSUMED_MODEL_SEED)
    model = HiddenSequencePresenceGate()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(PROTOCOL["learning_rate"]),
        weight_decay=float(PROTOCOL["weight_decay"]),
    )
    pos_weight = torch.tensor([negative / positive])
    history = []
    for step in range(int(PROTOCOL["optimizer_steps"]) + 1):
        logits = model(hidden, owner)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite hidden-sequence training loss")
        if step in {0, 50, 100, 200, 300, int(PROTOCOL["optimizer_steps"])}:
            history.append({"step": float(step), "loss": float(loss.detach())})
        if step == int(PROTOCOL["optimizer_steps"]):
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval(), history


@torch.inference_mode()
def _score(model: HiddenSequencePresenceGate, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    hidden = torch.stack([row["hidden_bins"] for row in rows])
    owner = torch.stack([row["owner_meta"] for row in rows])
    scores = torch.sigmoid(model(hidden, owner)).tolist()
    return [{**{key: value for key, value in row.items() if key not in {"hidden_bins", "owner_meta"}}, "score": float(score)} for row, score in zip(rows, scores, strict=True)]


def _auc(rows: Sequence[Mapping[str, Any]]) -> float | None:
    positives = [float(row["score"]) for row in rows if int(row["target"]) == 1]
    negatives = [float(row["score"]) for row in rows if int(row["target"]) == 0]
    if not positives or not negatives:
        return None
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            wins += 1.0 if positive > negative else 0.5 if positive == negative else 0.0
    return wins / (len(positives) * len(negatives))


def _ranking_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    positives = sorted((float(row["score"]) for row in rows if int(row["target"]) == 1), reverse=True)
    negatives = sorted((float(row["score"]) for row in rows if int(row["target"]) == 0), reverse=True)
    max_negative = max(negatives) if negatives else None
    strict = sum(score > max_negative for score in positives) if max_negative is not None else len(positives)
    return {
        "positive": len(positives),
        "negative": len(negatives),
        "auroc": _auc(rows),
        "max_negative_score": max_negative,
        "max_zero_fp_true_positives_strict": strict,
        "positive_scores_desc": positives,
        "top_negative_scores_desc": negatives[:8],
    }


@torch.inference_mode()
def _technical_smoke() -> dict[str, Any]:
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    counts = {
        "multi_crossing": 4,
        "continuous_stream": 2,
        "local_multiplicity": 4,
        "handoff_robustness": 1,
        "dense_crowd": 4,
        "tangential_edge_transfer": 2,
    }
    items, _patterns = _selected_items(seed=TECHNICAL_SEED, counts=counts, split="hidden-sequence-smoke")
    selected = items[:3]
    if not selected:
        raise RuntimeError("hidden-sequence smoke selected no worlds")
    checks = []
    for item in selected:
        example = training._example_for_item(item)
        full_logits = training._logits_for_examples(base, [example], device=torch.device("cpu"))[0]
        hidden = base.exit_expert._forward_hidden(
            example.people.unsqueeze(0), example.people_mask.unsqueeze(0), example.camera_meta.unsqueeze(0)
        )[0]
        reconstructed = base.exit_expert.head(hidden).reshape(len(hidden), len(live.DIRECTIONS), len(live.EVENT_LANES))[:, 1, :]
        error = float((reconstructed - full_logits[:, 1, :]).abs().max().item())
        if error > 1e-6 or not torch.isfinite(hidden).all():
            raise RuntimeError(f"hidden extraction parity failed: {error}")
        checks.append({"world_id": example.world_id, "ticks": len(example.timestamps_ms), "exit_logit_parity_max_error": error})
    result = {
        "schema_version": 1,
        "kind": "passage_burst_hidden_sequence_presence_diagnosis_v1_smoke",
        "date": "2026-11-05",
        "seed": TECHNICAL_SEED,
        "source_p065_sha256": source_sha,
        "owner_sources": source_bindings(scored_runtime_only=True),
        "helper_sha256": sha256_file(Path(__file__)),
        "checks": checks,
        "policy": "Technical only. Verifies exact frozen exit-hidden extraction and finite tensors; no scientific conclusion.",
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _freeze_payload() -> dict[str, Any]:
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    helper_sha = sha256_file(Path(__file__))
    if smoke.get("helper_sha256") != helper_sha:
        raise RuntimeError("hidden-sequence smoke does not bind current helper")
    temporal = json.loads(TEMPORAL_ANTECEDENT.read_text(encoding="utf-8"))
    waveform = json.loads(WAVEFORM_ANTECEDENT.read_text(encoding="utf-8"))
    ownership = json.loads(OWNERSHIP_ANTECEDENT.read_text(encoding="utf-8"))
    if temporal.get("validation", {}).get("auroc") != 0.7407407407407407:
        raise RuntimeError("temporal antecedent changed")
    if waveform.get("decision") != "close_explained_activity_waveform_direction":
        raise RuntimeError("waveform antecedent changed")
    if ownership.get("summary", {}).get("residual_truths") != 17:
        raise RuntimeError("ownership antecedent changed")
    return {
        "schema_version": 1,
        "kind": "passage_burst_hidden_sequence_presence_diagnosis_v1_freeze",
        "date": "2026-11-05",
        "status": "frozen_before_consumed_population_diagnosis",
        "diagnosis_only": True,
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": "Does the frozen P065 exit hidden-state sequence retain high-precision residual burst-cardinality information before the event head and decoder?",
        "protocol": PROTOCOL,
        "helper_sha256": helper_sha,
        "technical_smoke_sha256": sha256_file(SMOKE),
        "source_p065_sha256": smoke["source_p065_sha256"],
        "owner_sources": source_bindings(scored_runtime_only=True),
        "antecedents": {
            "temporal_presence_sha256": sha256_file(TEMPORAL_ANTECEDENT),
            "waveform_presence_sha256": sha256_file(WAVEFORM_ANTECEDENT),
            "ownership_failure_sha256": sha256_file(OWNERSHIP_ANTECEDENT),
        },
        "interpretation": {
            "go": "Only authorizes one separately frozen fresh-seed hidden-sequence burst-cardinality experiment. No event assignment, holdout, reviewed-real scoring, or production integration.",
            "stop": "Close frozen-P065 hidden-sequence readout as the missing information path. Do not tune bins, projection width, optimizer, family counts, loss, split, or go signal on this consumed population; move upstream to encoder/observation representation.",
        },
    }


def _run() -> dict[str, Any]:
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    for key, value in {
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_sources": source_bindings(scored_runtime_only=True),
    }.items():
        if freeze.get(key) != value:
            raise RuntimeError(f"hidden-sequence freeze mismatch: {key}")
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    with exclusive_heavy_job(ROOT, action="burst-hidden-sequence-presence-diagnosis-v1"):
        rows, overflow, patterns = _build_rows(base)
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
            raise RuntimeError(f"consumed population did not reproduce: {population=} {fit_population=} {validation_population=}")
        if overflow != 0:
            raise RuntimeError(f"unexpected residual overflow: {overflow}")
        model, history = _fit(fit_features)
        scored = _score(model, validation_features)
        validation = _ranking_summary(scored)
        by_family = {
            family: _ranking_summary([row for row in scored if row["family"] == family])
            for family in sorted({str(row["family"]) for row in scored})
        }
        gate = PROTOCOL["diagnosis_go_signal"]
        go = (
            validation["auroc"] is not None
            and float(validation["auroc"]) >= float(gate["validation_auroc_min"])
            and int(validation["max_zero_fp_true_positives_strict"]) >= int(gate["strict_zero_fp_true_positive_min"])
            and by_family.get("dense_crowd", {}).get("auroc") is not None
            and float(by_family["dense_crowd"]["auroc"]) >= float(gate["dense_validation_auroc_min"])
            and by_family.get("local_multiplicity", {}).get("auroc") is not None
            and float(by_family["local_multiplicity"]["auroc"]) >= float(gate["local_validation_auroc_min"])
            and by_family.get("multi_crossing", {}).get("auroc") is not None
            and float(by_family["multi_crossing"]["auroc"]) >= float(gate["multi_validation_auroc_min"])
        )
    result = {
        "schema_version": 1,
        "kind": "passage_burst_hidden_sequence_presence_diagnosis_v1_result",
        "date": "2026-11-05",
        "decision": "authorize_fresh_hidden_sequence_cardinality_experiment" if go else "close_hidden_sequence_presence_direction",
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
        "helper_sha256": sha256_file(Path(__file__)),
        "policy": "Consumed-seed information diagnosis only. Frozen P065 hidden sequence and burst owner; no route identity, threshold selection, event emission, holdout, reviewed-real selection, or production change.",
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
    print(json.dumps({
        "decision": result["decision"],
        "validation": result["validation"],
        "by_family": result["by_family"],
        "result": str(RESULT),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
