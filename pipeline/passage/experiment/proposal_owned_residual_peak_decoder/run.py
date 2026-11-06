"""Synthetic-only proposal-owned residual exit peak decoder.

P065 remains authoritative: every P065 event is retained exactly.  This challenger
learns only residual exit heatmaps inside causal P065-proposal bursts.  It removes
the separate residual count and person-pointer heads that were inert on fresh dev.
Two reusable temporal lanes use the exact P065 exit thresholds and prominence.

The learned tensor contains only anonymous runtime features: frozen P065 exit hidden
state, frozen P065 exit logits, burst-relative time, and causal decoded-P065 proposal
ownership.  Synthetic actor labels are used only after runtime features exist to
construct offline residual-event targets.  Reviewed real is closed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from copy import deepcopy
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
from pipeline.passage.experiment.burst_residual_owned_count_time_pointer import token_source as source
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _match_events_to_truth


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
V1_FREEZE = ROOT / "pipeline/passage/benchmark/receipts/proposal-owned-residual-peak-decoder-v1-freeze-20261106.json"
V1_ABORT = ROOT / "pipeline/passage/benchmark/receipts/proposal-owned-residual-peak-decoder-v1-seed-collision-abort-20261106.json"
FREEZE = V1_FREEZE
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/proposal-owned-residual-peak-decoder-v1-routing-smoke-20261106.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/proposal-owned-residual-peak-decoder-v1-result-20261106.json"
RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/proposal-owned-residual-peak-decoder-v1-run-state-20261106.json"
SELECTED_STATE = ROOT / "pipeline/passage/output/tmp/proposal-owned-residual-peak-decoder-v1-selected-20261106.pt"
BRANCH = ROOT / "pipeline/passage/output/tmp/proposal-owned-residual-peak-decoder-v1-20261106.pt"

TECHNICAL_SEED = 2026126190
PROTOCOL = {
    "train_seed": 2026126101,
    "dev_seed": 2026126102,
    "model_seed": 2026126103,
    "train_source_counts": {
        "multi_crossing": 144,
        "continuous_stream": 24,
        "local_multiplicity": 144,
        "handoff_robustness": 8,
        "dense_crowd": 96,
        "tangential_edge_transfer": 16,
    },
    "dev_source_counts": {
        "multi_crossing": 144,
        "continuous_stream": 48,
        "local_multiplicity": 144,
        "handoff_robustness": 16,
        "dense_crowd": 128,
        "tangential_edge_transfer": 32,
    },
    "source_fps": [15.0, 20.0, 30.0],
    "history_ms": 1500.0,
    "wait_ms": 1500.0,
    "time_dilations": [1, 2, 4, 8],
    "hidden_dim": 64,
    "epochs": 10,
    "batch_worlds": 4,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "fit_fraction": 0.8,
    "decoder_policy": "exact_P065_exit_lane_thresholds_and_peak_prominence",
    "event_loss": "standard_Passage_temporal_heatmap_focal",
}
V1_PROTOCOL = deepcopy(PROTOCOL)
VARIANT = "v1"
EXPERIMENT_ID = "proposal-owned-residual-peak-decoder-v1"
RETRY_PROVENANCE: dict[str, Any] | None = None


def _configure_variant(variant: str) -> None:
    global VARIANT, EXPERIMENT_ID, FREEZE, SMOKE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH
    global TECHNICAL_SEED, PROTOCOL, RETRY_PROVENANCE
    if variant == "v1":
        return
    if variant != "v2":
        raise ValueError(f"unsupported residual-peak variant: {variant!r}")
    if not V1_ABORT.is_file():
        raise FileNotFoundError("V2 requires the recorded V1 seed-collision abort")
    abort = json.loads(V1_ABORT.read_text(encoding="utf-8"))
    if abort.get("decision") != "technical_abort_seed_collision_before_model_quality_evidence":
        raise RuntimeError("V1 seed-collision abort provenance changed")
    invalid = abort.get("invalid_attempt") or {}
    if invalid.get("stage_when_stopped") != "train_generation":
        raise RuntimeError("V2 requires V1 to have stopped during train generation")
    for key in (
        "validation_generated",
        "model_training_started",
        "model_selection_reached",
        "independent_dev_generated",
        "model_quality_evidence_observed",
    ):
        if invalid.get(key) is not False:
            raise RuntimeError(f"V2 refuses retry because V1 evidence changed: {key}")

    VARIANT = "v2"
    EXPERIMENT_ID = "proposal-owned-residual-peak-decoder-v2"
    FREEZE = ROOT / "pipeline/passage/benchmark/receipts/proposal-owned-residual-peak-decoder-v2-freeze-20261106.json"
    SMOKE = ROOT / "pipeline/passage/benchmark/receipts/proposal-owned-residual-peak-decoder-v2-routing-smoke-20261106.json"
    RESULT = ROOT / "pipeline/passage/benchmark/receipts/proposal-owned-residual-peak-decoder-v2-result-20261106.json"
    RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/proposal-owned-residual-peak-decoder-v2-run-state-20261106.json"
    SELECTED_STATE = ROOT / "pipeline/passage/output/tmp/proposal-owned-residual-peak-decoder-v2-selected-20261106.pt"
    BRANCH = ROOT / "pipeline/passage/output/tmp/proposal-owned-residual-peak-decoder-v2-20261106.pt"
    TECHNICAL_SEED = 2026126390
    PROTOCOL = deepcopy(V1_PROTOCOL)
    PROTOCOL.update({
        "train_seed": 2026126301,
        "dev_seed": 2026126302,
        "model_seed": 2026126303,
    })
    RETRY_PROVENANCE = {
        "reason": (
            "V1 reused synthetic seed 2026126101, which had already been consumed by the "
            "fresh subject-handoff-gap confirmation. It was stopped during train generation "
            "before validation, model training, model selection, independent dev, or any "
            "model-quality evidence. V2 keeps the exact architecture, source counts, losses, "
            "fit split, thresholds, validation gate, acceptance gate, and runtime decoder, and "
            "changes only fresh technical/train/dev/model seeds plus artifact/split namespaces."
        ),
        "v1_abort": str(V1_ABORT.relative_to(ROOT)).replace("\\", "/"),
        "v1_abort_sha256": sha256_file(V1_ABORT),
        "v1_freeze": str(V1_FREEZE.relative_to(ROOT)).replace("\\", "/"),
        "v1_freeze_sha256": sha256_file(V1_FREEZE),
        "v1_model_quality_evidence_observed": False,
    }

POPULATION_GATE = {
    "train_zero_bursts_min": 60,
    "train_positive_bursts_min": 16,
    "train_multi_residual_bursts_min": 2,
    "train_triple_close_positive_min": 8,
    "train_handoff_zero_min": 4,
    "train_positive_coverage_min": 0.90,
    "fit_zero_bursts_min": 35,
    "fit_positive_bursts_min": 10,
    "fit_multi_residual_bursts_min": 1,
    "fit_triple_close_positive_min": 4,
    "validation_zero_bursts_min": 8,
    "validation_positive_bursts_min": 2,
    "validation_multi_residual_bursts_min": 1,
    "validation_triple_close_positive_min": 1,
    "dev_zero_bursts_min": 40,
    "dev_positive_bursts_min": 16,
    "dev_multi_residual_bursts_min": 2,
    "dev_triple_close_positive_min": 6,
    "dev_handoff_zero_min": 4,
    "dev_positive_coverage_min": 0.90,
    "max_time_steps_per_burst": 96,
}

VALIDATION_GATE = {
    "overall_tp_gain_min": 1,
    "multi_crossing_tp_gain_min": 1,
    "triple_exit_close_tp_gain_min": 1,
    "overall_fp_increase_max": 0,
    "overall_duplicate_increase_max": 0,
    "overall_wrong_direction_increase_max": 0,
    "multi_crossing_fp_increase_max": 0,
    "multi_crossing_duplicate_increase_max": 0,
    "triple_exit_close_fp_increase_max": 0,
    "triple_exit_close_duplicate_increase_max": 0,
}

ACCEPTANCE = {
    "triple_exit_close_tp_gain_min": 3,
    "multi_crossing_tp_gain_min": 3,
    "overall_tp_gain_min": 3,
    "failure": (
        "Reject before holdout or reviewed-real replay. Do not tune residual lane "
        "thresholds, prominence, loss weights, burst windows, architecture, family "
        "weights, filters, or consumed seeds on independent dev."
    ),
}

PROPOSAL_FEATURE_DIM = 3
PROPOSAL_COUNT_SCALE = 4.0
TIME_INPUT_DIM = live.JOINT_DIM + len(live.EVENT_LANES) + 2 + PROPOSAL_FEATURE_DIM
SOURCE_PATHS = (
    "pipeline/passage/scene_crossing.py",
    "pipeline/passage/features.py",
    "pipeline/passage/settlement.py",
    "pipeline/passage/training/crowded_worlds.py",
    "pipeline/passage/training/curriculum.py",
    "pipeline/passage/training/physical_worlds.py",
    "pipeline/passage/training/runtime_replay.py",
    "pipeline/passage/training/runtime_tape.py",
    "pipeline/passage/training/scene_crossing.py",
    "pipeline/passage/training/synthetic.py",
    "pipeline/passage/training/train.py",
    "pipeline/tracking/tracktrack.yaml",
)


@dataclass(slots=True)
class BurstSample:
    time_features: torch.Tensor
    timestamps_ms: torch.Tensor
    targets: torch.Tensor
    supervised: bool
    residual_count: int
    readout_ms: float
    p065_peak_count: int
    p065_peak_timestamps_ms: tuple[float, ...]


@dataclass(slots=True)
class WorldRow:
    world_id: str
    family: str
    pattern: str
    bursts: tuple[BurstSample, ...]
    incomplete_positive_bursts: int
    example: training.SceneCrossingExample | None
    baseline_events: tuple[Any, ...] | None


class ResidualPeakModel(nn.Module):
    """Predict two reusable residual exit heatmap lanes at burst readout."""

    def __init__(self) -> None:
        super().__init__()
        hidden = int(PROTOCOL["hidden_dim"])
        self.input_project = nn.Sequential(nn.Linear(TIME_INPUT_DIM, hidden), nn.ReLU())
        self.temporal = nn.ModuleList(
            live.CausalConvBlock(hidden, int(dilation))
            for dilation in PROTOCOL["time_dilations"]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.ReLU(),
            nn.Linear(hidden, len(live.EVENT_LANES)),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias, -4.0)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        values = self.input_project(features)
        sequence = values.transpose(0, 1).unsqueeze(0)
        for block in self.temporal:
            sequence = block(sequence)
        states = sequence[0].transpose(0, 1)
        mean = states.mean(dim=0).expand_as(states)
        maximum = states.max(dim=0).values.expand_as(states)
        last = states[-1].expand_as(states)
        return self.head(torch.cat((states, mean, maximum, last), dim=-1))


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    json.loads(tmp.read_text(encoding="utf-8"))
    tmp.replace(path)


def _write_state(stage: str, **extra: Any) -> None:
    _write_json(RUN_STATE, {
        "schema_version": 1,
        "kind": f"passage_proposal_owned_residual_peak_decoder_{VARIANT}_run_state",
        "date": "2026-11-06",
        "stage": stage,
        "helper_sha256": sha256_file(Path(__file__)),
        **{key: int(value) for key, value in PROTOCOL.items() if key.endswith("seed")},
        **extra,
    })


def _source_hashes() -> dict[str, str]:
    return {path: sha256_file(ROOT / path) for path in SOURCE_PATHS}


def _source_model() -> tuple[live.SceneCrossingDirectionalModel, dict[str, Any], str]:
    model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError("residual peak decoder requires directional P065")
    return model, metadata, digest


def _assert_source_protocol() -> None:
    if list(source.SOURCE_FPS) != list(PROTOCOL["source_fps"]):
        raise RuntimeError("token-source FPS diverged from frozen protocol")
    if float(source.HISTORY_MS) != float(PROTOCOL["history_ms"]):
        raise RuntimeError("token-source history window diverged from frozen protocol")
    if float(source.WAIT_MS) != float(PROTOCOL["wait_ms"]):
        raise RuntimeError("token-source wait window diverged from frozen protocol")


def _proposal_features(
    timestamps_ms: torch.Tensor,
    proposal_peaks: Sequence[Mapping[str, Any]],
    *,
    normalizer_ms: float,
) -> torch.Tensor:
    count = len(proposal_peaks)
    result = torch.empty((len(timestamps_ms), PROPOSAL_FEATURE_DIM), dtype=torch.float32)
    result[:, 0] = min(1.0, float(count) / PROPOSAL_COUNT_SCALE)
    if not proposal_peaks:
        result[:, 1] = 0.0
        result[:, 2] = 1.0
        return result
    proposal_times = torch.tensor(
        [float(peak["evidence_ms"]) for peak in proposal_peaks], dtype=torch.float64
    )
    distances = (timestamps_ms.to(torch.float64)[:, None] - proposal_times[None, :]).abs()
    result[:, 1] = 0.0
    for proposal_index in range(len(proposal_times)):
        result[int(distances[:, proposal_index].argmin().item()), 1] = 1.0
    result[:, 2] = (
        distances.min(dim=1).values / max(1.0, float(normalizer_ms))
    ).clamp(0.0, 1.0).to(torch.float32)
    return result


@torch.no_grad()
def _prepare_world(
    base: live.SceneCrossingDirectionalModel,
    world: source.TokenWorld,
    *,
    retain_example: bool,
) -> WorldRow:
    example = source._example(world)
    base = base.cpu().eval()
    logits = training._logits_for_examples(
        base, [example], device=torch.device("cpu")
    )[0].cpu()
    thresholds, prominence = training._decoder_settings_from_checkpoint(SOURCE)
    baseline_events = tuple(training._events_for_logits(
        example, logits, thresholds=thresholds, peak_prominence=prominence,
    ))
    exit_truths = [truth for truth in example.truth_events if truth.direction == "exit"]
    observable_exit_truths = [
        truth for truth in exit_truths if truth.key in example.observable_event_keys
    ]
    exit_events = [event for event in baseline_events if event.direction == "exit"]
    _pairs, _matched_events, matched_truth = _match_events_to_truth(
        exit_events,
        observable_exit_truths,
        event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS,
    )
    matched_keys = frozenset(observable_exit_truths[index].key for index in matched_truth)
    hidden = base.exit_expert._forward_hidden(
        example.people.unsqueeze(0),
        example.people_mask.unsqueeze(0),
        example.camera_meta.unsqueeze(0),
    )[0].cpu()
    exit_logits = logits[:, live.DIRECTIONS.index("exit"), :]
    peaks = source._decoded_exit_peaks(
        example, logits, thresholds=thresholds, peak_prominence=prominence,
    )
    normalizer = float(PROTOCOL["history_ms"]) + float(PROTOCOL["wait_ms"])
    bursts: list[BurstSample] = []
    incomplete = 0
    for burst in source._bursts(peaks):
        start_ms = float(burst["left_ms"])
        end_ms = float(burst["right_ms"])
        readout_ms = float(burst["readout_ms"])
        physical = [
            truth for truth in exit_truths
            if start_ms < float(truth.timestamp_ms) <= end_ms + 1e-9
        ]
        observable = all(truth.key in example.observable_event_keys for truth in physical)
        residual = sorted(
            (
                truth for truth in physical
                if truth.key in example.observable_event_keys and truth.key not in matched_keys
            ),
            key=lambda truth: float(truth.timestamp_ms),
        )
        # Keep the last real feature tick strictly before readout so the exact
        # decoder can use readout as its zero-valued right-neighbor flush.
        time_indices = (((world.timestamps_ms >= start_ms - 1e-9) &
                         (world.timestamps_ms < readout_ms - 1e-9))
                        .nonzero(as_tuple=False).flatten().tolist())
        if len(time_indices) < 3:
            continue
        timestamps = world.timestamps_ms[time_indices].cpu()
        relative = torch.tensor([
            (
                (float(world.timestamps_ms[index]) - start_ms) / normalizer,
                (readout_ms - float(world.timestamps_ms[index])) / normalizer,
            )
            for index in time_indices
        ], dtype=torch.float32)
        causal_peaks = [
            peak for peak in peaks
            if start_ms < float(peak["evidence_ms"]) <= end_ms + 1e-9
            and float(peak["decision_ms"]) <= readout_ms + 1e-9
        ]
        proposal = _proposal_features(
            timestamps, causal_peaks, normalizer_ms=normalizer
        )
        features = torch.cat(
            (hidden[time_indices], exit_logits[time_indices], relative, proposal), dim=-1
        ).cpu()
        if features.shape[-1] != TIME_INPUT_DIM:
            raise RuntimeError("residual peak time feature dimension drifted")
        targets = training._event_targets_for(
            timestamps,
            residual,
        )[:, live.DIRECTIONS.index("exit"), :].cpu()
        rendered_centers = int((targets >= 1.0 - 1e-6).sum().item())
        complete = rendered_centers == len(residual)
        supervised = bool(observable and (not residual or complete))
        incomplete += int(observable and bool(residual) and not supervised)
        bursts.append(BurstSample(
            time_features=features,
            timestamps_ms=timestamps,
            targets=targets,
            supervised=supervised,
            residual_count=len(residual),
            readout_ms=readout_ms,
            p065_peak_count=len(causal_peaks),
            p065_peak_timestamps_ms=tuple(float(peak["evidence_ms"]) for peak in causal_peaks),
        ))
    return WorldRow(
        world_id=world.world_id,
        family=world.family,
        pattern=world.pattern,
        bursts=tuple(bursts),
        incomplete_positive_bursts=int(incomplete),
        example=example if retain_example else None,
        baseline_events=baseline_events if retain_example else None,
    )


def _build(
    prefix: str,
    *,
    base: live.SceneCrossingDirectionalModel,
    retain_example: bool,
    prove_feature_parity: bool = False,
) -> tuple[list[WorldRow], dict[str, int]]:
    items, pattern_population = source._selected_items(
        seed=int(PROTOCOL[f"{prefix}_seed"]),
        counts=PROTOCOL[f"{prefix}_source_counts"],
        split=f"{EXPERIMENT_ID}-{prefix}",
    )
    rows = []
    started = time.perf_counter()
    for index, item in enumerate(items, start=1):
        world = source._token_world_for_item(
            item, prove_feature_parity=(prove_feature_parity and index == 1),
        )
        rows.append(_prepare_world(base, world, retain_example=retain_example))
        if index % 8 == 0 or index == len(items):
            print(json.dumps({
                "phase": f"proposal_owned_residual_peak_{prefix}_build",
                "completed": index,
                "total": len(items),
                "seconds": round(time.perf_counter() - started, 3),
            }), flush=True)
    return rows, pattern_population


def _population(rows: Sequence[WorldRow]) -> dict[str, Any]:
    counts = {
        "supervised": 0,
        "zero": 0,
        "positive": 0,
        "multi_residual": 0,
        "incomplete_positive": sum(row.incomplete_positive_bursts for row in rows),
    }
    by_family: dict[str, dict[str, int]] = defaultdict(
        lambda: {"supervised": 0, "zero": 0, "positive": 0, "multi_residual": 0}
    )
    by_pattern: dict[str, dict[str, int]] = defaultdict(
        lambda: {"supervised": 0, "zero": 0, "positive": 0, "multi_residual": 0}
    )
    for row in rows:
        for burst in row.bursts:
            if not burst.supervised:
                continue
            residual = int(burst.residual_count)
            counts["supervised"] += 1
            counts["zero"] += int(residual == 0)
            counts["positive"] += int(residual > 0)
            counts["multi_residual"] += int(residual >= 2)
            for group in (by_family[row.family], by_pattern[row.pattern]):
                group["supervised"] += 1
                group["zero"] += int(residual == 0)
                group["positive"] += int(residual > 0)
                group["multi_residual"] += int(residual >= 2)
    positive_total = int(counts["positive"]) + int(counts["incomplete_positive"])
    return {
        **{key: int(value) for key, value in counts.items()},
        "max_time_steps": max(
            (len(burst.timestamps_ms) for row in rows for burst in row.bursts), default=0
        ),
        "positive_coverage": (
            float(counts["positive"]) / float(positive_total) if positive_total else None
        ),
        "worlds": len(rows),
        "by_family": {key: dict(value) for key, value in sorted(by_family.items())},
        "by_pattern": {key: dict(value) for key, value in sorted(by_pattern.items())},
    }


def _world_stats(row: WorldRow) -> dict[str, int]:
    supervised = [burst for burst in row.bursts if burst.supervised]
    return {
        "zero": sum(int(burst.residual_count == 0) for burst in supervised),
        "positive": sum(int(burst.residual_count > 0) for burst in supervised),
        "multi_residual": sum(int(burst.residual_count >= 2) for burst in supervised),
        "triple": sum(
            int(row.pattern == "triple_exit_close" and burst.residual_count > 0)
            for burst in supervised
        ),
    }


def _partition_stat(rows: Sequence[WorldRow], key: str) -> int:
    return sum(_world_stats(row)[key] for row in rows)


def _split_fit_validation(rows: Sequence[WorldRow]) -> tuple[list[WorldRow], list[WorldRow]]:
    eligible = [row for row in rows if any(burst.supervised for burst in row.bursts)]
    groups: dict[tuple[str, str], list[WorldRow]] = defaultdict(list)
    for row in eligible:
        groups[(row.family, row.pattern)].append(row)
    fit: list[WorldRow] = []
    validation: list[WorldRow] = []
    validation_fraction = 1.0 - float(PROTOCOL["fit_fraction"])
    for key in sorted(groups):
        ordered = sorted(
            groups[key], key=lambda row: hashlib.sha256(row.world_id.encode()).hexdigest()
        )
        if len(ordered) == 1:
            fit.extend(ordered)
            continue
        count = max(1, min(len(ordered) - 1, int(round(len(ordered) * validation_fraction))))
        validation.extend(ordered[:count])
        fit.extend(ordered[count:])

    requirements = {
        "zero": (
            int(POPULATION_GATE["validation_zero_bursts_min"]),
            int(POPULATION_GATE["fit_zero_bursts_min"]),
        ),
        "positive": (
            int(POPULATION_GATE["validation_positive_bursts_min"]),
            int(POPULATION_GATE["fit_positive_bursts_min"]),
        ),
        "multi_residual": (
            int(POPULATION_GATE["validation_multi_residual_bursts_min"]),
            int(POPULATION_GATE["fit_multi_residual_bursts_min"]),
        ),
        "triple": (
            int(POPULATION_GATE["validation_triple_close_positive_min"]),
            int(POPULATION_GATE["fit_triple_close_positive_min"]),
        ),
    }
    # Bidirectional deterministic population repair.  It reads only synthetic
    # target presence, never candidate scores.
    for metric, (validation_min, fit_min) in requirements.items():
        while _partition_stat(validation, metric) < validation_min:
            fit_total = _partition_stat(fit, metric)
            candidates = [
                (hashlib.sha256(row.world_id.encode()).hexdigest(), index)
                for index, row in enumerate(fit)
                if _world_stats(row)[metric] > 0
                and fit_total - _world_stats(row)[metric] >= fit_min
            ]
            if not candidates:
                break
            validation.append(fit.pop(min(candidates)[1]))
        while _partition_stat(fit, metric) < fit_min:
            candidates = []
            for index, row in enumerate(validation):
                stats = _world_stats(row)
                if stats[metric] <= 0:
                    continue
                safe = all(
                    _partition_stat(validation, other) - stats[other] >= other_validation_min
                    for other, (other_validation_min, _other_fit_min) in requirements.items()
                )
                if safe:
                    candidates.append((hashlib.sha256(row.world_id.encode()).hexdigest(), index))
            if not candidates:
                break
            fit.append(validation.pop(min(candidates)[1]))
    return fit, validation


def _require_train_population(population: Mapping[str, Any]) -> None:
    checks = {
        "zero": int(population["zero"]) >= int(POPULATION_GATE["train_zero_bursts_min"]),
        "positive": int(population["positive"]) >= int(POPULATION_GATE["train_positive_bursts_min"]),
        "multi": int(population["multi_residual"]) >= int(POPULATION_GATE["train_multi_residual_bursts_min"]),
        "triple": int(population["by_pattern"].get("triple_exit_close", {}).get("positive", 0)) >= int(POPULATION_GATE["train_triple_close_positive_min"]),
        "handoff_zero": int(population["by_family"].get("handoff_robustness", {}).get("zero", 0)) >= int(POPULATION_GATE["train_handoff_zero_min"]),
        "coverage": float(population.get("positive_coverage") or 0.0) >= float(POPULATION_GATE["train_positive_coverage_min"]),
        "time_steps": int(population["max_time_steps"]) <= int(POPULATION_GATE["max_time_steps_per_burst"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"residual peak train population gate failed {failed}: {dict(population)}")


def _require_fit_validation(fit: Mapping[str, Any], validation: Mapping[str, Any]) -> None:
    checks = {
        "fit_zero": int(fit["zero"]) >= int(POPULATION_GATE["fit_zero_bursts_min"]),
        "fit_positive": int(fit["positive"]) >= int(POPULATION_GATE["fit_positive_bursts_min"]),
        "fit_multi": int(fit["multi_residual"]) >= int(POPULATION_GATE["fit_multi_residual_bursts_min"]),
        "fit_triple": int(fit["by_pattern"].get("triple_exit_close", {}).get("positive", 0)) >= int(POPULATION_GATE["fit_triple_close_positive_min"]),
        "validation_zero": int(validation["zero"]) >= int(POPULATION_GATE["validation_zero_bursts_min"]),
        "validation_positive": int(validation["positive"]) >= int(POPULATION_GATE["validation_positive_bursts_min"]),
        "validation_multi": int(validation["multi_residual"]) >= int(POPULATION_GATE["validation_multi_residual_bursts_min"]),
        "validation_triple": int(validation["by_pattern"].get("triple_exit_close", {}).get("positive", 0)) >= int(POPULATION_GATE["validation_triple_close_positive_min"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"residual peak fit/validation population gate failed {failed}: fit={dict(fit)} validation={dict(validation)}"
        )


def _require_dev_population(train: Mapping[str, Any], dev: Mapping[str, Any]) -> None:
    checks = {
        "train_coverage": float(train.get("positive_coverage") or 0.0) >= float(POPULATION_GATE["train_positive_coverage_min"]),
        "dev_zero": int(dev["zero"]) >= int(POPULATION_GATE["dev_zero_bursts_min"]),
        "dev_positive": int(dev["positive"]) >= int(POPULATION_GATE["dev_positive_bursts_min"]),
        "dev_multi": int(dev["multi_residual"]) >= int(POPULATION_GATE["dev_multi_residual_bursts_min"]),
        "dev_triple": int(dev["by_pattern"].get("triple_exit_close", {}).get("positive", 0)) >= int(POPULATION_GATE["dev_triple_close_positive_min"]),
        "dev_handoff_zero": int(dev["by_family"].get("handoff_robustness", {}).get("zero", 0)) >= int(POPULATION_GATE["dev_handoff_zero_min"]),
        "dev_coverage": float(dev.get("positive_coverage") or 0.0) >= float(POPULATION_GATE["dev_positive_coverage_min"]),
        "dev_time_steps": int(dev["max_time_steps"]) <= int(POPULATION_GATE["max_time_steps_per_burst"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"residual peak dev population gate failed {failed}: dev={dict(dev)}")


def _positive_weights(rows: Sequence[WorldRow]) -> torch.Tensor:
    positives = torch.ones(len(live.EVENT_LANES), dtype=torch.float64)
    supervised_values = torch.full_like(positives, 2.0)
    for row in rows:
        for burst in row.bursts:
            if not burst.supervised:
                continue
            positives += burst.targets.sum(dim=0, dtype=torch.float64)
            supervised_values += torch.full(
                (len(live.EVENT_LANES),), len(burst.targets), dtype=torch.float64
            )
    negatives = supervised_values - positives
    return torch.sqrt(negatives / positives).clamp(min=1.0, max=18.0).to(torch.float32)


def _loss(
    model: ResidualPeakModel,
    rows: Sequence[WorldRow],
    *,
    device: torch.device,
    positive_weights: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    losses: list[torch.Tensor] = []
    supervised = 0
    for row in rows:
        for burst in row.bursts:
            if not burst.supervised:
                continue
            supervised += 1
            logits = model(burst.time_features.to(device))
            targets = burst.targets.to(device)
            losses.append(training._event_focal_loss(
                logits,
                targets,
                positive_weights=positive_weights.to(device),
                supervision_mask=torch.ones_like(targets),
            ))
    if not losses:
        raise RuntimeError("residual peak loss has no supervised bursts")
    return torch.stack(losses).mean(), supervised


@torch.inference_mode()
def _predict_exits(
    model: ResidualPeakModel,
    rows: Sequence[WorldRow],
    *,
    device: torch.device,
    thresholds: tuple[tuple[float, float], ...],
    prominence: float,
) -> dict[str, list[Any]]:
    from pipeline.passage.settlement import SettledEvent

    model.eval()
    output: dict[str, list[Any]] = {}
    for row in rows:
        events = []
        for burst_index, burst in enumerate(row.bursts):
            logits = model(burst.time_features.to(device)).cpu()
            probabilities = torch.sigmoid(logits)
            for lane in range(len(live.EVENT_LANES)):
                decoder = live.SceneCrossingDecoder(
                    thresholds[lane], peak_prominence=prominence
                )
                for timestamp_ms, probability in zip(
                    burst.timestamps_ms.tolist(), probabilities[:, lane].tolist(), strict=True
                ):
                    for decoded in decoder.observe_probabilities(
                        float(timestamp_ms), (0.0, float(probability))
                    ):
                        if decoded.direction == "exit":
                            events.append(SettledEvent(
                                stream_id=row.world_id,
                                direction="exit",
                                emitted_at_ms=float(burst.readout_ms),
                                evidence_ids=(f"proposal-owned-residual-peak:{burst_index}:lane:{lane}",),
                                evidence_timestamps_ms=(float(decoded.evidence_timestamp_ms),),
                                settlement="single",
                            ))
                # Exact decoder flush: readout is the first synthetic zero-valued
                # right neighbor and contains no learned/future observation.
                for decoded in decoder.observe_probabilities(
                    float(burst.readout_ms), (0.0, 0.0)
                ):
                    if decoded.direction == "exit":
                        events.append(SettledEvent(
                            stream_id=row.world_id,
                            direction="exit",
                            emitted_at_ms=float(burst.readout_ms),
                            evidence_ids=(f"proposal-owned-residual-peak:{burst_index}:lane:{lane}",),
                            evidence_timestamps_ms=(float(decoded.evidence_timestamp_ms),),
                            settlement="single",
                        ))
        output[row.world_id] = events
    return output


def _baseline_events(rows: Sequence[WorldRow]) -> dict[str, list[Any]]:
    output = {}
    for row in rows:
        if row.baseline_events is None:
            raise RuntimeError("baseline scoring requires retained events")
        output[row.world_id] = list(row.baseline_events)
    return output


def _candidate_events(
    predicted: Mapping[str, Sequence[Any]], baseline: Mapping[str, Sequence[Any]],
) -> dict[str, list[Any]]:
    return {
        world_id: sorted(
            list(events) + list(predicted.get(world_id, ())),
            key=lambda event: (float(event.emitted_at_ms), str(event.direction), tuple(event.evidence_ids)),
        )
        for world_id, events in baseline.items()
    }


def _score(rows: Sequence[WorldRow], events_by_world: Mapping[str, Sequence[Any]]) -> dict[str, Any]:
    events = []
    truth = []
    observable = set()
    family_by_stream = {}
    for row in rows:
        if row.example is None:
            raise RuntimeError("scoring requires retained examples")
        events.extend(events_by_world.get(row.world_id, ()))
        truth.extend(row.example.truth_events)
        observable.update(row.example.observable_event_keys)
        family_by_stream[row.world_id] = row.family
    return training._score_settled_events(
        events,
        truth_events=truth,
        observable_event_keys=observable,
        family_by_stream=family_by_stream,
        event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS,
    )


def _score_groups(rows: Sequence[WorldRow], events_by_world: Mapping[str, Sequence[Any]]) -> dict[str, Any]:
    result = {"overall": _score(rows, events_by_world), "by_family": {}, "by_pattern": {}}
    for family in sorted({row.family for row in rows}):
        result["by_family"][family] = _score([row for row in rows if row.family == family], events_by_world)
    for pattern in sorted({row.pattern for row in rows}):
        result["by_pattern"][pattern] = _score([row for row in rows if row.pattern == pattern], events_by_world)
    return result


def _increase(left: int | float, right: int | float) -> float:
    return float(max(0.0, float(left) - float(right)))


def _selection_key(candidate: Mapping[str, Any], baseline: Mapping[str, Any], *, validation_loss: float) -> tuple[float, ...]:
    c = candidate["overall"]; b = baseline["overall"]
    ct = candidate["by_pattern"]["triple_exit_close"]; bt = baseline["by_pattern"]["triple_exit_close"]
    cm = candidate["by_family"]["multi_crossing"]; bm = baseline["by_family"]["multi_crossing"]
    cd = candidate["by_family"]["dense_crowd"]; bd = baseline["by_family"]["dense_crowd"]
    cl = candidate["by_family"]["local_multiplicity"]; bl = baseline["by_family"]["local_multiplicity"]
    return (
        _increase(c["duplicates"], b["duplicates"]),
        _increase(c["confusion"]["fp"], b["confusion"]["fp"]),
        _increase(c["wrong_direction"], b["wrong_direction"]),
        _increase(ct["duplicates"], bt["duplicates"]),
        _increase(cm["duplicates"], bm["duplicates"]),
        _increase(cd["confusion"]["fp"], bd["confusion"]["fp"]),
        _increase(cl["confusion"]["fp"], bl["confusion"]["fp"]),
        -float(int(ct["confusion"]["tp"]) - int(bt["confusion"]["tp"])),
        -float(int(cm["confusion"]["tp"]) - int(bm["confusion"]["tp"])),
        -float(int(c["confusion"]["tp"]) - int(b["confusion"]["tp"])),
        float(validation_loss),
    )


def _validation_gate(candidate: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
    c = candidate["overall"]; b = baseline["overall"]
    cm = candidate["by_family"]["multi_crossing"]; bm = baseline["by_family"]["multi_crossing"]
    ct = candidate["by_pattern"]["triple_exit_close"]; bt = baseline["by_pattern"]["triple_exit_close"]
    checks = {
        "overall_tp_gain": int(c["confusion"]["tp"]) >= int(b["confusion"]["tp"]) + int(VALIDATION_GATE["overall_tp_gain_min"]),
        "multi_crossing_tp_gain": int(cm["confusion"]["tp"]) >= int(bm["confusion"]["tp"]) + int(VALIDATION_GATE["multi_crossing_tp_gain_min"]),
        "triple_exit_close_tp_gain": int(ct["confusion"]["tp"]) >= int(bt["confusion"]["tp"]) + int(VALIDATION_GATE["triple_exit_close_tp_gain_min"]),
        "overall_fp": int(c["confusion"]["fp"]) <= int(b["confusion"]["fp"]) + int(VALIDATION_GATE["overall_fp_increase_max"]),
        "overall_duplicates": int(c["duplicates"]) <= int(b["duplicates"]) + int(VALIDATION_GATE["overall_duplicate_increase_max"]),
        "overall_wrong_direction": int(c["wrong_direction"]) <= int(b["wrong_direction"]) + int(VALIDATION_GATE["overall_wrong_direction_increase_max"]),
        "multi_crossing_fp": int(cm["confusion"]["fp"]) <= int(bm["confusion"]["fp"]) + int(VALIDATION_GATE["multi_crossing_fp_increase_max"]),
        "multi_crossing_duplicates": int(cm["duplicates"]) <= int(bm["duplicates"]) + int(VALIDATION_GATE["multi_crossing_duplicate_increase_max"]),
        "triple_exit_close_fp": int(ct["confusion"]["fp"]) <= int(bt["confusion"]["fp"]) + int(VALIDATION_GATE["triple_exit_close_fp_increase_max"]),
        "triple_exit_close_duplicates": int(ct["duplicates"]) <= int(bt["duplicates"]) + int(VALIDATION_GATE["triple_exit_close_duplicate_increase_max"]),
    }
    return {"pass": all(checks.values()), "checks": checks}


def _fp_fn(metric: Mapping[str, Any]) -> int:
    return int(metric["confusion"]["fp"]) + int(metric["confusion"]["fn"])


def _accept(candidate: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
    c = candidate["overall"]; b = baseline["overall"]
    cm = candidate["by_family"]["multi_crossing"]; bm = baseline["by_family"]["multi_crossing"]
    ct = candidate["by_pattern"]["triple_exit_close"]; bt = baseline["by_pattern"]["triple_exit_close"]
    checks = {
        "triple_exit_close_tp_gain": int(ct["confusion"]["tp"]) >= int(bt["confusion"]["tp"]) + int(ACCEPTANCE["triple_exit_close_tp_gain_min"]),
        "triple_exit_close_fp": int(ct["confusion"]["fp"]) <= int(bt["confusion"]["fp"]),
        "triple_exit_close_duplicates": int(ct["duplicates"]) <= int(bt["duplicates"]),
        "triple_exit_close_wrong_direction": int(ct["wrong_direction"]) <= int(bt["wrong_direction"]),
        "multi_crossing_tp_gain": int(cm["confusion"]["tp"]) >= int(bm["confusion"]["tp"]) + int(ACCEPTANCE["multi_crossing_tp_gain_min"]),
        "multi_crossing_fp": int(cm["confusion"]["fp"]) <= int(bm["confusion"]["fp"]),
        "multi_crossing_duplicates": int(cm["duplicates"]) <= int(bm["duplicates"]),
        "multi_crossing_wrong_direction": int(cm["wrong_direction"]) <= int(bm["wrong_direction"]),
        "overall_tp_gain": int(c["confusion"]["tp"]) >= int(b["confusion"]["tp"]) + int(ACCEPTANCE["overall_tp_gain_min"]),
        "overall_fp": int(c["confusion"]["fp"]) <= int(b["confusion"]["fp"]),
        "overall_duplicates": int(c["duplicates"]) <= int(b["duplicates"]),
        "overall_wrong_direction": int(c["wrong_direction"]) <= int(b["wrong_direction"]),
    }
    for family in ("dense_crowd", "local_multiplicity", "continuous_stream", "handoff_robustness", "tangential_edge_transfer"):
        cmf = candidate["by_family"][family]; bmf = baseline["by_family"][family]
        checks[f"{family}_fp_fn"] = _fp_fn(cmf) <= _fp_fn(bmf)
        checks[f"{family}_duplicates"] = int(cmf["duplicates"]) <= int(bmf["duplicates"])
        checks[f"{family}_wrong_direction"] = int(cmf["wrong_direction"]) <= int(bmf["wrong_direction"])
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "overall_tp_gain": int(c["confusion"]["tp"]) - int(b["confusion"]["tp"]),
        "multi_crossing_tp_gain": int(cm["confusion"]["tp"]) - int(bm["confusion"]["tp"]),
        "triple_exit_close_tp_gain": int(ct["confusion"]["tp"]) - int(bt["confusion"]["tp"]),
    }


def _technical_smoke() -> dict[str, Any]:
    _assert_source_protocol()
    torch.manual_seed(TECHNICAL_SEED)
    first = ResidualPeakModel()
    first_digest = hashlib.sha256(b"".join(
        parameter.detach().cpu().contiguous().numpy().tobytes()
        for parameter in first.parameters()
    )).hexdigest()
    torch.randn(1000)
    torch.manual_seed(TECHNICAL_SEED)
    second = ResidualPeakModel()
    second_digest = hashlib.sha256(b"".join(
        parameter.detach().cpu().contiguous().numpy().tobytes()
        for parameter in second.parameters()
    )).hexdigest()
    if first_digest != second_digest:
        raise RuntimeError("residual peak initialization depends on ambient RNG")

    timestamps = torch.arange(0, 1200, 100, dtype=torch.float64)
    features = torch.randn(len(timestamps), TIME_INPUT_DIM, generator=torch.Generator().manual_seed(TECHNICAL_SEED + 1))
    targets = torch.zeros(len(timestamps), len(live.EVENT_LANES), dtype=torch.float32)
    targets[5, 0] = 1.0
    targets[8, 1] = 1.0
    burst = BurstSample(
        time_features=features,
        timestamps_ms=timestamps,
        targets=targets,
        supervised=True,
        residual_count=2,
        readout_ms=1200.0,
        p065_peak_count=1,
        p065_peak_timestamps_ms=(300.0,),
    )
    row = WorldRow("technical", "multi_crossing", "triple_exit_close", (burst,), 0, None, None)
    weights = _positive_weights([row])
    loss, supervised = _loss(first, [row], device=torch.device("cpu"), positive_weights=weights)
    loss.backward()
    finite_gradient = all(
        parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
        for parameter in first.parameters()
    )
    if not bool(torch.isfinite(loss)) or not finite_gradient:
        raise RuntimeError("residual peak technical loss/gradient is not finite")
    source_model, metadata, _digest = _source_model()
    thresholds = tuple(tuple(float(value) for value in lane) for lane in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    # Initial logits have sigmoid(-4) and must not decode at P065 thresholds.
    initial_prob = float(torch.sigmoid(first.head[-1].bias.detach()).max().item())
    min_exit_threshold = min(float(lane[live.DIRECTIONS.index("exit")]) for lane in thresholds)
    if initial_prob >= min_exit_threshold:
        raise RuntimeError("residual peak epoch-zero bias can cross P065 exit threshold")
    smoke_counts = {
        "multi_crossing": 8,
        "continuous_stream": 2,
        "local_multiplicity": 8,
        "handoff_robustness": 2,
        "dense_crowd": 4,
        "tangential_edge_transfer": 2,
    }
    items, _patterns = source._selected_items(
        seed=TECHNICAL_SEED,
        counts=smoke_counts,
        split=f"{EXPERIMENT_ID}-smoke",
    )
    prepared = []
    for index, item in enumerate(items[:8]):
        world = source._token_world_for_item(item, prove_feature_parity=(index == 0))
        prepared.append(_prepare_world(source_model, world, retain_example=False))
    proposal_bursts = sum(
        int(burst.p065_peak_count > 0) for row_value in prepared for burst in row_value.bursts
    )
    max_time_steps = max(
        (len(burst.timestamps_ms) for row_value in prepared for burst in row_value.bursts), default=0
    )
    if proposal_bursts < 1 or max_time_steps > int(POPULATION_GATE["max_time_steps_per_burst"]):
        raise RuntimeError("residual peak smoke lacks bounded P065 proposal burst")
    return {
        "schema_version": 1,
        "kind": "passage_proposal_owned_residual_peak_decoder_routing_smoke",
        "date": "2026-11-06",
        "variant": VARIANT,
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "helper_sha256": sha256_file(Path(__file__)),
        "token_source_sha256": sha256_file(Path(source.__file__)),
        "source_p065_sha256": sha256_file(SOURCE),
        "time_input_dim": TIME_INPUT_DIM,
        "residual_lanes": len(live.EVENT_LANES),
        "epoch_zero_max_probability": initial_prob,
        "minimum_p065_exit_threshold": min_exit_threshold,
        "safe_epoch_zero_residual_events": 0,
        "finite_loss": True,
        "finite_gradient": True,
        "supervised_bursts": supervised,
        "positive_weights": weights.tolist(),
        "feature_parity": True,
        "proposal_bursts": proposal_bursts,
        "max_time_steps": max_time_steps,
        "same_seed_parameter_digest_equal_after_rng_consumption": True,
        "thresholds": metadata["thresholds"],
        "peak_prominence": prominence,
        "policy": "Technical-only smoke; no train/dev generation, epoch selection, candidate scoring, holdout, or reviewed-real evidence.",
    }


def _freeze_payload() -> dict[str, Any]:
    _assert_source_protocol()
    if not SMOKE.is_file():
        raise FileNotFoundError(f"technical smoke must precede freeze: {SMOKE}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if smoke.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("residual peak smoke does not match helper")
    return {
        "schema_version": 1,
        "kind": f"passage_proposal_owned_residual_peak_decoder_{VARIANT}_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_train_or_dev_generation",
        "variant": VARIANT,
        "split_namespace": EXPERIMENT_ID,
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": "Can proposal-owned residual heatmap peaks recover close P065-missed exits without a learned count/person decoder and without duplicate re-arm?",
        "production_baseline": {"path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256_file(SOURCE)},
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "validation_gate": VALIDATION_GATE,
        "independent_dev_acceptance": ACCEPTANCE,
        "architecture": (
            "Every P065 event remains exact. Frozen P065 exit hidden state, exit logits, burst-relative time, and causal decoded-P065 proposal count/impulse/distance feed a 64-d residual temporal CNN. A retrospective readout at the frozen burst deadline predicts two reusable residual exit heatmap lanes. No learned count, person selector, identity, threshold, or post-filter."
        ),
        "causality": "All learned inputs stop strictly before burst readout. The exact decoder is flushed by a fixed zero-valued right neighbor at readout; no future observation or settlement outcome is read.",
        "identity_policy": "No tracker ID, route ID, actor identity, recognition identity, ReID, or cross-camera identity enters learned tensors. Synthetic actor identity is used only offline to determine unmatched truth after runtime features exist.",
        "decoder_contract": "Residual lanes use the exact P065 per-lane exit thresholds and exact P065 peak prominence; no calibration or threshold search.",
        "event_target_contract": "Standard Passage reusable two-lane temporal heatmaps centered at truth timestamp plus P065 decision delay. Only observable P065-unmatched exit truths are residual positives. Ambiguous/unrenderable positives are excluded and bounded by >=0.90 positive coverage.",
        "selection_contract": "Epoch zero is eligible and emits no residual events. Select validation safety first, then triple/multi/overall TP gain, then fit-derived standard focal loss. Independent dev is generated only after a selected validation checkpoint has real settled TP gain with no frozen FP/duplicate/wrong-direction regression.",
        "if_passes": "Freeze a fresh synthetic holdout with close multiplicity plus broad unmined safety coverage before any reviewed-real veto.",
        "if_fails": ACCEPTANCE["failure"],
        "technical_smoke": {"path": str(SMOKE.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256_file(SMOKE)},
        "retry_provenance": RETRY_PROVENANCE,
        "helper_sha256": sha256_file(Path(__file__)),
        "token_source_sha256": sha256_file(Path(source.__file__)),
        "owner_sources": _source_hashes(),
    }


def _freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists() or RUN_STATE.exists() or SELECTED_STATE.exists() or BRANCH.exists():
        raise FileExistsError("residual peak freeze/run artifacts already exist")
    payload = _freeze_payload()
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing freeze: {FREEZE}")
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in (
        "production_baseline", "protocol", "population_gate", "validation_gate",
        "independent_dev_acceptance", "architecture", "causality", "identity_policy",
        "decoder_contract", "event_target_contract", "selection_contract", "technical_smoke",
        "retry_provenance", "helper_sha256", "token_source_sha256", "owner_sources",
    ):
        if frozen.get(key) != expected.get(key):
            raise RuntimeError(f"residual peak freeze mismatch: {key}")
    return frozen


def _write_failure(stage: str, error: Exception, **evidence: Any) -> dict[str, Any]:
    result = {
        "schema_version": 1,
        "kind": f"passage_proposal_owned_residual_peak_decoder_{VARIANT}_result",
        "date": "2026-11-06",
        "decision": "reject_before_holdout",
        "failure_stage": stage,
        "failure": {"type": type(error).__name__, "message": str(error)},
        "synthetic_only": True,
        "reviewed_real_used": False,
        "holdout_used": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
        **{key: value for key, value in evidence.items() if value is not None},
    }
    _write_json(RESULT, result)
    _write_state("completed", decision=result["decision"], failure_stage=stage)
    return result


def _run() -> dict[str, Any]:
    frozen = _require_freeze()
    if RESULT.exists() or RUN_STATE.exists() or SELECTED_STATE.exists() or BRANCH.exists():
        raise RuntimeError("residual peak fresh run artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("residual peak training requires CUDA")
    base, metadata, source_sha = _source_model()
    if source_sha != frozen["production_baseline"]["sha256"]:
        raise RuntimeError("P065 changed after residual peak freeze")
    thresholds = tuple(tuple(float(value) for value in lane) for lane in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    train_population = fit_population = validation_population = dev_population = None
    history = None
    selected_epoch = None
    selected_validation_baseline = selected_validation_candidate = None
    positive_weights = None
    stage = "train_generation"
    with exclusive_heavy_job(ROOT, action=EXPERIMENT_ID):
        try:
            _write_state(stage)
            train_rows, train_patterns = _build("train", base=base, retain_example=True)
            train_population = _population(train_rows)
            train_population["pattern_population"] = train_patterns
            stage = "frozen_train_population_gate"
            _write_state(stage, train_worlds=len(train_rows))
            _require_train_population(train_population)
            fit_rows, validation_rows = _split_fit_validation(train_rows)
            fit_population = _population(fit_rows)
            validation_population = _population(validation_rows)
            stage = "fit_validation_population_gate"
            _write_state(stage, fit_worlds=len(fit_rows), validation_worlds=len(validation_rows))
            _require_fit_validation(fit_population, validation_population)
            positive_weights = _positive_weights(fit_rows)
            validation_baseline_events = _baseline_events(validation_rows)
            selected_validation_baseline = _score_groups(validation_rows, validation_baseline_events)

            torch.manual_seed(int(PROTOCOL["model_seed"]))
            random.seed(int(PROTOCOL["model_seed"]))
            torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))
            torch.use_deterministic_algorithms(True)
            torch.set_num_threads(1)
            device = torch.device("cuda")
            model = ResidualPeakModel().to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=float(PROTOCOL["learning_rate"]), weight_decay=float(PROTOCOL["weight_decay"])
            )
            rng = random.Random(int(PROTOCOL["model_seed"]))
            history = []
            model.eval()
            with torch.inference_mode():
                initial_loss_tensor, initial_supervised = _loss(
                    model, validation_rows, device=device, positive_weights=positive_weights
                )
                initial_loss = float(initial_loss_tensor.cpu())
                initial_predicted = _predict_exits(
                    model, validation_rows, device=device, thresholds=thresholds, prominence=prominence
                )
                if any(initial_predicted.values()):
                    raise RuntimeError("safe epoch-zero residual peak model emitted events")
                initial_candidate = _score_groups(
                    validation_rows, _candidate_events(initial_predicted, validation_baseline_events)
                )
            best_key = _selection_key(initial_candidate, selected_validation_baseline, validation_loss=initial_loss)
            best_state = deepcopy(model.state_dict())
            best_loss = initial_loss
            selected_epoch = 0
            print(json.dumps({
                "phase": "proposal_owned_residual_peak_train_initial",
                "epoch": 0,
                "validation_loss": initial_loss,
                "validation_supervised_bursts": initial_supervised,
                "selection_key": list(best_key),
            }), flush=True)
            stage = "model_training"
            for epoch in range(1, int(PROTOCOL["epochs"]) + 1):
                _write_state(stage, epoch=epoch, selected_epoch=selected_epoch)
                model.train()
                ordered = list(fit_rows)
                rng.shuffle(ordered)
                total = 0.0
                batches = 0
                batch_size = int(PROTOCOL["batch_worlds"])
                for start in range(0, len(ordered), batch_size):
                    batch = ordered[start:start + batch_size]
                    optimizer.zero_grad(set_to_none=True)
                    loss, _supervised = _loss(model, batch, device=device, positive_weights=positive_weights)
                    loss.backward()
                    optimizer.step()
                    total += float(loss.detach().cpu())
                    batches += 1
                model.eval()
                with torch.inference_mode():
                    val_loss_tensor, val_supervised = _loss(
                        model, validation_rows, device=device, positive_weights=positive_weights
                    )
                    predicted = _predict_exits(
                        model, validation_rows, device=device, thresholds=thresholds, prominence=prominence
                    )
                    candidate = _score_groups(
                        validation_rows, _candidate_events(predicted, validation_baseline_events)
                    )
                val_loss = float(val_loss_tensor.cpu())
                key = _selection_key(candidate, selected_validation_baseline, validation_loss=val_loss)
                row = {
                    "epoch": epoch,
                    "train_loss": total / max(1, batches),
                    "validation_loss": val_loss,
                    "validation_supervised_bursts": val_supervised,
                    "selection_key": list(key),
                    "validation_overall": {
                        "tp": int(candidate["overall"]["confusion"]["tp"]),
                        "fp": int(candidate["overall"]["confusion"]["fp"]),
                        "fn": int(candidate["overall"]["confusion"]["fn"]),
                        "duplicates": int(candidate["overall"]["duplicates"]),
                    },
                }
                history.append(row)
                print(json.dumps({"phase": "proposal_owned_residual_peak_train", **row}), flush=True)
                if tuple(key) < tuple(best_key):
                    best_key = tuple(key)
                    best_state = deepcopy(model.state_dict())
                    best_loss = val_loss
                    selected_epoch = epoch
            model.load_state_dict(best_state)
            model.eval()
            with torch.inference_mode():
                selected_predicted = _predict_exits(
                    model, validation_rows, device=device, thresholds=thresholds, prominence=prominence
                )
                selected_validation_candidate = _score_groups(
                    validation_rows, _candidate_events(selected_predicted, validation_baseline_events)
                )
            validation_gate = _validation_gate(selected_validation_candidate, selected_validation_baseline)
            if not validation_gate["pass"]:
                stage = "validation_runtime_gain_gate"
                raise RuntimeError(
                    f"residual peak validation gate failed: {validation_gate}; selected_epoch={selected_epoch}"
                )

            SELECTED_STATE.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "kind": f"proposal_owned_residual_peak_decoder_{VARIANT}_selected_state",
                "source_p065_sha256": source_sha,
                "protocol": PROTOCOL,
                "selected_epoch": int(selected_epoch),
                "selected_validation_key": list(best_key),
                "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
            }, SELECTED_STATE)
            stage = "independent_dev_generation"
            _write_state(stage, selected_epoch=selected_epoch)
            dev_rows, dev_patterns = _build("dev", base=base, retain_example=True)
            dev_population = _population(dev_rows)
            dev_population["pattern_population"] = dev_patterns
            stage = "frozen_train_dev_population_gate"
            _write_state(stage, selected_epoch=selected_epoch, dev_worlds=len(dev_rows))
            _require_dev_population(train_population, dev_population)
            if _source_hashes() != frozen["owner_sources"] or sha256_file(Path(source.__file__)) != frozen["token_source_sha256"]:
                raise RuntimeError("Passage scored sources changed during residual peak run")
            stage = "independent_dev_scoring"
            baseline_events = _baseline_events(dev_rows)
            with torch.inference_mode():
                predicted = _predict_exits(
                    model, dev_rows, device=device, thresholds=thresholds, prominence=prominence
                )
            baseline = _score_groups(dev_rows, baseline_events)
            candidate = _score_groups(dev_rows, _candidate_events(predicted, baseline_events))
            acceptance = _accept(candidate, baseline)
        except Exception as error:
            return _write_failure(
                stage,
                error,
                protocol=PROTOCOL,
                population_gate=POPULATION_GATE,
                validation_gate=VALIDATION_GATE,
                train_population=train_population,
                fit_population=fit_population,
                validation_population=validation_population,
                dev_population=dev_population,
                positive_weights=(positive_weights.tolist() if positive_weights is not None else None),
                selected_epoch=selected_epoch,
                selected_validation_baseline=selected_validation_baseline,
                selected_validation_candidate=selected_validation_candidate,
                train_history=history,
            )

    decision = "eligible_for_fresh_residual_peak_holdout" if acceptance["pass"] else "reject_before_holdout"
    if acceptance["pass"]:
        torch.save({
            "kind": f"proposal_owned_residual_peak_decoder_{VARIANT}_branch",
            "source_p065_sha256": source_sha,
            "protocol": PROTOCOL,
            "selected_epoch": int(selected_epoch),
            "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        }, BRANCH)
    result = {
        "schema_version": 1,
        "kind": f"passage_proposal_owned_residual_peak_decoder_{VARIANT}_result",
        "date": "2026-11-06",
        "decision": decision,
        "synthetic_only": True,
        "reviewed_real_used": False,
        "holdout_used": False,
        "production_action": "none_P065_retained",
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "validation_gate": _validation_gate(selected_validation_candidate, selected_validation_baseline),
        "acceptance": acceptance,
        "selected_epoch": int(selected_epoch),
        "selected_validation_loss": best_loss,
        "selected_validation_runtime_key": list(best_key),
        "selected_validation_baseline": selected_validation_baseline,
        "selected_validation_candidate": selected_validation_candidate,
        "train_history": history,
        "train_population": train_population,
        "fit_population": fit_population,
        "validation_population": validation_population,
        "dev_population": dev_population,
        "positive_weights": positive_weights.tolist(),
        "baseline_dev": baseline,
        "candidate_dev": candidate,
        "helper_sha256": sha256_file(Path(__file__)),
        "token_source_sha256": sha256_file(Path(source.__file__)),
        "seed_disposition": {
            f"train_seed_{PROTOCOL['train_seed']}": "consumed_do_not_reuse",
            f"dev_seed_{PROTOCOL['dev_seed']}": "consumed_do_not_reuse",
            f"model_seed_{PROTOCOL['model_seed']}": "consumed_do_not_reuse",
        },
    }
    _write_json(RESULT, result)
    _write_state("completed", decision=decision, selected_epoch=selected_epoch)
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("v1", "v2"), default="v1")
    parser.add_argument("--technical-smoke", action="store_true")
    parser.add_argument("--freeze-payload", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args(argv)
    _configure_variant(args.variant)
    lower_current_process_priority()
    if args.technical_smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True))
        return
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True))
        return
    if args.freeze:
        print(json.dumps(_freeze(), indent=2, sort_keys=True))
        return
    result = _run()
    print(json.dumps({
        "decision": result.get("decision"),
        "selected_epoch": result.get("selected_epoch"),
        "acceptance": result.get("acceptance"),
        "failure_stage": result.get("failure_stage"),
        "failure": result.get("failure"),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
