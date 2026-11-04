"""Synthetic gate for anonymous person-time residual event queries.

Frozen P065 decoded exit peaks create the already-qualified bounded burst
owners and every P065 event remains exact. Two learned residual queries attend
directly to all runtime-visible anonymous person-time tokens inside each burst
and predict only an explicit event/null state plus one event time. No tracker
ID, route ID, actor identity, cross-camera identity, candidate pruning, pointer
or learned decision threshold enters the model.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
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
from pipeline.passage.training.train import (
    DEFAULT_EVENT_ASSOCIATION_MS,
    _match_events_to_truth,
)
from pipeline.passage.training.curriculum import DEFAULT_COUNTS, CurriculumCounts, build_curriculum
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file, source_bindings

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
V1_RESULT = ROOT / "pipeline/passage/benchmark/receipts/burst-residual-token-query-v1-result-20261104.json"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/burst-residual-token-query-v2-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/burst-residual-token-query-v2-result-20261104.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/burst-residual-token-query-v2-smoke-20261104.json"
RAW_TOKEN_CENSUS = ROOT / "pipeline/passage/benchmark/receipts/burst-residual-anonymous-token-census-v1-20261104.json"
RAW_PEAK_CLOSURE = ROOT / "pipeline/passage/benchmark/receipts/close-raw-peak-proposal-census-v1-20261104.json"
ADDITIVE_V4 = ROOT / "pipeline/passage/benchmark/receipts/burst-residual-event-set-information-v4-result-20261104.json"
ASSIGNMENT_DIAG = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-v4-assignment-failure-diagnosis-20261104.json"
)

TECHNICAL_SEED = 2026120120
PROTOCOL = {
    "train_seed": 2026120121,
    "dev_seed": 2026120122,
    "model_seed": 2026120123,
    "train_source_counts": {
        "multi_crossing": 144,
        "continuous_stream": 24,
        "local_multiplicity": 144,
        "handoff_robustness": 8,
        "dense_crowd": 96,
        "tangential_edge_transfer": 16,
    },
    "dev_source_counts": {
        "multi_crossing": 72,
        "continuous_stream": 24,
        "local_multiplicity": 72,
        "handoff_robustness": 8,
        "dense_crowd": 64,
        "tangential_edge_transfer": 16,
    },
    "source_fps": (15.0, 20.0, 30.0),
    "close_gap_ms": 750.0,
    "history_ms": 1500.0,
    "wait_ms": 1500.0,
    "max_events_per_burst": 2,
    "query_count": 2,
    "query_dim": 64,
    "time_loss_weight": 2.0,
    "existence_boundary_logit": 0.0,
    "epochs": 10,
    "batch_size": 4,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "fit_fraction": 0.8,
    "dataset_workers": 2,
    "cache_scale": 1e-9,
}

PATTERN_SELECTION = {
    "multi_crossing": ("triple_exit_close", "triple_exit_staggered"),
    "local_multiplicity": ("local_double_exit", "local_exit_single_confuser"),
}

POPULATION_GATE = {
    "train_zero_bursts_min": 64,
    "dev_zero_bursts_min": 32,
    "train_positive_bursts_min": 16,
    "dev_positive_bursts_min": 8,
    "train_count2_bursts_min": 2,
    "dev_count2_bursts_min": 1,
    "train_triple_close_positive_min": 8,
    "dev_triple_close_positive_min": 4,
    "fit_zero_bursts_min": 40,
    "validation_zero_bursts_min": 8,
    "fit_positive_bursts_min": 8,
    "validation_positive_bursts_min": 2,
    "fit_count2_bursts_min": 1,
    "fit_triple_close_positive_min": 4,
    "validation_triple_close_positive_min": 1,
    "overflow_bursts_max": 0,
}

ACCEPTANCE = {
    "triple_exit_close_tp_gain_min": 3,
    "triple_exit_close_fp_nonincrease": True,
    "triple_exit_close_duplicates_nonincrease": True,
    "triple_exit_close_wrong_direction_nonincrease": True,
    "local_double_exit_fp_nonincrease": True,
    "local_double_exit_fn_nonincrease": True,
    "local_double_exit_duplicates_nonincrease": True,
    "local_double_exit_wrong_direction_nonincrease": True,
    "multi_crossing_tp_gain_min": 3,
    "multi_crossing_fp_nonincrease": True,
    "multi_crossing_duplicates_nonincrease": True,
    "multi_crossing_wrong_direction_nonincrease": True,
    "local_multiplicity_fp_nonincrease": True,
    "local_multiplicity_fn_nonincrease": True,
    "local_multiplicity_duplicates_nonincrease": True,
    "local_multiplicity_wrong_direction_nonincrease": True,
    "overall_fp_nonincrease": True,
    "overall_duplicates_nonincrease": True,
    "overall_wrong_direction_nonincrease": True,
    "overall_tp_gain_min": 3,
    "dense_fp_nonincrease": True,
    "dense_fn_nonincrease": True,
    "dense_duplicates_nonincrease": True,
    "dense_wrong_direction_nonincrease": True,
    "continuous_fp_fn_nonincrease": True,
    "continuous_duplicates_nonincrease": True,
    "continuous_wrong_direction_nonincrease": True,
    "handoff_fp_fn_nonincrease": True,
    "handoff_duplicates_nonincrease": True,
    "handoff_wrong_direction_nonincrease": True,
    "tangential_fp_fn_nonincrease": True,
    "tangential_duplicates_nonincrease": True,
    "tangential_wrong_direction_nonincrease": True,
    "failure": "Reject before runtime integration or holdout. Do not tune burst ownership, query count, existence boundary, loss weights, pattern strata, family counts, token pruning, additive post-filters, or consumed seeds on independent dev.",
}
@dataclass(slots=True)
class BurstExample:
    example: training.SceneCrossingExample
    pattern: str


def _example_for_item(item) -> BurstExample:
    return BurstExample(example=training._example_for_item(item), pattern=str(getattr(item.world, "pattern", "unknown")))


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
    source_counts = PROTOCOL[f"{prefix}_source_counts"]
    items = build_curriculum(
        split=f"burst-event-set-{prefix}",
        counts=_counts(source_counts),
        base_seed=int(seed),
    )
    selected = []
    pattern_counts = Counter()
    for item in items:
        family = str(item.family)
        pattern = str(getattr(item.world, "pattern", "unknown"))
        patterns = PATTERN_SELECTION.get(family)
        if patterns is not None and pattern not in patterns:
            continue
        pattern_counts[(family, pattern)] += 1
        selected.append(
            training._apply_source_fps_domain_randomization(
                item,
                PROTOCOL["source_fps"],
            )
        )

    multiplier = 2 if prefix == "train" else 1
    expected = {
        ("multi_crossing", "triple_exit_close"): 12 * multiplier,
        ("multi_crossing", "triple_exit_staggered"): 12 * multiplier,
        ("local_multiplicity", "local_double_exit"): 12 * multiplier,
        ("local_multiplicity", "local_exit_single_confuser"): 12 * multiplier,
    }
    for key, count in expected.items():
        if int(pattern_counts.get(key, 0)) != count:
            raise RuntimeError(
                f"burst event-set source pattern count changed: {key}="
                f"{pattern_counts.get(key, 0)} expected={count}"
            )
    return tuple(selected), {
        f"{family}:{pattern}": int(count)
        for (family, pattern), count in sorted(pattern_counts.items())
    }


def _cached_examples_for_items(
    *,
    split: str,
    seed: int,
    counts: Mapping[str, int],
    items: Sequence[Any],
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
    selected: list[BurstExample] = []
    for item in items:
        world_id = str(item.world.world_id)
        example = by_world.get(world_id)
        if example is None:
            raise RuntimeError(f"cached token-query example missing selected world: {world_id}")
        selected.append(
            BurstExample(
                example=example,
                pattern=str(getattr(item.world, "pattern", "unknown")),
            )
        )
    return selected


def _cached_selected_examples(
    prefix: str,
) -> tuple[list[BurstExample], dict[str, int]]:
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


@dataclass(slots=True)
class BurstRow:
    world_id: str
    family: str
    pattern: str
    encoded: torch.Tensor
    mask: torch.Tensor
    meta: torch.Tensor
    timestamps_ms: torch.Tensor
    anchor_indices: torch.Tensor
    interval_starts_ms: torch.Tensor
    interval_ends_ms: torch.Tensor
    readout_ms: torch.Tensor
    owner_meta: torch.Tensor
    count_targets: torch.Tensor
    time_targets: torch.Tensor
    supervision: torch.Tensor
    example: training.SceneCrossingExample | None


class ResidualTokenQueryModel(nn.Module):
    """Two identity-free residual-event queries over anonymous burst tokens."""
    def __init__(self) -> None:
        super().__init__(); dim=int(PROTOCOL["query_dim"]); token_input=live.PERSON_EMBED_DIM+live.CAMERA_META_DIM+1+len(live.CAMERA_ROLES)
        self.token_key=nn.Linear(token_input,dim); self.token_value=nn.Linear(token_input,dim); self.owner_project=nn.Linear(3,dim)
        self.queries=nn.Parameter(torch.empty(int(PROTOCOL["query_count"]),dim)); nn.init.normal_(self.queries,mean=0.0,std=dim**-0.5)
        self.norm=nn.LayerNorm(dim); self.exist_head=nn.Linear(dim,1); self.time_head=nn.Linear(dim,1)
    def forward_tokens(self,tokens:torch.Tensor,owner_meta:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
        query=self.queries+self.owner_project(owner_meta).unsqueeze(0)
        if tokens.numel()==0: context=torch.zeros_like(query)
        else:
            keys=self.token_key(tokens); values=self.token_value(tokens); scores=torch.matmul(query,keys.transpose(0,1))/(float(query.shape[-1])**0.5)
            context=torch.matmul(torch.softmax(scores,dim=-1),values)
        hidden=self.norm(query+context)
        return self.exist_head(hidden).squeeze(-1),self.time_head(hidden).squeeze(-1)


def _burst_tokens(row:BurstRow,burst_index:int,*,device:torch.device)->torch.Tensor:
    start_ms=float(row.interval_starts_ms[burst_index]); end_ms=float(row.interval_ends_ms[burst_index]); width=max(1e-6,end_ms-start_ms)
    time_mask=(row.timestamps_ms>=start_ms-1e-9)&(row.timestamps_ms<=end_ms+1e-9); parts:list[torch.Tensor]=[]
    for time_index in time_mask.nonzero(as_tuple=False).flatten().tolist():
        fraction=(float(row.timestamps_ms[time_index])-start_ms)/width
        for role_index in range(len(live.CAMERA_ROLES)):
            valid=row.mask[time_index,role_index]
            if not bool(valid.any()): continue
            encoded=row.encoded[time_index,role_index][valid]; count=encoded.shape[0]; meta=row.meta[time_index,role_index].expand(count,-1)
            time_value=encoded.new_full((count,1),float(fraction)); role=encoded.new_zeros((count,len(live.CAMERA_ROLES))); role[:,role_index]=1.0
            parts.append(torch.cat((encoded,meta,time_value,role),dim=-1))
    width_dim=live.PERSON_EMBED_DIM+live.CAMERA_META_DIM+1+len(live.CAMERA_ROLES)
    return (torch.cat(parts,dim=0) if parts else row.encoded.new_zeros((0,width_dim))).to(device)


def _decoded_exit_peaks(
    example: training.SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> list[dict[str, Any]]:
    probabilities = torch.sigmoid(logits.detach().cpu()).tolist()
    decoders = tuple(
        live.SceneCrossingDecoder(
            thresholds[lane],
            peak_prominence=peak_prominence,
        )
        for lane in range(len(thresholds))
    )
    peaks: list[dict[str, Any]] = []
    for timestamp_ms, scores in zip(
        example.timestamps_ms.tolist(), probabilities, strict=True
    ):
        for lane_index, decoder in enumerate(decoders):
            lane_scores = tuple(float(row[lane_index]) for row in scores)
            for decoded in decoder.observe_probabilities(timestamp_ms, lane_scores):
                if decoded.direction != "exit":
                    continue
                peaks.append(
                    {
                        "lane": int(lane_index),
                        "evidence_ms": float(decoded.evidence_timestamp_ms),
                        "decision_ms": float(decoded.decision_timestamp_ms),
                        "confidence": float(decoded.confidence),
                    }
                )
    return sorted(
        peaks,
        key=lambda row: (
            float(row["decision_ms"]),
            float(row["evidence_ms"]),
            int(row["lane"]),
        ),
    )


def _bursts(peaks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    bursts: list[dict[str, Any]] = []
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
            grouped.append(dict(peaks[index]))
            index += 1
        left_ms = max(
            previous_right,
            evidence_ms - float(PROTOCOL["history_ms"]),
        )
        right_ms = evidence_ms + float(PROTOCOL["wait_ms"])
        bursts.append(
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
    return bursts


def _burst_schedule(
    example: training.SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
    matched_exit_keys: frozenset[str],
):
    timestamps = [float(value) for value in example.timestamps_ms.tolist()]
    if len(timestamps) < 2:
        raise RuntimeError("burst event-set example has fewer than two feature ticks")
    peaks = _decoded_exit_peaks(
        example,
        logits,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
    )
    bursts = _bursts(peaks)
    physical_exits = sorted(
        (
            float(truth.timestamp_ms),
            truth.key in example.observable_event_keys,
            truth.key not in matched_exit_keys,
        )
        for truth in example.truth_events
        if truth.direction == "exit"
    )
    anchors: list[int] = []
    starts: list[float] = []
    ends: list[float] = []
    readouts: list[float] = []
    owner_meta: list[list[float]] = []
    counts: list[int] = []
    fractions: list[list[float]] = []
    supervision: list[bool] = []
    overflow = 0
    max_events = int(PROTOCOL["max_events_per_burst"])
    normalizer = float(PROTOCOL["history_ms"]) + float(PROTOCOL["wait_ms"])
    for burst in bursts:
        interval_start = float(burst["left_ms"])
        interval_end = float(burst["right_ms"])
        readout = float(burst["readout_ms"])
        anchor = max(
            index
            for index, timestamp in enumerate(timestamps)
            if timestamp <= readout + 1e-9
        )
        physical = [
            (value, observable, residual)
            for value, observable, residual in physical_exits
            if interval_start < value <= interval_end + 1e-9
        ]
        burst_supervised = all(observable for _value, observable, _residual in physical)
        events = [
            value
            for value, observable, residual in physical
            if observable and residual
        ]
        overflow += int(burst_supervised and len(events) > max_events)
        clipped = events[:max_events]
        width = max(1e-6, interval_end - interval_start)
        target = [(value - interval_start) / width for value in clipped]
        target += [0.0] * (max_events - len(target))
        anchors.append(anchor)
        starts.append(interval_start)
        ends.append(interval_end)
        readouts.append(readout)
        owner_meta.append(
            [
                (readout - float(burst["anchor_evidence_ms"])) / normalizer,
                width / normalizer,
                float(burst["decoded_peak_count"]) / max_events,
            ]
        )
        counts.append(min(len(events), max_events))
        fractions.append(target)
        supervision.append(burst_supervised)
    return (
        torch.tensor(anchors, dtype=torch.long),
        torch.tensor(starts, dtype=torch.float64),
        torch.tensor(ends, dtype=torch.float64),
        torch.tensor(readouts, dtype=torch.float64),
        torch.tensor(owner_meta, dtype=torch.float32).reshape(-1, 3),
        torch.tensor(counts, dtype=torch.long),
        torch.tensor(fractions, dtype=torch.float32).reshape(-1, max_events),
        torch.tensor(supervision, dtype=torch.bool),
        overflow,
    )


@torch.inference_mode()
def _prepare_one(base:live.SceneCrossingDirectionalModel,wrapped:BurstExample,*,thresholds:tuple[tuple[float,float],...],peak_prominence:float,expert:live.SceneCrossingModel,retain_example:bool)->tuple[BurstRow,int]:
    example=wrapped.example; logits=training._logits_for_examples(base,[example],device=torch.device("cpu"))[0]
    baseline_events=training._events_for_logits(example,logits,thresholds=thresholds,peak_prominence=peak_prominence)
    exit_truths=[truth for truth in example.truth_events if truth.direction=="exit"]; exit_events=[event for event in baseline_events if event.direction=="exit"]
    _pairs,_matched_events,matched_truth=_match_events_to_truth(exit_events,exit_truths,event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS)
    matched_exit_keys=frozenset(exit_truths[index].key for index in matched_truth); encoded=expert.person(example.people.unsqueeze(0))[0].cpu()
    anchors,starts,ends,readouts,owner_meta,counts,times,supervision,row_overflow=_burst_schedule(example,logits,thresholds=thresholds,peak_prominence=peak_prominence,matched_exit_keys=matched_exit_keys)
    return BurstRow(world_id=example.world_id,family=example.family,pattern=wrapped.pattern,encoded=encoded,mask=example.people_mask.cpu(),meta=example.camera_meta.cpu(),timestamps_ms=example.timestamps_ms.cpu(),anchor_indices=anchors,interval_starts_ms=starts,interval_ends_ms=ends,readout_ms=readouts,owner_meta=owner_meta,count_targets=counts,time_targets=times,supervision=supervision,example=example if retain_example else None),int(row_overflow)


@torch.inference_mode()
def _prepare_rows(base:live.SceneCrossingDirectionalModel,rows:Sequence[BurstExample],*,retain_example:bool=True)->tuple[list[BurstRow],int]:
    base=base.cpu().eval(); thresholds,peak_prominence=training._decoder_settings_from_checkpoint(SOURCE); expert=base.exit_expert.cpu().eval(); output=[]; overflow=0
    for index,wrapped in enumerate(rows):
        prepared,row_overflow=_prepare_one(base,wrapped,thresholds=thresholds,peak_prominence=peak_prominence,expert=expert,retain_example=retain_example); overflow+=row_overflow; output.append(prepared)
        if (index+1)%32==0 or index+1==len(rows): print(json.dumps({"phase":"burst_residual_token_query_encode","completed":index+1,"total":len(rows)}),flush=True)
    return output,overflow


@torch.inference_mode()
def _build_prepared(prefix:str,base:live.SceneCrossingDirectionalModel,*,retain_example:bool)->tuple[list[BurstRow],int,dict[str,int]]:
    wrapped_rows,pattern_population=_cached_selected_examples(prefix); base=base.cpu().eval(); thresholds,peak_prominence=training._decoder_settings_from_checkpoint(SOURCE); expert=base.exit_expert.cpu().eval(); output=[]; overflow=0; started=time.perf_counter()
    for index,wrapped in enumerate(wrapped_rows,start=1):
        prepared,row_overflow=_prepare_one(base,wrapped,thresholds=thresholds,peak_prominence=peak_prominence,expert=expert,retain_example=retain_example); overflow+=row_overflow; output.append(prepared)
        if index%8==0 or index==len(wrapped_rows): print(json.dumps({"phase":f"burst_residual_token_query_{prefix}_stream","completed":index,"total":len(wrapped_rows),"seconds":round(time.perf_counter()-started,3)}),flush=True)
    return output,overflow,pattern_population


def _split_fit_validation(rows: Sequence[BurstRow]):
    eligible = [row for row in rows if bool(row.supervision.any())]
    if len(eligible) < 2:
        raise RuntimeError("burst event-set train population has fewer than two supervised worlds")
    groups: dict[tuple[str, str], list[BurstRow]] = defaultdict(list)
    for row in eligible:
        groups[(row.family, row.pattern)].append(row)
    fit: list[BurstRow] = []
    validation: list[BurstRow] = []
    validation_fraction = 1.0 - float(PROTOCOL["fit_fraction"])
    for key in sorted(groups):
        ordered = sorted(
            groups[key],
            key=lambda row: hashlib.sha256(row.world_id.encode()).hexdigest(),
        )
        if len(ordered) == 1:
            fit.extend(ordered)
            continue
        validation_count = max(
            1,
            min(
                len(ordered) - 1,
                int(round(len(ordered) * validation_fraction)),
            ),
        )
        validation.extend(ordered[:validation_count])
        fit.extend(ordered[validation_count:])
    validation_zero = sum(
        int(((row.count_targets == 0) & row.supervision).sum().item())
        for row in validation
    )
    required_validation_zero = int(POPULATION_GATE["validation_zero_bursts_min"])
    if validation_zero < required_validation_zero:
        fit_zero = sum(
            int(((row.count_targets == 0) & row.supervision).sum().item())
            for row in fit
        )
        required_fit_zero = int(POPULATION_GATE["fit_zero_bursts_min"])
        candidates = []
        for fit_index, row in enumerate(fit):
            zero_count = int(
                ((row.count_targets == 0) & row.supervision).sum().item()
            )
            if zero_count <= 0 or fit_zero - zero_count < required_fit_zero:
                continue
            positive_multi = int(
                ((row.count_targets >= 2) & row.supervision).sum().item()
            )
            candidates.append(
                (
                    positive_multi > 0,
                    zero_count,
                    hashlib.sha256(row.world_id.encode()).hexdigest(),
                    fit_index,
                )
            )
        if candidates:
            moved_index = min(candidates, key=lambda item: item[:3])[3]
            moved = fit.pop(moved_index)
            validation.append(moved)
    if not fit or not validation:
        raise RuntimeError("burst event-set train split produced an empty partition")
    return fit, validation


def _population(rows: Sequence[BurstRow], overflow: int) -> dict[str, Any]:
    counts = Counter(
        int(value)
        for row in rows
        for value, supervised in zip(
            row.count_targets.tolist(), row.supervision.tolist(), strict=True
        )
        if supervised
    )
    by_family: dict[str, dict[str, int]] = {}
    for family in sorted({row.family for row in rows}):
        family_counts = Counter(
            int(value)
            for row in rows
            if row.family == family
            for value, supervised in zip(
                row.count_targets.tolist(), row.supervision.tolist(), strict=True
            )
            if supervised
        )
        by_family[family] = {
            "zero": int(family_counts.get(0, 0)),
            "one": int(family_counts.get(1, 0)),
            "two": int(family_counts.get(2, 0)),
            "three": int(family_counts.get(3, 0)),
            "multi": int(sum(value for key, value in family_counts.items() if key >= 2)),
        }
    by_pattern: dict[str, dict[str, int]] = {}
    for pattern in sorted({row.pattern for row in rows}):
        pattern_counts = Counter(
            int(value)
            for row in rows
            if row.pattern == pattern
            for value, supervised in zip(
                row.count_targets.tolist(), row.supervision.tolist(), strict=True
            )
            if supervised
        )
        by_pattern[pattern] = {
            "zero": int(pattern_counts.get(0, 0)),
            "one": int(pattern_counts.get(1, 0)),
            "two": int(pattern_counts.get(2, 0)),
            "three": int(pattern_counts.get(3, 0)),
            "multi": int(
                sum(value for key, value in pattern_counts.items() if key >= 2)
            ),
        }
    return {
        "worlds": len(rows),
        "bursts": int(sum(counts.values())),
        "zero": int(counts.get(0, 0)),
        "one": int(counts.get(1, 0)),
        "two": int(counts.get(2, 0)),
        "three": int(counts.get(3, 0)),
        "positive": int(sum(value for key, value in counts.items() if key >= 1)),
        "multi": int(sum(value for key, value in counts.items() if key >= 2)),
        "overflow_bursts": int(overflow),
        "excluded_unobservable_bursts": int(
            sum((~row.supervision).sum().item() for row in rows)
        ),
        "by_family": by_family,
        "by_pattern": by_pattern,
    }


def _require_population(train: Mapping[str, Any], dev: Mapping[str, Any]) -> None:
    checks = {
        "train_zero": int(train["zero"])
        >= int(POPULATION_GATE["train_zero_bursts_min"]),
        "dev_zero": int(dev["zero"])
        >= int(POPULATION_GATE["dev_zero_bursts_min"]),
        "train_positive": int(train["positive"])
        >= int(POPULATION_GATE["train_positive_bursts_min"]),
        "dev_positive": int(dev["positive"])
        >= int(POPULATION_GATE["dev_positive_bursts_min"]),
        "train_count2": int(train["two"])
        >= int(POPULATION_GATE["train_count2_bursts_min"]),
        "dev_count2": int(dev["two"])
        >= int(POPULATION_GATE["dev_count2_bursts_min"]),
        "train_triple_close_positive": int(
            sum(
                value
                for key, value in train["by_pattern"]
                .get("triple_exit_close", {})
                .items()
                if key in {"one", "two", "three"}
            )
        ) >= int(POPULATION_GATE["train_triple_close_positive_min"]),
        "dev_triple_close_positive": int(
            sum(
                value
                for key, value in dev["by_pattern"]
                .get("triple_exit_close", {})
                .items()
                if key in {"one", "two", "three"}
            )
        ) >= int(POPULATION_GATE["dev_triple_close_positive_min"]),
        "overflow": int(train["overflow_bursts"]) + int(dev["overflow_bursts"])
        <= int(POPULATION_GATE["overflow_bursts_max"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"burst residual event-set frozen population gate failed: {failed}; "
            f"train={dict(train)} dev={dict(dev)}"
        )


def _require_train_population(train: Mapping[str, Any]) -> None:
    checks = {
        "train_zero": int(train["zero"])
        >= int(POPULATION_GATE["train_zero_bursts_min"]),
        "train_positive": int(train["positive"])
        >= int(POPULATION_GATE["train_positive_bursts_min"]),
        "train_count2": int(train["two"])
        >= int(POPULATION_GATE["train_count2_bursts_min"]),
        "train_triple_close_positive": int(
            sum(
                value
                for key, value in train["by_pattern"]
                .get("triple_exit_close", {})
                .items()
                if key in {"one", "two", "three"}
            )
        ) >= int(POPULATION_GATE["train_triple_close_positive_min"]),
        "overflow": int(train["overflow_bursts"])
        <= int(POPULATION_GATE["overflow_bursts_max"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"burst residual event-set train population failed frozen minimums: {failed}; "
            f"train={dict(train)}"
        )


def _require_fit_validation_population(
    fit: Mapping[str, Any],
    validation: Mapping[str, Any],
) -> None:
    checks = {
        "fit_zero": int(fit["zero"]) >= int(POPULATION_GATE["fit_zero_bursts_min"]),
        "validation_zero": int(validation["zero"])
        >= int(POPULATION_GATE["validation_zero_bursts_min"]),
        "fit_positive": int(fit["positive"])
        >= int(POPULATION_GATE["fit_positive_bursts_min"]),
        "validation_positive": int(validation["positive"])
        >= int(POPULATION_GATE["validation_positive_bursts_min"]),
        "fit_count2": int(fit["two"])
        >= int(POPULATION_GATE["fit_count2_bursts_min"]),
        "fit_triple_close_positive": int(
            sum(
                value
                for key, value in fit["by_pattern"]
                .get("triple_exit_close", {})
                .items()
                if key in {"one", "two", "three"}
            )
        ) >= int(POPULATION_GATE["fit_triple_close_positive_min"]),
        "validation_triple_close_positive": int(
            sum(
                value
                for key, value in validation["by_pattern"]
                .get("triple_exit_close", {})
                .items()
                if key in {"one", "two", "three"}
            )
        ) >= int(POPULATION_GATE["validation_triple_close_positive_min"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"burst residual event-set fit/validation population failed frozen minimums: {failed}; "
            f"fit={dict(fit)} validation={dict(validation)}"
        )


def _query_assignment_loss(existence_logits:torch.Tensor,time_logits:torch.Tensor,*,count:int,target_times:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
    if int(PROTOCOL["query_count"])!=2: raise RuntimeError("token-query loss requires exactly two queries")
    bce=torch.nn.functional.binary_cross_entropy_with_logits; predicted=torch.sigmoid(time_logits); zero=existence_logits.new_zeros(())
    if count==0: return bce(existence_logits,torch.zeros_like(existence_logits)),zero
    if count==1:
        candidates=[]
        for positive in range(2):
            labels=torch.zeros_like(existence_logits); labels[positive]=1.0; exist=bce(existence_logits,labels); timing=torch.nn.functional.smooth_l1_loss(predicted[positive],target_times[0]); candidates.append((exist+float(PROTOCOL["time_loss_weight"])*timing,exist,timing))
        best=0 if float(candidates[0][0].detach())<=float(candidates[1][0].detach()) else 1; return candidates[best][1],candidates[best][2]
    if count==2:
        exist=bce(existence_logits,torch.ones_like(existence_logits)); direct=(torch.nn.functional.smooth_l1_loss(predicted[0],target_times[0])+torch.nn.functional.smooth_l1_loss(predicted[1],target_times[1]))/2.0; swapped=(torch.nn.functional.smooth_l1_loss(predicted[0],target_times[1])+torch.nn.functional.smooth_l1_loss(predicted[1],target_times[0]))/2.0; return exist,torch.minimum(direct,swapped)
    raise RuntimeError(f"unexpected residual count: {count}")


def _burst_loss(model:ResidualTokenQueryModel,rows:Sequence[BurstRow],*,device:torch.device)->tuple[torch.Tensor,float,float]:
    losses=[]; existence_losses=[]; timing_losses=[]
    for row in rows:
        for burst_index,supervised in enumerate(row.supervision.tolist()):
            if not supervised: continue
            existence,times=model.forward_tokens(_burst_tokens(row,burst_index,device=device),row.owner_meta[burst_index].to(device)); e,t=_query_assignment_loss(existence,times,count=int(row.count_targets[burst_index]),target_times=row.time_targets[burst_index].to(device)); losses.append(e+float(PROTOCOL["time_loss_weight"])*t); existence_losses.append(e); timing_losses.append(t)
    if not losses: raise RuntimeError("token-query batch contains no supervised bursts")
    total=torch.stack(losses).mean(); return total,float(torch.stack(existence_losses).mean().detach()),float(torch.stack(timing_losses).mean().detach())


@torch.inference_mode()
def _predict_exit_rows(model:ResidualTokenQueryModel,rows:Sequence[BurstRow],*,device:torch.device)->tuple[dict[str,list[Any]],list[dict[str,Any]]]:
    from pipeline.passage.settlement import SettledEvent
    output={}; diagnostics=[]; boundary=float(PROTOCOL["existence_boundary_logit"]); model.eval()
    for row in rows:
        events=[]
        for burst_index in range(len(row.anchor_indices)):
            tokens=_burst_tokens(row,burst_index,device=device); existence,time_logits=model.forward_tokens(tokens,row.owner_meta[burst_index].to(device)); fractions=torch.sigmoid(time_logits).cpu(); existence_cpu=existence.cpu(); active=[i for i,v in enumerate(existence_cpu.tolist()) if float(v)>=boundary]; active.sort(key=lambda i:float(fractions[i])); start_ms=float(row.interval_starts_ms[burst_index]); end_ms=float(row.interval_ends_ms[burst_index]); width=max(1e-6,end_ms-start_ms)
            diagnostics.append({"world_id":row.world_id,"family":row.family,"pattern":row.pattern,"burst_index":int(burst_index),"supervised":bool(row.supervision[burst_index]),"target_count":int(row.count_targets[burst_index]) if bool(row.supervision[burst_index]) else None,"token_count":int(len(tokens)),"existence_logits":[float(value) for value in existence_cpu.tolist()],"time_fractions":[float(value) for value in fractions.tolist()],"interval_start_ms":start_ms,"interval_end_ms":end_ms,"readout_ms":float(row.readout_ms[burst_index])})
            for query_index in active:
                evidence_ms=start_ms+float(fractions[query_index])*width; events.append(SettledEvent(stream_id=row.world_id,direction="exit",emitted_at_ms=float(row.readout_ms[burst_index]),evidence_ids=(f"token-query:{burst_index}:{query_index}",),evidence_timestamps_ms=(evidence_ms,),settlement="single"))
        output[row.world_id]=events
    return output,diagnostics


def _model_state_sha256(model: nn.Module) -> str:
    digest=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        tensor=value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8")); digest.update(str(tensor.dtype).encode("ascii")); digest.update(str(tuple(tensor.shape)).encode("ascii")); digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def _baseline_events(
    base: live.SceneCrossingDirectionalModel,
    rows: Sequence[BurstRow],
    *,
    device: torch.device,
) -> dict[str, list[Any]]:
    base = base.to(device).eval()
    thresholds, prominence = training._decoder_settings_from_checkpoint(SOURCE)
    output: dict[str, list[Any]] = {}
    for row in rows:
        if row.example is None:
            raise RuntimeError("baseline scoring requires retained Passage examples")
        example = row.example
        logits = base(
            example.people.unsqueeze(0).to(device),
            example.people_mask.unsqueeze(0).to(device),
            example.camera_meta.unsqueeze(0).to(device),
        )[0].cpu()
        events = training._events_for_logits(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=prominence,
        )
        output[row.world_id] = list(events)
    return output


def _candidate_events(
    predicted_exits: Mapping[str, Sequence[Any]],
    baseline: Mapping[str, Sequence[Any]],
) -> dict[str, list[Any]]:
    output: dict[str, list[Any]] = {}
    for world_id, baseline_events in baseline.items():
        combined = list(baseline_events) + list(predicted_exits.get(world_id, ()))
        output[world_id] = sorted(
            combined,
            key=lambda event: (
                float(event.emitted_at_ms),
                str(event.direction),
                tuple(event.evidence_ids),
            ),
        )
    return output


def _score(
    rows: Sequence[BurstRow],
    events_by_world: Mapping[str, Sequence[Any]],
) -> dict[str, Any]:
    events = []
    truth = []
    observable = set()
    family_by_stream = {}
    for row in rows:
        if row.example is None:
            raise RuntimeError("Passage scoring requires retained examples")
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


def _score_groups(
    rows: Sequence[BurstRow],
    events_by_world: Mapping[str, Sequence[Any]],
) -> dict[str, Any]:
    result = {
        "overall": _score(rows, events_by_world),
        "by_family": {},
        "by_pattern": {},
    }
    for family in sorted({row.family for row in rows}):
        selected = [row for row in rows if row.family == family]
        result["by_family"][family] = _score(selected, events_by_world)
    for pattern in sorted({row.pattern for row in rows}):
        selected = [row for row in rows if row.pattern == pattern]
        result["by_pattern"][pattern] = _score(selected, events_by_world)
    return result


def _fp_fn(metric: Mapping[str, Any]) -> int:
    confusion = metric["confusion"]
    return int(confusion["fp"]) + int(confusion["fn"])


def _accept(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    candidate_overall = candidate["overall"]
    baseline_overall = baseline["overall"]
    c_local = candidate["by_family"]["local_multiplicity"]
    b_local = baseline["by_family"]["local_multiplicity"]
    c_multi = candidate["by_family"]["multi_crossing"]
    b_multi = baseline["by_family"]["multi_crossing"]
    c_triple = candidate["by_pattern"]["triple_exit_close"]
    b_triple = baseline["by_pattern"]["triple_exit_close"]
    c_local_double = candidate["by_pattern"]["local_double_exit"]
    b_local_double = baseline["by_pattern"]["local_double_exit"]
    triple_tp_gain = int(c_triple["confusion"]["tp"]) - int(
        b_triple["confusion"]["tp"]
    )
    multi_tp_gain = int(c_multi["confusion"]["tp"]) - int(
        b_multi["confusion"]["tp"]
    )
    overall_tp_gain = int(candidate_overall["confusion"]["tp"]) - int(
        baseline_overall["confusion"]["tp"]
    )
    checks = {
        "triple_exit_close_tp_gain": triple_tp_gain
        >= int(ACCEPTANCE["triple_exit_close_tp_gain_min"]),
        "triple_exit_close_fp": int(c_triple["confusion"]["fp"])
        <= int(b_triple["confusion"]["fp"]),
        "triple_exit_close_duplicates": int(c_triple["duplicates"])
        <= int(b_triple["duplicates"]),
        "triple_exit_close_wrong_direction": int(c_triple["wrong_direction"])
        <= int(b_triple["wrong_direction"]),
        "local_double_exit_fp": int(c_local_double["confusion"]["fp"])
        <= int(b_local_double["confusion"]["fp"]),
        "local_double_exit_fn": int(c_local_double["confusion"]["fn"])
        <= int(b_local_double["confusion"]["fn"]),
        "local_double_exit_duplicates": int(c_local_double["duplicates"])
        <= int(b_local_double["duplicates"]),
        "local_double_exit_wrong_direction": int(c_local_double["wrong_direction"])
        <= int(b_local_double["wrong_direction"]),
        "multi_crossing_tp_gain": multi_tp_gain
        >= int(ACCEPTANCE["multi_crossing_tp_gain_min"]),
        "multi_crossing_fp": int(c_multi["confusion"]["fp"])
        <= int(b_multi["confusion"]["fp"]),
        "multi_crossing_duplicates": int(c_multi["duplicates"])
        <= int(b_multi["duplicates"]),
        "multi_crossing_wrong_direction": int(c_multi["wrong_direction"])
        <= int(b_multi["wrong_direction"]),
        "local_multiplicity_fp": int(c_local["confusion"]["fp"])
        <= int(b_local["confusion"]["fp"]),
        "local_multiplicity_fn": int(c_local["confusion"]["fn"])
        <= int(b_local["confusion"]["fn"]),
        "local_multiplicity_duplicates": int(c_local["duplicates"])
        <= int(b_local["duplicates"]),
        "local_multiplicity_wrong_direction": int(c_local["wrong_direction"])
        <= int(b_local["wrong_direction"]),
        "overall_fp": int(candidate_overall["confusion"]["fp"])
        <= int(baseline_overall["confusion"]["fp"]),
        "overall_duplicates": int(candidate_overall["duplicates"])
        <= int(baseline_overall["duplicates"]),
        "overall_wrong_direction": int(candidate_overall["wrong_direction"])
        <= int(baseline_overall["wrong_direction"]),
        "overall_tp_gain": overall_tp_gain
        >= int(ACCEPTANCE["overall_tp_gain_min"]),
    }
    for family, key in (
        ("continuous_stream", "continuous"),
        ("handoff_robustness", "handoff"),
        ("tangential_edge_transfer", "tangential"),
    ):
        checks[f"{key}_fp_fn"] = _fp_fn(candidate["by_family"][family]) <= _fp_fn(
            baseline["by_family"][family]
        )
        checks[f"{key}_duplicates"] = int(
            candidate["by_family"][family]["duplicates"]
        ) <= int(baseline["by_family"][family]["duplicates"])
        checks[f"{key}_wrong_direction"] = int(
            candidate["by_family"][family]["wrong_direction"]
        ) <= int(baseline["by_family"][family]["wrong_direction"])
    c_dense = candidate["by_family"]["dense_crowd"]
    b_dense = baseline["by_family"]["dense_crowd"]
    checks["dense_fp"] = int(c_dense["confusion"]["fp"]) <= int(
        b_dense["confusion"]["fp"]
    )
    checks["dense_fn"] = int(c_dense["confusion"]["fn"]) <= int(
        b_dense["confusion"]["fn"]
    )
    checks["dense_duplicates"] = int(c_dense["duplicates"]) <= int(
        b_dense["duplicates"]
    )
    checks["dense_wrong_direction"] = int(c_dense["wrong_direction"]) <= int(
        b_dense["wrong_direction"]
    )
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "triple_exit_close_tp_gain": triple_tp_gain,
        "multi_crossing_tp_gain": multi_tp_gain,
        "overall_tp_gain": overall_tp_gain,
    }


def _antecedents() -> dict[str, Any]:
    v1 = json.loads(V1_RESULT.read_text(encoding="utf-8"))
    raw_tokens = json.loads(RAW_TOKEN_CENSUS.read_text(encoding="utf-8"))
    raw_peaks = json.loads(RAW_PEAK_CLOSURE.read_text(encoding="utf-8"))
    additive = json.loads(ADDITIVE_V4.read_text(encoding="utf-8"))
    assignment = json.loads(ASSIGNMENT_DIAG.read_text(encoding="utf-8"))
    owner_path = ROOT / "pipeline/passage/benchmark/receipts/pre-settlement-burst-stratified-census-20261104.json"
    owner = json.loads(owner_path.read_text(encoding="utf-8"))
    if (
        v1.get("decision") != "reject_before_runtime_integration"
        or v1.get("failure_stage") != "train_generation"
        or v1.get("failure", {}).get("message") != "scale factor must be positive"
    ):
        raise RuntimeError("token-query V1 technical rejection changed")
    if raw_tokens.get("decision") != "anonymous_token_information_fail":
        raise RuntimeError("anonymous-token antecedent changed")
    if float(raw_tokens["summary"]["overall"]["residual_token_coverage"]) < 0.95:
        raise RuntimeError("anonymous-token support antecedent changed")
    if raw_peaks.get("decision") != "inconclusive_population":
        raise RuntimeError("raw-peak closure antecedent changed")
    if additive.get("decision") != "reject_before_runtime_integration":
        raise RuntimeError("additive V4 antecedent changed")
    if assignment.get("decision") != "residual_count_discrimination_is_primary_v4_precision_failure":
        raise RuntimeError("additive V4 assignment diagnosis changed")
    if owner.get("decision") != "burst_anchor_information_pass":
        raise RuntimeError("qualified burst owner antecedent changed")
    return {
        "v1_result_sha256": sha256_file(V1_RESULT),
        "v1_failure_stage": v1["failure_stage"],
        "qualified_owner_result_sha256": sha256_file(owner_path),
        "raw_token_census_sha256": sha256_file(RAW_TOKEN_CENSUS),
        "raw_token_coverage": float(raw_tokens["summary"]["overall"]["residual_token_coverage"]),
        "raw_token_candidate_p95": float(raw_tokens["summary"]["overall"]["candidate_token_count"]["p95"]),
        "raw_peak_closure_sha256": sha256_file(RAW_PEAK_CLOSURE),
        "raw_peak_coverage": float(raw_peaks["summary"]["overall"]["raw_peak_coverage"]),
        "additive_v4_result_sha256": sha256_file(ADDITIVE_V4),
        "assignment_diagnosis_sha256": sha256_file(ASSIGNMENT_DIAG),
        "assignment_diagnosis_decision": assignment["decision"],
    }


def _freeze_payload() -> dict[str, Any]:
    if not SMOKE.is_file():
        raise FileNotFoundError("token-query technical smoke must exist before freeze")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    helper_sha = sha256_file(Path(__file__))
    owners = source_bindings(scored_runtime_only=True)
    if smoke.get("seed") != TECHNICAL_SEED or smoke.get("helper_sha256") != helper_sha:
        raise RuntimeError("token-query technical smoke does not bind current helper")
    if smoke.get("owner_sources") != owners:
        raise RuntimeError("token-query technical smoke scored-source binding changed")
    return {
        "schema_version": 1,
        "kind": "passage_burst_residual_token_query_v2_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_train_or_dev_generation",
        "question": (
            "Can two anonymous residual-event queries attend directly to every runtime-visible "
            "person-time token in the qualified P065 burst and add only missed close exits, "
            "without route ownership, candidate pruning, threshold search, or P065 regression?"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "production_baseline": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(SOURCE),
        },
        "distinction": {
            "direct_token_pointer": (
                "The prior anonymous-token census found 96% residual truth support but rejected a "
                "direct pointer because raw candidate p95 was 600. This model has no candidate "
                "index or cap: two queries cross-attend to the full bounded token set in O(QN)."
            ),
            "routed_event_set": (
                "Additive V4 pooled camera-local routed history before count/time prediction and "
                "gained recall with false-event/duplicate regressions. Its consumed-dev diagnosis "
                "found every learned false addition on a residual-count-zero burst, while two more "
                "FP were unchanged P065 events displaced by residual assignment. This model exposes "
                "no route IDs and gives each residual query its own explicit null state while learning "
                "time jointly from the same anonymous token context."
            ),
            "raw_peak_rescue": (
                "Fresh raw-local-max diagnosis covered only about 70% of residual truths, so the "
                "new queries create proposals from pre-head person evidence rather than retuning "
                "the installed decoder waveform."
            ),
        },
        "identity_policy": (
            "No tracker ID, route ID, actor identity, Recognition identity, or cross-camera identity "
            "enters a learned tensor. Tokens contain only frozen P065 person embeddings, camera "
            "metadata, camera role, and normalized burst time."
        ),
        "target": (
            "Exactly two exchangeable queries each predict event-vs-null at fixed logit zero and "
            "one normalized residual event time. Training uses minimum assignment for one/two truths; "
            "zero-residual bursts supervise both queries null. Every frozen P065 event remains exact."
        ),
        "selection": (
            "Select epoch only by deterministic synthetic validation loss. Independent synthetic dev "
            "is generated after epoch selection. No existence-threshold search, token pruning, decoder "
            "change, post-filter, reviewed-real selection, or family-count rescue is permitted."
        ),
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": ACCEPTANCE,
        "antecedents": _antecedents(),
        "technical_seed": TECHNICAL_SEED,
        "technical_smoke": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
        "technical_smoke_sha256": sha256_file(SMOKE),
        "helper_sha256": helper_sha,
        "owner_sources": owners,
        "if_passes": (
            "Authorize one separately frozen fresh synthetic holdout with the selected model bytes "
            "and fixed zero existence boundary. Reviewed-real veto remains after holdout only."
        ),
        "if_fails": ACCEPTANCE["failure"],
    }


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(f"refusing to overwrite {SMOKE}")
    counts = CurriculumCounts(
        ordinary=0, crowded=0, mirrored_crowded=0, reverse_edge_negative=0,
        slow_out_and_back=0, archive_failure_per_pattern=0, multi_crossing=12,
        continuous_stream=4, local_multiplicity=12, handoff_robustness=8,
        dense_crowd=8, tangential_edge_transfer=4,
    )
    items = build_curriculum(
        split="burst-residual-token-query-smoke", counts=counts, base_seed=TECHNICAL_SEED
    )
    wanted_patterns = {
        ("multi_crossing", "triple_exit_close"),
        ("multi_crossing", "triple_exit_staggered"),
        ("local_multiplicity", "local_double_exit"),
        ("local_multiplicity", "local_exit_single_confuser"),
    }
    wanted_context = {"continuous_stream", "dense_crowd", "handoff_robustness", "tangential_edge_transfer"}
    selected=[]; seen_patterns=set(); seen_context=set()
    for item in items:
        family=str(item.family); pattern=str(getattr(item.world,"pattern","unknown")); key=(family,pattern)
        if key in wanted_patterns and key not in seen_patterns:
            selected.append(item); seen_patterns.add(key)
        elif family in wanted_context and family not in seen_context:
            selected.append(item); seen_context.add(family)
    if seen_patterns != wanted_patterns or seen_context != wanted_context:
        raise RuntimeError("technical smoke did not find every retained pattern/context family")
    owners = source_bindings(scored_runtime_only=True)
    smoke_counts = {
        "multi_crossing": 12,
        "continuous_stream": 4,
        "local_multiplicity": 12,
        "handoff_robustness": 8,
        "dense_crowd": 8,
        "tangential_edge_transfer": 4,
    }
    cache_split="burst-residual-token-query-smoke"
    cache_counts=DEFAULT_COUNTS.scaled(float(PROTOCOL["cache_scale"])); cache_counts=replace(
        cache_counts,
        multi_crossing=smoke_counts["multi_crossing"],
        continuous_stream=smoke_counts["continuous_stream"],
        local_multiplicity=smoke_counts["local_multiplicity"],
        handoff_robustness=smoke_counts["handoff_robustness"],
        dense_crowd=smoke_counts["dense_crowd"],
        tangential_edge_transfer=smoke_counts["tangential_edge_transfer"],
    )
    cache_binding=training._example_cache_binding(split=cache_split,counts=cache_counts,seed=TECHNICAL_SEED,source_fps_values=PROTOCOL["source_fps"],family_specs=(),family_count=100)
    cache_path=training._example_cache_path(cache_binding)
    if cache_path.exists():
        raise RuntimeError(f"token-query cache smoke path already exists: {cache_path}")
    with exclusive_heavy_job(ROOT, action="burst-residual-token-query-v2-smoke"):
        selected_randomized=[training._apply_source_fps_domain_randomization(item,PROTOCOL["source_fps"]) for item in selected]
        wrapped=[_example_for_item(item) for item in selected_randomized]
        base,_metadata,source_sha=live.load_scene_crossing_checkpoint(SOURCE)
        prepared,_overflow=_prepare_rows(base,wrapped)
        cache_started=time.perf_counter(); cache_first=_cached_examples_for_items(split=cache_split,seed=TECHNICAL_SEED,counts=smoke_counts,items=selected_randomized); cache_first_seconds=time.perf_counter()-cache_started
        cache_started=time.perf_counter(); cache_second=_cached_examples_for_items(split=cache_split,seed=TECHNICAL_SEED,counts=smoke_counts,items=selected_randomized); cache_hit_seconds=time.perf_counter()-cache_started
        if len(cache_first)!=len(cache_second) or len(cache_first)!=len(wrapped):
            raise RuntimeError("token-query cache smoke selected-example count changed")
        cache_max_error=0.0
        for direct_row,first_wrapped,second_wrapped in zip(wrapped,cache_first,cache_second,strict=True):
            first_row=first_wrapped.example; second_row=second_wrapped.example; direct=direct_row.example
            if direct.world_id!=first_row.world_id or first_row.world_id!=second_row.world_id or direct.observable_event_keys!=first_row.observable_event_keys or first_row.observable_event_keys!=second_row.observable_event_keys or not torch.equal(direct.people_mask,first_row.people_mask) or not torch.equal(first_row.people_mask,second_row.people_mask) or not torch.equal(direct.timestamps_ms,first_row.timestamps_ms) or not torch.equal(first_row.timestamps_ms,second_row.timestamps_ms):
                raise RuntimeError("token-query cache smoke selected metadata/mask mismatch")
            cache_max_error=max(cache_max_error,float((direct.people-first_row.people).abs().max()),float((first_row.people-second_row.people).abs().max()),float((direct.camera_meta-first_row.camera_meta).abs().max()),float((first_row.camera_meta-second_row.camera_meta).abs().max()),float((direct.lifecycle_events-first_row.lifecycle_events).abs().max()),float((first_row.lifecycle_events-second_row.lifecycle_events).abs().max()))
        cache_path.unlink(missing_ok=True)
    if source_bindings(scored_runtime_only=True) != owners:
        raise RuntimeError("Passage scored sources changed during token-query smoke")
    usable=[row for row in prepared if bool(row.supervision.any())]
    if not usable:
        raise RuntimeError("technical smoke produced no supervised P065 burst")
    torch.manual_seed(TECHNICAL_SEED)
    model=ResidualTokenQueryModel().eval(); first=usable[0]
    burst_index=int(first.supervision.nonzero(as_tuple=False)[0].item())
    tokens=_burst_tokens(first,burst_index,device=torch.device("cpu")); owner=first.owner_meta[burst_index]
    with torch.inference_mode():
        original=model.forward_tokens(tokens,owner)
        reversed_tokens=tokens.flip(0) if len(tokens)>1 else tokens
        permuted=model.forward_tokens(reversed_tokens,owner)
        permutation_error=max(float((original[0]-permuted[0]).abs().max()),float((original[1]-permuted[1]).abs().max()))
        empty=model.forward_tokens(tokens[:0],owner)
        loss,exist_loss,time_loss=_burst_loss(model,usable[:min(2,len(usable))],device=torch.device("cpu"))
        forced_counts=first.count_targets.clone(); forced_times=first.time_targets.clone(); forced_supervision=torch.zeros_like(first.supervision)
        forced_counts[burst_index]=2; forced_times[burst_index]=torch.tensor([0.25,0.75]); forced_supervision[burst_index]=True
        forced=replace(first,count_targets=forced_counts,time_targets=forced_times,supervision=forced_supervision)
        forced_loss,_forced_exist,max_count_time_loss=_burst_loss(model,[forced],device=torch.device("cpu"))
    result={
        "schema_version":1, "kind":"passage_burst_residual_token_query_v2_smoke",
        "date":"2026-11-04", "seed":TECHNICAL_SEED,
        "seed_disposition":"consumed_technical_only_do_not_reuse",
        "source_p065_sha256":source_sha, "worlds":len(wrapped),
        "feature_owner":"training._example_for_item_no_sidecar",
        "identity_inputs":"none", "first_burst_token_count":int(len(tokens)),
        "token_permutation_max_error":permutation_error,
        "empty_token_outputs_finite":bool(torch.isfinite(empty[0]).all() and torch.isfinite(empty[1]).all()),
        "finite_loss":bool(torch.isfinite(loss)), "max_count_finite_loss":bool(torch.isfinite(forced_loss)),
        "max_count_time_loss":max_count_time_loss, "existence_loss":exist_loss, "time_loss":time_loss,
        "cache_smoke":{"selected_worlds":len(cache_first),"first_build_seconds":cache_first_seconds,"cache_hit_seconds":cache_hit_seconds,"speedup":cache_first_seconds/max(cache_hit_seconds,1e-9),"direct_cache_hit_max_tensor_error":cache_max_error},
        "helper_sha256":sha256_file(Path(__file__)),
        "owner_sources": owners,
        "policy":"Technical mechanics only; no population, epoch, dev, holdout, or reviewed-real interpretation.",
    }
    if permutation_error > 2e-6:
        raise RuntimeError(f"token-order invariance failed: {permutation_error}")
    if not result["empty_token_outputs_finite"] or not result["finite_loss"] or not result["max_count_finite_loss"]:
        raise RuntimeError("token-query smoke produced non-finite output/loss")
    if max_count_time_loss <= 0.0:
        raise RuntimeError("token-query max-count timing path was not exercised")
    if cache_max_error > 0.0:
        raise RuntimeError(f"token-query cache smoke tensor mismatch: {cache_max_error}")
    SMOKE.parent.mkdir(parents=True,exist_ok=True)
    SMOKE.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return result


def _write_rejection(
    *, stage: str, error: Exception,
    train_population: Mapping[str, Any] | None = None,
    dev_population: Mapping[str, Any] | None = None,
    fit_population: Mapping[str, Any] | None = None,
    validation_population: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    result={
        "schema_version":1, "kind":"passage_burst_residual_token_query_v2_result",
        "date":"2026-11-04", "decision":"reject_before_runtime_integration",
        "failure_stage":stage, "failure":{"type":type(error).__name__,"message":str(error)},
        "synthetic_only":True, "reviewed_real_used":False, "production_action":"none_P065_retained",
        "protocol":PROTOCOL, "population_gate":POPULATION_GATE, "acceptance_gate":ACCEPTANCE,
        "train_population":train_population, "dev_population":dev_population,
        "fit_population":fit_population, "validation_population":validation_population,
        "seed_disposition":{
            f"train_seed_{PROTOCOL['train_seed']}":"consumed_if_generation_started_do_not_reuse",
            f"dev_seed_{PROTOCOL['dev_seed']}":"consumed_if_generation_started_otherwise_retired_do_not_reuse",
            f"model_seed_{PROTOCOL['model_seed']}":"consumed_if_training_started_otherwise_retired_do_not_reuse",
        },
        "helper_sha256":sha256_file(Path(__file__)),
    }
    RESULT.parent.mkdir(parents=True,exist_ok=True)
    RESULT.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return result


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing freeze: {FREEZE}")
    freeze=json.loads(FREEZE.read_text(encoding="utf-8")); expected=json.loads(json.dumps(_freeze_payload()))
    for key in ("protocol","population_gate","acceptance","antecedents","technical_smoke_sha256","helper_sha256","owner_sources"):
        if freeze.get(key)!=expected.get(key):
            raise RuntimeError(f"token-query freeze mismatch: {key}")
    smoke=json.loads(SMOKE.read_text(encoding="utf-8"))
    if smoke.get("seed")!=TECHNICAL_SEED or smoke.get("helper_sha256")!=freeze["helper_sha256"]:
        raise RuntimeError("token-query technical smoke is not bound")
    if float(smoke.get("token_permutation_max_error",1.0))>2e-6:
        raise RuntimeError("token-order invariance smoke failed")
    if not bool(smoke.get("finite_loss")) or not bool(smoke.get("max_count_finite_loss")) or not bool(smoke.get("empty_token_outputs_finite")):
        raise RuntimeError("token-query technical smoke failed")

    base,metadata,source_sha=live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha!=freeze["production_baseline"]["sha256"]:
        raise RuntimeError("P065 changed after token-query freeze")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(PROTOCOL["model_seed"])); random.seed(int(PROTOCOL["model_seed"]))
    if device.type=="cuda": torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))

    train_population=dev_population=fit_population=validation_population=None
    train_pattern_population=dev_pattern_population=None
    stage="train_generation"
    with exclusive_heavy_job(ROOT,action="burst-residual-token-query-v2"):
        try:
            train_rows,train_overflow,train_pattern_population=_build_prepared("train",base,retain_example=False)
            train_population=_population(train_rows,train_overflow); _require_train_population(train_population)
            stage="training"
            fit_rows,validation_rows=_split_fit_validation(train_rows)
            fit_population=_population(fit_rows,0); validation_population=_population(validation_rows,0)
            _require_fit_validation_population(fit_population,validation_population)
            model=ResidualTokenQueryModel().to(device)
            optimizer=torch.optim.AdamW(model.parameters(),lr=float(PROTOCOL["learning_rate"]),weight_decay=float(PROTOCOL["weight_decay"]))
            rng=random.Random(int(PROTOCOL["model_seed"])); history=[]; best_loss=float("inf"); best_epoch=0; best_state=deepcopy(model.state_dict())
            for epoch in range(1,int(PROTOCOL["epochs"])+1):
                order=list(range(len(fit_rows))); rng.shuffle(order); model.train(); total=0.0; batches=0
                for start_index in range(0,len(order),int(PROTOCOL["batch_size"])):
                    batch=[fit_rows[index] for index in order[start_index:start_index+int(PROTOCOL["batch_size"])]]
                    loss,_exist,_timing=_burst_loss(model,batch,device=device)
                    optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),2.0); optimizer.step()
                    total+=float(loss.detach()); batches+=1
                model.eval(); validation_total=exist_total=time_total=0.0; validation_batches=0
                with torch.inference_mode():
                    for start_index in range(0,len(validation_rows),int(PROTOCOL["batch_size"])):
                        value,exist_value,time_value=_burst_loss(model,validation_rows[start_index:start_index+int(PROTOCOL["batch_size"])],device=device)
                        validation_total+=float(value); exist_total+=exist_value; time_total+=time_value; validation_batches+=1
                validation_loss=validation_total/max(1,validation_batches)
                row={"epoch":epoch,"train_loss":total/max(1,batches),"validation_loss":validation_loss,"validation_existence_loss":exist_total/max(1,validation_batches),"validation_time_loss":time_total/max(1,validation_batches)}
                history.append(row); print(json.dumps({"phase":"burst_residual_token_query_train",**row}),flush=True)
                if validation_loss<best_loss-1e-12:
                    best_loss=validation_loss; best_epoch=epoch; best_state=deepcopy({key:value.detach().cpu() for key,value in model.state_dict().items()})
            model.load_state_dict(best_state); model.to(device).eval()
            stage="dev_generation"
            dev_rows,dev_overflow,dev_pattern_population=_build_prepared("dev",base,retain_example=True)
            dev_population=_population(dev_rows,dev_overflow); _require_population(train_population,dev_population)
            if source_bindings(scored_runtime_only=True)!=freeze["owner_sources"]:
                raise RuntimeError("Passage scored sources changed during token-query run")
            stage="independent_dev_scoring"
            predicted_exits,dev_query_predictions=_predict_exit_rows(model,dev_rows,device=device); baseline_events=_baseline_events(base,dev_rows,device=device); candidate_events=_candidate_events(predicted_exits,baseline_events)
            candidate=_score_groups(dev_rows,candidate_events); baseline=_score_groups(dev_rows,baseline_events); acceptance=_accept(candidate,baseline)
        except Exception as error:
            return _write_rejection(stage=stage,error=error,train_population=train_population,dev_population=dev_population,fit_population=fit_population,validation_population=validation_population)

    result={
        "schema_version":1,"kind":"passage_burst_residual_token_query_v2_result","date":"2026-11-04",
        "decision":"eligible_for_fresh_additive_holdout" if acceptance["pass"] else "reject_before_runtime_integration",
        "synthetic_only":True,"reviewed_real_used":False,"production_action":"none_P065_retained",
        "source_model_sha256":source_sha,"thresholds_unchanged":metadata["thresholds"],
        "protocol":PROTOCOL,"population_gate":POPULATION_GATE,"acceptance":acceptance,
        "train_population":train_population,"dev_population":dev_population,"fit_population":fit_population,"validation_population":validation_population,
        "train_pattern_population":train_pattern_population,"dev_pattern_population":dev_pattern_population,
        "selected_epoch":best_epoch,"selected_validation_loss":best_loss,"history":history,
        "baseline_dev":baseline,"candidate_dev":candidate,"dev_query_predictions":dev_query_predictions,"selected_model_state_sha256":_model_state_sha256(model),"helper_sha256":sha256_file(Path(__file__)),
        "seed_disposition":{f"train_seed_{PROTOCOL['train_seed']}":"consumed_do_not_reuse",f"dev_seed_{PROTOCOL['dev_seed']}":"consumed_do_not_reuse",f"model_seed_{PROTOCOL['model_seed']}":"consumed_do_not_reuse"},
        "policy":"Synthetic-only gate. P065 burst ownership and every P065 event remain exact. Two anonymous person-time queries add exits only at fixed zero-logit existence boundary. No identity, route input, token pruning, threshold search, holdout, or reviewed-real replay.",
    }
    RESULT.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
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
                "selected_epoch": result.get("selected_epoch"),
                "acceptance": result.get("acceptance"),
                "train_population": result.get("train_population"),
                "dev_population": result.get("dev_population"),
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()


