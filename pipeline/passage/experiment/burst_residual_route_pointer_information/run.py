"""Fresh synthetic information gate for route-owned additive Passage exits.

Every frozen P065 event remains exact. At each qualified P065 burst readout, a
small learned branch gets the anonymous camera-local inside-route set. Two
ordered slots each select one route or STOP. A selected route then selects one
of its existing route tokens as the residual event evidence time. Numeric
tracker IDs are routing keys only and never enter learned tensors.

Synthetic actor identity is used only while building train/dev labels after the
runtime-visible route sidecar exists. Incomplete positive bursts are excluded
from ownership supervision rather than teaching missing routes as negatives.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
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
from torch.nn import functional as F

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.burst_residual_route_pointer_information import route_data as census
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file, source_bindings
from pipeline.passage.training.train import (
    DEFAULT_EVENT_ASSOCIATION_MS,
    _match_events_to_truth,
)

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-route-pointer-information-v4-freeze-20261104.json"
)
SMOKE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-route-pointer-routing-smoke-v4-20261104.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-route-pointer-information-v4-result-20261104.json"
)

TECHNICAL_SEED = 2026118780
PROTOCOL = {
    "train_seed": 2026118791,
    "dev_seed": 2026118792,
    "model_seed": 2026118793,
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
    "source_fps": [15.0, 20.0, 30.0],
    "history_ms": 1500.0,
    "wait_ms": 1500.0,
    "max_residual_events_per_burst": 2,
    "route_dilations": [1, 2, 4, 8],
    "hidden_dim": 64,
    "slot_dim": 16,
    "epochs": 10,
    "batch_worlds": 4,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "fit_fraction": 0.8,
}


def _assert_route_data_protocol() -> None:
    if list(census.SOURCE_FPS) != list(PROTOCOL["source_fps"]):
        raise RuntimeError("route-data source FPS diverged from frozen protocol")
    if float(census.HISTORY_MS) != float(PROTOCOL["history_ms"]):
        raise RuntimeError("route-data history window diverged from frozen protocol")
    if float(census.WAIT_MS) != float(PROTOCOL["wait_ms"]):
        raise RuntimeError("route-data wait window diverged from frozen protocol")
POPULATION_GATE = {
    "train_zero_bursts_min": 60,
    "dev_zero_bursts_min": 40,
    "train_positive_bursts_min": 16,
    "dev_positive_bursts_min": 16,
    "train_count2_bursts_min": 2,
    "dev_count2_bursts_min": 2,
    "train_triple_close_positive_min": 8,
    "dev_triple_close_positive_min": 6,
    "train_handoff_zero_min": 4,
    "dev_handoff_zero_min": 4,
    "fit_zero_bursts_min": 35,
    "validation_zero_bursts_min": 8,
    "fit_positive_bursts_min": 10,
    "validation_positive_bursts_min": 2,
    "fit_count2_bursts_min": 1,
    "validation_count2_bursts_min": 1,
    "fit_triple_close_positive_min": 4,
    "validation_triple_close_positive_min": 1,
    "train_positive_coverage_min": 0.80,
    "dev_positive_coverage_min": 0.80,
    "overflow_bursts_max": 0,
}
ACCEPTANCE = {
    "triple_exit_close_tp_gain_min": 3,
    "triple_exit_close_fp_nonincrease": True,
    "triple_exit_close_duplicates_nonincrease": True,
    "triple_exit_close_wrong_direction_nonincrease": True,
    "multi_crossing_tp_gain_min": 3,
    "multi_crossing_fp_nonincrease": True,
    "multi_crossing_duplicates_nonincrease": True,
    "multi_crossing_wrong_direction_nonincrease": True,
    "local_multiplicity_fp_nonincrease": True,
    "local_multiplicity_fn_nonincrease": True,
    "local_multiplicity_duplicates_nonincrease": True,
    "local_multiplicity_wrong_direction_nonincrease": True,
    "local_double_exit_fp_nonincrease": True,
    "local_double_exit_fn_nonincrease": True,
    "local_double_exit_duplicates_nonincrease": True,
    "local_double_exit_wrong_direction_nonincrease": True,
    "overall_tp_gain_min": 3,
    "overall_fp_nonincrease": True,
    "overall_duplicates_nonincrease": True,
    "overall_wrong_direction_nonincrease": True,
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
    "failure": (
        "Reject before runtime integration or holdout. Do not tune route/STOP "
        "boundaries, losses, slot count, burst windows, family weights, token "
        "timing, post-filters, or consumed seeds on independent dev."
    ),
}

TOKEN_DIM = live.PERSON_EMBED_DIM + len(live.EVENT_LANES)
CONTEXT_DIM = (
    live.JOINT_DIM
    + len(live.DIRECTIONS) * len(live.EVENT_LANES)
    + 1
)
ROUTE_META_DIM = 4


@dataclass(slots=True)
class RouteCandidate:
    route_key: int
    tokens: torch.Tensor
    timestamps_ms: torch.Tensor
    meta: torch.Tensor


@dataclass(slots=True)
class BurstSample:
    candidates: tuple[RouteCandidate, ...]
    context: torch.Tensor
    slot_targets: torch.Tensor
    token_targets: torch.Tensor
    supervised: bool
    residual_count: int
    readout_ms: float


@dataclass(slots=True)
class WorldRow:
    world_id: str
    family: str
    pattern: str
    bursts: tuple[BurstSample, ...]
    overflow_bursts: int
    incomplete_positive_bursts: int
    example: training.SceneCrossingExample | None
    baseline_events: tuple[Any, ...] | None


class RoutePointerModel(nn.Module):
    """Permutation-equivariant route selection plus route-token timing."""

    def __init__(self) -> None:
        super().__init__()
        self.temporal = nn.ModuleList(
            live.CausalConvBlock(
                TOKEN_DIM,
                int(dilation),
            )
            for dilation in PROTOCOL["route_dilations"]
        )
        route_feature_dim = 2 * TOKEN_DIM + ROUTE_META_DIM
        hidden_dim = int(PROTOCOL["hidden_dim"])
        slot_dim = int(PROTOCOL["slot_dim"])
        self.route_project = nn.Sequential(
            nn.Linear(route_feature_dim, hidden_dim),
            nn.ReLU(),
        )
        self.context_project = nn.Sequential(
            nn.Linear(CONTEXT_DIM, hidden_dim),
            nn.ReLU(),
        )
        self.slot = nn.Embedding(
            int(PROTOCOL["max_residual_events_per_burst"]),
            slot_dim,
        )
        self.route_head = nn.Sequential(
            nn.Linear(hidden_dim * 4 + slot_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.stop_head = nn.Sequential(
            nn.Linear(hidden_dim * 3 + slot_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.time_head = nn.Sequential(
            nn.Linear(
                TOKEN_DIM + hidden_dim * 4 + slot_dim,
                hidden_dim,
            ),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def _candidate(
        self,
        candidate: RouteCandidate,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        values = candidate.tokens.to(device).transpose(0, 1).unsqueeze(0)
        for block in self.temporal:
            values = block(values)
        sequence = values[0].transpose(0, 1)
        feature = torch.cat(
            (
                sequence[-1],
                sequence.max(dim=0).values,
                candidate.meta.to(device),
            )
        )
        return sequence, self.route_project(feature)

    def encode(
        self,
        burst: BurstSample,
        device: torch.device,
    ) -> tuple[
        list[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        sequences = []
        states = []
        for candidate in burst.candidates:
            sequence, state = self._candidate(candidate, device)
            sequences.append(sequence)
            states.append(state)
        hidden_dim = int(PROTOCOL["hidden_dim"])
        if states:
            state_tensor = torch.stack(states)
            set_context = state_tensor.mean(dim=0)
        else:
            state_tensor = torch.empty(
                (0, hidden_dim),
                dtype=burst.context.dtype,
                device=device,
            )
            set_context = torch.zeros(
                hidden_dim,
                dtype=burst.context.dtype,
                device=device,
            )
        context = self.context_project(burst.context.to(device))
        return sequences, state_tensor, set_context, context

    def selection_logits(
        self,
        encoded,
        slot_index: int,
        *,
        masked_routes: Sequence[int] = (),
    ) -> torch.Tensor:
        _sequences, states, set_context, context = encoded
        slot = self.slot(
            torch.tensor(slot_index, dtype=torch.long, device=context.device)
        )
        selected_context = (
            states[list(masked_routes)].mean(dim=0)
            if masked_routes
            else torch.zeros_like(context)
        )
        values = []
        for state in states:
            values.append(
                self.route_head(
                    torch.cat(
                        (state, set_context, context, selected_context, slot)
                    )
                ).squeeze(-1)
            )
        stop = self.stop_head(
            torch.cat((set_context, context, selected_context, slot))
        ).squeeze(-1)
        logits = torch.stack(values + [stop]) if values else stop.reshape(1)
        if masked_routes:
            logits = logits.clone()
            for route_index in masked_routes:
                if 0 <= int(route_index) < len(states):
                    logits[int(route_index)] = -1e9
        return logits

    def token_logits(
        self,
        encoded,
        candidate_index: int,
        slot_index: int,
    ) -> torch.Tensor:
        sequences, states, set_context, context = encoded
        sequence = sequences[int(candidate_index)]
        state = states[int(candidate_index)]
        slot = self.slot(
            torch.tensor(slot_index, dtype=torch.long, device=context.device)
        )
        repeated = torch.cat(
            (
                sequence,
                state.expand(len(sequence), -1),
                set_context.expand(len(sequence), -1),
                context.expand(len(sequence), -1),
                state.expand(len(sequence), -1),
                slot.expand(len(sequence), -1),
            ),
            dim=-1,
        )
        return self.time_head(repeated).squeeze(-1)


def _candidate_for_route(
    world: census.RoutedWorld,
    encoded_people: torch.Tensor,
    exit_logits: torch.Tensor,
    *,
    route: int,
    start_ms: float,
    readout_ms: float,
) -> RouteCandidate:
    inside_index = live.CAMERA_ROLES.index("inside")
    coordinates = (
        world.routes[:, inside_index] == int(route)
    ).nonzero(as_tuple=False)
    selected = []
    for t, person in coordinates.tolist():
        timestamp = float(world.timestamps_ms[int(t)])
        if start_ms - 1e-9 <= timestamp <= readout_ms + 1e-9:
            selected.append((int(t), int(person), timestamp))
    if not selected:
        raise RuntimeError("candidate route has no tokens in burst window")
    timestamps = torch.tensor(
        [row[2] for row in selected],
        dtype=torch.float64,
    )
    tokens = torch.stack(
        [
            torch.cat(
                (
                    encoded_people[t, inside_index, person],
                    exit_logits[t],
                )
            )
            for t, person, _timestamp in selected
        ]
    ).cpu()
    normalizer = float(PROTOCOL["history_ms"]) + float(PROTOCOL["wait_ms"])
    first = float(timestamps[0])
    last = float(timestamps[-1])
    meta = torch.tensor(
        (
            (first - start_ms) / normalizer,
            (last - start_ms) / normalizer,
            (readout_ms - last) / normalizer,
            max(0.0, last - first) / normalizer,
        ),
        dtype=torch.float32,
    )
    return RouteCandidate(
        route_key=int(route),
        tokens=tokens,
        timestamps_ms=timestamps,
        meta=meta,
    )


@torch.no_grad()
def _prepare_world(
    base: live.SceneCrossingDirectionalModel,
    world: census.RoutedWorld,
    *,
    retain_example: bool,
) -> WorldRow:
    example = census._example(world)
    base = base.cpu().eval()
    logits = training._logits_for_examples(
        base,
        [example],
        device=torch.device("cpu"),
    )[0].cpu()
    thresholds, prominence = training._decoder_settings_from_checkpoint(SOURCE)
    baseline_events = tuple(
        training._events_for_logits(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=prominence,
        )
    )
    exit_truths = [
        truth for truth in example.truth_events if truth.direction == "exit"
    ]
    observable_exit_truths = [
        truth
        for truth in exit_truths
        if truth.key in example.observable_event_keys
    ]
    exit_events = [
        event for event in baseline_events if event.direction == "exit"
    ]
    _pairs, _matched_events, matched_truth = _match_events_to_truth(
        exit_events,
        observable_exit_truths,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    matched_keys = frozenset(
        observable_exit_truths[index].key for index in matched_truth
    )
    encoded_people = base.exit_expert.person(
        example.people.unsqueeze(0)
    )[0].cpu()
    hidden = base.exit_expert._forward_hidden(
        example.people.unsqueeze(0),
        example.people_mask.unsqueeze(0),
        example.camera_meta.unsqueeze(0),
    )[0].cpu()
    probabilities = torch.sigmoid(logits)
    peaks = census._decoded_exit_peaks(
        example,
        logits,
        thresholds=thresholds,
        peak_prominence=prominence,
    )
    inside_index = live.CAMERA_ROLES.index("inside")
    bursts = []
    overflow = 0
    incomplete = 0
    normalizer = float(PROTOCOL["history_ms"]) + float(PROTOCOL["wait_ms"])
    for burst in census._bursts(peaks):
        start_ms = float(burst["left_ms"])
        end_ms = float(burst["right_ms"])
        readout_ms = float(burst["readout_ms"])
        physical = [
            truth
            for truth in exit_truths
            if start_ms < float(truth.timestamp_ms) <= end_ms + 1e-9
        ]
        observable = all(
            truth.key in example.observable_event_keys for truth in physical
        )
        residual = [
            truth
            for truth in physical
            if truth.key in example.observable_event_keys
            and truth.key not in matched_keys
        ]
        residual.sort(key=lambda truth: float(truth.timestamp_ms))
        overflow += int(
            observable
            and len(residual)
            > int(PROTOCOL["max_residual_events_per_burst"])
        )
        time_mask = (
            (world.timestamps_ms >= start_ms - 1e-9)
            & (world.timestamps_ms <= readout_ms + 1e-9)
        )
        route_values = world.routes[time_mask, inside_index]
        route_keys = sorted(
            int(value)
            for value in torch.unique(
                route_values[route_values >= 0]
            ).tolist()
        )
        candidates = tuple(
            _candidate_for_route(
                world,
                encoded_people,
                logits[:, live.DIRECTIONS.index("exit"), :],
                route=route,
                start_ms=start_ms,
                readout_ms=readout_ms,
            )
            for route in route_keys
        )
        route_to_index = {
            candidate.route_key: index
            for index, candidate in enumerate(candidates)
        }
        actor_to_routes: dict[str, list[int]] = defaultdict(list)
        for route in route_keys:
            actors = world.route_actor_ids.get(route, frozenset())
            if len(actors) == 1:
                actor_to_routes[next(iter(actors))].append(route)
        target_indices = []
        token_targets = []
        complete_unique = True
        for truth in residual:
            owned = actor_to_routes.get(str(truth.actor_id), [])
            if len(owned) != 1:
                complete_unique = False
                break
            route_index = route_to_index[owned[0]]
            candidate = candidates[route_index]
            distances = (
                candidate.timestamps_ms - float(truth.timestamp_ms)
            ).abs()
            target_indices.append(route_index)
            token_targets.append(int(distances.argmin().item()))
        if len(set(target_indices)) != len(target_indices):
            complete_unique = False
        supervised = bool(
            observable
            and len(residual)
            <= int(PROTOCOL["max_residual_events_per_burst"])
            and (not residual or complete_unique)
        )
        incomplete += int(observable and bool(residual) and not supervised)
        max_slots = int(PROTOCOL["max_residual_events_per_burst"])
        stop_index = len(candidates)
        slot_targets = target_indices[:max_slots]
        slot_targets += [stop_index] * (max_slots - len(slot_targets))
        time_targets = token_targets[:max_slots]
        time_targets += [-1] * (max_slots - len(time_targets))
        anchor_index = max(
            index
            for index, timestamp in enumerate(
                example.timestamps_ms.tolist()
            )
            if float(timestamp) <= readout_ms + 1e-9
        )
        context = torch.cat(
            (
                hidden[anchor_index],
                probabilities[anchor_index].flatten(),
                torch.tensor(
                    (max(1e-6, end_ms - start_ms) / normalizer,),
                    dtype=hidden.dtype,
                ),
            )
        ).cpu()
        if int(context.numel()) != CONTEXT_DIM:
            raise RuntimeError(
                f"route-pointer context dim changed: {context.numel()}"
            )
        bursts.append(
            BurstSample(
                candidates=candidates,
                context=context,
                slot_targets=torch.tensor(
                    slot_targets,
                    dtype=torch.long,
                ),
                token_targets=torch.tensor(
                    time_targets,
                    dtype=torch.long,
                ),
                supervised=supervised,
                residual_count=len(residual),
                readout_ms=readout_ms,
            )
        )
    return WorldRow(
        world_id=world.world_id,
        family=world.family,
        pattern=world.pattern,
        bursts=tuple(bursts),
        overflow_bursts=int(overflow),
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
    counts = PROTOCOL[f"{prefix}_source_counts"]
    items, pattern_population = census._selected_items(
        seed=int(PROTOCOL[f"{prefix}_seed"]),
        counts=counts,
    )
    rows = []
    started = time.perf_counter()
    for index, item in enumerate(items, start=1):
        world = census._routed_world_for_item(
            item,
            prove_feature_parity=(
                prove_feature_parity and index == 1
            ),
        )
        rows.append(
            _prepare_world(
                base,
                world,
                retain_example=retain_example,
            )
        )
        if index % 8 == 0 or index == len(items):
            print(
                json.dumps(
                    {
                        "phase": f"route_pointer_{prefix}_build",
                        "completed": index,
                        "total": len(items),
                        "seconds": round(
                            time.perf_counter() - started,
                            3,
                        ),
                    }
                ),
                flush=True,
            )
    return rows, pattern_population


def _population(rows: Sequence[WorldRow]) -> dict[str, Any]:
    counts = {
        "supervised": 0,
        "zero": 0,
        "positive": 0,
        "count2": 0,
        "overflow": sum(row.overflow_bursts for row in rows),
        "incomplete_positive": sum(
            row.incomplete_positive_bursts for row in rows
        ),
    }
    by_family: dict[str, dict[str, int]] = defaultdict(
        lambda: {"supervised": 0, "zero": 0, "positive": 0, "count2": 0}
    )
    by_pattern: dict[str, dict[str, int]] = defaultdict(
        lambda: {"supervised": 0, "zero": 0, "positive": 0, "count2": 0}
    )
    for row in rows:
        for burst in row.bursts:
            if not burst.supervised:
                continue
            residual = int(burst.residual_count)
            counts["supervised"] += 1
            counts["zero"] += int(residual == 0)
            counts["positive"] += int(residual > 0)
            counts["count2"] += int(residual == 2)
            for group in (
                by_family[row.family],
                by_pattern[row.pattern],
            ):
                group["supervised"] += 1
                group["zero"] += int(residual == 0)
                group["positive"] += int(residual > 0)
                group["count2"] += int(residual == 2)
    positive_total = int(counts["positive"]) + int(counts["incomplete_positive"])
    return {
        **{key: int(value) for key, value in counts.items()},
        "positive_coverage": (
            float(counts["positive"]) / float(positive_total)
            if positive_total
            else None
        ),
        "worlds": len(rows),
        "by_family": {
            key: dict(value)
            for key, value in sorted(by_family.items())
        },
        "by_pattern": {
            key: dict(value)
            for key, value in sorted(by_pattern.items())
        },
    }


def _require_population(
    train: Mapping[str, Any],
    dev: Mapping[str, Any],
) -> None:
    checks = {
        "train_zero": int(train["zero"])
        >= int(POPULATION_GATE["train_zero_bursts_min"]),
        "dev_zero": int(dev["zero"])
        >= int(POPULATION_GATE["dev_zero_bursts_min"]),
        "train_positive": int(train["positive"])
        >= int(POPULATION_GATE["train_positive_bursts_min"]),
        "dev_positive": int(dev["positive"])
        >= int(POPULATION_GATE["dev_positive_bursts_min"]),
        "train_positive_coverage": float(train.get("positive_coverage") or 0.0)
        >= float(POPULATION_GATE["train_positive_coverage_min"]),
        "dev_positive_coverage": float(dev.get("positive_coverage") or 0.0)
        >= float(POPULATION_GATE["dev_positive_coverage_min"]),
        "train_count2": int(train["count2"])
        >= int(POPULATION_GATE["train_count2_bursts_min"]),
        "dev_count2": int(dev["count2"])
        >= int(POPULATION_GATE["dev_count2_bursts_min"]),
        "train_triple": int(
            train["by_pattern"].get("triple_exit_close", {}).get(
                "positive",
                0,
            )
        )
        >= int(POPULATION_GATE["train_triple_close_positive_min"]),
        "dev_triple": int(
            dev["by_pattern"].get("triple_exit_close", {}).get(
                "positive",
                0,
            )
        )
        >= int(POPULATION_GATE["dev_triple_close_positive_min"]),
        "train_handoff_zero": int(
            train["by_family"].get("handoff_robustness", {}).get(
                "zero",
                0,
            )
        )
        >= int(POPULATION_GATE["train_handoff_zero_min"]),
        "dev_handoff_zero": int(
            dev["by_family"].get("handoff_robustness", {}).get(
                "zero",
                0,
            )
        )
        >= int(POPULATION_GATE["dev_handoff_zero_min"]),
        "overflow": int(train["overflow"]) + int(dev["overflow"])
        <= int(POPULATION_GATE["overflow_bursts_max"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"route-pointer population gate failed: {failed}; "
            f"train={dict(train)} dev={dict(dev)}"
        )


def _require_train_population(train: Mapping[str, Any]) -> None:
    checks = {
        "train_zero": int(train["zero"])
        >= int(POPULATION_GATE["train_zero_bursts_min"]),
        "train_positive": int(train["positive"])
        >= int(POPULATION_GATE["train_positive_bursts_min"]),
        "train_positive_coverage": float(train.get("positive_coverage") or 0.0)
        >= float(POPULATION_GATE["train_positive_coverage_min"]),
        "train_count2": int(train["count2"])
        >= int(POPULATION_GATE["train_count2_bursts_min"]),
        "train_triple": int(
            train["by_pattern"].get("triple_exit_close", {}).get(
                "positive",
                0,
            )
        )
        >= int(POPULATION_GATE["train_triple_close_positive_min"]),
        "train_handoff_zero": int(
            train["by_family"].get("handoff_robustness", {}).get(
                "zero",
                0,
            )
        )
        >= int(POPULATION_GATE["train_handoff_zero_min"]),
        "overflow": int(train["overflow"])
        <= int(POPULATION_GATE["overflow_bursts_max"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"route-pointer train population gate failed: {failed}; "
            f"train={dict(train)}"
        )


def _world_stats(row: WorldRow) -> dict[str, int]:
    supervised = [burst for burst in row.bursts if burst.supervised]
    return {
        "zero": sum(int(burst.residual_count == 0) for burst in supervised),
        "positive": sum(
            int(burst.residual_count > 0) for burst in supervised
        ),
        "count2": sum(
            int(burst.residual_count == 2) for burst in supervised
        ),
        "triple": sum(
            int(
                row.pattern == "triple_exit_close"
                and burst.residual_count > 0
            )
            for burst in supervised
        ),
    }


def _partition_stat(rows: Sequence[WorldRow], key: str) -> int:
    return sum(_world_stats(row)[key] for row in rows)


def _split_fit_validation(
    rows: Sequence[WorldRow],
) -> tuple[list[WorldRow], list[WorldRow]]:
    eligible = [
        row
        for row in rows
        if any(burst.supervised for burst in row.bursts)
    ]
    groups: dict[tuple[str, str], list[WorldRow]] = defaultdict(list)
    for row in eligible:
        groups[(row.family, row.pattern)].append(row)
    fit: list[WorldRow] = []
    validation: list[WorldRow] = []
    validation_fraction = 1.0 - float(PROTOCOL["fit_fraction"])
    for key in sorted(groups):
        ordered = sorted(
            groups[key],
            key=lambda row: hashlib.sha256(
                row.world_id.encode()
            ).hexdigest(),
        )
        if len(ordered) == 1:
            fit.extend(ordered)
            continue
        count = max(
            1,
            min(
                len(ordered) - 1,
                int(round(len(ordered) * validation_fraction)),
            ),
        )
        validation.extend(ordered[:count])
        fit.extend(ordered[count:])

    requirements = (
        (
            "zero",
            int(POPULATION_GATE["validation_zero_bursts_min"]),
            int(POPULATION_GATE["fit_zero_bursts_min"]),
        ),
        (
            "positive",
            int(POPULATION_GATE["validation_positive_bursts_min"]),
            int(POPULATION_GATE["fit_positive_bursts_min"]),
        ),
        (
            "count2",
            int(POPULATION_GATE["validation_count2_bursts_min"]),
            int(POPULATION_GATE["fit_count2_bursts_min"]),
        ),
        (
            "triple",
            int(
                POPULATION_GATE[
                    "validation_triple_close_positive_min"
                ]
            ),
            int(POPULATION_GATE["fit_triple_close_positive_min"]),
        ),
    )
    for metric, validation_min, fit_min in requirements:
        while _partition_stat(validation, metric) < validation_min:
            fit_total = _partition_stat(fit, metric)
            candidates = []
            for index, row in enumerate(fit):
                value = _world_stats(row)[metric]
                if value <= 0 or fit_total - value < fit_min:
                    continue
                candidates.append(
                    (
                        hashlib.sha256(
                            row.world_id.encode()
                        ).hexdigest(),
                        index,
                    )
                )
            if not candidates:
                break
            move_index = min(candidates)[1]
            validation.append(fit.pop(move_index))
    if not fit or not validation:
        raise RuntimeError("route-pointer split produced empty partition")
    return fit, validation


def _require_fit_validation(
    fit: Mapping[str, Any],
    validation: Mapping[str, Any],
) -> None:
    checks = {
        "fit_zero": int(fit["zero"])
        >= int(POPULATION_GATE["fit_zero_bursts_min"]),
        "validation_zero": int(validation["zero"])
        >= int(POPULATION_GATE["validation_zero_bursts_min"]),
        "fit_positive": int(fit["positive"])
        >= int(POPULATION_GATE["fit_positive_bursts_min"]),
        "validation_positive": int(validation["positive"])
        >= int(POPULATION_GATE["validation_positive_bursts_min"]),
        "fit_count2": int(fit["count2"])
        >= int(POPULATION_GATE["fit_count2_bursts_min"]),
        "validation_count2": int(validation["count2"])
        >= int(POPULATION_GATE["validation_count2_bursts_min"]),
        "fit_triple": int(
            fit["by_pattern"].get("triple_exit_close", {}).get(
                "positive",
                0,
            )
        )
        >= int(POPULATION_GATE["fit_triple_close_positive_min"]),
        "validation_triple": int(
            validation["by_pattern"].get(
                "triple_exit_close",
                {},
            ).get("positive", 0)
        )
        >= int(
            POPULATION_GATE[
                "validation_triple_close_positive_min"
            ]
        ),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"route-pointer fit/validation gate failed: {failed}; "
            f"fit={dict(fit)} validation={dict(validation)}"
        )



def _loss(
    model: RoutePointerModel,
    rows: Sequence[WorldRow],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, float, float, int]:
    selection_sum: torch.Tensor | None = None
    selection_terms = 0
    time_losses = []
    supervised_bursts = 0
    for row in rows:
        for burst in row.bursts:
            if not burst.supervised:
                continue
            supervised_bursts += 1
            encoded = model.encode(burst, device)
            previous_targets = []
            stop_index = len(burst.candidates)
            for slot_index in range(
                int(PROTOCOL["max_residual_events_per_burst"])
            ):
                logits = model.selection_logits(
                    encoded,
                    slot_index,
                    masked_routes=previous_targets,
                )
                target = int(burst.slot_targets[slot_index])
                ce = F.cross_entropy(
                    logits.reshape(1, -1),
                    torch.tensor(
                        [target],
                        dtype=torch.long,
                        device=device,
                    ),
                )
                selection_sum = (
                    ce
                    if selection_sum is None
                    else selection_sum + ce
                )
                selection_terms += 1
                if target != stop_index:
                    token_logits = model.token_logits(
                        encoded,
                        target,
                        slot_index,
                    )
                    token_target = int(
                        burst.token_targets[slot_index]
                    )
                    time_losses.append(
                        F.cross_entropy(
                            token_logits.reshape(1, -1),
                            torch.tensor(
                                [token_target],
                                dtype=torch.long,
                                device=device,
                            ),
                        )
                    )
                    previous_targets.append(target)
    if selection_sum is None or selection_terms <= 0:
        raise RuntimeError("route-pointer loss has no supervised slots")
    selection_loss = selection_sum / float(selection_terms)
    time_loss = (
        torch.stack(time_losses).mean()
        if time_losses
        else selection_loss.new_zeros(())
    )
    total = selection_loss + time_loss
    return (
        total,
        float(selection_loss.detach().cpu()),
        float(time_loss.detach().cpu()),
        supervised_bursts,
    )


@torch.inference_mode()
def _predict_exits(
    model: RoutePointerModel,
    rows: Sequence[WorldRow],
    *,
    device: torch.device,
) -> dict[str, list[Any]]:
    from pipeline.passage.settlement import SettledEvent

    model.eval()
    output: dict[str, list[Any]] = {}
    for row in rows:
        events = []
        for burst_index, burst in enumerate(row.bursts):
            encoded = model.encode(burst, device)
            selected = []
            for slot_index in range(
                int(PROTOCOL["max_residual_events_per_burst"])
            ):
                logits = model.selection_logits(
                    encoded,
                    slot_index,
                    masked_routes=selected,
                )
                choice = int(logits.argmax().item())
                stop_index = len(burst.candidates)
                if choice == stop_index:
                    break
                token_logits = model.token_logits(
                    encoded,
                    choice,
                    slot_index,
                )
                token_index = int(token_logits.argmax().item())
                evidence_ms = float(
                    burst.candidates[choice].timestamps_ms[token_index]
                )
                events.append(
                    SettledEvent(
                        stream_id=row.world_id,
                        direction="exit",
                        emitted_at_ms=float(burst.readout_ms),
                        evidence_ids=(
                            f"route-pointer:{burst_index}:slot:{slot_index}",
                        ),
                        evidence_timestamps_ms=(evidence_ms,),
                        settlement="single",
                    )
                )
                selected.append(choice)
        output[row.world_id] = events
    return output


def _baseline_events(
    rows: Sequence[WorldRow],
) -> dict[str, list[Any]]:
    output = {}
    for row in rows:
        if row.baseline_events is None:
            raise RuntimeError("baseline scoring requires retained events")
        output[row.world_id] = list(row.baseline_events)
    return output


def _candidate_events(
    predicted: Mapping[str, Sequence[Any]],
    baseline: Mapping[str, Sequence[Any]],
) -> dict[str, list[Any]]:
    output = {}
    for world_id, baseline_events in baseline.items():
        output[world_id] = sorted(
            list(baseline_events) + list(predicted.get(world_id, ())),
            key=lambda event: (
                float(event.emitted_at_ms),
                str(event.direction),
                tuple(event.evidence_ids),
            ),
        )
    return output


def _score(
    rows: Sequence[WorldRow],
    events_by_world: Mapping[str, Sequence[Any]],
) -> dict[str, Any]:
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
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )


def _score_groups(
    rows: Sequence[WorldRow],
    events_by_world: Mapping[str, Sequence[Any]],
) -> dict[str, Any]:
    result = {
        "overall": _score(rows, events_by_world),
        "by_family": {},
        "by_pattern": {},
    }
    for family in sorted({row.family for row in rows}):
        selected = [row for row in rows if row.family == family]
        result["by_family"][family] = _score(
            selected,
            events_by_world,
        )
    for pattern in sorted({row.pattern for row in rows}):
        selected = [row for row in rows if row.pattern == pattern]
        result["by_pattern"][pattern] = _score(
            selected,
            events_by_world,
        )
    return result


def _fp_fn(metric: Mapping[str, Any]) -> int:
    confusion = metric["confusion"]
    return int(confusion["fp"]) + int(confusion["fn"])


def _accept(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    c_overall = candidate["overall"]
    b_overall = baseline["overall"]
    c_local = candidate["by_family"]["local_multiplicity"]
    b_local = baseline["by_family"]["local_multiplicity"]
    c_multi = candidate["by_family"]["multi_crossing"]
    b_multi = baseline["by_family"]["multi_crossing"]
    c_triple = candidate["by_pattern"]["triple_exit_close"]
    b_triple = baseline["by_pattern"]["triple_exit_close"]
    c_local_double = candidate["by_pattern"]["local_double_exit"]
    b_local_double = baseline["by_pattern"]["local_double_exit"]
    triple_gain = int(c_triple["confusion"]["tp"]) - int(
        b_triple["confusion"]["tp"]
    )
    multi_gain = int(c_multi["confusion"]["tp"]) - int(
        b_multi["confusion"]["tp"]
    )
    overall_gain = int(c_overall["confusion"]["tp"]) - int(
        b_overall["confusion"]["tp"]
    )
    checks = {
        "triple_exit_close_tp_gain": triple_gain
        >= int(ACCEPTANCE["triple_exit_close_tp_gain_min"]),
        "triple_exit_close_fp": int(c_triple["confusion"]["fp"])
        <= int(b_triple["confusion"]["fp"]),
        "triple_exit_close_duplicates": int(c_triple["duplicates"])
        <= int(b_triple["duplicates"]),
        "triple_exit_close_wrong_direction": int(
            c_triple["wrong_direction"]
        )
        <= int(b_triple["wrong_direction"]),
        "multi_crossing_tp_gain": multi_gain
        >= int(ACCEPTANCE["multi_crossing_tp_gain_min"]),
        "multi_crossing_fp": int(c_multi["confusion"]["fp"])
        <= int(b_multi["confusion"]["fp"]),
        "multi_crossing_duplicates": int(c_multi["duplicates"])
        <= int(b_multi["duplicates"]),
        "multi_crossing_wrong_direction": int(
            c_multi["wrong_direction"]
        )
        <= int(b_multi["wrong_direction"]),
        "local_multiplicity_fp": int(c_local["confusion"]["fp"])
        <= int(b_local["confusion"]["fp"]),
        "local_multiplicity_fn": int(c_local["confusion"]["fn"])
        <= int(b_local["confusion"]["fn"]),
        "local_multiplicity_duplicates": int(c_local["duplicates"])
        <= int(b_local["duplicates"]),
        "local_multiplicity_wrong_direction": int(
            c_local["wrong_direction"]
        )
        <= int(b_local["wrong_direction"]),
        "local_double_exit_fp": int(c_local_double["confusion"]["fp"])
        <= int(b_local_double["confusion"]["fp"]),
        "local_double_exit_fn": int(c_local_double["confusion"]["fn"])
        <= int(b_local_double["confusion"]["fn"]),
        "local_double_exit_duplicates": int(
            c_local_double["duplicates"]
        )
        <= int(b_local_double["duplicates"]),
        "local_double_exit_wrong_direction": int(
            c_local_double["wrong_direction"]
        )
        <= int(b_local_double["wrong_direction"]),
        "overall_fp": int(c_overall["confusion"]["fp"])
        <= int(b_overall["confusion"]["fp"]),
        "overall_duplicates": int(c_overall["duplicates"])
        <= int(b_overall["duplicates"]),
        "overall_wrong_direction": int(c_overall["wrong_direction"])
        <= int(b_overall["wrong_direction"]),
        "overall_tp_gain": overall_gain
        >= int(ACCEPTANCE["overall_tp_gain_min"]),
    }
    for family, key in (
        ("continuous_stream", "continuous"),
        ("handoff_robustness", "handoff"),
        ("tangential_edge_transfer", "tangential"),
    ):
        c_metric = candidate["by_family"][family]
        b_metric = baseline["by_family"][family]
        checks[f"{key}_fp_fn"] = _fp_fn(c_metric) <= _fp_fn(b_metric)
        checks[f"{key}_duplicates"] = int(c_metric["duplicates"]) <= int(
            b_metric["duplicates"]
        )
        checks[f"{key}_wrong_direction"] = int(
            c_metric["wrong_direction"]
        ) <= int(b_metric["wrong_direction"])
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
    checks["dense_wrong_direction"] = int(
        c_dense["wrong_direction"]
    ) <= int(b_dense["wrong_direction"])
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "triple_exit_close_tp_gain": triple_gain,
        "multi_crossing_tp_gain": multi_gain,
        "overall_tp_gain": overall_gain,
    }


def _freeze_payload() -> dict[str, Any]:
    _assert_route_data_protocol()
    return {
        "schema_version": 1,
        "kind": "passage_burst_residual_route_pointer_information_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_train_or_dev_generation",
        "question": (
            "Can a bounded route-pointer branch add only P065-missed exits by "
            "selecting anonymous inside-route owners or STOP and placing each "
            "addition on an existing selected-route token?"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "production_baseline": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(SOURCE),
        },
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": ACCEPTANCE,
        "technical_seed": TECHNICAL_SEED,
        "technical_smoke": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
        "distinction": {
            "post_settlement_route_competition": (
                "The rejected 2701/2702 route-cache scorer pooled source routes after an "
                "already-settled P065 event and overfired. This branch operates inside the "
                "qualified pre-settlement burst, aligns each route token with frozen P065 "
                "exit logits at the same time step, and uses ordered route-or-STOP argmax "
                "without a probability boundary."
            ),
            "free_burst_residual": (
                "The rejected 8671/8672/8673 additive burst head emitted free residual "
                "timestamps. This branch can emit only on an existing selected route token "
                "and never changes a P065 event."
            ),
        },
        "route_owner_design_motivation": {
            "freeze": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-route-owner-census-v2-freeze-20261104.json"
            ),
            "result": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-route-owner-census-v2-20261104.json"
            ),
            "seed": 2026118710,
            "original_decision": "route_owner_information_pass",
            "use": "hypothesis_only_nonbinding_after_scorer_alignment_review",
            "caveat": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-route-owner-census-scorer-alignment-caveat-"
                "20261104.json"
            ),
            "fresh_authority": (
                "Corrected scorer-exact route ownership must satisfy the frozen "
                "train population and coverage gates before model fitting."
            ),
        },
        "supersedes_technical_inference_abort": {
            "receipt": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-route-pointer-technical-inference-abort-"
                "20261104.json"
            ),
            "retired_seed_chain": [
                2026118720,
                2026118731,
                2026118732,
                2026118733,
            ],
            "reason": (
                "The first technical smoke stopped before scientific freeze or "
                "train/dev generation because prepared frozen features were "
                "created under torch.inference_mode and therefore could not be "
                "saved by the trainable pointer head for backward. V2 prepares "
                "them under no_grad and uses fresh seeds."
            ),
        },
        "supersedes_duplicate_route_builder_abort": {
            "receipt": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-route-pointer-duplicate-builder-abort-"
                "20261104.json"
            ),
            "retired_seed_chain": [
                2026118760,
                2026118771,
                2026118772,
                2026118773,
            ],
            "reason": (
                "The V3 technical smoke stopped before scientific freeze because "
                "the source transition from an embedded route builder to the bound "
                "route_data.py owner left stale local call sites. V4 routes every "
                "structural call through route_data.py and uses fresh seeds."
            ),
        },
        "supersedes_unbound_route_data_smoke": {
            "receipt": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-route-pointer-route-data-binding-abort-"
                "20261104.json"
            ),
            "retired_seed_chain": [
                2026118740,
                2026118751,
                2026118752,
                2026118753,
            ],
            "reason": (
                "The V2 technical smoke passed before scientific freeze, but "
                "its provenance bound only run.py and not the extracted "
                "route_data.py dependency. V3 binds both helper files and uses "
                "fresh seeds."
            ),
        },
        "target": (
            "For each fully supervised burst with complete unique synthetic "
            "route ownership, slot 0/1 select the time-ordered residual route "
            "or STOP. Positive slots select the nearest existing route token to "
            "physical truth. Zero-residual bursts supervise both slots as STOP. "
            "Observable positive bursts with missing or ambiguous route owners "
            "are excluded from ownership loss, not converted to negatives."
        ),
        "selection": (
            "Ten fixed epochs. Select minimum validation loss on a deterministic "
            "pattern-stratified 80/20 train-world split. The split is "
            "deterministically repaired only to satisfy already-frozen zero, "
            "positive, count-two and triple-close validation population minima "
            "while preserving fit minima. Route-vs-STOP CE is unweighted so zero-addition bursts retain their natural "
            "precision pressure; token CE has fixed weight 1. No probability threshold or "
            "post-filter is selected."
        ),
        "runtime_output": (
            "At each qualified burst, each ordered slot uses argmax over "
            "candidate routes plus STOP. Slot 1 is conditioned on the selected slot-0 route; STOP ends emission. A selected route uses argmax over its existing route-token logits for evidence time. Each route token is conditioned on frozen P065 exit logits from the same time step. "
            "A route cannot be selected twice. Every original P065 event is "
            "retained exactly and learned exits are additive only."
        ),
        "identity_policy": (
            "Camera-local tracker IDs only group route tokens. Numeric route "
            "values are never model features. Synthetic actor identity is used "
            "only for train/dev labels after runtime-visible routes exist. No "
            "cross-camera recognition, re-ID, or persistent identity."
        ),
        "if_passes": (
            "Authorizes a separately frozen fresh synthetic holdout for the "
            "route-pointer candidate, then the reviewed-real veto only if "
            "holdout passes. P065 remains production until both pass."
        ),
        "if_fails": ACCEPTANCE["failure"],
        "helper_sha256": sha256_file(Path(__file__)),
        "route_data_sha256": sha256_file(Path(census.__file__)),
        "owner_sources": source_bindings(scored_runtime_only=True),
    }


def _technical_items() -> tuple[Any, ...]:
    counts = {
        "multi_crossing": 12,
        "continuous_stream": 4,
        "local_multiplicity": 12,
        "handoff_robustness": 8,
        "dense_crowd": 8,
        "tangential_edge_transfer": 4,
    }
    items, _ = census._selected_items(
        seed=TECHNICAL_SEED,
        counts=counts,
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
        raise RuntimeError("technical smoke did not cover retained contexts")
    return tuple(selected)


def _technical_smoke() -> dict[str, Any]:
    _assert_route_data_protocol()
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    rows = []
    original_worlds = []
    renumbered_rows = []
    for index, item in enumerate(_technical_items()):
        world = census._routed_world_for_item(
            item,
            prove_feature_parity=(index == 0),
        )
        original_worlds.append(world)
        rows.append(_prepare_world(base, world, retain_example=False))
        renumbered_rows.append(
            _prepare_world(
                base,
                census._renumber_world(world),
                retain_example=False,
            )
        )
    positive = next(
        (
            burst
            for row in rows
            for burst in row.bursts
            if burst.supervised and burst.residual_count > 0
        ),
        None,
    )
    zero = next(
        (
            burst
            for row in rows
            for burst in row.bursts
            if burst.supervised and burst.residual_count == 0
        ),
        None,
    )
    if positive is None or zero is None:
        raise RuntimeError("technical smoke lacks positive or STOP burst")
    # Route renumbering may reorder candidates, but it must not change any
    # learned tensor or target route content.
    max_tensor_error = 0.0
    for left_row, right_row in zip(rows, renumbered_rows, strict=True):
        if len(left_row.bursts) != len(right_row.bursts):
            raise AssertionError("renumbering changed burst count")
        for left, right in zip(
            left_row.bursts,
            right_row.bursts,
            strict=True,
        ):
            max_tensor_error = max(
                max_tensor_error,
                float((left.context - right.context).abs().max()),
            )
            def keyed(burst):
                return {
                    tuple(candidate.timestamps_ms.tolist()): candidate
                    for candidate in burst.candidates
                }
            left_candidates = keyed(left)
            right_candidates = keyed(right)
            if left_candidates.keys() != right_candidates.keys():
                raise AssertionError("renumbering changed candidate content")
            for key in left_candidates:
                lc = left_candidates[key]
                rc = right_candidates[key]
                max_tensor_error = max(
                    max_tensor_error,
                    float((lc.tokens - rc.tokens).abs().max()),
                    float((lc.meta - rc.meta).abs().max()),
                )
    if max_tensor_error > 1e-7:
        raise AssertionError(
            f"numeric route values changed learned tensors: {max_tensor_error}"
        )
    torch.manual_seed(TECHNICAL_SEED)
    model = RoutePointerModel()
    loss, selection_loss, time_loss, supervised = _loss(
        model,
        rows,
        device=torch.device("cpu"),
    )
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("route-pointer technical loss is not finite")
    # Candidate ordering must only permute route logits. Compare one multi-route
    # burst by route key after reversing candidate order.
    multi = next(
        burst
        for row in rows
        for burst in row.bursts
        if len(burst.candidates) >= 2
    )
    reversed_burst = replace(
        multi,
        candidates=tuple(reversed(multi.candidates)),
    )
    model.eval()
    with torch.inference_mode():
        left_encoded = model.encode(multi, torch.device("cpu"))
        right_encoded = model.encode(
            reversed_burst,
            torch.device("cpu"),
        )
        left_logits = model.selection_logits(left_encoded, 0)
        right_logits = model.selection_logits(right_encoded, 0)
    left_by_route = {
        candidate.route_key: float(left_logits[index])
        for index, candidate in enumerate(multi.candidates)
    }
    right_by_route = {
        candidate.route_key: float(right_logits[index])
        for index, candidate in enumerate(reversed_burst.candidates)
    }
    order_error = max(
        abs(left_by_route[key] - right_by_route[key])
        for key in left_by_route
    )
    stop_error = abs(
        float(left_logits[-1]) - float(right_logits[-1])
    )
    if max(order_error, stop_error) > 1e-6:
        raise AssertionError("candidate ordering changed route-pointer scores")
    result = {
        "schema_version": 1,
        "kind": "passage_burst_residual_route_pointer_routing_smoke",
        "date": "2026-11-04",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "worlds": len(rows),
        "feature_parity": True,
        "route_numeric_renumber_learned_tensor_max_error": max_tensor_error,
        "candidate_order_route_score_max_error": order_error,
        "candidate_order_stop_score_abs_error": stop_error,
        "finite_loss": True,
        "selection_loss": selection_loss,
        "time_loss": time_loss,
        "supervised_bursts": supervised,
        "source_p065_sha256": source_sha,
        "helper_sha256": sha256_file(Path(__file__)),
        "route_data_sha256": sha256_file(Path(census.__file__)),
        "policy": (
            "Technical-only smoke. No train/dev population, epoch selection, "
            "threshold selection, candidate scoring, holdout, runtime change, "
            "or reviewed-real evidence."
        ),
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def _write_failure(
    *,
    stage: str,
    error: Exception,
    train_population: Mapping[str, Any] | None = None,
    fit_population: Mapping[str, Any] | None = None,
    validation_population: Mapping[str, Any] | None = None,
    dev_population: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    result = {
        "schema_version": 1,
        "kind": "passage_burst_residual_route_pointer_information_result",
        "date": "2026-11-04",
        "decision": "reject_before_runtime_integration",
        "failure_stage": stage,
        "failure": {
            "type": type(error).__name__,
            "message": str(error),
        },
        "synthetic_only": True,
        "reviewed_real_used": False,
        "holdout_used": False,
        "production_action": "none_P065_retained",
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": ACCEPTANCE,
        "helper_sha256": sha256_file(Path(__file__)),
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
    }
    for key, value in (
        ("train_population", train_population),
        ("fit_population", fit_population),
        ("validation_population", validation_population),
        ("dev_population", dev_population),
    ):
        if value is not None:
            result[key] = value
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def _run() -> dict[str, Any]:
    _assert_route_data_protocol()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing freeze: {FREEZE}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in (
        "protocol",
        "population_gate",
        "acceptance",
        "helper_sha256",
        "route_data_sha256",
        "owner_sources",
    ):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"route-pointer freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if (
        smoke.get("seed") != TECHNICAL_SEED
        or smoke.get("helper_sha256") != expected["helper_sha256"]
        or smoke.get("route_data_sha256") != expected["route_data_sha256"]
    ):
        raise RuntimeError("route-pointer smoke does not match helper")
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha != freeze["production_baseline"]["sha256"]:
        raise RuntimeError("P065 changed after route-pointer freeze")

    train_population = None
    fit_population = None
    validation_population = None
    dev_population = None
    stage = "train_generation"
    with exclusive_heavy_job(ROOT, action="burst-residual-route-pointer"):
        try:
            train_rows, train_patterns = _build(
                "train",
                base=base,
                retain_example=False,
            )
            train_population = _population(train_rows)
            train_population["pattern_population"] = train_patterns
            stage = "frozen_train_population_gate"
            _require_train_population(train_population)
            fit_rows, validation_rows = _split_fit_validation(train_rows)
            fit_population = _population(fit_rows)
            validation_population = _population(validation_rows)
            stage = "fit_validation_population_gate"
            _require_fit_validation(
                fit_population,
                validation_population,
            )

            stage = "model_training"
            torch.manual_seed(int(PROTOCOL["model_seed"]))
            random.seed(int(PROTOCOL["model_seed"]))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))
            torch.use_deterministic_algorithms(True)
            torch.set_num_threads(1)
            device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            model = RoutePointerModel().to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=float(PROTOCOL["learning_rate"]),
                weight_decay=float(PROTOCOL["weight_decay"]),
            )
            rng = random.Random(int(PROTOCOL["model_seed"]))
            history = []
            best_loss = float("inf")
            best_epoch = None
            best_state = None
            for epoch in range(1, int(PROTOCOL["epochs"]) + 1):
                model.train()
                ordered = list(fit_rows)
                rng.shuffle(ordered)
                train_total = 0.0
                train_batches = 0
                batch_size = int(PROTOCOL["batch_worlds"])
                for start in range(0, len(ordered), batch_size):
                    batch = ordered[start : start + batch_size]
                    optimizer.zero_grad(set_to_none=True)
                    loss, _sel, _timing, _count = _loss(
                        model,
                        batch,
                        device=device,
                    )
                    loss.backward()
                    optimizer.step()
                    train_total += float(loss.detach().cpu())
                    train_batches += 1
                model.eval()
                with torch.inference_mode():
                    val_loss, val_selection, val_timing, val_bursts = _loss(
                        model,
                        validation_rows,
                        device=device,
                    )
                row = {
                    "epoch": epoch,
                    "train_loss": train_total / max(1, train_batches),
                    "validation_loss": float(val_loss.cpu()),
                    "validation_selection_loss": val_selection,
                    "validation_time_loss": val_timing,
                    "validation_supervised_bursts": val_bursts,
                }
                history.append(row)
                print(
                    json.dumps(
                        {"phase": "route_pointer_train", **row}
                    ),
                    flush=True,
                )
                if float(val_loss) < best_loss:
                    best_loss = float(val_loss)
                    best_epoch = epoch
                    best_state = deepcopy(model.state_dict())
            if best_state is None or best_epoch is None:
                raise RuntimeError("route-pointer epoch selection failed")
            model.load_state_dict(best_state)

            stage = "independent_dev_generation"
            dev_rows, dev_patterns = _build(
                "dev",
                base=base,
                retain_example=True,
            )
            dev_population = _population(dev_rows)
            dev_population["pattern_population"] = dev_patterns
            stage = "frozen_train_dev_population_gate"
            _require_population(train_population, dev_population)
            if source_bindings(scored_runtime_only=True) != freeze[
                "owner_sources"
            ]:
                raise RuntimeError(
                    "Passage scored sources changed during route-pointer run"
                )
            stage = "independent_dev_scoring"
            predicted = _predict_exits(
                model,
                dev_rows,
                device=device,
            )
            baseline_events = _baseline_events(dev_rows)
            candidate_events = _candidate_events(
                predicted,
                baseline_events,
            )
            candidate = _score_groups(dev_rows, candidate_events)
            baseline = _score_groups(dev_rows, baseline_events)
            acceptance = _accept(candidate, baseline)
        except Exception as error:
            return _write_failure(
                stage=stage,
                error=error,
                train_population=train_population,
                fit_population=fit_population,
                validation_population=validation_population,
                dev_population=dev_population,
            )

    result = {
        "schema_version": 1,
        "kind": "passage_burst_residual_route_pointer_information_result",
        "date": "2026-11-04",
        "decision": (
            "eligible_for_fresh_route_pointer_holdout"
            if acceptance["pass"]
            else "reject_before_runtime_integration"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "holdout_used": False,
        "production_action": "none_P065_retained",
        "source_p065_sha256": source_sha,
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": acceptance,
        "selected_epoch": best_epoch,
        "selected_validation_loss": best_loss,
        "train_history": history,
        "train_population": train_population,
        "fit_population": fit_population,
        "validation_population": validation_population,
        "dev_population": dev_population,
        "baseline_dev": baseline,
        "candidate_dev": candidate,
        "helper_sha256": sha256_file(Path(__file__)),
        "seed_disposition": {
            f"train_seed_{PROTOCOL['train_seed']}": "consumed_do_not_reuse",
            f"dev_seed_{PROTOCOL['dev_seed']}": "consumed_do_not_reuse",
            f"model_seed_{PROTOCOL['model_seed']}": "consumed_do_not_reuse",
        },
        "policy": (
            "Every P065 event remains exact. Learned additions choose anonymous "
            "camera-local route owners or STOP and use an existing route token "
            "for evidence time. No threshold search, holdout, runtime change, "
            "reviewed-real tuning, cross-camera identity, or numeric route-ID "
            "feature is used."
        ),
    }
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def main(argv: Sequence[str] | None = None) -> None:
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
                "decision": result.get("decision"),
                "selected_epoch": result.get("selected_epoch"),
                "acceptance": result.get("acceptance"),
                "failure_stage": result.get("failure_stage"),
                "failure": result.get("failure"),
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

