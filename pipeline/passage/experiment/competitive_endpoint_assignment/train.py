from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random

import torch
from torch import nn
import torch.nn.functional as F

from pipeline.passage.scene_crossing import (
    DECISION_DELAY_MS,
    DIRECTIONS,
    EVENT_SUPPORT_MAX_DELAY_MS,
    load_scene_crossing_checkpoint,
)
from pipeline.passage.training.scene_crossing import (
    SceneCrossingExample,
    _FeatureCollector,
    _evaluate_logits,
    _logits_for_examples,
    build_examples,
)
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.resource_policy import initialize_cpu_worker
from pipeline.passage.training.train import _truth_events, samples_for_world
from pipeline.passage.training.curriculum import DEFAULT_COUNTS, build_curriculum
import pipeline.passage.training.train as training


ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
OUT = ROOT / "pipeline/passage/output/tmp"
PAIR_WINDOW_MS = float(EVENT_SUPPORT_MAX_DELAY_MS)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot_features(snapshot) -> tuple[float, ...]:
    height = max(float(snapshot.height), 0.05)
    return (
        float(snapshot.cx),
        float(snapshot.cy),
        float(snapshot.height),
        float(snapshot.confidence),
        math.tanh(float(snapshot.association_cost or 0.0)),
        math.tanh(float(snapshot.association_margin or 0.0)),
        math.tanh(float(snapshot.vx_750) / height),
        math.tanh(float(snapshot.vh_750)),
        min(1.0, float(snapshot.observed_span_ms) / PAIR_WINDOW_MS),
    )


def _single_actor(label) -> str | None:
    values = label.get("actor_ids")
    if isinstance(values, list):
        unique = {str(value) for value in values if value is not None}
        return next(iter(unique)) if len(unique) == 1 else None
    value = label.get("actor_id")
    return None if value is None else str(value)


@dataclass(frozen=True)
class OwnedExample:
    example: SceneCrossingExample
    actor_by_endpoint: dict[tuple[str, int, float], str | None]


@dataclass(frozen=True)
class PairCandidate:
    source_key: tuple[str, int, float]
    source_ms: float
    features: torch.Tensor


@dataclass(frozen=True)
class CandidateGroup:
    world_id: str
    family: str
    destination_tick: int
    destination_ms: float
    pairs: tuple[PairCandidate, ...]
    group_features: torch.Tensor
    target_index: int | None


def owned_example(item) -> OwnedExample:
    captured: dict[str, object] = {}
    original = training.runtime_track_replay

    def capture(*args, **kwargs):
        tape, labels = original(*args, **kwargs)
        captured["labels"] = labels
        return tape, labels

    training.runtime_track_replay = capture
    try:
        build = samples_for_world(item, start_observe_seconds=1.0)
    finally:
        training.runtime_track_replay = original
    labels = captured.get("labels")
    if not isinstance(labels, list) or build.tape is None:
        raise RuntimeError("competitive assignment failed to capture synthetic ownership")

    label_by_observation: dict[tuple[str, int, float], str | None] = {}
    for label in labels:
        label_by_observation[
            (
                str(label["slot_id"]),
                int(label["local_track_id"]),
                round(float(label["timestamp_ms"]), 6),
            )
        ] = _single_actor(label)

    collector = _FeatureCollector()
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    actor_by_endpoint: dict[tuple[str, int, float], str | None] = {}
    for edges in collector.endpoint_edges:
        for edge in edges:
            key = (
                str(edge.slot_id),
                int(edge.local_track_id),
                round(float(edge.snapshot.timestamp_ms), 6),
            )
            if key not in label_by_observation:
                raise RuntimeError(f"endpoint ownership join failed: {item.world.world_id} {key}")
            actor_by_endpoint[key] = label_by_observation[key]

    frames = collector.frames
    truth = tuple(_truth_events(item))
    steps = len(frames)
    example = SceneCrossingExample(
        world_id=str(item.world.world_id),
        family=str(item.family),
        timestamps_ms=torch.tensor([float(frame.timestamp_ms) for frame in frames], dtype=torch.float64),
        people=torch.stack([frame.people for frame in frames]),
        people_mask=torch.stack([frame.people_mask for frame in frames]),
        camera_meta=torch.stack([frame.camera_meta for frame in frames]),
        event_labels=torch.zeros((steps, len(DIRECTIONS), 2), dtype=torch.float32),
        event_supervision_mask=torch.ones((steps, len(DIRECTIONS), 2), dtype=torch.float32),
        truth_events=truth,
        observable_event_keys=frozenset(build.observable_event_keys),
        lifecycle_events=torch.stack([frame.lifecycle_events for frame in frames]),
        endpoint_edges=tuple(collector.endpoint_edges),
    )
    return OwnedExample(example=example, actor_by_endpoint=actor_by_endpoint)


def _pair_features(
    source,
    destination,
    *,
    source_ms: float,
    destination_ms: float,
    current_primary: float,
    current_overflow: float,
    recent_primary: float,
    recent_overflow: float,
    camera_meta: torch.Tensor,
    source_count: int,
    birth_count: int,
    recency_rank: int,
) -> torch.Tensor:
    source_values = snapshot_features(source)
    destination_values = snapshot_features(destination)
    height_ratio = math.log(
        max(float(destination.height), 0.05) / max(float(source.height), 0.05)
    )
    rank_fraction = recency_rank / max(1, source_count - 1)
    return torch.tensor(
        (
            *source_values,
            *destination_values,
            (destination_ms - source_ms) / PAIR_WINDOW_MS,
            float(destination.cx) - float(source.cx),
            float(destination.cy) - float(source.cy),
            max(-2.0, min(2.0, height_ratio)),
            current_primary,
            current_overflow,
            recent_primary,
            recent_overflow,
            *camera_meta.flatten().tolist(),
            math.log1p(source_count),
            math.log1p(birth_count),
            rank_fraction,
        ),
        dtype=torch.float32,
    )


def _group_features(
    destination,
    *,
    current_primary: float,
    current_overflow: float,
    recent_primary: float,
    recent_overflow: float,
    camera_meta: torch.Tensor,
    source_gaps_ms: list[float],
    birth_count: int,
) -> torch.Tensor:
    return torch.tensor(
        (
            *snapshot_features(destination),
            current_primary,
            current_overflow,
            recent_primary,
            recent_overflow,
            *camera_meta.flatten().tolist(),
            math.log1p(len(source_gaps_ms)),
            math.log1p(birth_count),
            min(source_gaps_ms) / PAIR_WINDOW_MS,
            max(source_gaps_ms) / PAIR_WINDOW_MS,
        ),
        dtype=torch.float32,
    )


def candidate_groups(
    example: SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], tuple[float, float]],
    actor_by_endpoint: dict[tuple[str, int, float], str | None] | None = None,
) -> list[CandidateGroup]:
    scores = torch.sigmoid(logits[..., 1, :]).detach().cpu()
    timestamps = [float(value) for value in example.timestamps_ms.tolist()]
    recent_scores: deque[tuple[float, float, float]] = deque()
    recent_losses: deque[tuple[float, object, str | None]] = deque()
    exit_truth_by_actor: dict[str, list[float]] = defaultdict(list)
    if actor_by_endpoint is not None:
        for truth in example.truth_events:
            if str(truth.direction) == "exit":
                exit_truth_by_actor[str(truth.actor_id)].append(float(truth.timestamp_ms))
    groups: list[CandidateGroup] = []

    for tick, timestamp_ms in enumerate(timestamps):
        while recent_scores and timestamp_ms - recent_scores[0][0] > PAIR_WINDOW_MS:
            recent_scores.popleft()
        current_primary = float(scores[tick, 0])
        current_overflow = float(scores[tick, 1])
        recent_scores.append((timestamp_ms, current_primary, current_overflow))

        edges = example.endpoint_edges[tick] if example.endpoint_edges else ()
        for edge in edges:
            if edge.camera_role == "inside" and edge.kind == "loss":
                actor = None if actor_by_endpoint is None else actor_by_endpoint.get((
                    str(edge.slot_id),
                    int(edge.local_track_id),
                    round(float(edge.snapshot.timestamp_ms), 6),
                ))
                recent_losses.append((float(edge.snapshot.timestamp_ms), edge, actor))
        while recent_losses and timestamp_ms - recent_losses[0][0] > PAIR_WINDOW_MS:
            recent_losses.popleft()

        births = [
            edge for edge in edges
            if edge.camera_role == "outside" and edge.kind == "birth"
        ]
        if not births or not recent_losses:
            continue
        recent_primary = max(value[1] for value in recent_scores)
        recent_overflow = max(value[2] for value in recent_scores)
        threshold_owned = (
            recent_primary >= float(thresholds[0][1])
            or recent_overflow >= float(thresholds[1][1])
        )
        if threshold_owned:
            continue

        ordered_sources = sorted(recent_losses, key=lambda row: row[0], reverse=True)
        for destination in births:
            destination_ms = float(destination.snapshot.timestamp_ms)
            eligible = [
                row for row in ordered_sources
                if row[0] <= destination_ms + 1e-9
                and destination_ms - row[0] <= PAIR_WINDOW_MS + 1e-9
            ]
            if not eligible:
                continue
            pair_rows: list[PairCandidate] = []
            positive_indices: list[int] = []
            destination_actor = (
                None if actor_by_endpoint is None
                else actor_by_endpoint.get((
                    str(destination.slot_id),
                    int(destination.local_track_id),
                    round(float(destination.snapshot.timestamp_ms), 6),
                ))
            )
            source_gaps_ms = [destination_ms - row[0] for row in eligible]
            for rank, (source_ms, source_edge, source_actor) in enumerate(eligible):
                features = _pair_features(
                    source_edge.snapshot,
                    destination.snapshot,
                    source_ms=source_ms,
                    destination_ms=destination_ms,
                    current_primary=current_primary,
                    current_overflow=current_overflow,
                    recent_primary=recent_primary,
                    recent_overflow=recent_overflow,
                    camera_meta=example.camera_meta[tick],
                    source_count=len(eligible),
                    birth_count=len(births),
                    recency_rank=rank,
                )
                pair_rows.append(PairCandidate(
                    source_key=(
                        str(source_edge.slot_id),
                        int(source_edge.local_track_id),
                        round(source_ms, 3),
                    ),
                    source_ms=source_ms,
                    features=features,
                ))
                if actor_by_endpoint is not None and source_actor is not None and source_actor == destination_actor:
                    if any(
                        abs(source_ms - truth_ms) <= PAIR_WINDOW_MS + 1e-9
                        and abs(destination_ms - truth_ms) <= PAIR_WINDOW_MS + 1e-9
                        for truth_ms in exit_truth_by_actor.get(source_actor, ())
                    ):
                        positive_indices.append(rank)

            target_index: int | None = None
            if actor_by_endpoint is not None:
                target_index = positive_indices[0] if positive_indices else len(pair_rows)
            groups.append(CandidateGroup(
                world_id=example.world_id,
                family=example.family,
                destination_tick=tick,
                destination_ms=destination_ms,
                pairs=tuple(pair_rows),
                group_features=_group_features(
                    destination.snapshot,
                    current_primary=current_primary,
                    current_overflow=current_overflow,
                    recent_primary=recent_primary,
                    recent_overflow=recent_overflow,
                    camera_meta=example.camera_meta[tick],
                    source_gaps_ms=source_gaps_ms,
                    birth_count=len(births),
                ),
                target_index=target_index,
            ))
    return groups


class CompetitiveMatcher(nn.Module):
    def __init__(
        self,
        *,
        pair_mean: torch.Tensor,
        pair_std: torch.Tensor,
        group_mean: torch.Tensor,
        group_std: torch.Tensor,
    ) -> None:
        super().__init__()
        self.register_buffer("pair_mean", pair_mean.clone())
        self.register_buffer("pair_std", pair_std.clone())
        self.register_buffer("group_mean", group_mean.clone())
        self.register_buffer("group_std", group_std.clone())
        pair_dim = int(pair_mean.numel())
        group_dim = int(group_mean.numel())
        self.pair_net = nn.Sequential(
            nn.Linear(pair_dim, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        self.no_match_net = nn.Sequential(
            nn.Linear(group_dim, 24), nn.SiLU(), nn.Linear(24, 1)
        )

    def group_logits(self, group: CandidateGroup, pair_indices: list[int] | None = None) -> torch.Tensor:
        indices = list(range(len(group.pairs))) if pair_indices is None else pair_indices
        pair_matrix = torch.stack([group.pairs[index].features for index in indices])
        normalized_pairs = (pair_matrix - self.pair_mean) / self.pair_std
        pair_scores = self.pair_net(normalized_pairs).squeeze(-1)
        normalized_group = (group.group_features - self.group_mean) / self.group_std
        no_match = self.no_match_net(normalized_group).reshape(1)
        return torch.cat((pair_scores, no_match))


def _counts(full: bool):
    if full:
        return dict(
            scale=0.02,
            multi_crossing=32,
            continuous_stream=32,
            local_multiplicity=64,
            handoff_robustness=16,
            dense_crowd=72,
            tangential_edge_transfer=72,
        )
    return dict(
        scale=0.008,
        multi_crossing=12,
        continuous_stream=12,
        local_multiplicity=16,
        handoff_robustness=6,
        dense_crowd=24,
        tangential_edge_transfer=24,
    )


def build_owned(split: str, seed: int, *, full: bool, workers: int) -> list[OwnedExample]:
    # Build through the same deterministic curriculum used by build_examples,
    # but retain scorer-only ownership solely for assignment labels.
    params = _counts(full)
    counts = DEFAULT_COUNTS.scaled(float(params.pop("scale")))
    from dataclasses import replace
    counts = replace(counts, **params)
    items = build_curriculum(split=split, counts=counts, base_seed=seed)
    rows: list[OwnedExample] = []

    def collect(results) -> None:
        for index, row in enumerate(results, 1):
            rows.append(row)
            if index % 16 == 0 or index == len(items):
                print(json.dumps({"phase": split, "completed": index, "total": len(items)}), flush=True)

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize_cpu_worker) as pool:
            collect(pool.map(owned_example, items, chunksize=1))
    else:
        collect(map(owned_example, items))
    return rows


def compact(metrics: dict) -> dict:
    confusion = metrics["confusion"]
    tp, fp, fn = (int(confusion[key]) for key in ("tp", "fp", "fn"))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {
        "truth_events": int(metrics["truth_events"]),
        "observable_truth_events": int(metrics["observable_truth_events"]),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "duplicates": int(metrics["duplicates"]),
        "wrong_direction": int(metrics["wrong_direction"]),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(1e-12, precision + recall),
        "by_family": metrics["by_family"],
    }


def probability_rows(
    matcher: CompetitiveMatcher,
    examples: list[SceneCrossingExample],
    logits_rows: list[torch.Tensor],
    *,
    relation_threshold: float,
    thresholds: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[list[list[list[list[float]]]], dict[str, int]]:
    output = []
    counters = {"groups": 0, "rescues": 0, "no_match": 0, "below_threshold": 0, "owned_before_delay": 0, "source_reused": 0}
    matcher.eval()
    with torch.inference_mode():
        for example, logits in zip(examples, logits_rows, strict=True):
            probabilities = torch.sigmoid(logits.detach().cpu()).tolist()
            base_scores = torch.sigmoid(logits[..., 1, :]).detach().cpu()
            timestamps = [float(value) for value in example.timestamps_ms.tolist()]
            groups = candidate_groups(example, logits, thresholds=thresholds)
            used_sources: set[tuple[str, int, float]] = set()
            for group in groups:
                counters["groups"] += 1
                available = [
                    index for index, pair in enumerate(group.pairs)
                    if pair.source_key not in used_sources
                ]
                if not available:
                    counters["source_reused"] += 1
                    continue
                logits_group = matcher.group_logits(group, available)
                distribution = torch.softmax(logits_group, dim=0)
                best_local = int(torch.argmax(distribution).item())
                best_probability = float(distribution[best_local].item())
                if best_local == len(available):
                    counters["no_match"] += 1
                    continue
                if best_probability < relation_threshold:
                    counters["below_threshold"] += 1
                    continue
                selected_index = available[best_local]
                rescue_time_ms = group.destination_ms + float(DECISION_DELAY_MS)
                rescue_tick = next(
                    (index for index, timestamp_ms in enumerate(timestamps) if timestamp_ms >= rescue_time_ms - 1e-9),
                    None,
                )
                if rescue_tick is None:
                    continue
                ownership_start = group.destination_ms - PAIR_WINDOW_MS
                already_owned = any(
                    ownership_start - 1e-9 <= timestamps[index] <= timestamps[rescue_tick] + 1e-9
                    and (
                        float(base_scores[index, 0]) >= float(thresholds[0][1])
                        or float(base_scores[index, 1]) >= float(thresholds[1][1])
                    )
                    for index in range(rescue_tick + 1)
                )
                if already_owned:
                    counters["owned_before_delay"] += 1
                    continue
                probabilities[rescue_tick][1][0] = max(
                    float(probabilities[rescue_tick][1][0]),
                    float(thresholds[0][1]) + 0.10,
                )
                used_sources.add(group.pairs[selected_index].source_key)
                counters["rescues"] += 1
            output.append(probabilities)
    return output, counters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    random.seed(2026110381)
    torch.manual_seed(2026110381)
    train_seed = 2026110382 if args.full else 2026110378
    dev_seed = 2026110383 if args.full else 2026110379
    workers = 2 if args.full else 1
    train_owned = build_owned("competitive-assignment-train", train_seed, full=args.full, workers=workers)
    dev_owned = build_owned("competitive-assignment-dev", dev_seed, full=args.full, workers=workers)
    train_examples = [row.example for row in train_owned]
    dev_examples = [row.example for row in dev_owned]

    base_model, metadata, base_sha = load_scene_crossing_checkpoint(BASE)
    thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
    peak_prominence = float(metadata["architecture"]["peak_prominence"])
    train_logits = _logits_for_examples(base_model, train_examples, device=torch.device("cpu"))
    dev_logits = _logits_for_examples(base_model, dev_examples, device=torch.device("cpu"))
    train_groups = [
        group
        for owned, logits in zip(train_owned, train_logits, strict=True)
        for group in candidate_groups(
            owned.example,
            logits,
            thresholds=thresholds,
            actor_by_endpoint=owned.actor_by_endpoint,
        )
    ]
    dev_groups = [
        group
        for owned, logits in zip(dev_owned, dev_logits, strict=True)
        for group in candidate_groups(
            owned.example,
            logits,
            thresholds=thresholds,
            actor_by_endpoint=owned.actor_by_endpoint,
        )
    ]
    if not train_groups or not dev_groups:
        raise RuntimeError("competitive assignment produced no candidate groups")

    pair_train = torch.stack([pair.features for group in train_groups for pair in group.pairs])
    group_train = torch.stack([group.group_features for group in train_groups])
    matcher = CompetitiveMatcher(
        pair_mean=pair_train.mean(dim=0),
        pair_std=pair_train.std(dim=0).clamp(min=1e-4),
        group_mean=group_train.mean(dim=0),
        group_std=group_train.std(dim=0).clamp(min=1e-4),
    )
    positive_groups = sum(int(group.target_index != len(group.pairs)) for group in train_groups)
    negative_groups = len(train_groups) - positive_groups
    positive_weight = min(5.0, negative_groups / max(1, positive_groups))
    optimizer = torch.optim.AdamW(matcher.parameters(), lr=0.01, weight_decay=1e-3)
    best_state = None
    best_epoch = 0
    best_loss = float("inf")
    curve = []
    for epoch in range(121):
        if epoch:
            matcher.train()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for group in train_groups:
                assert group.target_index is not None
                logits_group = matcher.group_logits(group)
                target = torch.tensor([group.target_index], dtype=torch.long)
                loss = F.cross_entropy(logits_group.unsqueeze(0), target)
                if group.target_index != len(group.pairs):
                    loss = loss * positive_weight
                losses.append(loss)
            train_loss = torch.stack(losses).mean()
            train_loss.backward()
            optimizer.step()
        matcher.eval()
        with torch.inference_mode():
            dev_losses = []
            for group in dev_groups:
                assert group.target_index is not None
                dev_losses.append(F.cross_entropy(
                    matcher.group_logits(group).unsqueeze(0),
                    torch.tensor([group.target_index], dtype=torch.long),
                ))
            dev_loss = float(torch.stack(dev_losses).mean().item())
        if epoch % 10 == 0 or epoch == 120:
            curve.append({"epoch": epoch, "dev_loss": dev_loss})
        if dev_loss < best_loss - 1e-9:
            best_loss = dev_loss
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in matcher.state_dict().items()}
    assert best_state is not None
    matcher.load_state_dict(best_state)

    baseline = compact(_evaluate_logits(
        dev_examples,
        dev_logits,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
    ))
    settings = []
    for relation_threshold in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95):
        rows, counters = probability_rows(
            matcher,
            dev_examples,
            dev_logits,
            relation_threshold=relation_threshold,
            thresholds=thresholds,
        )
        metrics = compact(_evaluate_logits(
            dev_examples,
            dev_logits,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
            probability_rows=rows,
        ))
        settings.append({"relation_threshold": relation_threshold, "counters": counters, "metrics": metrics})

    viable = [
        row for row in settings
        if row["metrics"]["tp"] > baseline["tp"]
        and row["metrics"]["fp"] <= baseline["fp"]
        and row["metrics"]["fn"] < baseline["fn"]
        and row["metrics"]["duplicates"] <= baseline["duplicates"]
        and row["metrics"]["wrong_direction"] <= baseline["wrong_direction"]
        and row["metrics"]["f1"] + 1e-12 >= baseline["f1"]
    ]
    selected = None if not viable else max(
        viable,
        key=lambda row: (
            row["metrics"]["tp"],
            row["metrics"]["f1"],
            row["relation_threshold"],
        ),
    )
    tag = "full" if args.full else "smoke"
    OUT.mkdir(parents=True, exist_ok=True)
    checkpoint = OUT / f"competitive-endpoint-assignment-{tag}.pt"
    report = OUT / f"competitive-endpoint-assignment-{tag}.json"
    torch.save({
        "schema_version": 1,
        "kind": "passage_competitive_endpoint_assignment_experiment",
        "base_sha256": base_sha,
        "state_dict": matcher.state_dict(),
        "selected_relation_threshold": None if selected is None else selected["relation_threshold"],
        "decision_delay_ms": float(DECISION_DELAY_MS),
        "pair_window_ms": PAIR_WINDOW_MS,
        "training": {
            "data_policy": "synthetic_only",
            "model_seed": 2026110381,
            "train_seed": train_seed,
            "dev_seed": dev_seed,
            "selected_epoch": best_epoch,
            "positive_group_weight": positive_weight,
        },
    }, checkpoint)
    payload = {
        "schema_version": 1,
        "synthetic_only": True,
        "snapshot_commit": "9ba78bbd78b537f649b7124f5d9a57c5a834c9ff",
        "full": bool(args.full),
        "base_sha256": base_sha,
        "train_worlds": len(train_examples),
        "dev_worlds": len(dev_examples),
        "train_groups": len(train_groups),
        "train_positive_groups": positive_groups,
        "dev_groups": len(dev_groups),
        "dev_positive_groups": sum(int(group.target_index != len(group.pairs)) for group in dev_groups),
        "best_epoch": best_epoch,
        "best_dev_assignment_loss": best_loss,
        "positive_group_weight": positive_weight,
        "curve": curve,
        "baseline": baseline,
        "settings": settings,
        "selected": selected,
        "checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": sha256(checkpoint),
    }
    report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(report),
        "baseline": baseline,
        "selected": selected,
        "train_groups": len(train_groups),
        "dev_groups": len(dev_groups),
        "best_epoch": best_epoch,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
