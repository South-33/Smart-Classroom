"""Synthetic-only anonymous event-group cardinality trial against frozen P065.

Learn the number of correct entry and exit events among competing *settled*
P065 events. Physical actor IDs are never model inputs or supervised owners;
only the anonymous event matcher gives a count target per direction and group.
The candidate may veto an existing event, never invent one.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

from pipeline.passage.scene_crossing import BASE_PERSON_DIM, DIRECTIONS, load_scene_crossing_checkpoint
from pipeline.passage.training.scene_crossing import (
    _batched_logits_for_examples,
    _events_for_logits,
    build_examples,
)
from pipeline.passage.training.train import (
    DEFAULT_EVENT_ASSOCIATION_MS,
    _match_events_to_truth,
    _score_settled_events,
)


GAP_MS = 2400.0
LOOKBACK_MS = 3500.0
GRID = 4
MAX_CARDINALITY = 5
MODEL_PATH = Path("pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt")
OUT = Path("pipeline/passage/experiment/anonymous_event_cardinality/output")


@dataclass(frozen=True)
class Population:
    split: str
    seed: int
    scale: float
    multi_crossing: int
    continuous_stream: int
    local_multiplicity: int
    dense_crowd: int


def populations(smoke: bool) -> tuple[Population, Population, Population]:
    if smoke:
        return (
            Population("train", 2026110922, .001, 8, 6, 6, 20),
            Population("dev", 2026110923, .001, 5, 5, 5, 14),
            Population("holdout", 2026110924, .001, 5, 5, 5, 14),
        )
    return (
        Population("train", 2026110932, .006, 32, 28, 28, 96),
        Population("dev", 2026110933, .003, 18, 16, 16, 50),
        Population("holdout", 2026110934, .003, 18, 16, 16, 50),
    )


def anonymous_envelope(example, p065_logits):
    """No track IDs, actor IDs, or correspondence; repeated boxes merge by max."""
    people = example.people
    mask = example.people_mask & (people[..., BASE_PERSON_DIM] >= -0.5)
    cx, cy, bw, bh = (people[..., i] for i in range(4))
    left, right = cx - bw / 2, cx + bw / 2
    top, bottom = cy - bh / 2, cy + bh / 2
    lo = torch.arange(GRID, dtype=people.dtype) / GRID
    hi = lo + 1.0 / GRID
    ox = (torch.minimum(right[..., None], hi) - torch.maximum(left[..., None], lo)).clamp(min=0)
    oy = (torch.minimum(bottom[..., None], hi) - torch.maximum(top[..., None], lo)).clamp(min=0)
    envelope = (ox[..., :, None] * oy[..., None, :] * GRID * GRID)
    envelope = envelope.clamp(0, 1).masked_fill(~mask[..., None, None], 0).amax(dim=2)
    return torch.cat((envelope.flatten(start_dim=1),
                      example.camera_meta.flatten(start_dim=1),
                      p065_logits.sigmoid().flatten(start_dim=1)), dim=-1)


def group_events(events):
    """Group competing emissions without looking at truth or physical identities."""
    groups = []
    for event in sorted(events, key=lambda e: (e.emitted_at_ms, e.direction, e.evidence_ids)):
        if not groups or event.emitted_at_ms - groups[-1][-1].emitted_at_ms > GAP_MS:
            groups.append([])
        groups[-1].append(event)
    return tuple(tuple(group) for group in groups)


def group_features(example, frame_features, events):
    """Only observations available by closure, with event pulses at emission time."""
    start = events[0].emitted_at_ms - LOOKBACK_MS
    end = events[-1].emitted_at_ms + GAP_MS
    times = example.timestamps_ms
    selected = torch.where((times >= start) & (times <= end))[0]
    if not len(selected):
        selected = torch.tensor((len(times) - 1,), dtype=torch.long)
    first, last = int(selected[0]), int(selected[-1])
    features = torch.zeros((last - first + 1, frame_features.shape[-1] + len(DIRECTIONS)))
    features[:, :frame_features.shape[-1]] = frame_features[first:last + 1]
    counts = Counter(event.direction for event in events)
    for event in events:
        position = int(torch.searchsorted(times, torch.tensor(event.emitted_at_ms, dtype=times.dtype)))
        position = max(first, min(last, position)) - first
        features[position, frame_features.shape[-1] + DIRECTIONS.index(event.direction)] += 1.0
    aux = torch.tensor((
        min(1.0, counts["entry"] / MAX_CARDINALITY),
        min(1.0, counts["exit"] / MAX_CARDINALITY),
        min(1.0, (events[-1].emitted_at_ms - events[0].emitted_at_ms) / (2 * GAP_MS)),
    ))
    return features, aux


@dataclass
class Prepared:
    example: object
    events: tuple
    groups: tuple[tuple, ...]
    features: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    targets: tuple[torch.Tensor, ...]


def prepare_worlds(examples, teacher, metadata, device):
    rows = _batched_logits_for_examples(teacher, examples, batch_size=24, device=device)
    thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    prepared = []
    for example, logits in zip(examples, rows, strict=True):
        events = tuple(sorted(
            _events_for_logits(example, logits, thresholds=thresholds, peak_prominence=prominence),
            key=lambda e: (e.emitted_at_ms, e.direction, e.evidence_ids),
        ))
        groups = group_events(events)
        _, matched, _ = _match_events_to_truth(
            events, example.truth_events, event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
        )
        event_indices = {id(event): i for i, event in enumerate(events)}
        frame = anonymous_envelope(example, logits)
        features = tuple(group_features(example, frame, group) for group in groups)
        targets = tuple(torch.tensor([
            min(MAX_CARDINALITY, sum(
                event_indices[id(event)] in matched and event.direction == direction for event in group
            )) for direction in DIRECTIONS
        ], dtype=torch.long) for group in groups)
        prepared.append(Prepared(example, events, groups, features, targets))
    return prepared


class EventGroupCardinality(nn.Module):
    """Small causal encoder; output is (entry count, exit count) categorical."""
    def __init__(self):
        super().__init__()
        self.recurrent = nn.GRU(2 * GRID * GRID + 8 + 4 + len(DIRECTIONS), 64, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(67), nn.Linear(67, 64), nn.ReLU(),
            nn.Linear(64, len(DIRECTIONS) * (MAX_CARDINALITY + 1)),
        )

    def forward(self, windows, aux, lengths):
        packed = pack_padded_sequence(windows, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.recurrent(packed)
        output = self.head(torch.cat((hidden[-1], aux), dim=-1))
        return output.reshape(-1, len(DIRECTIONS), MAX_CARDINALITY + 1)


def collate(rows):
    windows, aux, labels, candidate_counts = zip(*rows, strict=True)
    lengths = torch.tensor([len(window) for window in windows], dtype=torch.long)
    return (pad_sequence(windows, batch_first=True), torch.stack(aux),
            torch.stack(labels), torch.stack(candidate_counts), lengths)


def flat_rows(prepared):
    result = []
    for world in prepared:
        for group, (features, aux), target in zip(world.groups, world.features, world.targets, strict=True):
            candidates = Counter(event.direction for event in group)
            result.append((features, aux, target,
                           torch.tensor([candidates[d] for d in DIRECTIONS])))
    return result


def group_loss(logits, targets, candidate_counts):
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none")
    # A group with an extra P065 emission is a rare, high-value hard negative.
    weight = (1.0 + 2.0 * (targets < candidate_counts).any(dim=-1).float())
    return (loss.reshape(-1, len(DIRECTIONS)).mean(dim=-1) * weight).sum() / weight.sum()


def train_model(train_rows, dev_rows, epochs, device):
    torch.manual_seed(2026110935)
    random.seed(2026110935)
    model = EventGroupCardinality().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    history, best_state, best_loss = [], None, float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_rows)))
        random.shuffle(order)
        for begin in range(0, len(order), 16):
            windows, aux, targets, counts, lengths = collate(
                [train_rows[i] for i in order[begin:begin + 16]]
            )
            optimizer.zero_grad(set_to_none=True)
            output = model(windows.to(device), aux.to(device), lengths)
            loss = group_loss(output, targets.to(device), counts.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        scores = []
        with torch.inference_mode():
            for begin in range(0, len(dev_rows), 16):
                windows, aux, targets, counts, lengths = collate(dev_rows[begin:begin + 16])
                output = model(windows.to(device), aux.to(device), lengths)
                scores.append((float(group_loss(output, targets.to(device), counts.to(device))), len(lengths)))
        dev_loss = sum(loss * size for loss, size in scores) / max(1, sum(size for _, size in scores))
        row = {"epoch": epoch, "dev_weighted_group_loss": round(dev_loss, 6)}
        history.append(row)
        print(json.dumps({"phase": "epoch", **row}), flush=True)
        if dev_loss < best_loss - 1e-8:
            best_loss = dev_loss
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    return model.eval(), history, min(history, key=lambda row: row["dev_weighted_group_loss"])["epoch"]


@torch.inference_mode()
def predictions(model, rows, device):
    model.eval()
    answers = []
    for begin in range(0, len(rows), 16):
        windows, aux, _, _, lengths = collate(rows[begin:begin + 16])
        answer = model(windows.to(device), aux.to(device), lengths).softmax(dim=-1).cpu()
        answers.extend(answer.unbind())
    return answers


def cardinality_veto(group, probabilities, *, confidence):
    """Honor null and count choices only when confidently below P065 group count."""
    kept, removed = [], []
    seen = Counter()
    for event in group:
        seen[event.direction] += 1
        count = seen[event.direction]
        direction = DIRECTIONS.index(event.direction)
        if count <= MAX_CARDINALITY and float(probabilities[direction, :count].sum()) >= confidence:
            removed.append(event)
        else:
            kept.append(event)
    return kept, removed


def score(prepared, predictions_by_group, confidence):
    cursor = 0
    retained, removed_count = [], 0
    for world in prepared:
        kept = []
        for group in world.groups:
            yes, no = cardinality_veto(group, predictions_by_group[cursor], confidence=confidence)
            cursor += 1
            kept.extend(yes)
            removed_count += len(no)
        retained.append(tuple(kept))
    if cursor != len(predictions_by_group):
        raise ValueError("group prediction count does not match prepared worlds")

    def summarize(events_by_world):
        result = _score_settled_events(
            [event for events in events_by_world for event in events],
            truth_events=[truth for world in prepared for truth in world.example.truth_events],
            observable_event_keys=frozenset(key for world in prepared for key in world.example.observable_event_keys),
            family_by_stream={world.example.world_id: world.example.family for world in prepared},
        )
        return {"tp": result["confusion"]["tp"], "fp": result["confusion"]["fp"],
                "fn": result["confusion"]["fn"], "duplicates": result["duplicates"],
                "wrong_direction": result["wrong_direction"],
                "precision": result["precision"], "recall": result["recall"]}

    return {"baseline": summarize([world.events for world in prepared]),
            "candidate": summarize(retained), "removed": removed_count}


def load_population(population, workers):
    return build_examples(
        split=f"anonymous-event-cardinality-v1-{population.split}",
        seed=population.seed, scale=population.scale,
        multi_crossing=population.multi_crossing,
        continuous_stream=population.continuous_stream,
        local_multiplicity=population.local_multiplicity,
        dense_crowd=population.dense_crowd,
        handoff_robustness=0, dataset_workers=workers,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=18)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Use laptop CUDA, never the live Jetson")
    if args.workers < 1 or args.epochs < 1:
        parser.error("workers and epochs must be positive")
    device = torch.device("cuda")
    populations_used = populations(args.smoke)
    teacher, metadata, teacher_sha = load_scene_crossing_checkpoint(MODEL_PATH)
    teacher = teacher.to(device).eval()
    train_worlds = prepare_worlds(load_population(populations_used[0], args.workers), teacher, metadata, device)
    dev_worlds = prepare_worlds(load_population(populations_used[1], args.workers), teacher, metadata, device)
    train_rows, dev_rows = flat_rows(train_worlds), flat_rows(dev_worlds)
    if not train_rows or not dev_rows:
        raise RuntimeError("no settled P065 event groups to learn")
    print(json.dumps({"phase": "population", "train_worlds": len(train_worlds),
                      "dev_worlds": len(dev_worlds), "train_groups": len(train_rows),
                      "dev_groups": len(dev_rows),
                      "dev_hard_negative_groups": sum(bool((target < counts).any())
                                                     for _, _, target, counts in dev_rows)}), flush=True)
    model, history, epoch = train_model(train_rows, dev_rows, args.epochs, device)
    dev_predictions = predictions(model, dev_rows, device)
    dev_results = []
    for confidence in (0.70, 0.80, 0.90, 0.95, 0.98):
        result = score(dev_worlds, dev_predictions, confidence)
        dev_results.append((confidence, result))
        print(json.dumps({"phase": "dev_gate", "confidence": confidence, **result}), flush=True)
    recall_safe = [(conf, result) for conf, result in dev_results
                   if result["candidate"]["tp"] >= result["baseline"]["tp"]]
    selected = min(recall_safe, key=lambda row: (row[1]["candidate"]["fp"], -row[0])) if recall_safe else None
    confidence = selected[0] if selected is not None else 1.0
    print(json.dumps({"phase": "frozen_selection", "epoch": epoch, "confidence": confidence}), flush=True)
    # Holdout seed, scene generation, predictions, and metrics are unopened until this boundary.
    holdout_worlds = prepare_worlds(
        load_population(populations_used[2], args.workers), teacher, metadata, device
    )
    holdout_rows = flat_rows(holdout_worlds)
    holdout = score(holdout_worlds, predictions(model, holdout_rows, device), confidence)
    accepted = (
        holdout["candidate"]["tp"] >= holdout["baseline"]["tp"]
        and holdout["candidate"]["fp"] < holdout["baseline"]["fp"]
        and holdout["candidate"]["duplicates"] <= holdout["baseline"]["duplicates"]
    )
    result = {
        "kind": "passage_anonymous_event_cardinality_v1_result",
        "data_origin": "synthetic_only",
        "p065_sha256": teacher_sha,
        "populations": [asdict(row) for row in populations_used],
        "worlds": {"train": len(train_worlds), "dev": len(dev_worlds), "holdout": len(holdout_worlds)},
        "groups": {"train": len(train_rows), "dev": len(dev_rows), "holdout": len(holdout_rows)},
        "epoch": epoch, "confidence": confidence, "history": history,
        "dev": [{"confidence": conf, **score_row} for conf, score_row in dev_results],
        "holdout": holdout,
        "decision": "promising_synthetic_only" if accepted else "reject_before_real_evaluation",
        "production_action": "none_P065_retained",
        "real_data_used": False,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    name = "smoke.json" if args.smoke else "result.json"
    (OUT / name).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if accepted and not args.smoke:
        torch.save({"model": model.cpu().state_dict(), "p065_sha256": teacher_sha,
                    "confidence": confidence}, OUT / "candidate.pt")
    print(json.dumps({"phase": "result", "decision": result["decision"],
                      "holdout": holdout, "result": str(OUT / name)}), flush=True)


if __name__ == "__main__":
    main()
