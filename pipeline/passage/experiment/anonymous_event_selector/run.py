"""Research-only P065 event-set critic using frozen causal scene representations.

Train on synthetic anonymous event/truth assignments. P065 generates proposals;
the critic can veto, never create, an event. It sees no physical actor owner,
cross-camera ID, persistent track ID, reviewed real pixels, or truth at inference.
Decisions require closure of a short competing-event group: this experiment is
not a drop-in low-latency replacement for the streaming production runtime.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from pipeline.passage.experiment.anonymous_event_cardinality.run import (
    GAP_MS, LOOKBACK_MS, MODEL_PATH, Population, load_population, prepare_worlds,
)
from pipeline.passage.scene_crossing import (
    DIRECTIONS, SceneCrossingDirectionalModel, load_scene_crossing_checkpoint,
)
from pipeline.passage.training.train import (
    DEFAULT_EVENT_ASSOCIATION_MS, _match_events_to_truth, _score_settled_events,
)


HIDDEN_DIM = 96
SCALAR_DIM = 22
FEATURE_DIM = 3 * HIDDEN_DIM + SCALAR_DIM
MAX_GROUP_SPAN_MS = 6000.0
OUT = Path("pipeline/passage/experiment/anonymous_event_selector/output")


def populations(smoke: bool) -> tuple[Population, Population, Population]:
    if smoke:
        return (
            Population("selector-v3-smoke-train", 2026110982, .001, 11, 8, 8, 32),
            Population("selector-v3-smoke-dev", 2026110983, .001, 7, 7, 7, 20),
            Population("selector-v3-smoke-holdout", 2026110984, .001, 7, 7, 7, 20),
        )
    return (
        Population("selector-v3-train", 2026110992, .006, 38, 30, 30, 112),
        Population("selector-v3-dev", 2026110993, .003, 20, 18, 18, 60),
        Population("selector-v3-holdout", 2026110994, .003, 20, 18, 18, 60),
    )


@torch.inference_mode()
def frozen_scene_hidden(teacher, example, device: torch.device) -> torch.Tensor:
    """Reuse the exact pre-head P065 expert state, with no new learned encoder."""
    if type(teacher) is not SceneCrossingDirectionalModel:
        raise ValueError("P065 teacher must be a directional scene model")
    people = example.people.unsqueeze(0).to(device)
    mask = example.people_mask.unsqueeze(0).to(device)
    camera = example.camera_meta.unsqueeze(0).to(device)
    entry_mask = mask
    if teacher.entry_excludes_retired_tracklets:
        raise ValueError("this trial requires P065 without retired-tracklet entry filtering")
    entry = teacher._forward_hidden(people, entry_mask, camera)[0]
    exit_ = teacher.exit_expert._forward_hidden(people, mask, camera)[0]
    return torch.stack((entry, exit_), dim=1).cpu()


def event_descriptors(example, hidden: torch.Tensor, group, group_frames: torch.Tensor) -> torch.Tensor:
    """Frozen scene history at each event's neural evidence and emission.

    The group-frame tensor contains P065's four probabilities and camera
    occupancy but not a person ID. Select only prefix times available when
    the candidate would have been emitted; other proposals are known at group
    closure, not before. Group closure latency is measured in the report.
    """
    times = example.timestamps_ms
    group_start = group[0].emitted_at_ms - LOOKBACK_MS
    in_window = torch.where(
        (times >= group_start) & (times <= group[-1].emitted_at_ms + GAP_MS)
    )[0]
    first = int(in_window[0]) if len(in_window) else len(times) - 1

    def sample_index(at_ms: float) -> int:
        index = int(torch.searchsorted(times, torch.tensor(at_ms, dtype=times.dtype), right=True)) - 1
        return max(0, min(len(times) - 1, index))

    output = []
    for index, event in enumerate(group):
        role = DIRECTIONS.index(event.direction)
        lane = 0 if ":primary:" in event.evidence_ids[0] else 1
        emission = sample_index(event.emitted_at_ms)
        evidence = sample_index(event.evidence_timestamps_ms[0])
        frame_index = max(0, min(len(group_frames) - 1, emission - first))
        probabilities = group_frames[frame_index, 40:44]
        earlier = [other.emitted_at_ms for other in group[:index]
                   if other.direction == event.direction]
        later = [other.emitted_at_ms for other in group[index + 1:]
                 if other.direction == event.direction]
        scalars = torch.tensor([
            float(role), float(lane),
            index / max(1, len(group) - 1),
            min(3.0, (event.emitted_at_ms - group[0].emitted_at_ms) / GAP_MS),
            min(3.0, (group[-1].emitted_at_ms - event.emitted_at_ms) / GAP_MS),
            min(3.0, (event.emitted_at_ms - earlier[-1]) / GAP_MS) if earlier else 3.0,
            min(3.0, (later[0] - event.emitted_at_ms) / GAP_MS) if later else 3.0,
            min(3.0, max(0.0, event.emitted_at_ms - event.evidence_timestamps_ms[0]) / GAP_MS),
            min(1.0, sum(other.direction == event.direction for other in group) / 6),
            min(3.0, (event.evidence_timestamps_ms[0] - group_start) / LOOKBACK_MS),
            *example.camera_meta[emission].flatten().tolist(),
            *probabilities.tolist(),
        ], dtype=torch.float32)
        if len(scalars) != SCALAR_DIM:
            raise AssertionError("event scalar contract changed")
        output.append(torch.cat((
            scalars,
            hidden[emission, role],
            hidden[evidence, role],
            hidden[emission, 1 - role],
        )))
    return torch.stack(output)


def rows_for_worlds(worlds, teacher, device: torch.device):
    groups = []
    for world in worlds:
        hidden = frozen_scene_hidden(teacher, world.example, device)
        _, matched, _ = _match_events_to_truth(
            world.events, world.example.truth_events,
            event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
        )
        indexes = {id(event): index for index, event in enumerate(world.events)}
        for events, (frames, _aux) in zip(world.groups, world.features, strict=True):
            features = event_descriptors(world.example, hidden, events, frames)
            truth = torch.tensor(
                [float(indexes[id(event)] in matched) for event in events],
                dtype=torch.float32,
            )
            groups.append((features, truth))
    return groups


def collate(rows):
    features, labels = zip(*rows, strict=True)
    mask = torch.arange(max(len(row) for row in labels))[None] < torch.tensor(
        [len(row) for row in labels]
    )[:, None]
    return pad_sequence(features, batch_first=True), pad_sequence(labels, batch_first=True), mask


class AnonymousEventSelector(nn.Module):
    """Group-equivariant event critic with explicit no-event possibility."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.LayerNorm(FEATURE_DIM), nn.Linear(FEATURE_DIM, 96), nn.ReLU())
        self.attend = nn.MultiheadAttention(96, 4, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(96 * 3), nn.Linear(96 * 3, 64),
                                 nn.ReLU(), nn.Linear(64, 1))

    def forward(self, features, mask):
        z = self.embed(features)
        context, _ = self.attend(z, z, z, key_padding_mask=~mask, need_weights=False)
        return self.out(torch.cat((z, context, z - context), dim=-1)).squeeze(-1)


def criterion(scores, labels, valid, features):
    bce = F.binary_cross_entropy_with_logits(scores, labels, reduction="none")
    weights = torch.where(labels > 0.5, 1.0, 3.0) * valid
    classification = (bce * weights).sum() / weights.sum().clamp(min=1)
    positive = (labels > 0.5) & valid
    negative = (labels < 0.5) & valid
    same_direction = features[..., 0].unsqueeze(-1) == features[..., 0].unsqueeze(-2)
    competing = positive.unsqueeze(-1) & negative.unsqueeze(-2) & same_direction
    margin = F.softplus(0.3 - (scores.unsqueeze(-1) - scores.unsqueeze(-2)))
    ranking = (margin * competing).sum() / competing.sum().clamp(min=1)
    return classification + 0.6 * ranking


def fit(train_rows, dev_rows, *, epochs: int, device: torch.device):
    torch.manual_seed(2026110985)
    random.seed(2026110985)
    model = AnonymousEventSelector().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
    best_loss, best_state, history = float("inf"), None, []
    for epoch in range(1, epochs + 1):
        model.train()
        indexes = list(range(len(train_rows)))
        random.shuffle(indexes)
        for start in range(0, len(indexes), 24):
            x, y, mask = collate([train_rows[i] for i in indexes[start:start + 24]])
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x, mask), y, mask, x)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        total = count = 0
        with torch.inference_mode():
            for start in range(0, len(dev_rows), 24):
                x, y, mask = collate(dev_rows[start:start + 24])
                x, y, mask = x.to(device), y.to(device), mask.to(device)
                n = int(mask.sum())
                total += float(criterion(model(x, mask), y, mask, x)) * n
                count += n
        loss = total / max(1, count)
        history.append({"epoch": epoch, "dev_loss": round(loss, 6)})
        print(json.dumps({"phase": "epoch", **history[-1]}), flush=True)
        if loss < best_loss - 1e-8:
            best_loss = loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    return model.eval(), history, min(history, key=lambda r: r["dev_loss"])["epoch"]


@torch.inference_mode()
def predict(model, rows, device):
    model.eval()
    predictions = []
    for start in range(0, len(rows), 24):
        x, _, mask = collate(rows[start:start + 24])
        scores = model(x.to(device), mask.to(device)).sigmoid().cpu()
        predictions.extend(scores[i, :len(row[1])].clone()
                           for i, row in enumerate(rows[start:start + 24]))
    return predictions


def select_competing_group(group, scores, *, confidence: float, margin: float):
    """Only veto a clearly weaker same-direction alternative, never an isolate.

    In particular, an early false P065 event and a later real event must
    compete within the group rather than suppressing a crossing solely for
    having low absolute model confidence. Multi-crossing support is preserved
    unless its alternative scores are well separated. Abstain on long groups.
    """
    if len(group) != len(scores):
        raise ValueError("event score and proposal counts differ")
    if not group or group[-1].emitted_at_ms - group[0].emitted_at_ms > MAX_GROUP_SPAN_MS:
        return tuple(group)
    retained = []
    for index, (event, probability) in enumerate(zip(group, scores, strict=True)):
        peers = [other for other, candidate in enumerate(group)
                 if candidate.direction == event.direction]
        if len(peers) < 2:
            retained.append(event)
            continue
        strongest = max(peers, key=lambda other: (float(scores[other]), -other))
        gap = float(scores[strongest]) - float(probability)
        if index != strongest and float(probability) < confidence and gap >= margin:
            continue
        retained.append(event)
    return tuple(retained)


def evaluate(worlds, scores, *, confidence: float, margin: float):
    cursor = 0
    kept_events, all_events, kept_by_world = [], [], []
    for world in worlds:
        kept = []
        for group in world.groups:
            group_scores = scores[cursor]
            cursor += 1
            kept.extend(select_competing_group(
                group, group_scores, confidence=confidence, margin=margin,
            ))
        kept_by_world.append(kept)
        kept_events.extend(kept)
        all_events.extend(world.events)
    if cursor != len(scores):
        raise ValueError("unused event-group scores")
    truths = [event for world in worlds for event in world.example.truth_events]
    family = {world.example.world_id: world.example.family for world in worlds}
    observable = frozenset(key for world in worlds for key in world.example.observable_event_keys)

    def metrics(events):
        report = _score_settled_events(events, truth_events=truths,
            observable_event_keys=observable, family_by_stream=family)
        return {**report["confusion"], "duplicates": report["duplicates"],
                "wrong_direction": report["wrong_direction"],
                "precision": report["precision"], "recall": report["recall"]}

    lost = []
    for world, subset in zip(worlds, kept_by_world, strict=True):
        _, _, before = _match_events_to_truth(world.events, world.example.truth_events,
            event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS)
        _, _, after = _match_events_to_truth(subset, world.example.truth_events,
            event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS)
        lost.extend((world.example.world_id, index) for index in before - after)
    return {"baseline": metrics(all_events), "candidate": metrics(kept_events),
            "removed": len(all_events) - len(kept_events),
            "previously_matched_truths_lost": len(lost), "lost_preview": lost[:8]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=18)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA laptop required; do not run on Jetson")
    if args.workers < 1 or args.epochs < 1:
        parser.error("workers and epochs must be positive")
    device = torch.device("cuda")
    populations_used = populations(args.smoke)
    teacher, meta, p065_sha = load_scene_crossing_checkpoint(MODEL_PATH)
    teacher = teacher.to(device).eval()
    train = prepare_worlds(load_population(populations_used[0], args.workers), teacher, meta, device)
    dev = prepare_worlds(load_population(populations_used[1], args.workers), teacher, meta, device)
    train_rows, dev_rows = rows_for_worlds(train, teacher, device), rows_for_worlds(dev, teacher, device)
    if not train_rows or not dev_rows:
        raise ValueError("no P065 settled events in the synthetic populations")
    print(json.dumps({"phase": "population", "train_worlds": len(train), "dev_worlds": len(dev),
        "train_groups": len(train_rows), "dev_groups": len(dev_rows),
        "train_false_proposals": sum(int((labels == 0).sum()) for _, labels in train_rows),
        "dev_false_proposals": sum(int((labels == 0).sum()) for _, labels in dev_rows)}), flush=True)
    model, history, epoch = fit(train_rows, dev_rows, epochs=args.epochs, device=device)
    probabilities = predict(model, dev_rows, device)
    trials = []
    for confidence in (0.35, 0.50, 0.65, 0.80):
        for margin in (0.10, 0.20, 0.30):
            result = evaluate(dev, probabilities, confidence=confidence, margin=margin)
            trials.append((confidence, margin, result))
            print(json.dumps({"phase": "dev_gate", "confidence": confidence,
                              "margin": margin, **result}), flush=True)
    safe = [(confidence, margin, result) for confidence, margin, result in trials
            if result["previously_matched_truths_lost"] == 0
            and result["candidate"]["tp"] >= result["baseline"]["tp"]]
    chosen = min(safe, key=lambda row: (row[2]["candidate"]["fp"], -row[1], row[0])) if safe else None
    improvement = chosen is not None and chosen[2]["candidate"]["fp"] < chosen[2]["baseline"]["fp"]
    verdict = "development_safety_rejection" if not improvement else "selected_before_holdout"
    result = {"schema_version": 3, "kind": "passage_anonymous_event_selector_v3_result",
        "data_origin": "synthetic_only", "p065_sha256": p065_sha,
        "populations": [asdict(p) for p in populations_used],
        "worlds": {"train": len(train), "dev": len(dev)},
        "groups": {"train": len(train_rows), "dev": len(dev_rows)},
        "selected_epoch": epoch, "history": history,
        "development": [{"confidence": confidence, "margin": margin, **r}
                        for confidence, margin, r in trials],
        "selected_confidence": chosen[0] if improvement else None,
        "selected_margin": chosen[1] if improvement else None,
        "max_group_span_ms": MAX_GROUP_SPAN_MS,
        "real_data_used": False, "production_action": "none_P065_retained",
        "decision": verdict, "holdout": "unopened"}
    if improvement:
        print(json.dumps({"phase": "frozen_selection", "selected_epoch": epoch,
                          "confidence": chosen[0], "margin": chosen[1]}), flush=True)
        holdout = prepare_worlds(load_population(populations_used[2], args.workers), teacher, meta, device)
        held_rows = rows_for_worlds(holdout, teacher, device)
        held_result = evaluate(holdout, predict(model, held_rows, device),
                               confidence=chosen[0], margin=chosen[1])
        result["worlds"]["holdout"] = len(holdout)
        result["groups"]["holdout"] = len(held_rows)
        result["holdout"] = held_result
        passed = (held_result["previously_matched_truths_lost"] == 0
                  and held_result["candidate"]["tp"] >= held_result["baseline"]["tp"]
                  and held_result["candidate"]["fp"] < held_result["baseline"]["fp"]
                  and held_result["candidate"]["duplicates"] <= held_result["baseline"]["duplicates"])
        result["decision"] = "promising_synthetic_only" if passed else "holdout_safety_rejection"
    OUT.mkdir(parents=True, exist_ok=True)
    filename = "v3-smoke.json" if args.smoke else "v3-result.json"
    (OUT / filename).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if result["decision"] == "promising_synthetic_only" and not args.smoke:
        torch.save({"model": model.cpu().state_dict(), "confidence": chosen[0],
                    "margin": chosen[1], "p065_sha256": p065_sha}, OUT / "v3-candidate.pt")
    print(json.dumps({"phase": "result", "decision": result["decision"],
        "holdout": result["holdout"], "result": str(OUT / filename)}), flush=True)


if __name__ == "__main__":
    main()
