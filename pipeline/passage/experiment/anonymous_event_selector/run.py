"""Synthetic-only per-event critic for competing anonymous P065 crossings.

Unlike a group cardinality head, the critic can choose *which* P065 event is
credible, including none, using only causal image-space scene evidence and
the anonymous candidate's direction, timing, score and lane. It cannot add
events or obtain physical actor/track ownership at inference time.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from pipeline.passage.experiment.anonymous_event_cardinality.run import (
    GAP_MS,
    LOOKBACK_MS,
    MODEL_PATH,
    group_events,
    prepare_worlds,
    load_population,
    Population,
)
from pipeline.passage.scene_crossing import DIRECTIONS, load_scene_crossing_checkpoint
from pipeline.passage.training.train import (
    DEFAULT_EVENT_ASSOCIATION_MS,
    _match_events_to_truth,
    _score_settled_events,
)


FEATURE_DIM = 46
META_DIM = 12
OUT = Path("pipeline/passage/experiment/anonymous_event_selector/output")


def populations(smoke: bool) -> tuple[Population, Population, Population]:
    if smoke:
        return (
            Population("selector-smoke-train", 2026110942, .001, 8, 6, 6, 22),
            Population("selector-smoke-dev", 2026110943, .001, 6, 5, 5, 16),
            Population("selector-smoke-holdout", 2026110944, .001, 6, 5, 5, 16),
        )
    return (
        Population("selector-train", 2026110952, .006, 36, 28, 28, 104),
        Population("selector-dev", 2026110953, .003, 20, 18, 18, 54),
        Population("selector-holdout", 2026110954, .003, 20, 18, 18, 54),
    )


def candidate_features(example, sequence: torch.Tensor, group) -> tuple[torch.Tensor, torch.Tensor]:
    """Return candidate-local causal indices and anonymous per-event metadata."""
    source_times = example.timestamps_ms
    active = torch.where((source_times >= group[0].emitted_at_ms - LOOKBACK_MS)
                         & (source_times <= group[-1].emitted_at_ms + GAP_MS))[0]
    first = int(active[0]) if len(active) else len(source_times) - 1
    other = [e.emitted_at_ms for e in group]
    rows = []
    frame_steps = []
    for i, event in enumerate(group):
        pos = int(torch.searchsorted(source_times, torch.tensor(event.emitted_at_ms, dtype=source_times.dtype)))
        step = max(0, min(len(sequence) - 1, pos - first))
        frame_steps.append(step)
        role = DIRECTIONS.index(event.direction)
        lane = 0 if ":primary:" in event.evidence_ids[0] else 1
        prior_same = [e.emitted_at_ms for e in group[:i] if e.direction == event.direction]
        next_same = [e.emitted_at_ms for e in group[i + 1:] if e.direction == event.direction]
        p065_channel = 40 + role * 2 + lane
        # The frozen P065 scores are anonymous, not a track-ownership oracle.
        prob = sequence[step, p065_channel]
        recent_max = sequence[max(0, step - 6):step + 1, p065_channel].max()
        rows.append([
            float(role),
            float(lane),
            i / max(1, len(group) - 1),
            (event.emitted_at_ms - group[0].emitted_at_ms) / max(1.0, GAP_MS * 2),
            (group[-1].emitted_at_ms - event.emitted_at_ms) / max(1.0, GAP_MS * 2),
            min(3.0, (event.emitted_at_ms - prior_same[-1]) / GAP_MS) if prior_same else 3.0,
            min(3.0, (next_same[0] - event.emitted_at_ms) / GAP_MS) if next_same else 3.0,
            min(3.0, max(0.0, event.emitted_at_ms - event.evidence_timestamps_ms[0]) / GAP_MS),
            float(prob),
            float(recent_max),
            min(3.0, (event.evidence_timestamps_ms[0] - group[0].emitted_at_ms + LOOKBACK_MS)
                / LOOKBACK_MS),
            min(1.0, sum(e.direction == event.direction for e in group) / 6.0),
        ])
    return torch.tensor(frame_steps, dtype=torch.long), torch.tensor(rows, dtype=torch.float32)


def rows_for_worlds(worlds):
    rows = []
    for world in worlds:
        _, matched, _ = _match_events_to_truth(
            world.events, world.example.truth_events, event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS
        )
        indexes = {id(event): index for index, event in enumerate(world.events)}
        for group, (sequence, aux) in zip(world.groups, world.features, strict=True):
            steps, meta = candidate_features(world.example, sequence, group)
            targets = torch.tensor([float(indexes[id(event)] in matched) for event in group])
            rows.append((sequence, aux, steps, meta, targets))
    return rows


def collate(rows):
    frames, aux, steps, meta, labels = zip(*rows, strict=True)
    sequence_lengths = torch.tensor([len(x) for x in frames], dtype=torch.long)
    event_lengths = torch.tensor([len(x) for x in labels], dtype=torch.long)
    event_mask = torch.arange(max(event_lengths)) < event_lengths[:, None]
    return (
        pad_sequence(frames, batch_first=True), torch.stack(aux), sequence_lengths,
        pad_sequence(steps, batch_first=True), pad_sequence(meta, batch_first=True),
        pad_sequence(labels, batch_first=True), event_mask,
    )


class AnonymousEventSelector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.GRU(FEATURE_DIM, 64, batch_first=True)
        self.critic = nn.Sequential(
            nn.LayerNorm(64 * 2 + META_DIM + 3),
            nn.Linear(64 * 2 + META_DIM + 3, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, frames, aux, lengths, steps, metadata):
        packed = pack_padded_sequence(frames, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        encoded, last = self.encoder(packed)
        history, _ = pad_packed_sequence(encoded, batch_first=True,
                                        total_length=frames.shape[1])
        event_history = history.gather(
            1, steps.clamp(max=frames.shape[1] - 1)[..., None].expand(-1, -1, history.shape[-1])
        )
        global_history = last[-1, :, None, :].expand(-1, metadata.shape[1], -1)
        aux = aux[:, None, :].expand(-1, metadata.shape[1], -1)
        return self.critic(torch.cat((event_history, global_history, aux, metadata), dim=-1)).squeeze(-1)


def criterion(logits, targets, mask):
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    # False events are rare in production P065 proposals; do not let training
    # collapse to "all proposals are true". Threshold selection remains separate.
    weights = torch.where(targets > 0.5, 1.0, 2.0)
    return (loss * weights * mask).sum() / (weights * mask).sum().clamp(min=1)


def fit(train_rows, dev_rows, epochs, device):
    torch.manual_seed(2026110945)
    random.seed(2026110945)
    model = AnonymousEventSelector().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    best_loss = float("inf")
    best_state = None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_rows)))
        random.shuffle(order)
        for start in range(0, len(order), 12):
            frame, aux, lengths, steps, meta, labels, mask = collate(
                [train_rows[i] for i in order[start:start + 12]]
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(frame.to(device), aux.to(device), lengths,
                           steps.to(device), meta.to(device))
            loss = criterion(logits, labels.to(device), mask.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        total_loss, n = 0.0, 0
        with torch.inference_mode():
            for start in range(0, len(dev_rows), 12):
                frame, aux, lengths, steps, meta, labels, mask = collate(dev_rows[start:start + 12])
                logits = model(frame.to(device), aux.to(device), lengths,
                               steps.to(device), meta.to(device))
                weight = int(mask.sum())
                total_loss += float(criterion(logits, labels.to(device), mask.to(device))) * weight
                n += weight
        dev_loss = total_loss / max(1, n)
        history.append({"epoch": epoch, "dev_loss": round(dev_loss, 6)})
        print(json.dumps({"phase": "epoch", **history[-1]}), flush=True)
        if dev_loss < best_loss - 1e-8:
            best_loss = dev_loss
            best_state = {name: param.detach().cpu().clone() for name, param in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    return model.eval(), history, min(history, key=lambda item: item["dev_loss"])["epoch"]


@torch.inference_mode()
def predict(model, rows, device):
    model.eval()
    probs = []
    for start in range(0, len(rows), 12):
        frame, aux, lengths, steps, meta, _labels, _mask = collate(rows[start:start + 12])
        score = model(frame.to(device), aux.to(device), lengths,
                      steps.to(device), meta.to(device)).sigmoid().cpu()
        probs.extend(row[:len(rows[start + i][4])].clone()
                     for i, row in enumerate(score))
    return probs


def evaluate(worlds, probabilities, *, confidence: float):
    cursor = 0
    kept_events, all_events = [], []
    kept_by_world = []
    for world in worlds:
        kept = []
        for group in world.groups:
            predicted = probabilities[cursor]
            cursor += 1
            if len(predicted) != len(group):
                raise ValueError("event score count must match group")
            kept.extend(event for event, score in zip(group, predicted)
                        if float(score) >= confidence)
        kept_by_world.append(tuple(kept))
        kept_events.extend(kept)
        all_events.extend(world.events)
    if cursor != len(probabilities):
        raise ValueError("unexpected group predictions")
    truth = [event for world in worlds for event in world.example.truth_events]
    family = {world.example.world_id: world.example.family for world in worlds}
    observable = frozenset(key for world in worlds for key in world.example.observable_event_keys)

    def measures(events):
        result = _score_settled_events(
            events, truth_events=truth, observable_event_keys=observable,
            family_by_stream=family,
        )
        return {"tp": result["confusion"]["tp"],
                "fp": result["confusion"]["fp"],
                "fn": result["confusion"]["fn"],
                "duplicates": result["duplicates"],
                "wrong_direction": result["wrong_direction"],
                "precision": result["precision"], "recall": result["recall"]}

    lost_keys = []
    for world, kept in zip(worlds, kept_by_world):
        _, _, baseline_matched = _match_events_to_truth(
            world.events, world.example.truth_events, event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS
        )
        _, _, candidate_matched = _match_events_to_truth(
            kept, world.example.truth_events, event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS
        )
        lost_keys.extend((world.example.world_id, i) for i in baseline_matched - candidate_matched)
    return {"baseline": measures(all_events), "candidate": measures(kept_events),
            "removed": len(all_events) - len(kept_events), "previously_matched_truths_lost": len(lost_keys),
            "lost_preview": lost_keys[:12]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=16)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("use development laptop CUDA, not Jetson")
    device = torch.device("cuda")
    splits = populations(args.smoke)
    teacher, metadata, sha = load_scene_crossing_checkpoint(MODEL_PATH)
    teacher = teacher.to(device).eval()
    train_worlds = prepare_worlds(load_population(splits[0], args.workers), teacher, metadata, device)
    dev_worlds = prepare_worlds(load_population(splits[1], args.workers), teacher, metadata, device)
    train_rows, dev_rows = rows_for_worlds(train_worlds), rows_for_worlds(dev_worlds)
    if not train_rows or not dev_rows:
        raise RuntimeError("P065 emitted no training/development events")
    print(json.dumps({"phase": "population", "train_worlds": len(train_worlds),
                      "dev_worlds": len(dev_worlds), "train_groups": len(train_rows),
                      "dev_groups": len(dev_rows),
                      "train_false_proposals": sum(int((row[4] == 0).sum()) for row in train_rows),
                      "dev_false_proposals": sum(int((row[4] == 0).sum()) for row in dev_rows)}), flush=True)
    model, history, epoch = fit(train_rows, dev_rows, args.epochs, device)
    dev_probs = predict(model, dev_rows, device)
    results = []
    for confidence in (0.01, 0.03, 0.05, 0.10, 0.20, 0.30):
        report = evaluate(dev_worlds, dev_probs, confidence=confidence)
        results.append((confidence, report))
        print(json.dumps({"phase": "dev_gate", "confidence": confidence, **report}), flush=True)
    eligible = [(confidence, report) for confidence, report in results
                if report["previously_matched_truths_lost"] == 0
                and report["candidate"]["tp"] >= report["baseline"]["tp"]]
    selection = min(eligible, key=lambda row: (row[1]["candidate"]["fp"], row[0])) if eligible else None
    confidence = selection[0] if selection is not None else 0.0
    if selection is None or selection[1]["candidate"]["fp"] >= selection[1]["baseline"]["fp"]:
        result = {"kind": "passage_anonymous_event_selector_v1_result",
                  "phase": "development_safety_rejection",
                  "decision": "rejected_before_holdout",
                  "source_model_sha256": sha,
                  "splits": [asdict(row) for row in splits],
                  "worlds": {"train": len(train_worlds), "dev": len(dev_worlds)},
                  "selected_epoch": epoch, "dev_trials": [{"confidence": c, **r} for c, r in results],
                  "holdout": "unopened", "production_action": "none_P065_retained"}
        OUT.mkdir(parents=True, exist_ok=True)
        destination = OUT / ("smoke.json" if args.smoke else "result.json")
        destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"phase": "result", "decision": result["decision"],
                          "result": str(destination)}), flush=True)
        return
    print(json.dumps({"phase": "frozen_selection", "epoch": epoch,
                      "confidence": confidence}), flush=True)
    holdout_worlds = prepare_worlds(load_population(splits[2], args.workers), teacher, metadata, device)
    holdout_rows = rows_for_worlds(holdout_worlds)
    holdout = evaluate(holdout_worlds, predict(model, holdout_rows, device), confidence=confidence)
    accepted = (holdout["previously_matched_truths_lost"] == 0
                and holdout["candidate"]["tp"] >= holdout["baseline"]["tp"]
                and holdout["candidate"]["fp"] < holdout["baseline"]["fp"])
    result = {"kind": "passage_anonymous_event_selector_v1_result",
              "decision": "promising_synthetic_only" if accepted else "rejected_at_independent_synthetic_holdout",
              "source_model_sha256": sha,
              "splits": [asdict(row) for row in splits],
              "worlds": {"train": len(train_worlds), "dev": len(dev_worlds), "holdout": len(holdout_worlds)},
              "selected_epoch": epoch, "selected_confidence": confidence,
              "history": history, "dev_trials": [{"confidence": c, **r} for c, r in results],
              "holdout": holdout, "real_evidence_used": False,
              "production_action": "none_P065_retained"}
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / ("smoke.json" if args.smoke else "result.json")
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if accepted and not args.smoke:
        torch.save({"state": model.cpu().state_dict(), "confidence": confidence,
                    "source_model_sha256": sha}, OUT / "candidate.pt")
    print(json.dumps({"phase": "result", "decision": result["decision"],
                      "holdout": holdout, "result": str(destination)}), flush=True)


if __name__ == "__main__":
    main()
