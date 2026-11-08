"""Synthetic-only trial: veto excess P065 events with anonymous scene cardinality.

The student never sees physical actor IDs, track IDs or reviewed real footage.
It predicts how many entry/exit crossings are visible in a causal rolling window,
including zero, rather than assigning P065 corroborating tracks to people.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from pipeline.passage.scene_crossing import (
    BASE_PERSON_DIM,
    DIRECTIONS,
    load_scene_crossing_checkpoint,
)
from pipeline.passage.training.scene_crossing import (
    SceneCrossingExample,
    _batched_logits_for_examples,
    _events_for_logits,
    build_examples,
)
from pipeline.passage.training.train import _score_settled_events


WINDOW_MS = 2750.0
TRUTH_LAG_MS = 250.0
GRID = 4
CLASSES = 4  # 0, 1, 2, or >=3 physical crossings per direction
MODEL_PATH = Path("pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt")
OUT = Path("pipeline/passage/experiment/anonymous_scene_cardinality/output")


@dataclass(frozen=True)
class Split:
    name: str
    seed: int
    scale: float
    multi_crossing: int
    continuous_stream: int
    local_multiplicity: int
    dense_crowd: int


def _splits(smoke: bool) -> tuple[Split, Split, Split]:
    if smoke:
        return (
            Split("train", 2026110902, .001, 6, 5, 5, 16),
            Split("dev", 2026110903, .001, 5, 4, 4, 12),
            Split("holdout", 2026110904, .001, 5, 4, 4, 12),
        )
    return (
        Split("train", 2026110912, .004, 50, 32, 32, 96),
        Split("dev", 2026110913, .002, 16, 16, 16, 40),
        Split("holdout", 2026110914, .002, 16, 16, 16, 40),
    )


def scene_features(example: SceneCrossingExample, p065_logits: torch.Tensor) -> torch.Tensor:
    """Track-ID-free image-space envelope plus existing frozen P065 evidence."""
    people = example.people
    active = example.people_mask & (people[..., BASE_PERSON_DIM] >= -0.5)
    cx, cy, bw, bh = (people[..., i] for i in range(4))
    left, right = cx - bw / 2, cx + bw / 2
    top, bottom = cy - bh / 2, cy + bh / 2
    cell_min = torch.arange(GRID, dtype=people.dtype) / GRID
    cell_max = cell_min + 1.0 / GRID
    overlap_x = (
        torch.minimum(right[..., None], cell_max)
        - torch.maximum(left[..., None], cell_min)
    ).clamp(min=0)
    overlap_y = (
        torch.minimum(bottom[..., None], cell_max)
        - torch.maximum(top[..., None], cell_min)
    ).clamp(min=0)
    envelope = (overlap_x[..., :, None] * overlap_y[..., None, :] * GRID * GRID)
    envelope = envelope.clamp(0, 1).masked_fill(~active[..., None, None], 0).amax(dim=2)
    return torch.cat((
        envelope.flatten(start_dim=1),
        example.camera_meta.flatten(start_dim=1),
        p065_logits.sigmoid().flatten(start_dim=1),
    ), dim=-1)


def scene_counts(example: SceneCrossingExample) -> torch.Tensor:
    """Use physical truth only to train, never to construct model inputs."""
    timestamps = example.timestamps_ms
    labels = torch.zeros((len(timestamps), len(DIRECTIONS)), dtype=torch.long)
    for direction_index, direction in enumerate(DIRECTIONS):
        times = torch.tensor(
            [event.timestamp_ms for event in example.truth_events if event.direction == direction],
            dtype=timestamps.dtype,
        )
        if len(times):
            in_window = (
                (times[None, :] <= timestamps[:, None] - TRUTH_LAG_MS)
                & (times[None, :] > timestamps[:, None] - WINDOW_MS)
            )
            labels[:, direction_index] = in_window.sum(dim=-1).clamp(max=CLASSES - 1)
    return labels


class AnonymousSceneCount(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.recurrent = nn.GRU(2 * GRID * GRID + 8 + 4, 64, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, len(DIRECTIONS) * CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.recurrent(x)
        return self.head(encoded).reshape(*encoded.shape[:2], len(DIRECTIONS), CLASSES)


def _load_split(split: Split, workers: int):
    examples = build_examples(
        split=f"anonymous-scene-cardinality-v1-{split.name}",
        seed=split.seed,
        scale=split.scale,
        multi_crossing=split.multi_crossing,
        continuous_stream=split.continuous_stream,
        local_multiplicity=split.local_multiplicity,
        dense_crowd=split.dense_crowd,
        handoff_robustness=0,
        dataset_workers=workers,
    )
    return examples


def _teacher_rows(model, examples, device):
    logits = _batched_logits_for_examples(model, examples, batch_size=24, device=device)
    tensors = [scene_features(example, row) for example, row in zip(examples, logits, strict=True)]
    labels = [scene_counts(example) for example in examples]
    return logits, tensors, labels


def _batch(rows):
    length = max(len(item[0]) for item in rows)
    x = torch.zeros((len(rows), length, rows[0][0].shape[-1]))
    y = torch.zeros((len(rows), length, len(DIRECTIONS)), dtype=torch.long)
    mask = torch.zeros((len(rows), length), dtype=torch.bool)
    for index, (features, labels) in enumerate(rows):
        n = len(features)
        x[index, :n] = features
        y[index, :n] = labels
        mask[index, :n] = True
    return x, y, mask


def _loss(logits, labels, mask):
    positive = (labels > 0).any(dim=-1)
    multiple = (labels > 1).any(dim=-1)
    weights = (1.0 + positive.float() + multiple.float()) * mask
    loss = F.cross_entropy(logits.flatten(0, 2), labels.flatten(), reduction="none")
    return (loss.reshape(*labels.shape).mean(dim=-1) * weights).sum() / weights.sum().clamp(min=1)


@torch.inference_mode()
def _predict(model, features, device):
    model.eval()
    return [model(row[None].to(device))[0].softmax(dim=-1).cpu() for row in features]


def _train_model(train_rows, dev_rows, *, epochs: int, device: torch.device):
    torch.manual_seed(2026110905)
    random.seed(2026110905)
    model = AnonymousSceneCount().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    best_loss = float("inf")
    best_state = None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_rows)))
        random.shuffle(order)
        for start in range(0, len(order), 16):
            x, y, mask = _batch([train_rows[i] for i in order[start:start + 16]])
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(model(x.to(device)), y.to(device), mask.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            total = 0.0
            steps = 0
            for start in range(0, len(dev_rows), 16):
                x, y, mask = _batch(dev_rows[start:start + 16])
                score = _loss(model(x.to(device)), y.to(device), mask.to(device))
                total += float(score) * int(mask.sum())
                steps += int(mask.sum())
            dev_loss = total / max(1, steps)
        history.append({"epoch": epoch, "dev_weighted_count_loss": round(dev_loss, 6)})
        print(json.dumps({"phase": "epoch", **history[-1]}), flush=True)
        if dev_loss < best_loss - 1e-8:
            best_loss = dev_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    return model.eval(), history, min(history, key=lambda r: r["dev_weighted_count_loss"])["epoch"]


def veto_events(events, example, probabilities, *, confidence):
    """Causal, conservative event-count veto. Never invents an event or owner."""
    times = example.timestamps_ms.tolist()
    retained = []
    removed = []
    for event in sorted(events, key=lambda row: (row.emitted_at_ms, row.direction)):
        # A count window cannot represent evidence that is older than its span.
        # Abstain when the event would require reading after the last model step.
        if event.emitted_at_ms > times[-1] + 1e-6:
            retained.append(event)
            continue
        at = int(torch.searchsorted(example.timestamps_ms, torch.tensor(event.emitted_at_ms)).item())
        at = min(at, len(times) - 1)
        if times[at] > event.emitted_at_ms + 1e-6 and at > 0:
            at -= 1
        role = DIRECTIONS.index(event.direction)
        recent = sum(
            1 for prior in retained
            if prior.direction == event.direction
            and 0.0 <= event.emitted_at_ms - prior.emitted_at_ms < WINDOW_MS
        )
        needed = recent + 1
        # If confidence is weak or the cardinality class saturates, preserve P065.
        if needed < CLASSES and float(probabilities[at, role, :needed].sum()) >= confidence:
            removed.append(event)
        else:
            retained.append(event)
    return tuple(retained), tuple(removed)


def _score(examples, events_by_world):
    return _score_settled_events(
        [event for world in events_by_world for event in world],
        truth_events=[truth for example in examples for truth in example.truth_events],
        observable_event_keys=frozenset(key for example in examples for key in example.observable_event_keys),
        family_by_stream={example.world_id: example.family for example in examples},
    )


def _summary(report):
    return {
        "true_events": report["confusion"]["tp"],
        "false_events": report["confusion"]["fp"],
        "false_negatives": report["confusion"]["fn"],
        "truth_events": report["truth_events"],
        **{key: report[key] for key in ("duplicates", "wrong_direction", "precision", "recall")},
    }


def _gate(examples, logits_rows, probabilities, *, thresholds, prominence, confidence):
    baseline_events = [
        _events_for_logits(example, row, thresholds=thresholds, peak_prominence=prominence)
        for example, row in zip(examples, logits_rows, strict=True)
    ]
    vetoed = [
        veto_events(events, example, probs, confidence=confidence)
        for example, events, probs in zip(examples, baseline_events, probabilities, strict=True)
    ]
    baseline = _summary(_score(examples, baseline_events))
    candidate = _summary(_score(examples, [kept for kept, _ in vetoed]))
    return {
        "baseline": baseline,
        "candidate": candidate,
        "removed": sum(len(removed) for _kept, removed in vetoed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1 or args.epochs < 1:
        parser.error("workers and epochs must be positive")
    if not torch.cuda.is_available():
        parser.error("this trial is intended for laptop CUDA, not Jetson or CPU")
    device = torch.device("cuda")
    splits = _splits(args.smoke)
    teacher, meta, teacher_hash = load_scene_crossing_checkpoint(MODEL_PATH)
    teacher = teacher.to(device).eval()
    thresholds = tuple(tuple(float(v) for v in row) for row in meta["thresholds"])
    prominence = float(meta["architecture"]["peak_prominence"])
    train_examples = _load_split(splits[0], args.workers)
    dev_examples = _load_split(splits[1], args.workers)
    train_logits, train_features, train_targets = _teacher_rows(teacher, train_examples, device)
    dev_logits, dev_features, dev_targets = _teacher_rows(teacher, dev_examples, device)
    model, history, selected_epoch = _train_model(
        list(zip(train_features, train_targets)), list(zip(dev_features, dev_targets)),
        epochs=args.epochs, device=device,
    )
    dev_probs = _predict(model, dev_features, device)
    # Calibrate only on synthetic dev; use the chosen threshold once on untouched holdout.
    dev_trials = []
    for confidence in (0.80, 0.90, 0.95, 0.98):
        result = _gate(dev_examples, dev_logits, dev_probs,
                       thresholds=thresholds, prominence=prominence, confidence=confidence)
        dev_trials.append((confidence, result))
        print(json.dumps({"phase": "dev_gate", "confidence": confidence, **result}), flush=True)
    # Safety first: reject any dev option losing a true crossing. Otherwise prefer FP reductions.
    safe = [
        (confidence, result) for confidence, result in dev_trials
        if result["candidate"]["true_events"] >= result["baseline"]["true_events"]
    ]
    selected = min(safe, key=lambda row: (row[1]["candidate"]["false_events"], -row[0])) if safe else None
    confidence = selected[0] if selected is not None else 1.0  # no-event abstention
    print(json.dumps({"phase": "frozen_selection", "epoch": selected_epoch, "confidence": confidence}), flush=True)
    # The holdout is built and opened only after the model and gate are frozen.
    holdout_examples = _load_split(splits[2], args.workers)
    holdout_logits, holdout_features, _holdout_targets = _teacher_rows(teacher, holdout_examples, device)
    holdout = _gate(holdout_examples, holdout_logits, _predict(model, holdout_features, device),
                    thresholds=thresholds, prominence=prominence, confidence=confidence)
    accepted = (
        holdout["candidate"]["true_events"] >= holdout["baseline"]["true_events"]
        and holdout["candidate"]["false_events"] < holdout["baseline"]["false_events"]
        and holdout["candidate"]["duplicates"] <= holdout["baseline"]["duplicates"]
    )
    result = {
        "kind": "passage_anonymous_scene_cardinality_v1_result",
        "data_origin": "synthetic_only",
        "p065_sha256": teacher_hash,
        "splits": [asdict(split) for split in splits],
        "worlds": {"train": len(train_examples), "dev": len(dev_examples), "holdout": len(holdout_examples)},
        "selected_epoch": selected_epoch,
        "selected_confidence": confidence,
        "history": history,
        "dev": dict(dev_trials=[{"confidence": c, **r} for c, r in dev_trials]),
        "holdout": holdout,
        "decision": "promising_synthetic_only" if accepted else "reject_before_real_evaluation",
        "production_action": "none_P065_retained",
        "real_evidence_used_for_selection": False,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    name = "smoke.json" if args.smoke else "result.json"
    (OUT / name).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if accepted and not args.smoke:
        torch.save({"model": model.cpu().state_dict(), "p065_sha256": teacher_hash,
                    "selected_confidence": confidence}, OUT / "candidate.pt")
    print(json.dumps({"phase": "result", "result": str(OUT / name),
                      "decision": result["decision"], "holdout": holdout}), flush=True)


if __name__ == "__main__":
    main()
