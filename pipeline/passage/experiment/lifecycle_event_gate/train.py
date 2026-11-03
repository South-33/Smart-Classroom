from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random

import torch
from torch import nn

from pipeline.passage.scene_crossing import (
    EVENT_SUPPORT_MAX_DELAY_MS,
    load_scene_crossing_checkpoint,
)
from pipeline.passage.training.scene_crossing import (
    _evaluate_logits,
    _logits_for_examples,
    build_examples,
)
from pipeline.passage.training.source_binding import source_bindings


ROOT = Path(r"D:\Project\SmartCampus2")
BASE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
OUT = ROOT / "pipeline/passage/output/tmp"
PAIR_WINDOW_MS = float(EVENT_SUPPORT_MAX_DELAY_MS)
RESCUE_SCORE = 0.55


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


@dataclass(frozen=True)
class EventCandidate:
    world_id: str
    family: str
    tick: int
    timestamp_ms: float
    features: torch.Tensor
    label: float | None


def candidates_for_example(
    example,
    logits: torch.Tensor,
    *,
    exit_primary_threshold: float,
    exit_overflow_threshold: float,
    include_labels: bool,
) -> list[EventCandidate]:
    scores = torch.sigmoid(logits[..., 1, :]).detach().cpu()
    recent_scores: deque[tuple[float, float, float]] = deque()
    recent_losses: deque[tuple[float, object]] = deque()
    exit_truth = [truth for truth in example.truth_events if truth.direction == "exit"]
    claimed_truth: set[int] = set()
    rows: list[EventCandidate] = []
    for tick, timestamp_value in enumerate(example.timestamps_ms.tolist()):
        timestamp_ms = float(timestamp_value)
        while recent_scores and timestamp_ms - recent_scores[0][0] > PAIR_WINDOW_MS:
            recent_scores.popleft()
        recent_scores.append(
            (timestamp_ms, float(scores[tick, 0]), float(scores[tick, 1]))
        )
        edges = example.endpoint_edges[tick] if example.endpoint_edges else ()
        for edge in edges:
            if edge.camera_role == "inside" and edge.kind == "loss":
                recent_losses.append((timestamp_ms, edge))
        while recent_losses and timestamp_ms - recent_losses[0][0] > PAIR_WINDOW_MS:
            recent_losses.popleft()
        births = [
            edge for edge in edges
            if edge.camera_role == "outside" and edge.kind == "birth"
        ]
        if not births or not recent_losses:
            continue
        # Do not perturb crossings for which P065 already formed threshold-level
        # exit evidence. This classifier exists only to rescue subthreshold cases.
        if any(
            primary >= exit_primary_threshold or overflow >= exit_overflow_threshold
            for _score_ms, primary, overflow in recent_scores
        ):
            continue
        source_ms, source_edge = recent_losses[-1]
        birth_vectors = torch.tensor(
            [snapshot_features(edge.snapshot) for edge in births], dtype=torch.float32
        )
        destination = birth_vectors.mean(dim=0)
        current_primary = float(scores[tick, 0])
        current_overflow = float(scores[tick, 1])
        recent_primary = max(value[1] for value in recent_scores)
        recent_overflow = max(value[2] for value in recent_scores)
        features = torch.tensor(
            (
                *snapshot_features(source_edge.snapshot),
                *destination.tolist(),
                (timestamp_ms - source_ms) / PAIR_WINDOW_MS,
                current_primary,
                current_overflow,
                recent_primary,
                recent_overflow,
                *example.camera_meta[tick].flatten().tolist(),
            ),
            dtype=torch.float32,
        )
        label: float | None = None
        if include_labels:
            eligible = [
                (index, truth)
                for index, truth in enumerate(exit_truth)
                if index not in claimed_truth
                and 0.0 <= timestamp_ms - float(truth.timestamp_ms) <= PAIR_WINDOW_MS
            ]
            if eligible:
                truth_index, _truth = min(
                    eligible,
                    key=lambda item: timestamp_ms - float(item[1].timestamp_ms),
                )
                claimed_truth.add(truth_index)
                label = 1.0
            else:
                label = 0.0
        rows.append(
            EventCandidate(
                world_id=example.world_id,
                family=example.family,
                tick=tick,
                timestamp_ms=timestamp_ms,
                features=features,
                label=label,
            )
        )
    return rows


def build(split: str, seed: int, *, workers: int, full: bool):
    if full and split == "train":
        params = dict(
            scale=0.03,
            multi_crossing=64,
            continuous_stream=64,
            local_multiplicity=96,
            handoff_robustness=32,
            dense_crowd=128,
            tangential_edge_transfer=128,
        )
    elif full:
        params = dict(
            scale=0.015,
            multi_crossing=24,
            continuous_stream=24,
            local_multiplicity=48,
            handoff_robustness=16,
            dense_crowd=64,
            tangential_edge_transfer=64,
        )
    else:
        params = dict(
            scale=0.008,
            multi_crossing=12,
            continuous_stream=12,
            local_multiplicity=16,
            handoff_robustness=6,
            dense_crowd=24,
            tangential_edge_transfer=24,
        )
    return build_examples(
        split=f"lifecycle-event-gate-{split}-{'full' if full else 'smoke'}",
        seed=seed,
        dataset_workers=workers,
        source_fps_values=(15.0, 20.0, 30.0),
        **params,
    )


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
    model: nn.Module,
    examples,
    logits_rows,
    *,
    classifier_threshold: float,
    exit_primary_threshold: float,
    exit_overflow_threshold: float,
) -> tuple[list[list[list[list[float]]]], int]:
    output = []
    rescued = 0
    model.eval()
    with torch.inference_mode():
        for example, logits in zip(examples, logits_rows, strict=True):
            probabilities = torch.sigmoid(logits.detach().cpu()).tolist()
            candidates = candidates_for_example(
                example,
                logits,
                exit_primary_threshold=exit_primary_threshold,
                exit_overflow_threshold=exit_overflow_threshold,
                include_labels=False,
            )
            for candidate in candidates:
                probability = float(torch.sigmoid(model(candidate.features)).item())
                if probability < classifier_threshold:
                    continue
                tick = candidate.tick
                probabilities[tick][1][0] = max(
                    float(probabilities[tick][1][0]), RESCUE_SCORE
                )
                rescued += 1
            output.append(probabilities)
    return output, rescued


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-workers", type=int, default=1)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    random.seed(2026110341)
    torch.manual_seed(2026110341)
    before = source_bindings(scored_runtime_only=True)
    train_seed = 2026110342 if args.full else 2026110332
    dev_seed = 2026110343 if args.full else 2026110333
    train_examples = build("train", train_seed, workers=args.dataset_workers, full=args.full)
    dev_examples = build("dev", dev_seed, workers=args.dataset_workers, full=args.full)
    base_model, metadata, base_sha = load_scene_crossing_checkpoint(BASE)
    thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
    peak_prominence = float(metadata["architecture"]["peak_prominence"])
    exit_primary_threshold = thresholds[0][1]
    exit_overflow_threshold = thresholds[1][1]
    train_logits = _logits_for_examples(base_model, train_examples, device=torch.device("cpu"))
    dev_logits = _logits_for_examples(base_model, dev_examples, device=torch.device("cpu"))
    train_candidates = [
        candidate
        for example, logits in zip(train_examples, train_logits, strict=True)
        for candidate in candidates_for_example(
            example,
            logits,
            exit_primary_threshold=exit_primary_threshold,
            exit_overflow_threshold=exit_overflow_threshold,
            include_labels=True,
        )
    ]
    dev_candidates = [
        candidate
        for example, logits in zip(dev_examples, dev_logits, strict=True)
        for candidate in candidates_for_example(
            example,
            logits,
            exit_primary_threshold=exit_primary_threshold,
            exit_overflow_threshold=exit_overflow_threshold,
            include_labels=True,
        )
    ]
    if not train_candidates or not dev_candidates:
        raise RuntimeError("event-gated lifecycle dataset is empty")
    x_train = torch.stack([row.features for row in train_candidates])
    y_train = torch.tensor([float(row.label) for row in train_candidates], dtype=torch.float32)
    x_dev = torch.stack([row.features for row in dev_candidates])
    y_dev = torch.tensor([float(row.label) for row in dev_candidates], dtype=torch.float32)
    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0).clamp(min=1e-4)
    x_train = (x_train - mean) / std
    x_dev = (x_dev - mean) / std
    # Wrap normalization with the classifier so inference uses the frozen train statistics.
    classifier = nn.Sequential(
        nn.BatchNorm1d(x_train.shape[1], affine=False, track_running_stats=False),
        nn.Linear(x_train.shape[1], 1),
    )
    # BatchNorm above would use batch statistics and is therefore unsuitable for
    # one-event inference. Replace it with fixed normalization in a tiny module.
    class FixedLinear(nn.Module):
        def __init__(self, feature_mean, feature_std):
            super().__init__()
            self.register_buffer("mean", feature_mean.clone())
            self.register_buffer("std", feature_std.clone())
            self.linear = nn.Linear(feature_mean.numel(), 1)

        def forward(self, value):
            return self.linear((value - self.mean) / self.std).squeeze(-1)

    classifier = FixedLinear(mean, std)
    positives = float(y_train.sum().item())
    negatives = float(len(y_train) - positives)
    pos_weight = torch.tensor(negatives / max(1.0, positives), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=0.02, weight_decay=1e-3)
    best_state = None
    best_epoch = 0
    best_dev_loss = float("inf")
    curve = []
    for epoch in range(201):
        if epoch:
            classifier.train()
            logits = classifier(torch.stack([row.features for row in train_candidates]))
            loss = loss_fn(logits, y_train)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        classifier.eval()
        with torch.inference_mode():
            dev_loss = float(
                loss_fn(
                    classifier(torch.stack([row.features for row in dev_candidates])),
                    y_dev,
                ).item()
            )
        if epoch % 20 == 0 or epoch == 200:
            curve.append({"epoch": epoch, "dev_loss": dev_loss})
        if dev_loss < best_dev_loss - 1e-9:
            best_dev_loss = dev_loss
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in classifier.state_dict().items()
            }
    assert best_state is not None
    classifier.load_state_dict(best_state)
    baseline = compact(
        _evaluate_logits(
            dev_examples,
            dev_logits,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
        )
    )
    settings = []
    for classifier_threshold in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95):
        rows, rescue_count = probability_rows(
            classifier,
            dev_examples,
            dev_logits,
            classifier_threshold=classifier_threshold,
            exit_primary_threshold=exit_primary_threshold,
            exit_overflow_threshold=exit_overflow_threshold,
        )
        metrics = compact(
            _evaluate_logits(
                dev_examples,
                dev_logits,
                thresholds=thresholds,
                peak_prominence=peak_prominence,
                probability_rows=rows,
            )
        )
        settings.append(
            {
                "classifier_threshold": classifier_threshold,
                "rescue_count": rescue_count,
                "metrics": metrics,
            }
        )
    selected = min(
        settings,
        key=lambda row: (
            row["metrics"]["fp"] + row["metrics"]["fn"],
            row["metrics"]["duplicates"],
            row["metrics"]["wrong_direction"],
            -row["metrics"]["f1"],
            -row["classifier_threshold"],
        ),
    )
    if source_bindings(scored_runtime_only=True) != before:
        raise RuntimeError("Passage runtime sources changed during event-gate training")
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "full" if args.full else "smoke"
    checkpoint = OUT / f"lifecycle-event-gate-{tag}.pt"
    report = OUT / f"lifecycle-event-gate-{tag}.json"
    torch.save(
        {
            "schema_version": 1,
            "kind": "passage_lifecycle_event_gate_experiment",
            "base_sha256": base_sha,
            "state_dict": classifier.state_dict(),
            "feature_dim": int(train_candidates[0].features.numel()),
            "pair_window_ms": PAIR_WINDOW_MS,
            "rescue_score": RESCUE_SCORE,
            "selected_classifier_threshold": selected["classifier_threshold"],
            "training": {
                "data_policy": "synthetic_only",
                "train_seed": train_seed,
                "dev_seed": dev_seed,
                "model_seed": 2026110341,
                "selected_epoch": best_epoch,
            },
        },
        checkpoint,
    )
    report.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "synthetic_only": True,
                "full": bool(args.full),
                "base_sha256": base_sha,
                "train_worlds": len(train_examples),
                "dev_worlds": len(dev_examples),
                "train_candidates": len(train_candidates),
                "train_positive": int(y_train.sum().item()),
                "dev_candidates": len(dev_candidates),
                "dev_positive": int(y_dev.sum().item()),
                "feature_dim": int(train_candidates[0].features.numel()),
                "best_epoch": best_epoch,
                "best_dev_classifier_loss": best_dev_loss,
                "curve": curve,
                "baseline": baseline,
                "settings": settings,
                "selected": selected,
                "checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
                "checkpoint_sha256": sha256(checkpoint),
                "runtime_sources": before,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "report": str(report),
                "baseline": baseline,
                "selected": selected,
                "best_epoch": best_epoch,
                "dev_candidates": len(dev_candidates),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
