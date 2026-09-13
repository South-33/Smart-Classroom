"""Frozen component screen for full-sequence PersonViT relation learning."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from pipeline.validation.experiments.passage_research.archive.rejected_learning.personvit_sequence_relation import (
    MarketSequenceCache,
    PersonViTSequenceRelationScorer,
    load_market_sequence_cache,
    oriented_negative_pairs,
    unordered_identity_pairs,
)


ROOT = Path(__file__).resolve().parents[4]
PLAN = ROOT / "pipeline/validation/experiments/passage_research/frozen/tracklet_pair_sequence_relation_component_v1_plan.json"
PLAN_SHA256 = "5b656b9f0d6eddda29c2808c75f919ed648def016c0f398f217d8a3a3caed381"
OUTPUT_DIR = ROOT / "output/experiments/passage_research/tracklet_pair_sequence_relation_component_v1"
CHECKPOINT = OUTPUT_DIR / "model.pt"
REPORT = OUTPUT_DIR / "report.json"

EPOCHS = 20
BATCH_SIZE = 512
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP_NORM = 2.0
RANDOM_SEED = 9247


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_plan() -> dict[str, Any]:
    actual = _sha256(PLAN)
    if actual != PLAN_SHA256:
        raise RuntimeError(f"frozen sequence relation plan changed: {actual} != {PLAN_SHA256}")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    frozen = dict(plan["training"])
    expected = {
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "random_seed": RANDOM_SEED,
    }
    for key, value in expected.items():
        if frozen.get(key) != value:
            raise RuntimeError(f"probe constant {key}={value!r} violates frozen plan {frozen.get(key)!r}")
    return plan


def _load_cache_from_plan(plan: Mapping[str, Any], key: str) -> tuple[MarketSequenceCache, dict[str, Any]]:
    entry = dict(plan["data"][key])
    path = ROOT / entry["path"]
    actual = _sha256(path)
    if actual != entry["sha256"]:
        raise RuntimeError(f"{key} cache changed: {actual} != {entry['sha256']}")
    return load_market_sequence_cache(path), {**entry, "key": key}


def _seed_everything() -> None:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)


def _training_rows(identity_count: int) -> torch.Tensor:
    rows: list[tuple[int, int, int, int, int]] = [
        (index, 0, index, 1, 1) for index in range(identity_count)
    ]
    rows.extend((*row, 0) for row in oriented_negative_pairs(identity_count))
    return torch.tensor(rows, dtype=torch.long)


def _batch_logits(
    model: PersonViTSequenceRelationScorer,
    embeddings: torch.Tensor,
    rows: torch.Tensor,
) -> torch.Tensor:
    left = embeddings[rows[:, 0], rows[:, 1]]
    right = embeddings[rows[:, 2], rows[:, 3]]
    left_lengths = torch.full(
        (len(rows),), left.shape[1], dtype=torch.long, device=left.device
    )
    right_lengths = torch.full(
        (len(rows),), right.shape[1], dtype=torch.long, device=right.device
    )
    return model(left, left_lengths, right, right_lengths)


def _train(
    cache: MarketSequenceCache,
    *,
    device: torch.device,
) -> tuple[PersonViTSequenceRelationScorer, dict[str, Any]]:
    _seed_everything()
    model = PersonViTSequenceRelationScorer().to(device)
    embeddings = cache.embeddings.to(device)
    rows = _training_rows(cache.identity_count)
    positive_count = cache.identity_count
    negative_count = len(rows) - positive_count
    class_weights = torch.tensor(
        [1.0, negative_count / positive_count], dtype=torch.float32, device=device
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    history: list[dict[str, float]] = []

    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(rows), generator=generator)
        total_loss = 0.0
        total_correct = 0
        total = 0
        for start in range(0, len(order), BATCH_SIZE):
            batch_rows = rows[order[start : start + BATCH_SIZE]].to(device)
            labels = batch_rows[:, 4]
            logits = _batch_logits(model, embeddings, batch_rows)
            loss = F.cross_entropy(logits, labels, weight=class_weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch_rows)
            total_correct += int((logits.argmax(dim=-1) == labels).sum())
            total += len(batch_rows)
        row = {
            "epoch": float(epoch + 1),
            "loss": total_loss / total,
            "accuracy": total_correct / total,
        }
        history.append(row)
        if epoch in {0, EPOCHS - 1} or (epoch + 1) % 5 == 0:
            print(
                f"epoch {epoch + 1:02d}/{EPOCHS} loss={row['loss']:.4f} accuracy={row['accuracy']:.4f}",
                flush=True,
            )

    model.eval()
    return model, {
        "positive_examples": positive_count,
        "oriented_negative_examples": negative_count,
        "unordered_negative_identity_pairs": negative_count // 2,
        "class_weights": [float(value) for value in class_weights.detach().cpu()],
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "history": history,
    }


def _top_k_gallery_score(first: np.ndarray, second: np.ndarray, *, top_k: int = 5) -> float:
    scores = np.sort((first @ second.T).reshape(-1))[::-1]
    return float(np.mean(scores[: min(top_k, len(scores))]))


def _cosine_reference(cache: MarketSequenceCache) -> dict[str, Any]:
    values = cache.embeddings.numpy()
    positive = [
        _top_k_gallery_score(values[index, 0], values[index, 1])
        for index in range(cache.identity_count)
    ]
    false_pairs = 0
    max_negative = -1.0
    for first, second in unordered_identity_pairs(cache.identity_count):
        score = max(
            _top_k_gallery_score(values[first, 0], values[second, 1]),
            _top_k_gallery_score(values[second, 0], values[first, 1]),
        )
        max_negative = max(max_negative, score)
        false_pairs += int(score >= 0.5)
    return {
        "same_person_accepted": sum(score >= 0.5 for score in positive),
        "same_person_total": len(positive),
        "same_person_recall": sum(score >= 0.5 for score in positive) / len(positive),
        "different_person_false_pairs": false_pairs,
        "different_person_total_pairs": cache.identity_count * (cache.identity_count - 1) // 2,
        "maximum_different_person_score": max_negative,
    }


@torch.no_grad()
def _evaluate(
    model: PersonViTSequenceRelationScorer,
    cache: MarketSequenceCache,
    *,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    embeddings = cache.embeddings.to(device)
    positive_rows = torch.tensor(
        [(index, 0, index, 1, 1) for index in range(cache.identity_count)],
        dtype=torch.long,
    )
    positive_margins: list[float] = []
    for start in range(0, len(positive_rows), BATCH_SIZE):
        rows = positive_rows[start : start + BATCH_SIZE].to(device)
        logits = _batch_logits(model, embeddings, rows)
        positive_margins.extend((logits[:, 1] - logits[:, 0]).cpu().tolist())

    unordered_rows = list(unordered_identity_pairs(cache.identity_count))
    oriented_rows: list[tuple[int, int, int, int, int]] = []
    for pair_index, (first, second) in enumerate(unordered_rows):
        oriented_rows.append((first, 0, second, 1, pair_index))
        oriented_rows.append((second, 0, first, 1, pair_index))
    oriented_tensor = torch.tensor(oriented_rows, dtype=torch.long)
    false_pair_indices: set[int] = set()
    oriented_false = 0
    max_negative_margin = float("-inf")
    false_examples: list[dict[str, Any]] = []
    for start in range(0, len(oriented_tensor), BATCH_SIZE):
        rows = oriented_tensor[start : start + BATCH_SIZE].to(device)
        logits = _batch_logits(model, embeddings, rows)
        margins = (logits[:, 1] - logits[:, 0]).cpu()
        max_negative_margin = max(max_negative_margin, float(margins.max()))
        positive_indices = torch.nonzero(margins > 0.0, as_tuple=False).flatten().tolist()
        oriented_false += len(positive_indices)
        cpu_rows = rows.cpu()
        for local_index in positive_indices:
            pair_index = int(cpu_rows[local_index, 4])
            false_pair_indices.add(pair_index)
            if len(false_examples) < 20:
                first, second = unordered_rows[pair_index]
                false_examples.append(
                    {
                        "first_person_id": cache.person_ids[first],
                        "second_person_id": cache.person_ids[second],
                        "orientation_source_person_id": cache.person_ids[int(cpu_rows[local_index, 0])],
                        "orientation_arrival_person_id": cache.person_ids[int(cpu_rows[local_index, 2])],
                        "margin": float(margins[local_index]),
                    }
                )
    return {
        "identities": cache.identity_count,
        "frames_per_view": cache.frame_count,
        "same_person_positive": sum(margin > 0.0 for margin in positive_margins),
        "same_person_total": len(positive_margins),
        "same_person_recall": sum(margin > 0.0 for margin in positive_margins)
        / len(positive_margins),
        "minimum_same_person_margin": min(positive_margins),
        "different_person_unordered_total": len(unordered_rows),
        "different_person_false_pairs": len(false_pair_indices),
        "different_person_oriented_total": len(oriented_rows),
        "different_person_oriented_false": oriented_false,
        "maximum_different_person_margin": max_negative_margin,
        "false_pair_examples": false_examples,
        "frozen_cosine_reference": _cosine_reference(cache),
    }


def main() -> None:
    plan = _load_plan()
    train_cache, train_provenance = _load_cache_from_plan(plan, "train")
    fresh3, fresh3_provenance = _load_cache_from_plan(plan, "holdout_fresh3")
    system_fresh2, system_provenance = _load_cache_from_plan(
        plan, "holdout_system_fresh2"
    )
    populations = [train_cache, fresh3, system_fresh2]
    for index, first in enumerate(populations):
        for second in populations[index + 1 :]:
            overlap = set(first.person_ids) & set(second.person_ids)
            if overlap:
                raise RuntimeError(f"identity-disjoint contract failed: {sorted(overlap)[:5]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"training full-sequence relation on {train_cache.identity_count} identities using {device}",
        flush=True,
    )
    model, training = _train(train_cache, device=device)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": 1,
            "model": model.state_dict(),
            "plan_sha256": PLAN_SHA256,
            "training": training,
        },
        CHECKPOINT,
    )

    train_result = _evaluate(model, train_cache, device=device)
    fresh3_result = _evaluate(model, fresh3, device=device)
    system_result = _evaluate(model, system_fresh2, device=device)
    checks = {
        "zero_different_person_false_pairs_fresh3": fresh3_result[
            "different_person_false_pairs"
        ]
        == 0,
        "zero_different_person_false_pairs_system_fresh2": system_result[
            "different_person_false_pairs"
        ]
        == 0,
    }
    decision = "pass_to_passage_integration" if all(checks.values()) else "reject_component_safety"
    report = {
        "schema_version": 1,
        "plan": str(PLAN.relative_to(ROOT)),
        "plan_sha256": PLAN_SHA256,
        "decision": decision,
        "checks": checks,
        "device": str(device),
        "training": training,
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": _sha256(CHECKPOINT),
        "populations": {
            "train": {"provenance": train_provenance, "result": train_result},
            "holdout_fresh3": {
                "provenance": fresh3_provenance,
                "result": fresh3_result,
            },
            "holdout_system_fresh2": {
                "provenance": system_provenance,
                "result": system_result,
            },
        },
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                "decision": decision,
                "checks": checks,
                "parameter_count": training["parameter_count"],
                "train": train_result,
                "holdout_fresh3": fresh3_result,
                "holdout_system_fresh2": system_result,
                "report": str(REPORT.relative_to(ROOT)),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
