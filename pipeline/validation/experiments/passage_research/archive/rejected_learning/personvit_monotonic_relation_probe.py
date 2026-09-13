"""One-shot frozen screen for the order-aware PersonViT relation component."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from pipeline.validation.experiments.passage_research.archive.rejected_learning.personvit_monotonic_relation import (
    PersonViTMonotonicRelationScorer,
)
from pipeline.validation.experiments.passage_research.archive.rejected_learning.personvit_sequence_relation import (
    MarketSequenceCache,
    load_market_sequence_cache,
    unordered_identity_pairs,
)


ROOT = Path(__file__).resolve().parents[4]
PLAN = ROOT / "pipeline/validation/experiments/passage_research/frozen/tracklet_pair_monotonic_relation_component_v1_plan.json"
PLAN_SHA256 = "08ad1c3cc8f1965d5efd8a3b2fc3a8b6af7f1d4c04dca07fb1b1263d02d2aedc"
OUTPUT_DIR = ROOT / "output/experiments/passage_research/tracklet_pair_monotonic_relation_component_v1"
CHECKPOINT = OUTPUT_DIR / "model.pt"
REPORT = OUTPUT_DIR / "report.json"

EPOCHS = 16
BATCH_SIZE = 512
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP_NORM = 2.0
RANDOM_SEED = 260913
PARAMETER_CAP = 10_000
MIN_HOLDOUT_POSITIVES = 95


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_plan() -> dict[str, Any]:
    actual = _sha256(PLAN)
    if actual != PLAN_SHA256:
        raise RuntimeError(f"frozen monotonic relation plan changed: {actual} != {PLAN_SHA256}")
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
    if int(plan["model"]["parameter_cap"]) != PARAMETER_CAP:
        raise RuntimeError("probe parameter cap violates frozen plan")
    receipt = dict(plan["data"]["cache_receipt"])
    receipt_path = ROOT / receipt["path"]
    if _sha256(receipt_path) != receipt["sha256"]:
        raise RuntimeError("fresh Market cache receipt hash changed")
    return plan


def _load_cache_from_plan(
    plan: Mapping[str, Any],
    key: str,
) -> tuple[MarketSequenceCache, dict[str, Any]]:
    entry = dict(plan["data"][key])
    path = ROOT / entry["path"]
    actual = _sha256(path)
    if actual != entry["sha256"]:
        raise RuntimeError(f"{key} cache changed: {actual} != {entry['sha256']}")
    cache = load_market_sequence_cache(path)
    expected_shape = tuple(int(value) for value in entry["shape"])
    if tuple(cache.embeddings.shape) != expected_shape:
        raise RuntimeError(
            f"{key} cache shape changed: {tuple(cache.embeddings.shape)} != {expected_shape}"
        )
    if cache.identity_count != int(entry["identities"]):
        raise RuntimeError(f"{key} identity count changed")
    return cache, {**entry, "key": key}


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
    for first, second in unordered_identity_pairs(identity_count):
        rows.append((first, 0, second, 1, 0))
        rows.append((second, 0, first, 1, 0))
    return torch.tensor(rows, dtype=torch.long)


def _batch_margin(
    model: PersonViTMonotonicRelationScorer,
    embeddings: torch.Tensor,
    rows: torch.Tensor,
) -> torch.Tensor:
    left = embeddings[rows[:, 0], rows[:, 1]]
    right = embeddings[rows[:, 2], rows[:, 3]]
    return model(left, right)


def _train(
    cache: MarketSequenceCache,
    *,
    device: torch.device,
) -> tuple[PersonViTMonotonicRelationScorer, dict[str, Any]]:
    _seed_everything()
    model = PersonViTMonotonicRelationScorer().to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count >= PARAMETER_CAP:
        raise RuntimeError(f"model has {parameter_count} parameters, cap is {PARAMETER_CAP}")

    embeddings = cache.embeddings.to(device)
    rows = _training_rows(cache.identity_count)
    positive_count = cache.identity_count
    negative_count = len(rows) - positive_count
    expected_negative_count = cache.identity_count * (cache.identity_count - 1)
    if negative_count != expected_negative_count:
        raise RuntimeError("training negative enumeration is incomplete")
    positive_weight = negative_count / positive_count
    if positive_weight != 296.0:
        raise RuntimeError(f"unexpected frozen positive weight: {positive_weight}")
    pos_weight = torch.tensor([positive_weight], dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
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
            labels = batch_rows[:, 4].to(dtype=torch.float32)
            margins = _batch_margin(model, embeddings, batch_rows)
            loss = F.binary_cross_entropy_with_logits(margins, labels, pos_weight=pos_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
            optimizer.step()

            total_loss += float(loss.detach()) * len(batch_rows)
            predictions = margins > 0.0
            total_correct += int((predictions == labels.bool()).sum())
            total += len(batch_rows)
        row = {
            "epoch": float(epoch + 1),
            "loss": total_loss / total,
            "accuracy": total_correct / total,
        }
        history.append(row)
        if epoch in {0, EPOCHS - 1} or (epoch + 1) % 4 == 0:
            print(
                f"epoch {epoch + 1:02d}/{EPOCHS} loss={row['loss']:.4f} accuracy={row['accuracy']:.4f}",
                flush=True,
            )

    model.eval()
    return model, {
        "positive_examples": positive_count,
        "oriented_negative_examples": negative_count,
        "unordered_negative_identity_pairs": negative_count // 2,
        "positive_weight": positive_weight,
        "parameter_count": parameter_count,
        "history": history,
    }


@torch.no_grad()
def _evaluate(
    model: PersonViTMonotonicRelationScorer,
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
        positive_margins.extend(_batch_margin(model, embeddings, rows).cpu().tolist())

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
        margins = _batch_margin(model, embeddings, rows).cpu()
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

    positive_count = sum(margin > 0.0 for margin in positive_margins)
    return {
        "identities": cache.identity_count,
        "frames_per_view": cache.frame_count,
        "same_person_positive": positive_count,
        "same_person_total": len(positive_margins),
        "same_person_recall": positive_count / len(positive_margins),
        "minimum_same_person_margin": min(positive_margins),
        "different_person_unordered_total": len(unordered_rows),
        "different_person_false_pairs": len(false_pair_indices),
        "different_person_oriented_total": len(oriented_rows),
        "different_person_oriented_false": oriented_false,
        "maximum_different_person_margin": max_negative_margin,
        "false_pair_examples": false_examples,
    }


def main() -> None:
    plan = _load_plan()
    train_cache, train_provenance = _load_cache_from_plan(plan, "train")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"training monotonic relation on {train_cache.identity_count} identities using {device}",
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

    # Holdout is loaded only after architecture, recipe, and trained checkpoint are fixed.
    holdout_cache, holdout_provenance = _load_cache_from_plan(plan, "holdout")
    overlap = set(train_cache.person_ids) & set(holdout_cache.person_ids)
    if overlap:
        raise RuntimeError(f"fresh train/holdout identity boundary failed: {sorted(overlap)[:5]}")

    train_result = _evaluate(model, train_cache, device=device)
    holdout_result = _evaluate(model, holdout_cache, device=device)
    checks = {
        "zero_different_person_false_pairs_holdout": holdout_result[
            "different_person_false_pairs"
        ]
        == 0,
        "at_least_95_of_99_same_person_holdout": holdout_result["same_person_positive"]
        >= MIN_HOLDOUT_POSITIVES,
    }
    decision = "pass_to_passage_integration" if all(checks.values()) else "reject_component"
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
            "holdout": {"provenance": holdout_provenance, "result": holdout_result},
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
                "holdout": holdout_result,
                "checkpoint_sha256": report["checkpoint_sha256"],
                "report": str(REPORT.relative_to(ROOT)),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
