"""Consumed-split information probe for a candidate-conditioned P065 verifier.

This diagnostic does not select a deployable model.  It reuses the consumed
9401 train/validation populations to ask whether P065's frozen 96-D exit hidden
state contains enough information to separate causal subthreshold handoff
candidates from dense/decoy null candidates.  Fresh seeds remain untouched.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.handoff_transition_confidence_mismatch import run as parent
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
REPORT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-hidden-verifier-information-v1-result-20261108.json"
)
SOURCE_P065 = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
MAX_CANDIDATE_AGE_MS = 3_000.0
MODEL_SEEDS = (2026131001, 2026131002, 2026131003, 2026131004, 2026131005)
OPTIMIZER_STEPS = 500
LEARNING_RATE = 1e-2
WEIGHT_DECAY = 2e-2


def _portable_sha256(path: Path) -> str:
    data = (
        path.read_text(encoding="utf-8")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .encode("utf-8")
    )
    return hashlib.sha256(data).hexdigest()


def _candidate_rows(
    examples: Sequence[Any],
    model: live.SceneCrossingDirectionalModel,
    thresholds: tuple[tuple[float, float], ...],
    *,
    device: torch.device,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    exit_index = live.DIRECTIONS.index("exit")
    model = model.to(device).eval()
    for example in examples:
        people = example.people.unsqueeze(0).to(device)
        people_mask = example.people_mask.unsqueeze(0).to(device)
        camera_meta = example.camera_meta.unsqueeze(0).to(device)
        with torch.inference_mode():
            logits = model(people, people_mask, camera_meta, None)[0].cpu()
            hidden = model.exit_expert._forward_hidden(
                people, people_mask, camera_meta
            )[0].cpu()
        exit_probabilities = torch.sigmoid(logits[..., exit_index, :])
        timestamps_ms = [float(value) for value in example.timestamps_ms.tolist()]
        recent_inside_losses: list[float] = []
        for tick, (timestamp_ms, edges) in enumerate(
            zip(timestamps_ms, example.endpoint_edges, strict=True)
        ):
            recent_inside_losses = [
                value
                for value in recent_inside_losses
                if timestamp_ms - value <= MAX_CANDIDATE_AGE_MS + 1e-9
            ]
            recent_inside_losses.extend(
                float(edge.snapshot.timestamp_ms)
                for edge in edges
                if edge.camera_role == "inside" and edge.kind == "loss"
            )
            outside_births = [
                edge
                for edge in edges
                if edge.camera_role == "outside" and edge.kind == "birth"
            ]
            if not outside_births or not recent_inside_losses:
                continue

            recent_ticks = [
                index
                for index, value in enumerate(timestamps_ms)
                if timestamp_ms - MAX_CANDIDATE_AGE_MS - 1e-9
                <= value
                <= timestamp_ms + 1e-9
            ]
            crossed_threshold = any(
                float(exit_probabilities[index, 0]) >= thresholds[0][exit_index]
                or float(exit_probabilities[index, 1]) >= thresholds[1][exit_index]
                for index in recent_ticks
            )
            if crossed_threshold:
                continue

            nearby_exit_truth = [
                truth
                for truth in example.truth_events
                if truth.direction == "exit"
                and abs(float(truth.timestamp_ms) - timestamp_ms)
                <= MAX_CANDIDATE_AGE_MS
            ]
            # Single-subject handoff-gap worlds provide unambiguous positives.
            # Broad candidates near physical exit truth are excluded rather
            # than assigning ownership with synthetic actor identity.  All
            # remaining broad/decoy candidates are guaranteed negatives.
            if example.family == "subject_handoff_gap":
                label = int(bool(nearby_exit_truth))
            elif nearby_exit_truth:
                continue
            else:
                label = 0
            rows.append(
                {
                    "features": hidden[tick].clone(),
                    "label": label,
                    "family": str(example.family),
                    "world_id": str(example.world_id),
                    "timestamp_ms": timestamp_ms,
                }
            )
    return rows


def _auc(rows: Sequence[Mapping[str, Any]], scores: Sequence[float]) -> float | None:
    positive = [scores[index] for index, row in enumerate(rows) if row["label"]]
    negative = [scores[index] for index, row in enumerate(rows) if not row["label"]]
    if not positive or not negative:
        return None
    wins = sum(
        (positive_score > negative_score)
        + 0.5 * (positive_score == negative_score)
        for positive_score in positive
        for negative_score in negative
    )
    return float(wins) / float(len(positive) * len(negative))


def _fit_and_score(
    train_rows: Sequence[Mapping[str, Any]],
    validation_rows: Sequence[Mapping[str, Any]],
    *,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    train_features = torch.stack([row["features"] for row in train_rows])
    train_labels = torch.tensor(
        [row["label"] for row in train_rows], dtype=torch.float32
    )
    validation_features = torch.stack(
        [row["features"] for row in validation_rows]
    )
    mean = train_features.mean(dim=0)
    std = train_features.std(dim=0).clamp(min=1e-4)
    classifier = torch.nn.Linear(train_features.shape[-1], 1)
    optimizer = torch.optim.AdamW(
        classifier.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    positive = max(1, int(train_labels.sum().item()))
    negative = max(1, len(train_labels) - positive)
    positive_weight = torch.tensor([negative / positive], dtype=torch.float32)
    for _step in range(OPTIMIZER_STEPS):
        logits = classifier((train_features - mean) / std).squeeze(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits,
            train_labels,
            pos_weight=positive_weight,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    with torch.inference_mode():
        scores = torch.sigmoid(
            classifier((validation_features - mean) / std).squeeze(-1)
        ).tolist()
    negative_scores = [
        scores[index]
        for index, row in enumerate(validation_rows)
        if not row["label"]
    ]
    positive_scores = [
        scores[index]
        for index, row in enumerate(validation_rows)
        if row["label"]
    ]
    maximum_negative = max(negative_scores) if negative_scores else 1.0
    strict_zero_fp_true_positives = sum(
        score > maximum_negative for score in positive_scores
    )
    return {
        "seed": seed,
        "auc": _auc(validation_rows, scores),
        "strict_zero_fp_true_positives": strict_zero_fp_true_positives,
        "positive": len(positive_scores),
        "negative": len(negative_scores),
        "max_negative_score": maximum_negative,
        "min_positive_score": min(positive_scores) if positive_scores else None,
        "top_negative_scores": sorted(negative_scores, reverse=True)[:10],
    }


def _population(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "positive": sum(int(row["label"]) for row in rows),
        "negative": sum(not int(row["label"]) for row in rows),
        "families": dict(sorted(Counter(row["family"] for row in rows).items())),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source, metadata, source_digest = parent.pair.parent._source_model()
    thresholds = tuple(
        tuple(float(value) for value in row) for row in metadata["thresholds"]
    )
    train_broad, train_gap, train_decoy, _train_patterns, _train_arms = (
        parent._build_split(
            "train", int(parent.PROTOCOL["train_seed"]), parent.PROTOCOL["train"]
        )
    )
    val_broad, val_gap, val_decoy, _val_patterns, _val_arms = parent._build_split(
        "validation",
        int(parent.PROTOCOL["validation_seed"]),
        parent.PROTOCOL["validation"],
    )
    train_rows = _candidate_rows(
        [*train_broad, *train_gap, *train_decoy],
        source,
        thresholds,
        device=device,
    )
    validation_rows = _candidate_rows(
        [*val_broad, *val_gap, *val_decoy],
        source,
        thresholds,
        device=device,
    )
    runs = [
        _fit_and_score(train_rows, validation_rows, seed=seed)
        for seed in MODEL_SEEDS
    ]
    stable_perfect_separation = all(
        run["auc"] == 1.0
        and run["strict_zero_fp_true_positives"]
        == int(_population(validation_rows)["positive"])
        for run in runs
    )
    payload = {
        "schema_version": 1,
        "kind": "passage_handoff_candidate_hidden_verifier_information_v1_result",
        "date": "2026-11-08",
        "decision": (
            "supports_fresh_candidate_hidden_verifier_trial"
            if stable_perfect_separation
            else "does_not_support_fresh_candidate_hidden_verifier_trial"
        ),
        "question": (
            "At causal subthreshold inside-loss -> outside-birth candidate ticks, can a "
            "linear readout of frozen P065's 96-D exit hidden state separate single-subject "
            "handoff exits from dense/decoy null candidates?"
        ),
        "data_policy": {
            "synthetic_only": True,
            "reviewed_real_used": False,
            "candidate_selection": False,
            "population_disposition": (
                "already-consumed 9401 train/validation splits; information diagnosis only"
            ),
            "independent_dev_opened": False,
        },
        "candidate_definition": {
            "outside_birth_tick": True,
            "recent_inside_loss_max_age_ms": MAX_CANDIDATE_AGE_MS,
            "requires_no_recent_P065_exit_threshold_crossing": True,
            "features": "frozen P065 exit_expert final 96-D causal hidden state at candidate tick",
            "identity_features": False,
        },
        "label_policy": {
            "positive": "single-subject handoff-gap candidate within 3 s of physical exit truth",
            "negative": (
                "handoff decoy or broad candidate farther than 3 s from every physical exit truth"
            ),
            "ambiguous_broad_candidate_near_exit_truth": "excluded",
        },
        "classifier": {
            "architecture": "Linear(96,1)",
            "optimizer": "AdamW",
            "steps": OPTIMIZER_STEPS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "train_standardization": True,
            "positive_weight": "train negative/positive ratio",
            "model_seeds": list(MODEL_SEEDS),
        },
        "train_population": _population(train_rows),
        "validation_population": _population(validation_rows),
        "runs": runs,
        "interpretation": (
            "Perfect separation on consumed validation is an information result, not a deployable win. "
            "It justifies a fresh-seed trial whose threshold is selected on fresh synthetic training "
            "only and whose fresh validation/independent-dev gates require zero candidate false accepts "
            "and zero settled-event safety regression."
        ),
        "source_p065": {
            "path": str(SOURCE_P065.relative_to(ROOT)).replace("\\", "/"),
            "sha256": source_digest,
        },
        "consumed_9401": {
            "train_seed": int(parent.PROTOCOL["train_seed"]),
            "validation_seed": int(parent.PROTOCOL["validation_seed"]),
            "freeze": "pipeline/passage/benchmark/receipts/handoff-transition-confidence-mismatch-9401-v1-freeze-20261108.json",
        },
        "helper_sha256": _portable_sha256(Path(__file__)),
        "production_action": "none_P065_retained",
    }
    if source_digest != sha256_file(SOURCE_P065):
        raise RuntimeError("P065 source digest mismatch")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
