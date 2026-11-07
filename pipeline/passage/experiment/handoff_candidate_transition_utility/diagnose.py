"""Consumed-data information probe for candidate-level transition utility.

The probe reuses the already-consumed hidden-verifier v2 train/validation
populations. Runtime inputs are the existing anonymous 9401 transition token,
P065 exit logits at the candidate tick, and the existing ambiguity gate.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage.experiment.handoff_candidate_hidden_verifier_trial import run as trial
from pipeline.passage.training.resource_policy import exclusive_heavy_job
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-transition-utility-information-v1-freeze-20261108.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-transition-utility-information-v1-result-20261108.json"
)
PROBE_EXIT_LOGIT = 60.0
MODEL_SEEDS = (2026131801, 2026131802, 2026131803, 2026131804, 2026131805)
TECHNICAL_SEED = 2026131890
STEPS = 750
LINEAR_LR = 0.01
MLP_LR = 0.005
WEIGHT_DECAY = 0.02


def _portable_sha256(path: Path) -> str:
    return hashlib.sha256(
        path.read_text(encoding="utf-8")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .encode("utf-8")
    ).hexdigest()


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = {
        "model_seeds": list(MODEL_SEEDS),
        "utility_label": {
            "negative": "harmful or no-op candidate",
            "positive": "one-candidate intervention adds TP with no FP, duplicate, or wrong-direction increase",
            "probe_primary_exit_logit": PROBE_EXIT_LOGIT,
        },
    }
    for key, value in expected.items():
        if frozen.get(key) != value:
            raise RuntimeError(f"transition utility freeze changed: {key}")
    for row in frozen["antecedents"].values():
        path = ROOT / str(row["path"])
        if sha256_file(path) != row["sha256"]:
            raise RuntimeError(f"transition utility antecedent changed: {path}")
    return frozen


def _outcome(metrics: Mapping[str, Any]) -> tuple[int, int, int, int]:
    confusion = metrics["confusion"]
    return (
        int(confusion["tp"]),
        int(confusion["fp"]),
        int(metrics["duplicates"]),
        int(metrics["wrong_direction"]),
    )


def _rows_for(
    split_name: str,
    seed: int,
    config: Mapping[str, Any],
    *,
    source,
    transition_model,
    thresholds,
    prominence: float,
    device: torch.device,
) -> list[dict[str, Any]]:
    broad, gap, decoy, _patterns, _arms = trial.population._build_split(
        split_name, seed, config
    )
    examples = [*broad, *gap, *decoy]
    records, tensors = trial._candidate_records(
        examples, source, thresholds, device=device
    )
    by_world = {str(example.world_id): example for example in examples}
    baseline = {
        str(example.world_id): trial._evaluate(
            [example],
            [tensors[str(example.world_id)][0]],
            thresholds=thresholds,
            prominence=prominence,
        )
        for example in examples
    }
    transition_by_world: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for example in examples:
        if example.lifecycle_events is None:
            raise RuntimeError("transition utility probe requires lifecycle events")
        with torch.inference_mode():
            token, ambiguity = transition_model._transition_features_and_ambiguity(
                example.lifecycle_events.unsqueeze(0),
                example.people.unsqueeze(0),
            )
        transition_by_world[str(example.world_id)] = (token[0].cpu(), ambiguity[0].cpu())

    exit_index = trial.live.DIRECTIONS.index("exit")
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        world_id = str(record["world_id"])
        example = by_world[world_id]
        tick = int(record["tick"])
        logits = tensors[world_id][0].clone()
        base_exit = logits[tick, exit_index, :].float().clone()
        logits[tick, exit_index, 0] = max(
            float(logits[tick, exit_index, 0]), PROBE_EXIT_LOGIT
        )
        candidate = trial._evaluate(
            [example], [logits], thresholds=thresholds, prominence=prominence
        )
        btp, bfp, bdup, bwrong = _outcome(baseline[world_id])
        ctp, cfp, cdup, cwrong = _outcome(candidate)
        useful = ctp > btp and cfp <= bfp and cdup <= bdup and cwrong <= bwrong
        harmful = cfp > bfp or cdup > bdup or cwrong > bwrong or ctp < btp
        token, ambiguity = transition_by_world[world_id]
        feature = torch.cat(
            (token[tick].float(), base_exit, ambiguity[tick].reshape(1).float())
        )
        if feature.numel() != 28:
            raise RuntimeError(f"transition utility feature dimension changed: {feature.shape}")
        rows.append(
            {
                "features": feature,
                "label": int(useful),
                "harmful": bool(harmful),
                "family": str(record["family"]),
            }
        )
        if (index + 1) % 75 == 0:
            print(
                json.dumps(
                    {
                        "phase": "utility_rows",
                        "split": split_name,
                        "completed": index + 1,
                        "total": len(records),
                    }
                ),
                flush=True,
            )
    return rows


def _population(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    useful_by_family = Counter(
        str(row["family"]) for row in rows if int(row["label"])
    )
    return {
        "rows": len(rows),
        "useful": sum(int(row["label"]) for row in rows),
        "not_useful": sum(not int(row["label"]) for row in rows),
        "harmful": sum(int(row["harmful"]) for row in rows),
        "useful_by_family": dict(sorted(useful_by_family.items())),
    }


def _auc(rows: Sequence[Mapping[str, Any]], scores: Sequence[float]) -> float:
    positives = [scores[i] for i, row in enumerate(rows) if int(row["label"])]
    negatives = [scores[i] for i, row in enumerate(rows) if not int(row["label"])]
    wins = sum(
        (positive > negative) + 0.5 * (positive == negative)
        for positive in positives
        for negative in negatives
    )
    return wins / (len(positives) * len(negatives))


def _fit(
    train: Sequence[Mapping[str, Any]],
    validation: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    kind: str,
) -> dict[str, Any]:
    torch.manual_seed(int(seed))
    x = torch.stack([row["features"] for row in train]).float()
    y = torch.tensor([row["label"] for row in train], dtype=torch.float32)
    vx = torch.stack([row["features"] for row in validation]).float()
    mean = x.mean(dim=0)
    std = x.std(dim=0).clamp(min=1e-4)
    x = (x - mean) / std
    vx = (vx - mean) / std
    if kind == "linear":
        model = torch.nn.Linear(28, 1)
        learning_rate = LINEAR_LR
    elif kind == "mlp8":
        model = torch.nn.Sequential(
            torch.nn.Linear(28, 8), torch.nn.GELU(), torch.nn.Linear(8, 1)
        )
        learning_rate = MLP_LR
    else:
        raise ValueError(kind)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY
    )
    positive = int(y.sum().item())
    negative = len(y) - positive
    positive_weight = torch.tensor([negative / positive], dtype=torch.float32)
    for _step in range(STEPS):
        logits = model(x).squeeze(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, y, pos_weight=positive_weight
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        scores = torch.sigmoid(model(vx).squeeze(-1)).tolist()
    useful = [scores[i] for i, row in enumerate(validation) if int(row["label"])]
    not_useful = [
        scores[i] for i, row in enumerate(validation) if not int(row["label"])
    ]
    maximum_not_useful = max(not_useful)
    return {
        "seed": int(seed),
        "validation_auc": _auc(validation, scores),
        "validation_useful": len(useful),
        "validation_not_useful": len(not_useful),
        "strict_zero_fp_true_positives": sum(
            score > maximum_not_useful for score in useful
        ),
        "max_not_useful_score": maximum_not_useful,
        "min_useful_score": min(useful),
    }


def main() -> None:
    if RESULT.exists():
        raise RuntimeError(f"result already exists: {RESULT}")
    frozen = _require_freeze()
    if not torch.cuda.is_available():
        raise RuntimeError("transition utility diagnosis requires CUDA")
    with exclusive_heavy_job(ROOT, action="handoff-candidate-transition-utility-information-v1"):
        source, metadata, digest = trial._source_model()
        transition_model = trial.population._candidate_model(source, TECHNICAL_SEED).eval()
        thresholds = tuple(
            tuple(float(value) for value in row) for row in metadata["thresholds"]
        )
        prominence = float(metadata["architecture"]["peak_prominence"])
        device = torch.device("cuda")
        train = _rows_for(
            "hidden-verifier-v2-train",
            int(trial.PROTOCOL["train_seed"]),
            trial.PROTOCOL["train"],
            source=source,
            transition_model=transition_model,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        validation = _rows_for(
            "hidden-verifier-v2-validation",
            int(trial.PROTOCOL["validation_seed"]),
            trial.PROTOCOL["validation"],
            source=source,
            transition_model=transition_model,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        validation_useful = sum(int(row["label"]) for row in validation)
        representations: dict[str, Any] = {}
        for kind in ("linear", "mlp8"):
            runs = [
                _fit(train, validation, seed=seed, kind=kind)
                for seed in MODEL_SEEDS
            ]
            supported = all(
                run["validation_auc"] == 1.0
                and run["strict_zero_fp_true_positives"] == validation_useful
                for run in runs
            )
            representations[kind] = {
                "supports_fresh_trial": supported,
                "runs": runs,
            }
        supported = [
            name
            for name in ("linear", "mlp8")
            if representations[name]["supports_fresh_trial"]
        ]
        selected = "linear" if "linear" in supported else (supported[0] if supported else None)
        payload = {
            "schema_version": 1,
            "kind": "passage_handoff_candidate_transition_utility_information_v1_result",
            "date": "2026-11-08",
            "decision": (
                "supports_fresh_transition_utility_trial"
                if selected is not None
                else "close_compact_transition_candidate_rescue"
            ),
            "selected_representation": selected,
            "question": frozen["question"],
            "data_policy": frozen["data_policy"],
            "representation": frozen["representation"],
            "utility_label": frozen["utility_label"],
            "train_population": _population(train),
            "validation_population": _population(validation),
            "representations": representations,
            "source_p065_sha256": digest,
            "helper_sha256": _portable_sha256(Path(__file__)),
            "production_action": "none_P065_retained",
        }
        RESULT.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
