"""Information-only utility probes for richer frozen-P065 representations.

The protocol is frozen in
``handoff-candidate-hidden-representation-information-v1-freeze-20261108.json``.
This helper reuses only the already-consumed hidden-verifier v2 train and
validation splits. It never opens independent dev or reviewed real evidence.
"""

from __future__ import annotations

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
    "handoff-candidate-hidden-representation-information-v1-freeze-20261108.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-hidden-representation-information-v1-result-20261108.json"
)
UTILITY_LINEAR = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-hidden-utility-information-v1-result-20261108.json"
)
THRESHOLD_DIAGNOSIS = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-hidden-verifier-v2-threshold-diagnosis-20261108.json"
)
V2_RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-hidden-verifier-v2-result-20261108.json"
)

PROBE_EXIT_LOGIT = 60.0
MODEL_SEEDS = (2026131701, 2026131702, 2026131703, 2026131704, 2026131705)
STEPS = 750


def _portable_sha256(path: Path) -> str:
    return hashlib.sha256(
        path.read_text(encoding="utf-8")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .encode("utf-8")
    ).hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if tuple(int(seed) for seed in frozen["model_seeds"]) != MODEL_SEEDS:
        raise RuntimeError("representation probe seeds changed after freeze")
    expected = {
        "current_mlp32": {
            "classifier": "Linear(96,32)+GELU+Linear(32,1)",
            "features": "current frozen P065 96-D exit hidden state",
            "learning_rate": 0.001,
            "steps": STEPS,
            "weight_decay": 0.02,
        },
        "temporal_linear_1s_3s": {
            "classifier": "Linear(288,1)",
            "features": (
                "concat current, latest causal hidden at or before t-1000ms, "
                "latest causal hidden at or before t-3000ms (288-D)"
            ),
            "learning_rate": 0.01,
            "steps": STEPS,
            "weight_decay": 0.02,
        },
    }
    if frozen.get("representations") != expected:
        raise RuntimeError("representation probe contract changed after freeze")
    antecedents = {
        "utility_linear_result": UTILITY_LINEAR,
        "threshold_diagnosis": THRESHOLD_DIAGNOSIS,
        "v2_result": V2_RESULT,
    }
    for name, path in antecedents.items():
        if frozen.get("antecedents", {}).get(name, {}).get("sha256") != sha256_file(path):
            raise RuntimeError(f"representation antecedent changed: {name}")
    return frozen


def _outcome(metrics: Mapping[str, Any]) -> tuple[int, int, int, int]:
    confusion = metrics["confusion"]
    return (
        int(confusion["tp"]),
        int(confusion["fp"]),
        int(metrics["duplicates"]),
        int(metrics["wrong_direction"]),
    )


def _lagged_hidden(
    hidden: torch.Tensor,
    timestamps_ms: torch.Tensor,
    tick: int,
    lag_ms: float,
) -> tuple[torch.Tensor, bool]:
    """Return the latest causal hidden state at or before ``t - lag_ms``.

    When the requested time predates the stream, use the model's natural
    zero-history value. This keeps the representation causal and fixed-size.
    """

    target = float(timestamps_ms[tick].item()) - float(lag_ms)
    indexes = torch.nonzero(timestamps_ms <= target + 1e-9, as_tuple=False).flatten()
    if len(indexes) == 0:
        return torch.zeros_like(hidden[0]), True
    return hidden[int(indexes[-1].item())].clone(), False


def _utility_rows(
    split_name: str,
    seed: int,
    config: Mapping[str, Any],
    *,
    source,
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
    exit_index = trial.live.DIRECTIONS.index("exit")
    rows: list[dict[str, Any]] = []
    for record in records:
        world_id = str(record["world_id"])
        example = by_world[world_id]
        base_logits, hidden = tensors[world_id]
        logits = base_logits.clone()
        tick = int(record["tick"])
        logits[tick, exit_index, 0] = max(
            float(logits[tick, exit_index, 0].item()), PROBE_EXIT_LOGIT
        )
        candidate = trial._evaluate(
            [example], [logits], thresholds=thresholds, prominence=prominence
        )
        btp, bfp, bdup, bwrong = _outcome(baseline[world_id])
        ctp, cfp, cdup, cwrong = _outcome(candidate)
        useful = ctp > btp and cfp <= bfp and cdup <= bdup and cwrong <= bwrong
        harmful = cfp > bfp or cdup > bdup or cwrong > bwrong or ctp < btp

        previous_1s, padded_1s = _lagged_hidden(
            hidden, example.timestamps_ms, tick, 1000.0
        )
        previous_3s, padded_3s = _lagged_hidden(
            hidden, example.timestamps_ms, tick, 3000.0
        )
        current = hidden[tick].clone()
        rows.append(
            {
                "current": current,
                "temporal": torch.cat((current, previous_1s, previous_3s)),
                "padded_1s": padded_1s,
                "padded_3s": padded_3s,
                "label": int(useful),
                "harmful": bool(harmful),
                "family": str(record["family"]),
            }
        )
    return rows


def _population(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    families: dict[str, Any] = {}
    for family in sorted({str(row["family"]) for row in rows}):
        selected = [row for row in rows if str(row["family"]) == family]
        families[family] = {
            "rows": len(selected),
            "useful": sum(int(row["label"]) for row in selected),
            "harmful": sum(int(row["harmful"]) for row in selected),
            "neutral": sum(
                not int(row["label"]) and not int(row["harmful"])
                for row in selected
            ),
        }
    return {
        "rows": len(rows),
        "useful": sum(int(row["label"]) for row in rows),
        "not_useful": sum(not int(row["label"]) for row in rows),
        "harmful": sum(int(row["harmful"]) for row in rows),
        "temporal_padding_1s": sum(bool(row["padded_1s"]) for row in rows),
        "temporal_padding_3s": sum(bool(row["padded_3s"]) for row in rows),
        "families": families,
    }


def _auc(labels: torch.Tensor, scores: torch.Tensor) -> float:
    positives = scores[labels > 0.5]
    negatives = scores[labels <= 0.5]
    wins = sum(
        float((positive > negatives).sum().item())
        + 0.5 * float((positive == negatives).sum().item())
        for positive in positives
    )
    return wins / max(1, int(len(positives) * len(negatives)))


def _fit(
    train: Sequence[Mapping[str, Any]],
    validation: Sequence[Mapping[str, Any]],
    *,
    feature_key: str,
    representation: str,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(int(seed))
    x = torch.stack([row[feature_key] for row in train]).float()
    y = torch.tensor([row["label"] for row in train], dtype=torch.float32)
    validation_x = torch.stack([row[feature_key] for row in validation]).float()
    validation_y = torch.tensor(
        [row["label"] for row in validation], dtype=torch.float32
    )
    mean = x.mean(dim=0)
    std = x.std(dim=0).clamp(min=1e-4)
    x = (x - mean) / std
    validation_x = (validation_x - mean) / std

    if representation == "current_mlp32":
        model = torch.nn.Sequential(
            torch.nn.Linear(x.shape[-1], 32),
            torch.nn.GELU(),
            torch.nn.Linear(32, 1),
        )
        learning_rate = 0.001
    elif representation == "temporal_linear_1s_3s":
        model = torch.nn.Linear(x.shape[-1], 1)
        learning_rate = 0.01
    else:
        raise ValueError(f"unknown representation: {representation}")

    positive = int(y.sum().item())
    negative = int(len(y) - positive)
    positive_weight = torch.tensor([negative / positive], dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.02
    )
    for _step in range(STEPS):
        logits = model(x).squeeze(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, y, pos_weight=positive_weight
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    with torch.inference_mode():
        train_scores = torch.sigmoid(model(x).squeeze(-1))
        validation_scores = torch.sigmoid(model(validation_x).squeeze(-1))
    train_positive = train_scores[y > 0.5]
    train_negative = train_scores[y <= 0.5]
    validation_positive = validation_scores[validation_y > 0.5]
    validation_negative = validation_scores[validation_y <= 0.5]
    max_validation_negative = float(validation_negative.max().item())
    return {
        "seed": int(seed),
        "train_auc": _auc(y, train_scores),
        "validation_auc": _auc(validation_y, validation_scores),
        "train_min_useful_score": float(train_positive.min().item()),
        "train_max_not_useful_score": float(train_negative.max().item()),
        "validation_min_useful_score": float(validation_positive.min().item()),
        "validation_max_not_useful_score": max_validation_negative,
        "validation_strict_zero_fp_true_positives": int(
            (validation_positive > max_validation_negative).sum().item()
        ),
        "validation_useful": int(len(validation_positive)),
        "validation_not_useful": int(len(validation_negative)),
    }


def main() -> None:
    frozen = _require_freeze()
    if RESULT.exists():
        raise RuntimeError(f"result already exists: {RESULT}")
    if not torch.cuda.is_available():
        raise RuntimeError("representation diagnosis requires CUDA")

    with exclusive_heavy_job(ROOT, action="handoff-hidden-representation-information-v1"):
        source, metadata, digest = trial._source_model()
        thresholds = tuple(
            tuple(float(value) for value in row) for row in metadata["thresholds"]
        )
        prominence = float(metadata["architecture"]["peak_prominence"])
        device = torch.device("cuda")
        train = _utility_rows(
            "hidden-verifier-v2-train",
            int(trial.PROTOCOL["train_seed"]),
            trial.PROTOCOL["train"],
            source=source,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        validation = _utility_rows(
            "hidden-verifier-v2-validation",
            int(trial.PROTOCOL["validation_seed"]),
            trial.PROTOCOL["validation"],
            source=source,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )

        specifications = (
            ("current_mlp32", "current"),
            ("temporal_linear_1s_3s", "temporal"),
        )
        results: dict[str, Any] = {}
        validation_useful = sum(int(row["label"]) for row in validation)
        for representation, feature_key in specifications:
            runs = [
                _fit(
                    train,
                    validation,
                    feature_key=feature_key,
                    representation=representation,
                    seed=seed,
                )
                for seed in MODEL_SEEDS
            ]
            stable_perfect = all(
                run["validation_auc"] == 1.0
                and run["validation_strict_zero_fp_true_positives"]
                == validation_useful
                for run in runs
            )
            results[representation] = {
                "contract": frozen["representations"][representation],
                "train_standardization": True,
                "positive_weight": "train negative/useful ratio",
                "temporal_missing_history": (
                    "zero hidden state, matching causal model history padding"
                    if representation == "temporal_linear_1s_3s"
                    else None
                ),
                "runs": runs,
                "stable_perfect": stable_perfect,
                "decision": (
                    "supports_fresh_trial"
                    if stable_perfect
                    else "close_representation"
                ),
            }

        supported = [
            name for name, row in results.items() if bool(row["stable_perfect"])
        ]
        payload = {
            "schema_version": 1,
            "kind": "passage_handoff_candidate_hidden_representation_information_v1_result",
            "date": "2026-11-08",
            "decision": (
                "supports_fresh_richer_representation_trial"
                if supported
                else "close_hidden_candidate_verifier_direction"
            ),
            "supported_representations": supported,
            "question": frozen["question"],
            "acceptance": frozen["acceptance"],
            "data_policy": frozen["data_policy"],
            "utility_label": frozen["utility_label"],
            "train_population": _population(train),
            "validation_population": _population(validation),
            "representations": results,
            "source_p065_sha256": digest,
            "helper_sha256": _portable_sha256(Path(__file__)),
            "production_action": "none_P065_retained",
            "interpretation": (
                "Only a representation with perfect validation ranking and all useful "
                "candidates above every non-useful candidate on all five fixed seeds can "
                "authorize a fresh trial. Otherwise this candidate-verifier direction is closed."
            ),
        }
        _write_json(RESULT, payload)
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
