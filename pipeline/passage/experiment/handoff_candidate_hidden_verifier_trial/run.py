"""Fresh-seed candidate-conditioned verifier trial for subthreshold exits.

P065 remains byte-for-byte frozen.  A tiny linear verifier reads P065's causal
96-D exit hidden state only at anonymous runtime-visible handoff candidates:
an outside birth with a recent inside loss and no recent P065 exit threshold
crossing.  The verifier cutoff is selected from fresh synthetic *training only*.

Accepted candidates may raise only the primary-exit logit, using the verifier's
own causal logit as the evidence floor; there is no separate rescue amplitude.
Existing decoder and settlement then decide whether an event is emitted. Fresh validation must have zero
candidate false accepts and zero event-level safety regression before protected
independent synthetic dev is generated.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.handoff_transition_confidence_mismatch import run as population
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import exclusive_heavy_job
from pipeline.passage.training.source_binding import sha256_file, source_bindings


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
INFORMATION = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-hidden-verifier-information-v1-result-20261108.json"
)
FRESH_FIELD = ROOT / (
    "pipeline/passage/benchmark/receipts/fresh-trigger-diagnostic-p065-20261108.json"
)
INVALIDATION = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-hidden-verifier-v1-stream-alias-invalidation-20261108.json"
)
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-hidden-verifier-v2-freeze-20261108.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-hidden-verifier-v2-result-20261108.json"
)
RUN_STATE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-hidden-verifier-v2-run-state-20261108.json"
)
SELECTED_STATE = ROOT / (
    "pipeline/passage/output/tmp/"
    "handoff-candidate-hidden-verifier-v2-selected-20261108.pt"
)
BRANCH = ROOT / (
    "pipeline/passage/output/tmp/"
    "handoff-candidate-hidden-verifier-v2-20261108.pt"
)

PROTOCOL = {
    "train_seed": 2026131501,
    "validation_seed": 2026131502,
    "independent_dev_seed": 2026131503,
    "model_seed": 2026131504,
    "candidate_max_age_ms": 3000.0,
    "classifier_steps": 500,
    "classifier_learning_rate": 0.01,
    "classifier_weight_decay": 0.02,
    "train": {
        "scale": 0.005,
        "continuous_stream": 16,
        "dense_crowd": 80,
        "handoff_robustness": 8,
        "local_multiplicity": 64,
        "multi_crossing": 64,
        "tangential_edge_transfer": 8,
        "handoff_gap_pairs": 24,
        "handoff_decoy": 48,
    },
    "validation": {
        "scale": 0.0025,
        "continuous_stream": 8,
        "dense_crowd": 40,
        "handoff_robustness": 8,
        "local_multiplicity": 32,
        "multi_crossing": 32,
        "tangential_edge_transfer": 8,
        "handoff_gap_pairs": 8,
        "handoff_decoy": 16,
    },
    "independent_dev": {
        "scale": 0.005,
        "continuous_stream": 24,
        "dense_crowd": 96,
        "handoff_robustness": 16,
        "local_multiplicity": 64,
        "multi_crossing": 64,
        "tangential_edge_transfer": 16,
        "handoff_gap_pairs": 16,
        "handoff_decoy": 32,
    },
}

TRAIN_POPULATION_GATE = {
    "positive_candidates_min": 12,
    "negative_candidates_min": 100,
    "strict_linear_separation_required": True,
}

VALIDATION_GATE = {
    "candidate_false_accepts_max": 0,
    "overall_fp_increase_max": 0,
    "duplicate_increase_max": 0,
    "wrong_direction_increase_max": 0,
    "overall_tp_regression_max": 0,
    "overall_error_reduction_min": 2,
    "handoff_tp_gain_min": 2,
    "handoff_each_arm_tp_gain_min": 1,
    "handoff_fp_increase_max": 0,
    "handoff_duplicate_increase_max": 0,
    "handoff_wrong_direction_increase_max": 0,
    "broad_tp_regression_max": 0,
    "broad_fp_increase_max": 0,
    "broad_duplicate_increase_max": 0,
    "broad_wrong_direction_increase_max": 0,
    "decoy_fp_increase_max": 0,
    "decoy_duplicate_increase_max": 0,
    "decoy_wrong_direction_increase_max": 0,
    "broad_family_error_increase_max": 0,
}

INDEPENDENT_DEV_GATE = {
    **VALIDATION_GATE,
    "overall_error_reduction_min": 6,
    "handoff_tp_gain_min": 6,
    "handoff_each_arm_tp_gain_min": 2,
}

LOCAL_SOURCE_PATHS = (
    "pipeline/passage/experiment/handoff_candidate_hidden_verifier_trial/run.py",
    "pipeline/passage/experiment/handoff_candidate_hidden_verifier/diagnose.py",
    "pipeline/passage/experiment/subject_handoff_gap_reproduction/run.py",
    "pipeline/passage/experiment/handoff_transition_confidence_mismatch/run.py",
    "pipeline/passage/experiment/handoff_transition_confidence_mismatch/model.py",
    "pipeline/passage/experiment/handoff_transition_pair_relation/run.py",
    "pipeline/passage/experiment/handoff_transition_decoy_fifo/run.py",
)


def _portable_sha256(path: Path) -> str:
    data = (
        path.read_text(encoding="utf-8")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .encode("utf-8")
    )
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _local_source_hashes() -> dict[str, str]:
    return {relative: _portable_sha256(ROOT / relative) for relative in LOCAL_SOURCE_PATHS}


def _write_state(stage: str, **extra: Any) -> None:
    if FREEZE.is_file():
        _require_freeze()
    _write_json(
        RUN_STATE,
        {
            "schema_version": 1,
            "kind": "passage_handoff_candidate_hidden_verifier_v2_run_state",
            "date": "2026-11-08",
            "stage": stage,
            "helper_sha256": _portable_sha256(Path(__file__)),
            "train_seed": PROTOCOL["train_seed"],
            "validation_seed": PROTOCOL["validation_seed"],
            "independent_dev_seed": PROTOCOL["independent_dev_seed"],
            "model_seed": PROTOCOL["model_seed"],
            **extra,
        },
    )


def _source_model() -> tuple[live.SceneCrossingDirectionalModel, dict[str, Any], str]:
    model, metadata, digest = population.pair.parent._source_model()
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError("hidden verifier requires directional P065")
    return model, metadata, digest


def _candidate_records(
    examples: Sequence[Any],
    model: live.SceneCrossingDirectionalModel,
    thresholds: tuple[tuple[float, float], ...],
    *,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Return all runtime candidates plus per-world frozen logits/hidden state."""

    records: list[dict[str, Any]] = []
    tensors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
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
        tensors[str(example.world_id)] = (logits, hidden)
        exit_probabilities = torch.sigmoid(logits[..., exit_index, :])
        timestamps_ms = [float(value) for value in example.timestamps_ms.tolist()]
        recent_inside_losses: list[float] = []
        for tick, (timestamp_ms, edges) in enumerate(
            zip(timestamps_ms, example.endpoint_edges, strict=True)
        ):
            recent_inside_losses = [
                value
                for value in recent_inside_losses
                if timestamp_ms - value <= float(PROTOCOL["candidate_max_age_ms"]) + 1e-9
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
                if timestamp_ms - float(PROTOCOL["candidate_max_age_ms"]) - 1e-9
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
                <= float(PROTOCOL["candidate_max_age_ms"])
            ]
            label: int | None
            if example.family == "subject_handoff_gap":
                label = int(bool(nearby_exit_truth))
            elif nearby_exit_truth:
                # Runtime must still score these candidates.  Truth ownership is
                # ambiguous, so they are excluded only from verifier fitting and
                # candidate-level FP accounting.  Event-level gates include them.
                label = None
            else:
                label = 0
            records.append(
                {
                    "world_id": str(example.world_id),
                    "family": str(example.family),
                    "timestamp_ms": timestamp_ms,
                    "tick": int(tick),
                    "features": hidden[tick].clone(),
                    "label": label,
                    "outside_births": len(outside_births),
                    "recent_inside_losses": len(recent_inside_losses),
                }
            )
    return records, tensors


def _labeled(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [record for record in records if record["label"] is not None]


def _population(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    labeled = _labeled(records)
    return {
        "runtime_candidates": len(records),
        "labeled_candidates": len(labeled),
        "positive": sum(int(record["label"]) for record in labeled),
        "negative": sum(not int(record["label"]) for record in labeled),
        "ambiguous_runtime_only": sum(record["label"] is None for record in records),
        "families": dict(sorted(Counter(str(record["family"]) for record in records).items())),
    }


def _fit_training_only(
    records: Sequence[Mapping[str, Any]], *, seed: int
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    rows = _labeled(records)
    features = torch.stack([record["features"] for record in rows]).float()
    labels = torch.tensor([record["label"] for record in rows], dtype=torch.float32)
    positive = int(labels.sum().item())
    negative = int(len(labels) - positive)
    if positive < int(TRAIN_POPULATION_GATE["positive_candidates_min"]):
        raise RuntimeError(f"hidden verifier training positives too small: {positive}")
    if negative < int(TRAIN_POPULATION_GATE["negative_candidates_min"]):
        raise RuntimeError(f"hidden verifier training negatives too small: {negative}")

    mean = features.mean(dim=0)
    std = features.std(dim=0).clamp(min=1e-4)
    torch.manual_seed(int(seed))
    classifier = torch.nn.Linear(features.shape[-1], 1)
    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=float(PROTOCOL["classifier_learning_rate"]),
        weight_decay=float(PROTOCOL["classifier_weight_decay"]),
    )
    positive_weight = torch.tensor([negative / positive], dtype=torch.float32)
    for _step in range(int(PROTOCOL["classifier_steps"])):
        logits = classifier((features - mean) / std).squeeze(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits,
            labels,
            pos_weight=positive_weight,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        logits = classifier((features - mean) / std).squeeze(-1)
    positive_logits = logits[labels > 0.5]
    negative_logits = logits[labels <= 0.5]
    minimum_positive = float(positive_logits.min().item())
    maximum_negative = float(negative_logits.max().item())
    separated = minimum_positive > maximum_negative
    threshold = 0.5 * (minimum_positive + maximum_negative)
    metrics = {
        "positive": positive,
        "negative": negative,
        "strict_linear_separation": separated,
        "min_positive_logit": minimum_positive,
        "max_negative_logit": maximum_negative,
        "training_margin_logit": minimum_positive - maximum_negative,
        "selected_threshold_logit": threshold,
        "selected_threshold_probability": float(torch.sigmoid(torch.tensor(threshold)).item()),
    }
    if bool(TRAIN_POPULATION_GATE["strict_linear_separation_required"]) and not separated:
        raise RuntimeError(f"hidden verifier fresh training did not strictly separate: {metrics}")
    state = {
        "mean": mean.detach().cpu(),
        "std": std.detach().cpu(),
        "weight": classifier.weight.detach().cpu().clone(),
        "bias": classifier.bias.detach().cpu().clone(),
        "threshold_logit": torch.tensor(threshold, dtype=torch.float32),
    }
    return state, metrics


def _score(state: Mapping[str, torch.Tensor], features: torch.Tensor) -> torch.Tensor:
    standardized = (features.float() - state["mean"]) / state["std"]
    return torch.nn.functional.linear(
        standardized,
        state["weight"],
        state["bias"],
    ).squeeze(-1)


def _apply_verifier(
    examples: Sequence[Any],
    records: Sequence[Mapping[str, Any]],
    tensors: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    state: Mapping[str, torch.Tensor],
    *,
    thresholds: tuple[tuple[float, float], ...],
    prominence: float,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    exit_index = live.DIRECTIONS.index("exit")
    by_world: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        by_world.setdefault(str(record["world_id"]), []).append(record)
    output: list[torch.Tensor] = []
    accepted_positive = accepted_negative = accepted_ambiguous = 0
    positive = negative = ambiguous = 0
    accepted_rows: list[dict[str, Any]] = []
    threshold = float(state["threshold_logit"].item())
    for example in examples:
        world_id = str(example.world_id)
        logits = tensors[world_id][0].clone()
        for record in by_world.get(world_id, []):
            label = record["label"]
            if label is None:
                ambiguous += 1
            elif int(label):
                positive += 1
            else:
                negative += 1
            score = float(_score(state, record["features"]).item())
            if score <= threshold:
                continue
            if label is None:
                accepted_ambiguous += 1
            elif int(label):
                accepted_positive += 1
            else:
                accepted_negative += 1
            tick = int(record["tick"])
            # The classifier evidence is the rescue evidence.  Do not add a
            # second tunable score/amplitude: an accepted candidate can only
            # raise the primary exit logit to its own verifier logit.
            logits[tick, exit_index, 0] = max(
                float(logits[tick, exit_index, 0].item()), score
            )
            accepted_rows.append(
                {
                    "world_id": world_id,
                    "timestamp_ms": float(record["timestamp_ms"]),
                    "family": str(record["family"]),
                    "label": label,
                    "score_logit": score,
                }
            )
        output.append(logits)
    return output, {
        "runtime_candidates": len(records),
        "positive_candidates": positive,
        "negative_candidates": negative,
        "ambiguous_runtime_candidates": ambiguous,
        "accepted_positive": accepted_positive,
        "accepted_negative": accepted_negative,
        "accepted_ambiguous": accepted_ambiguous,
        "threshold_logit": threshold,
        "rescue_score_policy": "accepted_verifier_logit_is_primary_exit_logit_floor",
        "accepted_rows": accepted_rows,
    }


def _evaluate(
    examples: Sequence[Any],
    logits_rows: Sequence[torch.Tensor],
    *,
    thresholds: tuple[tuple[float, float], ...],
    prominence: float,
) -> dict[str, Any]:
    return training._evaluate_logits(
        examples,
        logits_rows,
        thresholds=thresholds,
        peak_prominence=prominence,
    )


def _subset_logits(
    all_examples: Sequence[Any],
    all_logits: Sequence[torch.Tensor],
    subset: Sequence[Any],
) -> tuple[list[Any], list[torch.Tensor]]:
    index = {str(example.world_id): i for i, example in enumerate(all_examples)}
    return list(subset), [all_logits[index[str(example.world_id)]] for example in subset]


def _bundle(
    broad: Sequence[Any],
    gap: Sequence[Any],
    decoy: Sequence[Any],
    gap_by_arm: Mapping[str, Sequence[Any]],
    logits_rows: Sequence[torch.Tensor],
    *,
    thresholds: tuple[tuple[float, float], ...],
    prominence: float,
) -> dict[str, Any]:
    examples = [*broad, *gap, *decoy]
    result = {
        "overall": _evaluate(examples, logits_rows, thresholds=thresholds, prominence=prominence),
    }
    for name, subset in (
        ("broad", broad),
        ("handoff", gap),
        ("decoy", decoy),
    ):
        rows, sub_logits = _subset_logits(examples, logits_rows, subset)
        result[name] = _evaluate(rows, sub_logits, thresholds=thresholds, prominence=prominence)
    result["handoff_arms"] = {}
    for arm, subset in sorted(gap_by_arm.items()):
        rows, sub_logits = _subset_logits(examples, logits_rows, subset)
        result["handoff_arms"][arm] = _evaluate(
            rows, sub_logits, thresholds=thresholds, prominence=prominence
        )
    return result


def _family_error(metrics: Mapping[str, Any], family: str) -> int:
    row = metrics.get("by_family", {}).get(family, {})
    return int(row.get("fp", 0)) + int(row.get("fn", 0))


def _gate(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    candidate_stats: Mapping[str, Any],
    *,
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    b = baseline["overall"]
    c = candidate["overall"]
    bc = b["confusion"]
    cc = c["confusion"]
    bh = baseline["handoff"]["confusion"]
    ch = candidate["handoff"]["confusion"]
    bd = baseline["decoy"]["confusion"]
    cd = candidate["decoy"]["confusion"]
    checks: dict[str, bool] = {
        "candidate_false_accepts": int(candidate_stats["accepted_negative"])
        <= int(contract["candidate_false_accepts_max"]),
        "overall_fp": int(cc["fp"])
        <= int(bc["fp"]) + int(contract["overall_fp_increase_max"]),
        "duplicates": int(c["duplicates"])
        <= int(b["duplicates"]) + int(contract["duplicate_increase_max"]),
        "wrong_direction": int(c["wrong_direction"])
        <= int(b["wrong_direction"]) + int(contract["wrong_direction_increase_max"]),
        "overall_tp": int(cc["tp"])
        >= int(bc["tp"]) - int(contract["overall_tp_regression_max"]),
        "overall_error_reduction": (
            int(bc["fp"]) + int(bc["fn"]) - int(cc["fp"]) - int(cc["fn"])
        ) >= int(contract["overall_error_reduction_min"]),
        "handoff_tp_gain": int(ch["tp"])
        >= int(bh["tp"]) + int(contract["handoff_tp_gain_min"]),
        "handoff_fp": int(ch["fp"])
        <= int(bh["fp"]) + int(contract["handoff_fp_increase_max"]),
        "handoff_duplicates": int(candidate["handoff"]["duplicates"])
        <= int(baseline["handoff"]["duplicates"]) + int(contract["handoff_duplicate_increase_max"]),
        "handoff_wrong_direction": int(candidate["handoff"]["wrong_direction"])
        <= int(baseline["handoff"]["wrong_direction"]) + int(contract["handoff_wrong_direction_increase_max"]),
        "broad_tp": int(candidate["broad"]["confusion"]["tp"])
        >= int(baseline["broad"]["confusion"]["tp"]) - int(contract["broad_tp_regression_max"]),
        "broad_fp": int(candidate["broad"]["confusion"]["fp"])
        <= int(baseline["broad"]["confusion"]["fp"]) + int(contract["broad_fp_increase_max"]),
        "broad_duplicates": int(candidate["broad"]["duplicates"])
        <= int(baseline["broad"]["duplicates"]) + int(contract["broad_duplicate_increase_max"]),
        "broad_wrong_direction": int(candidate["broad"]["wrong_direction"])
        <= int(baseline["broad"]["wrong_direction"]) + int(contract["broad_wrong_direction_increase_max"]),
        "decoy_fp": int(cd["fp"])
        <= int(bd["fp"]) + int(contract["decoy_fp_increase_max"]),
        "decoy_duplicates": int(candidate["decoy"]["duplicates"])
        <= int(baseline["decoy"]["duplicates"]) + int(contract["decoy_duplicate_increase_max"]),
        "decoy_wrong_direction": int(candidate["decoy"]["wrong_direction"])
        <= int(baseline["decoy"]["wrong_direction"]) + int(contract["decoy_wrong_direction_increase_max"]),
    }
    arm_gains: dict[str, int] = {}
    for arm in sorted(baseline["handoff_arms"]):
        base_tp = int(baseline["handoff_arms"][arm]["confusion"]["tp"])
        candidate_tp = int(candidate["handoff_arms"][arm]["confusion"]["tp"])
        gain = candidate_tp - base_tp
        arm_gains[arm] = gain
        checks[f"handoff_arm_{arm}_tp_gain"] = gain >= int(
            contract["handoff_each_arm_tp_gain_min"]
        )
        checks[f"handoff_arm_{arm}_fp"] = int(
            candidate["handoff_arms"][arm]["confusion"]["fp"]
        ) <= int(baseline["handoff_arms"][arm]["confusion"]["fp"])
    for family in (
        "archive_failure",
        "continuous_stream",
        "crowded",
        "dense_crowd",
        "local_multiplicity",
        "mirrored_crowded",
        "multi_crossing",
        "ordinary",
        "reverse_edge_negative",
        "slow_out_and_back",
        "tangential_edge_transfer",
    ):
        if family not in baseline["broad"].get("by_family", {}):
            continue
        checks[f"broad_{family}_error"] = _family_error(
            candidate["broad"], family
        ) <= _family_error(baseline["broad"], family) + int(
            contract["broad_family_error_increase_max"]
        )
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "handoff_arm_tp_gain": arm_gains,
        "overall_error_reduction": int(bc["fp"]) + int(bc["fn"]) - int(cc["fp"]) - int(cc["fn"]),
        "handoff_tp_gain": int(ch["tp"]) - int(bh["tp"]),
    }


def _technical_smoke() -> dict[str, Any]:
    source, metadata, digest = _source_model()
    if digest != sha256_file(SOURCE):
        raise RuntimeError("P065 digest mismatch")
    steps = 5
    generator = torch.Generator().manual_seed(2026131490)
    people = torch.randn(
        1,
        steps,
        len(live.CAMERA_ROLES),
        live.MAX_PEOPLE,
        live.PERSON_DIM,
        generator=generator,
    )
    mask = torch.rand(
        1,
        steps,
        len(live.CAMERA_ROLES),
        live.MAX_PEOPLE,
        generator=generator,
    ) > 0.5
    camera = torch.randn(
        1, steps, len(live.CAMERA_ROLES), live.CAMERA_META_DIM, generator=generator
    )
    with torch.inference_mode():
        hidden = source.exit_expert._forward_hidden(people, mask, camera)
        logits = source(people, mask, camera, None)
    if hidden.shape[-1] != 96:
        raise RuntimeError(f"P065 hidden dimension changed: {hidden.shape}")
    if logits.shape[-2:] != (len(live.DIRECTIONS), len(live.EVENT_LANES)):
        raise RuntimeError(f"P065 output shape changed: {logits.shape}")
    return {
        "p065_hidden_dim": int(hidden.shape[-1]),
        "verifier_parameters": 97,
        "candidate_max_age_ms": float(PROTOCOL["candidate_max_age_ms"]),
        "rescue_score_policy": "accepted verifier logit is the primary-exit logit floor; no separate amplitude parameter",
        "p065_weights_trainable": False,
        "identity_features_used": False,
        "technical_seed": 2026131490,
    }


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("hidden verifier trial artifacts already exist")
    information = json.loads(INFORMATION.read_text(encoding="utf-8"))
    if information.get("decision") != "supports_fresh_candidate_hidden_verifier_trial":
        raise RuntimeError("hidden verifier information result no longer authorizes trial")
    invalidation = json.loads(INVALIDATION.read_text(encoding="utf-8"))
    if invalidation.get("decision") != "invalid_before_independent_dev":
        raise RuntimeError("hidden verifier v1 was not invalidated as required for v2")
    source, metadata, digest = _source_model()
    payload = {
        "schema_version": 1,
        "kind": "passage_handoff_candidate_hidden_verifier_v2_freeze",
        "date": "2026-11-08",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": (
            "Can a training-calibrated linear readout of frozen P065's 96-D exit hidden state, "
            "evaluated only at causal subthreshold handoff candidates, recover missed exits "
            "through the unchanged decoder/settlement with zero synthetic safety regression?"
        ),
        "protocol": PROTOCOL,
        "train_population_gate": TRAIN_POPULATION_GATE,
        "validation_gate": VALIDATION_GATE,
        "independent_dev_gate": INDEPENDENT_DEV_GATE,
        "candidate_definition": {
            "outside_birth_tick": True,
            "recent_inside_loss_max_age_ms": PROTOCOL["candidate_max_age_ms"],
            "requires_no_recent_P065_exit_threshold_crossing": True,
            "features": "frozen P065 exit_expert final 96-D causal hidden state",
            "identity_features": False,
            "broad_candidates_near_physical_exit_truth": "excluded from verifier fitting only; still scored at runtime and covered by event-level gates",
        },
        "classifier_selection": (
            "Fit one preseeded Linear(96,1) on fresh synthetic training only. Require strict "
            "train separation, then select the logit cutoff at the midpoint between the "
            "minimum positive and maximum negative training logits. Freeze classifier, "
            "normalization and cutoff before validation generation."
        ),
        "rescue_policy": (
            "For an accepted runtime candidate only, raise the P065 primary-exit logit "
            "to at least the verifier's own logit. "
            "Do not modify entry, overflow, other ticks, decoder thresholds, prominence or settlement."
        ),
        "technical_smoke": _technical_smoke(),
        "source_p065": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": digest,
        },
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
        "evidence": {
            "information_probe": {
                "path": str(INFORMATION.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(INFORMATION),
            },
            "fresh_field_census": {
                "path": str(FRESH_FIELD.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(FRESH_FIELD),
                "role": "trial selection only; no threshold, model or gate parameter selected from real data",
            },
            "v1_stream_alias_invalidation": {
                "path": str(INVALIDATION.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(INVALIDATION),
                "role": "authorizes only the stream-identity fix and fresh-seed rerun; no v1 validation tuning",
            },
        },
        "runtime_owner_sources": source_bindings(scored_runtime_only=True),
        "local_source_hashes": _local_source_hashes(),
        "reviewed_real_used_for_trial_selection": True,
        "reviewed_real_used_for_parameter_or_gate_selection": False,
        "synthetic_training_selection_only": True,
        "production_action": "none_P065_retained",
        "helper_sha256": _portable_sha256(Path(__file__)),
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen.get("helper_sha256") != _portable_sha256(Path(__file__)):
        raise RuntimeError("hidden verifier helper changed after freeze")
    if frozen.get("protocol") != PROTOCOL:
        raise RuntimeError("hidden verifier protocol changed after freeze")
    if frozen.get("validation_gate") != VALIDATION_GATE or frozen.get("independent_dev_gate") != INDEPENDENT_DEV_GATE:
        raise RuntimeError("hidden verifier gates changed after freeze")
    if frozen.get("runtime_owner_sources") != source_bindings(scored_runtime_only=True):
        raise RuntimeError("hidden verifier runtime sources changed")
    if frozen.get("local_source_hashes") != _local_source_hashes():
        raise RuntimeError("hidden verifier local sources changed")
    if frozen.get("source_p065", {}).get("sha256") != sha256_file(SOURCE):
        raise RuntimeError("hidden verifier P065 changed")
    for name, path in (
        ("information_probe", INFORMATION),
        ("fresh_field_census", FRESH_FIELD),
        ("v1_stream_alias_invalidation", INVALIDATION),
    ):
        if frozen.get("evidence", {}).get(name, {}).get("sha256") != sha256_file(path):
            raise RuntimeError(f"hidden verifier evidence changed: {name}")
    return frozen


def _save_state(
    state: Mapping[str, torch.Tensor],
    train_metrics: Mapping[str, Any],
    source_digest: str,
) -> str:
    SELECTED_STATE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": "passage_handoff_candidate_hidden_verifier_v2_selected_state",
            "source_p065_sha256": source_digest,
            "protocol": PROTOCOL,
            "state": {key: value.detach().cpu().clone() for key, value in state.items()},
            "train_metrics": dict(train_metrics),
            "helper_sha256": _portable_sha256(Path(__file__)),
        },
        SELECTED_STATE,
    )
    return sha256_file(SELECTED_STATE)


def _evaluate_split(
    split_name: str,
    seed: int,
    config: Mapping[str, Any],
    state: Mapping[str, torch.Tensor],
    *,
    source: live.SceneCrossingDirectionalModel,
    thresholds: tuple[tuple[float, float], ...],
    prominence: float,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    broad, gap, decoy, _patterns, gap_by_arm = population._build_split(
        split_name, seed, config
    )
    examples = [*broad, *gap, *decoy]
    records, tensors = _candidate_records(
        examples, source, thresholds, device=device
    )
    baseline_logits = [tensors[str(example.world_id)][0] for example in examples]
    candidate_logits, candidate_stats = _apply_verifier(
        examples,
        records,
        tensors,
        state,
        thresholds=thresholds,
        prominence=prominence,
    )
    baseline = _bundle(
        broad,
        gap,
        decoy,
        gap_by_arm,
        baseline_logits,
        thresholds=thresholds,
        prominence=prominence,
    )
    candidate = _bundle(
        broad,
        gap,
        decoy,
        gap_by_arm,
        candidate_logits,
        thresholds=thresholds,
        prominence=prominence,
    )
    candidate_stats["population"] = _population(records)
    return baseline, candidate, candidate_stats


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("hidden verifier fresh artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("hidden verifier trial requires CUDA")
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="handoff-candidate-hidden-verifier-v2"):
        _write_state("building_train")
        broad, gap, decoy, _patterns, _gap_by_arm = population._build_split(
            "hidden-verifier-v2-train",
            int(PROTOCOL["train_seed"]),
            PROTOCOL["train"],
        )
        _require_freeze()
        source, metadata, source_digest = _source_model()
        thresholds = tuple(
            tuple(float(value) for value in row) for row in metadata["thresholds"]
        )
        prominence = float(metadata["architecture"]["peak_prominence"])
        train_examples = [*broad, *gap, *decoy]
        train_records, _train_tensors = _candidate_records(
            train_examples, source, thresholds, device=device
        )
        state, train_metrics = _fit_training_only(
            train_records, seed=int(PROTOCOL["model_seed"])
        )
        selected_sha = _save_state(state, train_metrics, source_digest)
        _write_state(
            "classifier_frozen_before_validation",
            train_worlds=len(train_examples),
            train_candidate_population=_population(train_records),
            train_metrics=train_metrics,
            selected_state_sha256=selected_sha,
        )
        _require_freeze()

        _write_state(
            "building_validation",
            train_worlds=len(train_examples),
            selected_state_sha256=selected_sha,
        )
        validation_baseline, validation_candidate, validation_candidate_stats = _evaluate_split(
            "hidden-verifier-v2-validation",
            int(PROTOCOL["validation_seed"]),
            PROTOCOL["validation"],
            state,
            source=source,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        _require_freeze()
        validation_gate = _gate(
            validation_baseline,
            validation_candidate,
            validation_candidate_stats,
            contract=VALIDATION_GATE,
        )
        common = {
            "schema_version": 1,
            "kind": "passage_handoff_candidate_hidden_verifier_v2_result",
            "date": "2026-11-08",
            "train_candidate_population": _population(train_records),
            "train_metrics": train_metrics,
            "selected_state": {
                "path": str(SELECTED_STATE.relative_to(ROOT)).replace("\\", "/"),
                "sha256": selected_sha,
            },
            "validation_candidate_stats": validation_candidate_stats,
            "validation_baseline": validation_baseline,
            "validation_candidate": validation_candidate,
            "validation_gate": validation_gate,
            "technical_smoke": frozen["technical_smoke"],
            "reviewed_real_used": False,
            "synthetic_only": True,
            "production_action": "none_P065_retained",
            "helper_sha256": _portable_sha256(Path(__file__)),
        }
        if not validation_gate["pass"]:
            result = {
                **common,
                "decision": "reject_before_independent_dev",
                "independent_dev_generated": False,
                "seed_disposition": (
                    "train/validation/model seeds consumed; independent-dev seed remains unopened"
                ),
            }
            _write_json(RESULT, result)
            _write_state("completed", decision=result["decision"])
            return result

        _write_state(
            "building_independent_dev",
            selected_state_sha256=selected_sha,
            validation_gate=validation_gate,
        )
        independent_baseline, independent_candidate, independent_candidate_stats = _evaluate_split(
            "hidden-verifier-v2-independent-dev",
            int(PROTOCOL["independent_dev_seed"]),
            PROTOCOL["independent_dev"],
            state,
            source=source,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        _require_freeze()
        acceptance = _gate(
            independent_baseline,
            independent_candidate,
            independent_candidate_stats,
            contract=INDEPENDENT_DEV_GATE,
        )
        branch_payload = None
        if acceptance["pass"]:
            torch.save(
                {
                    "kind": "passage_handoff_candidate_hidden_verifier_v2_branch",
                    "source_p065_sha256": source_digest,
                    "protocol": PROTOCOL,
                    "selected_state_sha256": selected_sha,
                    "state": {key: value.detach().cpu().clone() for key, value in state.items()},
                    "rescue_policy": frozen["rescue_policy"],
                    "helper_sha256": _portable_sha256(Path(__file__)),
                },
                BRANCH,
            )
            branch_payload = {
                "path": str(BRANCH.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(BRANCH),
            }
        result = {
            **common,
            "decision": (
                "integrate_runtime_and_freeze_before_reviewed_real"
                if acceptance["pass"]
                else "reject_before_reviewed_real"
            ),
            "independent_dev_candidate_stats": independent_candidate_stats,
            "independent_dev_baseline": independent_baseline,
            "independent_dev_candidate": independent_candidate,
            "synthetic_acceptance": acceptance,
            "branch": branch_payload,
            "seed_disposition": "train/validation/independent-dev/model seeds consumed; do not reuse",
        }
        _write_json(RESULT, result)
        _write_state("completed", decision=result["decision"])
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    payload = freeze() if args.freeze else run()
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
