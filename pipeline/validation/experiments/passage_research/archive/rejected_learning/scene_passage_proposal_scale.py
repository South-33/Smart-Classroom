"""Scaled screen for the factorized pre-endpoint passage rescue.

The learned component predicts only passage existence and approximate time.
Cross-camera actor linkage uses the frozen V30/V32 PersonViT gallery rule and
direction comes from the matched tracklets' camera-time order.

Training deliberately mixes ordinary crowded interactions, slow passages, and
hard no-passage edge-linger scenes under calibrated observation failures and a
per-world camera-geometry sensitivity envelope.  The active prospective cohort
is not read by this module.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from pipeline.validation.experiments.passage_research.archive.rejected_learning.scene_temporal_factorized_probe import (
    PAIRING_MATCH_THRESHOLD,
    PAIRING_TOP_K,
    _hybrid_summary,
    _recovered_reference_misses,
    _reference_summary,
    _rescue_diagnostics,
)
from pipeline.validation.experiments.passage_research.archive.rejected_learning.scene_temporal_passage import (
    ScenePassageProposal,
    SceneSnapshot,
    build_world_snapshots,
    collate_snapshots,
    decode_proposal_batch,
    deduplicate_passage_hypotheses,
    deduplicate_predictions,
    move_batch,
    pair_passage_hypotheses_directionless,
    passage_proposal_loss,
    score_world_predictions,
    summarize_world_scores,
    truth_observability,
)
from pipeline.validation.experiments.passage_research.archive.rejected_learning.scene_temporal_passage_probe import (
    HOLDOUT_APPEARANCE,
    TRAIN_APPEARANCE,
    _compact_runtime_provenance,
    _runtime_report,
    _sha256,
)


ROOT = Path(__file__).resolve().parents[4]
OUTPUT_DIR = ROOT / "output/experiments/passage_research/scene_passage_proposal_scale_v1"
CHECKPOINT = OUTPUT_DIR / "proposal_model.pt"
REPORT = OUTPUT_DIR / "scale_report.json"
MARKET_5FRAME = (
    ROOT / "output/experiments/passage_research/personvit_market_transfer128_embeddings.npz"
)

EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 3e-4
RANDOM_SEED = 7719

TRAIN_SUITES = (
    {
        "name": "crowded",
        "split": "scene_proposal_scale_train_crowded_v1",
        "count": 360,
        "seed": 2026091401,
        "generator": "generate_crowded_worlds",
    },
    {
        "name": "slow_passage",
        "split": "scene_proposal_scale_train_slow_v1",
        "count": 60,
        "seed": 2026091402,
        "generator": "generate_slow_passage_worlds",
    },
    {
        "name": "reverse_edge_negative",
        "split": "scene_proposal_scale_train_reverse_negative_v1",
        "count": 60,
        "seed": 2026091403,
        "generator": "generate_reverse_edge_linger_worlds",
    },
)

HOLDOUT_SUITES = (
    {
        "name": "fresh_crowded_geometry",
        "split": "scene_proposal_scale_holdout_crowded_v1",
        "count": 90,
        "seed": 2026091501,
        "generator": "generate_crowded_worlds",
        "appearance": HOLDOUT_APPEARANCE,
    },
    {
        "name": "fresh_slow_geometry",
        "split": "scene_proposal_scale_holdout_slow_v1",
        "count": 48,
        "seed": 2026091502,
        "generator": "generate_slow_passage_worlds",
        "appearance": MARKET_5FRAME,
    },
    {
        "name": "fresh_reverse_edge_negative",
        "split": "scene_proposal_scale_holdout_reverse_negative_v1",
        "count": 48,
        "seed": 2026091503,
        "generator": "generate_reverse_edge_linger_worlds",
        "appearance": MARKET_5FRAME,
    },
)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _training_snapshots(reports: Sequence[Mapping[str, Any]]) -> list[SceneSnapshot]:
    snapshots: list[SceneSnapshot] = []
    for report in reports:
        for result in report["runtime_results"]:
            snapshots.extend(build_world_snapshots(result, training=True))
    return snapshots


def _train(reports: Sequence[Mapping[str, Any]], *, device: torch.device) -> tuple[ScenePassageProposal, dict[str, Any]]:
    _seed_everything(RANDOM_SEED)
    snapshots = _training_snapshots(reports)
    positive = sum(bool(item.passage_target_times_ms) for item in snapshots)
    model = ScenePassageProposal().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    trace: list[dict[str, float]] = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(snapshots), generator=generator).tolist()
        running = 0.0
        batches = 0
        for start in range(0, len(order), BATCH_SIZE):
            items = [snapshots[index] for index in order[start : start + BATCH_SIZE]]
            batch = move_batch(collate_snapshots(items), device)
            prediction = model(
                batch["features"], batch["lengths"], batch["roles"], batch["meta"]
            )
            loss, _parts = passage_proposal_loss(prediction, items)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            running += float(loss.detach())
            batches += 1
        mean_loss = running / max(1, batches)
        if epoch == 1 or epoch % 4 == 0 or epoch == EPOCHS:
            trace.append({"epoch": float(epoch), "loss": mean_loss})
            print(f"epoch {epoch:02d}/{EPOCHS} loss={mean_loss:.4f}", flush=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "architecture": "geometry-history GRU64 + scene transformer + 4 binary passage queries",
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "training": {
                "worlds": sum(len(report["runtime_results"]) for report in reports),
                "snapshots": len(snapshots),
                "positive_snapshots": positive,
                "negative_snapshots": len(snapshots) - positive,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "seed": RANDOM_SEED,
            },
            "trace": trace,
        },
        CHECKPOINT,
    )
    return model, {
        "worlds": sum(len(report["runtime_results"]) for report in reports),
        "snapshots": len(snapshots),
        "positive_snapshots": positive,
        "negative_snapshots": len(snapshots) - positive,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trace": trace,
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": _sha256(CHECKPOINT),
    }


def _predict(
    model: ScenePassageProposal,
    report: Mapping[str, Any],
    *,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[list[dict[str, Any]]], dict[str, int]]:
    world_scores: list[dict[str, Any]] = []
    predictions_by_world: list[list[dict[str, Any]]] = []
    observability = []
    flow = {"raw": 0, "query_refractory": 0, "paired": 0, "final": 0}
    model.eval()
    for result in report["runtime_results"]:
        snapshots = build_world_snapshots(result, training=False)
        raw: list[dict[str, Any]] = []
        with torch.no_grad():
            for start in range(0, len(snapshots), 128):
                items = snapshots[start : start + 128]
                batch = move_batch(collate_snapshots(items), device)
                prediction = model(
                    batch["features"], batch["lengths"], batch["roles"], batch["meta"]
                )
                decoded = decode_proposal_batch(prediction, items)
                for offset, hypotheses in enumerate(decoded):
                    snapshot_index = start + offset
                    for hypothesis in hypotheses:
                        raw.append({**hypothesis, "_snapshot_index": snapshot_index})
        flow["raw"] += len(raw)
        hypotheses = deduplicate_passage_hypotheses(raw)
        flow["query_refractory"] += len(hypotheses)
        by_snapshot: dict[int, list[dict[str, Any]]] = {}
        for hypothesis in hypotheses:
            snapshot_index = int(hypothesis["_snapshot_index"])
            clean = {key: value for key, value in hypothesis.items() if key != "_snapshot_index"}
            by_snapshot.setdefault(snapshot_index, []).append(clean)
        paired: list[dict[str, Any]] = []
        for snapshot_index, items in sorted(by_snapshot.items()):
            paired.extend(
                pair_passage_hypotheses_directionless(
                    snapshots[snapshot_index],
                    items,
                    match_threshold=PAIRING_MATCH_THRESHOLD,
                    top_k=PAIRING_TOP_K,
                )
            )
        flow["paired"] += len(paired)
        paired = deduplicate_predictions(paired)
        flow["final"] += len(paired)
        predictions_by_world.append(paired)
        world_scores.append(score_world_predictions(result, paired))
        observability.extend(truth_observability(result))
    return (
        summarize_world_scores(world_scores, observability),
        world_scores,
        predictions_by_world,
        flow,
    )


def _runtime(spec: Mapping[str, Any], *, training: bool) -> dict[str, Any]:
    return _runtime_report(
        split=str(spec["split"]),
        count=int(spec["count"]),
        base_seed=int(spec["seed"]),
        appearance=Path(spec.get("appearance", TRAIN_APPEARANCE)),
        stress="calibrated_v2",
        ideal_local_continuity=False,
        camera_uncertainty="sensitivity_v1",
        reuse_appearance_identities=training,
        generator=str(spec["generator"]),
    )


def main() -> None:
    torch.set_num_threads(min(2, max(1, torch.get_num_threads())))
    device = torch.device("cpu")
    print("building scaled training corpora", flush=True)
    train_reports = [_runtime(spec, training=True) for spec in TRAIN_SUITES]
    print("training binary passage proposer", flush=True)
    model, training = _train(train_reports, device=device)

    suites: list[dict[str, Any]] = []
    for spec in HOLDOUT_SUITES:
        print(f"evaluating {spec['name']}", flush=True)
        runtime = _runtime(spec, training=False)
        learner, learner_world_scores, predictions, flow = _predict(
            model, runtime, device=device
        )
        hybrid, hybrid_world_scores, hybrid_flow = _hybrid_summary(runtime, predictions)
        suites.append(
            {
                "name": spec["name"],
                "generator": spec["generator"],
                "worlds": spec["count"],
                "reference": _reference_summary(runtime),
                "learner": learner,
                "hybrid": hybrid,
                "reference_miss_recovery": _recovered_reference_misses(
                    runtime, learner_world_scores
                ),
                "hybrid_reference_miss_recovery": _recovered_reference_misses(
                    runtime, hybrid_world_scores
                ),
                "rescue_diagnostics": _rescue_diagnostics(runtime, hybrid_world_scores),
                "flow": flow,
                "hybrid_flow": hybrid_flow,
                "runtime_provenance": _compact_runtime_provenance(runtime),
            }
        )

    standard = next(item for item in suites if item["name"] == "fresh_crowded_geometry")
    slow = next(item for item in suites if item["name"] == "fresh_slow_geometry")
    negative = next(item for item in suites if item["name"] == "fresh_reverse_edge_negative")
    checks = {
        "crowded_zero_false": standard["hybrid"]["false_events"] == 0,
        "crowded_zero_wrong_actor": standard["hybrid"]["wrong_actor_pair_events"] == 0,
        "crowded_not_worse_recall": standard["hybrid"]["matched_events"]
        >= standard["reference"]["matched_events"],
        "crowded_recovers_reference_miss": standard["hybrid_reference_miss_recovery"]["recovered"]
        >= 1,
        "slow_zero_false": slow["hybrid"]["false_events"] == 0,
        "slow_not_worse_recall": slow["hybrid"]["matched_events"]
        >= slow["reference"]["matched_events"],
        "negative_zero_false": negative["hybrid"]["false_events"] == 0,
    }
    report = {
        "schema_version": 1,
        "purpose": "scaled directionless pre-endpoint passage-proposal screen",
        "decision": "advance_to_spent_real_dev" if all(checks.values()) else "do_not_advance",
        "checks": checks,
        "architecture": {
            "learned": "binary scene-history passage existence + time only",
            "identity": "frozen PersonViT top-5 gallery cosine",
            "direction": "matched outside-vs-inside tracklet temporal order",
            "appearance_threshold": PAIRING_MATCH_THRESHOLD,
            "new_numeric_thresholds": False,
        },
        "training": training,
        "training_suites": [
            {
                "name": spec["name"],
                "worlds": spec["count"],
                "generator": spec["generator"],
                "camera_uncertainty": "sensitivity_v1",
                "observation_stress": "calibrated_v2",
            }
            for spec in TRAIN_SUITES
        ],
        "holdout_suites": suites,
        "calibration_basis": {
            "observation_stress": (
                "calibrated_v2 retains the saved-trace support-rate fit, difficult-confidence "
                "mixture, and <=7-frame low-confidence episode cap"
            ),
            "camera_uncertainty": (
                "sensitivity_v1 is deliberately broad and is not claimed as an installed-camera distribution"
            ),
        },
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "decision": report["decision"],
                "checks": checks,
                "training": training,
                "suites": [
                    {
                        "name": item["name"],
                        "reference": item["reference"],
                        "hybrid": item["hybrid"],
                        "recovery": item["hybrid_reference_miss_recovery"],
                    }
                    for item in suites
                ],
                "output": str(REPORT.relative_to(ROOT)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
