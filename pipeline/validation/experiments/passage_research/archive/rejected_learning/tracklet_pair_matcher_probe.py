"""Fixed first screen for a learned two-camera tracklet-pair scorer.

The probe reuses already-spent synthetic runtime reports. It does not
regenerate detector/tracker streams and never reads the active prospective
cohort. The learned component scores only causal completed outside/inside
tracklet pairs; the existing passage grammar still owns event semantics.

There is no threshold sweep. One small model is trained once, then compared
with V32 and the simpler explicit-tracklet transfer on fixed spent holdouts,
including the Market lookalike stress set.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from pipeline.validation.experiments.passage_research.archive.rejected_learning.scene_temporal_factorized_probe import (
    _hybrid_summary,
    _recovered_reference_misses,
    _reference_summary,
    _rescue_diagnostics,
)
from pipeline.validation.experiments.passage_research.archive.rejected_learning.explicit_tracklet_transfer_probe import (
    _predict as _predict_explicit,
)
from pipeline.validation.experiments.passage_research.archive.rejected_learning.scene_temporal_passage import (
    _appearance_gallery_score,
    build_world_snapshots,
    explicit_tracklet_transfers,
    score_world_predictions,
    summarize_world_scores,
    truth_observability,
)
from pipeline.validation.experiments.passage_research.archive.rejected_learning.tracklet_pair_matcher import (
    APPEARANCE_TOP_K,
    ScoredTrackletPair,
    TrackletPairExample,
    TrackletPairScorer,
    causal_tracklet_pair_candidates,
    collate_pair_examples,
    first_observable_pair_supervision,
    move_pair_batch,
    pair_logits,
    score_snapshot_pairs,
    scored_pairs_to_transfers,
)


ROOT = Path(__file__).resolve().parents[4]
CACHE_DIR = ROOT / "output/experiments/passage_research/scene_temporal_passage_v2/runtime_cache"
OUTPUT_DIR = ROOT / "output/experiments/passage_research/tracklet_pair_matcher_v1"
CHECKPOINT = OUTPUT_DIR / "pair_scorer.pt"
REPORT = OUTPUT_DIR / "screen.json"

EPOCHS = 24
BATCH_SIZE = 64
LEARNING_RATE = 5e-4
RANDOM_SEED = 8831

TRAIN_CACHE_SPECS = (
    ("crowded", "scene_proposal_scale_train_crowded_v1-calibrated_v2-production-d71b12e734a65b3e.json.gz", "scene_proposal_scale_train_crowded_v1", 360, 2026091401),
    ("slow_passage", "scene_proposal_scale_train_slow_v1-calibrated_v2-production-8a5484086a5c5390.json.gz", "scene_proposal_scale_train_slow_v1", 60, 2026091402),
    ("reverse_edge_negative", "scene_proposal_scale_train_reverse_negative_v1-calibrated_v2-production-186d7b6e2973c61e.json.gz", "scene_proposal_scale_train_reverse_negative_v1", 60, 2026091403),
)

HOLDOUT_CACHE_SPECS = (
    ("fresh_crowded_geometry", "scene_proposal_scale_holdout_crowded_v1-calibrated_v2-production-94eb277f4687a4e4.json.gz", "scene_proposal_scale_holdout_crowded_v1", 90, 2026091501),
    ("fresh_slow_geometry", "scene_proposal_scale_holdout_slow_v1-calibrated_v2-production-18394af4d1e08b3e.json.gz", "scene_proposal_scale_holdout_slow_v1", 48, 2026091502),
    ("fresh_reverse_edge_negative", "scene_proposal_scale_holdout_reverse_negative_v1-calibrated_v2-production-2eb4af98608291e3.json.gz", "scene_proposal_scale_holdout_reverse_negative_v1", 48, 2026091503),
    ("market_lookalike_stress", "causal_identity_side_lookalike_v1-calibrated_v2-production-3642bece7d40c4b9.json.gz", "causal_identity_side_lookalike_v1", 48, 2026091304),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_spent_cache(spec: tuple[str, str, str, int, int]) -> tuple[dict[str, Any], dict[str, Any]]:
    name, filename, split_name, worlds, seed = spec
    path = CACHE_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"required spent cache is missing; do not regenerate silently: {path}")
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        report = json.load(handle)
    split = dict(report.get("split") or {})
    expected = {"name": split_name, "requested_count": worlds, "base_seed": seed}
    actual = {key: split.get(key) for key in expected}
    if actual != expected:
        raise RuntimeError(f"spent cache provenance mismatch for {filename}: {actual} != {expected}")
    if report.get("observation_stress") != "calibrated_v2":
        raise RuntimeError(f"unexpected observation stress in {filename}")
    if report.get("camera_uncertainty") != "sensitivity_v1":
        raise RuntimeError(f"unexpected camera uncertainty in {filename}")
    return report, {
        "name": name,
        "path": str(path.relative_to(ROOT)),
        "sha256": _sha256(path),
        "split": expected,
    }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _training_examples(
    reports: Sequence[Mapping[str, Any]],
) -> tuple[list[TrackletPairExample], dict[str, int]]:
    examples: list[TrackletPairExample] = []
    counts = {
        "worlds": 0,
        "truth": 0,
        "supervised_truth": 0,
        "positive_examples": 0,
        "negative_examples": 0,
        "positive_snapshots": 0,
        "negative_snapshots": 0,
    }
    for report in reports:
        for result in report["runtime_results"]:
            supervision = first_observable_pair_supervision(result)
            examples.extend(supervision.examples)
            counts["worlds"] += 1
            counts["truth"] += supervision.truth_count
            counts["supervised_truth"] += supervision.supervised_truth_count
            counts["positive_examples"] += supervision.positive_examples
            counts["negative_examples"] += supervision.negative_examples
            counts["positive_snapshots"] += supervision.positive_snapshots
            counts["negative_snapshots"] += supervision.negative_snapshots
    if not examples or counts["positive_examples"] == 0 or counts["negative_examples"] == 0:
        raise RuntimeError(f"pair training set is degenerate: {counts}")
    return examples, counts


def _train(
    examples: Sequence[TrackletPairExample],
    *,
    device: torch.device,
) -> tuple[TrackletPairScorer, dict[str, Any]]:
    model = TrackletPairScorer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    positive = sum(example.label for example in examples)
    negative = len(examples) - positive
    class_weights = torch.tensor([1.0, negative / positive], dtype=torch.float32, device=device)
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    history: list[dict[str, float]] = []

    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(examples), generator=generator).tolist()
        total_loss = 0.0
        total_correct = 0
        total_items = 0
        for start in range(0, len(order), BATCH_SIZE):
            selected = [examples[index] for index in order[start : start + BATCH_SIZE]]
            batch = move_pair_batch(collate_pair_examples(selected), device)
            logits = pair_logits(model, batch)
            loss = F.cross_entropy(logits, batch["labels"], weight=class_weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(selected)
            total_correct += int((logits.argmax(dim=-1) == batch["labels"]).sum())
            total_items += len(selected)
        row = {
            "epoch": float(epoch + 1),
            "loss": total_loss / total_items,
            "accuracy": total_correct / total_items,
        }
        history.append(row)
        if epoch in {0, EPOCHS - 1} or (epoch + 1) % 6 == 0:
            print(
                f"epoch {epoch + 1:02d}/{EPOCHS} loss={row['loss']:.4f} accuracy={row['accuracy']:.4f}",
                flush=True,
            )

    model.eval()
    return model, {
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "random_seed": RANDOM_SEED,
        "class_weights": [float(value) for value in class_weights.detach().cpu()],
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "history": history,
    }


def _predict_learned(
    model: TrackletPairScorer,
    report: Mapping[str, Any],
    *,
    device: torch.device,
) -> tuple[dict[str, Any], list[list[dict[str, Any]]], list[dict[str, Any]]]:
    predictions_by_world: list[list[dict[str, Any]]] = []
    world_scores: list[dict[str, Any]] = []
    observability = []
    for result in report["runtime_results"]:
        consumed_tracks: set[tuple[str, int]] = set()
        emitted: list[dict[str, Any]] = []
        for snapshot in build_world_snapshots(result, training=False):
            scored = score_snapshot_pairs(model, snapshot, device=device)
            for event in scored_pairs_to_transfers(snapshot, scored):
                source = tuple(event["source_track_key"])
                arrival = tuple(event["arrival_track_key"])
                if source in consumed_tracks or arrival in consumed_tracks:
                    continue
                consumed_tracks.add(source)
                consumed_tracks.add(arrival)
                emitted.append(event)
        predictions_by_world.append(emitted)
        world_scores.append(score_world_predictions(result, emitted))
        observability.extend(truth_observability(result))
    return summarize_world_scores(world_scores, observability), predictions_by_world, world_scores


def _suite_result(
    *,
    name: str,
    report: Mapping[str, Any],
    cache_provenance: Mapping[str, Any],
    model: TrackletPairScorer,
    device: torch.device,
) -> dict[str, Any]:
    reference = _reference_summary(report)
    explicit_standalone, explicit_predictions = _predict_explicit(report)
    explicit_hybrid, explicit_hybrid_world_scores, explicit_flow = _hybrid_summary(
        report, explicit_predictions
    )
    learned_standalone, learned_predictions, learned_world_scores = _predict_learned(
        model, report, device=device
    )
    learned_hybrid, learned_hybrid_world_scores, learned_flow = _hybrid_summary(
        report, learned_predictions
    )
    return {
        "name": name,
        "cache": dict(cache_provenance),
        "reference": reference,
        "explicit": {
            "standalone": explicit_standalone,
            "hybrid": explicit_hybrid,
            "hybrid_reference_miss_recovery": _recovered_reference_misses(
                report, explicit_hybrid_world_scores
            ),
            "incremental_false_events": int(explicit_hybrid["false_events"])
            - int(reference["false_events"]),
            "flow": explicit_flow,
        },
        "learned": {
            "standalone": learned_standalone,
            "hybrid": learned_hybrid,
            "hybrid_reference_miss_recovery": _recovered_reference_misses(
                report, learned_hybrid_world_scores
            ),
            "incremental_false_events": int(learned_hybrid["false_events"])
            - int(reference["false_events"]),
            "flow": learned_flow,
            "rescue_diagnostics": _rescue_diagnostics(report, learned_hybrid_world_scores),
            "standalone_world_scores": learned_world_scores,
        },
    }


def main() -> None:
    _seed_everything(RANDOM_SEED)
    torch.set_num_threads(min(2, max(1, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_reports = []
    train_provenance = []
    for spec in TRAIN_CACHE_SPECS:
        report, provenance = _load_spent_cache(spec)
        train_reports.append(report)
        train_provenance.append(provenance)
    examples, supervision = _training_examples(train_reports)
    print(f"training supervision: {json.dumps(supervision, sort_keys=True)}", flush=True)
    model, training = _train(examples, device=device)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": 1,
            "model": model.state_dict(),
            "training": training,
            "supervision": supervision,
            "train_caches": train_provenance,
        },
        CHECKPOINT,
    )

    suites = []
    for spec in HOLDOUT_CACHE_SPECS:
        report, provenance = _load_spent_cache(spec)
        name = str(provenance["name"])
        print(f"evaluating {name}", flush=True)
        suites.append(
            _suite_result(
                name=name,
                report=report,
                cache_provenance=provenance,
                model=model,
                device=device,
            )
        )

    by_name = {item["name"]: item for item in suites}
    crowded = by_name["fresh_crowded_geometry"]
    slow = by_name["fresh_slow_geometry"]
    reverse = by_name["fresh_reverse_edge_negative"]
    lookalike = by_name["market_lookalike_stress"]
    learned_recovered = sum(
        int(item["learned"]["hybrid_reference_miss_recovery"]["recovered"])
        for item in (crowded, slow)
    )
    explicit_recovered = sum(
        int(item["explicit"]["hybrid_reference_miss_recovery"]["recovered"])
        for item in (crowded, slow)
    )
    checks = {
        "zero_wrong_actor_pairs_crowded": int(crowded["learned"]["standalone"]["wrong_actor_pair_events"]) == 0,
        "zero_wrong_actor_pairs_slow": int(slow["learned"]["standalone"]["wrong_actor_pair_events"]) == 0,
        "zero_wrong_actor_pairs_reverse_negative": int(reverse["learned"]["standalone"]["wrong_actor_pair_events"]) == 0,
        "zero_wrong_actor_pairs_market_lookalike": int(lookalike["learned"]["standalone"]["wrong_actor_pair_events"]) == 0,
        "zero_incremental_false_crowded": int(crowded["learned"]["incremental_false_events"]) <= 0,
        "zero_incremental_false_slow": int(slow["learned"]["incremental_false_events"]) <= 0,
        "zero_reverse_negative_events": int(reverse["learned"]["standalone"]["false_events"]) == 0,
        "beats_explicit_recovery_on_positive_holdouts": learned_recovered > explicit_recovered,
    }
    hard_safety = all(
        value
        for key, value in checks.items()
        if key.startswith("zero_wrong_actor") or key.startswith("zero_incremental_false") or key == "zero_reverse_negative_events"
    )
    decision = (
        "promising_for_scale"
        if all(checks.values())
        else "kill_wrong_person_or_false_event" if not hard_safety else "do_not_scale_no_recall_gain"
    )
    output = {
        "schema_version": 1,
        "purpose": "fixed first screen of a learned causal two-camera tracklet-pair compatibility scorer",
        "decision": decision,
        "checks": checks,
        "comparison": {
            "learned_recovered_reference_misses_crowded_plus_slow": learned_recovered,
            "explicit_recovered_reference_misses_crowded_plus_slow": explicit_recovered,
        },
        "architecture": {
            "model": "shared GRU local-track history encoder plus pair MLP",
            "parameter_count": training["parameter_count"],
            "appearance_input": "PersonViT gallery similarity summaries only; no raw 384-D embedding enters the learned head",
            "event_owner": "existing causal completed-tracklet passage grammar",
            "acceptance": "positive class only, with exact-one-positive-partner on both local tracks; ambiguity abstains",
            "new_fitted_decision_threshold": False,
        },
        "supervision": supervision,
        "training": training,
        "train_caches": train_provenance,
        "holdout_suites": suites,
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": _sha256(CHECKPOINT),
    }
    REPORT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "decision": decision,
                "checks": checks,
                "comparison": output["comparison"],
                "suites": [
                    {
                        "name": item["name"],
                        "reference": item["reference"],
                        "explicit": {
                            "standalone": item["explicit"]["standalone"],
                            "hybrid": item["explicit"]["hybrid"],
                            "recovery": item["explicit"]["hybrid_reference_miss_recovery"],
                        },
                        "learned": {
                            "standalone": item["learned"]["standalone"],
                            "hybrid": item["learned"]["hybrid"],
                            "recovery": item["learned"]["hybrid_reference_miss_recovery"],
                        },
                    }
                    for item in suites
                ],
                "report": str(REPORT.relative_to(ROOT)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
