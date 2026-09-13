"""Paired pre-endpoint scene-history passage experiment.

The first stage is intentionally decisive rather than large.  It trains the
same 200k-parameter event-set architecture twice on identical synthetic room
trajectories:

* ideal detector observations with oracle local continuity;
* calibrated-v2 observations with production SFSORT continuity.

Both are evaluated on one fresh paired holdout, and both are compared with the
existing detector-support + settled-endpoint reference under the same
observation condition.  Only if this screen shows a useful formulation should
the dataset be scaled.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "pipeline/src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pipeline.validation.experiments.passage_research.candidate_transfer_eval import evaluate  # noqa: E402
from pipeline.validation.experiments.passage_research.archive.rejected_learning.scene_temporal_passage import (  # noqa: E402
    MAX_DECISION_DELAY_MS,
    SceneSnapshot,
    SceneTemporalPassage,
    build_world_snapshots,
    collate_snapshots,
    decode_prediction_batch,
    deduplicate_predictions,
    move_batch,
    scene_set_loss,
    score_world_predictions,
    summarize_world_scores,
    truth_observability,
)


CANDIDATE = (
    ROOT
    / "pipeline/validation/experiments/passage_research/frozen/"
    "candidate_v32_appearance_conditioned_occurrence_v1.json"
)
CONFIG = ROOT / "config.json"
TRACKER = ROOT / "pipeline/src/smartcampus/person/sfsort.yaml"
TRAIN_APPEARANCE = (
    ROOT / "output/experiments/passage_research/personvit_ilids_5frame_embeddings.npz"
)
HOLDOUT_APPEARANCE = (
    ROOT / "output/experiments/passage_research/personvit_market_v32_fresh3_192_embeddings.npz"
)
OUTPUT_DIR = ROOT / "output/experiments/passage_research/scene_temporal_passage_v2"
REPORT = OUTPUT_DIR / "paired_screen.json"
RUNTIME_CACHE = OUTPUT_DIR / "runtime_cache"

TRAIN_WORLDS = 140
HOLDOUT_WORLDS = 90
TRAIN_SEED = 2026091301
HOLDOUT_SEED = 2026091302
TRAIN_SPLIT = "scene_temporal_passage_train_v1"
HOLDOUT_SPLIT = "scene_temporal_passage_paired_holdout_v1"
EPOCHS = 32
BATCH_SIZE = 32
LEARNING_RATE = 3e-4
RANDOM_SEED = 6143


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _runtime_report(
    *,
    split: str,
    count: int,
    base_seed: int,
    appearance: Path,
    stress: str,
    ideal_local_continuity: bool,
    camera_uncertainty: str = "none",
    reuse_appearance_identities: bool = False,
    generator: str = "generate_crowded_worlds",
) -> dict[str, Any]:
    # Cache only the expensive detector/tracker/runtime world construction.
    # Downstream scene-model code intentionally does not participate in this
    # signature, otherwise harmless model/probe edits rebuild identical worlds.
    generation_source_paths = (
        ROOT / "pipeline/validation/experiments/passage_research/crowded_harness.py",
        ROOT / "pipeline/validation/experiments/passage_research/candidate_transfer_eval.py",
        ROOT / "pipeline/validation/experiments/passage_research/physical_harness.py",
        ROOT / "pipeline/validation/experiments/passage_research/research_candidate_profile.py",
        ROOT / "pipeline/src/smartcampus/passage/logic.py",
        ROOT / "pipeline/src/smartcampus/passage/v30.py",
        ROOT / "pipeline/src/smartcampus/person/sfsort_adapter.py",
        CANDIDATE,
        CONFIG,
        TRACKER,
        appearance,
    )
    signature_payload = {
        "split": split,
        "count": count,
        "base_seed": base_seed,
        "stress": stress,
        "ideal_local_continuity": ideal_local_continuity,
        "camera_uncertainty": camera_uncertainty,
        "reuse_appearance_identities": reuse_appearance_identities,
        "generator": generator,
        "sources": {
            str(path.resolve().relative_to(ROOT.resolve()))
            if path.resolve().is_relative_to(ROOT.resolve())
            else str(path.resolve()): _sha256(path)
            for path in generation_source_paths
        },
    }
    signature = hashlib.sha256(
        json.dumps(signature_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    cache_path = RUNTIME_CACHE / f"{split}-{stress}-{'oracle' if ideal_local_continuity else 'production'}-{signature}.json.gz"
    if cache_path.is_file():
        print(f"runtime cache hit: {cache_path.name}", flush=True)
        with gzip.open(cache_path, "rt", encoding="utf-8") as handle:
            return json.load(handle)

    # Migrate a compatible legacy cache when only the old cache-key plumbing
    # changed.  The candidate must be newer than every code/config input that
    # can affect world generation, and its embedded semantic provenance must
    # match this request exactly.  This avoids paying minutes to regenerate an
    # identical runtime while still refusing stale pre-change artifacts.
    expected_candidate_sha = _sha256(CANDIDATE)
    expected_appearance_sha = _sha256(appearance)
    newest_generation_input = max(path.stat().st_mtime for path in generation_source_paths)
    prefix = f"{split}-{stress}-{'oracle' if ideal_local_continuity else 'production'}-"
    for legacy_path in sorted(
        RUNTIME_CACHE.glob(f"{prefix}*.json.gz"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    ):
        if legacy_path == cache_path or legacy_path.stat().st_mtime < newest_generation_input:
            continue
        try:
            with gzip.open(legacy_path, "rt", encoding="utf-8") as handle:
                legacy = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        split_info = dict(legacy.get("split") or {})
        appearance_info = list(legacy.get("appearance_caches") or ())
        candidate_info = dict(legacy.get("candidate") or {})
        overrides = dict(legacy.get("research_overrides") or {})
        expected_tracking_mode = (
            "oracle_tracker"
            if ideal_local_continuity
            else "production_sfsort_plus_appearance_with_detector_support"
        )
        compatible = (
            split_info.get("name") == split
            and int(split_info.get("requested_count", -1)) == count
            and int(split_info.get("base_seed", -1)) == base_seed
            and split_info.get("generator") == generator
            and legacy.get("observation_stress") == stress
            and legacy.get("camera_uncertainty", "none") == camera_uncertainty
            and bool(legacy.get("reuse_appearance_identities", False))
            == reuse_appearance_identities
            and legacy.get("local_tracking_mode") == expected_tracking_mode
            and candidate_info.get("sha256") == expected_candidate_sha
            and bool(appearance_info)
            and appearance_info[0].get("sha256") == expected_appearance_sha
            and overrides.get("passage_decision_delay_ms") == MAX_DECISION_DELAY_MS
            and overrides.get("settle_all_evidence") is True
        )
        if not compatible:
            continue
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(legacy_path, cache_path)
        print(
            f"runtime cache migrated: {legacy_path.name} -> {cache_path.name}",
            flush=True,
        )
        return legacy

    report = evaluate(
        candidate_path=CANDIDATE,
        appearance_paths=[appearance],
        split=split,
        count=count,
        config_path=CONFIG,
        tracker_path=TRACKER,
        observation_stress=stress,
        base_seed=base_seed,
        capture_pair_diagnostics=True,
        support_untracked_detections=True,
        use_oracle_tracker=ideal_local_continuity,
        passage_decision_delay_ms_override=MAX_DECISION_DELAY_MS,
        passage_settle_all_evidence=True,
        include_runtime_results=True,
        generator=generator,
        camera_uncertainty=camera_uncertainty,
        reuse_appearance_identities=reuse_appearance_identities,
    )
    RUNTIME_CACHE.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache_path, "wt", encoding="utf-8", compresslevel=5) as handle:
        json.dump(report, handle, separators=(",", ":"))
    print(f"runtime cache wrote: {cache_path.name}", flush=True)
    return report


def _assert_paired_worlds(left: Mapping[str, Any], right: Mapping[str, Any]) -> None:
    left_results = list(left["runtime_results"])
    right_results = list(right["runtime_results"])
    if len(left_results) != len(right_results):
        raise RuntimeError("paired observation conditions produced different world counts")
    for first, second in zip(left_results, right_results):
        if first["world"] != second["world"] or first["truth"] != second["truth"]:
            raise RuntimeError("paired observation conditions changed trajectory or truth")


def _training_snapshots(report: Mapping[str, Any]) -> list[SceneSnapshot]:
    snapshots = [
        snapshot
        for result in report["runtime_results"]
        for snapshot in build_world_snapshots(result, training=True)
    ]
    # A truth whose source or arrival is physically absent remains visible in
    # the report, but it is not turned into a fake pointer label.  This count is
    # therefore an honest measure of how much trainable event evidence exists.
    return snapshots


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_model(
    report: Mapping[str, Any],
    *,
    device: torch.device,
    output: Path,
) -> tuple[SceneTemporalPassage, dict[str, Any]]:
    _seed_everything(RANDOM_SEED)
    snapshots = _training_snapshots(report)
    positive = sum(bool(snapshot.targets) for snapshot in snapshots)
    model = SceneTemporalPassage().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    trace: list[dict[str, float]] = []
    generator = torch.Generator().manual_seed(RANDOM_SEED)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(snapshots), generator=generator).tolist()
        running = 0.0
        batches = 0
        for start in range(0, len(order), BATCH_SIZE):
            items = [snapshots[index] for index in order[start : start + BATCH_SIZE]]
            batch = move_batch(collate_snapshots(items), device)
            prediction = model(
                batch["features"],
                batch["lengths"],
                batch["roles"],
                batch["meta"],
                batch["appearance"],
            )
            loss, _parts = scene_set_loss(prediction, items)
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

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "architecture": "gru64 + 2-layer scene transformer + 2-layer 4-query event decoder",
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "training": {
                "worlds": len(report["runtime_results"]),
                "snapshots": len(snapshots),
                "positive_snapshots": positive,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "seed": RANDOM_SEED,
            },
            "trace": trace,
        },
        output,
    )
    return model, {
        "worlds": len(report["runtime_results"]),
        "snapshots": len(snapshots),
        "positive_snapshots": positive,
        "negative_snapshots": len(snapshots) - positive,
        "trace": trace,
        "checkpoint": str(output.relative_to(ROOT)),
        "checkpoint_sha256": _sha256(output),
    }


def _predict_model(
    model: SceneTemporalPassage,
    report: Mapping[str, Any],
    *,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    snapshots: list[SceneSnapshot] = []
    owner: list[int] = []
    results = list(report["runtime_results"])
    for result_index, result in enumerate(results):
        world_snapshots = build_world_snapshots(result, training=False)
        snapshots.extend(world_snapshots)
        owner.extend([result_index] * len(world_snapshots))

    predictions_by_world: list[list[dict[str, Any]]] = [[] for _ in results]
    with torch.no_grad():
        for start in range(0, len(snapshots), 128):
            items = snapshots[start : start + 128]
            batch = move_batch(collate_snapshots(items), device)
            raw = model(
                batch["features"],
                batch["lengths"],
                batch["roles"],
                batch["meta"],
                batch["appearance"],
            )
            decoded = decode_prediction_batch(raw, items)
            for offset, events in enumerate(decoded):
                predictions_by_world[owner[start + offset]].extend(events)

    world_scores: list[dict[str, Any]] = []
    observability = []
    for result, predictions in zip(results, predictions_by_world):
        predictions = deduplicate_predictions(predictions)
        world_scores.append(score_world_predictions(result, predictions))
        observability.extend(truth_observability(result))
    return summarize_world_scores(world_scores, observability), world_scores


def _reference_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    results = list(report["runtime_results"])
    observability = [row for result in results for row in truth_observability(result)]
    observable = {
        (row.world_id, row.actor_id, row.direction, round(row.timestamp_ms, 3))
        for row in observability
        if row.pair_observable
    }
    well_observed = {
        (row.world_id, row.actor_id, row.direction, round(row.timestamp_ms, 3))
        for row in observability
        if row.well_observed
    }
    matched_keys = set()
    delays: list[float] = []
    exact = 0
    for world_score in report["world_scores"]:
        exact += int(
            len(world_score["matches"]) + len(world_score["false_events"])
            == len(world_score["matches"]) + len(world_score["misses"])
        )
        for match in world_score["matches"]:
            truth = match["truth"]
            event = match["event"]
            matched_keys.add(
                (
                    str(world_score["world_id"]),
                    str(truth["actor_id"]),
                    str(truth["direction"]),
                    round(float(truth["timestamp_ms"]), 3),
                )
            )
            context = dict(event.get("research_observable_context") or {})
            decision_ms = float(context.get("confirmation_timestamp_ms", event["timestamp_ms"]))
            delays.append(decision_ms - float(truth["timestamp_ms"]))
    score = dict(report["score"])
    return {
        **{
            key: score[key]
            for key in (
                "worlds",
                "expected_events",
                "matched_events",
                "false_events",
                "precision",
                "recall",
                "f1",
                "wrong_actor_pair_events",
            )
        },
        "event_count_exact_worlds": exact,
        "event_count_exact_rate": exact / max(1, len(report["world_scores"])),
        "observable_truth_events": len(observable),
        "observable_matched_events": len(observable & matched_keys),
        "observable_recall": len(observable & matched_keys) / max(1, len(observable)),
        "well_observed_truth_events": len(well_observed),
        "well_observed_matched_events": len(well_observed & matched_keys),
        "well_observed_recall": len(well_observed & matched_keys) / max(1, len(well_observed)),
        "unobservable_truth_events": int(score["expected_events"]) - len(observable),
        "decision_delay_ms": {
            "median": None if not delays else float(np.quantile(delays, 0.5)),
            "p90": None if not delays else float(np.quantile(delays, 0.9)),
            "p95": None if not delays else float(np.quantile(delays, 0.95)),
            "max": None if not delays else max(delays),
        },
    }


def _recovered_reference_misses(
    report: Mapping[str, Any],
    learner_world_scores: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    reference_misses = {
        (
            str(world["world_id"]),
            str(miss["actor_id"]),
            str(miss["direction"]),
            round(float(miss["timestamp_ms"]), 3),
        )
        for world in report["world_scores"]
        for miss in world["misses"]
    }
    learner_matches = {
        (
            str(world["world_id"]),
            str(match["truth"]["actor_id"]),
            str(match["truth"]["direction"]),
            round(float(match["truth"]["timestamp_ms"]), 3),
        )
        for world in learner_world_scores
        for match in world["matches"]
    }
    observability = {
        (row.world_id, row.actor_id, row.direction, round(row.timestamp_ms, 3)): row
        for result in report["runtime_results"]
        for row in truth_observability(result)
    }
    recovered = reference_misses & learner_matches
    return {
        "reference_misses": len(reference_misses),
        "recovered": len(recovered),
        "recovery_fraction": len(recovered) / max(1, len(reference_misses)),
        "reference_well_observed_misses": sum(
            bool(observability[key].well_observed) for key in reference_misses
        ),
        "recovered_well_observed": sum(
            bool(observability[key].well_observed) for key in recovered
        ),
        "reference_unobservable_misses": sum(
            not observability[key].pair_observable for key in reference_misses
        ),
        "recovered_keys": [list(key) for key in sorted(recovered)],
    }


def _compact_runtime_provenance(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "split": report["split"],
        "observation_stress": report["observation_stress"],
        "local_tracking_mode": report["local_tracking_mode"],
        "candidate": report["candidate"],
        "appearance_caches": report["appearance_caches"],
        "stream_digests": [stream["digest_sha256"] for stream in report["streams"]],
    }


def paired_screen(*, device: str) -> dict[str, Any]:
    torch.set_num_threads(min(2, max(1, torch.get_num_threads())))
    requested_device = torch.device(device)
    if requested_device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but this repo environment has CPU-only PyTorch; using CPU", flush=True)
        resolved_device = torch.device("cpu")
    else:
        resolved_device = requested_device
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("building paired training worlds", flush=True)
    ideal_train = _runtime_report(
        split=TRAIN_SPLIT,
        count=TRAIN_WORLDS,
        base_seed=TRAIN_SEED,
        appearance=TRAIN_APPEARANCE,
        stress="ideal",
        ideal_local_continuity=True,
    )
    degraded_train = _runtime_report(
        split=TRAIN_SPLIT,
        count=TRAIN_WORLDS,
        base_seed=TRAIN_SEED,
        appearance=TRAIN_APPEARANCE,
        stress="calibrated_v2",
        ideal_local_continuity=False,
    )
    _assert_paired_worlds(ideal_train, degraded_train)

    print("training ideal-history model", flush=True)
    ideal_model, ideal_training = _train_model(
        ideal_train,
        device=resolved_device,
        output=OUTPUT_DIR / "ideal_model.pt",
    )
    print("training degraded-history model", flush=True)
    degraded_model, degraded_training = _train_model(
        degraded_train,
        device=resolved_device,
        output=OUTPUT_DIR / "degraded_model.pt",
    )

    del ideal_train, degraded_train
    if resolved_device.type == "cuda":
        torch.cuda.empty_cache()

    print("building fresh paired holdout worlds", flush=True)
    ideal_holdout = _runtime_report(
        split=HOLDOUT_SPLIT,
        count=HOLDOUT_WORLDS,
        base_seed=HOLDOUT_SEED,
        appearance=HOLDOUT_APPEARANCE,
        stress="ideal",
        ideal_local_continuity=True,
    )
    degraded_holdout = _runtime_report(
        split=HOLDOUT_SPLIT,
        count=HOLDOUT_WORLDS,
        base_seed=HOLDOUT_SEED,
        appearance=HOLDOUT_APPEARANCE,
        stress="calibrated_v2",
        ideal_local_continuity=False,
    )
    _assert_paired_worlds(ideal_holdout, degraded_holdout)

    print("scoring scene-history learner", flush=True)
    ideal_learner, ideal_world_scores = _predict_model(
        ideal_model, ideal_holdout, device=resolved_device
    )
    degraded_learner, degraded_world_scores = _predict_model(
        degraded_model, degraded_holdout, device=resolved_device
    )
    ideal_reference = _reference_summary(ideal_holdout)
    degraded_reference = _reference_summary(degraded_holdout)
    degraded_recovery = _recovered_reference_misses(degraded_holdout, degraded_world_scores)

    # Preregistered architecture-screen bar.  The ideal condition asks whether
    # the formulation can work at all.  The degraded condition then asks whether
    # realistic observation loss destroys the signal and whether the new path
    # actually repairs endpoint misses without sacrificing fail-closed precision.
    criteria = {
        "ideal_observable_recall_min": 0.90,
        "ideal_precision_min": 0.98,
        "degraded_precision_min": 0.98,
        "degraded_observable_recall_min": 0.80,
        "degraded_reference_miss_recovery_min": 0.25,
    }
    checks = {
        "ideal_observable_recall": ideal_learner["observable_recall"]
        >= criteria["ideal_observable_recall_min"],
        "ideal_precision": ideal_learner["precision"] >= criteria["ideal_precision_min"],
        "degraded_precision": degraded_learner["precision"]
        >= criteria["degraded_precision_min"],
        "degraded_observable_recall": degraded_learner["observable_recall"]
        >= criteria["degraded_observable_recall_min"],
        "degraded_reference_miss_recovery": degraded_recovery["recovery_fraction"]
        >= criteria["degraded_reference_miss_recovery_min"],
    }
    decision = "scale" if all(checks.values()) else "do_not_scale"

    report = {
        "schema_version": 1,
        "purpose": "development-only paired pre-endpoint scene-history passage architecture screen",
        "architecture": {
            "model": "GRU local-track history encoder + scene transformer + four-query event-set decoder",
            "parameter_count": sum(parameter.numel() for parameter in ideal_model.parameters()),
            "inputs": (
                "normalized boxes, timestamps/deltas, detector confidence, support flag, camera role, "
                "local continuity association stage/cost/margin/reciprocity, and the existing normalized "
                "PersonViT appearance embedding"
            ),
            "excluded_inputs": [
                "synthetic actor id",
                "truth room side",
                "approach_handoff",
                "emerge_handoff",
                "handcrafted endpoint state",
                "future observations after each decision tick",
            ],
            "event_output": "set of source track, arrival track, entry/exit direction, and crossing time",
            "no_event_and_duplicates": "unused event slots are trained as no-event; excess active slots receive a duplicate-count penalty",
            "maximum_decision_delay_ms": MAX_DECISION_DELAY_MS,
        },
        "paired_design": {
            "train_worlds_per_condition": TRAIN_WORLDS,
            "holdout_worlds_per_condition": HOLDOUT_WORLDS,
            "identical_trajectory_truth_across_conditions": True,
            "ideal_condition": "ideal synthetic detector rows + oracle local track continuity; physical camera coverage/occlusion still applies",
            "degraded_condition": "calibrated_v2 synthetic observation failures + production SFSORT local continuity",
            "reference": "V32 detector support + settle-all-evidence with the same 620 ms maximum decision contract",
        },
        "training": {
            "ideal": ideal_training,
            "degraded": degraded_training,
        },
        "holdout": {
            "ideal": {
                "learner": ideal_learner,
                "reference": ideal_reference,
                "runtime_provenance": _compact_runtime_provenance(ideal_holdout),
            },
            "degraded": {
                "learner": degraded_learner,
                "reference": degraded_reference,
                "reference_miss_recovery": degraded_recovery,
                "runtime_provenance": _compact_runtime_provenance(degraded_holdout),
            },
        },
        "criteria": criteria,
        "checks": checks,
        "decision": decision,
        "interpretation": {
            "ideal_minus_degraded_observable_recall": ideal_learner["observable_recall"]
            - degraded_learner["observable_recall"],
            "degraded_learner_minus_reference_observable_recall": degraded_learner[
                "observable_recall"
            ]
            - degraded_reference["observable_recall"],
            "note": (
                "A strong ideal result with a large degraded drop points to observation/coverage loss. "
                "A weak ideal result rejects the scene-history formulation before expensive scaling."
            ),
        },
        "limitations": [
            "This is development evidence, not production acceptance or prospective-cohort evidence.",
            "The ideal condition removes detector stress and local-ID fragmentation but retains synthetic camera visibility limits.",
            "calibrated_v2 is based on spent real detector/tracker traces and is not a claim that archived camera FOV is exact.",
            "Laptop training/runtime is not a Jetson performance claim.",
        ],
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    report = paired_screen(device=args.device)
    print(
        json.dumps(
            {
                "decision": report["decision"],
                "checks": report["checks"],
                "ideal": report["holdout"]["ideal"],
                "degraded": {
                    "learner": report["holdout"]["degraded"]["learner"],
                    "reference": report["holdout"]["degraded"]["reference"],
                    "reference_miss_recovery": report["holdout"]["degraded"][
                        "reference_miss_recovery"
                    ],
                },
                "output": str(REPORT.relative_to(ROOT)),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
