"""Synthetic diagnosis of the fresh short-fragment exit duplicate mechanism.

This is a reproduction experiment, not a candidate selector.  It keeps one
physical single-subject exit/retreat world fixed between observer arms and only
adds an inside-camera blackout before the handoff.  The blackout is long enough
to make production TrackTrack retire the old local track, then ends shortly
before the doorway so the same physical subject can respawn as a short source
fragment.  The question is whether that causal pattern recreates P065 duplicate
settlement while a matched retreat control stays clean.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.crowded_worlds import generate_handoff_robustness_worlds
from pipeline.passage.training.curriculum import CurriculumWorld, _ISOLATED_FRAGMENTATION_DETECTOR
from pipeline.passage.training.resource_policy import exclusive_heavy_job
from pipeline.passage.training.source_binding import sha256_file, source_bindings
from pipeline.passage.training.worlds import truth_for_crowded_world


ROOT = Path(__file__).resolve().parents[4]
P065 = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "post-crossing-fragment-duplicate-reproduction-v2-freeze-20261108.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "post-crossing-fragment-duplicate-reproduction-v2-result-20261108.json"
)
V1_FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "post-crossing-fragment-duplicate-reproduction-v1-freeze-20261108.json"
)
V1_ABORT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "post-crossing-fragment-duplicate-reproduction-v1-construction-abort-20261108.json"
)
P065_SHA256 = "77dd5dfa8ae9e2f34c614df9c659668f2cfdbee78c5c360da4d03056cb67faf3"

PROTOCOL = {
    "seed": 2026129521,
    "split": "post-crossing-fragment-duplicate-reproduction-v2",
    "handoff_worlds": 64,
    "patterns": ["fragmented_exit_handoff", "inside_fragmented_retreat_negative"],
    "observer_arms": ["clean", "short_fragment"],
    "short_fragment": {
        "inside_blackout_duration_ms": [1500.0, 1700.0],
        "inside_blackout_end_offset_from_anchor_ms": [-350.0, -150.0],
        "rng_salt": 0x95D11,
    },
    "camera_randomize_geometry": 0.0,
    "detector_profile": "_ISOLATED_FRAGMENTATION_DETECTOR",
    "training_or_selection": False,
}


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


def freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists():
        raise FileExistsError("post-crossing fragment reproduction already frozen/run")
    if sha256_file(P065) != P065_SHA256:
        raise RuntimeError("P065 bytes changed")
    payload = {
        "schema_version": 1,
        "kind": "passage_post_crossing_fragment_duplicate_reproduction_v2_freeze",
        "date": "2026-11-08",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": (
            "Can production TrackTrack plus a label-independent pre-handoff source blackout "
            "recreate the fresh P065 failure: one correct exit followed by a duplicate whose "
            "inside source is a newly spawned, very short local fragment?"
        ),
        "protocol": PROTOCOL,
        "decision_rule": {
            "mechanism_present": (
                "short-fragment arm has at least two more duplicate exits than the clean arm "
                "and at least two positive worlds contain a new post-blackout inside track "
                "whose departure observed span is <=500 ms"
            ),
            "matched_negative_guard": (
                "short-fragment retreat controls add at most one false event versus clean"
            ),
            "interpretation": (
                "A pass authorizes a fresh synthetic safety intervention targeting short "
                "exit-source fragments. It does not select a gate, threshold, model, or runtime value."
            ),
        },
        "models": {
            "p065": {
                "path": str(P065.relative_to(ROOT)).replace("\\", "/"),
                "sha256": P065_SHA256,
            }
        },
        "owner_sources": source_bindings(scored_runtime_only=True),
        "reviewed_real_used_for_parameter_selection": False,
        "real_evidence_role": (
            "mechanism class only: fresh diagnosis showed a ~67 ms inside churn fragment "
            "supporting a duplicate exit; synthetic blackout ranges are deliberately broad"
        ),
        "production_action": "none_P065_retained",
        "antecedent": {
            "v1_freeze": {
                "path": str(V1_FREEZE.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(V1_FREEZE),
            },
            "v1_construction_abort": {
                "path": str(V1_ABORT.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(V1_ABORT),
            },
            "change": "fresh seed plus neutral dense_no_crossing harness label for the retreat control only",
        },
        "helper_sha256": _portable_sha256(Path(__file__)),
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["helper_sha256"] != _portable_sha256(Path(__file__)):
        raise RuntimeError("reproduction helper changed after freeze")
    if frozen["protocol"] != PROTOCOL:
        raise RuntimeError("reproduction protocol changed after freeze")
    if frozen["owner_sources"] != source_bindings(scored_runtime_only=True):
        raise RuntimeError("scored runtime owner sources changed after freeze")
    if sha256_file(P065) != P065_SHA256:
        raise RuntimeError("P065 bytes changed after freeze")
    return frozen


def _anchor_ms(world) -> float:
    actor = world.actors[0]
    if world.pattern == "fragmented_exit_handoff":
        truth = [event for event in truth_for_crowded_world(world) if event.direction == "exit"]
        if len(truth) != 1:
            raise RuntimeError("fragmented exit world must have exactly one exit truth")
        return float(truth[0].timestamp_ms)
    if world.pattern == "inside_fragmented_retreat_negative":
        return float(actor.start_ms) + 0.5 * float(actor.end_ms - actor.start_ms)
    raise ValueError(world.pattern)


def _item_for(world, *, arm: str) -> tuple[CurriculumWorld, dict[str, float | str]]:
    actor = world.actors[0]
    duration_ms = float(actor.end_ms - actor.start_ms)
    anchor_ms = _anchor_ms(world)
    blackouts: list[tuple[str, str, float, float]] = []
    if world.pattern == "inside_fragmented_retreat_negative":
        blackouts.append(("outside", actor.actor_id, 0.0, 1.0))
    metadata: dict[str, float | str] = {
        "arm": arm,
        "pattern": str(world.pattern),
        "anchor_ms": anchor_ms,
    }
    if arm == "short_fragment":
        settings = PROTOCOL["short_fragment"]
        rng = random.Random(int(world.seed) ^ int(settings["rng_salt"]))
        width_ms = rng.uniform(*settings["inside_blackout_duration_ms"])
        end_offset_ms = rng.uniform(*settings["inside_blackout_end_offset_from_anchor_ms"])
        end_ms = anchor_ms + end_offset_ms
        start_ms = end_ms - width_ms
        start = (start_ms - float(actor.start_ms)) / duration_ms
        end = (end_ms - float(actor.start_ms)) / duration_ms
        if not 0.0 < start < end < 1.0:
            raise RuntimeError("short-fragment blackout escaped actor lifetime")
        blackouts.append(("inside", actor.actor_id, start, end))
        metadata.update(
            {
                "blackout_start_ms": start_ms,
                "blackout_end_ms": end_ms,
                "blackout_duration_ms": width_ms,
                "blackout_end_offset_ms": end_offset_ms,
            }
        )
    elif arm != "clean":
        raise ValueError(arm)

    # Use a neutral pattern label so this diagnostic can inspect whether the
    # tracker fragmented instead of asking the historical family's assertion to
    # decide that before we have measured the new mechanism.
    neutral_pattern = (
        "sparse_exit_handoff"
        if world.pattern == "fragmented_exit_handoff"
        else "dense_no_crossing"
    )
    observed_world = replace(
        world,
        world_id=f"{world.world_id}:{arm}",
        pattern=neutral_pattern,
    )
    options: dict[str, Any] = {
        "camera": {"randomize_geometry": float(PROTOCOL["camera_randomize_geometry"])},
        "detector": dict(_ISOLATED_FRAGMENTATION_DETECTOR),
    }
    if blackouts:
        options["visibility"] = {"forced_actor_blackout_progress": tuple(blackouts)}
    return (
        CurriculumWorld(
            family=f"post_crossing_fragment:{world.pattern}:{arm}",
            world=observed_world,
            observation_options=options,
        ),
        metadata,
    )


def _compact(metrics: Mapping[str, Any]) -> dict[str, Any]:
    confusion = metrics["confusion"]
    return {
        "tp": int(confusion["tp"]),
        "fp": int(confusion["fp"]),
        "fn": int(confusion["fn"]),
        "duplicates": int(metrics["duplicates"]),
        "wrong_direction": int(metrics["wrong_direction"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
    }


def _fragment_rows(
    example: training.SceneCrossingExample,
    *,
    metadata: Mapping[str, float | str],
) -> list[dict[str, Any]]:
    if metadata["arm"] != "short_fragment":
        return []
    blackout_end_ms = float(metadata["blackout_end_ms"])
    anchor_ms = float(metadata["anchor_ms"])
    births: dict[int, float] = {}
    output: list[dict[str, Any]] = []
    for edges in example.endpoint_edges:
        for edge in edges:
            if edge.camera_role != "inside":
                continue
            timestamp_ms = float(edge.snapshot.timestamp_ms)
            if edge.kind == "birth" and timestamp_ms >= blackout_end_ms - 100.0:
                births[int(edge.local_track_id)] = timestamp_ms
            if edge.kind != "loss":
                continue
            track_id = int(edge.local_track_id)
            birth_ms = births.get(track_id)
            if birth_ms is None:
                continue
            if timestamp_ms > anchor_ms + 1000.0:
                continue
            output.append(
                {
                    "track_id": track_id,
                    "birth_ms": round(birth_ms, 3),
                    "loss_ms": round(timestamp_ms, 3),
                    "observed_span_ms": round(float(edge.snapshot.observed_span_ms), 3),
                    "abs_normalized_vx_750": round(
                        abs(float(edge.snapshot.vx_750))
                        / max(float(edge.snapshot.height), 0.05),
                        6,
                    ),
                    "vh_750": round(float(edge.snapshot.vh_750), 6),
                    "confidence": round(float(edge.snapshot.confidence), 6),
                }
            )
    return output


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if RESULT.exists():
        raise FileExistsError("post-crossing fragment reproduction result already exists")
    if not torch.cuda.is_available():
        raise RuntimeError("post-crossing fragment reproduction requires CUDA")

    with exclusive_heavy_job(ROOT, action="post-crossing-fragment-duplicate-reproduction-v2"):
        worlds = generate_handoff_robustness_worlds(
            int(PROTOCOL["handoff_worlds"]),
            split=str(PROTOCOL["split"]),
            base_seed=int(PROTOCOL["seed"]),
        )
        selected = [world for world in worlds if world.pattern in set(PROTOCOL["patterns"])]
        by_pattern = Counter(str(world.pattern) for world in selected)
        expected_each = int(PROTOCOL["handoff_worlds"]) // 8
        if any(by_pattern.get(pattern, 0) != expected_each for pattern in PROTOCOL["patterns"]):
            raise RuntimeError(f"unexpected matched reproduction population: {by_pattern}")

        cases: list[dict[str, Any]] = []
        examples: list[training.SceneCrossingExample] = []
        for world in selected:
            for arm in PROTOCOL["observer_arms"]:
                item, metadata = _item_for(world, arm=str(arm))
                example = training._example_for_item(item)
                index = len(examples)
                examples.append(example)
                cases.append(
                    {
                        "example_index": index,
                        "physical_world_id": str(world.world_id),
                        **metadata,
                    }
                )

        device = torch.device("cuda")
        model, model_meta, digest = live.load_scene_crossing_checkpoint(P065)
        if digest != P065_SHA256:
            raise RuntimeError("loaded P065 digest changed")
        model = model.to(device).eval()
        thresholds = tuple(
            tuple(float(value) for value in row) for row in model_meta["thresholds"]
        )
        prominence = float(model_meta["architecture"]["peak_prominence"])
        logits_rows = training._logits_for_examples(model, examples, device=device)

        per_case: list[dict[str, Any]] = []
        for case in cases:
            index = int(case["example_index"])
            example = examples[index]
            metrics = training._evaluate_logits(
                [example],
                [logits_rows[index]],
                thresholds=thresholds,
                peak_prominence=prominence,
            )
            per_case.append(
                {
                    **case,
                    "metrics": _compact(metrics),
                    "post_blackout_inside_fragments": _fragment_rows(
                        example,
                        metadata=case,
                    ),
                }
            )

        summary: dict[str, Any] = {}
        for arm in PROTOCOL["observer_arms"]:
            summary[str(arm)] = {}
            for pattern in PROTOCOL["patterns"]:
                rows = [
                    row
                    for row in per_case
                    if row["arm"] == arm and row["pattern"] == pattern
                ]
                summary[str(arm)][str(pattern)] = {
                    "worlds": len(rows),
                    "tp": sum(row["metrics"]["tp"] for row in rows),
                    "fp": sum(row["metrics"]["fp"] for row in rows),
                    "fn": sum(row["metrics"]["fn"] for row in rows),
                    "duplicates": sum(row["metrics"]["duplicates"] for row in rows),
                    "worlds_with_duplicate": sum(
                        row["metrics"]["duplicates"] > 0 for row in rows
                    ),
                    "worlds_with_short_fragment_le_500ms": sum(
                        any(
                            float(fragment["observed_span_ms"]) <= 500.0
                            for fragment in row["post_blackout_inside_fragments"]
                        )
                        for row in rows
                    ),
                }

        positive = "fragmented_exit_handoff"
        negative = "inside_fragmented_retreat_negative"
        duplicate_gain = (
            int(summary["short_fragment"][positive]["duplicates"])
            - int(summary["clean"][positive]["duplicates"])
        )
        short_fragment_worlds = int(
            summary["short_fragment"][positive]["worlds_with_short_fragment_le_500ms"]
        )
        negative_fp_gain = (
            int(summary["short_fragment"][negative]["fp"])
            - int(summary["clean"][negative]["fp"])
        )
        mechanism_present = duplicate_gain >= 2 and short_fragment_worlds >= 2
        negative_guard = negative_fp_gain <= 1
        decision = (
            "mechanism_reproduced_authorize_fresh_short_fragment_safety_trial"
            if mechanism_present and negative_guard
            else "mechanism_not_cleanly_reproduced_fix_simulator_before_model"
        )
        payload = {
            "schema_version": 1,
            "kind": "passage_post_crossing_fragment_duplicate_reproduction_v2_result",
            "date": "2026-11-08",
            "decision": decision,
            "freeze": {
                "path": str(FREEZE.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(FREEZE),
            },
            "population": {
                "physical_worlds": len(selected),
                "examples": len(examples),
                "by_pattern": dict(sorted(by_pattern.items())),
            },
            "summary": summary,
            "decision_evidence": {
                "positive_duplicate_gain_short_fragment_minus_clean": duplicate_gain,
                "positive_worlds_with_short_fragment_le_500ms": short_fragment_worlds,
                "negative_fp_gain_short_fragment_minus_clean": negative_fp_gain,
                "mechanism_present": mechanism_present,
                "matched_negative_guard": negative_guard,
            },
            "cases": per_case,
            "reviewed_real_used": False,
            "synthetic_only": True,
            "production_action": "none_P065_retained",
            "next_action": (
                "Freeze a fresh-seed exit-source short-fragment safety intervention; "
                "select all quality logic on synthetic data only."
                if decision.startswith("mechanism_reproduced")
                else "Change synthetic corruption only; do not tune a runtime gate on this result."
            ),
            "helper_sha256": frozen["helper_sha256"],
        }
        _write_json(RESULT, payload)
        return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    result = freeze() if args.freeze else run()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
