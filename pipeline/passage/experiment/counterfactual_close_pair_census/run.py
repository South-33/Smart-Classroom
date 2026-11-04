"""Qualify matched close-exit counterfactual pairs before model training.

Each positive is an existing synthetic ``local_double_exit`` or
``triple_exit_close`` world. Its control keeps the selected actor's x, body
height, start time and end time, but changes that actor from ``exit`` to the
existing ``inside_retreat`` hard-negative motion. No reviewed-real value,
tracker-ID number, or cross-camera identity is used.

The census requires canonical exit matching: the control must have every exit
matched with no extra exit event, while the positive must have exactly one
unmatched physical exit and no extra exit event. It trains nothing and emits no
candidate event.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.source_binding import (
    require_stable_source_binding,
    sha256_file,
    source_bindings,
)
from pipeline.passage.training.train import DEFAULT_EVENT_ASSOCIATION_MS, _match_events_to_truth


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
TECHNICAL_PROBE = ROOT / "pipeline/passage/benchmark/receipts/counterfactual-close-pair-technical-probe-20261104.json"
CLOSE_CENSUS = ROOT / "pipeline/passage/benchmark/receipts/close-family-projectable-p065-census-20261104.json"
ISOLATION_RESULT = ROOT / "pipeline/passage/benchmark/receipts/close-actor-isolation-census-v1-20261104.json"
V1_ABORT = ROOT / "pipeline/passage/benchmark/receipts/counterfactual-close-pair-census-v1-protocol-serialization-abort-20261104.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/counterfactual-close-pair-census-v2-smoke-20261104.json"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/counterfactual-close-pair-census-v2-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/counterfactual-close-pair-census-v2-20261104.json"

TECHNICAL_SEED = 2026119780
SCIENTIFIC_SEED = 2026119790
SOURCE_FPS = (15.0, 20.0, 30.0)
SCIENCE_COUNTS = {"multi_crossing": 96, "local_multiplicity": 96}
SMOKE_COUNTS = {"multi_crossing": 12, "local_multiplicity": 12}
PROTOCOL = {
    "technical_seed": TECHNICAL_SEED,
    "scientific_seed": SCIENTIFIC_SEED,
    "source_counts": SCIENCE_COUNTS,
    "source_fps": SOURCE_FPS,
    "positive_patterns": {
        "multi_crossing": "triple_exit_close",
        "local_multiplicity": "local_double_exit",
    },
    "control_motion": "inside_retreat",
    "pair_invariants": ["x", "height", "start_ms", "end_ms"],
    "event_association_ms": DEFAULT_EVENT_ASSOCIATION_MS,
}
GATE = {
    "candidate_pairs_min": 30,
    "fully_observable_pairs_min": 20,
    "clean_collapsed_pairs_min": 10,
    "multi_clean_collapsed_pairs_min": 6,
    "local_clean_collapsed_pairs_min": 3,
    "control_exact_fraction_min": 0.75,
    "clean_fraction_of_fully_observable_min": 0.40,
}


def _counts(values: Mapping[str, int]) -> CurriculumCounts:
    return CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        multi_crossing=int(values["multi_crossing"]),
        continuous_stream=0,
        local_multiplicity=int(values["local_multiplicity"]),
        handoff_robustness=0,
        dense_crowd=0,
        tangential_edge_transfer=0,
    )


def _selected_items(seed: int, counts: Mapping[str, int]) -> list[Any]:
    items = build_curriculum(
        split="counterfactual-close-pair-census-v1",
        counts=_counts(counts),
        base_seed=int(seed),
    )
    selected = []
    for item in items:
        wanted = PROTOCOL["positive_patterns"].get(str(item.family))
        if str(getattr(item.world, "pattern", "")) != wanted:
            continue
        selected.append(training._apply_source_fps_domain_randomization(item, SOURCE_FPS))
    return selected


def _control_item(item: Any) -> Any:
    actors = list(item.world.actors)
    exits = [index for index, actor in enumerate(actors) if actor.scenario == "exit"]
    if len(exits) < 2:
        raise RuntimeError("counterfactual positive must contain at least two exits")
    index = exits[-1]
    original = actors[index]
    actors[index] = replace(original, scenario="inside_retreat")
    for field in PROTOCOL["pair_invariants"]:
        if getattr(actors[index], field) != getattr(original, field):
            raise AssertionError(f"counterfactual changed invariant {field}")
    world = replace(
        item.world,
        world_id=f"{item.world.world_id}-inside-retreat-control",
        actors=tuple(actors),
    )
    return replace(item, world=world)


def _example(item: Any) -> training.SceneCrossingExample:
    build = training.samples_for_world(item, start_observe_seconds=1.0)
    if build.tape is None:
        raise RuntimeError("counterfactual census did not retain runtime tape")
    collector = training._FeatureCollector()
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("counterfactual census emitted no feature frames")
    timestamps = torch.tensor(
        [float(frame.timestamp_ms) for frame in collector.frames], dtype=torch.float64
    )
    camera_meta = torch.stack([frame.camera_meta for frame in collector.frames])
    truths = training._truth_events(item)
    labels, supervision = training._supervision_for(
        timestamps,
        camera_meta,
        truths,
        policy=training.DEFAULT_SUPERVISION_POLICY,
    )
    return training.SceneCrossingExample(
        world_id=str(item.world.world_id),
        family=str(item.family),
        timestamps_ms=timestamps,
        people=torch.stack([frame.people for frame in collector.frames]),
        people_mask=torch.stack([frame.people_mask for frame in collector.frames]),
        camera_meta=camera_meta,
        lifecycle_events=torch.stack(
            [
                frame.lifecycle_events
                if frame.lifecycle_events is not None
                else torch.zeros(live.LIFECYCLE_EVENT_DIM)
                for frame in collector.frames
            ]
        ),
        endpoint_edges=tuple(collector.endpoint_edges),
        event_labels=labels,
        event_supervision_mask=supervision,
        truth_events=truths,
        observable_event_keys=frozenset(build.observable_event_keys),
    )


def _exit_truths(example: training.SceneCrossingExample) -> list[Any]:
    return [truth for truth in example.truth_events if truth.direction == "exit"]


def _exit_alignment(example: training.SceneCrossingExample, events: Sequence[Any]) -> dict[str, Any]:
    physical = _exit_truths(example)
    observable = [truth for truth in physical if truth.key in example.observable_event_keys]
    predicted = [event for event in events if event.direction == "exit"]
    _pairs, matched_events, matched_truth = _match_events_to_truth(
        predicted,
        observable,
        event_association_ms=float(PROTOCOL["event_association_ms"]),
    )
    fully_observable = len(observable) == len(physical)
    exact = (
        fully_observable
        and len(matched_truth) == len(physical)
        and len(matched_events) == len(predicted) == len(physical)
    )
    one_clean_miss = (
        fully_observable
        and len(physical) >= 1
        and len(matched_truth) == len(physical) - 1
        and len(matched_events) == len(predicted) == len(physical) - 1
    )
    return {
        "physical_exit_truths": len(physical),
        "observable_exit_truths": len(observable),
        "fully_observable": fully_observable,
        "p065_exit_events": len(predicted),
        "matched_exit_truths": len(matched_truth),
        "matched_exit_events": len(matched_events),
        "exact_exit_set": exact,
        "one_clean_missed_exit": one_clean_miss,
    }


def _score_pairs(*, seed: int, counts: Mapping[str, int]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    items = _selected_items(seed, counts)
    examples: list[training.SceneCrossingExample] = []
    pair_meta: list[tuple[Any, training.SceneCrossingExample, training.SceneCrossingExample]] = []
    for item in items:
        positive = _example(item)
        control = _example(_control_item(item))
        examples.extend((positive, control))
        pair_meta.append((item, positive, control))

    model, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha != sha256_file(SOURCE):
        raise RuntimeError("P065 changed while loading counterfactual census")
    logits = training._logits_for_examples(model, examples, device=torch.device("cpu"))
    thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    rows: list[dict[str, Any]] = []
    patterns = Counter()
    for index, (item, positive, control) in enumerate(pair_meta):
        patterns[f"{item.family}:{item.world.pattern}"] += 1
        pair_rows = []
        for example, logit in (
            (positive, logits[index * 2]),
            (control, logits[index * 2 + 1]),
        ):
            events = training._events_for_logits(
                example,
                logit,
                thresholds=thresholds,
                peak_prominence=prominence,
            )
            pair_rows.append(_exit_alignment(example, events))
        pos, ctrl = pair_rows
        truth_delta = int(pos["physical_exit_truths"]) - int(ctrl["physical_exit_truths"])
        fully_observable = bool(pos["fully_observable"] and ctrl["fully_observable"])
        control_exact = fully_observable and bool(ctrl["exact_exit_set"])
        clean_collapsed = (
            fully_observable
            and truth_delta == 1
            and control_exact
            and bool(pos["one_clean_missed_exit"])
            and int(pos["p065_exit_events"]) == int(ctrl["p065_exit_events"])
        )
        rows.append(
            {
                "world_id": str(item.world.world_id),
                "family": str(item.family),
                "pattern": str(item.world.pattern),
                "truth_delta": truth_delta,
                "positive": pos,
                "control": ctrl,
                "fully_observable": fully_observable,
                "control_exact": bool(control_exact),
                "clean_collapsed": bool(clean_collapsed),
            }
        )
    return rows, dict(sorted(patterns.items()))


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    fully = [row for row in rows if bool(row["fully_observable"])]
    clean = [row for row in rows if bool(row["clean_collapsed"])]
    controls_exact = [row for row in fully if bool(row["control_exact"])]
    by_family = {}
    for family in ("multi_crossing", "local_multiplicity"):
        selected = [row for row in rows if str(row["family"]) == family]
        selected_fully = [row for row in selected if bool(row["fully_observable"])]
        selected_clean = [row for row in selected if bool(row["clean_collapsed"])]
        by_family[family] = {
            "candidate_pairs": len(selected),
            "fully_observable_pairs": len(selected_fully),
            "clean_collapsed_pairs": len(selected_clean),
        }
    return {
        "candidate_pairs": len(rows),
        "intended_physical_truth_delta_pairs": sum(
            int(int(row["truth_delta"]) == 1) for row in rows
        ),
        "fully_observable_pairs": len(fully),
        "control_exact_pairs": len(controls_exact),
        "control_exact_fraction": len(controls_exact) / len(fully) if fully else None,
        "clean_collapsed_pairs": len(clean),
        "clean_fraction_of_fully_observable": len(clean) / len(fully) if fully else None,
        "by_family": by_family,
    }


def _gate(summary: Mapping[str, Any]) -> dict[str, Any]:
    multi = summary["by_family"]["multi_crossing"]
    local = summary["by_family"]["local_multiplicity"]
    checks = {
        "candidate_pairs": int(summary["candidate_pairs"]) >= int(GATE["candidate_pairs_min"]),
        "fully_observable_pairs": int(summary["fully_observable_pairs"]) >= int(GATE["fully_observable_pairs_min"]),
        "clean_collapsed_pairs": int(summary["clean_collapsed_pairs"]) >= int(GATE["clean_collapsed_pairs_min"]),
        "multi_clean_collapsed_pairs": int(multi["clean_collapsed_pairs"]) >= int(GATE["multi_clean_collapsed_pairs_min"]),
        "local_clean_collapsed_pairs": int(local["clean_collapsed_pairs"]) >= int(GATE["local_clean_collapsed_pairs_min"]),
        "control_exact_fraction": float(summary["control_exact_fraction"] or 0.0) >= float(GATE["control_exact_fraction_min"]),
        "clean_fraction_of_fully_observable": float(summary["clean_fraction_of_fully_observable"] or 0.0) >= float(GATE["clean_fraction_of_fully_observable_min"]),
    }
    return {"pass": all(checks.values()), "checks": checks}


def _bindings() -> dict[str, str]:
    return {
        "helper_sha256": sha256_file(Path(__file__)),
        "source_p065_sha256": sha256_file(SOURCE),
        "technical_probe_sha256": sha256_file(TECHNICAL_PROBE),
        "close_census_sha256": sha256_file(CLOSE_CENSUS),
        "isolation_result_sha256": sha256_file(ISOLATION_RESULT),
        "v1_abort_sha256": sha256_file(V1_ABORT),
        "training_scene_crossing_sha256": sha256_file(Path(training.__file__)),
        "training_train_sha256": sha256_file(ROOT / "pipeline/passage/training/train.py"),
    }


def _antecedents() -> dict[str, Any]:
    probe = json.loads(TECHNICAL_PROBE.read_text(encoding="utf-8"))
    close = json.loads(CLOSE_CENSUS.read_text(encoding="utf-8"))
    isolation = json.loads(ISOLATION_RESULT.read_text(encoding="utf-8"))
    abort = json.loads(V1_ABORT.read_text(encoding="utf-8"))
    if int(probe.get("seed", -1)) != 2026119720:
        raise RuntimeError("counterfactual technical probe provenance changed")
    if close.get("decision") != "close_projectable_failure_reproduced":
        raise RuntimeError("close-family prerequisite changed")
    if isolation.get("decision") != "inconclusive_population":
        raise RuntimeError("actor-isolation diagnosis changed")
    if abort.get("decision") != "retire_v1_scientific_launch_before_generation":
        raise RuntimeError("V1 protocol-serialization abort changed")
    return {
        "technical_probe_seed": int(probe["seed"]),
        "close_family_decision": close["decision"],
        "actor_isolation_decision": isolation["decision"],
        "v1_abort_decision": abort["decision"],
        "v1_retired_scientific_seed": int(abort["seed"]),
    }


def _freeze_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "passage_counterfactual_close_pair_census_v2_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_scientific_counterfactual_pair_census",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": (
            "Can fresh local-double and triple-close exits yield enough fully observable "
            "matched one-fewer-exit controls where P065 matches every control exit exactly "
            "but misses exactly one positive exit with no extra exit event, to justify a "
            "later contrastive undercount information model?"
        ),
        "protocol": PROTOCOL,
        "gate": GATE,
        "antecedents": _antecedents(),
        "bindings": _bindings(),
        "owner_sources": source_bindings(scored_runtime_only=True),
        "limitations": (
            "The retreat control preserves actor x/body/timing parameters but not an identical "
            "pixel prefix; it is a matched physical hard negative, not a causal identity swap."
        ),
        "if_passes": (
            "Authorize only a separately frozen synthetic contrastive undercount information "
            "model with fresh train/dev seeds and broad precision vetoes. No runtime, holdout, "
            "reviewed-real replay, or production change."
        ),
        "if_fails": (
            "Close matched retreat counterfactuals before model fitting. Do not tune pair "
            "motion, family counts, observability, gates, or the consumed seed."
        ),
    }


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    owners = source_bindings(scored_runtime_only=True)
    with exclusive_heavy_job(ROOT, action="counterfactual-close-pair-census-smoke"):
        rows, patterns = _score_pairs(seed=TECHNICAL_SEED, counts=SMOKE_COUNTS)
    require_stable_source_binding(owners, scored_runtime_only=True)
    if not rows or any(int(row["truth_delta"]) != 1 for row in rows):
        raise RuntimeError("counterfactual smoke failed physical one-exit delta")
    result = {
        "schema_version": 1,
        "kind": "passage_counterfactual_close_pair_census_v2_smoke",
        "date": "2026-11-04",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "patterns": patterns,
        "summary": _summary(rows),
        "bindings": _bindings(),
        "owner_sources": owners,
        "pass": True,
        "policy": "Technical mechanics and canonical-matching smoke only; no qualification evidence.",
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if not FREEZE.is_file():
        raise FileNotFoundError(FREEZE)
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = json.loads(json.dumps(_freeze_payload()))
    for key in ("protocol", "gate", "antecedents", "bindings", "owner_sources"):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"counterfactual close-pair freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if (
        not smoke.get("pass")
        or smoke.get("bindings") != expected["bindings"]
        or smoke.get("owner_sources") != expected["owner_sources"]
    ):
        raise RuntimeError("counterfactual close-pair smoke is not bound")

    owners = source_bindings(scored_runtime_only=True)
    with exclusive_heavy_job(ROOT, action="counterfactual-close-pair-census"):
        rows, patterns = _score_pairs(seed=SCIENTIFIC_SEED, counts=SCIENCE_COUNTS)
    require_stable_source_binding(owners, scored_runtime_only=True)
    summary = _summary(rows)
    gate = _gate(summary)
    result = {
        "schema_version": 1,
        "kind": "passage_counterfactual_close_pair_census_v2",
        "date": "2026-11-04",
        "decision": "counterfactual_pair_population_pass" if gate["pass"] else "counterfactual_pair_population_reject",
        "seed": SCIENTIFIC_SEED,
        "seed_disposition": "consumed_scientific_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "protocol": PROTOCOL,
        "gate": gate,
        "patterns": patterns,
        "summary": summary,
        "rows": rows,
        "bindings": _bindings(),
        "owner_sources": owners,
        "policy": (
            "Structural synthetic gate only. No model training, threshold selection, runtime "
            "candidate, holdout, reviewed-real selection, or production change."
        ),
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--technical-smoke", action="store_true")
    parser.add_argument("--freeze-payload", action="store_true")
    args = parser.parse_args(argv)
    lower_current_process_priority()
    if args.technical_smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True))
        return
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True))
        return
    result = _run()
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "gate": result["gate"],
                "summary": result["summary"],
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
