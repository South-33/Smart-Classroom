"""Test whether event source-track age resolves echo vs genuine crossings.

P065's scene-level head could not learn safe duplicate ownership even after
training on reproduced two-frame source ghosts. Here the frozen P065 runtime
supplies its own support-associated camera-local source track. We compute a
bounded, anonymous source lifespan from the production-shaped observation tape
and test a single preregistered veto: a <=3-sample, <=150 ms source fragment
may not support a second same-direction crossing within 2 seconds of a prior
confirmed event. No actor ID or numeric route ID enters any feature. No
checkpoint, threshold, decoder or installed settlement code is changed.

This information-only synthetic control also measures false suppression in
genuine close double exits. It is not reviewed-real or deployment evidence.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.auxiliary_relation_event_path import run as base
from pipeline.passage.experiment.post_crossing_detector_echo import run as echo
from pipeline.passage.experiment.post_handoff_route_churn import run as route
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training import train as scoring
from pipeline.passage.training.crowded_worlds import generate_local_multiplicity_worlds
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.runtime_tape import RuntimeTape
from pipeline.passage.training.runtime_replay import settled_events_from_snapshot
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import samples_for_world


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "source-track-ownership-information-v1-freeze-20261108.json"
RESULT = RECEIPTS / "source-track-ownership-information-v1-result-20261108.json"
RUN_STATE = RECEIPTS / "source-track-ownership-information-v1-run-state-20261108.json"
DATE = "2026-11-08"
PROTOCOL = {
    "seed": 2026133601,
    "split": "source-track-ownership-information-v1",
    "local_multiplicity_worlds": 192,
    "patterns": ["local_exit_single_confuser", "local_double_exit", "local_dual_passby"],
    "arms": ["clean", "ghost"],
    "ghost_frames": 2,
    "source_observation_count_max": 3,
    "source_observed_span_ms_max": 150.0,
    "previous_same_direction_event_ms": 2000.0,
    "min_echo_added_duplicates": 3,
    "min_suppressed_extra_duplicates": 2,
    "max_lost_true_crossings": 0,
    "max_control_added_false_events": 0,
    "min_source_provenance_rate": 0.75,
}


def _sources() -> dict[str, Path]:
    return {
        "launcher": Path(__file__),
        "echo_helper": Path(echo.__file__),
        "echo_validation": ROOT / "pipeline/passage/benchmark/receipts/echo-exit-relearn-v1-result-20261108.json",
        "route_helper": Path(route.__file__),
        "p065": base.SOURCE,
        "scene": ROOT / "pipeline/passage/scene_crossing.py",
        "scorer": ROOT / "pipeline/passage/training/train.py",
        "model_evaluation": ROOT / "pipeline/passage/training/scene_crossing.py",
        "synthetic": ROOT / "pipeline/passage/training/synthetic.py",
    }


def _write(path: Path, value: Mapping[str, Any]) -> None:
    base._write_json(path, value)


def _verify() -> dict:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen.get("protocol") != PROTOCOL:
        raise RuntimeError("source ownership protocol changed after freeze")
    for name, path in _sources().items():
        if frozen["sources"].get(name) != sha256_file(path):
            raise RuntimeError(f"source ownership source changed: {name}")
    return frozen


def freeze() -> dict:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE)):
        raise RuntimeError("source ownership test already frozen or started")
    previous = json.loads(_sources()["echo_validation"].read_text(encoding="utf-8"))
    if previous.get("decision") != "reject_echo_exit_relearn_before_independent":
        raise RuntimeError("missing prior echo head-relearning rejection")
    payload = {
        "schema_version": 1,
        "kind": "passage_source_track_ownership_information_v1_freeze",
        "date": DATE,
        "status": "frozen_before_new_synthetic_generation",
        "question": "Does a confirmed event's causal camera-local source-track lifetime distinguish a second ghost crossing from genuine close crossings?",
        "protocol": PROTOCOL,
        "readout": "P065 frozen logits and the existing ordinary decoder/settlement. After support settlement, a hypothetical output-only veto uses source track lifetime and prior confirmed same-direction emissions, without changing any neural or production code.",
        "data_policy": "Synthetic-only identity-free runtime observations. Synthetic actor labels only select a fixed injection target; no actor identity, numeric tracker ID, face or cross-camera identity is a numeric feature.",
        "decision_rule": "Accept only if >=3 new ghost duplicate events are present, >=75% of their supporting source tracks are observable, >=2 are suppressed by the fixed veto, with zero loss of matched truth crossings and no additional false events in any arm.",
        "limitation": "This information-only result cannot substitute for blind real review; a passing result requires independently seeded synthetic requalification and production incremental-parity proof before reviewed-real comparison.",
        "production_action": "none_P065_retained",
        "sources": {name: sha256_file(path) for name, path in _sources().items()},
    }
    _write(FREEZE, payload)
    return payload


def _route_stats(tape: RuntimeTape) -> dict[tuple[str, int], dict[str, float]]:
    grouped: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
    for row in tape.observations:
        grouped[(str(row["slot_id"]), int(row["local_track_id"]))].append(row)
    result: dict[tuple[str, int], dict[str, float]] = {}
    for key, rows in grouped.items():
        stamps = sorted(float(row["timestamp_ms"]) for row in rows)
        result[key] = {
            "count": float(len(rows)),
            "observed_span_ms": stamps[-1] - stamps[0],
            "first_timestamp_ms": stamps[0],
            "last_timestamp_ms": stamps[-1],
        }
    return result


def _events(example: training.SceneCrossingExample, tape: RuntimeTape,
            logits: torch.Tensor, *, thresholds, prominence):
    settlement = live.SceneCrossingSettlement(
        run_id=example.world_id, thresholds=thresholds, peak_prominence=prominence,
    )
    frames = training._calibration_frames(example)
    scores = torch.sigmoid(logits.detach().cpu()).tolist()
    for i, (frame, probability) in enumerate(zip(frames, scores, strict=True)):
        if example.endpoint_edges:
            settlement._record_support_endpoint_lifecycle(example.endpoint_edges[i])
        settlement.settle_frame(frame, probability)
    if frames:
        settlement.flush(float(frames[-1].timestamp_ms) + settlement.settle_ms)
    raw = list(settlement._events)
    parsed = settled_events_from_snapshot({"events": raw}, stream_id=example.world_id)
    if len(parsed) != len(raw):
        raise AssertionError("P065 raw event conversion changed cardinality")
    return raw, parsed


def _veto(raw: Sequence[Mapping[str, Any]], tape: RuntimeTape) -> tuple[set[int], list[dict]]:
    routes = _route_stats(tape)
    kept: dict[str, list[float]] = defaultdict(list)
    dropped: set[int] = set()
    details: list[dict] = []
    # Runtime emission order is causal, even when evidence times are deferred.
    for i, event in enumerate(raw):
        direction = str(event["direction"])
        emitted = float(event["emitted_at_ms"])
        endpoint = event.get("source") or {}
        key = None
        if endpoint.get("slot_id") is not None and endpoint.get("track_id") is not None:
            key = (str(endpoint["slot_id"]), int(endpoint["track_id"]))
        stat = routes.get(key) if key is not None else None
        # The current event may be emitted while the source track still exists;
        # never use observations that happened *after* the event emission.
        causal_count = None
        causal_span = None
        if stat is not None:
            visible = [
                float(row["timestamp_ms"]) for row in tape.observations
                if (str(row["slot_id"]), int(row["local_track_id"])) == key
                and float(row["timestamp_ms"]) <= emitted + 1e-9
            ]
            if visible:
                causal_count = len(visible)
                causal_span = max(visible) - min(visible)
        short = (
            causal_count is not None and causal_count <= PROTOCOL["source_observation_count_max"]
            and causal_span is not None and causal_span <= PROTOCOL["source_observed_span_ms_max"]
        )
        previous = any(0 <= emitted - prior <= PROTOCOL["previous_same_direction_event_ms"] for prior in kept[direction])
        remove = bool(short and previous)
        if remove:
            dropped.add(i)
        else:
            kept[direction].append(emitted)
        details.append({
            "event_index": i, "direction": direction, "emitted_at_ms": round(emitted, 3),
            "source_provenance": stat is not None,
            "source_count": causal_count, "source_span_ms": None if causal_span is None else round(causal_span, 3),
            "short_source": bool(short), "prior_same_direction_event": bool(previous),
            "suppressed": remove,
        })
    return dropped, details


def _score(events: Sequence, examples: Sequence[training.SceneCrossingExample]):
    truth = [t for example in examples for t in example.truth_events]
    observable = frozenset(key for example in examples for key in example.observable_event_keys)
    families = {example.world_id: example.family for example in examples}
    return scoring._score_settled_events(
        events, truth_events=truth, observable_event_keys=observable,
        family_by_stream=families, event_association_ms=scoring.DEFAULT_EVENT_ASSOCIATION_MS,
    )


def run() -> dict:
    _verify()
    if RESULT.exists() or RUN_STATE.exists():
        raise RuntimeError("source ownership information trial already started")
    from pipeline.passage.training.resource_policy import (
        configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
    )
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action="source-track-ownership-information-v1"):
        _write(RUN_STATE, {"date": DATE, "stage": "building_frozen_synthetic_echo_worlds"})
        model, metadata, digest = base._source_model()
        model.eval()
        thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        worlds = generate_local_multiplicity_worlds(
            PROTOCOL["local_multiplicity_worlds"], split=PROTOCOL["split"],
            base_seed=PROTOCOL["seed"],
        )
        rows_by_arm: dict[str, list[training.SceneCrossingExample]] = {arm: [] for arm in PROTOCOL["arms"]}
        baseline_events: dict[str, list] = {arm: [] for arm in PROTOCOL["arms"]}
        candidate_events: dict[str, list] = {arm: [] for arm in PROTOCOL["arms"]}
        outcomes: list[dict] = []
        counts = Counter()
        for index, world in enumerate(worlds):
            if world.pattern not in PROTOCOL["patterns"]:
                continue
            item = CurriculumWorld(family=world.pattern, world=world)
            built = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
            if built.tape is None:
                raise RuntimeError("synthetic source world has no runtime tape")
            actor = next((truth.actor_id for truth in scoring._truth_events(item) if truth.direction == "exit"), None)
            if actor is None:
                actor = next(person.actor_id for person in world.actors if person.scenario == "inside_passby")
            destination = actor
            if not any(r.get("actor_id") == actor and r.get("camera_role") == "outside" for r in built.scorer_labels):
                destination = next((person.actor_id for person in world.actors if person.scenario == "hall_passby"), "")
            for arm in PROTOCOL["arms"]:
                tape, injected = echo._inject(
                    built.tape, built.scorer_labels, actor=actor, destination_actor=destination,
                    echo_frames=0 if arm == "clean" else PROTOCOL["ghost_frames"],
                    destination_rebirth=False,
                )
                example = route._example(item, tape, built.observable_event_keys)
                # An isolated scene per arm: P065 emitted event stream and
                # scorer truth must share a distinct stream ID across arms.
                new_id = f"{example.world_id}:{arm}"
                rekeyed_truth = tuple(replace(t, world_id=new_id) for t in example.truth_events)
                observable = frozenset(
                    new.key for old, new in zip(example.truth_events, rekeyed_truth, strict=True)
                    if old.key in example.observable_event_keys
                )
                example = replace(example, world_id=new_id, family=f"{world.pattern}_{arm}",
                                  truth_events=rekeyed_truth, observable_event_keys=observable)
                with torch.inference_mode():
                    logits = training._logits_for_examples(model, [example], device=torch.device("cpu"))[0]
                raw, parsed = _events(example, tape, logits, thresholds=thresholds, prominence=prominence)
                dropped, details = _veto(raw, tape)
                kept = [event for i, event in enumerate(parsed) if i not in dropped]
                rows_by_arm[arm].append(example)
                baseline_events[arm].extend(parsed)
                candidate_events[arm].extend(kept)
                matches, matched, matched_truth = scoring._match_events_to_truth(
                    parsed, example.truth_events,
                    event_association_ms=scoring.DEFAULT_EVENT_ASSOCIATION_MS,
                )
                matched_truth_indices = set(matched_truth)
                duplicate_indices = set()
                for event_index, event in enumerate(parsed):
                    if event_index in matched:
                        continue
                    for truth_index, truth in enumerate(example.truth_events):
                        if truth_index not in matched_truth_indices:
                            continue
                        if scoring._event_truth_distance(event, truth) is not None and scoring._event_truth_distance(event, truth) <= scoring.DEFAULT_EVENT_ASSOCIATION_MS:
                            duplicate_indices.add(event_index)
                            break
                counts[f"{world.pattern}_{arm}_events"] += len(parsed)
                counts[f"{world.pattern}_{arm}_duplicates"] += len(duplicate_indices)
                counts[f"{world.pattern}_{arm}_duplicate_provenance"] += sum(details[i]["source_provenance"] for i in duplicate_indices)
                counts[f"{world.pattern}_{arm}_duplicate_suppressed"] += len(duplicate_indices & dropped)
                counts[f"{world.pattern}_{arm}_truth_suppressed"] += len(matched & dropped)
                counts[f"{world.pattern}_{arm}_other_suppressed"] += len(dropped - duplicate_indices - matched)
                if duplicate_indices or dropped:
                    outcomes.append({
                        "world_id": new_id,
                        "pattern": world.pattern,
                        "arm": arm,
                        "truth_count": len(example.truth_events),
                        "event_count": len(parsed),
                        "duplicate_indices": sorted(duplicate_indices),
                        "matched_indices": sorted(matched),
                        "dropped_indices": sorted(dropped),
                        "details": details,
                        "injected_frames": injected["ghost_frames"],
                    })
            if (index + 1) % 48 == 0:
                print(json.dumps({"phase": "event_source_census", "source_worlds": index + 1, "total": len(worlds)}), flush=True)

        _verify()
        _write(RUN_STATE, {"date": DATE, "stage": "scoring_fixed_source_age_counterfactual"})
        baseline = {arm: _score(baseline_events[arm], rows_by_arm[arm]) for arm in PROTOCOL["arms"]}
        candidate = {arm: _score(candidate_events[arm], rows_by_arm[arm]) for arm in PROTOCOL["arms"]}
        baseline_dup = int(baseline["ghost"]["duplicates"]) - int(baseline["clean"]["duplicates"])
        suppressed_dup = int(baseline["ghost"]["duplicates"]) - int(candidate["ghost"]["duplicates"])
        ghost_dup_count = sum(v for key, v in counts.items() if key.endswith("_ghost_duplicates"))
        ghost_provenance = sum(v for key, v in counts.items() if key.endswith("_ghost_duplicate_provenance"))
        truth_loss = max(0, int(baseline["ghost"]["confusion"]["tp"]) - int(candidate["ghost"]["confusion"]["tp"]))
        truth_loss += max(0, int(baseline["clean"]["confusion"]["tp"]) - int(candidate["clean"]["confusion"]["tp"]))
        extra_fp = max(0, int(candidate["ghost"]["confusion"]["fp"]) - int(baseline["ghost"]["confusion"]["fp"]))
        extra_fp += max(0, int(candidate["clean"]["confusion"]["fp"]) - int(baseline["clean"]["confusion"]["fp"]))
        checks = {
            "ghost_duplicate_population": baseline_dup >= PROTOCOL["min_echo_added_duplicates"],
            "source_provenance": ghost_dup_count > 0 and ghost_provenance / ghost_dup_count >= PROTOCOL["min_source_provenance_rate"],
            "duplicate_suppression": suppressed_dup >= PROTOCOL["min_suppressed_extra_duplicates"],
            "no_truth_loss": truth_loss <= PROTOCOL["max_lost_true_crossings"],
            "no_new_fp": extra_fp <= PROTOCOL["max_control_added_false_events"],
        }
        gate = {
            "pass": all(checks.values()),
            "checks": checks,
            "ghost_extra_duplicate_baseline": baseline_dup,
            "ghost_duplicates_suppressed": suppressed_dup,
            "ghost_duplicate_provenance_rate": None if not ghost_dup_count else ghost_provenance / ghost_dup_count,
            "true_crossings_lost": truth_loss,
            "added_fp": extra_fp,
        }
        result = {
            "schema_version": 1,
            "kind": "passage_source_track_ownership_information_v1_result",
            "date": DATE,
            "decision": "supports_fresh_causal_source_ownership_trial" if gate["pass"] else "close_short_source_age_ownership_rule",
            "source_p065_sha256": digest,
            "freeze_sha256": sha256_file(FREEZE),
            "data_policy": "synthetic information only; no training or real-footage use",
            "counts": dict(sorted(counts.items())),
            "gate": gate,
            "baseline": {arm: route._compact(result) for arm, result in baseline.items()},
            "counterfactual": {arm: route._compact(result) for arm, result in candidate.items()},
            "case_details": outcomes,
            "production_action": "none_P065_retained",
            "next_action": "If supported, freeze genuinely new train/validation/independent seeds and design a causal production-safe source-provenance decision; otherwise reject the rule without tuning on these examples.",
        }
        _write(RESULT, result)
        _write(RUN_STATE, {"date": DATE, "stage": "completed", "decision": result["decision"]})
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
