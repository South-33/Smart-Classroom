"""Test whether unconsumed camera-local person pairs recover P065 missed exits.

Unlike ghost vetoes, a physical rescue can only ADD independent exit evidence.
The source departure and destination birth must both have anonymous TrackTrack
endpoint snapshots; unmatched count edges and artificial inside echo fragments
alone cannot create a rescue. Decisions use only bounded, already observed
edges, after ordinary P065 neural settlement has had time to run.

Synthetic truth is used only by the offline evaluator, never as a feature or
pairing key. Freeze all train-grid parameters and disjoint validation seeds
before opening a new split. No Jetson changes or model promotion are implied.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage.experiment.auxiliary_relation_event_path import run as source
from pipeline.passage.experiment.causal_token_echo import run as births
from pipeline.passage.experiment.helpful_echo_guard import run as previous
from pipeline.passage.experiment.post_crossing_detector_echo import run as echo
from pipeline.passage.experiment.post_handoff_route_churn import run as route
from pipeline.passage.scene_crossing import (
    DecodedCrossing, SceneCrossingSettlement, EVENT_SUPPORT_MAX_DELAY_MS,
)
from pipeline.passage.training import scene_crossing as scoring
from pipeline.passage.training.crowded_worlds import (
    generate_local_multiplicity_worlds, generate_dense_crowd_worlds,
    generate_multi_crossing_worlds, generate_continuous_stream_worlds,
)
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.runtime_replay import settled_events_from_snapshot
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _truth_events, samples_for_world

ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "person-backed-exit-rescue-v1-freeze-20261108.json"
RESULT = RECEIPTS / "person-backed-exit-rescue-v1-result-20261108.json"
STATE = ROOT / "pipeline/passage/experiment/support_pair_rescue/output/state-v1.json"
SELECTION = ROOT / "pipeline/passage/experiment/support_pair_rescue/output/selection-v1.json"

PROTOCOL = {
    "reuse_train_worlds": "first_128_of_helpful_echo_guard_v2_train_seed_2026135101",
    "train_seed": 2026135101, "train_worlds": 128,
    "validation_seed": 2026135302, "validation_worlds": 192,
    "independent_seed": 2026135303, "independent_worlds": 192,
    "train_broad_seed": 2026135111, "validation_broad_seed": 2026135312,
    "independent_broad_seed": 2026135313,
    "train_broad_each": 12, "validation_broad_each": 12,
    "independent_broad_each": 12,
    "delays_ms": [800.0, 1500.0],
    "source_min_span_ms": [0.0, 500.0],
    "max_handoff_gap_ms": [1600.0, 2500.0],
    "hard_neural_invariance": "P065 original logits and normal event settlement unchanged; sidecar only adds independent supported exits",
    "birth_evidence": "require_backed_source_departure_and_birth_backed_destination_arrival",
    "ambiguity": "exactly_one_unconsumed_eligible_source_departure_per_destination",
    "rescue_direction": "exit_only",
    "minimum_train_tp_gain": 2,
    "minimum_validation_tp_gain": 2,
    "minimum_independent_tp_gain": 2,
    "minimum_validation_double_exit_misses": 2,
    "minimum_validation_echo_worlds_per_pattern": 20,
    "false_positive_increase_allowance": 0,
    "never_deploy_from_synthetic_only": True,
}


def _sources() -> dict[str, Path]:
    return {
        "runner": Path(__file__), "p065": source.SOURCE,
        "P065_event_settlement": ROOT / "pipeline/passage/scene_crossing.py",
        "P065_evaluator": ROOT / "pipeline/passage/training/scene_crossing.py",
        "P065_truth_matching": ROOT / "pipeline/passage/training/train.py",
        "worlds": ROOT / "pipeline/passage/training/crowded_worlds.py",
        "source_generator": ROOT / "pipeline/passage/training/train.py",
        "echo": Path(echo.__file__), "births": Path(births.__file__),
        "route_replay": Path(route.__file__),
        "test": ROOT / "pipeline/passage/experiment/support_pair_rescue/test/test_run.py",
    }


def _write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    source._write_json(path, value)


def freeze() -> dict[str, Any]:
    if any(p.exists() for p in (FREEZE, RESULT, STATE, SELECTION)):
        raise RuntimeError("physical rescue trial already frozen or started")
    payload = {
        "schema_version": 1, "kind": "person_backed_exit_rescue_v1_freeze",
        "date": "2026-11-08", "status": "frozen_before_new_validation_generation",
        "hypothesis": "A missing true double exit has an unconsumed person-backed source departure and distinct person-backed destination arrival; the two support endpoints may supply a safe delayed exit without more P065 neural pulses.",
        "protocol": PROTOCOL,
        "selection": "All 8 prespecified policies run on already consumed train worlds. Select the candidate with largest TP gain subject to zero FP and no family regression, tie break smaller delay, longer source lifespan and shorter handoff gap.",
        "validation": "One selected policy, frozen before new validation. Require no FP/duplicate/wrong-direction regression, every family TP and FN nonregression, minimum 2 additional true exits. Independent remains closed unless validation passes.",
        "sources": {name: sha256_file(path) for name, path in _sources().items()},
        "production_action": "none_P065_retained",
    }
    _write(FREEZE, payload)
    return payload


def _verify() -> None:
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    if payload["protocol"] != PROTOCOL or any(
        payload["sources"].get(name) != sha256_file(path)
        for name, path in _sources().items()
    ):
        raise RuntimeError("frozen physical rescue trial changed")


class PersonBackedExitRescue(SceneCrossingSettlement):
    """Bounded causal add-on: delayed, uniquely paired unused person endpoints."""

    def __init__(self, *, delay_ms: float, min_source_span_ms: float,
                 max_gap_ms: float, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if not (0.0 <= delay_ms < EVENT_SUPPORT_MAX_DELAY_MS
                and min_source_span_ms >= 0.0 and 0.0 < max_gap_ms <= EVENT_SUPPORT_MAX_DELAY_MS):
            raise ValueError("invalid causal rescue policy")
        self.delay_ms = float(delay_ms)
        self.min_source_span_ms = float(min_source_span_ms)
        self.max_gap_ms = float(max_gap_ms)
        self.rescue_events = 0
        self.rescue_provenance: list[dict[str, Any]] = []

    def settle_frame(self, frame, probabilities) -> None:
        # Preserve P065's original neural and count path, including pending
        # support settlement, before any optional physical-only rescue.
        super().settle_frame(frame, probabilities)
        self._try_rescue(float(frame.timestamp_ms))

    def _try_rescue(self, now_ms: float) -> None:
        exit_consumed = self._consumed_support_edge_count[1]
        for arrival_id, arrival_ms, arrival_capacity in self._support_arrival_edges[1]:
            arrival_id = int(arrival_id)
            if (now_ms < float(arrival_ms) + self.delay_ms
                or arrival_id not in self._birth_backed_arrival_edge_ids
                or arrival_id not in self._support_edge_lifecycle
                or int(exit_consumed.get(arrival_id, 0)) >= int(arrival_capacity)):
                continue
            # If a P065 exit has already peaked, allow its normal deferred
            # source support to settle instead of grabbing its endpoints.
            if any(pending.direction == "exit" and
                   abs(float(pending.evidence_timestamp_ms) - float(arrival_ms)) <= self.max_gap_ms
                   for _lane, pending in self._pending_support_events):
                continue
            sources = []
            for source_id, source_ms, source_capacity in self._support_departure_edges[0]:
                source_id = int(source_id)
                if (source_id not in self._support_edge_lifecycle
                    or int(exit_consumed.get(source_id, 0)) >= int(source_capacity)
                    or not 0 <= float(arrival_ms) - float(source_ms) <= self.max_gap_ms):
                    continue
                snapshot = self._support_edge_endpoint.get(source_id)
                if snapshot is None or float(snapshot.observed_span_ms) < self.min_source_span_ms:
                    continue
                sources.append((float(source_ms), source_id))
            if len(sources) != 1:
                continue
            source_ms, source_id = sources[0]
            # Reuse the production support contract as a second check: do not
            # invent a pair which its causal count owner would reject.
            evidence_ms = 0.5 * (source_ms + float(arrival_ms))
            pair = self._cross_camera_support_pair(
                direction="exit", evidence_timestamp_ms=evidence_ms,
                confidence=0.5, now_ms=now_ms,
            )
            if pair is None or int(pair[1]) != source_id or int(pair[3]) != arrival_id:
                continue
            decoded = DecodedCrossing(
                direction="exit", evidence_timestamp_ms=evidence_ms,
                decision_timestamp_ms=now_ms, confidence=0.5,
            )
            self._emit_decoded(
                lane_index=1, decoded=decoded, emitted_at_ms=now_ms,
                event_timestamp_ms=evidence_ms, support_pair=pair,
            )
            self._consume_support_pair(
                direction="exit", source_ms=pair[0], source_edge_id=pair[1],
                destination_ms=pair[2], destination_edge_id=pair[3],
            )
            self.rescue_events += 1
            self.rescue_provenance.append({
                "source_timestamp_ms": source_ms, "destination_timestamp_ms": float(arrival_ms),
                "emitted_at_ms": now_ms, "source_edge_id": source_id,
                "destination_edge_id": arrival_id,
            })


def _arm_truth(example: scoring.SceneCrossingExample) -> scoring.SceneCrossingExample:
    """Attribute TP and FN to the intervention arm, not its original world family.

    Existing scorer reports arm-labelled false positives, but synthetic truth
    retains its source family. This offline-only correction makes per-arm
    regression checks meaningful without editing any frozen scorer sources.
    """
    return replace(example, truth_events=tuple(
        replace(event, family=example.family) for event in example.truth_events
    ))


def _replay(example: scoring.SceneCrossingExample, logits: torch.Tensor,
            *, thresholds, prominence: float, delay_ms: float,
            min_source_span_ms: float, max_gap_ms: float) -> tuple[tuple, int]:
    owner = PersonBackedExitRescue(
        run_id=example.world_id, thresholds=thresholds, peak_prominence=prominence,
        delay_ms=delay_ms, min_source_span_ms=min_source_span_ms,
        max_gap_ms=max_gap_ms,
    )
    frames = scoring._calibration_frames(example)
    for index, (frame, probability) in enumerate(zip(
        frames, torch.sigmoid(logits).tolist(), strict=True,
    )):
        if example.endpoint_edges:
            owner._record_support_endpoint_lifecycle(example.endpoint_edges[index])
        owner.settle_frame(frame, probability)
    if frames:
        owner.flush(float(frames[-1].timestamp_ms) + owner.settle_ms)
    return (tuple(settled_events_from_snapshot(
        {"events": list(owner._events)}, stream_id=example.world_id,
    )), owner.rescue_events)


def _cases(split: str):
    count = PROTOCOL[f"{split}_worlds"]
    world_split = ("helpful-echo-guard-v2-train" if split == "train"
                   else f"person-backed-exit-rescue-v1-{split}")
    worlds = generate_local_multiplicity_worlds(
        count, split=world_split, base_seed=PROTOCOL[f"{split}_seed"],
    )
    cases: list[births.Case] = []
    population = Counter()
    for world in worlds:
        if world.pattern not in births.PATTERNS:
            continue
        item = CurriculumWorld(family=world.pattern, world=world)
        built = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
        if built.tape is None:
            raise RuntimeError("source case without causal observations")
        actor = next((e.actor_id for e in _truth_events(item) if e.direction == "exit"), None)
        if actor is None:
            actor = next((p.actor_id for p in world.actors if p.scenario == "inside_passby"), None)
        if actor is None:
            raise RuntimeError("synthetic control without a source actor")
        destination = actor
        if not any(r.get("actor_id") == actor and r.get("camera_role") == "outside"
                   for r in built.scorer_labels):
            destination = next((p.actor_id for p in world.actors if p.scenario == "hall_passby"), "")
        injected, info = echo._inject(
            built.tape, built.scorer_labels, actor=actor, destination_actor=destination,
            echo_frames=2, destination_rebirth=False,
        )
        if int(info.get("ghost_frames", 0)) != 2:
            continue
        old_routes = {births._key(row) for row in built.tape.observations}
        injected_keys = frozenset({births._key(row) for row in injected.observations} - old_routes)
        if len(injected_keys) != 1:
            raise RuntimeError("source synthetic echo must add exactly one route")
        observable = frozenset(built.observable_event_keys)
        cases.extend((
            births.Case(item, built.tape, observable, f"echo_{world.pattern}_clean"),
            births.Case(item, injected, observable, f"echo_{world.pattern}_ghost", injected_keys),
        ))
        if split != "train":
            cases.append(births.Case(
                item, births._jitter_ghost(injected, injected_keys, world_id=world.world_id),
                observable, f"echo_{world.pattern}_jitter", injected_keys,
            ))
        population[world.pattern] += 1
    for index, (family, generator) in enumerate((
        ("dense_crowd", generate_dense_crowd_worlds),
        ("multi_crossing", generate_multi_crossing_worlds),
        ("continuous_stream", generate_continuous_stream_worlds),
    )):
        for world in generator(
            PROTOCOL[f"{split}_broad_each"],
            split=(f"helpful-echo-guard-v2-train-{family}" if split == "train"
                   else f"person-backed-exit-rescue-v1-{split}-{family}"),
            base_seed=PROTOCOL[f"{split}_broad_seed"] + index * 101,
        ):
            item = CurriculumWorld(family=family, world=world)
            built = samples_for_world(item, retain_scorer_labels=False, start_observe_seconds=1.0)
            if built.tape is None:
                raise RuntimeError("broad control without causal observations")
            cases.append(births.Case(item, built.tape,
                                     frozenset(built.observable_event_keys), family))
    return cases, {"cases": len(cases), "eligible_echo_worlds": dict(population),
                   "broad_cases": sum(c.family in ("dense_crowd", "multi_crossing", "continuous_stream")
                                      for c in cases)}


def _score_events(examples: Sequence[scoring.SceneCrossingExample], events) -> dict[str, Any]:
    truth = tuple(truth for e in examples for truth in e.truth_events)
    observable = frozenset(k for e in examples for k in e.observable_event_keys)
    fam = {e.world_id: e.family for e in examples}
    return scoring._score_settled_events(
        tuple(event for row in events for event in row),
        truth_events=truth, observable_event_keys=observable,
        family_by_stream=fam, event_association_ms=scoring.DEFAULT_EVENT_ASSOCIATION_MS,
    )


def _replay_all(examples, logits, *, thresholds, prominence, policy) -> tuple[dict[str, Any], dict[str, Any]]:
    collected = []
    counts = Counter()
    for e, l in zip(examples, logits, strict=True):
        events, rescues = _replay(
            e, l, thresholds=thresholds, prominence=prominence,
            delay_ms=policy["delay_ms"],
            min_source_span_ms=policy["source_min_span_ms"],
            max_gap_ms=policy["max_handoff_gap_ms"],
        )
        collected.append(events)
        counts[e.family] += rescues
    return _score_events(examples, collected), dict(counts)


def _gate(baseline: Mapping[str, Any], modified: Mapping[str, Any],
          *, minimum_tp_gain: int) -> dict[str, Any]:
    base, candidate = baseline["confusion"], modified["confusion"]
    checks = {
        "tp_gain": candidate["tp"] - base["tp"] >= minimum_tp_gain,
        "no_false_positives_added": candidate["fp"] <= base["fp"],
        "no_false_negatives_added": candidate["fn"] <= base["fn"],
        "duplicates_not_increased": modified["duplicates"] <= baseline["duplicates"],
        "wrong_directions_not_increased": modified["wrong_direction"] <= baseline["wrong_direction"],
    }
    for family in sorted(set(baseline["by_family"]) | set(modified["by_family"])):
        old = baseline["by_family"].get(family, {})
        new = modified["by_family"].get(family, {})
        checks[f"{family}:tp"] = new.get("tp", 0) >= old.get("tp", 0)
        checks[f"{family}:fp"] = new.get("fp", 0) <= old.get("fp", 0)
        checks[f"{family}:fn"] = new.get("fn", 0) <= old.get("fn", 0)
    return {
        "pass": all(checks.values()), "checks": checks,
        "tp_delta": candidate["tp"] - base["tp"],
        "fp_delta": candidate["fp"] - base["fp"],
        "fn_delta": candidate["fn"] - base["fn"],
        "duplicate_delta": modified["duplicates"] - baseline["duplicates"],
    }


def _compact(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **{name: int(metrics["confusion"][name]) for name in ("tp", "fp", "fn")},
        "duplicates": int(metrics["duplicates"]),
        "wrong_direction": int(metrics["wrong_direction"]),
        "precision": float(metrics["precision"]), "recall": float(metrics["recall"]),
        "by_family": metrics["by_family"],
    }


def _source_batch(split: str, model, device, thresholds, prominence):
    cases, population = _cases(split)
    examples = [_arm_truth(births._model_example(c, c.tape)) for c in cases]
    logits = scoring._logits_for_examples(model, examples, device=device)
    baseline = scoring._evaluate_logits(
        examples, logits, thresholds=thresholds, peak_prominence=prominence,
    )
    return cases, population, examples, logits, baseline


def _population_gate(population: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
    worlds = population["eligible_echo_worlds"]
    double_misses = sum(
        counts.get("fn", 0) for name, counts in baseline["by_family"].items()
        if name in ("echo_local_double_exit_clean", "echo_local_double_exit_ghost",
                    "echo_local_double_exit_jitter")
    )
    all_patterns = all(worlds.get(p, 0) >= PROTOCOL["minimum_validation_echo_worlds_per_pattern"]
                       for p in births.PATTERNS)
    return {"pass": all_patterns and double_misses >= PROTOCOL["minimum_validation_double_exit_misses"],
            "eligible_echo_worlds": dict(worlds),
            "baseline_close_double_exit_misses": double_misses,
            "checks": {
                "echo_patterns_present": all_patterns,
                "missed_close_exits_present": double_misses >= PROTOCOL["minimum_validation_double_exit_misses"],
            }}


def _evaluate_selected(split, policy, model, device, thresholds, prominence, *, minimum_gain):
    cases, population, examples, logits, base = _source_batch(
        split, model, device, thresholds, prominence,
    )
    eligible = _population_gate(population, base)
    report: dict[str, Any] = {
        "population": population, "population_gate": eligible,
        "baseline": _compact(base),
    }
    if not eligible["pass"]:
        report["decision"] = "insufficient_precommitted_population"
        return report
    changed, rescued = _replay_all(
        examples, logits, thresholds=thresholds, prominence=prominence, policy=policy,
    )
    gate = _gate(base, changed, minimum_tp_gain=minimum_gain)
    report.update(candidate=_compact(changed), rescues_by_family=rescued, gate=gate,
                  decision="synthetic_gate_pass" if gate["pass"] else "synthetic_gate_failed")
    return report


def run() -> dict[str, Any]:
    _verify()
    if any(p.exists() for p in (RESULT, STATE, SELECTION)):
        raise RuntimeError("person-backed rescue trial already started")
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action="person-backed-exit-rescue-v1"):
        _write(STATE, {"stage": "reusing_old_train_only", "independent_opened": False})
        model, metadata, digest = source._source_model()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval().requires_grad_(False)
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        _cases_train, train_population, train_examples, train_logits, baseline = _source_batch(
            "train", model, device, thresholds, prominence,
        )
        _write(STATE, {"stage": "scoring_train_grid", "population": train_population,
                       "independent_opened": False})
        grid: list[dict[str, Any]] = []
        for delay in PROTOCOL["delays_ms"]:
            for span in PROTOCOL["source_min_span_ms"]:
                for gap in PROTOCOL["max_handoff_gap_ms"]:
                    policy = {"delay_ms": delay, "source_min_span_ms": span,
                              "max_handoff_gap_ms": gap}
                    candidate, rescues = _replay_all(
                        train_examples, train_logits,
                        thresholds=thresholds, prominence=prominence, policy=policy,
                    )
                    gate = _gate(
                        baseline, candidate, minimum_tp_gain=PROTOCOL["minimum_train_tp_gain"],
                    )
                    grid.append({"policy": policy, "candidate": _compact(candidate),
                                 "gate": gate, "rescues_by_family": rescues})
                    print(json.dumps({"phase": "rescue_train_grid", "policy": policy,
                                      "base": {k: baseline["confusion"][k] for k in ("tp", "fp", "fn")},
                                      "candidate": candidate["confusion"], "gate": gate}), flush=True)
        result: dict[str, Any] = {
            "schema_version": 1,
            "kind": "passage_person_backed_exit_rescue_v1_result",
            "date": "2026-11-08", "freeze_sha256": sha256_file(FREEZE),
            "source_p065_sha256": digest,
            "train_population": train_population, "train_baseline": _compact(baseline),
            "train_grid": grid,
            "independent_generated": False, "reviewed_real_used": False,
            "production_action": "none_P065_retained",
        }
        passing = [row for row in grid if row["gate"]["pass"]]
        if not passing:
            result.update(decision="reject_person_backed_rescue_on_prior_train",
                          next_action="Do not open fresh validation. Person-backed unused count pairs are not a safe replacement for learned exit evidence on consumed train worlds.")
            _write(RESULT, result)
            STATE.unlink(missing_ok=True)
            return result
        selected = min(passing, key=lambda row: (
            -row["gate"]["tp_delta"], row["gate"]["fp_delta"],
            row["policy"]["delay_ms"], -row["policy"]["source_min_span_ms"],
            row["policy"]["max_handoff_gap_ms"],
        ))
        policy = selected["policy"]
        _write(SELECTION, {"policy": policy, "train_only": True,
                           "freeze_sha256": sha256_file(FREEZE),
                           "p065_sha256": digest,
                           "selection": "max_safe_train_true_exit_gain"})
        result.update(selected_policy=policy, selection_sha256=sha256_file(SELECTION))
        _write(STATE, {"stage": "new_validation", "selected_policy": policy,
                       "independent_opened": False})
        validation = _evaluate_selected(
            "validation", policy, model, device, thresholds, prominence,
            minimum_gain=PROTOCOL["minimum_validation_tp_gain"],
        )
        result["validation"] = validation
        _verify()
        if validation["decision"] != "synthetic_gate_pass":
            result.update(decision="reject_person_backed_rescue_before_independent",
                          next_action="Do not change physical pair thresholds or augment consumed validation. Any new person-level learned proposal needs a new frozen experiment.")
            _write(RESULT, result)
            STATE.unlink(missing_ok=True)
            return result
        _write(STATE, {"stage": "independent_after_frozen_validation",
                       "selection_sha256": sha256_file(SELECTION), "independent_opened": True})
        independent = _evaluate_selected(
            "independent", policy, model, device, thresholds, prominence,
            minimum_gain=PROTOCOL["minimum_independent_tp_gain"],
        )
        result.update(independent_generated=True, independent=independent,
                      decision=("supports_incremental_runtime_and_blind_real_trial"
                                if independent["decision"] == "synthetic_gate_pass"
                                else "reject_person_backed_rescue_on_independent"),
                      next_action="No synthetic-only model can deploy: prove live P065 parity, source cadence and independent blind-reviewed real footage.")
        _write(RESULT, result)
        STATE.unlink(missing_ok=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--run", action="store_true")
    arguments = parser.parse_args()
    print(json.dumps(freeze() if arguments.freeze else run(), indent=2), flush=True)
