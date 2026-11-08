"""Recover missing second exits from a physical person leaving the camera edge.

Prior person-backed support pairs recovered three old-train genuine exits but
added 21 false events. The *unfitted, already consumed train* provenance probe
found all three true recoveries had fast outward source motion at the inside
image edge; no false recovery did. This trial freezes that geometric rule,
keeps P065's neural and support path unchanged, and tests genuinely new worlds.

Original P065 predictions are never removed, reweighted, or delayed by the
sidecar. Only a second, physically backed exit may be added; its local tracker
keys serve for support equality, never learned cross-camera identity.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from pipeline.passage.experiment.auxiliary_relation_event_path import run as source
from pipeline.passage.experiment.causal_token_echo import run as births
from pipeline.passage.experiment.post_crossing_detector_echo import run as echo
from pipeline.passage.experiment.post_handoff_route_churn import run as route
from pipeline.passage.experiment.support_pair_rescue import run as prior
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
from pipeline.passage.training.train import samples_for_world, _truth_events

ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "moving-edge-second-exit-v1-freeze-20261108.json"
RESULT = RECEIPTS / "moving-edge-second-exit-v1-result-20261108.json"
STATE = ROOT / "pipeline/passage/experiment/moving_edge_second_exit/output/state-v1.json"
SELECTED = ROOT / "pipeline/passage/experiment/moving_edge_second_exit/output/selected-v1.json"

PROTOCOL = {
    "training_overlap": "same_128_already_consumed_person_backed_exit_rescue_train",
    "train_policy": "replay_prior_accepted_1500ms_500ms_source_span_1600ms_handoff",
    "validation_seed": 2026135402, "independent_seed": 2026135403,
    "validation_worlds": 240, "independent_worlds": 240,
    "validation_broad_seed": 2026135412, "independent_broad_seed": 2026135413,
    "broad_each": 16,
    "source_motion_min_abs_vx_750": 0.35,
    "source_near_edge_max_fraction": 0.2,
    "source_motion_direction": "vx_points_toward_nearest_horizontal_image_boundary",
    "prior_confirmed_p065_exit_lookback_ms": 5000.0,
    "rescue_delay_ms": 1500.0,
    "minimum_source_observed_span_ms": 500.0,
    "maximum_cross_camera_gap_ms": 1600.0,
    "selection": "single_fixed_rule_train_only_sanity_not_a_threshold_grid",
    "minimum_train_tp_gain": 2,
    "minimum_validation_tp_gain": 2,
    "minimum_independent_tp_gain": 2,
    "required_validation_echo_worlds_each": 20,
    "required_validation_double_exit_misses": 2,
    "no_fp_fn_duplicate_wrong_direction_or_family_regressions": True,
}


def _sources() -> dict[str, Path]:
    return {
        "runner": Path(__file__), "p065": source.SOURCE,
        "previous_causal_pair_implementation": Path(prior.__file__),
        "previous_negative_result": prior.RESULT,
        "p065_settlement": ROOT / "pipeline/passage/scene_crossing.py",
        "scorer": ROOT / "pipeline/passage/training/scene_crossing.py",
        "truth": ROOT / "pipeline/passage/training/train.py",
        "world_generator": ROOT / "pipeline/passage/training/crowded_worlds.py",
        "echo_generator": Path(echo.__file__),
        "birth_case": Path(births.__file__),
        "runtime_replay": Path(route.__file__),
        "tests": ROOT / "pipeline/passage/experiment/moving_edge_second_exit/test/test_run.py",
    }


def _write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    source._write_json(path, value)


def freeze() -> dict[str, Any]:
    if any(p.exists() for p in (FREEZE, RESULT, STATE, SELECTED)):
        raise RuntimeError("v1 moving-edge rescue already frozen or started")
    previous = json.loads(prior.RESULT.read_text(encoding="utf-8"))
    if previous.get("decision") != "reject_person_backed_rescue_on_prior_train":
        raise RuntimeError("previous generic pair negative finding unavailable")
    payload = {
        "schema_version": 1, "kind": "moving_edge_second_exit_v1_freeze",
        "date": "2026-11-08", "status": "frozen_before_new_validation_generation",
        "hypothesis": "Only fast outward boundary departures carrying a mature inside track, followed by a person-backed outside birth and a previously confirmed P065 exit, can safely recover the second true exit from unused support.",
        "protocol": PROTOCOL,
        "training_evidence": "Prior spent training worlds: 3 helpful pairs had source vx -0.43..-0.47 and edge cx 0.04..0.13; 21 nonhelpful pairs had source |vx| <=0.33 and cx 0.24..0.52. Physical orientation mirrored by symmetric right-edge rule.",
        "validation": "New source generation and frozen rule, minimum 2 true exits gained with zero total or per-family FP/FN/TP/duplicate/direction regression. No threshold changes after seeing validation.",
        "independent": "Open only if validation passes. Never promote based on synthetic score alone; require incremental runtime equivalence, real blind review and Jetson resource headroom.",
        "sources": {name: sha256_file(path) for name, path in _sources().items()},
        "production_action": "none_P065_retained",
    }
    _write(FREEZE, payload)
    return payload


def _verify() -> None:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["protocol"] != PROTOCOL or any(
        frozen["sources"].get(name) != sha256_file(path)
        for name, path in _sources().items()
    ):
        raise RuntimeError("frozen moving-edge rule or source bytes changed")


def outward_edge_source(snapshot: Any) -> bool:
    """Camera-relative physical direction only; no actor identity or labels."""
    cx = float(snapshot.cx)
    vx = float(snapshot.vx_750)
    edge = PROTOCOL["source_near_edge_max_fraction"]
    speed = PROTOCOL["source_motion_min_abs_vx_750"]
    return (0.0 <= cx <= edge and vx <= -speed) or (1.0 - edge <= cx <= 1.0 and vx >= speed)


class FastEdgeSecondExit(prior.PersonBackedExitRescue):
    """Apply motion gate *only* in the optional rescue, never to P065 peaks."""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self._in_rescue = False
        self._prior_p065_exit = False
        self._sidecar_event_ids: set[str] = set()

    def _try_rescue(self, now_ms: float) -> None:
        lookback = PROTOCOL["prior_confirmed_p065_exit_lookback_ms"]
        self._prior_p065_exit = any(
            raw["direction"] == "exit"
            and raw["event_id"] not in self._sidecar_event_ids
            and 0.0 <= now_ms - float(raw["emitted_at_ms"]) <= lookback
            for raw in self._events
        )
        before = len(self._events)
        self._in_rescue = True
        try:
            super()._try_rescue(now_ms)
        finally:
            self._in_rescue = False
        for new in list(self._events)[before:]:
            self._sidecar_event_ids.add(new["event_id"])

    def _cross_camera_support_pair(self, **kwargs):
        pair = super()._cross_camera_support_pair(**kwargs)
        if pair is None or not self._in_rescue:
            return pair
        snapshot = self._support_edge_endpoint.get(int(pair[1]))
        if not self._prior_p065_exit or snapshot is None or not outward_edge_source(snapshot):
            return None
        return pair


def _cases(split: str):
    """Keep the old train exactly; fresh splits have never consumed seeds."""
    if split == "train":
        return prior._cases("train")
    worlds = generate_local_multiplicity_worlds(
        PROTOCOL[f"{split}_worlds"],
        split=f"moving-edge-second-exit-v1-{split}",
        base_seed=PROTOCOL[f"{split}_seed"],
    )
    result = []
    population = Counter()
    for world in worlds:
        if world.pattern not in births.PATTERNS:
            continue
        item = CurriculumWorld(family=world.pattern, world=world)
        built = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
        if built.tape is None:
            raise RuntimeError("local synthetic world lacks source tape")
        actor = next((t.actor_id for t in _truth_events(item) if t.direction == "exit"), None)
        if actor is None:
            actor = next((p.actor_id for p in world.actors if p.scenario == "inside_passby"), None)
        if actor is None:
            raise RuntimeError("source inside actor unavailable")
        destination = actor
        if not any(r.get("actor_id") == actor and r.get("camera_role") == "outside"
                   for r in built.scorer_labels):
            destination = next((p.actor_id for p in world.actors if p.scenario == "hall_passby"), "")
        injected, metadata = echo._inject(
            built.tape, built.scorer_labels, actor=actor, destination_actor=destination,
            echo_frames=2, destination_rebirth=False,
        )
        if int(metadata.get("ghost_frames", 0)) != 2:
            continue
        original_ids = {births._key(row) for row in built.tape.observations}
        ghost_ids = frozenset({births._key(row) for row in injected.observations} - original_ids)
        if len(ghost_ids) != 1:
            raise RuntimeError("injected ghost is not a single tracker route")
        observable = frozenset(built.observable_event_keys)
        result.extend((
            births.Case(item, built.tape, observable, f"echo_{world.pattern}_clean"),
            births.Case(item, injected, observable, f"echo_{world.pattern}_ghost", ghost_ids),
            births.Case(item, births._jitter_ghost(injected, ghost_ids, world_id=world.world_id),
                        observable, f"echo_{world.pattern}_jitter", ghost_ids),
        ))
        population[world.pattern] += 1
    for index, (family, generator) in enumerate((
        ("dense_crowd", generate_dense_crowd_worlds),
        ("multi_crossing", generate_multi_crossing_worlds),
        ("continuous_stream", generate_continuous_stream_worlds),
    )):
        for world in generator(
            PROTOCOL["broad_each"],
            split=f"moving-edge-second-exit-v1-{split}-{family}",
            base_seed=PROTOCOL[f"{split}_broad_seed"] + 101 * index,
        ):
            item = CurriculumWorld(family=family, world=world)
            built = samples_for_world(item, retain_scorer_labels=False, start_observe_seconds=1.0)
            if built.tape is None:
                raise RuntimeError("broad world lacks replay tape")
            result.append(births.Case(
                item, built.tape, frozenset(built.observable_event_keys), family,
            ))
    return result, {"cases": len(result), "eligible_echo_worlds": dict(population),
                    "broad_cases": sum(c.family in ("dense_crowd", "multi_crossing", "continuous_stream")
                                       for c in result)}


def _replay(example, logits, *, thresholds, prominence):
    owner = FastEdgeSecondExit(
        run_id=example.world_id, thresholds=thresholds, peak_prominence=prominence,
        delay_ms=PROTOCOL["rescue_delay_ms"],
        min_source_span_ms=PROTOCOL["minimum_source_observed_span_ms"],
        max_gap_ms=PROTOCOL["maximum_cross_camera_gap_ms"],
    )
    frames = scoring._calibration_frames(example)
    for index, (frame, probabilities) in enumerate(zip(
        frames, torch.sigmoid(logits).tolist(), strict=True,
    )):
        if example.endpoint_edges:
            owner._record_support_endpoint_lifecycle(example.endpoint_edges[index])
        owner.settle_frame(frame, probabilities)
    if frames:
        owner.flush(float(frames[-1].timestamp_ms) + owner.settle_ms)
    return tuple(settled_events_from_snapshot(
        {"events": list(owner._events)}, stream_id=example.world_id,
    )), owner.rescue_events


def _evaluate(split: str, model, device, thresholds, prominence, *, min_gain: int):
    cases, population = _cases(split)
    examples = [prior._arm_truth(births._model_example(case, case.tape)) for case in cases]
    logits = scoring._logits_for_examples(model, examples, device=device)
    baseline = scoring._evaluate_logits(
        examples, logits, thresholds=thresholds, peak_prominence=prominence,
    )
    coverage = prior._population_gate(population, baseline) if split != "train" else None
    output: dict[str, Any] = {
        "population": population,
        "baseline": prior._compact(baseline),
        "source_coverage": coverage,
    }
    if coverage is not None and not coverage["pass"]:
        output["decision"] = "source_population_does_not_cover_missed_double_exits"
        return output
    results = []
    rescue_counts = Counter()
    for example, scores in zip(examples, logits, strict=True):
        events, count = _replay(example, scores, thresholds=thresholds, prominence=prominence)
        results.append(events)
        rescue_counts[example.family] += count
    candidate = prior._score_events(examples, results)
    gate = prior._gate(baseline, candidate, minimum_tp_gain=min_gain)
    output.update(candidate=prior._compact(candidate),
                  rescue_proposals_by_family=dict(rescue_counts), gate=gate,
                  decision="synthetic_gate_pass" if gate["pass"] else "synthetic_gate_failed")
    return output


def run() -> dict[str, Any]:
    _verify()
    if any(p.exists() for p in (RESULT, STATE, SELECTED)):
        raise RuntimeError("moving-edge rescue trial already started")
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action="moving-edge-second-exit-v1"):
        _write(STATE, {"stage": "replaying_previously_consumed_train", "independent_opened": False})
        model, metadata, digest = source._source_model()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval().requires_grad_(False)
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        train = _evaluate("train", model, device, thresholds, prominence,
                          min_gain=PROTOCOL["minimum_train_tp_gain"])
        result: dict[str, Any] = {
            "schema_version": 1, "kind": "passage_moving_edge_second_exit_v1_result",
            "date": "2026-11-08", "freeze_sha256": sha256_file(FREEZE),
            "source_p065_sha256": digest,
            "train": train,
            "independent_generated": False, "reviewed_real_used": False,
            "production_action": "none_P065_retained",
        }
        print(json.dumps({"phase": "train_physical_outbound_rule", "baseline": train["baseline"],
                          "candidate": train.get("candidate"), "gate": train.get("gate")}), flush=True)
        if train["decision"] != "synthetic_gate_pass":
            result.update(decision="reject_moving_edge_rescue_on_prior_train",
                          next_action="Do not open new validation if simple directional person provenance fails already consumed training worlds.")
            _write(RESULT, result)
            STATE.unlink(missing_ok=True)
            return result
        _write(SELECTED, {
            "rule": "outward_fast_source_edge_with_prior_P065_exit_and_backed_arrival",
            "protocol": PROTOCOL, "freeze_sha256": sha256_file(FREEZE),
            "source_p065_sha256": digest,
            "train_only_selection": True,
        })
        result["selected_rule_sha256"] = sha256_file(SELECTED)
        _write(STATE, {"stage": "new_validation", "selected_sha256": sha256_file(SELECTED),
                       "independent_opened": False})
        validation = _evaluate(
            "validation", model, device, thresholds, prominence,
            min_gain=PROTOCOL["minimum_validation_tp_gain"],
        )
        result["validation"] = validation
        _verify()
        if validation["decision"] != "synthetic_gate_pass":
            result.update(decision="reject_moving_edge_rescue_before_independent",
                          next_action="Do not tune frozen geometry thresholds or expand consumed validation; new person-level supervision is necessary.")
            _write(RESULT, result)
            STATE.unlink(missing_ok=True)
            return result
        _write(STATE, {"stage": "independent_after_validation_pass", "independent_opened": True,
                       "selected_sha256": sha256_file(SELECTED)})
        independent = _evaluate(
            "independent", model, device, thresholds, prominence,
            min_gain=PROTOCOL["minimum_independent_tp_gain"],
        )
        result.update(
            independent_generated=True, independent=independent,
            decision=("supports_incremental_runtime_and_real_blind_review"
                      if independent["decision"] == "synthetic_gate_pass"
                      else "reject_moving_edge_rescue_on_independent"),
            next_action="No deployment from synthetic evidence. Prove production incremental parity, CPU limits and independently blind-reviewed school recordings before any promotion.",
        )
        _write(RESULT, result)
        STATE.unlink(missing_ok=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2), flush=True)
