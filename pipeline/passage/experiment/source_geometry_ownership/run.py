"""Check whether repeated event *source geometry* identifies false echo exits.

Short source lifespan plus missing destination birth safely removed 4 synthetic
duplicates but also lost one legitimate multi-crossing TP. The crucial missing
information is whether the new short source resembles the source of an
already-emitted crossing. This causal, camera-local probe compares source
endpoint center/height (no actor identity or cross-camera ID) with preceding
exit proposals, while keeping P065 inference, support and settlement fixed.

One frozen, synthetic-only hypothesis. No model fitting, threshold tuning,
real-data selection, checkpoint changes or production modification.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.auxiliary_relation_event_path import run as base
from pipeline.passage.experiment.causal_event_owner import run as owner
from pipeline.passage.experiment.paired_support_ownership import run as prior
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.runtime_replay import settled_events_from_snapshot
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "source-geometry-ownership-information-v1-freeze-20261108.json"
RESULT = RECEIPTS / "source-geometry-ownership-information-v1-result-20261108.json"
RUN_STATE = RECEIPTS / "source-geometry-ownership-information-v1-run-state-20261108.json"
DATE = "2026-11-08"

PROTOCOL = {
    "echo_seed": 2026134001,
    "broad_seed": 2026134002,
    "echo_worlds": 192,
    "broad_counts": {
        "dense_crowd": 24, "local_multiplicity": 24, "multi_crossing": 12,
        "continuous_stream": 8, "handoff_robustness": 4,
        "tangential_edge_transfer": 8,
    },
    "broad_scale": 0.001,
    "fps": [15.0, 20.0, 30.0],
    "dataset_workers": 2,
    "echo_frames": 2,
    "source_observed_span_ms_max": 150.0,
    "prior_exit_ms_max": 2000.0,
    "source_cx_max_difference": 0.05,
    "source_cy_max_difference": 0.06,
    "source_height_max_relative_difference": 0.10,
    "must_lack_unique_destination_birth": True,
    "prior_exit_must_have_unique_destination_birth": True,
    "min_ghost_extra_duplicates": 3,
    "min_false_positive_reduction": 2,
    "min_duplicate_reduction": 2,
    "max_true_positive_loss": 0,
}


def _sources() -> dict[str, Path]:
    return {
        "launcher": Path(__file__),
        "prior_paired_result": prior.RESULT,
        "owner_source": Path(owner.__file__),
        "source_model": base.SOURCE,
        "feature_stream": ROOT / "pipeline/passage/scene_crossing.py",
        "evaluator": ROOT / "pipeline/passage/training/scene_crossing.py",
        "synthetic_generator": ROOT / "pipeline/passage/training/crowded_worlds.py",
    }


def _write(path: Path, data: Mapping[str, Any]) -> None:
    base._write_json(path, data)


def _verify() -> dict:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["protocol"] != PROTOCOL:
        raise RuntimeError("frozen source geometry protocol differs")
    for key, path in _sources().items():
        if frozen["sources"].get(key) != sha256_file(path):
            raise RuntimeError(f"source geometry owner file changed: {key}")
    return frozen


def _same_source(current: live._EndpointTrackSnapshot, prior_source: live._EndpointTrackSnapshot) -> bool:
    """A fixed, scale-aware same-camera footprint comparison, not ID linking."""
    return (
        abs(float(current.cx) - float(prior_source.cx)) <= PROTOCOL["source_cx_max_difference"]
        and abs(float(current.cy) - float(prior_source.cy)) <= PROTOCOL["source_cy_max_difference"]
        and abs(float(current.height) - float(prior_source.height))
        <= PROTOCOL["source_height_max_relative_difference"] * max(float(current.height), float(prior_source.height), .05)
    )


class SourceGeometryCapture(live.SceneCrossingSettlement):
    """Always emits original P065 events, recording hypothetical veto decisions."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.previous_sources: list[tuple[float, live._EndpointTrackSnapshot, bool]] = []
        self.veto_flags: list[float] = []
        self.veto_reasons: list[dict] = []

    def _emit_decoded(self, *, lane_index, decoded, emitted_at_ms, event_timestamp_ms=None, support_pair=None):
        now = float(emitted_at_ms)
        source = None
        destination_has_unique_birth = False
        if support_pair is not None:
            source_id = int(support_pair[1])
            destination_id = int(support_pair[3])
            source_edge = self._support_edge_lifecycle.get(source_id)
            if source_edge is not None and source_edge.kind == "loss":
                source = self._support_edge_endpoint.get(source_id)
            destination_edge = self._support_edge_lifecycle.get(destination_id)
            destination_has_unique_birth = bool(destination_edge is not None and destination_edge.kind == "birth")

        short_source = bool(source is not None and 0 <= float(source.observed_span_ms) <= PROTOCOL["source_observed_span_ms_max"])
        spatial_prior = bool(
            source is not None
            and any(
                0 <= now - prior_ms <= PROTOCOL["prior_exit_ms_max"]
                and prior_birth
                and _same_source(source, previous)
                for prior_ms, previous, prior_birth in self.previous_sources
            )
        )
        suppress = bool(
            decoded.direction == "exit"
            and short_source
            and not destination_has_unique_birth
            and spatial_prior
        )
        self.veto_flags.append(float(suppress))
        self.veto_reasons.append({
            "direction": str(decoded.direction),
            "has_source_loss": source is not None,
            "short_source": short_source,
            "missing_destination_birth": not destination_has_unique_birth,
            "prior_source_geometry_match": spatial_prior,
            "suppressed": suppress,
        })
        # Earlier proposals remain prior evidence regardless of hypothetical
        # output suppression; this keeps features unaffected by veto decisions.
        if decoded.direction == "exit" and source is not None:
            self.previous_sources.append((now, source, destination_has_unique_birth))
            self.previous_sources = [row for row in self.previous_sources if now - row[0] <= PROTOCOL["prior_exit_ms_max"]]
        return super()._emit_decoded(
            lane_index=lane_index, decoded=decoded,
            emitted_at_ms=emitted_at_ms, event_timestamp_ms=event_timestamp_ms,
            support_pair=support_pair,
        )


@torch.inference_mode()
def _capture(example, logits: torch.Tensor, *, thresholds, prominence):
    settlement = SourceGeometryCapture(run_id=example.world_id, thresholds=thresholds, peak_prominence=prominence)
    frames = training._calibration_frames(example)
    for i, (frame, probabilities) in enumerate(zip(frames, torch.sigmoid(logits).tolist(), strict=True)):
        if example.endpoint_edges:
            settlement._record_support_endpoint_lifecycle(example.endpoint_edges[i])
        settlement.settle_frame(frame, probabilities)
    if frames:
        settlement.flush(float(frames[-1].timestamp_ms) + settlement.settle_ms)
    events = tuple(settled_events_from_snapshot({"events": list(settlement._events)}, stream_id=example.world_id))
    if not (len(events) == len(settlement.veto_flags) == len(settlement.veto_reasons)):
        raise AssertionError("settled P065 events and geometric proposal flags disagree")
    return events, torch.tensor(settlement.veto_flags, dtype=torch.float32), settlement.veto_reasons


def freeze() -> dict:
    if any(path.exists() for path in (FREEZE, RUN_STATE, RESULT)):
        raise RuntimeError("source geometry owner already frozen or run")
    rejected = json.loads(prior.RESULT.read_text(encoding="utf-8"))
    if rejected.get("decision") != "close_paired_support_ownership_rule" or rejected["gate"]["tp_delta"] != -1:
        raise RuntimeError("missing prerequisite paired support veto TP-loss evidence")
    # Simple geometry control is invented, not sampled from consumed cohorts.
    a = live._EndpointTrackSnapshot(0, .44, .55, .23, .8, None, None, 0, 0)
    b = live._EndpointTrackSnapshot(1, .45, .54, .22, .8, None, None, 0, 0)
    c = live._EndpointTrackSnapshot(1, .70, .55, .22, .8, None, None, 0, 0)
    if not _same_source(a, b) or _same_source(a, c):
        raise RuntimeError("source geometry fixed comparator smoke failed")
    payload = {
        "schema_version": 1,
        "kind": "passage_source_geometry_ownership_information_v1_freeze",
        "date": DATE, "status": "frozen_before_new_synthetic_generation",
        "question": "Can a causal same-camera source footprint comparison avoid the genuine second-crossing loss of source/destination-support-only vetoes?",
        "protocol": PROTOCOL,
        "decision_rule": "Veto an exit proposal only if it is a repeat within 2 seconds; has a <=150ms unique source loss; lacks an unambiguous destination birth; and its source cx/cy/height nearly match an earlier exit proposal source that DID have unique destination birth. No source/destination or tracker ID values are features.",
        "safety": "Require >=2 fewer false events and duplicates with zero TP loss and no family regression, otherwise close. No change to P065 event support, decoder or settlement accounting.",
        "data_policy": "Synthetic information only; no independent/fresh candidate or reviewed real selection",
        "production_action": "none_P065_retained",
        "sources": {name: sha256_file(path) for name, path in _sources().items()},
    }
    _write(FREEZE, payload)
    return payload


def run() -> dict:
    _verify()
    if RUN_STATE.exists() or RESULT.exists():
        raise RuntimeError("source geometry information probe already started")
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action="source-geometry-ownership-information-v1"):
        _write(RUN_STATE, {"date": DATE, "stage": "building_new_synthetic_worlds"})
        broad = owner._broad("source-geometry-v1-broad", PROTOCOL["broad_seed"], PROTOCOL["broad_counts"])
        echo, info = owner._echo_examples("source-geometry-v1-echo", PROTOCOL["echo_seed"], PROTOCOL["echo_worlds"])
        examples = [*broad, *echo]
        if len({e.world_id for e in examples}) != len(examples):
            raise RuntimeError("source geometry worlds collide")
        _verify()
        model, metadata, digest = base._source_model()
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        _write(RUN_STATE, {"date": DATE, "stage": "scoring_p065_geometry", "worlds": len(examples)})
        cache = []
        population = Counter()
        for index, example in enumerate(examples):
            logits = training._logits_for_examples(model, [example], device=torch.device("cpu"))[0]
            events, scores, diagnostic = _capture(example, logits, thresholds=thresholds, prominence=prominence)
            cache.append({"example": example, "events": events, "mask": scores})
            population["worlds"] += 1
            population["events"] += len(events)
            population["vetoed"] += int(scores.sum())
            for row in diagnostic:
                for name in ("has_source_loss", "short_source", "missing_destination_birth", "prior_source_geometry_match"):
                    population[name] += int(row[name])
            if (index + 1) % 60 == 0:
                print(json.dumps({"phase": "source_geometry_events", "worlds": index + 1, "total": len(examples), "vetoed": population["vetoed"]}), flush=True)
        _verify()
        masks = [row["mask"] for row in cache]
        before = owner._score(cache, None, None)
        after = owner._score(cache, masks, 0.5)
        names = sorted({e.family for e in examples})
        family = {
            name: {
                "before": base._compact(owner._score(cache, None, None, family=name)),
                "after": base._compact(owner._score(cache, masks, 0.5, family=name)),
                "vetoed": sum(int(row["mask"].sum()) for row in cache if row["example"].family == name),
            }
            for name in names
        }
        def diff(key: str) -> int:
            if key in {"tp", "fp", "fn"}:
                return int(after["confusion"][key]) - int(before["confusion"][key])
            return int(after[key]) - int(before[key])
        ghost_dup = sum(row["before"]["duplicates"] for name, row in family.items() if name.endswith("_ghost"))
        clean_dup = sum(row["before"]["duplicates"] for name, row in family.items() if name.endswith("_clean"))
        checks = {
            "ghost_duplicate_population": ghost_dup - clean_dup >= PROTOCOL["min_ghost_extra_duplicates"],
            "lower_false_events": -diff("fp") >= PROTOCOL["min_false_positive_reduction"],
            "lower_duplicates": -diff("duplicates") >= PROTOCOL["min_duplicate_reduction"],
            "zero_true_positive_loss": diff("tp") >= -PROTOCOL["max_true_positive_loss"],
            "no_wrong_direction_increase": diff("wrong_direction") <= 0,
            "no_family_error_increase": all(
                row["after"]["fp"] + row["after"]["fn"] <= row["before"]["fp"] + row["before"]["fn"]
                for row in family.values()
            ),
        }
        gate = {
            "pass": all(checks.values()), "checks": checks,
            "tp_delta": diff("tp"), "fp_delta": diff("fp"), "fn_delta": diff("fn"),
            "duplicate_delta": diff("duplicates"), "wrong_direction_delta": diff("wrong_direction"),
            "baseline_echo_extra_duplicates": ghost_dup - clean_dup,
        }
        result = {
            "kind": "passage_source_geometry_ownership_information_v1_result", "schema_version": 1,
            "date": DATE,
            "decision": "supports_fresh_source_geometry_ownership_trial" if gate["pass"] else "close_source_geometry_ownership_rule",
            "source_p065_sha256": digest, "freeze_sha256": sha256_file(FREEZE),
            "broad_worlds": len(broad), "echo_examples": len(echo), "echo_population": info,
            "population": dict(sorted(population.items())),
            "baseline": base._compact(before), "counterfactual": base._compact(after),
            "family_comparison": family, "gate": gate,
            "data_policy": "consumed synthetic information only; reviewed real and independent untouched",
            "production_action": "none_P065_retained",
            "next_action": "If supported, freeze an independent seeded causal-source-memory candidate and prove runtime parity; otherwise stop this geometry signature without tuning on consumed cases.",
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
