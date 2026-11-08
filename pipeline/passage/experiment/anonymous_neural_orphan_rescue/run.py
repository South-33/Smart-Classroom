"""Synthetic-only high-confidence gate for P065 crossings denied by settlement.

Conservatively rescue a strong, unmatched decoded P065 peak only after both the
normal support deadline and a same-direction settled-peer window expire.
Requires no physical identity, track owner or cross-camera person association.
This is an offline research probe; timing and incremental parity are not yet
qualified for the live worker.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence

import torch

from pipeline.passage.scene_crossing import (
    EVENT_SUPPORT_MAX_DELAY_MS,
    SceneCrossingDecoder,
    DecodedCrossing,
    load_scene_crossing_checkpoint,
)
from pipeline.passage.settlement import SettledEvent
from pipeline.passage.training.scene_crossing import (
    _batched_logits_for_examples,
    _events_for_logits,
    build_examples,
)
from pipeline.passage.training.train import (
    DEFAULT_EVENT_ASSOCIATION_MS,
    _match_events_to_truth,
    _score_settled_events,
)


TEACHER = Path("pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt")
OUT = Path("pipeline/passage/experiment/anonymous_neural_orphan_rescue/output")
MIN_CONFIDENCE = 0.70
PEER_WINDOW_MS = 2000.0
RESCUE_DELAY_MS = EVENT_SUPPORT_MAX_DELAY_MS + PEER_WINDOW_MS


@dataclass(frozen=True)
class Population:
    name: str
    seed: int
    scale: float
    multi_crossing: int
    continuous_stream: int
    local_multiplicity: int
    dense_crowd: int


def populations(smoke: bool) -> tuple[Population, Population]:
    if smoke:
        return (
            Population("orphan-v2-smoke-validation", 2026111051, .001, 10, 8, 8, 36),
            Population("orphan-v2-smoke-holdout", 2026111052, .001, 10, 8, 8, 36),
        )
    return (
        Population("orphan-v2-validation", 2026111061, .004, 30, 24, 24, 96),
        Population("orphan-v2-holdout", 2026111062, .004, 30, 24, 24, 96),
    )


def load_population(spec: Population, *, workers: int):
    return build_examples(
        split=f"anonymous-neural-{spec.name}",
        scale=spec.scale,
        seed=spec.seed,
        multi_crossing=spec.multi_crossing,
        continuous_stream=spec.continuous_stream,
        local_multiplicity=spec.local_multiplicity,
        dense_crowd=spec.dense_crowd,
        handoff_robustness=0,
        dataset_workers=workers,
    )


def neural_peaks(example, logits: torch.Tensor, *, thresholds, prominence: float):
    """Mirror P065's two independent decoder lanes before support settlement."""
    probabilities = logits.sigmoid().tolist()
    decoded: list[tuple[int, DecodedCrossing]] = []
    for lane in range(len(thresholds)):
        decoder = SceneCrossingDecoder(thresholds[lane], peak_prominence=prominence)
        for timestamp, scores in zip(example.timestamps_ms.tolist(), probabilities, strict=True):
            decoded.extend((lane, event) for event in decoder.observe_probabilities(
                timestamp, tuple(row[lane] for row in scores),
            ))
    return tuple(decoded)


def orphan_rescues(
    baseline: Sequence[SettledEvent],
    decoded: Sequence[tuple[int, DecodedCrossing]],
    *,
    stream_id: str,
) -> tuple[SettledEvent, ...]:
    """Use only P065 outputs and neural peaks; never look at truth labels.

    Keep strongest peaks before applying a same-direction refractory window.
    An omitted support edge is not proof of a crossing; the fixed high neural
    threshold and peer exclusions must survive independent hard negatives.
    """
    candidates = []
    for lane, peak in decoded:
        if peak.confidence < MIN_CONFIDENCE:
            continue
        if any(
            event.direction == peak.direction
            and event.evidence_timestamps_ms
            and abs(float(event.evidence_timestamps_ms[0]) - peak.evidence_timestamp_ms)
            <= PEER_WINDOW_MS
            for event in baseline
        ):
            continue
        candidates.append((lane, peak))

    # Suppress duplicate primary/overflow orphan peaks without using physical
    # identity. Evidence timestamp and direction are the only association keys.
    selected: list[tuple[int, DecodedCrossing]] = []
    for lane, peak in sorted(candidates, key=lambda row: (
        -row[1].confidence, row[1].evidence_timestamp_ms, row[0]
    )):
        if any(
            previous.direction == peak.direction
            and abs(previous.evidence_timestamp_ms - peak.evidence_timestamp_ms)
            <= PEER_WINDOW_MS
            for _lane, previous in selected
        ):
            continue
        selected.append((lane, peak))

    return tuple(
        SettledEvent(
            stream_id=stream_id,
            direction=peak.direction,
            emitted_at_ms=max(
                peak.decision_timestamp_ms,
                peak.evidence_timestamp_ms + RESCUE_DELAY_MS,
            ),
            evidence_ids=(f"{stream_id}:neural-orphan:{lane}:{i}",),
            evidence_timestamps_ms=(peak.evidence_timestamp_ms,),
            settlement="single",
        )
        for i, (lane, peak) in enumerate(sorted(selected, key=lambda row: (
            row[1].evidence_timestamp_ms, row[0]
        )))
    )


def score(worlds, logits_rows, *, thresholds, prominence: float):
    original = []
    rescues = []
    merged = []
    original_by_world = []
    merged_by_world = []
    truths = []
    observable = set()
    family = {}
    for world, logits in zip(worlds, logits_rows, strict=True):
        events = _events_for_logits(world, logits, thresholds=thresholds,
                                   peak_prominence=prominence)
        extra = orphan_rescues(events, neural_peaks(world, logits,
            thresholds=thresholds, prominence=prominence), stream_id=world.world_id)
        baseline = tuple(events)
        candidate = tuple(sorted((*baseline, *extra), key=lambda e: (
            e.emitted_at_ms, e.direction, e.evidence_ids,
        )))
        original_by_world.append(baseline)
        merged_by_world.append(candidate)
        original.extend(baseline)
        merged.extend(candidate)
        rescues.extend(extra)
        truths.extend(world.truth_events)
        observable.update(world.observable_event_keys)
        family[world.world_id] = world.family

    def measured(events):
        report = _score_settled_events(
            events, truth_events=truths, observable_event_keys=frozenset(observable),
            family_by_stream=family,
        )
        return {**report["confusion"], "duplicates": report["duplicates"],
                "wrong_direction": report["wrong_direction"],
                "precision": report["precision"], "recall": report["recall"],
                "by_family": report["by_family"],
                "deadline_recall_ms": report["deadline_recall_ms"]}

    lost_truths = []
    for world, before, after in zip(worlds, original_by_world, merged_by_world, strict=True):
        _, _, old = _match_events_to_truth(before, world.truth_events,
            event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS)
        _, _, new = _match_events_to_truth(after, world.truth_events,
            event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS)
        lost_truths.extend((world.world_id, index) for index in old - new)
    return {
        "baseline": measured(original), "candidate": measured(merged),
        "extra_proposals": len(rescues),
        "previously_matched_truths_lost": len(lost_truths),
        "lost_truth_preview": lost_truths[:10],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if not torch.cuda.is_available():
        parser.error("Use development laptop CUDA, not Jetson")
    device = torch.device("cuda")
    teacher, metadata, teacher_sha = load_scene_crossing_checkpoint(TEACHER)
    teacher = teacher.to(device).eval()
    thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    selected = populations(args.smoke)
    validation = load_population(selected[0], workers=args.workers)
    logits = _batched_logits_for_examples(teacher, validation,
                                         batch_size=24, device=device)
    first = score(validation, logits, thresholds=thresholds, prominence=prominence)
    print(json.dumps({"phase": "validation", "population": asdict(selected[0]),
                      "result": first}), flush=True)
    passed = (first["previously_matched_truths_lost"] == 0
              and first["candidate"]["fp"] == first["baseline"]["fp"]
              and first["candidate"]["tp"] > first["baseline"]["tp"])
    report = {
        "schema_version": 1,
        "kind": "passage_anonymous_neural_orphan_rescue_v2",
        "p065_sha256": teacher_sha,
        "synthetic_only": True,
        "real_data_used": False,
        "rule": {"min_confidence": MIN_CONFIDENCE,
                 "peer_window_ms": PEER_WINDOW_MS,
                 "rescue_delay_ms": RESCUE_DELAY_MS},
        "populations": [asdict(spec) for spec in selected],
        "worlds": {"validation": len(validation)},
        "validation": first,
        "holdout": "unopened",
        "decision": "development_safety_rejection" if not passed else "selected_before_holdout",
        "production_action": "none_P065_retained",
    }
    if passed:
        holdout = load_population(selected[1], workers=args.workers)
        logits = _batched_logits_for_examples(teacher, holdout,
                                             batch_size=24, device=device)
        independent = score(holdout, logits, thresholds=thresholds,
                            prominence=prominence)
        report["holdout"] = independent
        report["worlds"]["holdout"] = len(holdout)
        report["decision"] = (
            "promising_synthetic_only"
            if independent["previously_matched_truths_lost"] == 0
            and independent["candidate"]["fp"] == independent["baseline"]["fp"]
            and independent["candidate"]["tp"] > independent["baseline"]["tp"]
            else "holdout_safety_rejection"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    name = "v2-smoke.json" if args.smoke else "v2-result.json"
    (OUT / name).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"phase": "result", "decision": report["decision"],
                      "holdout": report["holdout"], "path": str(OUT / name)}), flush=True)


if __name__ == "__main__":
    main()
