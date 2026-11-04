"""Census frozen-P065 raw exit peaks as bounded close-event proposals.

This is a synthetic-only structural information gate. The already-qualified
pre-settlement P065 burst owner remains authoritative. Inside each owned burst,
the census asks whether raw local maxima from the frozen P065 exit head contain
one distinct temporal proposal for each residual observable exit before the
installed threshold/prominence decoder removes it.

No threshold, prominence, model weight, settlement rule, tracker setting or
event is changed. Raw peaks from both P065 lanes that land within the installed
150 ms refractory interval are collapsed to one proposal so simultaneous lane
responses cannot fake multiplicity. A proposal represents truth only inside the
existing 225 ms training heatmap radius. Passing authorizes only a separately
frozen joint proposal-selection information model; failing closes raw P065 peak
proposals before training.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.settlement import SettledEvent
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import (
    require_stable_source_binding,
    sha256_file,
    source_bindings,
)
from pipeline.passage.training.train import (
    DEFAULT_EVENT_ASSOCIATION_MS,
    _match_events_to_truth,
)


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
QUALIFIED_BURST = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "pre-settlement-burst-stratified-census-20261104.json"
)
POOL_CLOSURE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-pool-component-isolation-census-v5-20261104.json"
)
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-raw-peak-proposal-census-v1-freeze-20261104.json"
)
SMOKE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-raw-peak-proposal-census-v1-smoke-20261104.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-raw-peak-proposal-census-v1-20261104.json"
)

TECHNICAL_SEED = 2026120020
SCIENTIFIC_SEED = 2026120030
SOURCE_COUNTS = {
    "multi_crossing": 120,
    "local_multiplicity": 120,
}
SMOKE_COUNTS = {
    "multi_crossing": 12,
    "local_multiplicity": 12,
}
PROTOCOL = {
    "technical_seed": TECHNICAL_SEED,
    "scientific_seed": SCIENTIFIC_SEED,
    "source_counts": SOURCE_COUNTS,
    "source_fps": [15.0, 20.0, 30.0],
    "history_ms": 1500.0,
    "wait_ms": 1500.0,
    "close_gap_ms": 750.0,
    "proposal_merge_ms": float(live.PEAK_REFRACTORY_MS),
    "truth_support_ms": float(training.EVENT_HEATMAP_RADIUS_MS),
    "max_residual_events_per_burst": 2,
    "proposal_source": "frozen_P065_exit_head_three_sample_local_maxima",
    "decoder": "installed_P065_unchanged",
}
PATTERN_SELECTION = {
    "multi_crossing": ("triple_exit_close", "triple_exit_staggered"),
    "local_multiplicity": ("local_double_exit", "local_exit_single_confuser"),
}
GATE = {
    "supervised_bursts_min": 80,
    "zero_residual_bursts_min": 40,
    "positive_residual_bursts_min": 16,
    "residual_truth_events_min": 18,
    "local_residual_truth_events_min": 4,
    "multi_residual_truth_events_min": 10,
    "triple_close_residual_truth_events_min": 8,
    "count2_bursts_min": 2,
    "raw_peak_coverage_min": 0.80,
    "local_raw_peak_coverage_min": 0.80,
    "multi_raw_peak_coverage_min": 0.80,
    "triple_close_raw_peak_coverage_min": 0.80,
    "count2_complete_raw_burst_coverage_min": 0.75,
    "raw_candidate_p95_max": 24,
    "overflow_bursts_max": 0,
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
        local_multiplicity=int(values["local_multiplicity"]),
    )


def _selected_items(
    *, seed: int, counts: Mapping[str, int]
) -> tuple[tuple[Any, ...], dict[str, int]]:
    items = build_curriculum(
        split="close-raw-peak-proposal-census",
        counts=_counts(counts),
        base_seed=int(seed),
    )
    selected = []
    population = Counter()
    for item in items:
        family = str(item.family)
        pattern = str(getattr(item.world, "pattern", "unknown"))
        allowed = PATTERN_SELECTION.get(family)
        if allowed is None or pattern not in allowed:
            continue
        population[(family, pattern)] += 1
        selected.append(
            training._apply_source_fps_domain_randomization(
                item,
                PROTOCOL["source_fps"],
            )
        )
    return tuple(selected), {
        f"{family}:{pattern}": int(count)
        for (family, pattern), count in sorted(population.items())
    }


def _example_for_item(item: Any) -> training.SceneCrossingExample:
    return training._example_for_item(item)


def _decoded_exit_peaks(
    example: training.SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> list[dict[str, Any]]:
    probabilities = torch.sigmoid(logits.detach().cpu()).tolist()
    decoders = tuple(
        live.SceneCrossingDecoder(
            thresholds[lane],
            peak_prominence=peak_prominence,
        )
        for lane in range(len(thresholds))
    )
    peaks: list[dict[str, Any]] = []
    for timestamp_ms, scores in zip(
        example.timestamps_ms.tolist(), probabilities, strict=True
    ):
        for lane_index, decoder in enumerate(decoders):
            lane_scores = tuple(float(row[lane_index]) for row in scores)
            for decoded in decoder.observe_probabilities(timestamp_ms, lane_scores):
                if decoded.direction != "exit":
                    continue
                peaks.append(
                    {
                        "lane": int(lane_index),
                        "evidence_ms": float(decoded.evidence_timestamp_ms),
                        "decision_ms": float(decoded.decision_timestamp_ms),
                        "confidence": float(decoded.confidence),
                    }
                )
    return sorted(
        peaks,
        key=lambda row: (
            float(row["decision_ms"]),
            float(row["evidence_ms"]),
            int(row["lane"]),
        ),
    )


def _bursts(peaks: Sequence[Mapping[str, Any]]) -> list[dict[str, float | int]]:
    bursts: list[dict[str, float | int]] = []
    index = 0
    previous_right = -float("inf")
    while index < len(peaks):
        anchor = peaks[index]
        decision_ms = float(anchor["decision_ms"])
        evidence_ms = float(anchor["evidence_ms"])
        deadline_ms = decision_ms + float(PROTOCOL["wait_ms"])
        grouped = 0
        while (
            index < len(peaks)
            and float(peaks[index]["decision_ms"]) <= deadline_ms + 1e-9
        ):
            grouped += 1
            index += 1
        left_ms = max(
            previous_right,
            evidence_ms - float(PROTOCOL["history_ms"]),
        )
        right_ms = evidence_ms + float(PROTOCOL["wait_ms"])
        bursts.append(
            {
                "anchor_evidence_ms": evidence_ms,
                "anchor_decision_ms": decision_ms,
                "readout_ms": deadline_ms,
                "left_ms": left_ms,
                "right_ms": right_ms,
                "decoded_peak_count": grouped,
            }
        )
        previous_right = right_ms
    return bursts


def _raw_exit_local_peaks(
    example: training.SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
) -> list[dict[str, Any]]:
    exit_index = live.DIRECTIONS.index("exit")
    probabilities = torch.sigmoid(logits.detach().cpu())[:, exit_index, :]
    timestamps = [float(value) for value in example.timestamps_ms.tolist()]
    peaks: list[dict[str, Any]] = []
    for lane in range(probabilities.shape[-1]):
        threshold = float(thresholds[lane][exit_index])
        values = probabilities[:, lane].tolist()
        for index in range(1, len(values) - 1):
            left = float(values[index - 1])
            middle = float(values[index])
            right = float(values[index + 1])
            if not (middle >= left and middle > right):
                continue
            peaks.append(
                {
                    "lane": int(lane),
                    "evidence_ms": timestamps[index] - float(live.DECISION_DELAY_MS),
                    "decision_ms": timestamps[index + 1],
                    "score": middle,
                    "threshold": threshold,
                    "above_threshold": middle >= threshold,
                }
            )
    return sorted(
        peaks,
        key=lambda row: (
            float(row["evidence_ms"]),
            int(row["lane"]),
        ),
    )


def _canonicalize_raw_peaks(peaks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Collapse near-simultaneous lane maxima using the installed refractory interval."""
    if not peaks:
        return []
    groups: list[list[Mapping[str, Any]]] = []
    current: list[Mapping[str, Any]] = [peaks[0]]
    for peak in peaks[1:]:
        if (
            float(peak["evidence_ms"]) - float(current[-1]["evidence_ms"])
            <= float(PROTOCOL["proposal_merge_ms"]) + 1e-9
        ):
            current.append(peak)
            continue
        groups.append(current)
        current = [peak]
    groups.append(current)

    output: list[dict[str, Any]] = []
    for group in groups:
        representative = max(
            group,
            key=lambda row: (
                float(row["score"]),
                -float(row["evidence_ms"]),
                -int(row["lane"]),
            ),
        )
        output.append(
            {
                **dict(representative),
                "above_threshold": any(bool(row["above_threshold"]) for row in group),
                "merged_lane_peaks": len(group),
            }
        )
    return output


def _proposal_event(world_id: str, peak: Mapping[str, Any], index: int) -> SettledEvent:
    return SettledEvent(
        stream_id=world_id,
        direction="exit",
        emitted_at_ms=float(peak["decision_ms"]),
        evidence_ids=(f"raw-peak:{index}:lane:{int(peak['lane'])}",),
        evidence_timestamps_ms=(float(peak["evidence_ms"]),),
        settlement="single",
    )


def _matched_truth_keys(
    *,
    world_id: str,
    peaks: Sequence[Mapping[str, Any]],
    truths: Sequence[Any],
) -> frozenset[Any]:
    events = [_proposal_event(world_id, peak, index) for index, peak in enumerate(peaks)]
    _pairs, _matched_events, matched_truth = _match_events_to_truth(
        events,
        truths,
        event_association_ms=float(PROTOCOL["truth_support_ms"]),
    )
    return frozenset(truths[index].key for index in matched_truth)


@torch.inference_mode()
def _world_rows(
    model: live.SceneCrossingDirectionalModel,
    example: training.SceneCrossingExample,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> tuple[list[dict[str, Any]], int]:
    logits = training._logits_for_examples(
        model,
        [example],
        device=torch.device("cpu"),
    )[0].cpu()
    baseline_events = [
        event
        for event in training._events_for_logits(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
        )
        if event.direction == "exit"
    ]
    observable_exits = [
        truth
        for truth in example.truth_events
        if truth.direction == "exit" and truth.key in example.observable_event_keys
    ]
    _pairs, _matched_events, matched_truth = _match_events_to_truth(
        baseline_events,
        observable_exits,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    baseline_matched_keys = frozenset(
        observable_exits[index].key for index in matched_truth
    )
    decoded_peaks = _decoded_exit_peaks(
        example,
        logits,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
    )
    raw_peaks = _canonicalize_raw_peaks(
        _raw_exit_local_peaks(example, logits, thresholds=thresholds)
    )

    all_exit_truths = [truth for truth in example.truth_events if truth.direction == "exit"]
    rows: list[dict[str, Any]] = []
    excluded_unobservable = 0
    for burst in _bursts(decoded_peaks):
        start_ms = float(burst["left_ms"])
        end_ms = float(burst["right_ms"])
        readout_ms = float(burst["readout_ms"])
        physical = [
            truth
            for truth in all_exit_truths
            if start_ms < float(truth.timestamp_ms) <= end_ms + 1e-9
        ]
        if not physical:
            continue
        if not all(truth.key in example.observable_event_keys for truth in physical):
            excluded_unobservable += 1
            continue
        close_truths = [
            truth
            for truth in physical
            if any(
                other.key != truth.key
                and abs(float(other.timestamp_ms) - float(truth.timestamp_ms))
                <= float(PROTOCOL["close_gap_ms"]) + 1e-9
                for other in physical
            )
        ]
        if not close_truths:
            continue
        residual = [
            truth for truth in close_truths if truth.key not in baseline_matched_keys
        ]
        candidates = [
            peak
            for peak in raw_peaks
            if start_ms < float(peak["evidence_ms"]) <= end_ms + 1e-9
            and float(peak["decision_ms"]) <= readout_ms + 1e-9
        ]
        threshold_candidates = [peak for peak in candidates if bool(peak["above_threshold"])]
        raw_matched = _matched_truth_keys(
            world_id=example.world_id,
            peaks=candidates,
            truths=physical,
        )
        threshold_matched = _matched_truth_keys(
            world_id=example.world_id,
            peaks=threshold_candidates,
            truths=physical,
        )
        raw_residual = sum(int(truth.key in raw_matched) for truth in residual)
        threshold_residual = sum(
            int(truth.key in threshold_matched) for truth in residual
        )
        rows.append(
            {
                "world_id": example.world_id,
                "family": example.family,
                "pattern": next(
                    (
                        str(getattr(truth, "pattern", ""))
                        for truth in physical
                        if getattr(truth, "pattern", None)
                    ),
                    "unknown",
                ),
                "truth_count": len(close_truths),
                "residual_count": len(residual),
                "raw_candidate_peaks": len(candidates),
                "above_threshold_candidate_peaks": len(threshold_candidates),
                "raw_represented_residual_truths": raw_residual,
                "above_threshold_represented_residual_truths": threshold_residual,
                "complete_raw_residual_coverage": bool(residual)
                and raw_residual == len(residual),
                "complete_threshold_residual_coverage": bool(residual)
                and threshold_residual == len(residual),
                "overflow": len(residual)
                > int(PROTOCOL["max_residual_events_per_burst"]),
            }
        )
    return rows, excluded_unobservable


def _quantile(values: Sequence[int | float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * fraction))))
    return ordered[index]


def _group(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    residual = sum(int(row["residual_count"]) for row in rows)
    raw = sum(int(row["raw_represented_residual_truths"]) for row in rows)
    threshold = sum(
        int(row["above_threshold_represented_residual_truths"]) for row in rows
    )
    positive = [row for row in rows if int(row["residual_count"]) > 0]
    count2 = [row for row in rows if int(row["residual_count"]) == 2]
    raw_sizes = [int(row["raw_candidate_peaks"]) for row in rows]
    threshold_sizes = [int(row["above_threshold_candidate_peaks"]) for row in rows]
    return {
        "supervised_bursts": len(rows),
        "zero_residual_bursts": sum(int(int(row["residual_count"]) == 0) for row in rows),
        "positive_residual_bursts": len(positive),
        "residual_truth_events": residual,
        "raw_represented_residual_truth_events": raw,
        "raw_peak_coverage": raw / residual if residual else None,
        "above_threshold_represented_residual_truth_events": threshold,
        "above_threshold_peak_coverage": threshold / residual if residual else None,
        "count2_bursts": len(count2),
        "count2_complete_raw_bursts": sum(
            int(bool(row["complete_raw_residual_coverage"])) for row in count2
        ),
        "count2_complete_raw_burst_coverage": (
            sum(int(bool(row["complete_raw_residual_coverage"])) for row in count2)
            / len(count2)
            if count2
            else None
        ),
        "raw_candidate_peaks": {
            "median": _quantile(raw_sizes, 0.5),
            "p95": _quantile(raw_sizes, 0.95),
            "max": max(raw_sizes) if raw_sizes else 0,
        },
        "above_threshold_candidate_peaks": {
            "median": _quantile(threshold_sizes, 0.5),
            "p95": _quantile(threshold_sizes, 0.95),
            "max": max(threshold_sizes) if threshold_sizes else 0,
        },
        "overflow_bursts": sum(int(bool(row["overflow"])) for row in rows),
    }


def _summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    worlds: int,
    excluded_unobservable: int,
) -> dict[str, Any]:
    by_family: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_pattern: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_family[str(row["family"])].append(row)
        by_pattern[str(row["pattern"])].append(row)
    return {
        "worlds": int(worlds),
        "excluded_unobservable_bursts": int(excluded_unobservable),
        "overall": _group(rows),
        "by_family": {key: _group(value) for key, value in sorted(by_family.items())},
        "by_pattern": {key: _group(value) for key, value in sorted(by_pattern.items())},
    }


def _value(summary: Mapping[str, Any], group: str, name: str, key: str) -> float:
    value = summary[group].get(name, {}).get(key)
    return 0.0 if value is None else float(value)


def _decision(summary: Mapping[str, Any]) -> dict[str, Any]:
    overall = summary["overall"]
    triple = summary["by_pattern"].get("triple_exit_close", {})
    checks = {
        "supervised_bursts": int(overall["supervised_bursts"])
        >= int(GATE["supervised_bursts_min"]),
        "zero_residual_bursts": int(overall["zero_residual_bursts"])
        >= int(GATE["zero_residual_bursts_min"]),
        "positive_residual_bursts": int(overall["positive_residual_bursts"])
        >= int(GATE["positive_residual_bursts_min"]),
        "residual_truth_events": int(overall["residual_truth_events"])
        >= int(GATE["residual_truth_events_min"]),
        "local_residual_truth_events": int(
            summary["by_family"].get("local_multiplicity", {}).get(
                "residual_truth_events", 0
            )
        ) >= int(GATE["local_residual_truth_events_min"]),
        "multi_residual_truth_events": int(
            summary["by_family"].get("multi_crossing", {}).get(
                "residual_truth_events", 0
            )
        ) >= int(GATE["multi_residual_truth_events_min"]),
        "triple_close_residual_truth_events": int(
            triple.get("residual_truth_events", 0)
        ) >= int(GATE["triple_close_residual_truth_events_min"]),
        "count2_bursts": int(overall["count2_bursts"])
        >= int(GATE["count2_bursts_min"]),
        "raw_peak_coverage": float(overall.get("raw_peak_coverage") or 0.0)
        >= float(GATE["raw_peak_coverage_min"]),
        "local_raw_peak_coverage": _value(
            summary, "by_family", "local_multiplicity", "raw_peak_coverage"
        ) >= float(GATE["local_raw_peak_coverage_min"]),
        "multi_raw_peak_coverage": _value(
            summary, "by_family", "multi_crossing", "raw_peak_coverage"
        ) >= float(GATE["multi_raw_peak_coverage_min"]),
        "triple_close_raw_peak_coverage": float(
            triple.get("raw_peak_coverage") or 0.0
        ) >= float(GATE["triple_close_raw_peak_coverage_min"]),
        "count2_complete_raw_burst_coverage": float(
            overall.get("count2_complete_raw_burst_coverage") or 0.0
        ) >= float(GATE["count2_complete_raw_burst_coverage_min"]),
        "raw_candidate_p95": float(overall["raw_candidate_peaks"].get("p95") or 0.0)
        <= float(GATE["raw_candidate_p95_max"]),
        "overflow": int(overall.get("overflow_bursts", 0))
        <= int(GATE["overflow_bursts_max"]),
    }
    population_keys = {
        "supervised_bursts",
        "zero_residual_bursts",
        "positive_residual_bursts",
        "residual_truth_events",
        "local_residual_truth_events",
        "multi_residual_truth_events",
        "triple_close_residual_truth_events",
        "count2_bursts",
        "overflow",
    }
    population_pass = all(checks[key] for key in population_keys)
    structural_pass = all(checks.values())
    if not population_pass:
        decision = "inconclusive_population"
    elif structural_pass:
        threshold_coverage = float(overall.get("above_threshold_peak_coverage") or 0.0)
        decision = (
            "raw_peak_proposals_qualify_above_threshold"
            if threshold_coverage >= float(GATE["raw_peak_coverage_min"])
            else "raw_peak_proposals_qualify_subthreshold"
        )
    else:
        decision = "raw_peak_proposals_reject"
    return {
        "decision": decision,
        "population_pass": population_pass,
        "structural_pass": structural_pass,
        "checks": checks,
    }


def _bindings() -> dict[str, str]:
    return {
        "helper_sha256": sha256_file(Path(__file__)),
        "live_source_sha256": sha256_file(ROOT / "pipeline/passage/scene_crossing.py"),
        "training_source_sha256": sha256_file(ROOT / "pipeline/passage/training/train.py"),
        "source_p065_sha256": sha256_file(SOURCE),
        "qualified_burst_sha256": sha256_file(QUALIFIED_BURST),
        "pool_closure_sha256": sha256_file(POOL_CLOSURE),
    }


def _antecedents() -> dict[str, Any]:
    burst = json.loads(QUALIFIED_BURST.read_text(encoding="utf-8"))
    pool = json.loads(POOL_CLOSURE.read_text(encoding="utf-8"))
    if burst.get("decision") != "burst_anchor_information_pass":
        raise RuntimeError("qualified burst owner changed")
    if pool.get("decision") != "actor_token_isolation_not_reproduced":
        raise RuntimeError("canonical pool-component closure changed")
    return {
        "qualified_burst_decision": burst["decision"],
        "pool_component_decision": pool["decision"],
        "pool_component_scientific_seed": int(pool["seed"]),
    }


def _freeze_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "passage_close_raw_peak_proposal_census_v1_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_raw_peak_proposal_structural_census",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": (
            "Inside the qualified pre-settlement P065 burst owner, do frozen raw exit-head "
            "local maxima provide bounded, distinct temporal proposals for residual close exits "
            "before threshold/prominence filtering?"
        ),
        "protocol": PROTOCOL,
        "gate": GATE,
        "antecedents": _antecedents(),
        "bindings": _bindings(),
        "owner_sources": source_bindings(scored_runtime_only=True),
        "interpretation": (
            "Structural information gate only. Passing authorizes only a separately frozen "
            "joint raw-peak proposal selector that keeps P065 events exact and never regresses "
            "free timestamps. Failing closes raw P065 peak proposals before training. No "
            "threshold tuning, decoder change, holdout or reviewed-real replay."
        ),
    }


def _run_population(
    *,
    seed: int,
    counts: Mapping[str, int],
) -> tuple[list[dict[str, Any]], int, int, dict[str, int]]:
    model, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha != sha256_file(SOURCE):
        raise RuntimeError("loaded P065 hash changed")
    thresholds = tuple(
        tuple(float(value) for value in row) for row in metadata["thresholds"]
    )
    prominence = float(metadata["architecture"]["peak_prominence"])
    items, population = _selected_items(seed=seed, counts=counts)
    rows: list[dict[str, Any]] = []
    excluded = 0
    for item in items:
        example = _example_for_item(item)
        local, local_excluded = _world_rows(
            model,
            example,
            thresholds=thresholds,
            peak_prominence=prominence,
        )
        for row in local:
            row["pattern"] = str(getattr(item.world, "pattern", "unknown"))
        rows.extend(local)
        excluded += local_excluded
    return rows, excluded, len(items), population


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    owners = source_bindings(scored_runtime_only=True)
    with exclusive_heavy_job(ROOT, action="close-raw-peak-proposal-smoke"):
        rows, excluded, worlds, population = _run_population(
            seed=TECHNICAL_SEED,
            counts=SMOKE_COUNTS,
        )
    require_stable_source_binding(owners, scored_runtime_only=True)
    summary = _summary(rows, worlds=worlds, excluded_unobservable=excluded)
    result = {
        "schema_version": 1,
        "kind": "passage_close_raw_peak_proposal_census_v1_smoke",
        "date": "2026-11-04",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "worlds": worlds,
        "pattern_population": population,
        "summary": summary,
        "bindings": _bindings(),
        "owner_sources": owners,
        "pass": worlds > 0 and int(summary["overall"]["supervised_bursts"]) > 0,
        "policy": "Technical mechanics only; no structural qualification interpretation.",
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
    expected = _freeze_payload()
    for key in ("protocol", "gate", "antecedents", "bindings", "owner_sources"):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"raw-peak proposal freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if (
        not smoke.get("pass")
        or smoke.get("bindings") != expected["bindings"]
        or smoke.get("owner_sources") != expected["owner_sources"]
    ):
        raise RuntimeError("raw-peak proposal technical smoke is not bound")

    owners = source_bindings(scored_runtime_only=True)
    with exclusive_heavy_job(ROOT, action="close-raw-peak-proposal-census"):
        rows, excluded, worlds, population = _run_population(
            seed=SCIENTIFIC_SEED,
            counts=SOURCE_COUNTS,
        )
    require_stable_source_binding(owners, scored_runtime_only=True)
    summary = _summary(rows, worlds=worlds, excluded_unobservable=excluded)
    decision = _decision(summary)
    result = {
        "schema_version": 1,
        "kind": "passage_close_raw_peak_proposal_census_v1",
        "date": "2026-11-04",
        "decision": decision["decision"],
        "population_pass": decision["population_pass"],
        "structural_pass": decision["structural_pass"],
        "checks": decision["checks"],
        "seed": SCIENTIFIC_SEED,
        "seed_disposition": "consumed_scientific_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "protocol": PROTOCOL,
        "gate": GATE,
        "worlds": worlds,
        "pattern_population": population,
        "summary": summary,
        "rows": rows,
        "bindings": _bindings(),
        "owner_sources": owners,
        "policy": (
            "Structural census only. Frozen P065 weights and installed decoder are unchanged. "
            "Raw local maxima are diagnosis/proposal candidates only; no event is emitted and "
            "no threshold, holdout or reviewed-real value is selected."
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
                "population_pass": result["population_pass"],
                "structural_pass": result["structural_pass"],
                "summary": result["summary"]["overall"],
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
