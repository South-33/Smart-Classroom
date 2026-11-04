"""Localize fresh close-exit misses to raw decoding or final settlement.

This synthetic-only census does not train a model or change runtime behavior.
Frozen P065 is replayed with the installed decoder and settlement. The same
exit probabilities are also passed through the installed per-lane peak decoder
without support settlement. Canonical one-to-one assignment against every
observable exit then asks whether a final P065 close miss already lacked a raw
decoded peak, or whether a distinct raw peak existed and was lost downstream.

For raw-decoder misses, fixed production thresholds and local-max topology are
reported only as diagnosis: an accepted neighboring peak, an above-threshold
local maximum rejected by the decoder, a sub-threshold local maximum, or no
separate local maximum. No threshold, prominence, refractory, loss or model
parameter is selected from this census.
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
CLOSE_CENSUS = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-family-projectable-p065-census-20261104.json"
)
POOL_CLOSURE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-pool-component-isolation-census-v5-20261104.json"
)
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-waveform-stage-census-v1-freeze-20261104.json"
)
SMOKE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-waveform-stage-census-v1-smoke-20261104.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-waveform-stage-census-v1-20261104.json"
)

TECHNICAL_SEED = 2026120000
SCIENTIFIC_SEED = 2026120010
SOURCE_COUNTS = {
    "multi_crossing": 96,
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
    "close_gap_ms": 750.0,
    "event_association_ms": DEFAULT_EVENT_ASSOCIATION_MS,
    "raw_peak_decoder": "installed_P065_thresholds_prominence_refractory",
    "final_events": "installed_P065_settlement",
    "local_max_diagnosis": "fixed_installed_thresholds_no_parameter_search",
}
PATTERN_SELECTION = {
    "multi_crossing": ("triple_exit_close", "triple_exit_staggered"),
    "local_multiplicity": ("local_double_exit",),
}
GATE = {
    "close_truths_min": 48,
    "baseline_missed_min": 12,
    "multi_missed_min": 8,
    "local_missed_min": 2,
    "raw_decoder_underproposal_fraction_min": 0.65,
    "downstream_settlement_fraction_min": 0.50,
}


def _counts(values: Mapping[str, int]) -> CurriculumCounts:
    return CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        near_jamb_transfer=0,
        inside_edge_entry_transfer=0,
        multi_crossing=int(values["multi_crossing"]),
        continuous_stream=0,
        local_multiplicity=int(values["local_multiplicity"]),
        handoff_robustness=0,
        dense_crowd=0,
        tangential_edge_transfer=0,
    )


def _selected_items(
    *, seed: int, counts: Mapping[str, int]
) -> tuple[tuple[Any, ...], dict[str, int]]:
    items = build_curriculum(
        split="close-waveform-stage-census",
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


def _close_exit_truths(example: training.SceneCrossingExample) -> list[Any]:
    exits = sorted(
        [
            truth
            for truth in example.truth_events
            if truth.direction == "exit" and truth.key in example.observable_event_keys
        ],
        key=lambda truth: float(truth.timestamp_ms),
    )
    gap = float(PROTOCOL["close_gap_ms"])
    return [
        truth
        for truth in exits
        if any(
            other.key != truth.key
            and abs(float(other.timestamp_ms) - float(truth.timestamp_ms)) <= gap + 1e-9
            for other in exits
        )
    ]


def _assignment(
    events: Sequence[SettledEvent],
    truths: Sequence[Any],
) -> tuple[frozenset[Any], dict[int, Any], set[int]]:
    pairs, matched_events, matched_truth = _match_events_to_truth(
        events,
        truths,
        event_association_ms=float(PROTOCOL["event_association_ms"]),
    )
    event_truth = {event_index: truths[truth_index].key for event_index, truth_index in pairs}
    return (
        frozenset(truths[index].key for index in matched_truth),
        event_truth,
        matched_events,
    )


def _raw_decoder_peaks(
    example: training.SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> tuple[list[SettledEvent], list[dict[str, Any]], torch.Tensor]:
    probabilities = torch.sigmoid(logits.detach().cpu())
    decoders = tuple(
        live.SceneCrossingDecoder(
            thresholds[lane],
            peak_prominence=peak_prominence,
        )
        for lane in range(len(live.EVENT_LANES))
    )
    events: list[SettledEvent] = []
    rows: list[dict[str, Any]] = []
    for time_index, timestamp_ms in enumerate(example.timestamps_ms.tolist()):
        scores = probabilities[time_index]
        for lane_index, decoder in enumerate(decoders):
            lane_scores = tuple(float(scores[direction, lane_index]) for direction in range(len(live.DIRECTIONS)))
            for decoded in decoder.observe_probabilities(float(timestamp_ms), lane_scores):
                if decoded.direction != "exit":
                    continue
                event_index = len(events)
                events.append(
                    SettledEvent(
                        stream_id=example.world_id,
                        direction="exit",
                        emitted_at_ms=float(decoded.decision_timestamp_ms),
                        evidence_ids=(f"raw-peak:{lane_index}:{event_index}",),
                        evidence_timestamps_ms=(float(decoded.evidence_timestamp_ms),),
                        settlement="single",
                    )
                )
                rows.append(
                    {
                        "event_index": event_index,
                        "lane": int(lane_index),
                        "evidence_ms": float(decoded.evidence_timestamp_ms),
                        "decision_ms": float(decoded.decision_timestamp_ms),
                        "confidence": float(decoded.confidence),
                    }
                )
    return events, rows, probabilities


def _local_maxima(
    example: training.SceneCrossingExample,
    probabilities: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
) -> list[dict[str, Any]]:
    exit_index = live.DIRECTIONS.index("exit")
    rows: list[dict[str, Any]] = []
    timestamps = example.timestamps_ms.tolist()
    for lane_index in range(len(live.EVENT_LANES)):
        threshold = float(thresholds[lane_index][exit_index])
        scores = probabilities[:, exit_index, lane_index]
        for index in range(1, len(scores) - 1):
            left = float(scores[index - 1])
            middle = float(scores[index])
            right = float(scores[index + 1])
            if not (middle >= left and middle > right):
                continue
            rows.append(
                {
                    "lane": int(lane_index),
                    "evidence_ms": float(timestamps[index]) - float(live.DECISION_DELAY_MS),
                    "decision_center_ms": float(timestamps[index]),
                    "score": middle,
                    "threshold": threshold,
                    "above_threshold": bool(middle >= threshold),
                }
            )
    return rows


def _nearest(
    rows: Sequence[Mapping[str, Any]],
    *,
    truth_ms: float,
    key: str = "evidence_ms",
) -> Mapping[str, Any] | None:
    eligible = [
        row
        for row in rows
        if abs(float(row[key]) - float(truth_ms))
        <= float(PROTOCOL["event_association_ms"]) + 1e-9
    ]
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda row: (
            abs(float(row[key]) - float(truth_ms)),
            -float(row.get("confidence", row.get("score", 0.0))),
            int(row.get("lane", 0)),
        ),
    )


@torch.inference_mode()
def _world_rows(
    model: live.SceneCrossingDirectionalModel,
    example: training.SceneCrossingExample,
    *,
    pattern: str,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> list[dict[str, Any]]:
    logits = training._logits_for_examples(
        model,
        [example],
        device=torch.device("cpu"),
    )[0].cpu()
    final_events = [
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
    final_matched, _final_event_truth, _final_events = _assignment(
        final_events,
        observable_exits,
    )
    raw_events, raw_rows, probabilities = _raw_decoder_peaks(
        example,
        logits,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
    )
    raw_matched, raw_event_truth, raw_matched_events = _assignment(
        raw_events,
        observable_exits,
    )
    maxima = _local_maxima(example, probabilities, thresholds=thresholds)

    rows: list[dict[str, Any]] = []
    for truth in _close_exit_truths(example):
        truth_ms = float(truth.timestamp_ms)
        final_hit = truth.key in final_matched
        raw_hit = truth.key in raw_matched
        nearest_raw = _nearest(raw_rows, truth_ms=truth_ms)
        nearest_local = _nearest(maxima, truth_ms=truth_ms)
        morphology = None
        if not final_hit:
            if raw_hit:
                morphology = "downstream_settlement_or_support"
            elif nearest_raw is not None:
                event_index = int(nearest_raw["event_index"])
                if event_index in raw_matched_events:
                    morphology = "accepted_peak_assigned_other_truth"
                else:
                    morphology = "accepted_unmatched_peak"
            elif nearest_local is not None and bool(nearest_local["above_threshold"]):
                morphology = "above_threshold_local_max_decoder_rejected"
            elif nearest_local is not None:
                morphology = "subthreshold_local_max"
            else:
                morphology = "no_local_max_in_association_window"
        row = {
            "world_id": example.world_id,
            "family": example.family,
            "pattern": str(pattern),
            "truth_key": list(truth.key),
            "truth_ms": truth_ms,
            "baseline_final_matched": final_hit,
            "raw_decoder_matched": raw_hit,
            "miss_morphology": morphology,
            "nearest_raw_peak": None,
            "nearest_local_max": None,
        }
        if nearest_raw is not None:
            event_index = int(nearest_raw["event_index"])
            row["nearest_raw_peak"] = {
                "distance_ms": abs(float(nearest_raw["evidence_ms"]) - truth_ms),
                "lane": int(nearest_raw["lane"]),
                "confidence": float(nearest_raw["confidence"]),
                "assigned_truth_key": (
                    None
                    if event_index not in raw_event_truth
                    else list(raw_event_truth[event_index])
                ),
            }
        if nearest_local is not None:
            row["nearest_local_max"] = {
                "distance_ms": abs(float(nearest_local["evidence_ms"]) - truth_ms),
                "lane": int(nearest_local["lane"]),
                "score": float(nearest_local["score"]),
                "threshold": float(nearest_local["threshold"]),
                "above_threshold": bool(nearest_local["above_threshold"]),
            }
        rows.append(row)
    return rows


def _fraction(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _group(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    missed = [row for row in rows if not bool(row["baseline_final_matched"])]
    downstream = [row for row in missed if bool(row["raw_decoder_matched"])]
    upstream = [row for row in missed if not bool(row["raw_decoder_matched"])]
    morphology = Counter(
        str(row["miss_morphology"])
        for row in missed
        if row.get("miss_morphology") is not None
    )
    return {
        "close_truths": len(rows),
        "baseline_matched": len(rows) - len(missed),
        "baseline_missed": len(missed),
        "missed_raw_decoder_matched": len(downstream),
        "downstream_settlement_fraction": _fraction(len(downstream), len(missed)),
        "missed_raw_decoder_unmatched": len(upstream),
        "raw_decoder_underproposal_fraction": _fraction(len(upstream), len(missed)),
        "miss_morphology": dict(sorted(morphology.items())),
    }


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_family: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_pattern: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_family[str(row["family"])].append(row)
        by_pattern[str(row["pattern"])].append(row)
    return {
        "overall": _group(rows),
        "by_family": {key: _group(value) for key, value in sorted(by_family.items())},
        "by_pattern": {key: _group(value) for key, value in sorted(by_pattern.items())},
    }


def _decision(summary: Mapping[str, Any]) -> dict[str, Any]:
    overall = summary["overall"]
    multi = summary["by_family"].get("multi_crossing", {})
    local = summary["by_family"].get("local_multiplicity", {})
    checks = {
        "close_truths": int(overall["close_truths"]) >= int(GATE["close_truths_min"]),
        "baseline_missed": int(overall["baseline_missed"]) >= int(GATE["baseline_missed_min"]),
        "multi_missed": int(multi.get("baseline_missed", 0)) >= int(GATE["multi_missed_min"]),
        "local_missed": int(local.get("baseline_missed", 0)) >= int(GATE["local_missed_min"]),
    }
    if not all(checks.values()):
        return {
            "decision": "inconclusive_population",
            "population_pass": False,
            "population_checks": checks,
        }
    upstream = float(overall.get("raw_decoder_underproposal_fraction") or 0.0)
    downstream = float(overall.get("downstream_settlement_fraction") or 0.0)
    if upstream >= float(GATE["raw_decoder_underproposal_fraction_min"]):
        decision = "raw_decoder_underproposal_primary"
    elif downstream >= float(GATE["downstream_settlement_fraction_min"]):
        decision = "downstream_settlement_support_primary"
    else:
        decision = "mixed_event_formation"
    return {
        "decision": decision,
        "population_pass": True,
        "population_checks": checks,
    }


def _bindings() -> dict[str, str]:
    return {
        "helper_sha256": sha256_file(Path(__file__)),
        "live_source_sha256": sha256_file(ROOT / "pipeline/passage/scene_crossing.py"),
        "training_source_sha256": sha256_file(
            ROOT / "pipeline/passage/training/scene_crossing.py"
        ),
        "train_source_sha256": sha256_file(ROOT / "pipeline/passage/training/train.py"),
        "source_p065_sha256": sha256_file(SOURCE),
        "close_census_sha256": sha256_file(CLOSE_CENSUS),
        "pool_closure_sha256": sha256_file(POOL_CLOSURE),
    }


def _antecedents() -> dict[str, Any]:
    close = json.loads(CLOSE_CENSUS.read_text(encoding="utf-8"))
    pool = json.loads(POOL_CLOSURE.read_text(encoding="utf-8"))
    if close.get("decision") != "close_projectable_failure_reproduced":
        raise RuntimeError("close-family qualification changed")
    if pool.get("decision") != "actor_token_isolation_not_reproduced":
        raise RuntimeError("canonical pool-isolation closure changed")
    return {
        "close_family_decision": close["decision"],
        "close_family_seed": int(close["seed"]),
        "pool_isolation_decision": pool["decision"],
        "pool_isolation_seed": int(pool["seed"]),
    }


def _freeze_payload() -> dict[str, Any]:
    smoke = json.loads(SMOKE.read_text(encoding="utf-8")) if SMOKE.is_file() else None
    return {
        "schema_version": 1,
        "kind": "passage_close_waveform_stage_census_v1_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_waveform_stage_census",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": (
            "On fresh close-family P065 misses, is the missing exit already absent from "
            "canonical raw decoder peaks, or does a distinct raw peak exist and disappear "
            "later in support settlement?"
        ),
        "protocol": PROTOCOL,
        "gate": GATE,
        "antecedents": _antecedents(),
        "bindings": _bindings(),
        "owner_sources": source_bindings(scored_runtime_only=True),
        "technical_smoke": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
        "technical_smoke_bound": bool(
            smoke and smoke.get("bindings") == _bindings() and smoke.get("pass")
        ),
        "interpretation": (
            "Diagnosis only. A raw-decoder-underproposal result may authorize one separately "
            "frozen score-waveform training experiment with the installed decoder exact. A "
            "downstream result redirects work to settlement/support. No threshold, prominence, "
            "refractory, model, holdout, reviewed-real selection or production change."
        ),
    }


def _run_population(
    *, seed: int, counts: Mapping[str, int]
) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    model, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha != sha256_file(SOURCE):
        raise RuntimeError("loaded P065 hash changed")
    thresholds = tuple(
        tuple(float(value) for value in row) for row in metadata["thresholds"]
    )
    prominence = float(metadata["architecture"]["peak_prominence"])
    items, pattern_population = _selected_items(seed=seed, counts=counts)
    rows: list[dict[str, Any]] = []
    for item in items:
        example = training._example_for_item(item)
        pattern = str(getattr(item.world, "pattern", "unknown"))
        local_rows = _world_rows(
            model,
            example,
            pattern=pattern,
            thresholds=thresholds,
            peak_prominence=prominence,
        )
        rows.extend(local_rows)
    return rows, len(items), pattern_population


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    owners = source_bindings(scored_runtime_only=True)
    with exclusive_heavy_job(ROOT, action="close-waveform-stage-census-smoke"):
        rows, worlds, patterns = _run_population(
            seed=TECHNICAL_SEED,
            counts=SMOKE_COUNTS,
        )
    require_stable_source_binding(owners, scored_runtime_only=True)
    summary = _summary(rows)
    result = {
        "schema_version": 1,
        "kind": "passage_close_waveform_stage_census_v1_smoke",
        "date": "2026-11-04",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "worlds": worlds,
        "pattern_population": patterns,
        "summary": summary,
        "bindings": _bindings(),
        "owner_sources": owners,
        "pass": worlds > 0 and int(summary["overall"]["close_truths"]) > 0,
        "policy": "Technical mechanics only; no scientific interpretation.",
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
            raise RuntimeError(f"waveform-stage freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if (
        not smoke.get("pass")
        or smoke.get("bindings") != expected["bindings"]
        or smoke.get("owner_sources") != expected["owner_sources"]
    ):
        raise RuntimeError("waveform-stage technical smoke is not bound")

    owners = source_bindings(scored_runtime_only=True)
    with exclusive_heavy_job(ROOT, action="close-waveform-stage-census"):
        rows, worlds, patterns = _run_population(
            seed=SCIENTIFIC_SEED,
            counts=SOURCE_COUNTS,
        )
    require_stable_source_binding(owners, scored_runtime_only=True)
    summary = _summary(rows)
    decision = _decision(summary)
    result = {
        "schema_version": 1,
        "kind": "passage_close_waveform_stage_census_v1",
        "date": "2026-11-04",
        "decision": decision["decision"],
        "population_pass": decision["population_pass"],
        "population_checks": decision["population_checks"],
        "seed": SCIENTIFIC_SEED,
        "seed_disposition": "consumed_scientific_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "protocol": PROTOCOL,
        "gate": GATE,
        "worlds": worlds,
        "pattern_population": patterns,
        "summary": summary,
        "rows": rows,
        "bindings": _bindings(),
        "owner_sources": owners,
        "policy": (
            "Frozen synthetic stage-localization census. Installed P065 logits, decoder, "
            "thresholds, prominence, refractory and settlement are unchanged. No parameter "
            "selection, holdout, reviewed-real selection or production change."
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
                "summary": result["summary"]["overall"],
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
