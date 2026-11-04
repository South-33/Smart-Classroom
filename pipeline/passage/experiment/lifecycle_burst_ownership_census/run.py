"""Census causal lifecycle bursts as owners for close exit event sets.

The owner uses only runtime-visible anonymous endpoint lifecycle edges. An
inside-camera loss or outside-camera birth opens or refreshes one exit-activity
burst. Seven hundred fifty milliseconds of quiet closes the burst, with the
existing three-second support horizon as a hard cap. Truth is scorer-only and
never changes burst formation.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Sequence

from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    initialize_cpu_worker,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file, source_bindings


ROOT = Path(__file__).resolve().parents[4]
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/lifecycle-burst-ownership-census-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/lifecycle-burst-ownership-census-20261104.json"

SEED = 2026117190
SOURCE_FPS = (15.0, 20.0, 30.0)
QUIET_GAP_MS = 750.0
LOOKBACK_MS = 1500.0
MAX_BURST_MS = 3000.0
DATASET_WORKERS = 2
COUNTS = {
    "multi_crossing": 64,
    "local_multiplicity": 64,
    "dense_crowd": 64,
    "continuous_stream": 24,
    "handoff_robustness": 16,
    "tangential_edge_transfer": 32,
}
POPULATION_GATE = {
    "triple_exit_close_worlds_min": 8,
    "triple_exit_close_complete_fraction_min": 0.80,
    "local_double_exit_worlds_min": 8,
    "local_double_exit_complete_fraction_min": 0.80,
    "tangential_exit_owned_fraction_min": 0.80,
    "close_owner_latency_p95_ms_max": 3000.0,
}


@dataclass(frozen=True, slots=True)
class Burst:
    first_edge_ms: float
    last_edge_ms: float
    ownership_start_ms: float
    decision_ms: float
    edge_count: int
    inside_losses: int
    outside_births: int


def _counts() -> CurriculumCounts:
    return CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        multi_crossing=COUNTS["multi_crossing"],
        continuous_stream=COUNTS["continuous_stream"],
        local_multiplicity=COUNTS["local_multiplicity"],
        handoff_robustness=COUNTS["handoff_robustness"],
        dense_crowd=COUNTS["dense_crowd"],
        tangential_edge_transfer=COUNTS["tangential_edge_transfer"],
    )


def _items():
    items = build_curriculum(
        split="lifecycle-burst-ownership-census",
        counts=_counts(),
        base_seed=SEED,
    )
    return tuple(
        training._apply_source_fps_domain_randomization(item, SOURCE_FPS)
        for item in items
    )


def _build_one(item):
    return training._example_for_item(item), str(getattr(item.world, "pattern", "unknown"))


def _eligible_edges(example) -> list[tuple[float, str]]:
    edges: list[tuple[float, str]] = []
    for frame_edges in example.endpoint_edges:
        for edge in frame_edges:
            if edge.camera_role == "inside" and edge.kind == "loss":
                edges.append((float(edge.timestamp_ms), "inside_loss"))
            elif edge.camera_role == "outside" and edge.kind == "birth":
                edges.append((float(edge.timestamp_ms), "outside_birth"))
    return sorted(edges)


def _bursts(example) -> tuple[Burst, ...]:
    edges = _eligible_edges(example)
    if not edges:
        return ()
    grouped: list[tuple[float, float, list[str]]] = []
    first = last = edges[0][0]
    kinds = [edges[0][1]]
    for timestamp_ms, kind in edges[1:]:
        if (
            timestamp_ms - last <= QUIET_GAP_MS + 1e-9
            and timestamp_ms - first <= MAX_BURST_MS + 1e-9
        ):
            last = timestamp_ms
            kinds.append(kind)
        else:
            grouped.append((first, last, kinds))
            first = last = timestamp_ms
            kinds = [kind]
    grouped.append((first, last, kinds))

    output: list[Burst] = []
    previous_decision = float("-inf")
    for first, last, kinds in grouped:
        decision = min(last + QUIET_GAP_MS, first + MAX_BURST_MS)
        ownership_start = max(first - LOOKBACK_MS, previous_decision)
        output.append(
            Burst(
                first_edge_ms=first,
                last_edge_ms=last,
                ownership_start_ms=ownership_start,
                decision_ms=decision,
                edge_count=len(kinds),
                inside_losses=kinds.count("inside_loss"),
                outside_births=kinds.count("outside_birth"),
            )
        )
        previous_decision = decision
    return tuple(output)


def _percentile(values: Sequence[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * quantile))))
    return ordered[index]


def _world_row(example, pattern: str) -> dict[str, Any]:
    bursts = _bursts(example)
    exits = [truth for truth in example.truth_events if truth.direction == "exit"]
    observable = set(example.observable_event_keys)
    assignments: list[int | None] = []
    latencies: list[float | None] = []
    for truth in exits:
        owner = next(
            (
                index
                for index, burst in enumerate(bursts)
                if burst.ownership_start_ms < float(truth.timestamp_ms) <= burst.decision_ms + 1e-9
            ),
            None,
        )
        assignments.append(owner)
        latencies.append(
            None if owner is None else bursts[owner].decision_ms - float(truth.timestamp_ms)
        )
    truth_counts = Counter(index for index in assignments if index is not None)
    return {
        "world_id": example.world_id,
        "family": example.family,
        "pattern": pattern,
        "burst_count": len(bursts),
        "eligible_edge_count": sum(burst.edge_count for burst in bursts),
        "exit_truths": len(exits),
        "observable_exit_truths": sum(truth.key in observable for truth in exits),
        "owned_exit_truths": sum(index is not None for index in assignments),
        "max_exit_truths_per_burst": max(truth_counts.values(), default=0),
        "assignments": assignments,
        "latencies_ms": latencies,
        "bursts": [
            {
                "first_edge_ms": burst.first_edge_ms,
                "last_edge_ms": burst.last_edge_ms,
                "ownership_start_ms": burst.ownership_start_ms,
                "decision_ms": burst.decision_ms,
                "edge_count": burst.edge_count,
                "inside_losses": burst.inside_losses,
                "outside_births": burst.outside_births,
                "owned_exit_truths": int(truth_counts.get(index, 0)),
            }
            for index, burst in enumerate(bursts)
        ],
    }


def _complete_fraction(rows: Sequence[Mapping[str, Any]], expected_truths: int) -> float | None:
    eligible = [row for row in rows if int(row["exit_truths"]) == expected_truths]
    if not eligible:
        return None
    complete = 0
    for row in eligible:
        assignments = row["assignments"]
        complete += int(
            len(assignments) == expected_truths
            and assignments[0] is not None
            and len(set(assignments)) == 1
        )
    return complete / len(eligible)


def _freeze_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "passage_lifecycle_burst_ownership_census_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_generation",
        "question": "Can anonymous exit-relevant lifecycle activity define one bounded causal owner for close exit bursts without fixed wall-clock tiling, P065 scores, cross-camera identity, or post-hoc matching?",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "seed": SEED,
        "counts": COUNTS,
        "source_fps": SOURCE_FPS,
        "quiet_gap_ms": QUIET_GAP_MS,
        "lookback_ms": LOOKBACK_MS,
        "max_burst_ms": MAX_BURST_MS,
        "population_gate": POPULATION_GATE,
        "owner": "inside loss or outside birth opens/refreshes; 750 ms quiet closes; 3 s hard cap; 1.5 s causal readout lookback clipped after the previous decision",
        "identity_policy": "Local tracker IDs create lifecycle edges upstream but their numeric values are not read, compared, learned, or linked across cameras by this census.",
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_sources": source_bindings(scored_runtime_only=True),
        "interpretation": "Population diagnosis only. A pass permits a separately frozen learned event-set information gate. A failure retires this lifecycle-burst owner without tuning quiet gap, lookback, hard cap, family counts, or seed 7190.",
    }


def _run() -> dict[str, Any]:
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = json.loads(json.dumps(_freeze_payload()))
    for key in ("seed", "counts", "source_fps", "quiet_gap_ms", "lookback_ms", "max_burst_ms", "population_gate", "helper_sha256", "owner_sources"):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"lifecycle burst freeze mismatch: {key}")
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")

    with exclusive_heavy_job(ROOT, action="lifecycle-burst-ownership-census"):
        items = _items()
        with ProcessPoolExecutor(max_workers=DATASET_WORKERS, initializer=initialize_cpu_worker) as pool:
            built = list(pool.map(_build_one, items, chunksize=1))
    if source_bindings(scored_runtime_only=True) != freeze["owner_sources"]:
        raise RuntimeError("Passage scored sources changed during lifecycle burst census")

    rows = [_world_row(example, pattern) for example, pattern in built]
    triple = [row for row in rows if row["pattern"] == "triple_exit_close"]
    local_double = [row for row in rows if row["pattern"] == "local_double_exit"]
    tangential = [row for row in rows if row["family"] == "tangential_edge_transfer"]
    triple_fraction = _complete_fraction(triple, 3)
    double_fraction = _complete_fraction(local_double, 2)
    tangential_truths = sum(int(row["exit_truths"]) for row in tangential)
    tangential_owned = sum(int(row["owned_exit_truths"]) for row in tangential)
    tangential_fraction = None if tangential_truths == 0 else tangential_owned / tangential_truths
    close_latencies = [
        float(value)
        for row in (*triple, *local_double)
        for value in row["latencies_ms"]
        if value is not None
    ]
    close_p95 = _percentile(close_latencies, 0.95)
    checks = {
        "triple_exit_close_worlds": len(triple) >= int(POPULATION_GATE["triple_exit_close_worlds_min"]),
        "triple_exit_close_complete_fraction": triple_fraction is not None and triple_fraction >= float(POPULATION_GATE["triple_exit_close_complete_fraction_min"]),
        "local_double_exit_worlds": len(local_double) >= int(POPULATION_GATE["local_double_exit_worlds_min"]),
        "local_double_exit_complete_fraction": double_fraction is not None and double_fraction >= float(POPULATION_GATE["local_double_exit_complete_fraction_min"]),
        "tangential_exit_owned_fraction": tangential_fraction is not None and tangential_fraction >= float(POPULATION_GATE["tangential_exit_owned_fraction_min"]),
        "close_owner_latency_p95": close_p95 is not None and close_p95 <= float(POPULATION_GATE["close_owner_latency_p95_ms_max"]),
    }
    burst_truth_counts = [int(burst["owned_exit_truths"]) for row in rows for burst in row["bursts"]]
    all_latencies = [float(value) for row in rows for value in row["latencies_ms"] if value is not None]
    result = {
        "schema_version": 1,
        "kind": "passage_lifecycle_burst_ownership_census",
        "date": "2026-11-04",
        "decision": "ownership_population_pass" if all(checks.values()) else "ownership_population_reject",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "protocol": {"seed": SEED, "counts": COUNTS, "source_fps": SOURCE_FPS, "quiet_gap_ms": QUIET_GAP_MS, "lookback_ms": LOOKBACK_MS, "max_burst_ms": MAX_BURST_MS},
        "population_gate": POPULATION_GATE,
        "population_checks": checks,
        "population": {
            "worlds": len(rows),
            "bursts": sum(int(row["burst_count"]) for row in rows),
            "exit_truths": sum(int(row["exit_truths"]) for row in rows),
            "owned_exit_truths": sum(int(row["owned_exit_truths"]) for row in rows),
            "zero_exit_bursts": sum(value == 0 for value in burst_truth_counts),
            "multi_exit_bursts": sum(value >= 2 for value in burst_truth_counts),
            "three_exit_bursts": sum(value == 3 for value in burst_truth_counts),
            "gt3_exit_bursts": sum(value > 3 for value in burst_truth_counts),
            "max_exit_truths_per_burst": max(burst_truth_counts, default=0),
            "triple_exit_close_worlds": len(triple),
            "triple_exit_close_complete_fraction": triple_fraction,
            "local_double_exit_worlds": len(local_double),
            "local_double_exit_complete_fraction": double_fraction,
            "tangential_exit_truths": tangential_truths,
            "tangential_exit_owned_fraction": tangential_fraction,
            "owner_latency_ms": {"median": None if not all_latencies else median(all_latencies), "p95": _percentile(all_latencies, 0.95), "close_p95": close_p95},
        },
        "by_family": {},
        "world_rows": rows,
        "helper_sha256": sha256_file(Path(__file__)),
        "policy": "Fresh synthetic ownership census only. Truth scores the causal owner after formation; it never opens, refreshes, closes, or links a burst. No model fitting, P065 score, threshold search, holdout, or reviewed-real data.",
    }
    for family in sorted({row["family"] for row in rows}):
        selected = [row for row in rows if row["family"] == family]
        result["by_family"][family] = {
            "worlds": len(selected),
            "bursts": sum(int(row["burst_count"]) for row in selected),
            "exit_truths": sum(int(row["exit_truths"]) for row in selected),
            "owned_exit_truths": sum(int(row["owned_exit_truths"]) for row in selected),
            "max_exit_truths_per_burst": max((int(row["max_exit_truths_per_burst"]) for row in selected), default=0),
        }
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    lower_current_process_priority()
    result = _run()
    print(json.dumps({"decision": result["decision"], "population_checks": result["population_checks"], "population": result["population"], "by_family": result["by_family"], "result": str(RESULT)}, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
