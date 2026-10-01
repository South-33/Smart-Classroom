"""Resumable multi-seed production-runtime evaluation for Passage candidates.

The single-seed evaluator is deliberately kept as the source of truth.  This
module only orchestrates independent seed processes, binds cached reports to
the exact models and runtime source that produced them, and aggregates the
results.  That keeps matrix experiments reproducible without duplicating the
runtime scorer in scratch scripts.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

from .resource_policy import recommended_dataset_workers

from .source_binding import (
    artifact_binding,
    binding_sidecar_path,
    load_bound_report,
    source_bindings,
    write_binding_sidecar,
)


ROOT = Path(__file__).resolve().parents[5]
BINDING_SCHEMA_VERSION = 7


def _model_binding(path: Path | None) -> dict[str, str] | None:
    return artifact_binding(path)


def build_binding(
    *,
    seed: int,
    scale: float,
    multi_crossing: int,
    continuous_stream: int,
    local_multiplicity: int,
    handoff_robustness: int,
    dataset_workers: int,
    parent_model: Path | None,
    retirement_start_model: Path | None,
    scene_boundary_model: Path | None,
    scene_cardinality_model: Path | None,
    scene_crossing_model: Path | None,
) -> dict[str, Any]:
    return {
        "schema_version": BINDING_SCHEMA_VERSION,
        "seed": int(seed),
        "scale": float(scale),
        "multi_crossing": int(multi_crossing),
        "continuous_stream": int(continuous_stream),
        "local_multiplicity": int(local_multiplicity),
        "handoff_robustness": int(handoff_robustness),
        "dataset_workers": int(dataset_workers),
        "models": {
            "parent": _model_binding(parent_model),
            "retirement_start": _model_binding(retirement_start_model),
            "scene_boundary": _model_binding(scene_boundary_model),
            "scene_cardinality": _model_binding(scene_cardinality_model),
            "scene_crossing": _model_binding(scene_crossing_model),
        },
        "source_sha256": source_bindings(ROOT),
    }


def _require_stable_binding(
    expected: Mapping[str, Any],
    **binding_kwargs: Any,
) -> None:
    """Refuse to stamp a report if its inputs changed while the seed was running."""

    actual = build_binding(**binding_kwargs)
    if actual != expected:
        raise RuntimeError(
            "runtime evaluation inputs changed while the seed was running; "
            "discarding the mixed-source result and requiring a clean rerun"
        )


def _cached_report(report_path: Path, binding: Mapping[str, Any]) -> dict[str, Any] | None:
    return load_bound_report(report_path, binding)


def _write_binding(report_path: Path, binding: Mapping[str, Any]) -> None:
    write_binding_sidecar(report_path, binding)


def row_from_report(seed: int, payload: Mapping[str, Any]) -> dict[str, Any]:
    evaluation = payload["evaluation"]
    event = evaluation["event"]
    confusion = event["confusion"]
    counters = evaluation.get("runtime_counters") or {}
    state_maxima = evaluation.get("runtime_state_maxima") or {}
    latency = event.get("latency_ms") or {}
    return {
        "seed": int(seed),
        "tp": int(confusion["tp"]),
        "fp": int(confusion["fp"]),
        "fn": int(confusion["fn"]),
        "duplicates": int(event.get("duplicates", 0)),
        "wrong_direction": int(event.get("wrong_direction", 0)),
        "truth_events": int(event.get("truth_events", 0)),
        "observable_truth_events": int(event.get("observable_truth_events", 0)),
        "unobservable_truth_events": int(event.get("unobservable_truth_events", 0)),
        "unobservable_false_negatives": int(event.get("unobservable_false_negatives", 0)),
        "predicted_events": int(event.get("predicted_events", 0)),
        "deadline_recall_ms": dict(event.get("deadline_recall_ms") or {}),
        "observable_deadline_recall_ms": dict(
            event.get("observable_deadline_recall_ms") or {}
        ),
        "by_family": dict(event.get("by_family") or {}),
        "by_pattern": dict(event.get("by_pattern") or {}),
        "latency_ms": dict(latency),
        "runtime_state_maxima": {
            str(key): value
            for key, value in state_maxima.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        },
        "runtime_counters": {
            str(key): int(value)
            for key, value in counters.items()
            if isinstance(value, (int, bool))
        },
    }


def aggregate_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    totals = Counter()
    runtime_counters = Counter()
    runtime_state_maxima: dict[str, float] = defaultdict(float)
    latency_max_ms: float | None = None
    latency_worst_p95_ms: float | None = None
    families: dict[str, Counter[str]] = defaultdict(Counter)
    patterns: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    for row in rows:
        for key in (
            "tp",
            "fp",
            "fn",
            "duplicates",
            "wrong_direction",
            "truth_events",
            "observable_truth_events",
            "unobservable_truth_events",
            "unobservable_false_negatives",
            "predicted_events",
        ):
            totals[key] += int(row.get(key, 0))
        for key, value in (row.get("runtime_counters") or {}).items():
            runtime_counters[str(key)] += int(value)
        for key, value in (row.get("runtime_state_maxima") or {}).items():
            runtime_state_maxima[str(key)] = max(
                runtime_state_maxima[str(key)], float(value)
            )
        latency = row.get("latency_ms") or {}
        if isinstance(latency, Mapping):
            value = latency.get("max")
            if isinstance(value, (int, float)):
                latency_max_ms = float(value) if latency_max_ms is None else max(latency_max_ms, float(value))
            value = latency.get("p95")
            if isinstance(value, (int, float)):
                latency_worst_p95_ms = (
                    float(value)
                    if latency_worst_p95_ms is None
                    else max(latency_worst_p95_ms, float(value))
                )
        for family, metrics in (row.get("by_family") or {}).items():
            if not isinstance(metrics, Mapping):
                continue
            for key in ("tp", "fp", "fn"):
                families[str(family)][key] += int(metrics.get(key, 0))
        for family, family_patterns in (row.get("by_pattern") or {}).items():
            if not isinstance(family_patterns, Mapping):
                continue
            for pattern, metrics in family_patterns.items():
                if not isinstance(metrics, Mapping):
                    continue
                for key in ("tp", "fp", "fn"):
                    patterns[str(family)][str(pattern)][key] += int(
                        metrics.get(key, 0)
                    )
    tp = totals["tp"]
    fp = totals["fp"]
    fn = totals["fn"]
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-12, precision + recall)

    def aggregate_deadlines(key: str) -> dict[str, dict[str, float | int]]:
        deadline_totals: dict[str, Counter[str]] = defaultdict(Counter)
        for row in rows:
            values = row.get(key) or {}
            if not isinstance(values, Mapping):
                continue
            for deadline_ms, metrics in values.items():
                if not isinstance(metrics, Mapping):
                    continue
                deadline_totals[str(deadline_ms)]["tp"] += int(metrics.get("tp", 0))
                deadline_totals[str(deadline_ms)]["truth_events"] += int(
                    metrics.get("truth_events", 0)
                )
        return {
            deadline_ms: {
                "tp": values["tp"],
                "truth_events": values["truth_events"],
                "recall": values["tp"] / max(1, values["truth_events"]),
            }
            for deadline_ms, values in sorted(
                deadline_totals.items(), key=lambda item: int(item[0])
            )
        }

    return {
        **dict(sorted(totals.items())),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "deadline_recall_ms": aggregate_deadlines("deadline_recall_ms"),
        "observable_deadline_recall_ms": aggregate_deadlines(
            "observable_deadline_recall_ms"
        ),
        "runtime_counters": dict(sorted(runtime_counters.items())),
        "runtime_state_maxima": dict(sorted(runtime_state_maxima.items())),
        "latency_ms": {
            "max_across_seeds": latency_max_ms,
            "worst_seed_p95": latency_worst_p95_ms,
        },
        "by_family": {
            family: dict(sorted(metrics.items()))
            for family, metrics in sorted(families.items())
        },
        "by_pattern": {
            family: {
                pattern: dict(sorted(metrics.items()))
                for pattern, metrics in sorted(family_patterns.items())
            }
            for family, family_patterns in sorted(patterns.items())
        },
    }


def _evaluate_seed(
    *,
    seed: int,
    scale: float,
    multi_crossing: int,
    continuous_stream: int,
    local_multiplicity: int,
    handoff_robustness: int,
    dataset_workers: int,
    parent_model: Path | None,
    retirement_start_model: Path | None,
    scene_boundary_model: Path | None,
    scene_cardinality_model: Path | None,
    scene_crossing_model: Path | None,
    report_path: Path,
    reuse_existing: bool,
) -> tuple[dict[str, Any], bool]:
    binding_kwargs = dict(
        seed=seed,
        scale=scale,
        multi_crossing=multi_crossing,
        continuous_stream=continuous_stream,
        local_multiplicity=local_multiplicity,
        handoff_robustness=handoff_robustness,
        dataset_workers=dataset_workers,
        parent_model=parent_model,
        retirement_start_model=retirement_start_model,
        scene_boundary_model=scene_boundary_model,
        scene_cardinality_model=scene_cardinality_model,
        scene_crossing_model=scene_crossing_model,
    )
    binding = build_binding(**binding_kwargs)
    cached = _cached_report(report_path, binding) if reuse_existing else None
    if cached is not None:
        return row_from_report(seed, cached), True

    command = [
        sys.executable,
        "-m",
        "smartcampus.passage.training.synthetic_runtime_evaluation",
        "--scale",
        str(scale),
        "--multi-crossing",
        str(multi_crossing),
        "--continuous-stream",
        str(continuous_stream),
        "--local-multiplicity",
        str(local_multiplicity),
        "--handoff-robustness",
        str(handoff_robustness),
        "--base-seed",
        str(seed),
        "--dataset-workers",
        str(dataset_workers),
        "--report",
        str(report_path),
    ]
    if parent_model is not None:
        command.extend(("--parent-model", str(parent_model)))
    optional = (
        ("--retirement-start-model", retirement_start_model),
        ("--scene-boundary-model", scene_boundary_model),
        ("--scene-cardinality-model", scene_cardinality_model),
        ("--scene-crossing-model", scene_crossing_model),
    )
    for flag, path in optional:
        if path is not None:
            command.extend((flag, str(path)))

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "pipeline/src")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            f"runtime evaluation failed for seed {seed}\n{completed.stdout}\n{completed.stderr}"
        )
    try:
        _require_stable_binding(binding, **binding_kwargs)
    except RuntimeError:
        report_path.unlink(missing_ok=True)
        binding_sidecar_path(report_path).unlink(missing_ok=True)
        raise
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    _write_binding(report_path, binding)
    return row_from_report(seed, payload), False


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dev.ps1 validate passage bench",
        description="Run and aggregate independent Passage production-runtime seed evaluations."
    )
    parser.add_argument(
        "--parent-model",
        type=Path,
        help="legacy lifecycle parent; not needed for --scene-crossing-model",
    )
    parser.add_argument("--retirement-start-model", type=Path)
    parser.add_argument("--scene-boundary-model", type=Path)
    parser.add_argument("--scene-cardinality-model", type=Path)
    parser.add_argument("--scene-crossing-model", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--scale", type=float, default=0.05)
    parser.add_argument("--multi-crossing", type=int, default=0)
    parser.add_argument("--continuous-stream", type=int, default=0)
    parser.add_argument("--local-multiplicity", type=int, default=0)
    parser.add_argument("--handoff-robustness", type=int, default=0)
    parser.add_argument("--dataset-workers", type=int, default=1)
    parser.add_argument("--parallelism", type=int, default=recommended_dataset_workers())
    parser.add_argument(
        "--report-dir",
        type=Path,
        help="per-seed cache directory; defaults beside --report",
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="ignore exact source/model-bound seed caches and rerun every seed",
    )
    parser.add_argument("--reuse-existing", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.scene_crossing_model is None and args.parent_model is None:
        parser.error("--parent-model is required unless --scene-crossing-model is supplied")
    if args.parallelism < 1:
        raise ValueError("parallelism must be positive")
    if args.parallelism > 1 and args.dataset_workers > 1:
        parser.error(
            "avoid nested multiprocessing: when --parallelism is greater than 1, "
            "set --dataset-workers 1; alternatively use --parallelism 1 with "
            "multiple dataset workers"
        )
    if args.multi_crossing < 0:
        raise ValueError("multi-crossing must be non-negative")
    if args.continuous_stream < 0:
        raise ValueError("continuous-stream must be non-negative")
    if args.local_multiplicity < 0:
        raise ValueError("local-multiplicity must be non-negative")
    if args.handoff_robustness < 0:
        raise ValueError("handoff-robustness must be non-negative")
    seeds = list(dict.fromkeys(int(seed) for seed in args.seeds))
    if not seeds:
        raise ValueError("at least one seed is required")

    report_dir = args.report_dir or (
        args.report.parent / f"{args.report.stem}-seeds"
    )
    rows: list[dict[str, Any]] = []
    cache_hits = 0
    with ThreadPoolExecutor(max_workers=args.parallelism) as pool:
        futures = {}
        for seed in seeds:
            report_path = report_dir / f"seed-{seed}.json"
            future = pool.submit(
                _evaluate_seed,
                seed=seed,
                scale=args.scale,
                multi_crossing=args.multi_crossing,
                continuous_stream=args.continuous_stream,
                local_multiplicity=args.local_multiplicity,
                handoff_robustness=args.handoff_robustness,
                dataset_workers=args.dataset_workers,
                parent_model=args.parent_model,
                retirement_start_model=args.retirement_start_model,
                scene_boundary_model=args.scene_boundary_model,
                scene_cardinality_model=args.scene_cardinality_model,
                scene_crossing_model=args.scene_crossing_model,
                report_path=report_path,
                reuse_existing=not args.fresh,
            )
            futures[future] = seed
        for future in as_completed(futures):
            row, cached = future.result()
            rows.append(row)
            cache_hits += int(cached)
            print(
                json.dumps(
                    {
                        "seed": row["seed"],
                        "tp": row["tp"],
                        "fp": row["fp"],
                        "fn": row["fn"],
                        "duplicates": row["duplicates"],
                        "wrong_direction": row["wrong_direction"],
                        "cached": cached,
                    }
                ),
                flush=True,
            )

    rows.sort(key=lambda row: int(row["seed"]))
    report = {
        "schema_version": 1,
        "seeds": seeds,
        "scale": float(args.scale),
        "multi_crossing": int(args.multi_crossing),
        "continuous_stream": int(args.continuous_stream),
        "local_multiplicity": int(args.local_multiplicity),
        "handoff_robustness": int(args.handoff_robustness),
        "cache_hits": cache_hits,
        "rows": rows,
        "aggregate": aggregate_rows(rows),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"phase": "done", "report": str(args.report), "aggregate": report["aggregate"]}), flush=True)


if __name__ == "__main__":
    main()
