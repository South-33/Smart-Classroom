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
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[5]
BINDING_SCHEMA_VERSION = 7


def _source_bindings() -> dict[str, str]:
    # This outer cache bypasses dataset generation entirely on a hit. Bind the
    # simulator, labels, features, tracker and settlement too, not just the six
    # orchestration/runtime files: any of them can change the scored population.
    # Discover files on every call so additions and removals also invalidate it.
    package = ROOT / "pipeline/src/smartcampus"
    paths = {
        path
        for path in package.rglob("*")
        if path.is_file()
        and path.suffix in {".py", ".yaml", ".yml"}
        and "tests" not in path.relative_to(package).parts
    }
    paths.update(ROOT / name for name in ("config.json", "dev.ps1"))
    return {
        path.relative_to(ROOT).as_posix(): _sha256_file(path)
        for path in sorted(paths)
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _model_binding(path: Path | None) -> dict[str, str] | None:
    if path is None:
        return None
    resolved = path.expanduser().resolve()
    return {"path": str(resolved), "sha256": _sha256_file(resolved)}


def build_binding(
    *,
    seed: int,
    scale: float,
    multi_crossing: int,
    continuous_stream: int,
    local_multiplicity: int,
    handoff_robustness: int,
    dataset_workers: int,
    parent_model: Path,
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
        "source_sha256": _source_bindings(),
    }


def _binding_path(report_path: Path) -> Path:
    return report_path.with_suffix(report_path.suffix + ".binding.json")


def _cached_report(report_path: Path, binding: Mapping[str, Any]) -> dict[str, Any] | None:
    binding_path = _binding_path(report_path)
    if not report_path.exists() or not binding_path.exists():
        return None
    try:
        stored_binding = json.loads(binding_path.read_text(encoding="utf-8"))
        if stored_binding != binding:
            return None
        return json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _write_binding(report_path: Path, binding: Mapping[str, Any]) -> None:
    path = _binding_path(report_path)
    path.write_text(json.dumps(binding, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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
    parent_model: Path,
    retirement_start_model: Path | None,
    scene_boundary_model: Path | None,
    scene_cardinality_model: Path | None,
    scene_crossing_model: Path | None,
    report_path: Path,
    reuse_existing: bool,
) -> tuple[dict[str, Any], bool]:
    binding = build_binding(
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
    cached = _cached_report(report_path, binding) if reuse_existing else None
    if cached is not None:
        return row_from_report(seed, cached), True

    command = [
        sys.executable,
        "-m",
        "smartcampus.passage.training.synthetic_runtime_evaluation",
        "--parent-model",
        str(parent_model),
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
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    _write_binding(report_path, binding)
    return row_from_report(seed, payload), False


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run and aggregate independent Passage production-runtime seed evaluations."
    )
    parser.add_argument("--parent-model", type=Path, required=True)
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
    parser.add_argument("--parallelism", type=int, default=4)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args(argv)
    if args.parallelism < 1:
        raise ValueError("parallelism must be positive")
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

    rows: list[dict[str, Any]] = []
    cache_hits = 0
    with ThreadPoolExecutor(max_workers=args.parallelism) as pool:
        futures = {}
        for seed in seeds:
            report_path = args.report_dir / f"seed-{seed}.json"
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
                reuse_existing=args.reuse_existing,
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
