"""Replay synthetic observations through the same Passage runtime as the engine."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
import json
import math
from pathlib import Path
import time
from typing import Sequence

from ..scene_crossing import SceneCrossingRuntime
from .curriculum import DEFAULT_COUNTS, build_curriculum
from .failure_reconstruction import load_family_specs
from .resource_policy import initialize_cpu_worker, recommended_dataset_workers
from .runtime_replay import replay_runtime_tape, settled_events_from_snapshot
from .source_binding import artifact_bindings, require_stable_artifact_bindings, require_stable_source_binding, source_bindings
from .train import DEFAULT_EVENT_ASSOCIATION_MS, DEFAULT_START_OBSERVE_SECONDS, _score_settled_events, _truth_events, samples_for_world


def _prepare_worlds(items, *, dataset_workers: int, start_observe_seconds: float):
    worker = partial(samples_for_world, start_observe_seconds=start_observe_seconds)
    if dataset_workers > 1:
        with ProcessPoolExecutor(max_workers=dataset_workers, initializer=initialize_cpu_worker) as pool:
            builds = list(pool.map(worker, items, chunksize=1))
    else:
        builds = list(map(worker, items))
    if any(build.tape is None for build in builds):
        raise RuntimeError("synthetic preparation did not retain its observation tape")
    return list(zip(items, builds, strict=True))


def _evaluate_worlds(prepared_items, *, scene_crossing_model: Path):
    events, truth, failures = [], [], []
    observable = set()
    families = {}
    counters = Counter()
    started = time.perf_counter()
    for item, build in prepared_items:
        world_id = str(item.world.world_id)
        runtime = SceneCrossingRuntime(checkpoint_path=scene_crossing_model, run_id=world_id)
        snapshot = replay_runtime_tape(runtime, build.tape)
        emitted = settled_events_from_snapshot(snapshot, stream_id=world_id)
        expected = _truth_events(item)
        world_metrics = _score_settled_events(
            emitted, truth_events=expected, observable_event_keys=build.observable_event_keys,
            family_by_stream={world_id: item.family}, event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
        )
        events.extend(emitted)
        truth.extend(expected)
        observable.update(build.observable_event_keys)
        families[world_id] = item.family
        counters.update({key: int(snapshot.get(key) or 0) for key in
                         ("inference_total", "support_confirmed_total", "support_expired_total")})
        counts = world_metrics["confusion"]
        if counts["fp"] or counts["fn"]:
            failures.append({"world_id": world_id, "family": item.family, "metrics": world_metrics,
                             "events": snapshot.get("events"), "recent_decisions": snapshot.get("recent_decisions")})
    metrics = _score_settled_events(
        events, truth_events=truth, observable_event_keys=observable, family_by_stream=families,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    return {"event": metrics, "runtime_counters": dict(counters), "failure_worlds": failures,
            "runtime_wall_seconds": round(time.perf_counter() - started, 3)}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-crossing-model", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=.02)
    parser.add_argument("--base-seed", type=int, default=20260917)
    parser.add_argument("--dataset-workers", type=int, default=recommended_dataset_workers())
    parser.add_argument("--family-spec", type=Path, action="append", default=[])
    parser.add_argument("--family-count", type=int, default=100)
    parser.add_argument("--world-id", action="append", default=[])
    for name in ("multi-crossing", "continuous-stream", "local-multiplicity", "handoff-robustness", "dense-crowd"):
        parser.add_argument(f"--{name}", type=int, default=0)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    if not math.isfinite(args.scale) or args.scale < 0 or args.dataset_workers < 1:
        parser.error("scale must be finite and nonnegative; dataset-workers must be positive")
    sources = source_bindings()
    artifacts = artifact_bindings(scene_crossing_model=args.scene_crossing_model)
    counts = (DEFAULT_COUNTS.scaled(args.scale) if args.scale else
              replace(DEFAULT_COUNTS, **{name: 0 for name in asdict(DEFAULT_COUNTS)}))
    overrides = {name: getattr(args, name) for name in
                 ("multi_crossing", "continuous_stream", "local_multiplicity", "handoff_robustness", "dense_crowd")
                 if getattr(args, name)}
    counts = replace(counts, **overrides)
    specs = load_family_specs(args.family_spec)
    items = build_curriculum(split="production-runtime-synthetic-eval", counts=counts,
                             base_seed=args.base_seed, family_specs=specs, family_count=args.family_count)
    if args.world_id:
        items = tuple(item for item in items if item.world.world_id in args.world_id)
    if not items:
        parser.error("the request selected no synthetic worlds")
    started = time.perf_counter()
    prepared = _prepare_worlds(items, dataset_workers=args.dataset_workers,
                               start_observe_seconds=DEFAULT_START_OBSERVE_SECONDS)
    prepare_seconds = time.perf_counter() - started
    result = {"runtime": {"kind": "scene_crossing", "model": artifacts["scene_crossing_model"]},
              "runtime_source_sha256": sources,
              "dataset": {"data_origin": "synthetic_only", "worlds": len(items), "counts": asdict(counts),
                          "base_seed": args.base_seed, "family_specs": specs,
                          "prepare_seconds": round(prepare_seconds, 3)},
              "evaluation": _evaluate_worlds(prepared, scene_crossing_model=args.scene_crossing_model)}
    require_stable_source_binding(sources)
    require_stable_artifact_bindings(artifacts)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"report": str(args.report), "worlds": len(items), "event": result["evaluation"]["event"]}, indent=2))


if __name__ == "__main__":
    main()
