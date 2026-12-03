"""Replay synthetic observations through the same Passage runtime as the engine."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
import json
import gzip
import math
import os
import platform
from pathlib import Path
import time
from typing import Iterator, Sequence

from pipeline.runtime.runtime_env import configure_inference_process_environment

configure_inference_process_environment()

import torch

from pipeline.passage.scene_crossing import MAX_PEOPLE, SceneCrossingRuntime
from pipeline.passage.training.curriculum import DEFAULT_COUNTS, build_curriculum
from pipeline.passage.training.failure_reconstruction import load_family_specs
from pipeline.passage.training.resource_policy import (
    initialize_cpu_worker,
    recommended_dataset_workers,
)
from pipeline.passage.training.runtime_replay import (
    extend_bounded_snapshot_history,
    replay_runtime_tape,
    settled_events_from_snapshot,
)
from pipeline.passage.training.runtime_tape import CameraSample, RuntimeTape, TrackBoundary
from pipeline.passage.training.source_binding import (
    artifact_bindings,
    require_stable_artifact_bindings,
    require_stable_source_binding,
    source_bindings,
)
from pipeline.passage.training.train import (
    DEFAULT_EVENT_ASSOCIATION_MS,
    DEFAULT_START_OBSERVE_SECONDS,
    TruthEvent,
    _score_settled_events,
    _truth_events,
    samples_for_world,
)


@dataclass(frozen=True)
class _PreparedWorld:
    world_id: str
    family: str
    tape: RuntimeTape
    truth: tuple[TruthEvent, ...]
    observable_keys: frozenset[tuple[str, str, str, float]]


class _TimedRuntime:
    """Time the worker's observe/advance/snapshot boundary, excluding tape IO."""

    def __init__(self, **kwargs):
        self._runtime = SceneCrossingRuntime(**kwargs)
        self.settle_ms = getattr(self._runtime, "settle_ms", SceneCrossingRuntime.settle_ms)
        self.compute_ms = {"ordinary": [], "crowded": [], "over_budget": []}
        self.feature_ms = {"ordinary": [], "crowded": [], "over_budget": []}
        self.advance_ms = {"ordinary": [], "crowded": [], "over_budget": []}
        self._batch_seconds = 0.0
        self._population = 0
        self._batches = 0
        self.max_population = 0

    def observe_stream(self, **kwargs):
        started = time.perf_counter()
        self._runtime.observe_stream(**kwargs)
        self._batch_seconds += time.perf_counter() - started
        self._population = max(self._population, len(kwargs["person_tracks"]))
        self.max_population = max(self.max_population, self._population)

    def advance(self, timestamp_ms):
        started = time.perf_counter()
        self._runtime.advance(timestamp_ms)
        self._runtime.snapshot()
        advance_ms = 1000 * (time.perf_counter() - started)
        feature_ms = 1000 * self._batch_seconds
        elapsed_ms = feature_ms + advance_ms
        self._batches += 1
        if self._batches > 20:
            group = "over_budget" if self._population > MAX_PEOPLE else ("crowded" if self._population >= 5 else "ordinary")
            self.compute_ms[group].append(elapsed_ms)
            self.feature_ms[group].append(feature_ms)
            self.advance_ms[group].append(advance_ms)
        self._batch_seconds = 0.0
        self._population = 0

    def flush(self, timestamp_ms):
        return self._runtime.flush(timestamp_ms)

    def snapshot(self):
        return self._runtime.snapshot()

    def __getattr__(self, name: str):
        return getattr(self._runtime, name)


def _timing_summary(values):
    ordered = sorted(values)
    if not ordered:
        return {"count": 0}
    return {"count": len(ordered), "mean": round(sum(ordered) / len(ordered), 4), **{
        name: round(ordered[min(len(ordered)-1, math.ceil(q * len(ordered))-1)], 4)
        for name, q in (("p50", .5), ("p95", .95), ("p99", .99), ("max", 1.0))
    }}


def _prepared_worlds(items, builds):
    if any(build.tape is None for build in builds):
        raise RuntimeError("synthetic preparation did not retain its observation tape")
    return [_PreparedWorld(str(item.world.world_id), item.family, build.tape,
                           tuple(_truth_events(item)), frozenset(build.observable_event_keys))
            for item, build in zip(items, builds, strict=True)]


def _prepare_worlds(items, *, dataset_workers: int, start_observe_seconds: float):
    worker = partial(samples_for_world, start_observe_seconds=start_observe_seconds)
    if dataset_workers > 1:
        with ProcessPoolExecutor(max_workers=dataset_workers, initializer=initialize_cpu_worker) as pool:
            builds = list(pool.map(worker, items, chunksize=1))
    else:
        builds = list(map(worker, items))
    return _prepared_worlds(items, builds)


def _iter_prepared_worlds(
    items,
    *,
    batch_size: int,
    dataset_workers: int,
    start_observe_seconds: float,
    stats: dict[str, float | int] | None = None,
) -> Iterator[_PreparedWorld]:
    """Prepare a bounded number of large RuntimeTapes before evaluating them."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    ordered = tuple(items)
    worker = partial(samples_for_world, start_observe_seconds=start_observe_seconds)
    stats = {} if stats is None else stats
    stats.setdefault("prepare_seconds", 0.0)
    stats.setdefault("batches", 0)

    def chunks():
        for start in range(0, len(ordered), batch_size):
            yield ordered[start : start + batch_size]

    if dataset_workers > 1:
        with ProcessPoolExecutor(
            max_workers=dataset_workers,
            initializer=initialize_cpu_worker,
        ) as pool:
            for chunk in chunks():
                started = time.perf_counter()
                builds = list(pool.map(worker, chunk, chunksize=1))
                stats["prepare_seconds"] = float(stats["prepare_seconds"]) + (
                    time.perf_counter() - started
                )
                stats["batches"] = int(stats["batches"]) + 1
                yield from _prepared_worlds(chunk, builds)
    else:
        for chunk in chunks():
            started = time.perf_counter()
            builds = list(map(worker, chunk))
            stats["prepare_seconds"] = float(stats["prepare_seconds"]) + (
                time.perf_counter() - started
            )
            stats["batches"] = int(stats["batches"]) + 1
            yield from _prepared_worlds(chunk, builds)


def _save_prepared(path, worlds, *, dataset, sources):
    payload = {"schema_version": 1, "data_origin": "synthetic_only",
               "preparation_source_sha256": sources, "dataset": dataset,
               "worlds": [{"world_id": w.world_id, "family": w.family,
                           "tape": {"observations": w.tape.observations,
                                    "boundaries": [asdict(b) for b in w.tape.boundaries],
                                    "censored_births": sorted(w.tape.censored_births),
                                    "camera_samples": [asdict(c) for c in w.tape.camera_samples]},
                           "truth": [asdict(t) for t in w.truth],
                           "observable_keys": sorted(w.observable_keys)} for w in worlds]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(payload, stream, separators=(",", ":"), allow_nan=False)


def _load_prepared(path, sources):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("schema_version") != 1 or payload.get("data_origin") != "synthetic_only":
        raise ValueError("expected a prepared synthetic benchmark dataset")
    if payload["preparation_source_sha256"] != sources:
        raise ValueError("prepared dataset source differs from the staged benchmark source")
    worlds = []
    for row in payload["worlds"]:
        tape = row["tape"]
        worlds.append(_PreparedWorld(row["world_id"], row["family"], RuntimeTape(
            observations=tuple(tape["observations"]),
            boundaries=tuple(TrackBoundary(**b) for b in tape["boundaries"]),
            censored_births=frozenset(map(tuple, tape["censored_births"])),
            camera_samples=tuple(CameraSample(**c) for c in tape["camera_samples"])),
            tuple(TruthEvent(**t) for t in row["truth"]), frozenset(map(tuple, row["observable_keys"]))))
    return worlds, payload["dataset"]


def _evaluate_worlds(prepared_items, *, scene_crossing_model: Path):
    events, truth, failures = [], [], []
    observable = set()
    families = {}
    counters = Counter()
    timings = {"ordinary": [], "crowded": [], "over_budget": []}
    feature_timings = {"ordinary": [], "crowded": [], "over_budget": []}
    advance_timings = {"ordinary": [], "crowded": [], "over_budget": []}
    max_population = 0
    started = time.perf_counter()
    for item in prepared_items:
        world_id = item.world_id
        runtime = _TimedRuntime(checkpoint_path=scene_crossing_model, run_id=world_id)
        support_decisions: list[dict] = []
        support_edges: list[dict] = []
        previous_support_decisions: list[dict] = []
        previous_support_edges: list[dict] = []

        def capture_support(_timestamp_ms, state):
            nonlocal previous_support_decisions, previous_support_edges
            current_decisions = [
                dict(row) for row in state.get("recent_support_decisions") or ()
            ]
            current_edges = [
                dict(row) for row in state.get("recent_support_edges") or ()
            ]
            extend_bounded_snapshot_history(
                support_decisions,
                previous_support_decisions,
                current_decisions,
            )
            extend_bounded_snapshot_history(
                support_edges,
                previous_support_edges,
                current_edges,
            )
            previous_support_decisions = current_decisions
            previous_support_edges = current_edges

        snapshot = replay_runtime_tape(
            runtime,
            item.tape,
            on_advance=capture_support,
        )
        max_population = max(max_population, runtime.max_population)
        emitted = settled_events_from_snapshot(snapshot, stream_id=world_id)
        expected = item.truth
        world_metrics = _score_settled_events(
            emitted, truth_events=expected, observable_event_keys=item.observable_keys,
            family_by_stream={world_id: item.family}, event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
        )
        events.extend(emitted)
        truth.extend(expected)
        observable.update(item.observable_keys)
        families[world_id] = item.family
        counters.update({key: int(snapshot.get(key) or 0) for key in
                         ("inference_total", "support_confirmed_total", "support_expired_total")})
        for group, values in runtime.compute_ms.items():
            timings[group].extend(values)
            feature_timings[group].extend(runtime.feature_ms[group])
            advance_timings[group].extend(runtime.advance_ms[group])
        counts = world_metrics["confusion"]
        if counts["fp"] or counts["fn"]:
            failures.append({
                "world_id": world_id,
                "family": item.family,
                "metrics": world_metrics,
                "events": snapshot.get("events"),
                "support_decisions": support_decisions,
                "support_edges": support_edges,
            })
    metrics = _score_settled_events(
        events, truth_events=truth, observable_event_keys=observable, family_by_stream=families,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    return {"event": metrics, "runtime_counters": dict(counters), "failure_worlds": failures,
            "worker_compute_ms": {group: _timing_summary(values) for group, values in timings.items()},
            "feature_build_ms": {group: _timing_summary(values) for group, values in feature_timings.items()},
            "advance_and_snapshot_ms": {group: _timing_summary(values) for group, values in advance_timings.items()},
            "max_camera_population": max_population,
            "timing_scope": "observe both cameras, feature building, forward, settlement and snapshot; excludes tape IO, worker queue and first 20 batches per world; runs beside live services",
            "runtime_wall_seconds": round(time.perf_counter() - started, 3)}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-crossing-model", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=.02)
    parser.add_argument("--base-seed", type=int, default=20260917)
    parser.add_argument("--dataset-workers", type=int, default=recommended_dataset_workers())
    parser.add_argument(
        "--evaluation-batch-size",
        type=int,
        default=0,
        help=(
            "prepare and evaluate at most this many worlds at once; "
            "0 retains the existing all-world preparation path"
        ),
    )
    parser.add_argument("--family-spec", type=Path, action="append", default=[])
    parser.add_argument("--family-count", type=int, default=100)
    parser.add_argument("--world-id", action="append", default=[])
    for name in (
        "multi-crossing",
        "continuous-stream",
        "local-multiplicity",
        "handoff-robustness",
        "dense-crowd",
        "tangential-edge-transfer",
    ):
        parser.add_argument(f"--{name}", type=int, default=0)
    parser.add_argument("--report", type=Path, required=True)
    preparation = parser.add_mutually_exclusive_group()
    preparation.add_argument("--prepare-only", type=Path, help=argparse.SUPPRESS)
    preparation.add_argument("--prepared-dataset", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if (
        not math.isfinite(args.scale)
        or args.scale < 0
        or args.dataset_workers < 1
        or args.evaluation_batch_size < 0
    ):
        parser.error(
            "scale must be finite and nonnegative; dataset-workers must be positive; "
            "evaluation-batch-size must be nonnegative"
        )
    if args.evaluation_batch_size and (args.prepare_only or args.prepared_dataset):
        parser.error(
            "--evaluation-batch-size is for direct evaluation only; "
            "prepared dataset export/load retains its existing behavior"
        )
    sources = source_bindings()
    artifacts = artifact_bindings(scene_crossing_model=args.scene_crossing_model, prepared_dataset=args.prepared_dataset)
    evaluation = None
    if args.prepared_dataset:
        prepared, dataset = _load_prepared(args.prepared_dataset, sources)
        dataset = {**dataset, "prepared_dataset": artifacts["prepared_dataset"]}
        world_count = len(prepared)
    elif args.evaluation_batch_size:
        items, dataset = _requested_dataset(args, parser)
        world_count = len(items)
        preparation_stats: dict[str, float | int] = {}
        prepared = _iter_prepared_worlds(
            items,
            batch_size=args.evaluation_batch_size,
            dataset_workers=args.dataset_workers,
            start_observe_seconds=DEFAULT_START_OBSERVE_SECONDS,
            stats=preparation_stats,
        )
        evaluation = _evaluate_worlds(
            prepared,
            scene_crossing_model=args.scene_crossing_model,
        )
        dataset["prepare_seconds"] = round(
            float(preparation_stats.get("prepare_seconds", 0.0)),
            3,
        )
        dataset["preparation_batch_size"] = int(args.evaluation_batch_size)
        dataset["preparation_batches"] = int(preparation_stats.get("batches", 0))
    else:
        prepared, dataset = _build_requested_dataset(args, parser)
        world_count = len(prepared)
    if args.prepare_only:
        require_stable_source_binding(sources)
        require_stable_artifact_bindings(artifacts)
        _save_prepared(args.prepare_only, prepared, dataset=dataset, sources=sources)
        print(json.dumps({"prepared_dataset": str(args.prepare_only), "worlds": len(prepared)}))
        return
    result = {"runtime": {"kind": "scene_crossing", "model": artifacts["scene_crossing_model"]},
              "runtime_source_sha256": sources, "dataset": dataset,
              "benchmark_environment": {"machine": platform.machine(), "torch_version": str(torch.__version__),
                  "torch_threads": torch.get_num_threads(),
                  "process_nice": os.getpriority(os.PRIO_PROCESS, 0) if hasattr(os, "getpriority") else None},
              "evaluation": (evaluation if evaluation is not None else
                             _evaluate_worlds(prepared, scene_crossing_model=args.scene_crossing_model))}
    require_stable_source_binding(sources)
    require_stable_artifact_bindings(artifacts)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"report": str(args.report), "worlds": world_count,
                      "event": result["evaluation"]["event"]}, indent=2))


def _requested_dataset(args, parser):
    counts = (DEFAULT_COUNTS.scaled(args.scale) if args.scale else
              replace(DEFAULT_COUNTS, **{name: 0 for name in asdict(DEFAULT_COUNTS)}))
    overrides = {name: getattr(args, name) for name in
                 ("multi_crossing", "continuous_stream", "local_multiplicity",
                  "handoff_robustness", "dense_crowd", "tangential_edge_transfer")
                 if getattr(args, name)}
    counts = replace(counts, **overrides)
    specs = load_family_specs(args.family_spec)
    items = build_curriculum(split="production-runtime-synthetic-eval", counts=counts,
                             base_seed=args.base_seed, family_specs=specs, family_count=args.family_count)
    if args.world_id:
        items = tuple(item for item in items if item.world.world_id in args.world_id)
    if not items:
        parser.error("the request selected no synthetic worlds")
    return items, {"data_origin": "synthetic_only", "worlds": len(items), "counts": asdict(counts),
                   "base_seed": args.base_seed, "family_specs": specs}


def _build_requested_dataset(args, parser):
    items, dataset = _requested_dataset(args, parser)
    started = time.perf_counter()
    prepared = _prepare_worlds(items, dataset_workers=args.dataset_workers,
                               start_observe_seconds=DEFAULT_START_OBSERVE_SECONDS)
    prepare_seconds = time.perf_counter() - started
    return prepared, {**dataset, "prepare_seconds": round(prepare_seconds, 3)}


if __name__ == "__main__":
    main()
