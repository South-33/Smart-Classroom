"""Evaluate the actual production Passage runtime on synthetic tracked tapes.

Unlike ``evaluate-synthetic``, which scores one local lifecycle checkpoint, this
command replays each generated world through the live Passage state machine.
Synthetic truth is attached only after the runtime has emitted its events.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from smartcampus.passage.pilot_runtime import PassagePilotRuntime, load_track_checkpoint
from smartcampus.passage.retirement_residual_runtime import (
    PassageRetirementResidualRuntime,
)

from .curriculum import DEFAULT_COUNTS, _truth, build_curriculum
from .failure_reconstruction import load_family_specs
from .runtime_replay import replay_runtime_tape, settled_events_from_snapshot
from .timing import DEFAULT_TEMPORAL_PHASE_PROFILE, apply_temporal_phase
from .train import (
    DEFAULT_EVENT_ASSOCIATION_MS,
    DEFAULT_START_OBSERVE_SECONDS,
    TruthEvent,
    _match_events_to_truth,
    _score_settled_events,
    _zero_curriculum_counts,
    samples_for_world,
)


def _confidence_summary(values: Sequence[float]) -> dict[str, float | int | None]:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return {"count": 0, "min": None, "p50": None, "max": None}
    middle = ordered[len(ordered) // 2]
    return {
        "count": len(ordered),
        "min": ordered[0],
        "p50": middle,
        "max": ordered[-1],
    }


def _event_signature(payload: Mapping[str, Any]) -> str:
    parts = [str(payload.get("settlement") or "unknown")]
    for endpoint in ("source", "arrival"):
        row = payload.get(endpoint)
        if isinstance(row, Mapping):
            parts.append(f"{row.get('camera_role')}:{row.get('boundary')}")
    return "|".join(parts)


def _event_outcome_diagnostics(
    events,
    payloads: Sequence[Mapping[str, Any]],
    truth_events: Sequence[TruthEvent],
) -> dict[str, Any]:
    if len(events) != len(payloads):
        raise RuntimeError("runtime event payload count diverged from settled event count")
    _pairs, matched_events, _matched_truth = _match_events_to_truth(
        events,
        truth_events,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    grouped: dict[str, dict[str, list[float]]] = {}
    for index, payload in enumerate(payloads):
        signature = _event_signature(payload)
        outcome = "tp" if index in matched_events else "fp"
        grouped.setdefault(signature, {"tp": [], "fp": []})[outcome].append(
            float(payload.get("confidence") or 0.0)
        )
    return {
        signature: {
            "tp": _confidence_summary(rows["tp"]),
            "fp": _confidence_summary(rows["fp"]),
        }
        for signature, rows in sorted(grouped.items())
    }


def _runtime_kind(
    *,
    retirement_start_model: Path | None,
) -> str:
    return "retirement_residual" if retirement_start_model is not None else "pilot"


def _runtime_for_world(
    *,
    kind: str,
    parent_model: Path,
    world_id: str,
    retirement_start_model: Path | None,
):
    if kind == "retirement_residual":
        if retirement_start_model is None:
            raise RuntimeError("retirement residual model artifact was not resolved")
        return PassageRetirementResidualRuntime(
            parent_model_path=parent_model,
            retirement_start_model_path=retirement_start_model,
            run_id=world_id,
            candidate_id="synthetic-runtime-evaluation",
        )
    if kind == "pilot":
        return PassagePilotRuntime(model_path=parent_model, run_id=world_id)
    raise RuntimeError(f"unsupported Passage runtime kind: {kind!r}")


def _truth_events(item) -> tuple[TruthEvent, ...]:
    prepared = apply_temporal_phase(item, profile_name=DEFAULT_TEMPORAL_PHASE_PROFILE)
    return tuple(
        TruthEvent(
            world_id=str(item.world.world_id),
            family=str(item.family),
            actor_id=str(event.actor_id),
            direction=str(event.direction),
            timestamp_ms=float(event.timestamp_ms),
        )
        for event in _truth(prepared.world)
    )


def _event_payload(event: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "direction": event.get("direction"),
        "timestamp_ms": event.get("timestamp_ms"),
        "emitted_at_ms": event.get("emitted_at_ms"),
        "settlement": event.get("settlement"),
        "confidence": event.get("confidence"),
        "source": event.get("source"),
        "arrival": event.get("arrival"),
    }


def _prepare_worlds(
    items,
    *,
    start_observe_seconds: float,
):
    """Build tracker/pose runtime tapes once so runtime comparisons reuse identical input."""

    prepared = []
    for item in items:
        build = samples_for_world(item, start_observe_seconds=start_observe_seconds)
        if build.tape is None:
            raise RuntimeError("synthetic world did not retain its runtime tape")
        prepared.append((item, build))
    return prepared


def _evaluate_worlds(
    prepared_items,
    *,
    parent_model: Path,
    start_observe_seconds: float,
    retirement_start_model: Path | None = None,
) -> tuple[dict[str, Any], dict[str, int], list[dict[str, Any]], dict[str, Any]]:
    kind = _runtime_kind(retirement_start_model=retirement_start_model)
    all_events = []
    all_event_payloads: list[Mapping[str, Any]] = []
    all_truth: list[TruthEvent] = []
    observable_keys: set[tuple[str, str, str, float]] = set()
    family_by_stream: dict[str, str] = {}
    runtime_counters: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []

    for item, build in prepared_items:
        world_id = str(item.world.world_id)
        runtime = _runtime_for_world(
            kind=kind,
            parent_model=parent_model,
            world_id=world_id,
            retirement_start_model=retirement_start_model,
        )
        snapshot = replay_runtime_tape(runtime, build.tape)
        events = settled_events_from_snapshot(snapshot, stream_id=world_id)
        event_payloads = list(snapshot.get("events") or ())
        if len(events) != len(event_payloads):
            raise RuntimeError("runtime snapshot event conversion changed event cardinality")
        truth = _truth_events(item)
        family_by_stream[world_id] = str(item.family)
        all_events.extend(events)
        all_event_payloads.extend(event_payloads)
        all_truth.extend(truth)
        observable_keys.update(build.observable_event_keys)
        for key in (
            "decision_history_total",
            "positive_decision_total",
            "retirement_total",
            "retirement_start_fallback_total",
            "retirement_start_specialist_total",
            "retirement_start_specialist_positive_total",
            "suppressed_unpaired_outside_start_total",
            "suppressed_unpaired_outside_end_total",
            "event_history_total",
        ):
            runtime_counters[key] += int(snapshot.get(key, 0) or 0)
        for key, value in (snapshot.get("residual_counters") or {}).items():
            runtime_counters[f"residual.{key}"] += int(value)

        world_metrics = _score_settled_events(
            events,
            truth_events=truth,
            observable_event_keys=build.observable_event_keys,
            family_by_stream={world_id: str(item.family)},
            event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
        )
        confusion = world_metrics["confusion"]
        if int(confusion["fp"]) or int(confusion["fn"]):
            failures.append(
                {
                    "world_id": world_id,
                    "family": str(item.family),
                    "confusion": confusion,
                    "duplicates": int(world_metrics["duplicates"]),
                    "wrong_direction": int(world_metrics["wrong_direction"]),
                    "truth": [
                        {
                            "actor_id": row.actor_id,
                            "direction": row.direction,
                            "timestamp_ms": row.timestamp_ms,
                            "observable_by_parent_window": row.key in build.observable_event_keys,
                        }
                        for row in truth
                    ],
                    "events": [_event_payload(row) for row in snapshot.get("events") or ()],
                    "recent_decisions": list(snapshot.get("recent_decisions") or ()),
                    "residual_counters": dict(snapshot.get("residual_counters") or {}),
                }
            )

    metrics = _score_settled_events(
        all_events,
        truth_events=all_truth,
        observable_event_keys=observable_keys,
        family_by_stream=family_by_stream,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    diagnostics = _event_outcome_diagnostics(all_events, all_event_payloads, all_truth)
    return metrics, dict(sorted(runtime_counters.items())), failures, diagnostics


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dev.ps1 validate passage evaluate-runtime",
        description=(
            "Replay independent generated synthetic worlds through the actual production "
            "Passage runtime. Supply --retirement-start-model to evaluate retirement_residual."
        ),
    )
    parser.add_argument("--parent-model", type=Path, required=True)
    parser.add_argument(
        "--include-parent-baseline",
        action="store_true",
        help="also replay the parent-only pilot runtime on the exact same worlds",
    )
    parser.add_argument("--scale", type=float, default=0.02)
    parser.add_argument("--family-spec", type=Path, action="append", default=[])
    parser.add_argument("--family-count", type=int, default=100)
    parser.add_argument("--base-seed", type=int, default=20260917)
    parser.add_argument(
        "--retirement-start-model",
        type=Path,
        help=(
            "evaluate the fixed retirement-residual candidate using this shorter-horizon "
            "synthetic checkpoint only when a track retires before the parent start decision"
        ),
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)

    kind = _runtime_kind(retirement_start_model=args.retirement_start_model)
    if not math.isfinite(args.scale) or args.scale < 0.0:
        parser.error("--scale must be finite and non-negative")
    if args.family_count < 1:
        parser.error("--family-count must be positive")
    family_specs = load_family_specs(args.family_spec)
    if args.scale == 0.0 and not family_specs:
        parser.error("--scale 0 requires at least one usable --family-spec")

    # Validate the parent and bind its lifecycle horizon before generating worlds.
    _parent, parent_metadata, parent_sha = load_track_checkpoint(args.parent_model)
    start_observe_seconds = float(
        parent_metadata.get("start_observe_seconds", DEFAULT_START_OBSERVE_SECONDS)
    )
    counts = (
        _zero_curriculum_counts()
        if args.scale == 0.0
        else DEFAULT_COUNTS.scaled(args.scale)
    )
    items = build_curriculum(
        split="production-runtime-synthetic-eval",
        counts=counts,
        base_seed=args.base_seed,
        family_specs=family_specs,
        family_count=args.family_count,
    )

    total_started = time.perf_counter()
    phase = time.perf_counter()
    prepared_items = _prepare_worlds(
        items,
        start_observe_seconds=start_observe_seconds,
    )
    preparation_seconds = time.perf_counter() - phase

    started = time.perf_counter()
    event_metrics, runtime_counters, failures, event_outcomes = _evaluate_worlds(
        prepared_items,
        parent_model=args.parent_model,
        start_observe_seconds=start_observe_seconds,
        retirement_start_model=args.retirement_start_model,
    )
    candidate_seconds = time.perf_counter() - started

    parent_baseline = None
    parent_baseline_seconds = 0.0
    if args.include_parent_baseline:
        phase = time.perf_counter()
        baseline_metrics, baseline_counters, baseline_failures, baseline_outcomes = _evaluate_worlds(
            prepared_items,
            parent_model=args.parent_model,
            start_observe_seconds=start_observe_seconds,
            retirement_start_model=None,
        )
        parent_baseline_seconds = time.perf_counter() - phase
        parent_baseline = {
            "event": baseline_metrics,
            "event_outcomes": baseline_outcomes,
            "runtime_counters": baseline_counters,
            "failure_worlds": baseline_failures,
        }

    report = {
        "schema_version": 1,
        "mode": "passage-production-runtime-synthetic-evaluation",
        "runtime": {
            "kind": kind,
            "retirement_start_model": (
                None if args.retirement_start_model is None else str(args.retirement_start_model)
            ),
            "parent_model": {
                "path": str(args.parent_model),
                "sha256": parent_sha,
            },
        },
        "dataset": {
            "data_origin": "synthetic_only",
            "split": "production-runtime-synthetic-eval",
            "scale": args.scale,
            "counts": asdict(counts),
            "base_seed": args.base_seed,
            "family_specs": family_specs,
            "family_count": args.family_count if family_specs else 0,
            "start_observe_seconds": start_observe_seconds,
            "worlds": len(items),
            "note": (
                "Each world is regenerated deterministically once, then its retained production-"
                "shaped runtime tape is replayed through fresh runtime instances. Truth is "
                "attached only after event emission."
            ),
        },
        "evaluation": {
            "event": event_metrics,
            "event_outcomes": event_outcomes,
            "runtime_counters": runtime_counters,
            "failure_worlds": failures,
            "observable_recall_scope": (
                "Observable keys use the parent lifecycle window contract. Total recall remains "
                "the primary full-runtime measure for residual recovery."
            ),
        },
        "parent_baseline": parent_baseline,
        "timing_seconds": {
            "preparation": preparation_seconds,
            "candidate": candidate_seconds,
            "parent_baseline": parent_baseline_seconds,
            "total": time.perf_counter() - total_started,
        },
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.report is None:
        print(rendered)
        return
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(rendered + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(args.report.resolve()),
                "runtime": kind,
                "worlds": len(items),
                "event": {
                    key: value
                    for key, value in event_metrics.items()
                    if key in {
                        "truth_events",
                        "observable_truth_events",
                        "predicted_events",
                        "duplicates",
                        "wrong_direction",
                        "confusion",
                        "precision",
                        "recall",
                        "observable_recall",
                        "f1",
                    }
                },
                "parent_baseline_event": (
                    None
                    if parent_baseline is None
                    else {
                        key: value
                        for key, value in parent_baseline["event"].items()
                        if key in {
                            "predicted_events",
                            "duplicates",
                            "wrong_direction",
                            "confusion",
                            "precision",
                            "recall",
                            "observable_recall",
                            "f1",
                        }
                    }
                ),
                "failure_worlds": len(failures),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
