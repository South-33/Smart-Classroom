"""Development-only probe for cheaper PersonViT scheduling around V30.

This harness is intentionally hard-bound to the fully spent Sep-4 development
recordings.  It must never be pointed at the active prospective Sep-10 cohort
or at untouched holdouts.  The probe keeps the frozen V30 detector itself
unchanged and varies only which already-cached PersonViT embeddings are made
available to that runtime.

The question is operational rather than statistical: can cold tracks refresh
appearance much less often while doorway-relevant tracks keep the existing
100 ms cadence, without changing the development truth score?
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

# Match the operator-facing passage harness: running this module from the
# repository root must not depend on wrapper-specific PYTHONPATH state.
_PIPELINE_SRC = Path(__file__).resolve().parents[3] / "src"
if str(_PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_SRC))

import smartcampus.passage.v30_runtime as v30_runtime_module
from smartcampus.passage.v30_runtime import V30PassageRuntime, V30Track

from .controlled_v30_replay import (
    _accepted_identity,
    _doorway_relevant,
    production_v30_runtime_config,
)
from .real_recording_candidate_replay import (
    ReplayUnit,
    Session,
    _clock_mapping,
    _event_payload,
    _load_sessions,
    _make_units,
    _score,
    _window_cycles,
)
from .real_recording_v8_replay import _embedding_key, _load_embedding_cache


DEFAULT_MEDIA_ROOT = Path("output/experiments/passage_research/sep04_real_pilot_v1_media")
DEFAULT_PLAN = Path("output/experiments/passage_research/sep04_real_pilot_v1_plan.json")
DEFAULT_TRUTH = Path("output/experiments/passage_research/sep04_real_pilot_v1_truth.json")
DEFAULT_CACHE = Path("output/experiments/passage_research/sep04_real_all_personvit_cache_v8.npz")
DEFAULT_MODEL = Path("output/soma_personvit/personvit_vits16_ain_unified_aug_n.onnx")
DEFAULT_CONFIG = Path("config.json")
DEFAULT_OUTPUT = Path("output/experiments/passage_research/v30_compute_schedule_probe.json")
EXPECTED_TRUTH_ID = "sep04_real_pilot_v1_truth"
EXPECTED_SESSION_PREFIX = "20260904_"
PROBE_SOURCE = Path(__file__).resolve()
RUNTIME_SOURCE = Path(v30_runtime_module.__file__).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class ComputeSchedule:
    name: str
    cold_refresh_ms: float | None
    hot_gate: str = "recording"
    hot_hold_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.cold_refresh_ms is not None and self.cold_refresh_ms < 100.0:
            raise ValueError("cold refresh cannot be faster than frozen V30's 100 ms cadence")
        if self.hot_gate not in {"recording", "endpoint_any"}:
            raise ValueError(f"unsupported hot gate {self.hot_gate!r}")
        if self.hot_hold_ms < 0.0:
            raise ValueError("hot hold must be non-negative")


def _assert_development_only(
    *,
    media_root: Path,
    truth: Mapping[str, Any],
    sessions: Mapping[str, Session],
) -> None:
    """Fail closed before a compute experiment can touch prospective evidence."""

    if str(truth.get("truth_id") or "") != EXPECTED_TRUTH_ID:
        raise RuntimeError(
            "compute scheduling probe is hard-bound to the spent Sep-4 development truth"
        )
    if media_root.name != DEFAULT_MEDIA_ROOT.name:
        raise RuntimeError(
            "compute scheduling probe is hard-bound to sep04_real_pilot_v1_media"
        )
    bad_sessions = sorted(
        session_id
        for session_id in sessions
        if not str(session_id).startswith(EXPECTED_SESSION_PREFIX)
    )
    if bad_sessions:
        raise RuntimeError(
            "compute scheduling probe refuses non-Sep-4 sessions: " + ", ".join(bad_sessions[:5])
        )


def _is_hot(
    runtime: V30PassageRuntime,
    schedule: ComputeSchedule,
    role: str,
    track: Mapping[str, Any],
    frame_size: tuple[int, int],
) -> bool:
    if schedule.hot_gate == "endpoint_any":
        bbox = tuple(int(round(float(value))) for value in track["bbox"])
        return runtime.appearance_relevant(role, bbox, frame_size)  # type: ignore[arg-type]
    return _doorway_relevant(role, track, frame_size)


def _selected_embedding_keys(
    runtime: V30PassageRuntime,
    cycle: Any,
    schedule: ComputeSchedule,
    hot_until_ms: dict[tuple[str, int], float],
) -> tuple[list[tuple[str, Mapping[str, Any], str]], dict[str, int]]:
    """Select cached embeddings under one development compute schedule."""

    candidates: list[
        tuple[tuple[float, float, str, int], str, Mapping[str, Any], str, Any]
    ] = []
    counters: Counter[str] = Counter()
    uses_frozen_candidate = (
        schedule.hot_gate == "endpoint_any"
        and schedule.cold_refresh_ms is not None
        and abs(float(schedule.cold_refresh_ms) - runtime.source_history_ms) <= 1e-9
        and abs(float(schedule.hot_hold_ms) - runtime.decision_delay_ms) <= 1e-9
    )
    shared_counts_before = Counter(runtime.embedding_schedule_counts)
    for slot, role in (("A", "inside"), ("B", "outside")):
        payload = ((cycle.row.get("tracks") or {}).get(slot) or {})
        if not bool(payload.get("matched")):
            continue
        source_size = payload.get("frame_size") or [1920, 1080]
        frame_size = (int(source_size[0]), int(source_size[1]))
        for track in payload.get("tracks") or []:
            raw_track_id = int(track["track_id"])
            timestamp_ms = float(track["timestamp_ms"])
            if uses_frozen_candidate:
                bbox = tuple(int(round(float(value))) for value in track["bbox"])
                decision = runtime.embedding_schedule_decision(
                    slot,
                    raw_track_id,
                    timestamp_ms,
                    camera_role=role,
                    bbox=bbox,  # type: ignore[arg-type]
                    frame_size=frame_size,
                )
                if decision is None:
                    continue
                key = _embedding_key(
                    cycle.session_id,
                    cycle.sample_index,
                    slot,
                    raw_track_id,
                    timestamp_ms,
                )
                candidates.append(
                    (
                        (*decision.priority, slot, raw_track_id),
                        slot,
                        track,
                        key,
                        decision,
                    )
                )
                continue
            if not runtime.embedding_due(slot, raw_track_id, timestamp_ms):
                continue
            counters["due"] += 1
            mapped = runtime.stable_id_for_raw(slot, raw_track_id)
            relevant_now = _is_hot(runtime, schedule, role, track, frame_size)
            hot_key = (slot, raw_track_id)
            if relevant_now:
                hot_until_ms[hot_key] = max(
                    hot_until_ms.get(hot_key, float("-inf")),
                    timestamp_ms + schedule.hot_hold_ms,
                )
            hot = relevant_now or timestamp_ms <= hot_until_ms.get(hot_key, float("-inf"))
            if hot:
                counters["hot_due"] += 1
            age_ms = runtime.embedding_age_ms(slot, raw_track_id, timestamp_ms)
            bootstrap = mapped is None
            cold_refresh = (
                schedule.cold_refresh_ms is None
                or age_ms >= float(schedule.cold_refresh_ms) - 1e-9
            )
            if not bootstrap and not hot and not cold_refresh:
                counters["cold_skipped"] += 1
                continue
            if bootstrap:
                counters["bootstrap_selected"] += 1
            elif hot:
                counters["hot_selected"] += 1
            else:
                counters["cold_selected"] += 1
            tier = 0.0 if bootstrap else (1.0 if hot else 2.0)
            key = _embedding_key(
                cycle.session_id,
                cycle.sample_index,
                slot,
                raw_track_id,
                timestamp_ms,
            )
            candidates.append(((tier, -age_ms, slot, raw_track_id), slot, track, key, None))
    candidates.sort(key=lambda item: item[0])
    selected_items = candidates[: runtime.max_embed_batch]
    selected = [(slot, track, key) for _priority, slot, track, key, _decision in selected_items]
    if uses_frozen_candidate:
        runtime.record_embedding_batch(
            [
                decision
                for _priority, _slot, _track, _key, decision in selected_items
                if decision is not None
            ],
            eligible_count=len(candidates),
        )
        shared_counts_after = Counter(runtime.embedding_schedule_counts)
        return selected, dict(shared_counts_after - shared_counts_before)
    counters["selected"] = len(selected)
    if selected:
        counters["batch_calls"] = 1
        counters[f"batch_size_{len(selected)}"] = 1
    if len(candidates) > runtime.max_embed_batch:
        counters["saturated_cycles"] = 1
    return selected, dict(counters)


def _replay_unit(
    unit: ReplayUnit,
    *,
    group_sessions: Sequence[Session],
    runtime_config: Mapping[str, Any],
    embedding_cache: Mapping[str, np.ndarray],
    schedule: ComputeSchedule,
) -> tuple[dict[str, Any], dict[str, int]]:
    cycles = _window_cycles(group_sessions, start=unit.window_start, end=unit.window_end)
    mapping = _clock_mapping(cycles)
    runtime = V30PassageRuntime(
        zones=dict(runtime_config["zones"]),
        shadow_only=bool(runtime_config["shadow_only"]),
        run_id=f"compute-probe-{unit.unit_id}",
    )
    totals: Counter[str] = Counter()
    hot_until_ms: dict[tuple[str, int], float] = {}

    for cycle in cycles:
        selected, counters = _selected_embedding_keys(
            runtime,
            cycle,
            schedule,
            hot_until_ms,
        )
        totals.update(counters)
        selected_embeddings: dict[tuple[str, int], np.ndarray] = {}
        for slot, track, key in selected:
            embedding = embedding_cache.get(key)
            if embedding is None:
                raise KeyError(f"missing cached PersonViT embedding {key}")
            selected_embeddings[(slot, int(track["track_id"]))] = embedding

        observed_slots: set[str] = set()
        tracks: list[V30Track] = []
        for slot, role in (("A", "inside"), ("B", "outside")):
            payload = ((cycle.row.get("tracks") or {}).get(slot) or {})
            if not bool(payload.get("matched")):
                continue
            observed_slots.add(slot)
            source_size = payload.get("frame_size") or [1920, 1080]
            frame_size = (int(source_size[0]), int(source_size[1]))
            for track in payload.get("tracks") or []:
                raw_track_id = int(track["track_id"])
                identity_label = _accepted_identity(track)
                tracks.append(
                    V30Track(
                        slot_id=slot,
                        camera_role=role,  # type: ignore[arg-type]
                        raw_track_id=raw_track_id,
                        timestamp_ms=float(track["timestamp_ms"]),
                        frame_index=int(track.get("frame_index") or 0),
                        bbox=tuple(int(round(float(value))) for value in track["bbox"]),  # type: ignore[arg-type]
                        frame_size=frame_size,
                        embedding=selected_embeddings.get((slot, raw_track_id)),
                        identity_label=identity_label,
                        identity_confident=identity_label is not None,
                    )
                )
        runtime.observe_cycle(
            tracks,
            timestamp_ms=float(cycle.cycle_monotonic_ms),
            observed_slots=observed_slots,
        )

    offset = float(mapping["median_offset_seconds"])
    confirmed = [event for event in runtime.reconciler.events if event.status == "confirmed"]
    report = {
        "unit": {
            "unit_id": unit.unit_id,
            "group_id": unit.group_id,
            "window_start": unit.window_start.isoformat(),
            "window_end": unit.window_end.isoformat(),
            "positive_truth_ids": list(unit.positive_truth_ids),
            "negative_session_ids": list(unit.negative_session_ids),
        },
        "clock_mapping": mapping,
        "confirmed_events": [_event_payload(event, offset) for event in confirmed],
    }
    return report, dict(totals)


def _semantic_event_signature(report: Mapping[str, Any]) -> list[tuple[object, ...]]:
    """Compare behavior while ignoring internal stable-ID numbering."""

    result: list[tuple[object, ...]] = []
    for event in report["confirmed_events"]:
        source = event["source"]
        arrival = event.get("arrival")
        result.append(
            (
                event["direction"],
                source["slot_id"],
                round(float(source["timestamp_ms"]), 3),
                None if arrival is None else arrival["slot_id"],
                None if arrival is None else round(float(arrival["timestamp_ms"]), 3),
                event.get("identity_label"),
            )
        )
    return result


def evaluate(
    *,
    media_root: Path = DEFAULT_MEDIA_ROOT,
    plan_path: Path = DEFAULT_PLAN,
    truth_path: Path = DEFAULT_TRUTH,
    cache_path: Path = DEFAULT_CACHE,
    model_path: Path = DEFAULT_MODEL,
    config_path: Path = DEFAULT_CONFIG,
    cold_refresh_ms: Sequence[float] = (250.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0),
    hot_gates: Sequence[str] = ("recording", "endpoint_any"),
    hot_hold_ms: Sequence[float] = (0.0,),
) -> dict[str, Any]:
    truth = json.loads(truth_path.read_text(encoding="utf-8-sig"))
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    sessions = _load_sessions(media_root)
    _assert_development_only(media_root=media_root, truth=truth, sessions=sessions)
    units = _make_units(truth, sessions)
    embedding_cache, cache_metadata = _load_embedding_cache(cache_path, model_path=model_path)
    runtime_config = production_v30_runtime_config(config_path)
    runtime_contract = V30PassageRuntime(
        zones=dict(runtime_config["zones"]),
        shadow_only=bool(runtime_config["shadow_only"]),
        run_id="compute-probe-contract",
    ).embedding_schedule_snapshot()
    sessions_by_group: dict[str, list[Session]] = defaultdict(list)
    for session in sessions.values():
        sessions_by_group[session.group_id].append(session)

    schedules = [ComputeSchedule("production_baseline", None, "recording")]
    for gate in hot_gates:
        for refresh_ms in cold_refresh_ms:
            for hold_ms in hot_hold_ms:
                hold_suffix = "" if float(hold_ms) == 0.0 else f"_hold_{int(hold_ms)}ms"
                schedules.append(
                    ComputeSchedule(
                        name=f"hot_{gate}_cold_{int(refresh_ms)}ms{hold_suffix}",
                        cold_refresh_ms=float(refresh_ms),
                        hot_gate=gate,
                        hot_hold_ms=float(hold_ms),
                    )
                )

    rows: list[dict[str, Any]] = []
    baseline_reports: list[dict[str, Any]] | None = None
    baseline_totals: Counter[str] | None = None
    for schedule in schedules:
        reports: list[dict[str, Any]] = []
        totals: Counter[str] = Counter()
        for unit in units:
            report, counters = _replay_unit(
                unit,
                group_sessions=sessions_by_group[unit.group_id],
                runtime_config=runtime_config,
                embedding_cache=embedding_cache,
                schedule=schedule,
            )
            reports.append(report)
            totals.update(counters)
        score = _score(truth, sessions, reports, plan)
        if baseline_reports is None:
            baseline_reports = reports
            baseline_totals = totals
        assert baseline_reports is not None
        assert baseline_totals is not None
        exact_units = sum(
            report["confirmed_events"] == baseline["confirmed_events"]
            for report, baseline in zip(reports, baseline_reports, strict=True)
        )
        semantic_units = sum(
            _semantic_event_signature(report) == _semantic_event_signature(baseline)
            for report, baseline in zip(reports, baseline_reports, strict=True)
        )
        semantic_mismatches = [
            {
                "unit_id": str(report["unit"]["unit_id"]),
                "baseline": _semantic_event_signature(baseline),
                "candidate": _semantic_event_signature(report),
                "baseline_events": baseline["confirmed_events"],
                "candidate_events": report["confirmed_events"],
            }
            for report, baseline in zip(reports, baseline_reports, strict=True)
            if _semantic_event_signature(report) != _semantic_event_signature(baseline)
        ]
        baseline_selected = int(baseline_totals["selected"])
        baseline_calls = int(baseline_totals["batch_calls"])
        rows.append(
            {
                "schedule": {
                    "name": schedule.name,
                    "hot_gate": schedule.hot_gate,
                    "cold_refresh_ms": schedule.cold_refresh_ms,
                    "hot_hold_ms": schedule.hot_hold_ms,
                    "frozen_hot_refresh_ms": 100.0,
                    "bootstrap_new_tracks": True,
                    "maximum_batch": 8,
                },
                "compute": dict(totals),
                "selected_reduction_fraction": (
                    0.0
                    if baseline_selected == 0
                    else 1.0 - float(totals["selected"]) / baseline_selected
                ),
                "batch_call_reduction_fraction": (
                    0.0
                    if baseline_calls == 0
                    else 1.0 - float(totals["batch_calls"]) / baseline_calls
                ),
                "exact_event_units": exact_units,
                "semantic_event_units": semantic_units,
                "semantic_mismatches": semantic_mismatches,
                "unit_count": len(units),
                "score": {
                    key: score[key]
                    for key in (
                        "truth_crossings",
                        "reviewed_noncrossing_targets",
                        "true_positive",
                        "false_events",
                        "wrong_direction_events",
                        "negative_target_false_events",
                        "precision",
                        "recall",
                        "misses",
                        "pilot_pass",
                    )
                },
            }
        )

    return {
        "schema_version": 1,
        "probe_id": "v30_compute_schedule_probe_sep04_development_only",
        "acceptance_eligible": False,
        "purpose": (
            "Estimate compute savings from event-driven PersonViT scheduling without changing "
            "the frozen V30 detector or touching prospective evidence."
        ),
        "methodology_guard": (
            "Hard-bound to spent Sep-4 development recordings. Results may propose a future "
            "runtime candidate but may not tune or reinterpret frozen V30 prospective evidence."
        ),
        "inputs": {
            "media_root": str(media_root),
            "plan": {"path": str(plan_path), "sha256": _sha256(plan_path)},
            "truth": {"path": str(truth_path), "sha256": _sha256(truth_path)},
            "cache": cache_metadata,
            "model": {"path": str(model_path), "sha256": _sha256(model_path)},
            "config": {"path": str(config_path), "sha256": _sha256(config_path)},
            "implementation": {
                "probe_source": {
                    "path": str(PROBE_SOURCE),
                    "sha256": _sha256(PROBE_SOURCE),
                },
                "runtime_source": {
                    "path": str(RUNTIME_SOURCE),
                    "sha256": _sha256(RUNTIME_SOURCE),
                },
                "runtime_schedule_contract": runtime_contract,
            },
            "session_count": len(sessions),
            "unit_count": len(units),
        },
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--cold-refresh-ms",
        type=float,
        nargs="*",
        default=[250.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0],
    )
    parser.add_argument(
        "--hot-hold-ms",
        type=float,
        nargs="*",
        default=[0.0],
    )
    args = parser.parse_args()
    report = evaluate(
        cold_refresh_ms=args.cold_refresh_ms,
        hot_hold_ms=args.hot_hold_ms,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = [
        {
            "schedule": row["schedule"]["name"],
            "selected_reduction_pct": round(100.0 * row["selected_reduction_fraction"], 1),
            "batch_call_reduction_pct": round(100.0 * row["batch_call_reduction_fraction"], 1),
            "semantic_event_units": f"{row['semantic_event_units']}/{row['unit_count']}",
            "tp": row["score"]["true_positive"],
            "false_events": row["score"]["false_events"],
            "recall": row["score"]["recall"],
            "precision": row["score"]["precision"],
        }
        for row in report["results"]
    ]
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
