"""Fresh structural census for crowded close edge-narrowing exits.

This experiment does not train or score Passage. It composes only synthetic,
production-visible observation mechanisms that were qualified separately: one
of the six previously phase-aligned body-clear edge routes, one ordinary close
exit, and non-crossing background people. Positive/control pairs share the same
seed, actors and primary prefix; only the primary tail exits versus retreats.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import time
from typing import Any, Mapping, Sequence

from pipeline.passage.experiment.observation_sequence_fidelity.run import (
    _actor_track_ids,
    _normalized_source_width,
    _subject_profile,
)
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.geometry import recording_constrained_cameras
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _truth_events, samples_for_world
from pipeline.passage.training.worlds import Actor, CrowdedWorld, Scene, _tangential_edge_point, truth_for_crowded_world

ROOT = Path(__file__).resolve().parents[4]
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/crowded-close-edge-fidelity-census-v3-freeze-20261104.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/crowded-close-edge-fidelity-census-v3-smoke-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/crowded-close-edge-fidelity-census-v3-20261104.json"
PRIOR_ROUTE_RESULT = ROOT / "pipeline/passage/benchmark/receipts/tangential-body-clear-route-search-phase-aligned-20261104.json"
TRAINING_SOURCE = ROOT / "pipeline/passage/training/train.py"
WORLDS_SOURCE = ROOT / "pipeline/passage/training/worlds.py"
SYNTHETIC_SOURCE = ROOT / "pipeline/passage/training/synthetic.py"
OBSERVATION_SOURCE = ROOT / "pipeline/passage/experiment/observation_sequence_fidelity/run.py"

TECHNICAL_SEED = 2026119102
SCIENTIFIC_SEED = 2026119110
ROUTES = ((1.10, -35.0), (1.10, -45.0), (1.15, -45.0), (1.20, -40.0), (1.20, -45.0), (1.30, -45.0))
FPS_CYCLE = (15.0, 20.0, 30.0)
PAIR_COUNT = 12
ARC_SPAN_DEG = 20.0
ARC_STEPS = 6
SPEED_M_S = 1.0
HEIGHT_M = 1.72
PRIMARY_START_MS = 300.0
SOURCE_PRE_ROLL_MS = 2200.0
TAIL_WAIT_MS = 700.0
OUTSIDE_DEPTH_M = -1.20
OUTSIDE_X_OFFSET_M = 0.35
COMPANION_GAP_MS = 550.0
COMPANION_DURATION_MS = 3900.0
BACKGROUND_COUNT = 12
BACKGROUND_END_MS = 9000.0
OBSERVATION_START_SECONDS = 1.0
GATE = {
    "pairs_min": 12,
    "all_positive_two_exits": True,
    "all_control_one_exit": True,
    "all_close_gap_within_ms": 650.0,
    "all_shared_prefix_exact": True,
    "all_no_unintended_crossings": True,
    "positive_primary_track_coverage_min": 0.90,
    "positive_destination_track_coverage_min": 0.75,
    "positive_width_baseline_coverage_min": 0.80,
    "positive_monotone_narrowing_fraction_min": 2.0 / 3.0,
    "control_predivergence_parity_fraction_min": 0.80,
    "scene_peak_people_median_min": 8.0,
    "all_fps_represented": True,
    "all_routes_represented": True,
}


def _seed(*parts: object) -> int:
    digest = hashlib.sha256(":".join(str(part) for part in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _camera_geometry() -> tuple[tuple[float, float], tuple[float, float]]:
    inside = recording_constrained_cameras()["inside"]
    fx, fy = float(inside.forward[0]), float(inside.forward[1])
    norm = math.hypot(fx, fy)
    return (float(inside.origin[0]), float(inside.origin[1])), (fx / norm, fy / norm)


def _route_prefix(radius_m: float, end_bearing_deg: float) -> tuple[tuple[float, float], ...]:
    camera_xy, forward_xy = _camera_geometry()
    start_bearing = float(end_bearing_deg) + ARC_SPAN_DEG
    return tuple(
        _tangential_edge_point(
            camera_xy=camera_xy,
            forward_xy=forward_xy,
            radius_m=float(radius_m),
            bearing_deg=start_bearing + (float(end_bearing_deg) - start_bearing) * step / (ARC_STEPS - 1),
        )
        for step in range(ARC_STEPS)
    )


def _route_points(radius_m: float, end_bearing_deg: float, *, positive: bool) -> tuple[tuple[float, float], ...]:
    prefix = _route_prefix(radius_m, end_bearing_deg)
    last = prefix[-1]
    crossing = (float(last[0]), 0.0)
    outside = (float(last[0]) + OUTSIDE_X_OFFSET_M, OUTSIDE_DEPTH_M)
    positive_tail = (crossing, outside)
    tail_distance = math.dist(last, crossing) + math.dist(crossing, outside)
    retreat = (float(last[0]) - tail_distance, float(last[1]))
    return (*prefix, *positive_tail) if positive else (*prefix, retreat)


def _timed_route(points: Sequence[tuple[float, float]]) -> tuple[tuple[float, float, float], ...]:
    travel_ms = sum(math.dist(a, b) / SPEED_M_S * 1000.0 for a, b in zip(points, points[1:]))
    duration_ms = SOURCE_PRE_ROLL_MS + travel_ms + TAIL_WAIT_MS
    rows: list[tuple[float, float, float]] = [(0.0, *points[0]), (SOURCE_PRE_ROLL_MS / duration_ms, *points[0])]
    elapsed_ms = SOURCE_PRE_ROLL_MS
    for left, right in zip(points, points[1:]):
        elapsed_ms += math.dist(left, right) / SPEED_M_S * 1000.0
        rows.append((elapsed_ms / duration_ms, *right))
    rows.append((1.0, *points[-1]))
    return tuple(rows)


def _primary_actor(radius_m: float, bearing_deg: float, *, positive: bool) -> Actor:
    points = _route_points(radius_m, bearing_deg, positive=positive)
    route = _timed_route(points)
    travel_ms = sum(math.dist(a, b) / SPEED_M_S * 1000.0 for a, b in zip(points, points[1:]))
    duration_ms = SOURCE_PRE_ROLL_MS + travel_ms + TAIL_WAIT_MS
    return Actor(
        actor_id="primary-edge",
        scenario="goal_walk",
        x=float(points[0][0]),
        height=HEIGHT_M,
        start_ms=PRIMARY_START_MS,
        end_ms=PRIMARY_START_MS + duration_ms,
        floor_trajectory=route,
    )


def _crossing_time(actor: Actor) -> float:
    world = CrowdedWorld("tmp", "tmp", 1, "tangential_edge_exit", (actor,), Scene())
    truth = truth_for_crowded_world(world)
    exits = [row for row in truth if row.direction == "exit"]
    if len(exits) != 1:
        raise RuntimeError(f"expected one exit for actor {actor.actor_id}, got {truth}")
    return float(exits[0].timestamp_ms)


def _companion_actor(primary_cross_ms: float) -> Actor:
    probe = Actor("companion", "exit", 2.62, 1.78, 0.0, COMPANION_DURATION_MS)
    crossing_offset = _crossing_time(probe)
    start_ms = float(primary_cross_ms) + COMPANION_GAP_MS - crossing_offset
    return Actor(
        actor_id="companion",
        scenario="exit",
        x=2.62,
        height=1.78,
        start_ms=start_ms,
        end_ms=start_ms + COMPANION_DURATION_MS,
    )


def _background_actors(pair_index: int) -> tuple[Actor, ...]:
    # Fixed, non-crossing room occupancy. Small pair-index offsets prevent one
    # accidental projection arrangement from owning the entire census.
    base = (
        (-2.20, 1.55), (-1.35, 2.45), (-0.35, 1.85), (0.55, 3.15), (1.15, 2.55),
        (3.45, 1.55), (4.20, 2.35), (3.65, 3.45), (-1.70, 3.55), (0.15, 4.05),
        (2.95, 4.35), (-2.35, 4.45),
    )
    jitter = ((pair_index % 3) - 1) * 0.04
    actors = []
    for index, (x, y) in enumerate(base):
        path = ((0.0, x + jitter, y), (1.0, x + jitter, y))
        actors.append(
            Actor(
                actor_id=f"background-{index:02d}",
                scenario="goal_walk",
                x=x + jitter,
                height=1.58 + 0.035 * (index % 7),
                start_ms=0.0,
                end_ms=BACKGROUND_END_MS,
                floor_trajectory=path,
                floor_headings=((1.0, 0.0),),
                seated=(index % 3 == 0),
            )
        )
    return tuple(actors)


@dataclass(frozen=True, slots=True)
class PairSpec:
    pair_index: int
    radius_m: float
    bearing_deg: float
    fps: float
    seed: int


def _pair_spec(index: int, *, base_seed: int) -> PairSpec:
    route = ROUTES[index % len(ROUTES)]
    fps = FPS_CYCLE[(index + index // len(ROUTES)) % len(FPS_CYCLE)]
    return PairSpec(index, route[0], route[1], fps, _seed(base_seed, "pair", index))


def _world(spec: PairSpec, *, positive: bool) -> CrowdedWorld:
    primary = _primary_actor(spec.radius_m, spec.bearing_deg, positive=positive)
    primary_cross = _crossing_time(_primary_actor(spec.radius_m, spec.bearing_deg, positive=True))
    companion = _companion_actor(primary_cross)
    actors = (primary, companion, *_background_actors(spec.pair_index))
    return CrowdedWorld(
        world_id=f"crowded-close-edge-{spec.pair_index:02d}-{'positive' if positive else 'control'}",
        split="crowded-close-edge-fidelity",
        seed=spec.seed,
        pattern="tangential_edge_exit" if positive else "tangential_edge_turnback",
        actors=actors,
        scene=Scene(),
    )


def _item(spec: PairSpec, *, positive: bool) -> CurriculumWorld:
    return CurriculumWorld(
        family="tangential_edge_transfer",
        world=_world(spec, positive=positive),
        observation_options={"fps": spec.fps},
    )


def _profile(item: CurriculumWorld, *, actor_id: str, center_ms: float) -> tuple[dict[str, Any], Any]:
    build = samples_for_world(item, start_observe_seconds=OBSERVATION_START_SECONDS)
    if build.tape is None:
        raise RuntimeError("fidelity census did not retain RuntimeTape")
    tracks = _actor_track_ids(build, actor_id)
    profile = _subject_profile(
        observations=build.tape.observations,
        center_ms=float(center_ms),
        direction="exit",
        track_ids=tracks,
    )
    return profile, build


def _width_at(widths: Mapping[float, float | None], offset: float) -> float | None:
    return widths.get(float(offset))


def _pair_row(spec: PairSpec) -> dict[str, Any]:
    positive_item = _item(spec, positive=True)
    control_item = _item(spec, positive=False)
    positive_truth = tuple(_truth_events(positive_item))
    control_truth = tuple(_truth_events(control_item))
    primary_truth = [row for row in positive_truth if row.actor_id == "primary-edge" and row.direction == "exit"]
    companion_truth = [row for row in positive_truth if row.actor_id == "companion" and row.direction == "exit"]
    if len(primary_truth) != 1 or len(companion_truth) != 1:
        raise RuntimeError(f"positive truth contract failed: {positive_truth}")
    center_ms = float(primary_truth[0].timestamp_ms)
    positive_profile, positive_build = _profile(positive_item, actor_id="primary-edge", center_ms=center_ms)
    control_profile, control_build = _profile(control_item, actor_id="primary-edge", center_ms=center_ms)
    positive_widths = _normalized_source_width(positive_profile)
    control_widths = _normalized_source_width(control_profile)
    positive_exits = [row for row in positive_truth if row.direction == "exit"]
    control_exits = [row for row in control_truth if row.direction == "exit"]
    intended_ids = {"primary-edge", "companion"}
    unintended_positive = [row.actor_id for row in positive_exits if row.actor_id not in intended_ids]
    unintended_control = [row.actor_id for row in control_exits if row.actor_id != "companion"]
    gap_ms = abs(float(companion_truth[0].timestamp_ms) - center_ms)
    # Every retained route is still on the common arc at these offsets. The
    # shallowest route starts its branch just over 500 ms before crossing, so
    # -500 ms is not a valid prefix-parity checkpoint for every route.
    pre_offsets = (-1500.0, -1000.0)
    parity_checks = []
    for offset in pre_offsets:
        left = _width_at(positive_widths, offset)
        right = _width_at(control_widths, offset)
        parity_checks.append(left is not None and right is not None and abs(float(left) - float(right)) <= 1e-9)
    m1500 = _width_at(positive_widths, -1500.0)
    m500 = _width_at(positive_widths, -500.0)
    center = _width_at(positive_widths, 0.0)
    return {
        "pair_index": spec.pair_index,
        "seed": spec.seed,
        "route": {"radius_m": spec.radius_m, "end_bearing_deg": spec.bearing_deg},
        "fps": spec.fps,
        "positive_truth": [
            {"actor_id": row.actor_id, "direction": row.direction, "timestamp_ms": float(row.timestamp_ms)}
            for row in positive_truth
        ],
        "control_truth": [
            {"actor_id": row.actor_id, "direction": row.direction, "timestamp_ms": float(row.timestamp_ms)}
            for row in control_truth
        ],
        "close_gap_ms": gap_ms,
        "unintended_positive_exits": unintended_positive,
        "unintended_control_exits": unintended_control,
        "positive_profile": {
            "source_track_count": positive_profile["source_track_count"],
            "destination_track_count": positive_profile["destination_track_count"],
            "scene_peak_people": positive_profile["scene_peak_people"],
            "normalized_source_width": {str(int(k)): v for k, v in positive_widths.items()},
            "source_last_relative_ms": positive_profile["source_last_relative_ms"],
            "destination_first_relative_ms": positive_profile["destination_first_relative_ms"],
        },
        "control_profile": {
            "source_track_count": control_profile["source_track_count"],
            "destination_track_count": control_profile["destination_track_count"],
            "scene_peak_people": control_profile["scene_peak_people"],
            "normalized_source_width": {str(int(k)): v for k, v in control_widths.items()},
        },
        "checks": {
            "positive_two_exits": len(positive_exits) == 2,
            "control_one_exit": len(control_exits) == 1,
            "close_gap": gap_ms <= float(GATE["all_close_gap_within_ms"]) + 1e-9,
            "no_unintended_crossings": not unintended_positive and not unintended_control,
            "shared_prefix_exact": _route_prefix(spec.radius_m, spec.bearing_deg) == _route_points(spec.radius_m, spec.bearing_deg, positive=True)[:ARC_STEPS] == _route_points(spec.radius_m, spec.bearing_deg, positive=False)[:ARC_STEPS],
            "positive_source_track": int(positive_profile["source_track_count"]) >= 1,
            "positive_destination_track": int(positive_profile["destination_track_count"]) >= 1,
            "positive_width_baseline": m1500 is not None and m500 is not None and center is not None,
            # At 15 FPS the nearest sampled box can repeat across adjacent
            # probe offsets. Require clear narrowing by -500 ms and no rebound
            # at center rather than inventing sub-frame precision.
            "positive_monotone_narrowing": m1500 is not None and m500 is not None and center is not None and float(m500) < float(m1500) and float(center) <= float(m500) + 1e-12,
            "control_predivergence_parity": all(parity_checks),
        },
        "observable_event_counts": {
            "positive": len(positive_build.observable_event_keys),
            "control": len(control_build.observable_event_keys),
        },
    }


def _fraction(rows: Sequence[Mapping[str, Any]], check: str) -> float:
    return sum(bool(row["checks"][check]) for row in rows) / max(1, len(rows))


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    peaks = [float(row["positive_profile"]["scene_peak_people"]["either"]) for row in rows]
    return {
        "pairs": len(rows),
        "positive_two_exit_fraction": _fraction(rows, "positive_two_exits"),
        "control_one_exit_fraction": _fraction(rows, "control_one_exit"),
        "close_gap_fraction": _fraction(rows, "close_gap"),
        "shared_prefix_fraction": _fraction(rows, "shared_prefix_exact"),
        "no_unintended_crossing_fraction": _fraction(rows, "no_unintended_crossings"),
        "positive_primary_track_coverage": _fraction(rows, "positive_source_track"),
        "positive_destination_track_coverage": _fraction(rows, "positive_destination_track"),
        "positive_width_baseline_coverage": _fraction(rows, "positive_width_baseline"),
        "positive_monotone_narrowing_fraction": _fraction(rows, "positive_monotone_narrowing"),
        "control_predivergence_parity_fraction": _fraction(rows, "control_predivergence_parity"),
        "scene_peak_people_median": None if not peaks else float(median(peaks)),
        "fps": sorted({float(row["fps"]) for row in rows}),
        "routes": sorted({(float(row["route"]["radius_m"]), float(row["route"]["end_bearing_deg"])) for row in rows}),
    }


def _gate(summary: Mapping[str, Any]) -> dict[str, Any]:
    checks = {
        "pairs": int(summary["pairs"]) >= int(GATE["pairs_min"]),
        "positive_two_exits": float(summary["positive_two_exit_fraction"]) == 1.0,
        "control_one_exit": float(summary["control_one_exit_fraction"]) == 1.0,
        "close_gap": float(summary["close_gap_fraction"]) == 1.0,
        "shared_prefix": float(summary["shared_prefix_fraction"]) == 1.0,
        "no_unintended_crossings": float(summary["no_unintended_crossing_fraction"]) == 1.0,
        "primary_track": float(summary["positive_primary_track_coverage"]) >= float(GATE["positive_primary_track_coverage_min"]),
        "destination_track": float(summary["positive_destination_track_coverage"]) >= float(GATE["positive_destination_track_coverage_min"]),
        "width_baseline": float(summary["positive_width_baseline_coverage"]) >= float(GATE["positive_width_baseline_coverage_min"]),
        "monotone_narrowing": float(summary["positive_monotone_narrowing_fraction"]) >= float(GATE["positive_monotone_narrowing_fraction_min"]),
        "control_parity": float(summary["control_predivergence_parity_fraction"]) >= float(GATE["control_predivergence_parity_fraction_min"]),
        "crowd_peak": float(summary["scene_peak_people_median"] or 0.0) >= float(GATE["scene_peak_people_median_min"]),
        "fps": tuple(summary["fps"]) == FPS_CYCLE,
        "routes": set(tuple(row) for row in summary["routes"]) == set(ROUTES),
    }
    return {"pass": all(checks.values()), "checks": checks}


def _bindings() -> dict[str, str]:
    return {
        str(path.relative_to(ROOT)).replace("\\", "/"): sha256_file(path)
        for path in (TRAINING_SOURCE, WORLDS_SOURCE, SYNTHETIC_SOURCE, OBSERVATION_SOURCE, PRIOR_ROUTE_RESULT)
    }


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    rows = [_pair_row(_pair_spec(index, base_seed=TECHNICAL_SEED)) for index in range(2)]
    result = {
        "schema_version": 1,
        "kind": "passage_crowded_close_edge_fidelity_census_smoke",
        "date": "2026-11-04",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "summary": _summary(rows),
        "rows": rows,
        "helper_sha256": sha256_file(Path(__file__)),
        "bindings": _bindings(),
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _freeze_payload() -> dict[str, Any]:
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if smoke.get("seed") != TECHNICAL_SEED:
        raise RuntimeError("technical smoke seed changed")
    if smoke.get("helper_sha256") != sha256_file(Path(__file__)) or smoke.get("bindings") != _bindings():
        raise RuntimeError("technical smoke bindings changed")
    prior = json.loads(PRIOR_ROUTE_RESULT.read_text(encoding="utf-8"))
    eligible = sorted((float(row["radius_m"]), float(row["end_bearing_deg"])) for row in prior["rows"] if row.get("eligible"))
    if eligible != sorted(ROUTES):
        raise RuntimeError("historical eligible route set changed")
    return {
        "schema_version": 1,
        "kind": "passage_crowded_close_edge_fidelity_census_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_scientific_generation",
        "question": "Do previously qualified phase-aligned edge-narrowing routes retain their observation mechanism when composed with one close ordinary exit and crowded non-crossing context?",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "technical_seed": TECHNICAL_SEED,
        "scientific_seed": SCIENTIFIC_SEED,
        "pair_count": PAIR_COUNT,
        "routes": [list(row) for row in ROUTES],
        "fps_cycle": list(FPS_CYCLE),
        "companion_gap_ms": COMPANION_GAP_MS,
        "background_count": BACKGROUND_COUNT,
        "gate": GATE,
        "technical_smoke": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
        "prior_route_evidence": {
            "path": str(PRIOR_ROUTE_RESULT.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(PRIOR_ROUTE_RESULT),
            "decision": prior.get("decision"),
            "eligible_routes": [list(row) for row in eligible],
        },
        "bindings": _bindings(),
        "helper_sha256": sha256_file(Path(__file__)),
        "policy": "No reviewed-real values, Passage logits, thresholds, decoder settings, actor identity at runtime, or model fitting are used. Actor identity is scorer-only for synthetic observation profiling after RuntimeTape construction.",
        "if_passes": "Authorizes generator integration work and a separately frozen synthetic transfer experiment. It does not authorize Passage model selection or production changes.",
        "if_fails": "Close crowded edge-route composition rather than tuning routes, cadence, crowd count, close gap, or gates on the consumed scientific seed.",
    }


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in ("scientific_seed", "pair_count", "routes", "fps_cycle", "companion_gap_ms", "background_count", "gate", "bindings", "helper_sha256"):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"fidelity freeze mismatch: {key}")
    rows = []
    with exclusive_heavy_job(ROOT, action="crowded-close-edge-fidelity-census"):
        started = time.perf_counter()
        for index in range(PAIR_COUNT):
            rows.append(_pair_row(_pair_spec(index, base_seed=SCIENTIFIC_SEED)))
            print(json.dumps({"phase": "crowded_close_edge_fidelity", "completed": index + 1, "total": PAIR_COUNT, "seconds": round(time.perf_counter() - started, 3)}), flush=True)
        if _bindings() != freeze["bindings"]:
            raise RuntimeError("bound sources changed during fidelity census")
    summary = _summary(rows)
    gate = _gate(summary)
    result = {
        "schema_version": 1,
        "kind": "passage_crowded_close_edge_fidelity_census",
        "date": "2026-11-04",
        "decision": "crowded_close_edge_mechanism_pass" if gate["pass"] else "crowded_close_edge_mechanism_fail",
        "seed": SCIENTIFIC_SEED,
        "seed_disposition": "consumed_scientific_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "summary": summary,
        "gate": gate,
        "rows": rows,
        "bindings": _bindings(),
        "helper_sha256": sha256_file(Path(__file__)),
    }
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--technical-smoke", action="store_true")
    parser.add_argument("--freeze-payload", action="store_true")
    args = parser.parse_args()
    lower_current_process_priority()
    if args.technical_smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True))
    elif args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True))
    else:
        result = _run()
        print(json.dumps({"decision": result["decision"], "summary": result["summary"], "gate": result["gate"], "result": str(RESULT)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
