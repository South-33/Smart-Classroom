"""Synthetic-only fixed-camera robustness search for body-clear tangential routes.

This repeats the frozen 28-route physical grid with phase-aligned truth. Every
physically valid route is evaluated on two independent synthetic observation
replicates at 15, 20, and 30 FPS. A route is eligible only if all six profiles
pass the same source-narrowing checks used by the prior phase-aligned search.
The installed camera geometry is held fixed while detector/motion stochasticity
still varies by fresh world seed. No Passage score, threshold, decoder value,
or reviewed-real value is read.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from pipeline.passage.experiment.observation_sequence_fidelity.run import (
    _actor_track_ids,
    _normalized_source_width,
    _subject_profile,
)
from pipeline.passage.experiment.tangential_body_clear_route_search_phase_aligned.run import (
    ACTOR_START_MS,
    END_BEARINGS_DEG,
    HEIGHT_M,
    MIN_ELIGIBLE_CANDIDATES,
    OBSERVATION_START_SECONDS,
    RADII_M,
    SOURCE_PRE_ROLL_MS,
    SPEED_M_S,
    TAIL_WAIT_MS,
    _physical_gate,
    _route_points,
    _timed_route,
)
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _truth_events, samples_for_world
from pipeline.passage.training.worlds import Actor, CrowdedWorld, Scene

ROOT = Path(__file__).resolve().parents[4]
RESULT = ROOT / "pipeline/passage/benchmark/receipts/tangential-body-clear-route-search-fixed-camera-20261104.json"
SEARCH_SEED = 2026115190
SOURCE_FPS = (15.0, 20.0, 30.0)
REPLICATES = 2


def _seed(*parts: object) -> int:
    digest = hashlib.sha256(":".join(str(part) for part in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _candidate_item(radius_m: float, bearing_deg: float, replicate: int, fps: float) -> CurriculumWorld:
    points = _route_points(radius_m, bearing_deg)
    physical = _physical_gate(points)
    if not physical["pass"]:
        raise ValueError("candidate is not body-clear")
    route = _timed_route(points)
    duration_ms = SOURCE_PRE_ROLL_MS + sum(
        math.dist(a, b) / SPEED_M_S * 1000.0 for a, b in zip(points, points[1:])
    ) + TAIL_WAIT_MS
    actor = Actor(
        actor_id=f"multifps-r{int(round(radius_m*100)):03d}-b{int(abs(bearing_deg)):02d}",
        scenario="goal_walk",
        x=float(points[0][0]),
        height=HEIGHT_M,
        start_ms=ACTOR_START_MS,
        end_ms=ACTOR_START_MS + duration_ms,
        floor_trajectory=route,
    )
    world = CrowdedWorld(
        world_id=f"tangential-multifps-r{int(round(radius_m*100)):03d}-b{int(abs(bearing_deg)):02d}-rep{replicate}-fps{int(fps)}",
        split="tangential-body-clear-route-search-multifps",
        seed=_seed(SEARCH_SEED, radius_m, bearing_deg, replicate, fps),
        pattern="tangential_edge_exit",
        actors=(actor,),
        scene=Scene(),
    )
    return CurriculumWorld(
        family="tangential_edge_transfer",
        world=world,
        observation_options={
            "fps": float(fps),
            "camera": {"randomize_geometry": 0.0},
        },
    )


def _profile(item: CurriculumWorld) -> dict[str, Any]:
    truth = _truth_events(item)
    if len(truth) != 1 or truth[0].direction != "exit":
        raise RuntimeError("candidate truth contract failed")
    build = samples_for_world(item, start_observe_seconds=OBSERVATION_START_SECONDS)
    if build.tape is None:
        raise RuntimeError("multi-FPS route search world did not retain RuntimeTape")
    actor_id = item.world.actors[0].actor_id
    track_ids = _actor_track_ids(build, actor_id)
    profile = _subject_profile(
        observations=build.tape.observations,
        center_ms=float(truth[0].timestamp_ms),
        direction="exit",
        track_ids=track_ids,
    )
    widths = _normalized_source_width(profile)
    return {
        "truth_timestamp_ms": float(truth[0].timestamp_ms),
        "source_track_count": int(profile["source_track_count"]),
        "destination_track_count": int(profile["destination_track_count"]),
        "normalized_source_width": {str(int(k)): v for k, v in widths.items()},
    }


def _checks(profile: Mapping[str, Any]) -> dict[str, bool]:
    widths = profile["normalized_source_width"]
    baseline = widths.get("-1500")
    before = widths.get("-500")
    center = widths.get("0")
    return {
        "single_source_track": int(profile["source_track_count"]) == 1,
        "destination_supported": int(profile["destination_track_count"]) >= 1,
        "baseline_supported": baseline is not None,
        "minus500_supported": before is not None,
        "center_supported": center is not None,
        "narrow_by_minus500": before is not None and float(before) < 1.0,
        "narrows_further_by_center": center is not None and before is not None and float(center) < float(before),
    }


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    rows = []
    with exclusive_heavy_job(ROOT, action="tangential-body-clear-route-search-multifps"):
        for radius_m in RADII_M:
            for bearing_deg in END_BEARINGS_DEG:
                points = _route_points(radius_m, bearing_deg)
                physical = _physical_gate(points)
                row: dict[str, Any] = {
                    "radius_m": radius_m,
                    "end_bearing_deg": bearing_deg,
                    "physical": physical,
                    "profiles": [],
                }
                if physical["pass"]:
                    for replicate in range(REPLICATES):
                        for fps in SOURCE_FPS:
                            profile = _profile(_candidate_item(radius_m, bearing_deg, replicate, fps))
                            checks = _checks(profile)
                            row["profiles"].append({
                                "replicate": replicate,
                                "fps": fps,
                                "profile": profile,
                                "checks": checks,
                                "pass": all(checks.values()),
                            })
                row["eligible"] = bool(row["profiles"]) and all(p["pass"] for p in row["profiles"])
                rows.append(row)

    physical_rows = [row for row in rows if row["physical"]["pass"]]
    eligible_rows = [row for row in rows if row["eligible"]]
    selected = None
    if eligible_rows:
        def rank(row: Mapping[str, Any]) -> tuple[float, float, float, float]:
            centers = [float(p["profile"]["normalized_source_width"]["0"]) for p in row["profiles"]]
            before = [float(p["profile"]["normalized_source_width"]["-500"]) for p in row["profiles"]]
            return (max(centers), max(before), float(row["radius_m"]), float(row["end_bearing_deg"]))
        best = min(eligible_rows, key=rank)
        selected = {
            "radius_m": best["radius_m"],
            "end_bearing_deg": best["end_bearing_deg"],
            "worst_center_width_ratio": max(float(p["profile"]["normalized_source_width"]["0"]) for p in best["profiles"]),
            "worst_minus500_width_ratio": max(float(p["profile"]["normalized_source_width"]["-500"]) for p in best["profiles"]),
        }

    result = {
        "schema_version": 1,
        "kind": "passage_tangential_body_clear_route_search_fixed_camera",
        "date": "2026-11-04",
        "decision": "eligible_for_fresh_matched_control_design" if len(eligible_rows) >= MIN_ELIGIBLE_CANDIDATES else "reject_grid_before_control_design",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "search_seed": SEARCH_SEED,
        "grid": {
            "radii_m": RADII_M,
            "end_bearings_deg": END_BEARINGS_DEG,
            "candidates": len(rows),
            "physical_candidates": len(physical_rows),
            "eligible_candidates": len(eligible_rows),
            "minimum_eligible_candidates": MIN_ELIGIBLE_CANDIDATES,
            "source_fps": SOURCE_FPS,
            "replicates_per_fps": REPLICATES,
        },
        "selection": "Among routes passing all six frozen observation profiles, minimize worst event-center width ratio, then worst -500 ms ratio, radius, and end bearing.",
        "selected": selected,
        "rows": rows,
        "bindings": {"helper_sha256": sha256_file(Path(__file__))},
        "policy": "Fresh synthetic-only fixed-camera geometry/observation diagnostic. The prior multi-FPS contract is unchanged except camera mount/optics randomization is disabled. No Passage score, threshold, decoder value, or reviewed-real value is read.",
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    lower_current_process_priority()
    result = _run()
    print(json.dumps({"result": str(RESULT), "decision": result["decision"], "grid": result["grid"], "selected": result["selected"]}, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
