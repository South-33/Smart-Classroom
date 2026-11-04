"""Synthetic-only matched control gate for the selected body-clear tangential route.

The gate does not score Passage. Each pair uses the same seed, actor identity,
source FPS, physical height, speed, temporal phase, and selected source arc.
The positive crosses the doorway; the control spends the same remaining path
length moving laterally while staying inside. Synthetic actor identity is used
only to recover scorer-side track fragments after RuntimeTape generation.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.experiment.observation_sequence_fidelity.run import (
    _actor_track_ids,
    _normalized_source_width,
    _subject_profile,
)
from pipeline.passage.experiment.tangential_body_clear_route_search_phase_aligned.run import (
    HEIGHT_M,
    SOURCE_PRE_ROLL_MS,
    SPEED_M_S,
    TAIL_WAIT_MS,
    _route_points,
)
from pipeline.passage.training.crowd_motion import _wall_clear
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _truth_events, samples_for_world
from pipeline.passage.training.worlds import Actor, CrowdedWorld, Scene, _TANGENTIAL_BODY_CLEARANCE_M

ROOT = Path(__file__).resolve().parents[4]
RESULT = ROOT / "pipeline/passage/benchmark/receipts/tangential-body-clear-matched-control-result-20261104.json"

SEED = 2026114990
PAIR_COUNT = 6
SOURCE_FPS = (15.0, 20.0, 30.0)
RADIUS_M = 1.30
END_BEARING_DEG = -45.0
MIN_POSITIVE_OBSERVATION_PASSES = 5
PREFIX_PARITY_TOLERANCE = 1e-9
PREFIX_OFFSETS_MS = (-1500.0, -1000.0, -500.0)


def _seed(*parts: object) -> int:
    digest = hashlib.sha256(":".join(str(part) for part in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _timed_route(points: Sequence[tuple[float, float]]) -> tuple[tuple[float, float, float], ...]:
    travel_ms = sum(math.dist(a, b) / SPEED_M_S * 1000.0 for a, b in zip(points, points[1:]))
    duration_ms = SOURCE_PRE_ROLL_MS + travel_ms + TAIL_WAIT_MS
    rows: list[tuple[float, float, float]] = [(0.0, *points[0])]
    rows.append((SOURCE_PRE_ROLL_MS / duration_ms, *points[0]))
    elapsed_ms = SOURCE_PRE_ROLL_MS
    for left, right in zip(points, points[1:]):
        elapsed_ms += math.dist(left, right) / SPEED_M_S * 1000.0
        rows.append((elapsed_ms / duration_ms, *right))
    rows.append((1.0, *points[-1]))
    return tuple(rows)


def _pair_points() -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]:
    positive = _route_points(RADIUS_M, END_BEARING_DEG)
    prefix = positive[:-2]
    tail_distance = sum(math.dist(a, b) for a, b in zip(positive[-3:], positive[-2:]))
    retreat = (prefix[-1][0] - tail_distance, prefix[-1][1])
    control = (*prefix, retreat)
    scene = Scene()
    if not all(_wall_clear(a, b, _TANGENTIAL_BODY_CLEARANCE_M, scene) for a, b in zip(control, control[1:])):
        raise RuntimeError("matched control tail is not body-clear")
    if min(y for _x, y in control) < _TANGENTIAL_BODY_CLEARANCE_M - 1e-9:
        raise RuntimeError("matched control left the inside side")
    return positive, control


def _world(pair_index: int, branch: str) -> CurriculumWorld:
    positive, control = _pair_points()
    points = positive if branch == "exit" else control
    actor_id = f"body-clear-matched-{pair_index:02d}"
    route = _timed_route(points)
    total_ms = SOURCE_PRE_ROLL_MS + sum(
        math.dist(a, b) / SPEED_M_S * 1000.0 for a, b in zip(points, points[1:])
    ) + TAIL_WAIT_MS
    actor = Actor(
        actor_id=actor_id,
        scenario="goal_walk",
        x=float(points[0][0]),
        height=HEIGHT_M,
        start_ms=300.0,
        end_ms=300.0 + total_ms,
        floor_trajectory=route,
    )
    pair_seed = _seed(SEED, "pair", pair_index)
    world = CrowdedWorld(
        world_id=f"body-clear-matched-{pair_index:02d}-{branch}",
        split="tangential-body-clear-matched-control",
        seed=pair_seed,
        pattern="tangential_edge_exit" if branch == "exit" else "tangential_edge_turnback",
        actors=(actor,),
        scene=Scene(),
    )
    return CurriculumWorld(
        family="tangential_edge_transfer",
        world=world,
        observation_options={"fps": SOURCE_FPS[pair_index % len(SOURCE_FPS)]},
    )


def _width_at(profile: Mapping[str, Any], offset_ms: float) -> float | None:
    role = str(profile["source_role"])
    for row in profile["roles"][role]["trajectory"]:
        if abs(float(row["offset_ms"]) - offset_ms) > 1e-9:
            continue
        metrics = row.get("metrics")
        return None if not isinstance(metrics, Mapping) else float(metrics["bbox_width"])
    return None


def _profile(item: CurriculumWorld, *, center_ms: float) -> dict[str, Any]:
    build = samples_for_world(item, start_observe_seconds=1.0)
    if build.tape is None:
        raise RuntimeError("matched-control world did not retain RuntimeTape")
    actor_id = item.world.actors[0].actor_id
    track_ids = _actor_track_ids(build, actor_id)
    profile = _subject_profile(
        observations=build.tape.observations,
        center_ms=float(center_ms),
        direction="exit",
        track_ids=track_ids,
    )
    widths = _normalized_source_width(profile)
    return {
        "source_track_count": int(profile["source_track_count"]),
        "destination_track_count": int(profile["destination_track_count"]),
        "normalized_source_width": {str(int(k)): v for k, v in widths.items()},
        "prefix_bbox_width": {str(int(offset)): _width_at(profile, offset) for offset in PREFIX_OFFSETS_MS},
    }


def _positive_checks(profile: Mapping[str, Any]) -> dict[str, bool]:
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
    positive_points, control_points = _pair_points()
    rows = []
    with exclusive_heavy_job(ROOT, action="tangential-body-clear-matched-control"):
        for pair_index in range(PAIR_COUNT):
            positive_item = _world(pair_index, "exit")
            control_item = _world(pair_index, "turnback")
            positive_truth = _truth_events(positive_item)
            control_truth = _truth_events(control_item)
            if len(positive_truth) != 1 or positive_truth[0].direction != "exit":
                raise RuntimeError("positive matched world lost exact exit truth")
            if control_truth:
                raise RuntimeError("matched turnback control gained crossing truth")
            center_ms = float(positive_truth[0].timestamp_ms)
            positive_profile = _profile(positive_item, center_ms=center_ms)
            control_profile = _profile(control_item, center_ms=center_ms)
            parity = {}
            for offset in PREFIX_OFFSETS_MS:
                left = positive_profile["prefix_bbox_width"][str(int(offset))]
                right = control_profile["prefix_bbox_width"][str(int(offset))]
                parity[str(int(offset))] = (
                    left is not None and right is not None and abs(float(left) - float(right)) <= PREFIX_PARITY_TOLERANCE
                )
            checks = _positive_checks(positive_profile)
            rows.append({
                "pair_index": pair_index,
                "fps": SOURCE_FPS[pair_index % len(SOURCE_FPS)],
                "positive_truth_ms": center_ms,
                "positive_profile": positive_profile,
                "control_profile": control_profile,
                "positive_checks": checks,
                "prefix_parity": parity,
                "positive_pass": all(checks.values()),
                "prefix_parity_pass": all(parity.values()),
            })

    positive_passes = sum(int(row["positive_pass"]) for row in rows)
    prefix_parity_passes = sum(int(row["prefix_parity_pass"]) for row in rows)
    checks = {
        "positive_observation_passes": positive_passes >= MIN_POSITIVE_OBSERVATION_PASSES,
        "all_prefixes_observation_matched": prefix_parity_passes == PAIR_COUNT,
        "all_controls_have_no_truth": True,
        "physical_source_prefix_exact": positive_points[:-2] == control_points[:-1],
        "equal_post_prefix_path_length": abs(
            sum(math.dist(a, b) for a, b in zip(positive_points[-3:], positive_points[-2:]))
            - math.dist(control_points[-2], control_points[-1])
        ) <= 1e-9,
    }
    result = {
        "schema_version": 1,
        "kind": "passage_tangential_body_clear_matched_control_result",
        "date": "2026-11-04",
        "decision": "eligible_for_fresh_crowd_composition" if all(checks.values()) else "reject_before_crowd_composition",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "seed": SEED,
        "pair_count": PAIR_COUNT,
        "selected_geometry": {"radius_m": RADIUS_M, "end_bearing_deg": END_BEARING_DEG},
        "source_fps": SOURCE_FPS,
        "minimum_positive_observation_passes": MIN_POSITIVE_OBSERVATION_PASSES,
        "checks": checks,
        "positive_observation_passes": positive_passes,
        "prefix_parity_passes": prefix_parity_passes,
        "rows": rows,
        "bindings": {"helper_sha256": sha256_file(Path(__file__))},
        "policy": "Synthetic-only matched physical/observation gate. No Passage score, threshold, decoder value, or reviewed-real value is read.",
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    lower_current_process_priority()
    result = _run()
    print(json.dumps({"result": str(RESULT), "decision": result["decision"], "checks": result["checks"], "positive_observation_passes": result["positive_observation_passes"]}, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
