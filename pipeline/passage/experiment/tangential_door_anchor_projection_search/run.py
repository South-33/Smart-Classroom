"""Deterministic ideal-projection search for doorway-anchored tangential routes.

The failed range-growth diagnostic chose a polar endpoint first, so almost all
candidates missed the body-clear doorway. This search reverses that order: pick
a body-clear source anchor in the left half of the doorway, derive its installed
camera range/bearing, then vary only how much closer to the camera the source
starts while it moves toward that anchor.

No RuntimeTape, detector stress, tracking, Passage output, or reviewed-real data
is read. A candidate must remain physically body-clear and narrow in ideal
projection across multiple body heights and gait phases before it can earn a
fresh stochastic observation gate.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from pipeline.passage.experiment.tangential_body_clear_route_search_phase_aligned.run import (
    ARC_STEPS,
    OUTSIDE_DEPTH_M,
    OUTSIDE_X_OFFSET_M,
    _camera_geometry,
    _physical_gate,
)
from pipeline.passage.training.geometry import (
    project_visible_body,
    recording_constrained_cameras,
)
from pipeline.passage.training.physical_worlds import (
    Scene,
    articulated_body_points,
    ideal_detection,
)
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.worlds import (
    _TANGENTIAL_BODY_CLEARANCE_M,
    _tangential_edge_point,
)


ROOT = Path(__file__).resolve().parents[4]
RESULT = ROOT / "pipeline/passage/benchmark/receipts/tangential-door-anchor-projection-search-20261104.json"

ANCHOR_FRACTIONS = (0.0, 0.20, 0.40)
START_RADIUS_RATIOS = (0.45, 0.60, 0.75)
ARC_SPAN_DEG = 20.0
BODY_HEIGHTS_M = (1.55, 1.72, 1.90)
GAIT_PHASES = (0.0, 0.25, 0.50, 0.75)
MIN_ELIGIBLE_CANDIDATES = 2


def _polar_from_camera(point: tuple[float, float]) -> tuple[float, float]:
    camera_xy, forward_xy = _camera_geometry()
    fx, fy = forward_xy
    right_xy = (fy, -fx)
    dx = float(point[0]) - float(camera_xy[0])
    dy = float(point[1]) - float(camera_xy[1])
    depth = dx * fx + dy * fy
    lateral = dx * right_xy[0] + dy * right_xy[1]
    return math.hypot(depth, lateral), math.degrees(math.atan2(lateral, depth))


def _anchor(fraction: float) -> tuple[float, float]:
    scene = Scene()
    low = float(scene.doorway_min_x) + _TANGENTIAL_BODY_CLEARANCE_M
    high = float(scene.doorway_max_x) - _TANGENTIAL_BODY_CLEARANCE_M
    if not 0.0 <= float(fraction) <= 1.0:
        raise ValueError("doorway anchor fraction must be in [0, 1]")
    x = low + (high - low) * float(fraction)
    return (x, _TANGENTIAL_BODY_CLEARANCE_M)


def _route_points(
    anchor_fraction: float,
    start_radius_ratio: float,
) -> tuple[tuple[float, float], ...]:
    anchor = _anchor(anchor_fraction)
    end_radius, end_bearing = _polar_from_camera(anchor)
    start_radius = end_radius * float(start_radius_ratio)
    start_bearing = end_bearing + ARC_SPAN_DEG
    camera_xy, forward_xy = _camera_geometry()

    prefix: list[tuple[float, float]] = []
    for step in range(ARC_STEPS):
        fraction = step / (ARC_STEPS - 1)
        radius = start_radius + (end_radius - start_radius) * fraction
        bearing = start_bearing + (end_bearing - start_bearing) * fraction
        point = _tangential_edge_point(
            camera_xy=camera_xy,
            forward_xy=forward_xy,
            radius_m=radius,
            bearing_deg=bearing,
        )
        prefix.append((float(point[0]), float(point[1])))
    # Bind the final source coordinate to the physical doorway anchor exactly;
    # the polar reconstruction above should already be numerically identical.
    prefix[-1] = anchor
    crossing = (float(anchor[0]), 0.0)
    outside = (float(anchor[0]) + OUTSIDE_X_OFFSET_M, OUTSIDE_DEPTH_M)
    return (*prefix, crossing, outside)


def _heading(
    points: Sequence[tuple[float, float]],
    index: int,
) -> tuple[float, float]:
    previous = points[max(0, index - 1)]
    following = points[min(len(points) - 1, index + 1)]
    dx = float(following[0]) - float(previous[0])
    dy = float(following[1]) - float(previous[1])
    if math.hypot(dx, dy) <= 1e-12:
        raise RuntimeError("doorway-anchored route produced zero heading")
    return (dx, dy)


def _ideal_width(
    *,
    point: tuple[float, float],
    heading: tuple[float, float],
    height_m: float,
    gait_phase: float,
    role: str,
) -> float | None:
    scene = Scene()
    camera = recording_constrained_cameras(scene=scene)[role]
    body = articulated_body_points(
        (float(point[0]), float(point[1]), 0.0),
        height=float(height_m),
        heading=heading,
        gait_phase=float(gait_phase),
    )
    detection = ideal_detection(project_visible_body(camera, body, scene), camera)
    if not len(detection):
        return None
    return max(0.0, float(detection[0, 2]) - float(detection[0, 0])) / float(camera.width)


def _projection_gate(points: Sequence[tuple[float, float]]) -> dict[str, Any]:
    prefix = tuple(points[:-2])
    source_rows = []
    all_source_visible = True
    all_penultimate_narrow = True
    all_final_narrow = True

    for height_m in BODY_HEIGHTS_M:
        for gait_phase in GAIT_PHASES:
            indices = (0, len(prefix) - 2, len(prefix) - 1)
            widths = [
                _ideal_width(
                    point=prefix[index],
                    heading=_heading(prefix, index),
                    height_m=height_m,
                    gait_phase=gait_phase,
                    role="inside",
                )
                for index in indices
            ]
            first, penultimate, final = widths
            visible = all(value is not None and value > 1e-12 for value in widths)
            penultimate_narrow = bool(visible and float(penultimate) < float(first))
            final_narrow = bool(visible and float(final) < float(penultimate))
            all_source_visible &= visible
            all_penultimate_narrow &= penultimate_narrow
            all_final_narrow &= final_narrow
            source_rows.append(
                {
                    "height_m": height_m,
                    "gait_phase": gait_phase,
                    "first_width": first,
                    "penultimate_width": penultimate,
                    "final_width": final,
                    "penultimate_ratio": (
                        None if not visible else float(penultimate) / float(first)
                    ),
                    "final_ratio": (
                        None if not visible else float(final) / float(first)
                    ),
                }
            )

    destination_visible = True
    destination_widths = []
    outside_heading = (
        float(points[-1][0]) - float(points[-2][0]),
        float(points[-1][1]) - float(points[-2][1]),
    )
    for height_m in BODY_HEIGHTS_M:
        for gait_phase in GAIT_PHASES:
            width = _ideal_width(
                point=points[-1],
                heading=outside_heading,
                height_m=height_m,
                gait_phase=gait_phase,
                role="outside",
            )
            destination_widths.append(width)
            destination_visible &= width is not None and width > 1e-12

    final_ratios = [
        float(row["final_ratio"])
        for row in source_rows
        if row["final_ratio"] is not None
    ]
    penultimate_ratios = [
        float(row["penultimate_ratio"])
        for row in source_rows
        if row["penultimate_ratio"] is not None
    ]
    checks = {
        "all_source_configs_visible": all_source_visible,
        "all_penultimate_source_widths_below_start": all_penultimate_narrow,
        "all_final_source_widths_below_penultimate": all_final_narrow,
        "all_destination_configs_visible": destination_visible,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "worst_penultimate_ratio": max(penultimate_ratios) if penultimate_ratios else None,
        "worst_final_ratio": max(final_ratios) if final_ratios else None,
        "source_rows": source_rows,
        "destination_widths": destination_widths,
    }


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")

    rows = []
    for anchor_fraction in ANCHOR_FRACTIONS:
        for start_radius_ratio in START_RADIUS_RATIOS:
            points = _route_points(anchor_fraction, start_radius_ratio)
            physical = _physical_gate(points)
            projection = _projection_gate(points) if physical["pass"] else None
            anchor = _anchor(anchor_fraction)
            end_radius, end_bearing = _polar_from_camera(anchor)
            rows.append(
                {
                    "anchor_fraction": anchor_fraction,
                    "anchor": [float(anchor[0]), float(anchor[1])],
                    "end_radius_m": end_radius,
                    "end_bearing_deg": end_bearing,
                    "start_radius_ratio": start_radius_ratio,
                    "start_radius_m": end_radius * start_radius_ratio,
                    "physical": physical,
                    "projection": projection,
                    "eligible": bool(
                        physical["pass"]
                        and projection is not None
                        and projection["pass"]
                    ),
                }
            )

    eligible = [row for row in rows if row["eligible"]]
    selected = None
    if eligible:
        best = min(
            eligible,
            key=lambda row: (
                float(row["projection"]["worst_final_ratio"]),
                float(row["projection"]["worst_penultimate_ratio"]),
                float(row["anchor_fraction"]),
                float(row["start_radius_ratio"]),
            ),
        )
        selected = {
            "anchor_fraction": best["anchor_fraction"],
            "anchor": best["anchor"],
            "end_radius_m": best["end_radius_m"],
            "end_bearing_deg": best["end_bearing_deg"],
            "start_radius_ratio": best["start_radius_ratio"],
            "start_radius_m": best["start_radius_m"],
            "worst_penultimate_ratio": best["projection"]["worst_penultimate_ratio"],
            "worst_final_ratio": best["projection"]["worst_final_ratio"],
        }

    result = {
        "schema_version": 1,
        "kind": "passage_tangential_door_anchor_projection_search",
        "date": "2026-11-04",
        "decision": (
            "eligible_for_fresh_runtime_tape_gate"
            if len(eligible) >= MIN_ELIGIBLE_CANDIDATES
            else "reject_door_anchor_geometry_before_runtime_tape"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "grid": {
            "anchor_fractions": ANCHOR_FRACTIONS,
            "start_radius_ratios": START_RADIUS_RATIOS,
            "arc_span_deg": ARC_SPAN_DEG,
            "arc_steps": ARC_STEPS,
            "body_heights_m": BODY_HEIGHTS_M,
            "gait_phases": GAIT_PHASES,
            "candidates": len(rows),
            "physical_candidates": sum(int(row["physical"]["pass"]) for row in rows),
            "eligible_candidates": len(eligible),
            "minimum_eligible_candidates": MIN_ELIGIBLE_CANDIDATES,
        },
        "selection": (
            "Choose among deterministic body-clear candidates that narrow from first "
            "to penultimate to final source projection for every height/gait case and "
            "retain ideal destination visibility. Rank by worst final/start width ratio, "
            "then worst penultimate/start ratio, anchor fraction, and start-radius ratio."
        ),
        "selected": selected,
        "rows": rows,
        "bindings": {"helper_sha256": sha256_file(Path(__file__))},
        "policy": (
            "Deterministic geometry/projection search only. No stochastic observation "
            "seed, RuntimeTape, detector stress, tracking, Passage output, threshold, "
            "decoder value, or reviewed-real value is read."
        ),
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    result = _run()
    print(
        json.dumps(
            {
                "result": str(RESULT),
                "decision": result["decision"],
                "grid": result["grid"],
                "selected": result["selected"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
