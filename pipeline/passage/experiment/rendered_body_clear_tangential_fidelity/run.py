"""Full-resolution RGB perception diagnostic for one body-clear tangential exit.

This diagnostic renders one previously qualified body-clear center path through
the existing rendered-observation owner, then runs production detector,
TrackTrack, and pose. Passage is never instantiated or scored. The question is
whether pixel-level perception can express gradual source-edge narrowing plus
destination support even though the procedural projected-body observer could
not produce robust raw geometric narrowing.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.training.crowd_motion import _wall_clear
from pipeline.passage.training.geometry import recording_constrained_cameras
from pipeline.passage.training.physical_worlds import Scene, articulated_body_points
from pipeline.passage.training.rendered_observation import (
    BLENDER_WORKER,
    DEFAULT_RENDER_HEIGHT,
    DEFAULT_RENDER_WIDTH,
    _blender_version,
    _production_tape,
    _run_blender,
    _write_tape,
    build_owned_actor_render_spec,
    discover_blender,
    perception_endpoint_summary,
    perception_handoff_summary,
    perception_source_edge_timeline,
    physical_crossing,
    rendered_frame_set_sha256,
)
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import (
    require_stable_source_binding,
    sha256_file,
    source_bindings,
)
from pipeline.passage.training.worlds import Actor, _TANGENTIAL_BODY_CLEARANCE_M, _tangential_edge_point
from pipeline.runtime.config import load_production_config

ROOT = Path(__file__).resolve().parents[4]
RESULT = ROOT / "pipeline/passage/benchmark/receipts/rendered-body-clear-tangential-fidelity-20261104.json"
OUTPUT = ROOT / "pipeline/passage/training/output/rendered-observation/body-clear-tangential-fidelity-20261104"

FPS = 15.0
WIDTH = DEFAULT_RENDER_WIDTH
HEIGHT = DEFAULT_RENDER_HEIGHT
CLIP = "Walk_Loop"
ACTOR_HEIGHT_M = 1.72
SPEED_M_S = 1.0
SOURCE_PRE_ROLL_MS = 2200.0
TAIL_WAIT_MS = 700.0
POST_ACTOR_TAIL_MS = 0.0
ANCHOR_FRACTION = 0.20
START_RADIUS_RATIO = 0.60
ARC_SPAN_DEG = 20.0
ARC_STEPS = 6
OUTSIDE_X_OFFSET_M = 0.35
OUTSIDE_DEPTH_M = -1.20
NEAREST_TOLERANCE_MS = 150.0
SOURCE_BASELINE_OFFSET_MS = -1500.0
SOURCE_MID_OFFSET_MS = -500.0


def _camera_geometry() -> tuple[tuple[float, float], tuple[float, float]]:
    inside = recording_constrained_cameras()["inside"]
    fx, fy = float(inside.forward[0]), float(inside.forward[1])
    norm = math.hypot(fx, fy)
    if norm <= 1e-12:
        raise RuntimeError("inside camera horizontal direction is degenerate")
    return (
        (float(inside.origin[0]), float(inside.origin[1])),
        (fx / norm, fy / norm),
    )


def _polar_from_camera(point: tuple[float, float]) -> tuple[float, float]:
    camera_xy, forward_xy = _camera_geometry()
    fx, fy = forward_xy
    right_xy = (fy, -fx)
    dx = float(point[0]) - float(camera_xy[0])
    dy = float(point[1]) - float(camera_xy[1])
    depth = dx * fx + dy * fy
    lateral = dx * right_xy[0] + dy * right_xy[1]
    return math.hypot(depth, lateral), math.degrees(math.atan2(lateral, depth))


def _route_points() -> tuple[tuple[float, float], ...]:
    scene = Scene()
    low = float(scene.doorway_min_x) + _TANGENTIAL_BODY_CLEARANCE_M
    high = float(scene.doorway_max_x) - _TANGENTIAL_BODY_CLEARANCE_M
    anchor = (
        low + (high - low) * ANCHOR_FRACTION,
        _TANGENTIAL_BODY_CLEARANCE_M,
    )
    end_radius, end_bearing = _polar_from_camera(anchor)
    start_radius = end_radius * START_RADIUS_RATIO
    start_bearing = end_bearing + ARC_SPAN_DEG
    camera_xy, forward_xy = _camera_geometry()
    prefix = []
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
    prefix[-1] = anchor
    return (
        *prefix,
        (float(anchor[0]), 0.0),
        (float(anchor[0]) + OUTSIDE_X_OFFSET_M, OUTSIDE_DEPTH_M),
    )


def _timed_route(points: Sequence[tuple[float, float]]) -> tuple[tuple[float, float, float], ...]:
    travel_ms = sum(
        math.dist(left, right) / SPEED_M_S * 1000.0
        for left, right in zip(points, points[1:])
    )
    duration_ms = SOURCE_PRE_ROLL_MS + travel_ms + TAIL_WAIT_MS
    rows: list[tuple[float, float, float]] = [(0.0, *points[0])]
    rows.append((SOURCE_PRE_ROLL_MS / duration_ms, *points[0]))
    elapsed_ms = SOURCE_PRE_ROLL_MS
    for left, right in zip(points, points[1:]):
        elapsed_ms += math.dist(left, right) / SPEED_M_S * 1000.0
        rows.append((elapsed_ms / duration_ms, *right))
    rows.append((1.0, *points[-1]))
    return tuple(rows)


def _route_physical_checks(points: Sequence[tuple[float, float]]) -> dict[str, bool]:
    scene = Scene()
    prefix = points[:-2]
    center_clear = all(
        _wall_clear(left, right, _TANGENTIAL_BODY_CLEARANCE_M, scene)
        for left, right in zip(points, points[1:])
    )
    crossing_heading = (0.0, -1.0)
    crossing_body = articulated_body_points(
        (float(points[-2][0]), float(points[-2][1]), 0.0),
        height=ACTOR_HEIGHT_M,
        heading=crossing_heading,
        gait_phase=0.0,
    )
    crossing_fits = all(
        scene.doorway_min_x <= float(point[0]) <= scene.doorway_max_x
        and float(point[2]) <= scene.doorway_height
        for point in crossing_body
    )
    return {
        "source_centers_stay_inside": all(
            float(y) >= _TANGENTIAL_BODY_CLEARANCE_M - 1e-9
            for _x, y in prefix
        ),
        "center_path_body_clear": center_clear,
        "crossing_articulated_body_fits_doorway_at_gait_zero": crossing_fits,
    }


def _actor() -> Actor:
    points = _route_points()
    checks = _route_physical_checks(points)
    if not all(checks.values()):
        raise RuntimeError(f"render route failed physical checks: {checks}")
    route = _timed_route(points)
    duration_ms = SOURCE_PRE_ROLL_MS + sum(
        math.dist(left, right) / SPEED_M_S * 1000.0
        for left, right in zip(points, points[1:])
    ) + TAIL_WAIT_MS
    return Actor(
        actor_id="rendered-body-clear-tangential",
        scenario="goal_walk",
        x=float(points[0][0]),
        height=ACTOR_HEIGHT_M,
        start_ms=0.0,
        end_ms=duration_ms,
        floor_trajectory=route,
    )


def _source_rows(tape: Any) -> list[Mapping[str, Any]]:
    return sorted(
        (
            row
            for row in tape.observations
            if str(row.get("camera_role")) == "inside"
        ),
        key=lambda row: float(row["timestamp_ms"]),
    )


def _width_fraction(row: Mapping[str, Any]) -> float:
    bbox = [float(value) for value in row["bbox"]]
    frame_width = max(1.0, float(row["frame_size"][0]))
    return max(0.0, bbox[2] - bbox[0]) / frame_width


def _nearest_source_row(
    rows: Sequence[Mapping[str, Any]],
    target_ms: float,
) -> Mapping[str, Any] | None:
    if not rows:
        return None
    row = min(rows, key=lambda value: abs(float(value["timestamp_ms"]) - target_ms))
    return (
        row
        if abs(float(row["timestamp_ms"]) - target_ms) <= NEAREST_TOLERANCE_MS
        else None
    )


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite rendered output: {OUTPUT}")
    actor = _actor()
    points = _route_points()
    physical_checks = _route_physical_checks(points)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    sources_before = source_bindings()
    production = load_production_config()
    blender = discover_blender()
    requested_spec = build_owned_actor_render_spec(
        output_dir=OUTPUT,
        actor=actor,
        direction="exit",
        fps=FPS,
        width=WIDTH,
        height=HEIGHT,
        clip=CLIP,
        post_actor_tail_ms=POST_ACTOR_TAIL_MS,
    )
    spec = {
        **requested_spec,
        "renderer": {
            "blender_version": _blender_version(blender),
            "worker_sha256": sha256_file(BLENDER_WORKER),
        },
    }
    spec_path = OUTPUT / "render-spec.json"
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with exclusive_heavy_job(ROOT, action="rendered-body-clear-tangential-fidelity"):
        blender_metrics = _run_blender(blender, spec_path)
        manifest_path = OUTPUT / "render-manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if str(manifest.get("spec_sha256")) != sha256_file(spec_path):
            raise RuntimeError("render manifest is not bound to current spec")
        truth = physical_crossing(manifest, "exit")
        tape, perception = _production_tape(
            output_dir=OUTPUT,
            manifest=manifest,
            production=production,
        )

    tape_path = OUTPUT / "runtime-tape.json"
    _write_tape(tape_path, tape)
    handoff = perception_handoff_summary(perception, truth, fps=FPS)
    endpoints = perception_endpoint_summary(tape, truth)
    timeline = perception_source_edge_timeline(tape, perception, truth)
    rows = _source_rows(tape)
    crossing_ms = float(truth["timestamp_ms"])
    baseline_row = _nearest_source_row(
        rows, crossing_ms + SOURCE_BASELINE_OFFSET_MS
    )
    mid_row = _nearest_source_row(rows, crossing_ms + SOURCE_MID_OFFSET_MS)
    final_row = rows[-1] if rows else None
    source_track_ids = sorted(
        {int(row["local_track_id"]) for row in rows}
    )
    destination_rows = [
        row
        for row in tape.observations
        if str(row.get("camera_role")) == "outside"
    ]
    destination_track_ids = sorted(
        {int(row["local_track_id"]) for row in destination_rows}
    )
    baseline_width = (
        None if baseline_row is None else _width_fraction(baseline_row)
    )
    mid_width = None if mid_row is None else _width_fraction(mid_row)
    final_width = None if final_row is None else _width_fraction(final_row)
    checks = {
        "physical_route_valid": all(physical_checks.values()),
        "single_source_track": len(source_track_ids) == 1,
        "destination_supported": bool(destination_rows),
        "baseline_source_width_supported": baseline_width is not None,
        "minus500_source_width_supported": mid_width is not None,
        "source_narrows_by_minus500": (
            baseline_width is not None
            and mid_width is not None
            and mid_width < baseline_width
        ),
        "source_narrows_further_by_final_observation": (
            mid_width is not None
            and final_width is not None
            and final_width < mid_width
        ),
    }
    mechanism_observed = all(checks.values())
    require_stable_source_binding(sources_before)
    result = {
        "schema_version": 1,
        "kind": "passage_rendered_body_clear_tangential_fidelity",
        "date": "2026-11-04",
        "decision": (
            "body_clear_rgb_edge_mechanism_observed"
            if mechanism_observed
            else "body_clear_rgb_edge_mechanism_not_established"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "passage_scored": False,
        "production_action": "none_P065_retained",
        "route": {
            "anchor_fraction": ANCHOR_FRACTION,
            "start_radius_ratio": START_RADIUS_RATIO,
            "added_yaw_deg": 0.0,
            "actor_height_m": ACTOR_HEIGHT_M,
            "speed_m_s": SPEED_M_S,
            "source_pre_roll_ms": SOURCE_PRE_ROLL_MS,
            "tail_wait_ms": TAIL_WAIT_MS,
            "points": [[float(x), float(y)] for x, y in points],
            "physical_checks": physical_checks,
        },
        "render": {
            "fps": FPS,
            "resolution": [WIDTH, HEIGHT],
            "clip": CLIP,
            "spec_sha256": sha256_file(spec_path),
            "frame_set_sha256": rendered_frame_set_sha256(OUTPUT, manifest),
            "blender_metrics": blender_metrics,
        },
        "truth": truth,
        "perception": {
            "checks": checks,
            "source_track_ids": source_track_ids,
            "destination_track_ids": destination_track_ids,
            "source_observation_count": len(rows),
            "destination_observation_count": len(destination_rows),
            "baseline_offset_ms": SOURCE_BASELINE_OFFSET_MS,
            "mid_offset_ms": SOURCE_MID_OFFSET_MS,
            "nearest_tolerance_ms": NEAREST_TOLERANCE_MS,
            "baseline_width_fraction": baseline_width,
            "mid_width_fraction": mid_width,
            "final_width_fraction": final_width,
            "final_source_from_crossing_ms": (
                None
                if final_row is None
                else float(final_row["timestamp_ms"]) - crossing_ms
            ),
            "handoff": handoff,
            "endpoints": endpoints,
            "source_edge_timeline": timeline,
        },
        "bindings": {
            "helper_sha256": sha256_file(Path(__file__)),
            "rendered_observation_sha256": sha256_file(
                ROOT / "pipeline/passage/training/rendered_observation.py"
            ),
            "blender_worker_sha256": sha256_file(BLENDER_WORKER),
            "runtime_tape_sha256": sha256_file(tape_path),
        },
        "policy": (
            "Full-resolution synthetic RGB observation diagnostic only. The route was "
            "selected from prior synthetic clipping evidence, not reviewed real data. "
            "Production detector/TrackTrack/pose are used, but Passage is never instantiated "
            "or scored. A pass establishes only that body-clear RGB perception can express "
            "the edge-narrowing handoff; it does not authorize model selection."
        ),
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    lower_current_process_priority()
    result = _run()
    print(
        json.dumps(
            {
                "result": str(RESULT),
                "decision": result["decision"],
                "checks": result["perception"]["checks"],
                "widths": {
                    "baseline": result["perception"]["baseline_width_fraction"],
                    "minus500": result["perception"]["mid_width_fraction"],
                    "final": result["perception"]["final_width_fraction"],
                },
                "handoff": result["perception"]["handoff"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
