"""Full-resolution matched RGB gate for crowded close edge narrowing.

This is a synthetic observation-fidelity experiment, not a training family.
It keeps the previously observed full-resolution tangential source route exact,
adds one body-clear close exit and four independently simulated non-crossing
background walkers, then runs production detector, TrackTrack and pose. Passage
is not scored. Synthetic actor identity is used only after perception to score
which rendered track or raw detector box belongs to the owned target actor.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import cv2

from pipeline.passage.training import rendered_observation as ro
from pipeline.passage.training.crowd_motion import _wall_clear
from pipeline.passage.training.crowded_worlds import _dense_goal_world
from pipeline.passage.training.geometry import recording_constrained_cameras
from pipeline.passage.training.physical_worlds import (
    Camera,
    Scene,
    articulated_body_points,
    project_body,
)
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import (
    require_stable_source_binding,
    sha256_file,
    source_bindings,
)
from pipeline.passage.training.worlds import (
    Actor,
    CrowdedWorld,
    _TANGENTIAL_BODY_CLEARANCE_M,
    _tangential_edge_point,
    actor_state,
    truth_for_crowded_world,
)
from pipeline.runtime.config import load_production_config


ROOT = Path(__file__).resolve().parents[4]
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/rendered-crowded-close-edge-fidelity-v3-freeze-20261104.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/rendered-crowded-close-edge-fidelity-v3-smoke-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/rendered-crowded-close-edge-fidelity-v3-20261104.json"
OUTPUT_ROOT = ROOT / "pipeline/passage/training/output/rendered-observation"
ASSET = ROOT / "pipeline/passage/training/assets/human-motion/locomotion.glb"
PRIOR_RGB = ROOT / "pipeline/passage/benchmark/receipts/rendered-body-clear-tangential-fidelity-20261104.json"
PRIOR_TRACKER_DIAG = ROOT / "pipeline/passage/benchmark/receipts/rendered-body-clear-tangential-tracker-admission-diagnosis-20261104.json"
PRIOR_CLOSE_CONTROL = ROOT / "pipeline/passage/benchmark/receipts/tangential-close-composition-v4-control-failure-diagnostic-20261104.json"

TECHNICAL_PHASE_SEED = 2026119164
TECHNICAL_BACKGROUND_START = 2026119280
SCIENTIFIC_BACKGROUND_START = 2026119250
BACKGROUND_SEARCH_COUNT = 10
SCIENTIFIC_PHASE_SEED = 2026119260

FPS = 15.0
TECHNICAL_SIZE = (640, 360)
SCIENTIFIC_SIZE = (1920, 1080)
CLIP = "Walk_Loop"
TARGET_HEIGHT_M = 1.72
TARGET_SPEED_M_S = 1.0
SOURCE_PRE_ROLL_MS = 2200.0
TAIL_WAIT_MS = 700.0
ANCHOR_FRACTION = 0.20
START_RADIUS_RATIO = 0.60
ARC_SPAN_DEG = 20.0
ARC_STEPS = 6
OUTSIDE_X_OFFSET_M = 0.35
OUTSIDE_DEPTH_M = -1.20

COMPANION_X_M = 1.94
COMPANION_HEIGHT_M = 1.78
COMPANION_DURATION_MS = 3900.0
COMPANION_GAP_MS = 550.0
TARGET_COMPANION_CLEARANCE_M = 0.50
BACKGROUND_COUNT = 4
BACKGROUND_CLEARANCE_M = 0.72
NEAR_BACKGROUND_MAX_M = 1.50
PHYSICAL_STEP_MS = 20.0
BACKGROUND_STEP_MS = 50.0
RENDER_TAIL_MS = 300.0

BASELINE_OFFSET_MS = -1500.0
MID_OFFSET_MS = -500.0
PROFILE_TOLERANCE_MS = 150.0
TARGET_TRACK_IOU_MIN = 0.50
TARGET_TRACK_MARGIN_MIN = 0.10
TARGET_RAW_IOU_MIN = 0.30
TARGET_RAW_MARGIN_MIN = 0.05
CROWD_TRACK_PEAK_MIN = 4

GATE = {
    "positive_truth_count": 2,
    "control_truth_count": 1,
    "companion_gap_max_abs_error_ms": 1.0,
    "target_companion_clearance_min_m": TARGET_COMPANION_CLEARANCE_M,
    "background_clearance_min_m": BACKGROUND_CLEARANCE_M,
    "background_count": BACKGROUND_COUNT,
    "near_background_required": True,
    "prebranch_pixels_exact": True,
    "positive_source_baseline_required": True,
    "positive_source_minus500_required": True,
    "positive_source_single_track": True,
    "positive_source_narrows_by_minus500": True,
    "positive_source_narrows_further_by_final": True,
    "positive_raw_destination_support": True,
    "control_source_baseline_required": True,
    "control_source_minus500_required": True,
    "control_prebranch_widths_exact": True,
    "positive_crowd_track_peak_min": CROWD_TRACK_PEAK_MIN,
    "control_crowd_track_peak_min": CROWD_TRACK_PEAK_MIN,
}


@dataclass(frozen=True, slots=True)
class BackgroundSelection:
    seed: int
    actors: tuple[Actor, ...]
    selected_min_distances_m: tuple[float, ...]
    population: int
    moving_population: int
    closest_m: float
    near_count: int


@dataclass(frozen=True, slots=True)
class MatchedPair:
    positive: CrowdedWorld
    control: CrowdedWorld
    target_actor_id: str
    companion_actor_id: str
    target_crossing_ms: float
    branch_ms: float
    render_end_ms: float
    target_companion_min_distance_m: float
    background: BackgroundSelection


def _assert_prior_rgb_route() -> dict[str, Any]:
    payload = json.loads(PRIOR_RGB.read_text(encoding="utf-8"))
    route = payload.get("route") or {}
    expected_points = tuple(
        (float(row[0]), float(row[1]))
        for row in route.get("points", ())
    )
    if tuple(_positive_points()) != expected_points:
        raise RuntimeError("rendered crowded-edge target route diverged from prior RGB receipt")
    expected_scalars = {
        "actor_height_m": TARGET_HEIGHT_M,
        "source_pre_roll_ms": SOURCE_PRE_ROLL_MS,
        "speed_m_s": TARGET_SPEED_M_S,
        "tail_wait_ms": TAIL_WAIT_MS,
    }
    for key, value in expected_scalars.items():
        if abs(float(route.get(key, float("nan"))) - float(value)) > 1e-9:
            raise RuntimeError(f"prior RGB route {key} changed")
    return payload


def _camera_geometry() -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the geometry owner used by the qualified historical RGB route."""
    inside = recording_constrained_cameras()["inside"]
    fx, fy = float(inside.forward[0]), float(inside.forward[1])
    norm = math.hypot(fx, fy)
    return (float(inside.origin[0]), float(inside.origin[1])), (fx / norm, fy / norm)


def _polar_from_camera(point: tuple[float, float]) -> tuple[float, float]:
    camera_xy, forward_xy = _camera_geometry()
    right_xy = (forward_xy[1], -forward_xy[0])
    dx = float(point[0]) - camera_xy[0]
    dy = float(point[1]) - camera_xy[1]
    depth = dx * forward_xy[0] + dy * forward_xy[1]
    lateral = dx * right_xy[0] + dy * right_xy[1]
    return math.hypot(depth, lateral), math.degrees(math.atan2(lateral, depth))


def _source_prefix() -> tuple[tuple[float, float], ...]:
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
    rows = []
    for step in range(ARC_STEPS):
        fraction = step / (ARC_STEPS - 1)
        point = _tangential_edge_point(
            camera_xy=camera_xy,
            forward_xy=forward_xy,
            radius_m=start_radius + (end_radius - start_radius) * fraction,
            bearing_deg=start_bearing + (end_bearing - start_bearing) * fraction,
        )
        rows.append((float(point[0]), float(point[1])))
    rows[-1] = anchor
    return tuple(rows)


def _positive_points() -> tuple[tuple[float, float], ...]:
    prefix = _source_prefix()
    anchor = prefix[-1]
    return (*prefix, (anchor[0], 0.0), (anchor[0] + OUTSIDE_X_OFFSET_M, OUTSIDE_DEPTH_M))


def _control_points() -> tuple[tuple[float, float], ...]:
    prefix = _source_prefix()
    anchor = prefix[-1]
    positive_tail_distance = (
        math.dist(anchor, (anchor[0], 0.0))
        + math.dist((anchor[0], 0.0), (anchor[0] + OUTSIDE_X_OFFSET_M, OUTSIDE_DEPTH_M))
    )
    retreat_dx = 1.45
    retreat_dy = math.sqrt(max(0.0, positive_tail_distance**2 - retreat_dx**2))
    return (*prefix, (anchor[0] + retreat_dx, anchor[1] + retreat_dy))


def _timed_route(points: Sequence[tuple[float, float]]) -> tuple[tuple[float, float, float], ...]:
    travel_ms = sum(
        math.dist(left, right) / TARGET_SPEED_M_S * 1000.0
        for left, right in zip(points, points[1:])
    )
    duration_ms = SOURCE_PRE_ROLL_MS + travel_ms + TAIL_WAIT_MS
    rows: list[tuple[float, float, float]] = [
        (0.0, *points[0]),
        (SOURCE_PRE_ROLL_MS / duration_ms, *points[0]),
    ]
    elapsed_ms = SOURCE_PRE_ROLL_MS
    for left, right in zip(points, points[1:]):
        elapsed_ms += math.dist(left, right) / TARGET_SPEED_M_S * 1000.0
        rows.append((elapsed_ms / duration_ms, *right))
    rows.append((1.0, *points[-1]))
    return tuple(rows)


def _target_actor(*, control: bool) -> tuple[Actor, float]:
    points = _control_points() if control else _positive_points()
    route = _timed_route(points)
    travel_ms = sum(
        math.dist(left, right) / TARGET_SPEED_M_S * 1000.0
        for left, right in zip(points, points[1:])
    )
    duration_ms = SOURCE_PRE_ROLL_MS + travel_ms + TAIL_WAIT_MS
    actor = Actor(
        actor_id="primary-edge",
        scenario="goal_walk",
        x=float(points[0][0]),
        height=TARGET_HEIGHT_M,
        start_ms=0.0,
        end_ms=duration_ms,
        floor_trajectory=route,
    )
    prefix_distance = sum(math.dist(left, right) for left, right in zip(_source_prefix(), _source_prefix()[1:]))
    branch_ms = SOURCE_PRE_ROLL_MS + prefix_distance / TARGET_SPEED_M_S * 1000.0
    return actor, branch_ms


def _crossing_time(actor: Actor) -> float:
    world = CrowdedWorld("crossing-probe", "technical", 1, "probe", (actor,), Scene())
    rows = [row for row in truth_for_crowded_world(world) if row.direction == "exit"]
    if len(rows) != 1:
        raise RuntimeError(f"expected one exit for {actor.actor_id}, got {rows}")
    return float(rows[0].timestamp_ms)


def _companion(target_crossing_ms: float) -> Actor:
    probe = Actor("companion", "exit", COMPANION_X_M, COMPANION_HEIGHT_M, 0.0, COMPANION_DURATION_MS)
    offset_ms = _crossing_time(probe)
    start_ms = float(target_crossing_ms) + COMPANION_GAP_MS - offset_ms
    if start_ms < 0.0:
        raise RuntimeError("close companion starts before capture")
    return Actor(
        actor_id="companion",
        scenario="exit",
        x=COMPANION_X_M,
        height=COMPANION_HEIGHT_M,
        start_ms=start_ms,
        end_ms=start_ms + COMPANION_DURATION_MS,
    )


def _path_is_clear(actor: Actor, *, radius_m: float) -> bool:
    scene = Scene()
    previous: tuple[float, float] | None = None
    timestamp_ms = float(actor.start_ms)
    while timestamp_ms <= float(actor.end_ms) + 1e-9:
        state = actor_state(actor, timestamp_ms)
        if state is not None:
            point = (float(state[0][0]), float(state[0][1]))
            if previous is not None and not _wall_clear(previous, point, radius_m, scene):
                return False
            previous = point
        timestamp_ms += PHYSICAL_STEP_MS
    return True


def _minimum_actor_distance(left: Actor, right: Actor, *, end_ms: float) -> float:
    minimum = math.inf
    timestamp_ms = 0.0
    while timestamp_ms <= end_ms + 1e-9:
        left_state = actor_state(left, timestamp_ms)
        right_state = actor_state(right, timestamp_ms)
        if left_state is not None and right_state is not None:
            minimum = min(minimum, math.dist(left_state[0][:2], right_state[0][:2]))
        timestamp_ms += PHYSICAL_STEP_MS
    return float(minimum)


def _camera(role: str, *, width: int, height: int) -> Camera:
    payload = ro.active_camera_payload()[role]
    return Camera(
        slot_id=str(payload["slot_id"]),
        role=role,  # type: ignore[arg-type]
        origin=tuple(float(value) for value in payload["origin"]),
        forward=tuple(float(value) for value in payload["forward"]),
        hfov_deg=float(payload["hfov_deg"]),
        hfov_source=str(payload["hfov_source"]),
        width=int(width),
        height=int(height),
    )


def _safe_heading(heading: Sequence[float]) -> tuple[float, float]:
    if math.hypot(float(heading[0]), float(heading[1])) <= 1e-9:
        return (1.0, 0.0)
    return (float(heading[0]), float(heading[1]))


def _background_selection(
    *,
    search_start: int,
    positive_target: Actor,
    control_target: Actor,
    companion: Actor,
    end_ms: float,
) -> BackgroundSelection:
    camera = _camera("inside", width=SCIENTIFIC_SIZE[0], height=SCIENTIFIC_SIZE[1])
    scene = Scene()
    for seed in range(int(search_start), int(search_start) + BACKGROUND_SEARCH_COUNT):
        try:
            world = _dense_goal_world(
                0,
                pattern="dense_no_crossing",
                seed=seed,
                split="rendered-crowded-close-edge-physical-search",
            )
        except ValueError:
            continue
        if truth_for_crowded_world(world):
            raise RuntimeError("dense_no_crossing produced crossing truth")
        candidates: list[tuple[float, Actor]] = []
        moving_population = 0
        for actor in world.actors:
            if bool(actor.seated):
                continue
            moving_population += 1
            minimum = math.inf
            visible = False
            timestamp_ms = 0.0
            while timestamp_ms <= end_ms + 1e-9:
                state = actor_state(actor, timestamp_ms)
                if state is not None:
                    for subject in (positive_target, control_target, companion):
                        subject_state = actor_state(subject, timestamp_ms)
                        if subject_state is not None:
                            minimum = min(
                                minimum,
                                math.dist(state[0][:2], subject_state[0][:2]),
                            )
                    body = articulated_body_points(
                        state[0],
                        height=actor.height,
                        heading=_safe_heading(state[1]),
                        gait_phase=0.0,
                    )
                    visible = visible or project_body(camera, body, scene) is not None
                timestamp_ms += BACKGROUND_STEP_MS
            if visible and minimum >= BACKGROUND_CLEARANCE_M - 1e-9:
                candidates.append((float(minimum), actor))
        candidates.sort(key=lambda row: (row[0], str(row[1].actor_id)))
        if len(candidates) < BACKGROUND_COUNT:
            continue
        selected = candidates[:BACKGROUND_COUNT]
        if selected[0][0] > NEAR_BACKGROUND_MAX_M + 1e-9:
            continue
        return BackgroundSelection(
            seed=seed,
            actors=tuple(actor for _distance, actor in selected),
            selected_min_distances_m=tuple(float(distance) for distance, _actor in selected),
            population=len(world.actors),
            moving_population=moving_population,
            closest_m=float(selected[0][0]),
            near_count=sum(distance <= NEAR_BACKGROUND_MAX_M + 1e-9 for distance, _actor in selected),
        )
    raise RuntimeError(
        f"no physical-only background seed in [{search_start}, {search_start + BACKGROUND_SEARCH_COUNT}) "
        "met the frozen moving-crowd clearance contract"
    )


def _build_pair(*, background_search_start: int) -> MatchedPair:
    positive_target, branch_ms = _target_actor(control=False)
    control_target, control_branch_ms = _target_actor(control=True)
    if abs(branch_ms - control_branch_ms) > 1e-6:
        raise RuntimeError("matched target branch clocks diverged")
    target_crossing_ms = _crossing_time(positive_target)
    companion = _companion(target_crossing_ms)
    render_end_ms = max(
        float(positive_target.end_ms),
        float(control_target.end_ms),
        float(companion.end_ms),
    ) + RENDER_TAIL_MS
    target_companion_min = min(
        _minimum_actor_distance(positive_target, companion, end_ms=render_end_ms),
        _minimum_actor_distance(control_target, companion, end_ms=render_end_ms),
    )
    background = _background_selection(
        search_start=background_search_start,
        positive_target=positive_target,
        control_target=control_target,
        companion=companion,
        end_ms=render_end_ms,
    )
    actors_positive = (positive_target, companion, *background.actors)
    actors_control = (control_target, companion, *background.actors)
    positive = CrowdedWorld(
        f"rendered-crowded-close-edge-{background.seed}-positive",
        "rendered-crowded-close-edge",
        background.seed,
        "rendered_tangential_close_exit",
        actors_positive,
        Scene(),
    )
    control = CrowdedWorld(
        f"rendered-crowded-close-edge-{background.seed}-control",
        "rendered-crowded-close-edge",
        background.seed,
        "rendered_tangential_close_turnback",
        actors_control,
        Scene(),
    )
    return MatchedPair(
        positive=positive,
        control=control,
        target_actor_id="primary-edge",
        companion_actor_id="companion",
        target_crossing_ms=target_crossing_ms,
        branch_ms=branch_ms,
        render_end_ms=render_end_ms,
        target_companion_min_distance_m=target_companion_min,
        background=background,
    )


def _physical_summary(pair: MatchedPair) -> dict[str, Any]:
    positive_truth = tuple(truth_for_crowded_world(pair.positive))
    control_truth = tuple(truth_for_crowded_world(pair.control))
    companion_truth = next(row for row in positive_truth if row.actor_id == pair.companion_actor_id)
    gap_ms = float(companion_truth.timestamp_ms) - pair.target_crossing_ms
    positive_target = pair.positive.actors[0]
    control_target = pair.control.actors[0]
    companion = pair.positive.actors[1]
    checks = {
        "positive_truth_count": len(positive_truth) == GATE["positive_truth_count"],
        "control_truth_count": len(control_truth) == GATE["control_truth_count"],
        "companion_gap": abs(gap_ms - COMPANION_GAP_MS) <= GATE["companion_gap_max_abs_error_ms"],
        "positive_target_path_clear": _path_is_clear(positive_target, radius_m=_TANGENTIAL_BODY_CLEARANCE_M),
        "control_target_path_clear": _path_is_clear(control_target, radius_m=_TANGENTIAL_BODY_CLEARANCE_M),
        "companion_path_clear": _path_is_clear(companion, radius_m=_TANGENTIAL_BODY_CLEARANCE_M),
        "target_companion_clearance": pair.target_companion_min_distance_m >= GATE["target_companion_clearance_min_m"],
        "background_count": len(pair.background.actors) == GATE["background_count"],
        "background_clearance": min(pair.background.selected_min_distances_m) >= GATE["background_clearance_min_m"],
        "near_background": pair.background.near_count >= 1,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "target_crossing_ms": pair.target_crossing_ms,
        "branch_ms": pair.branch_ms,
        "companion_gap_ms": gap_ms,
        "target_companion_min_distance_m": pair.target_companion_min_distance_m,
        "background": {
            "seed": pair.background.seed,
            "population": pair.background.population,
            "moving_population": pair.background.moving_population,
            "selected_actor_ids": [actor.actor_id for actor in pair.background.actors],
            "selected_min_distances_m": list(pair.background.selected_min_distances_m),
            "closest_m": pair.background.closest_m,
            "near_count": pair.background.near_count,
        },
        "positive_truth": [
            {"actor_id": row.actor_id, "direction": row.direction, "timestamp_ms": float(row.timestamp_ms)}
            for row in positive_truth
        ],
        "control_truth": [
            {"actor_id": row.actor_id, "direction": row.direction, "timestamp_ms": float(row.timestamp_ms)}
            for row in control_truth
        ],
    }


def _bbox_iou(left: Sequence[float], right: Sequence[float]) -> float:
    lx1, ly1, lx2, ly2 = (float(value) for value in left)
    rx1, ry1, rx2, ry2 = (float(value) for value in right)
    ix = max(0.0, min(lx2, rx2) - max(lx1, rx1))
    iy = max(0.0, min(ly2, ry2) - max(ly1, ry1))
    intersection = ix * iy
    left_area = max(0.0, lx2 - lx1) * max(0.0, ly2 - ly1)
    right_area = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
    union = left_area + right_area - intersection
    return intersection / union if union > 1e-9 else 0.0


def _spec_actor(spec: Mapping[str, Any], actor_id: str) -> Mapping[str, Any]:
    rows = [row for row in spec["actors"] if str(row["actor_id"]) == actor_id]
    if len(rows) != 1:
        raise RuntimeError(f"render spec actor lookup failed for {actor_id!r}")
    return rows[0]


def _projected_bbox(
    spec: Mapping[str, Any],
    *,
    actor_id: str,
    frame_index: int,
    role: str,
) -> tuple[float, float, float, float] | None:
    actor = _spec_actor(spec, actor_id)
    samples = actor["trajectory"]["samples"]
    if not 0 <= frame_index < len(samples):
        return None
    sample = samples[frame_index]
    if not bool(sample.get("actor_present", True)):
        return None
    body = articulated_body_points(
        sample["position_m"],
        height=float(actor["actor_height_m"]),
        heading=sample["heading_xy"],
        gait_phase=0.0,
    )
    projected = project_body(
        _camera(role, width=int(spec["width"]), height=int(spec["height"])),
        body,
        Scene(),
    )
    return None if projected is None else projected.bbox


def _target_match(
    spec: Mapping[str, Any],
    *,
    actor_id: str,
    role: str,
    frame_index: int,
    bbox: Sequence[float],
) -> tuple[float, float]:
    target = _projected_bbox(spec, actor_id=actor_id, frame_index=frame_index, role=role)
    if target is None:
        return 0.0, 0.0
    target_iou = _bbox_iou(bbox, target)
    runner = 0.0
    for actor in spec["actors"]:
        other_id = str(actor["actor_id"])
        if other_id == actor_id:
            continue
        other = _projected_bbox(spec, actor_id=other_id, frame_index=frame_index, role=role)
        if other is not None:
            runner = max(runner, _bbox_iou(bbox, other))
    return target_iou, runner


def _clean_target_rows(
    tape: Any,
    spec: Mapping[str, Any],
    *,
    actor_id: str,
    role: str,
) -> list[dict[str, Any]]:
    by_frame: dict[int, list[dict[str, Any]]] = {}
    for row in tape.observations:
        if str(row["camera_role"]) != role:
            continue
        frame_index = int(row["frame_index"])
        target_iou, runner_iou = _target_match(
            spec,
            actor_id=actor_id,
            role=role,
            frame_index=frame_index,
            bbox=row["bbox"],
        )
        if target_iou < TARGET_TRACK_IOU_MIN or target_iou - runner_iou < TARGET_TRACK_MARGIN_MIN:
            continue
        x1, y1, x2, y2 = (float(value) for value in row["bbox"])
        width = float(row["frame_size"][0])
        height = float(row["frame_size"][1])
        by_frame.setdefault(frame_index, []).append(
            {
                "frame_index": frame_index,
                "timestamp_ms": float(row["timestamp_ms"]),
                "track_id": int(row["local_track_id"]),
                "target_iou": target_iou,
                "runner_iou": runner_iou,
                "width_fraction": max(0.0, x2 - x1) / width,
                "height_fraction": max(0.0, y2 - y1) / height,
                "left_clipped": x1 <= 1.0,
                "bbox": [x1, y1, x2, y2],
            }
        )
    output = []
    for frame_index in sorted(by_frame):
        output.append(
            max(
                by_frame[frame_index],
                key=lambda row: (float(row["target_iou"]), -float(row["runner_iou"])),
            )
        )
    return output


def _nearest(rows: Sequence[Mapping[str, Any]], target_ms: float) -> Mapping[str, Any] | None:
    if not rows:
        return None
    row = min(rows, key=lambda value: abs(float(value["timestamp_ms"]) - target_ms))
    if abs(float(row["timestamp_ms"]) - target_ms) > PROFILE_TOLERANCE_MS:
        return None
    return row


def _source_profile(tape: Any, spec: Mapping[str, Any], *, actor_id: str, reference_ms: float) -> dict[str, Any]:
    rows = _clean_target_rows(tape, spec, actor_id=actor_id, role="inside")
    baseline = _nearest(rows, reference_ms + BASELINE_OFFSET_MS)
    mid = _nearest(rows, reference_ms + MID_OFFSET_MS)
    final = max(
        (row for row in rows if float(row["timestamp_ms"]) <= reference_ms + 1e-9),
        key=lambda row: float(row["timestamp_ms"]),
        default=None,
    )
    window = [
        row
        for row in rows
        if reference_ms + BASELINE_OFFSET_MS - PROFILE_TOLERANCE_MS
        <= float(row["timestamp_ms"])
        <= reference_ms + 1e-9
    ]
    return {
        "clean_rows": len(rows),
        "track_ids": sorted({int(row["track_id"]) for row in window}),
        "baseline": baseline,
        "minus500": mid,
        "final": final,
    }


def _raw_destination_support(
    perception: Mapping[str, Any],
    spec: Mapping[str, Any],
    *,
    actor_id: str,
    reference_ms: float,
) -> dict[str, Any]:
    matches = []
    for frame in perception["roles"]["outside"].get("raw_detector_timeline") or ():
        timestamp_ms = float(frame["timestamp_ms"])
        if not 0.0 <= timestamp_ms - reference_ms <= 1500.0:
            continue
        frame_index = int(frame["frame_index"])
        for candidate in frame.get("candidates") or ():
            target_iou, runner_iou = _target_match(
                spec,
                actor_id=actor_id,
                role="outside",
                frame_index=frame_index,
                bbox=candidate["bbox_px"],
            )
            if target_iou < TARGET_RAW_IOU_MIN or target_iou - runner_iou < TARGET_RAW_MARGIN_MIN:
                continue
            matches.append(
                {
                    "frame_index": frame_index,
                    "timestamp_ms": timestamp_ms,
                    "target_iou": target_iou,
                    "runner_iou": runner_iou,
                    "confidence": float(candidate["confidence"]),
                }
            )
    return {
        "supported": bool(matches),
        "count": len(matches),
        "first": None if not matches else matches[0],
        "max_target_iou": max((float(row["target_iou"]) for row in matches), default=None),
    }


def _crowd_track_peak(tape: Any, *, reference_ms: float) -> int:
    frames: dict[int, set[int]] = {}
    for row in tape.observations:
        if str(row["camera_role"]) != "inside":
            continue
        timestamp_ms = float(row["timestamp_ms"])
        if not reference_ms + BASELINE_OFFSET_MS <= timestamp_ms <= reference_ms + 300.0:
            continue
        frames.setdefault(int(row["frame_index"]), set()).add(int(row["local_track_id"]))
    return max((len(track_ids) for track_ids in frames.values()), default=0)


def _prefix_pixel_hash(output: Path, manifest: Mapping[str, Any], *, branch_ms: float) -> tuple[str, int]:
    fps = float(manifest["fps"])
    last_frame = int(math.floor(branch_ms * fps / 1000.0 + 1e-9))
    rows = sorted(
        (
            row
            for row in manifest["images"]
            if int(row["source_frame"]) <= last_frame
        ),
        key=lambda row: (int(row["source_frame"]), str(row["role"])),
    )
    digest = hashlib.sha256()
    for row in rows:
        image = cv2.imread(str(output / str(row["path"])), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError("could not decode matched-prefix render frame")
        digest.update(f"{int(row['source_frame'])}:{row['role']}:{image.shape}\n".encode("utf-8"))
        digest.update(image.tobytes(order="C"))
    return digest.hexdigest(), len(rows)


def _render_branch(
    pair: MatchedPair,
    *,
    branch: str,
    width: int,
    height: int,
    phase_seed: int,
    output: Path,
    production: Any,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=False)
    world = pair.positive if branch == "positive" else pair.control
    full = ro.build_owned_world_render_spec(
        output_dir=output,
        actors=world.actors,
        fps=FPS,
        width=width,
        height=height,
        clip=CLIP,
        animation_phase_seed=phase_seed,
        animation_glb=ASSET,
        post_world_tail_ms=0.0,
    )
    spec = ro.slice_owned_world_render_spec(
        full,
        output_dir=output,
        world_start_ms=0.0,
        world_end_ms=pair.render_end_ms,
        width=width,
        height=height,
    )
    blender = ro.discover_blender(None)
    spec["renderer"] = {
        "blender_version": ro._blender_version(blender),
        "worker_sha256": sha256_file(ro.BLENDER_WORKER),
    }
    spec["diagnostic"] = {
        "kind": "rendered_crowded_close_edge_fidelity",
        "branch": branch,
        "background_seed": pair.background.seed,
        "phase_seed": phase_seed,
        "target_crossing_ms": pair.target_crossing_ms,
        "branch_ms": pair.branch_ms,
    }
    spec_path = output / "render-spec.json"
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    render_metrics = ro._run_blender(blender, spec_path)
    manifest = json.loads((output / "render-manifest.json").read_text(encoding="utf-8"))
    tape, perception = ro._production_tape(output_dir=output, manifest=manifest, production=production)
    tape_path = output / "runtime-tape.json"
    ro._write_tape(tape_path, tape)
    perception_path = output / "perception-detail.json"
    perception_path.write_text(
        json.dumps(perception, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    profile = _source_profile(tape, spec, actor_id=pair.target_actor_id, reference_ms=pair.target_crossing_ms)
    raw_destination = _raw_destination_support(
        perception,
        spec,
        actor_id=pair.target_actor_id,
        reference_ms=pair.target_crossing_ms,
    )
    prefix_hash, prefix_images = _prefix_pixel_hash(output, manifest, branch_ms=pair.branch_ms)
    return {
        "branch": branch,
        "resolution": [width, height],
        "source_frames": int(manifest["source_frames"]),
        "render_wall_seconds": float(render_metrics["wall_seconds"]),
        "frame_set_sha256": ro.rendered_frame_set_sha256(output, manifest),
        "spec_sha256": sha256_file(spec_path),
        "manifest_sha256": sha256_file(output / "render-manifest.json"),
        "runtime_tape_sha256": sha256_file(tape_path),
        "perception_detail_sha256": sha256_file(perception_path),
        "observations": len(tape.observations),
        "profile": profile,
        "raw_destination": raw_destination,
        "crowd_track_peak": _crowd_track_peak(tape, reference_ms=pair.target_crossing_ms),
        "prefix_pixel_sha256": prefix_hash,
        "prefix_images": prefix_images,
    }


def _bindings() -> dict[str, str]:
    return {
        "helper_sha256": sha256_file(Path(__file__)),
        "render_owner_sha256": sha256_file(ROOT / "pipeline/passage/training/rendered_observation.py"),
        "worlds_sha256": sha256_file(ROOT / "pipeline/passage/training/worlds.py"),
        "crowded_worlds_sha256": sha256_file(ROOT / "pipeline/passage/training/crowded_worlds.py"),
        "crowd_motion_sha256": sha256_file(ROOT / "pipeline/passage/training/crowd_motion.py"),
        "blender_worker_sha256": sha256_file(ro.BLENDER_WORKER),
        "asset_sha256": sha256_file(ASSET),
        "prior_rgb_sha256": sha256_file(PRIOR_RGB),
        "prior_tracker_diagnosis_sha256": sha256_file(PRIOR_TRACKER_DIAG),
        "prior_close_control_sha256": sha256_file(PRIOR_CLOSE_CONTROL),
    }


def _technical_smoke() -> dict[str, Any]:
    _assert_prior_rgb_route()
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    pair = _build_pair(background_search_start=TECHNICAL_BACKGROUND_START)
    physical = _physical_summary(pair)
    if not physical["pass"]:
        raise RuntimeError(f"technical pair failed physical gate: {physical}")
    production = load_production_config()
    sources = source_bindings()
    rows = {}
    with exclusive_heavy_job(ROOT, action="rendered-crowded-close-edge-fidelity-smoke"):
        for branch in ("positive", "control"):
            output = OUTPUT_ROOT / f"rendered-crowded-close-edge-fidelity-v3-smoke-{branch}"
            rows[branch] = _render_branch(
                pair,
                branch=branch,
                width=TECHNICAL_SIZE[0],
                height=TECHNICAL_SIZE[1],
                phase_seed=TECHNICAL_PHASE_SEED,
                output=output,
                production=production,
            )
    require_stable_source_binding(sources)
    prefix_exact = rows["positive"]["prefix_pixel_sha256"] == rows["control"]["prefix_pixel_sha256"]
    payload = {
        "schema_version": 1,
        "kind": "passage_rendered_crowded_close_edge_fidelity_smoke",
        "date": "2026-11-04",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "technical_phase_seed": TECHNICAL_PHASE_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "background": physical["background"],
        "physical": physical,
        "positive": rows["positive"],
        "control": rows["control"],
        "prefix_pixels_exact": prefix_exact,
        "pass": physical["pass"] and prefix_exact and rows["positive"]["observations"] > 0 and rows["control"]["observations"] > 0,
        "bindings": _bindings(),
        "policy": "Low-resolution technical render validates only matched multi-actor plumbing, scorer projection and pixel-prefix parity. It does not test the edge mechanism or select any scientific setting.",
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _freeze_payload() -> dict[str, Any]:
    prior_rgb = _assert_prior_rgb_route()
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if not smoke.get("pass") or smoke.get("bindings") != _bindings():
        raise RuntimeError("technical smoke does not bind the current RGB helper")
    prior_tracker = json.loads(PRIOR_TRACKER_DIAG.read_text(encoding="utf-8"))
    prior_control = json.loads(PRIOR_CLOSE_CONTROL.read_text(encoding="utf-8"))
    prior_checks = prior_rgb.get("perception", {}).get("checks", {})
    if not (
        prior_checks.get("source_narrows_by_minus500")
        and prior_checks.get("source_narrows_further_by_final_observation")
        and prior_tracker.get("decision") == "diagnosis_only_no_tracker_tuning"
        and prior_control.get("decision") == "reject_procedural_composition_before_training"
    ):
        raise RuntimeError("rendered crowded-edge antecedent changed")
    return {
        "schema_version": 1,
        "kind": "passage_rendered_crowded_close_edge_fidelity_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_full_resolution_scientific_render",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": "Does the previously observed full-resolution RGB source-edge narrowing mechanism survive one body-clear close exit plus four independently simulated moving non-crossing people, while an exact shared-prefix turnback control remains observationally identical before divergence?",
        "scientific_phase_seed": SCIENTIFIC_PHASE_SEED,
        "scientific_background_search": {
            "start": SCIENTIFIC_BACKGROUND_START,
            "count": BACKGROUND_SEARCH_COUNT,
            "selection": "first physical-only seed with four moving inside-visible walkers at >=0.72 m from both target branches and companion, including one within 1.50 m",
        },
        "protocol": {
            "fps": FPS,
            "resolution": list(SCIENTIFIC_SIZE),
            "clip": CLIP,
            "target_route": {
                "points": [list(row) for row in prior_rgb["route"]["points"]],
                "anchor_fraction": ANCHOR_FRACTION,
                "start_radius_ratio": START_RADIUS_RATIO,
                "arc_span_deg": ARC_SPAN_DEG,
                "arc_steps": ARC_STEPS,
                "source_pre_roll_ms": SOURCE_PRE_ROLL_MS,
                "tail_wait_ms": TAIL_WAIT_MS,
                "outside_x_offset_m": OUTSIDE_X_OFFSET_M,
                "outside_depth_m": OUTSIDE_DEPTH_M,
            },
            "companion": {
                "x_m": COMPANION_X_M,
                "gap_ms": COMPANION_GAP_MS,
                "duration_ms": COMPANION_DURATION_MS,
                "clearance_min_m": TARGET_COMPANION_CLEARANCE_M,
            },
            "background_count": BACKGROUND_COUNT,
            "background_clearance_m": BACKGROUND_CLEARANCE_M,
            "near_background_max_m": NEAR_BACKGROUND_MAX_M,
            "target_track_iou_min": TARGET_TRACK_IOU_MIN,
            "target_track_margin_min": TARGET_TRACK_MARGIN_MIN,
            "target_raw_iou_min": TARGET_RAW_IOU_MIN,
            "target_raw_margin_min": TARGET_RAW_MARGIN_MIN,
            "baseline_offset_ms": BASELINE_OFFSET_MS,
            "mid_offset_ms": MID_OFFSET_MS,
            "profile_tolerance_ms": PROFILE_TOLERANCE_MS,
        },
        "gate": GATE,
        "technical_smoke": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
        "antecedents": {
            "single_actor_rgb": str(PRIOR_RGB.relative_to(ROOT)).replace("\\", "/"),
            "single_actor_tracker_diagnosis": str(PRIOR_TRACKER_DIAG.relative_to(ROOT)).replace("\\", "/"),
            "procedural_close_control_rejection": str(PRIOR_CLOSE_CONTROL.relative_to(ROOT)).replace("\\", "/"),
        },
        "bindings": _bindings(),
        "owner_sources": source_bindings(),
        "identity_policy": "Synthetic actor identity is scorer-only after rendered production perception. No actor, tracker or recognition identity is supplied to detector, TrackTrack, pose, or any Passage input.",
        "if_passes": "Authorizes one separately frozen independent 20 FPS full-resolution matched pair before any training-family or optimizer change.",
        "if_fails": "Close this exact RGB crowded-edge composition. Do not tune route geometry, companion gap, background selection, scorer thresholds, detector, tracker or Passage on the consumed render.",
    }


def _run() -> dict[str, Any]:
    _assert_prior_rgb_route()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if not FREEZE.is_file():
        raise FileNotFoundError(FREEZE)
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in (
        "scientific_phase_seed",
        "scientific_background_search",
        "protocol",
        "gate",
        "bindings",
        "owner_sources",
    ):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"rendered crowded-edge freeze mismatch: {key}")
    pair = _build_pair(background_search_start=SCIENTIFIC_BACKGROUND_START)
    physical = _physical_summary(pair)
    production = load_production_config()
    sources = source_bindings()
    rows = {}
    with exclusive_heavy_job(ROOT, action="rendered-crowded-close-edge-fidelity"):
        for branch in ("positive", "control"):
            output = OUTPUT_ROOT / f"rendered-crowded-close-edge-fidelity-v3-scientific-{pair.background.seed}-{branch}"
            rows[branch] = _render_branch(
                pair,
                branch=branch,
                width=SCIENTIFIC_SIZE[0],
                height=SCIENTIFIC_SIZE[1],
                phase_seed=SCIENTIFIC_PHASE_SEED,
                output=output,
                production=production,
            )
    require_stable_source_binding(sources)
    positive = rows["positive"]
    control = rows["control"]
    pos_profile = positive["profile"]
    ctl_profile = control["profile"]
    pos_baseline = pos_profile["baseline"]
    pos_mid = pos_profile["minus500"]
    pos_final = pos_profile["final"]
    ctl_baseline = ctl_profile["baseline"]
    ctl_mid = ctl_profile["minus500"]
    checks = dict(physical["checks"])
    checks.update(
        {
            "prebranch_pixels_exact": positive["prefix_pixel_sha256"] == control["prefix_pixel_sha256"],
            "positive_source_baseline": pos_baseline is not None,
            "positive_source_minus500": pos_mid is not None,
            "positive_source_single_track": len(pos_profile["track_ids"]) == 1,
            "positive_source_narrows_by_minus500": (
                pos_baseline is not None
                and pos_mid is not None
                and float(pos_mid["width_fraction"]) < float(pos_baseline["width_fraction"])
            ),
            "positive_source_narrows_further_by_final": (
                pos_mid is not None
                and pos_final is not None
                and float(pos_final["width_fraction"]) < float(pos_mid["width_fraction"])
            ),
            "positive_raw_destination_support": bool(positive["raw_destination"]["supported"]),
            "control_source_baseline": ctl_baseline is not None,
            "control_source_minus500": ctl_mid is not None,
            "control_prebranch_widths_exact": (
                pos_baseline is not None
                and pos_mid is not None
                and ctl_baseline is not None
                and ctl_mid is not None
                and abs(float(pos_baseline["width_fraction"]) - float(ctl_baseline["width_fraction"])) <= 1e-12
                and abs(float(pos_mid["width_fraction"]) - float(ctl_mid["width_fraction"])) <= 1e-12
            ),
            "positive_crowd_track_peak": int(positive["crowd_track_peak"]) >= CROWD_TRACK_PEAK_MIN,
            "control_crowd_track_peak": int(control["crowd_track_peak"]) >= CROWD_TRACK_PEAK_MIN,
        }
    )
    gate = {"pass": all(checks.values()), "checks": checks}
    result = {
        "schema_version": 1,
        "kind": "passage_rendered_crowded_close_edge_fidelity",
        "date": "2026-11-04",
        "decision": "rendered_crowded_edge_mechanism_pass" if gate["pass"] else "rendered_crowded_edge_mechanism_fail",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "scientific_phase_seed": SCIENTIFIC_PHASE_SEED,
        "background_seed": pair.background.seed,
        "seed_disposition": "full_resolution_render_consumed_do_not_reuse",
        "physical": physical,
        "positive": positive,
        "control": control,
        "gate": gate,
        "bindings": _bindings(),
        "policy": "Full-resolution synthetic RGB observation diagnostic only. Passage is not scored. Synthetic actor labels are attached only after production detector/TrackTrack/pose output exists.",
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--technical-smoke", action="store_true")
    parser.add_argument("--freeze-payload", action="store_true")
    args = parser.parse_args(argv)
    lower_current_process_priority()
    if args.technical_smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True))
        return
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True))
        return
    result = _run()
    print(
        json.dumps(
            {"decision": result["decision"], "gate": result["gate"], "result": str(RESULT)},
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
