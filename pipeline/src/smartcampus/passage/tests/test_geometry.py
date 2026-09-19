from __future__ import annotations

import math

from smartcampus.passage.training.worlds import (
    Camera,
    Scene,
    generate_inside_edge_entry_worlds,
    generate_worlds,
    installed_research_cameras,
)
from smartcampus.passage.training.geometry import (
    CAMERA_GEOMETRY_PROFILE,
    DETECTOR_BOX_PROJECTION_PROFILE,
    INSIDE_EFFECTIVE_HFOV_DEG,
    INSIDE_EFFECTIVE_PITCH_DEG,
    INSIDE_EFFECTIVE_YAW_DEG,
    SURFACE_INTERIOR_SUBDIVISIONS,
    OUTSIDE_EFFECTIVE_PITCH_DEG,
    OUTSIDE_EFFECTIVE_YAW_DEG,
    project_visible_body,
    recording_constrained_cameras,
)
from smartcampus.passage.training.motion import articulated_actor_frame, style_for_actor


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    fraction = position - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def _crossing_geometry(role: str) -> dict[str, float]:
    camera = recording_constrained_cameras()[role]
    scene = Scene()
    heights: list[float] = []
    widths: list[float] = []
    centers_x: list[float] = []
    centers_y: list[float] = []
    for world in generate_worlds(50, split="stage-a-geometry", base_seed=20260918):
        actor = world.actor
        if actor.scenario not in {"entry", "exit"}:
            continue
        style = style_for_actor(world_seed=world.seed, actor_id=actor.actor_id)
        for step in range(0, 61, 3):
            timestamp_ms = actor.start_ms + (actor.end_ms - actor.start_ms) * step / 60.0
            frame = articulated_actor_frame(actor, timestamp_ms=timestamp_ms, style=style)
            assert frame is not None
            projected = project_visible_body(camera, frame.surface_points, scene)
            if projected is None:
                continue
            x1, y1, x2, y2 = projected.bbox
            heights.append((y2 - y1) / camera.height)
            widths.append((x2 - x1) / camera.width)
            centers_x.append(((x1 + x2) * 0.5) / camera.width)
            centers_y.append(((y1 + y2) * 0.5) / camera.height)
    assert heights
    return {
        "count": float(len(heights)),
        "height_p05": _quantile(heights, 0.05),
        "height_p50": _quantile(heights, 0.50),
        "height_p95": _quantile(heights, 0.95),
        "width_p05": _quantile(widths, 0.05),
        "width_p50": _quantile(widths, 0.50),
        "center_x_p05": _quantile(centers_x, 0.05),
        "center_x_p50": _quantile(centers_x, 0.50),
        "center_x_p95": _quantile(centers_x, 0.95),
        "center_x_p99": _quantile(centers_x, 0.99),
        "center_x_min": min(centers_x),
        "center_x_max": max(centers_x),
        "width_min": min(widths),
        "center_y_p50": _quantile(centers_y, 0.50),
        "center_y_p95": _quantile(centers_y, 0.95),
    }


def _inside_edge_entry_geometry() -> dict[str, float]:
    camera = recording_constrained_cameras()["inside"]
    scene = Scene()
    centers_x: list[float] = []
    widths: list[float] = []
    centers_y: list[float] = []
    heights: list[float] = []
    for world in generate_inside_edge_entry_worlds(
        20,
        split="stage-a-edge-entry-geometry",
        base_seed=20260918,
    ):
        actor = world.actor
        style = style_for_actor(world_seed=world.seed, actor_id=actor.actor_id)
        for step in range(30, 61, 2):
            timestamp_ms = actor.start_ms + (actor.end_ms - actor.start_ms) * step / 60.0
            frame = articulated_actor_frame(actor, timestamp_ms=timestamp_ms, style=style)
            assert frame is not None
            projected = project_visible_body(camera, frame.surface_points, scene)
            if projected is None:
                continue
            x1, y1, x2, y2 = projected.bbox
            centers_x.append(((x1 + x2) * 0.5) / camera.width)
            widths.append((x2 - x1) / camera.width)
            centers_y.append(((y1 + y2) * 0.5) / camera.height)
            heights.append((y2 - y1) / camera.height)
    assert centers_x
    return {
        "center_x_min": min(centers_x),
        "center_x_max": max(centers_x),
        "width_min": min(widths),
        "center_y_p50": _quantile(centers_y, 0.50),
        "height_p50": _quantile(heights, 0.50),
    }


def test_recording_constrained_camera_profile_is_fixed_and_explicit() -> None:
    historical = installed_research_cameras()
    first = recording_constrained_cameras()
    second = recording_constrained_cameras()

    assert CAMERA_GEOMETRY_PROFILE == "recording_constrained_v2"
    assert DETECTOR_BOX_PROJECTION_PROFILE == "dense_visible_surface_v2"
    assert SURFACE_INTERIOR_SUBDIVISIONS == 2
    assert first == second
    assert first["inside"].origin == historical["inside"].origin
    assert first["inside"].forward != historical["inside"].forward
    assert first["inside"].hfov_deg == INSIDE_EFFECTIVE_HFOV_DEG == 120.0
    assert INSIDE_EFFECTIVE_YAW_DEG == 0.0
    assert INSIDE_EFFECTIVE_PITCH_DEG == 10.0
    assert "not optical calibration" in first["inside"].hfov_source
    assert first["outside"].origin == historical["outside"].origin
    assert first["outside"].hfov_deg == historical["outside"].hfov_deg == 88.0
    assert first["outside"].forward != historical["outside"].forward
    assert OUTSIDE_EFFECTIVE_YAW_DEG == -90.0
    assert OUTSIDE_EFFECTIVE_PITCH_DEG == 5.0
    assert "not optical calibration" in first["outside"].hfov_source


def test_visible_body_projection_does_not_hard_clamp_off_frame_limbs() -> None:
    camera = Camera(
        slot_id="T",
        role="outside",
        origin=(0.0, 0.0, 1.0),
        forward=(0.0, 1.0, 0.0),
        hfov_deg=90.0,
        hfov_source="unit",
        width=200,
        height=100,
    )
    points = (
        (-0.5, 2.0, 1.2),
        (0.5, 2.0, 1.2),
        (-0.5, 2.0, 0.2),
        (0.5, 2.0, 0.2),
        (0.0, 2.0, -1.0),  # below the image and deliberately excluded from the box
    )

    projected = project_visible_body(camera, points, Scene())

    assert projected is not None
    x1, y1, x2, y2 = projected.bbox
    assert 0.0 < x1 < x2 < camera.width
    assert 0.0 < y1 < y2 < camera.height
    assert projected.clipped_height_fraction < 1.0
    assert projected.in_frame_points > 4
    assert projected.visible_fraction == 0.8



def test_dense_visible_surface_reduces_sparse_edge_quantization() -> None:
    camera = Camera(
        slot_id="T",
        role="outside",
        origin=(0.0, 0.0, 1.0),
        forward=(0.0, 1.0, 0.0),
        hfov_deg=90.0,
        hfov_source="unit",
        width=200,
        height=100,
    )
    base = (
        (-0.5, 2.0, 1.2),
        (0.5, 2.0, 1.2),
        (-0.5, 2.0, 0.2),
        (0.5, 2.0, 0.2),
        (0.0, 2.0, 1.6),
        (0.0, 2.0, 0.1),
    )

    before = project_visible_body(
        camera,
        tuple((x + 1.8, y, z) for x, y, z in base),
        Scene(),
    )
    after = project_visible_body(
        camera,
        tuple((x + 2.0, y, z) for x, y, z in base),
        Scene(),
    )

    assert before is not None and after is not None
    before_width = before.bbox[2] - before.bbox[0]
    after_width = after.bbox[2] - after.bbox[0]
    before_height = before.bbox[3] - before.bbox[1]
    after_height = after.bbox[3] - after.bbox[1]
    assert before_width / after_width < 2.1
    assert before_height / after_height < 1.6
    assert after.bbox[2] < camera.width


def test_recording_constrained_crossing_geometry_matches_broad_development_envelope() -> None:
    outside = _crossing_geometry("outside")
    inside = _crossing_geometry("inside")

    # These are intentionally broad Stage-A guards, not a fit to the six Sep-17
    # development sessions. Camera B should traverse the frame at installed-like
    # vertical placement and person scale. The fixed Camera A projection should
    # stay broad; the separately guarded edge-entry family owns the extreme tails.
    assert outside["count"] >= 100
    assert 0.30 <= outside["height_p50"] <= 0.60
    assert outside["height_p95"] <= 0.75
    assert outside["center_x_p05"] < 0.15
    assert outside["center_x_p95"] > 0.85
    assert 0.68 <= outside["center_y_p50"] <= 0.84

    assert inside["count"] >= 100
    assert 0.20 <= inside["height_p50"] <= 0.60
    assert inside["width_p05"] < 0.10
    assert inside["center_x_p05"] < 0.15
    assert inside["center_x_p95"] > 0.50
    assert inside["center_x_p99"] > 0.52
    assert inside["center_x_min"] < 0.08
    assert inside["center_x_max"] > 0.53
    assert inside["width_min"] < 0.08
    assert 0.60 <= inside["center_y_p50"] <= 0.85
    assert inside["center_y_p95"] > 0.75


def test_camera_a_edge_entry_family_covers_broad_installed_birth_envelope() -> None:
    edge = _inside_edge_entry_geometry()

    # Session 4 established that valid Camera A births can arrive strongly
    # clipped near one image edge or continue laterally toward the other side.
    # These are intentionally broad guards, not the reviewed clip coordinates.
    assert edge["center_x_min"] < 0.05
    assert edge["center_x_max"] > 0.60
    assert edge["width_min"] < 0.07
    assert 0.55 <= edge["center_y_p50"] <= 0.90
    assert 0.15 <= edge["height_p50"] <= 0.65
