from __future__ import annotations

import math
import pytest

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
    _dense_detector_surface,
    point_visible_to_camera,
    project_visible_body,
    recording_constrained_cameras,
)
from smartcampus.passage.training.motion import articulated_actor_frame, style_for_actor
from smartcampus.passage.training.synthetic import camera_domain_variants
from smartcampus.passage.training.physical_worlds import Furniture
from dataclasses import replace


def test_furniture_hides_lower_body_but_not_face_or_other_camera():
    camera = Camera("A", "inside", (0, 0, 1.6), (0, 1, 0), 100, "unit")
    scene = replace(Scene(), furniture=(Furniture(-.6, .6, 2.2, 2.8, .8),))
    assert not point_visible_to_camera(camera, (0, 3, .2), scene)
    assert point_visible_to_camera(camera, (0, 3, 1.7), scene)
    assert point_visible_to_camera(camera, (2, 3, .2), scene)
    reverse = replace(camera, origin=(0, 4, 1.6), forward=(0, -1, 0))
    assert point_visible_to_camera(reverse, (0, 3, .2), scene)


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


def test_nominal_mount_matches_reported_jamb_height_and_lens_directions() -> None:
    historical = installed_research_cameras()
    first = recording_constrained_cameras()
    second = recording_constrained_cameras()

    assert CAMERA_GEOMETRY_PROFILE == "installed_orientation_v3"
    assert DETECTOR_BOX_PROJECTION_PROFILE == "dense_visible_surface_v2"
    assert SURFACE_INTERIOR_SUBDIVISIONS == 2
    assert first == second
    scene = Scene()
    for role in ("inside", "outside"):
        assert first[role].origin[2] == 1.60
        # +x is left when walking out (-y), right when walking in (+y).
        assert first[role].origin[0] > scene.doorway_max_x
    assert first["inside"].origin[1] > scene.partition_y > first["outside"].origin[1]
    assert first["inside"].origin[1] - first["outside"].origin[1] == pytest.approx(
        historical["inside"].origin[1] - historical["outside"].origin[1]
    )
    assert first["inside"].forward != historical["inside"].forward
    assert first["inside"].hfov_deg == INSIDE_EFFECTIVE_HFOV_DEG == 120.0
    assert INSIDE_EFFECTIVE_YAW_DEG == 30.0
    assert math.degrees(math.atan2(-first["inside"].forward[0], first["inside"].forward[1])) == pytest.approx(30.0)
    assert INSIDE_EFFECTIVE_PITCH_DEG == 10.0
    assert "not optical calibration" in first["inside"].hfov_source
    assert first["outside"].hfov_deg == historical["outside"].hfov_deg == 88.0
    assert first["outside"].forward != historical["outside"].forward
    assert OUTSIDE_EFFECTIVE_YAW_DEG == -5.0
    assert math.degrees(math.atan2(-first["outside"].forward[0], -first["outside"].forward[1])) == pytest.approx(5.0)
    assert OUTSIDE_EFFECTIVE_PITCH_DEG == 5.0
    assert "not optical calibration" in first["outside"].hfov_source
    assert installed_research_cameras() == historical


def test_mount_variation_is_shared_bounded_and_reproducible() -> None:
    nominal = recording_constrained_cameras()
    draws = [camera_domain_variants(nominal, {}, world_seed=seed) for seed in range(20)]
    assert draws[0] == camera_domain_variants(nominal, {}, world_seed=0)
    assert len({draw["inside"].origin for draw in draws}) == 20
    for draw in draws:
        assert draw["inside"].origin[1] > 0 > draw["outside"].origin[1]
        assert draw["inside"].origin[2] == draw["outside"].origin[2]
        assert 1.52 <= draw["inside"].origin[2] <= 1.68
        shifts = [draw[role].origin[0] - nominal[role].origin[0] for role in nominal]
        assert shifts[0] == pytest.approx(shifts[1])
        assert abs(shifts[0]) <= 0.02
        for role, camera in draw.items():
            assert camera.origin[0] > Scene().doorway_max_x
            yaw = math.atan2(camera.forward[1], camera.forward[0])
            nominal_yaw = math.atan2(nominal[role].forward[1], nominal[role].forward[0])
            assert abs(math.degrees(yaw - nominal_yaw)) <= 5.0
            assert abs(camera.forward[2] - nominal[role].forward[2]) < 0.09
            assert abs(camera.hfov_deg - nominal[role].hfov_deg) <= (10 if role == "inside" else 4)
    # Explicit diagnostic/reconstruction fields override a draw, not add to it.
    controlled = camera_domain_variants(nominal, {
        "outside_yaw_offset_deg": 0, "outside_pitch_deg": 5, "outside_hfov_deg": 88,
    }, world_seed=12)
    assert controlled["outside"].forward == pytest.approx(nominal["outside"].forward)
    assert controlled["outside"].hfov_deg == 88


def test_batched_projection_matches_canonical_camera_project() -> None:
    scene = Scene()
    compared = 0
    for world in generate_worlds(10, split="projection-parity", base_seed=84):
        actor = world.actor
        style = style_for_actor(world_seed=world.seed, actor_id=actor.actor_id)
        for step in range(0, 61, 10):
            timestamp_ms = actor.start_ms + (actor.end_ms - actor.start_ms) * step / 60
            frame = articulated_actor_frame(actor, timestamp_ms=timestamp_ms, style=style)
            assert frame is not None
            for camera in recording_constrained_cameras().values():
                source = _dense_detector_surface(frame.surface_points)
                projected = [camera.project(point) for point in source if point_visible_to_camera(camera, point, scene)]
                projected = [point for point in projected if point is not None]
                visible = [point for point in projected if 0 <= point[0] < camera.width and 0 <= point[1] < camera.height]
                result = project_visible_body(camera, frame.surface_points, scene)
                if len(visible) < 2:
                    assert result is None
                    continue
                bbox = (min(p[0] for p in visible), min(p[1] for p in visible),
                        max(p[0] for p in visible), max(p[1] for p in visible))
                if bbox[2] - bbox[0] < 8 or bbox[3] - bbox[1] < 12:
                    assert result is None
                    continue
                assert result is not None
                assert result.bbox == pytest.approx(bbox, abs=1e-10)
                assert result.visible_fraction == len(visible) / len(source)
                compared += 1
    assert compared >= 20


@pytest.mark.parametrize("role", ["inside", "outside"])
@pytest.mark.parametrize("desk_height", [0.0, 0.8, 2.0])
def test_visible_surface_projection_preserves_wall_and_furniture_rays(role, desk_height):
    camera = recording_constrained_cameras()[role]
    furniture = (Furniture(2.0, 2.8, 0.6, 1.2, desk_height),) if desk_height else ()
    scene = replace(Scene(), furniture=furniture)
    points = tuple((x, y, z) for x in (1.8, 2.4, 3.1)
        for y in (-1.0, 0.0, 0.8, 2.0) for z in (0.1, 0.8, 1.6, 2.4))
    source = _dense_detector_surface(points)
    projected = [camera.project(p) for p in source if point_visible_to_camera(camera, p, scene)]
    projected = [p for p in projected if p is not None]
    visible = [p for p in projected if 0 <= p[0] < camera.width and 0 <= p[1] < camera.height]
    result = project_visible_body(camera, iter(points), scene)
    assert len(visible) >= 2 and result is not None
    bbox = (min(p[0] for p in visible), min(p[1] for p in visible),
            max(p[0] for p in visible), max(p[1] for p in visible))
    assert result.bbox == pytest.approx(bbox, abs=1e-10)
    assert result.visible_fraction == len(visible) / len(source)
    assert result.in_frame_points == len(visible)
    expected_clip = (bbox[3] - bbox[1]) / max(1.0,
        max(p[1] for p in projected) - min(p[1] for p in projected))
    assert result.clipped_height_fraction == pytest.approx(expected_clip, abs=1e-15)
    assert project_visible_body(camera, iter(()), scene) is None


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

    # Broad size/visibility guards. A crossing near this jamb appears at the
    # outside right edge; hallway pass-bys, not crossings, span the whole view.
    assert outside["count"] >= 100
    assert 0.30 <= outside["height_p50"] <= 0.60
    assert outside["height_p95"] <= 0.75
    assert outside["center_x_p50"] > 0.5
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
    assert edge["center_x_min"] < 0.10
    assert edge["center_x_max"] > 0.60
    assert edge["width_min"] < 0.07
    assert 0.55 <= edge["center_y_p50"] <= 0.90
    assert 0.15 <= edge["height_p50"] <= 0.65
