"""The recovered room must agree across reference, navigation and sight."""
from dataclasses import replace
import hashlib
import json
import struct

import pytest

from pipeline.passage.training.geometry import (
    point_visible_to_camera,
    project_visible_body,
)
from pipeline.passage.training.classroom_scene import (
    CLASSROOM_REFERENCE,
    reference_classroom,
)
from pipeline.passage.test.geometry_helpers import dense_detector_surface
from pipeline.passage.training.crowd_motion import (
    GoalWalker,
    _wall_clear,
    simulate_goal_walkers,
    walkable_floor,
)
from pipeline.passage.training.worlds import Actor, CrowdedWorld, truth_for_crowded_world
from pipeline.passage.training.synthetic import camera_domain_variants


def test_reference_glb_and_passage_bounds_agree_without_a_mesh_dependency():
    data = json.loads(CLASSROOM_REFERENCE.read_text())
    payload = CLASSROOM_REFERENCE.with_name("classroom.glb").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == data["provenance"]["reference_sha256"]
    size, kind = struct.unpack_from("<II", payload, 12)
    assert kind == 0x4E4F534A
    gltf = json.loads(payload[20:20 + size])
    objects = {row["name"]: row for row in data["objects"]}
    meshes = [node for node in gltf["nodes"] if "mesh" in node]
    assert {node["name"] for node in meshes} == set(objects)
    assert len(meshes) == 13
    for node in meshes:
        assert "matrix" not in node and "translation" not in node and "rotation" not in node
        primitive = gltf["meshes"][node["mesh"]]["primitives"][0]
        position = gltf["accessors"][primitive["attributes"]["POSITION"]]
        # Exported glTF Y-up and Passage Z-up must describe the same solid.
        lo, hi = position["min"], position["max"]
        bounds = ((lo[0], -hi[2], lo[1]), (hi[0], -lo[2], hi[1]))
        for actual, expected in zip(bounds, objects[node["name"]]["bounds_m"]):
            assert actual == pytest.approx(expected, abs=1e-6)
        material = gltf["materials"][primitive["material"]]
        if node["name"] in ("fixed_glass", "display_glass"):
            assert material["alphaMode"] == "BLEND"
            assert material["pbrMetallicRoughness"]["baseColorFactor"][3] < 1


def test_reference_mount_is_on_room_side_of_transparent_fixed_glass():
    scene, cameras = reference_classroom()
    glass, = [s for s in scene.obstacles if s.name == "fixed_glass"]
    assert not glass.opaque
    assert glass.max_x - glass.min_x == pytest.approx(.18, abs=1e-6)
    assert scene.doorway_max_x - scene.doorway_min_x == pytest.approx(1.44)
    for camera in cameras.values():
        assert glass.min_x < camera.origin[0] < glass.max_x
        assert camera.origin[1] > glass.max_y > scene.partition_y
        assert "not optical calibration" in camera.hfov_source
    assert cameras["outside"].origin == (3.15988824, .138, 1.681)
    assert cameras["inside"].origin == (3.1537, .2211, 1.616)


def test_mount_variation_cannot_push_lens_fronts_inside_the_fixed_glass():
    scene, cameras = reference_classroom()
    glass, = [s for s in scene.obstacles if s.name == "fixed_glass"]
    heights = set()
    for seed in range(100):
        draw = camera_domain_variants(cameras, {}, world_seed=seed, scene=scene)
        heights.add(draw["outside"].origin[2])
        for role, camera in draw.items():
            assert camera.origin[1] == cameras[role].origin[1] > glass.max_y
            assert glass.min_x < camera.origin[0] < glass.max_x
            assert camera.origin[2] - cameras[role].origin[2] == pytest.approx(
                draw["inside"].origin[2] - cameras["inside"].origin[2])
    assert len(heights) == 100


def test_glass_passes_sight_but_blocks_people_and_opaque_glass_removes_that_sight():
    scene, cameras = reference_classroom()
    camera = replace(cameras["outside"], origin=(3.16, .5, 1.6))
    point = (3.16, -.8, 1.6)
    assert point_visible_to_camera(camera, point, scene)
    assert not _wall_clear((3.16, .5), (3.16, -.8), .24, scene)
    opaque = replace(scene, obstacles=tuple(replace(s, opaque=True) for s in scene.obstacles))
    assert not point_visible_to_camera(camera, point, opaque)
    assert _wall_clear((2.35, .5), (2.35, -.8), .24, scene)
    assert not _wall_clear((3.0, .5), (3.0, -.8), .24, scene)


def test_thick_walls_and_header_block_sight_but_header_does_not_close_door():
    scene, cameras = reference_classroom()
    camera = replace(cameras["outside"], origin=(2.35, .5, 2.6))
    assert not point_visible_to_camera(camera, (2.35, -.8, 2.6), scene)
    assert point_visible_to_camera(replace(camera, origin=(2.35, .5, 1.6)), (2.35, -.8, 1.6), scene)
    assert not point_visible_to_camera(replace(camera, origin=(1, .5, 1.6)), (1, -.8, 1.6), scene)
    floor = walkable_floor(scene)
    assert floor.is_valid and floor.geom_type == "Polygon"
    assert _wall_clear((2.35, 1), (2.35, -1), .3, scene)
    assert not _wall_clear((3.7, 2), (3.7, 2), .3, scene)


def test_explicit_scene_batched_visibility_matches_scalar_rays():
    scene, cameras = reference_classroom()
    source = [(x, y, z) for x in (1., 2., 2.7, 3.16, 3.6)
              for y in (-1.4, -.5, .4, 2., 7.) for z in (.2, 1., 1.7, 2.6)]
    for camera in cameras.values():
        rows = [camera.project(p) for p in dense_detector_surface(source)
                if point_visible_to_camera(camera, p, scene)]
        valid = [p for p in rows if p is not None and 0 <= p[0] < camera.width and 0 <= p[1] < camera.height]
        assert valid
        expected = (min(p[0] for p in valid), min(p[1] for p in valid),
                    max(p[0] for p in valid), max(p[1] for p in valid))
        projected = project_visible_body(camera, source, scene)
        assert projected is not None
        assert projected.bbox == pytest.approx(expected, abs=1e-9)
        assert projected.in_frame_points == len(valid)


def test_reference_goals_cross_only_the_door_and_keep_actual_truth():
    scene, _ = reference_classroom()
    walker = GoalWalker(Actor("person", "goal_walk", 2.35, 1.7),
                        (2.35, 2.), (2.35, -1.), 1.2, .3)
    actors = simulate_goal_walkers([walker], seed=61, seconds=8, scene=scene)
    world = CrowdedWorld("reference", "unit", 61, "dense_exit", actors, scene)
    assert [event.direction for event in truth_for_crowded_world(world)] == ["exit"]
    assert actors == simulate_goal_walkers([walker], seed=61, seconds=8, scene=scene)
    with pytest.raises(ValueError, match="overlaps"):
        simulate_goal_walkers([replace(walker, destination=(3.16, .131))], seed=61, scene=scene)


def test_extended_hallway_preserves_classroom_walls_glass_and_mount():
    reference, original_cameras = reference_classroom()
    bigger, cameras = reference_classroom(hallway_extent_x_m=(-8., 12.), hallway_depth_m=2.5)
    assert cameras == original_cameras
    original_solids = {s.name: s for s in reference.obstacles}
    for solid in bigger.obstacles:
        if solid.name not in ("hallway_floor", "hallway_opposite_wall"):
            assert solid == original_solids[solid.name]
    assert _wall_clear((9., -1.), (9., -1.), .3, bigger)
    assert not _wall_clear((9., 1.), (9., 1.), .3, bigger)
    assert not _wall_clear((3.16, .5), (3.16, -.8), .3, bigger)
    assert not _wall_clear((1., .5), (1., -.8), .3, bigger)
    floor = walkable_floor(bigger)
    assert floor.is_valid and floor.geom_type == "Polygon"
    assert floor.area > walkable_floor(reference).area
    walker = GoalWalker(Actor("depart", "goal_walk", 2.7, 1.7), (2.7, 1.2), (9., -1.2), 1.4, .3)
    actors = simulate_goal_walkers([walker], seed=61, seconds=10, scene=bigger)
    truth = truth_for_crowded_world(CrowdedWorld("hallway", "unit", 61, "dense_exit", actors, bigger))
    assert [e.direction for e in truth] == ["exit"]
    assert actors[0].floor_trajectory[-1][1] > 6.


def test_partial_sliding_door_keeps_the_gap_near_the_camera_side():
    original, original_cameras = reference_classroom()
    scene, cameras = reference_classroom(door_opening_m=.9)
    assert cameras == original_cameras
    assert scene.doorway_max_x == original.doorway_max_x
    assert scene.doorway_min_x == pytest.approx(scene.doorway_max_x - .9)
    panel, = [s for s in scene.obstacles if s.name == "sliding_glass"]
    assert not panel.opaque
    assert panel.max_x - panel.min_x == pytest.approx(1.44)
    assert panel.max_x == pytest.approx(scene.doorway_min_x)
    assert _wall_clear((2., .7), (2., -.8), .24, original)
    assert not _wall_clear((2., .7), (2., -.8), .24, scene)
    assert _wall_clear((2.65, .7), (2.65, -.8), .24, scene)
    walker = GoalWalker(Actor("depart", "goal_walk", 2., 1.7), (2., 2.), (3.5, -1.), 1.2, .3)
    actors = simulate_goal_walkers([walker], seed=61, seconds=10, scene=scene)
    truth = truth_for_crowded_world(CrowdedWorld("partial-door", "unit", 61, "dense_exit", actors, scene))
    assert [event.direction for event in truth] == ["exit"]
    with pytest.raises(ValueError, match="door opening"):
        reference_classroom(door_opening_m=1.5)
