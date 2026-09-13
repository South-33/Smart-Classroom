from __future__ import annotations

import math

from pipeline.validation.experiments.passage_research.physical_harness import (
    Camera,
    Scene,
    actor_state,
    articulated_body_points,
    generate_detection_stream,
    generate_worlds,
    geometry_calibration,
    installed_research_cameras,
    modest_observation_stress,
    truth_for_world,
)


def test_world_generation_is_deterministic_and_truth_is_physical() -> None:
    first = generate_worlds(7, split="dev")
    second = generate_worlds(7, split="dev")

    assert first == second
    entry_truth = truth_for_world(first[0])
    exit_truth = truth_for_world(first[1])
    assert entry_truth[0].direction == "entry"
    assert exit_truth[0].direction == "exit"
    assert first[0].actor.start_ms < entry_truth[0].timestamp_ms < first[0].actor.end_ms
    assert first[1].actor.start_ms < exit_truth[0].timestamp_ms < first[1].actor.end_ms
    assert truth_for_world(first[2]) == []
    assert entry_truth[0].key[0] == "dev-0000"


def test_articulated_body_has_extent_and_gait_changes_limbs() -> None:
    first = articulated_body_points((2.3, -0.4, 0.0), height=1.72, heading=(0.0, 1.0), gait_phase=0.0)
    second = articulated_body_points((2.3, -0.4, 0.0), height=1.72, heading=(0.0, 1.0), gait_phase=math.pi / 2.0)

    assert len(first) > 80
    assert max(point[2] for point in first) == 1.72
    assert min(point[2] for point in first) <= 0.02
    assert first != second


def test_mesh_derived_camera_axes_face_opposite_sides_and_calibrate() -> None:
    cameras = installed_research_cameras()
    scene = Scene()

    assert cameras["outside"].forward[1] < -0.99
    assert cameras["inside"].forward[1] > 0.9
    assert cameras["inside"].forward[0] < -0.3

    calibration = geometry_calibration(cameras, scene)
    assert calibration.sample_count["inside"] > 100
    assert calibration.sample_count["outside"] > 50
    for role, zone in calibration.zones.items():
        assert 0.0 <= zone.minimum_x < zone.maximum_x <= 1.0, role
        assert zone.minimum_box_height > 0.0
        assert calibration.doorway_line_fit_rmse[role] < 0.35
    assert calibration.doorway_lines["inside"] != calibration.doorway_lines["outside"]


def test_horizontal_camera_basis_preserves_existing_projection_convention() -> None:
    camera = Camera(
        slot_id="test",
        role="outside",
        origin=(0.0, 0.0, 1.5),
        forward=(0.0, -1.0, 0.0),
        hfov_deg=90.0,
        hfov_source="unit test",
        width=1000,
        height=500,
    )

    assert camera.right == (-1.0, 0.0, 0.0)
    assert camera.up == (0.0, 0.0, 1.0)
    assert camera.project((0.0, -2.0, 1.5)) == (500.0, 250.0, 2.0)


def test_pitched_and_vertical_research_cameras_have_valid_projection_bases() -> None:
    pitched_forward = (0.0, 1.0, -2.0)
    pitched_norm = math.sqrt(sum(value * value for value in pitched_forward))
    pitched = Camera(
        slot_id="threshold",
        role="inside",
        origin=(2.35, -0.5, 3.0),
        forward=tuple(value / pitched_norm for value in pitched_forward),
        hfov_deg=100.0,
        hfov_source="unit test",
        width=1000,
        height=1000,
    )
    target = tuple(
        pitched.origin[index] + pitched.forward[index] * 2.0
        for index in range(3)
    )
    projected = pitched.project(target)
    assert projected is not None
    assert projected[0] == 500.0
    assert projected[1] == 500.0
    assert math.isclose(projected[2], 2.0)
    assert abs(sum(a * b for a, b in zip(pitched.right, pitched.forward))) < 1e-12
    assert abs(sum(a * b for a, b in zip(pitched.up, pitched.forward))) < 1e-12

    vertical = Camera(
        slot_id="down",
        role="inside",
        origin=(2.35, 0.0, 3.0),
        forward=(0.0, 0.0, -1.0),
        hfov_deg=100.0,
        hfov_source="unit test",
        width=1000,
        height=1000,
    )
    projected_down = vertical.project((2.35, 0.0, 1.0))
    assert projected_down == (500.0, 500.0, 2.0)


def test_crossing_state_changes_partition_side() -> None:
    world = generate_worlds(1, split="smoke")[0]
    before = actor_state(world.actor, 500.0)
    after = actor_state(world.actor, 4000.0)
    assert before is not None and after is not None
    assert before[0][1] < 0.0
    assert after[0][1] > 0.0


def test_observation_stress_is_deterministic_and_actually_drops_rows() -> None:
    world = generate_worlds(1, split="stress_probe")[0]
    cameras = installed_research_cameras()
    scene = Scene()
    profile = modest_observation_stress()

    first = generate_detection_stream(
        world,
        cameras=cameras,
        scene=scene,
        stress_profile=profile,
    )
    second = generate_detection_stream(
        world,
        cameras=cameras,
        scene=scene,
        stress_profile=profile,
    )

    assert first["digest_sha256"] == second["digest_sha256"]
    assert first["stress_profile"] == second["stress_profile"]
    assert sum(
        role["stress_dropped_frames"] for role in first["visibility"].values()
    ) > 0

