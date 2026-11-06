from dataclasses import replace
import math

import pytest

from pipeline.passage.training.crowd_motion import (
    GoalWalker,
    scene_for_walkers,
    simulate_goal_walkers,
    _wall_clear,
)
from pipeline.passage.training.physical_worlds import Furniture
from pipeline.passage.training.worlds import (
    Actor,
    CrowdedWorld,
    Scene,
    actor_state,
    truth_for_crowded_world,
)
from pipeline.passage.training.failure_reconstruction import build_failure_spec, generate_family
from pipeline.passage.training.train import samples_for_world
from pipeline.passage.training.motion import MotionStyle, articulated_actor_frame


def _walker(index, start, goal, speed=1.2):
    return GoalWalker(Actor(str(index), "goal_walk", start[0], 1.7), start, goal, speed)


def _truth(actors):
    return truth_for_crowded_world(CrowdedWorld("unit", "unit", 5, "dynamic", tuple(actors)))


def test_goal_motion_is_reproducible_and_truth_follows_actual_motion():
    walkers = [_walker(0, (2.35, 2), (2.35, -1.4)),
               _walker(1, (4, -1), (0, -1)), _walker(2, (1, 3), (4, 3))]
    actors = simulate_goal_walkers(walkers, seed=5, seconds=10)
    assert actors == simulate_goal_walkers(walkers, seed=5, seconds=10)
    assert actors != simulate_goal_walkers(walkers, seed=6, seconds=10)
    assert [(event.actor_id, event.direction) for event in _truth(actors)] == [("0", "exit")]
    # A requested exit is not a label if the person has not reached the door.
    unfinished = simulate_goal_walkers([_walker(0, (2.35, 4), (2.35, -1), .1)], seed=5, seconds=2)
    assert _truth(unfinished) == []
    shifted = [replace(actor, start_ms=actor.start_ms + 1234, end_ms=actor.end_ms + 1234) for actor in actors]
    assert _truth(shifted)[0].timestamp_ms == pytest.approx(_truth(actors)[0].timestamp_ms + 1234)
    assert actor_state(actors[0], 1500) == actor_state(shifted[0], 2734)


def test_body_clearance_holds_between_steps_and_traffic_changes_motion():
    walkers = [_walker(0, (2.35, .7), (2.35, -2), .35),
               _walker(1, (2.35, 1.3), (2.35, -3), 1.2)]
    actors = simulate_goal_walkers(walkers, seed=5, seconds=10)
    alone = simulate_goal_walkers([walkers[1]], seed=5, seconds=10)[0]
    assert actor_state(actors[1], 1800)[0][1] > actor_state(alone, 1800)[0][1] + .1
    for timestamp in range(300, 10301, 25):
        states = [actor_state(actor, timestamp)[0] for actor in actors]
        assert math.dist(*states) >= .48
    for actor in actors:
        points = actor.floor_trajectory
        for a, b in zip(points, points[1:]):
            assert _wall_clear(a[1:], b[1:], .24, Scene())
            duration = (b[0] - a[0]) * (actor.end_ms - actor.start_ms) / 1000
            assert math.dist(a[1:], b[1:]) <= walkers[int(actor.actor_id)].speed_m_s * duration + 1e-9


def test_repeated_goals_keep_one_body_and_label_each_actual_traversal():
    walker = replace(_walker(0, (2.35, .8), (2.35, -.8), 1.4),
                     subsequent_destinations=((2.35, .8), (2.35, -.8), (2.35, .8)), goal_dwell_s=.2)
    actor, = simulate_goal_walkers([walker], seed=5, seconds=12)
    assert [event.direction for event in _truth([actor])] == ["exit", "entry", "exit", "entry"]
    for a, b in zip(actor.floor_trajectory, actor.floor_trajectory[1:]):
        assert _wall_clear(a[1:], b[1:], walker.radius_m, Scene())
        assert math.dist(a[1:], b[1:]) <= .05 * walker.speed_m_s + 1e-9
    assert len(actor.floor_trajectory) == 241
    assert simulate_goal_walkers([walker], seed=5, seconds=12) == (actor,)
    with pytest.raises(ValueError, match="overlaps"):
        simulate_goal_walkers([replace(walker, subsequent_destinations=((1, .1),))], seed=5)


def test_dense_goal_worlds_keep_bodies_separate_after_changing_tasks(monkeypatch):
    import numpy as np
    from shapely.geometry import LineString, Point
    from pipeline.passage.training import crowd_motion
    from pipeline.passage.training.crowded_worlds import generate_dense_crowd_worlds

    radii = {}
    original = crowd_motion.simulate_goal_walkers

    def remember(walkers, **kwargs):
        actors = original(walkers, **kwargs)
        radii[kwargs["seed"]] = {w.actor.actor_id: w.radius_m for w in walkers}
        return actors

    monkeypatch.setattr(crowd_motion, "simulate_goal_walkers", remember)
    # This seed historically exposed sustained overlap after walkers changed
    # goals. The geometric contract below is authoritative: a seed does not
    # need to be resampled when its realized swept bodies are now clear.
    worlds = generate_dense_crowd_worlds(8, split="live-box-contract-dense-crowd", base_seed=202610209)
    for world in worlds:
        paths = [np.asarray(a.floor_trajectory)[:, 1:] for a in world.actors]
        for i, actor in enumerate(world.actors):
            for j, other in enumerate(world.actors[i + 1:], start=i + 1):
                n = min(len(paths[i]), len(paths[j]))
                # The shared suffix has the same simulator clock. Distance to
                # its relative-motion polyline checks between ticks as well.
                relative = LineString(paths[i][-n:] - paths[j][-n:])
                assert relative.distance(Point(0, 0)) >= radii[world.seed][actor.actor_id] + radii[world.seed][other.actor_id] - 1e-6


def test_wall_requires_body_clearance_not_just_a_center_point():
    scene = Scene()
    assert not _wall_clear((1, 1), (1, -1), .24, scene)
    assert not _wall_clear((scene.doorway_min_x + .1, 1), (scene.doorway_min_x + .1, -1), .24, scene)
    assert _wall_clear((2.35, 1), (2.35, -1), .24, scene)
    with pytest.raises(ValueError, match="overlaps the partition"):
        simulate_goal_walkers([_walker(0, (1, .1), (2, 2))], seed=1)
    tiny_door = replace(scene, doorway_min_x=2.2, doorway_max_x=2.5)
    with pytest.raises(ValueError, match="cannot fit"):
        simulate_goal_walkers([_walker(0, (2.35, 2), (2.35, -1))], seed=1, scene=tiny_door)


def test_stopping_on_partition_is_not_crossing_until_the_side_changes():
    actor = Actor("touch", "goal_walk", 2.35, 1.7, start_ms=0, end_ms=1000,
                  floor_trajectory=((0, 2.35, 1), (.3, 2.35, 0), (.7, 2.35, 0), (1, 2.35, 1)))
    assert _truth([actor]) == []
    crossing = replace(actor, floor_trajectory=actor.floor_trajectory[:-1] + ((1, 2.35, -1),))
    assert _truth([crossing])[0].timestamp_ms == pytest.approx(700)


def test_repeated_body_lean_changes_projection_without_a_passage():
    from pipeline.passage.training.physical_worlds import project_body
    from pipeline.passage.training.worlds import installed_research_cameras

    # Feet stay on one side while the upper body leans across the doorway.
    actor, = simulate_goal_walkers([_walker(0, (2.35, .27), (2.35, .27))], seed=5, seconds=5)
    first = articulated_actor_frame(actor, timestamp_ms=actor.start_ms + 175, style=MotionStyle("lean", vertical="lean"))
    second = articulated_actor_frame(actor, timestamp_ms=actor.start_ms + 525, style=MotionStyle("lean", vertical="lean"))
    assert first is not None and second is not None
    assert first.center == second.center
    assert first.keypoints[11:13] == second.keypoints[11:13]
    assert first.keypoints[13:] == second.keypoints[13:]
    assert abs(first.keypoints[0][1] - second.keypoints[0][1]) > .4
    assert _truth([actor]) == []
    camera = dict(installed_research_cameras())["inside"]
    boxes = [project_body(camera, p.surface_points, scene=Scene()) for p in (first, second)]
    # The near-lens body may enter or leave this view as it leans. Neither a
    # changed box nor disappearing detector evidence is crossing truth.
    assert any(box is not None for box in boxes)
    assert boxes[0] != boxes[1]


def test_dynamic_family_uses_existing_bbox_pose_and_tracker_path():
    spec = build_failure_spec(case_id="dynamic-floor", source="synthetic-coverage",
        failure_type="other", truth="crossing", camera_role="both", start_ms=None, end_ms=None, notes=None)
    spec["synthetic_family"]["generator"] = {"simulation_seconds": 5, "fps": 15, "actors": [
        {"scenario": "goal_walk", "x": [2.2, 2.5], "start_y_m": 1.5,
         "goal_x_m": 2.35, "goal_y_m": -1, "speed_m_s": 1.4},
        {"scenario": "goal_walk", "x": .5, "start_y_m": -1.5,
         "goal_x_m": 4.5, "goal_y_m": -1.5, "speed_m_s": .8},
    ]}
    item = next(generate_family(spec, count=1, split="unit", base_seed=5))
    build = samples_for_world(item)
    assert build.samples and build.runtime_samples
    assert {event.actor_id for event in _truth(item.world.actors)} == {"actor-0"}
    # Changing a real provenance label must not change the simulated population.
    spec["real_evidence"]["truth"] = "no_crossing"
    assert item == next(generate_family(spec, count=1, split="unit", base_seed=5))


def test_goal_walk_gait_stops_after_arrival_and_seated_body_matches_its_surface():
    actor = simulate_goal_walkers([_walker(0, (2.35, 1.2), (2.35, -1))], seed=7, seconds=10)[0]
    style = MotionStyle("normal")
    moving = articulated_actor_frame(actor, timestamp_ms=1500, style=style)
    first = articulated_actor_frame(actor, timestamp_ms=8000, style=style)
    second = articulated_actor_frame(actor, timestamp_ms=9000, style=style)
    assert moving is not None and first is not None and second is not None
    assert first.center == second.center
    assert first.keypoints[13:] == second.keypoints[13:]
    assert moving.keypoints[15][1] - moving.center[1] != pytest.approx(0)
    seated = articulated_actor_frame(replace(actor, seated=True), timestamp_ms=8000, style=style)
    assert seated.keypoints[0][2] < first.keypoints[0][2] - .3
    assert seated.keypoints[11][2] == pytest.approx(seated.keypoints[13][2], abs=.04)
    assert all(p in seated.surface_points for p in seated.keypoints)


def test_delayed_task_person_waits_visibly_and_crossing_truth_is_delayed():
    moving = _walker(0, (2.35, 1.2), (2.35, -1))
    delayed = replace(moving, actor=replace(moving.actor, start_ms=1800))
    background = _walker(1, (0, 3), (0, 3))
    actor, _ = simulate_goal_walkers([delayed, background], seed=7, seconds=8)
    assert actor.start_ms == background.actor.start_ms
    resting_legs = None
    for timestamp in (400, 800, 1400):
        frame = articulated_actor_frame(actor, timestamp_ms=timestamp, style=MotionStyle("normal"))
        assert frame is not None and frame.center[:2] == pytest.approx(delayed.start)
        if resting_legs is None:
            resting_legs = frame.keypoints[13:]
        assert frame.keypoints[13:] == resting_legs
    assert _truth([actor])[0].timestamp_ms > delayed.actor.start_ms


def test_desk_footprint_changes_route_and_retains_body_clearance():
    desk = Furniture(1.8, 2.9, 1.6, 2.1, .8)
    scene = replace(Scene(), furniture=(desk,))
    walker = _walker(0, (2.35, 3), (2.35, -1), 1)
    actor = simulate_goal_walkers([walker], seed=7, seconds=12, scene=scene)[0]
    assert _truth([actor])
    assert any(abs(x - 2.35) > .5 for _, x, _ in actor.floor_trajectory)
    for a, b in zip(actor.floor_trajectory, actor.floor_trajectory[1:]):
        assert _wall_clear(a[1:], b[1:], walker.radius_m, scene)
    with pytest.raises(ValueError, match="overlaps"):
        simulate_goal_walkers([replace(walker, start=(2.35, 1.8))], seed=7, scene=scene)


def test_generated_desks_keep_spawns_goals_and_door_aisle_clear():
    walkers = [replace(_walker(i, (-1 + i * 1.3, 3), (-1 + i * 1.3, 3)),
                       actor=replace(_walker(i, (-1 + i * 1.3, 3), (-1 + i * 1.3, 3)).actor, seated=True))
               for i in range(3)]
    scene = scene_for_walkers(walkers, seed=7)
    assert scene.furniture and scene == scene_for_walkers(walkers, seed=7)
    for walker in walkers:
        assert _wall_clear(walker.start, walker.start, walker.radius_m, scene)
        assert _wall_clear(walker.destination, walker.destination, walker.radius_m, scene)
