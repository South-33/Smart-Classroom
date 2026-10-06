"""JuPedSim floor motion behind the existing Passage world contract.

Only goals and preferred speeds are prescribed. Local steering and conservative
body clearance determine the realized paths, including waits and unfinished trips.
The same paths drive pose, boxes and physical truth. No runtime planner is added.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import random
from typing import Sequence

from pipeline.passage.training.worlds import Actor, Scene
from pipeline.passage.training.physical_worlds import Furniture


@dataclass(frozen=True)
class GoalWalker:
    actor: Actor
    start: tuple[float, float]
    destination: tuple[float, float]
    speed_m_s: float
    radius_m: float = 0.24
    subsequent_destinations: tuple[tuple[float, float], ...] = ()
    goal_dwell_s: float = 0.0


class GoalMotionCollision(ValueError):
    """A realized solver path violates coarse body or floor clearance."""


def _paths_are_clear(tapes, walkers: Sequence[GoalWalker], floor) -> bool:
    """Check swept disks before paths become boxes, pose or crossing truth."""
    import numpy as np
    import shapely

    paths = {index: np.asarray(tape, dtype=np.float64) for index, tape in tapes.items()}
    for index, path in paths.items():
        if len(path) < 2:
            continue
        segments = shapely.linestrings(np.stack((path[:-1, 1:], path[1:, 1:]), axis=1))
        if (not np.all(shapely.covers(floor, segments))
                or np.any(shapely.distance(segments, floor.boundary) < walkers[index].radius_m - 1e-6)):
            return False
    for index, a in paths.items():
        for other, b in paths.items():
            if other <= index:
                continue
            count = min(len(a), len(b))
            if count < 2:
                continue
            # All spawned paths end on the same simulator tick. Their common
            # suffix gives simultaneous positions, including between steps.
            relative = a[-count:, 1:] - b[-count:, 1:]
            delta = np.diff(relative, axis=0)
            fraction = np.clip(-np.sum(relative[:-1] * delta, axis=1)
                               / np.maximum(1e-15, np.sum(delta * delta, axis=1)), 0, 1)
            minimum_distance = np.linalg.norm(relative[:-1] + fraction[:, None] * delta, axis=1)
            if np.any(minimum_distance < walkers[index].radius_m + walkers[other].radius_m - 1e-6):
                return False
    return True


def scene_for_walkers(walkers: Sequence[GoalWalker], *, seed: int, scene: Scene | None = None) -> Scene:
    """Place varied desks ahead of seated people, preserving a clear door aisle.

    Dimensions are a coverage envelope rather than measured classroom layout.
    Every actor's initial and destination body must remain outside furniture.
    """
    scene = scene or Scene()
    rng = random.Random(f"desks:{seed}")
    desks = []
    for walker in walkers:
        x, y = walker.start
        if (walker.start != walker.destination or not walker.actor.seated or y < 1.3
                or scene.doorway_min_x - .4 < x < scene.doorway_max_x + .4
                or rng.random() < .2):
            continue
        width, depth = rng.uniform(.75, 1.15), rng.uniform(.35, .55)
        desk = Furniture(x - width / 2, x + width / 2, y - .9, y - .9 + depth,
                         rng.uniform(.68, .85))
        if not (scene.floor_min_x + .3 < desk.min_x < desk.max_x < scene.floor_max_x - .3
                and .3 < desk.min_y < desk.max_y < scene.floor_max_y - .3):
            continue
        if any(desk.min_x - w.radius_m - .03 < p[0] < desk.max_x + w.radius_m + .03
               and desk.min_y - w.radius_m - .03 < p[1] < desk.max_y + w.radius_m + .03
               for w in walkers for p in (w.start, w.destination, *w.subsequent_destinations)):
            continue
        if any(desk.min_x - .1 < other.max_x and desk.max_x + .1 > other.min_x
               and desk.min_y - .1 < other.max_y and desk.max_y + .1 > other.min_y for other in desks):
            continue
        desks.append(desk)
    return replace(scene, furniture=tuple(desks))


def _wall_clear(a, b, radius: float, scene: Scene) -> bool:
    """A swept body disk may cross the partition only through the opening."""
    if any(not (scene.floor_min_x + radius <= p[0] <= scene.floor_max_x - radius
                and scene.floor_min_y + radius <= p[1] <= scene.floor_max_y - radius)
           for p in (a, b)):
        return False
    # Distance between an interpolated disk path and each axis-aligned footprint.
    # Exact segment/rectangle clearance keeps validation independent of JPS.
    from shapely.geometry import LineString, Point, Polygon
    if scene.obstacles:
        floor = walkable_floor(scene)
        path = LineString([a, b]) if a != b else Point(a)
        return floor.covers(path) and path.distance(floor.boundary) >= radius - 1e-8
    if scene.furniture and any(LineString([a, b]).distance(Polygon(d.footprint)) < radius - 1e-8
                               for d in scene.furniture):
        return False
    ay, by = a[1] - scene.partition_y, b[1] - scene.partition_y
    if min(ay, by) >= radius or max(ay, by) <= -radius:
        return True
    if abs(by - ay) < 1e-12:
        low, high = 0.0, 1.0
    else:
        edges = sorted(((-radius - ay) / (by - ay), (radius - ay) / (by - ay)))
        low, high = max(0.0, edges[0]), min(1.0, edges[1])
    xs = [a[0] + (b[0] - a[0]) * t for t in (low, high)]
    return min(xs) >= scene.doorway_min_x + radius and max(xs) <= scene.doorway_max_x - radius


def walkable_floor(scene: Scene):
    """Use the same explicit wall/glass/furniture footprints as observation.

    The historic implicit partition remains for previous curriculum worlds.
    Volumes above the doorway are overhead, not obstacles at floor level.
    """
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union
    xmin, xmax, ymin, ymax = scene.floor_min_x, scene.floor_max_x, scene.floor_min_y, scene.floor_max_y
    if scene.obstacles:
        floor = Polygon(scene.floor_outline) if scene.floor_outline else box(xmin, ymin, xmax, ymax)
        holes = [box(s.min_x, s.min_y, s.max_x, s.max_y) for s in scene.obstacles if s.min_z <= 0 < s.max_z]
        holes.extend(Polygon(desk.footprint) for desk in scene.furniture)
        return floor.difference(unary_union(holes))
    left, right, below, above = scene.doorway_min_x, scene.doorway_max_x, scene.partition_y - .01, scene.partition_y + .01
    geometry = [(xmin, ymin), (xmax, ymin), (xmax, below), (right, below),
                (right, above), (xmax, above), (xmax, ymax), (xmin, ymax),
                (xmin, above), (left, above), (left, below), (xmin, below)]
    return Polygon(geometry, holes=[desk.footprint for desk in scene.furniture])


def simulate_goal_walkers(
    walkers: Sequence[GoalWalker], *, seed: int, seconds: float = 12.0,
    scene: Scene | None = None,
) -> tuple[Actor, ...]:
    """Return bounded, jointly simulated trajectories with no identity repair.

    A person whose spawn is occupied waits to appear until space is available.
    Reaching a goal starts a bounded dwell before the next task, or leaves the
    person standing after the final task. Goals never prescribe paths or labels.
    The horizon may end before a trip completes; truth follows actual motion.
    """
    scene = scene or Scene()
    if not 1 <= len(walkers) <= 30 or not math.isfinite(seconds) or not 2 <= seconds <= 30:
        raise ValueError("goal motion requires 1..30 walkers and 2..30 seconds")
    if len({w.actor.actor_id for w in walkers}) != len(walkers):
        raise ValueError("goal walker actor IDs must be unique")
    try:
        import jupedsim as jps
    except ImportError as exc:
        raise RuntimeError('Goal-world generation needs the simulation extra: pip install -e ".[simulation]"') from exc
    if jps.__version__ != "1.4.2":
        raise RuntimeError("Synthetic cache contract requires JuPedSim 1.4.2; install the simulation extra")

    rng = random.Random(seed)
    for w in walkers:
        if (not all(math.isfinite(v) for v in (*w.start, *w.destination, w.speed_m_s, w.radius_m, w.actor.start_ms, w.goal_dwell_s))
                or not .1 <= w.speed_m_s <= 4 or not .15 <= w.radius_m <= .4
                or w.actor.start_ms < 0 or w.actor.scenario != "goal_walk"
                or not 0 <= w.goal_dwell_s <= 10 or len(w.subsequent_destinations) > 16):
            raise ValueError("goal walkers require finite positions, speed 0.1..4, radius 0.15..0.4 and nonnegative start")
        goals = (w.destination, *w.subsequent_destinations)
        if any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in goals):
            raise ValueError("goal destinations require finite floor coordinates")
        if any(not _wall_clear(p, p, w.radius_m, scene) for p in (w.start, *goals)):
            raise ValueError("spawn/destination body overlaps the partition or room wall")
        if (any((a[1] - scene.partition_y) * (b[1] - scene.partition_y) < 0
                for a, b in zip((w.start, *goals), goals))
                and scene.doorway_max_x - scene.doorway_min_x <= 2 * w.radius_m):
            raise ValueError("walker body cannot fit through doorway")

    dt = .05
    floor = walkable_floor(scene)
    simulation = jps.Simulation(model=jps.CollisionFreeSpeedModelV3(), geometry=floor, dt=dt)
    journeys = []
    for w in walkers:
        tasks = []
        for destination in (w.destination, *w.subsequent_destinations):
            stage = simulation.add_waypoint_stage(destination, .08)
            tasks.append((simulation.add_journey(jps.JourneyDescription([stage])), stage))
        journeys.append(tasks)
    active, tapes = {}, {}
    goal_indexes, resume_at_ms = {}, {}
    order = list(range(len(walkers)))
    rng.shuffle(order)
    time_gaps = [rng.uniform(.45, .9) for _ in walkers]
    initial_headings = []
    for walker in walkers:
        if walker.start == walker.destination and walker.start[1] > 0 and rng.random() < .7:
            angle = math.atan2(-walker.start[1], 3.15 - walker.start[0]) + rng.uniform(-.9, .9)
        else:
            angle = rng.uniform(-math.pi, math.pi)
        initial_headings.append((math.cos(angle), math.sin(angle)))
    start = min(w.actor.start_ms for w in walkers)
    steps = math.ceil(seconds / dt)
    for step in range(steps + 1):
        timestamp = start + step * dt * 1000
        for index in order:
            w = walkers[index]
            if index in active:
                continue
            if any(math.dist(w.start, simulation.agent(agent_id).position) < w.radius_m + walkers[other].radius_m + dt * (w.speed_m_s + walkers[other].speed_m_s) + .03
                   for other, agent_id in active.items()):
                continue
            journey, stage = journeys[index][0]
            active[index] = simulation.add_agent(jps.CollisionFreeSpeedModelV3AgentParameters(
                position=w.start, desired_speed=w.speed_m_s if timestamp >= w.actor.start_ms else 0.0, radius=w.radius_m,
                journey_id=journey, stage_id=stage, time_gap=time_gaps[index], agent_buffer=.015))
            tapes[index] = []
            goal_indexes[index] = 0
        for index, agent_id in active.items():
            walker = walkers[index]
            agent = simulation.agent(agent_id)
            if index in resume_at_ms and timestamp >= resume_at_ms[index]:
                goal_indexes[index] += 1
                journey, stage = journeys[index][goal_indexes[index]]
                simulation.switch_agent_journey(agent_id, journey, stage)
                del resume_at_ms[index]
            agent.model.desired_speed = walker.speed_m_s if timestamp >= walker.actor.start_ms and index not in resume_at_ms else 0.0
            tapes[index].append((timestamp, *agent.position))
            destination = (walker.destination, *walker.subsequent_destinations)[goal_indexes[index]]
            if math.dist(agent.position, destination) < .08:
                agent.model.desired_speed = 0.0
                if goal_indexes[index] + 1 < len(journeys[index]) and index not in resume_at_ms:
                    resume_at_ms[index] = timestamp + walker.goal_dwell_s * 1000
        if step < steps:
            simulation.iterate()

    if not _paths_are_clear(tapes, walkers, floor):
        raise GoalMotionCollision("simulated body overlaps another walker, a wall or furniture")

    output = []
    for index in sorted(tapes):
        tape = tapes[index]
        if len(tape) < 2:
            continue
        begin, end = tape[0][0], tape[-1][0]
        distances, headings = [0.0], []
        heading = initial_headings[index]
        for a, b in zip(tape, tape[1:]):
            displacement = (b[1] - a[1], b[2] - a[2])
            length = math.hypot(*displacement)
            if length > 1e-9:
                heading = (displacement[0] / length, displacement[1] / length)
            headings.append(heading)
            distances.append(distances[-1] + length)
        headings.append(heading)
        output.append(replace(walkers[index].actor, start_ms=begin, end_ms=end,
                              floor_trajectory=tuple(((t - begin) / (end - begin), x, y) for t, x, y in tape),
                              floor_distance_m=tuple(distances), floor_headings=tuple(headings)))
    if not output:
        raise ValueError("no goal walkers became observable within the simulation horizon")
    return tuple(output)
