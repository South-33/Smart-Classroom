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

from .worlds import Actor, Scene
from .physical_worlds import Furniture


@dataclass(frozen=True)
class GoalWalker:
    actor: Actor
    start: tuple[float, float]
    destination: tuple[float, float]
    speed_m_s: float
    radius_m: float = 0.24


def scene_for_walkers(walkers: Sequence[GoalWalker], *, seed: int) -> Scene:
    """Place varied desks ahead of seated people, preserving a clear door aisle.

    Dimensions are a coverage envelope rather than measured classroom layout.
    Every actor's initial and destination body must remain outside furniture.
    """
    scene = Scene()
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
               for w in walkers for p in (w.start, w.destination)):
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
    from shapely.geometry import LineString, Polygon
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


def simulate_goal_walkers(
    walkers: Sequence[GoalWalker], *, seed: int, seconds: float = 12.0,
    scene: Scene | None = None,
) -> tuple[Actor, ...]:
    """Return bounded, jointly simulated trajectories with no identity repair.

    A person whose spawn is occupied waits to appear until space is available.
    Reaching a goal means standing there, not disappearing. The horizon may end
    before a trip completes; truth follows actual motion, never the destination.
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
        if (not all(math.isfinite(v) for v in (*w.start, *w.destination, w.speed_m_s, w.radius_m, w.actor.start_ms))
                or not .1 <= w.speed_m_s <= 4 or not .15 <= w.radius_m <= .4
                or w.actor.start_ms < 0 or w.actor.scenario != "goal_walk"):
            raise ValueError("goal walkers require finite positions, speed 0.1..4, radius 0.15..0.4 and nonnegative start")
        if not _wall_clear(w.start, w.start, w.radius_m, scene) or not _wall_clear(w.destination, w.destination, w.radius_m, scene):
            raise ValueError("spawn/destination body overlaps the partition or room wall")
        if ((w.start[1] - scene.partition_y) * (w.destination[1] - scene.partition_y) < 0
                and scene.doorway_max_x - scene.doorway_min_x <= 2 * w.radius_m):
            raise ValueError("walker body cannot fit through doorway")

    xmin, xmax, ymin, ymax = scene.floor_min_x, scene.floor_max_x, scene.floor_min_y, scene.floor_max_y
    left, right, below, above = scene.doorway_min_x, scene.doorway_max_x, scene.partition_y - .01, scene.partition_y + .01
    geometry = [(xmin, ymin), (xmax, ymin), (xmax, below), (right, below),
                (right, above), (xmax, above), (xmax, ymax), (xmin, ymax),
                (xmin, above), (left, above), (left, below), (xmin, below)]
    dt = .05
    from shapely.geometry import Polygon
    floor = Polygon(geometry, holes=[desk.footprint for desk in scene.furniture])
    simulation = jps.Simulation(model=jps.CollisionFreeSpeedModelV3(), geometry=floor, dt=dt)
    journeys = []
    for w in walkers:
        stage = simulation.add_waypoint_stage(w.destination, .08)
        journeys.append((simulation.add_journey(jps.JourneyDescription([stage])), stage))
    active, tapes = {}, {}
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
            journey, stage = journeys[index]
            active[index] = simulation.add_agent(jps.CollisionFreeSpeedModelV3AgentParameters(
                position=w.start, desired_speed=w.speed_m_s if timestamp >= w.actor.start_ms else 0.0, radius=w.radius_m,
                journey_id=journey, stage_id=stage, time_gap=time_gaps[index], agent_buffer=.015))
            tapes[index] = []
        for index, agent_id in active.items():
            agent = simulation.agent(agent_id)
            agent.model.desired_speed = walkers[index].speed_m_s if timestamp >= walkers[index].actor.start_ms else 0.0
            tapes[index].append((timestamp, *agent.position))
            if math.dist(agent.position, walkers[index].destination) < .08:
                # Keep the person in the world after arrival. Removing them at
                # the door would teach false disappearance/retirement evidence.
                agent.model.desired_speed = 0.0
        if step < steps:
            simulation.iterate()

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
