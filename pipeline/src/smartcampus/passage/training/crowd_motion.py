"""Seeded floor motion with a doorway bottleneck, not a calibrated human model.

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


@dataclass(frozen=True)
class GoalWalker:
    actor: Actor
    start: tuple[float, float]
    destination: tuple[float, float]
    speed_m_s: float
    radius_m: float = 0.24


def _wall_clear(a, b, radius: float, scene: Scene) -> bool:
    """A swept body disk may cross the partition only through the opening."""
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


def _segment_distance(a, b, point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    fraction = max(0.0, min(1.0, ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy)
                            / max(1e-12, dx * dx + dy * dy)))
    return math.hypot(a[0] + fraction * dx - point[0], a[1] + fraction * dy - point[1])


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
    rng = random.Random(seed)
    routes = []
    for w in walkers:
        if (not all(math.isfinite(v) for v in (*w.start, *w.destination, w.speed_m_s, w.radius_m, w.actor.start_ms))
                or not 0.1 <= w.speed_m_s <= 4 or not 0.15 <= w.radius_m <= 0.4
                or w.actor.start_ms < 0 or w.actor.scenario != "goal_walk"):
            raise ValueError("goal walkers require finite positions, speed 0.1..4, radius 0.15..0.4 and nonnegative start")
        if not _wall_clear(w.start, w.start, w.radius_m, scene) or not _wall_clear(w.destination, w.destination, w.radius_m, scene):
            raise ValueError("spawn/destination body overlaps the partition")
        targets = []
        if (w.start[1] - scene.partition_y) * (w.destination[1] - scene.partition_y) < 0:
            low, high = scene.doorway_min_x + w.radius_m + 0.02, scene.doorway_max_x - w.radius_m - 0.02
            if low > high:
                raise ValueError("walker body cannot fit through doorway")
            lane = rng.uniform(low, high)
            side = 1.0 if w.start[1] > scene.partition_y else -1.0
            targets = [(lane, scene.partition_y + side * (w.radius_m + 0.2)),
                       (lane, scene.partition_y - side * (w.radius_m + 0.2))]
        routes.append(targets + [w.destination])

    dt = 0.05
    start = min(w.actor.start_ms for w in walkers)
    steps = math.ceil(seconds / dt)
    positions: dict[int, tuple[float, float]] = {}
    velocities = [(0.0, 0.0) for _ in walkers]
    target_indices = [0 for _ in walkers]
    tapes: dict[int, list[tuple[float, float, float]]] = {}
    order = list(range(len(walkers)))
    rng.shuffle(order)
    for step in range(steps + 1):
        timestamp = start + step * dt * 1000
        for index in order:
            w = walkers[index]
            if index in positions or timestamp < w.actor.start_ms:
                continue
            if all(math.dist(w.start, position) >= w.radius_m + walkers[other].radius_m + 0.01
                   for other, position in positions.items()):
                positions[index] = w.start
                tapes[index] = []
        for index in order:
            if index not in positions:
                continue
            w = walkers[index]
            position = positions[index]
            tapes[index].append((timestamp, *position))
            if step == steps:
                continue
            route = routes[index]
            target_index = target_indices[index]
            while target_index < len(route) and math.dist(position, route[target_index]) < 0.08:
                target_index += 1
            target_indices[index] = target_index
            if target_index == len(route):
                velocities[index] = (0.0, 0.0)
                continue
            target = route[target_index]
            distance = math.dist(position, target)
            direction = ((target[0] - position[0]) / distance, (target[1] - position[1]) / distance)
            speed = min(w.speed_m_s, distance / dt)
            vx, vy = direction[0] * speed, direction[1] * speed
            for other, other_position in positions.items():
                if other == index:
                    continue
                dx, dy = position[0] - other_position[0], position[1] - other_position[1]
                separation = math.hypot(dx, dy)
                comfort = w.radius_m + walkers[other].radius_m + 0.55
                if separation < comfort:
                    force = speed * (comfort - separation) / 0.55
                    vx += dx / max(separation, 1e-9) * force
                    vy += dy / max(separation, 1e-9) * force
            magnitude = math.hypot(vx, vy)
            scale = min(1.0, w.speed_m_s / max(magnitude, 1e-9))
            vx, vy = vx * scale, vy * scale
            old_vx, old_vy = velocities[index]
            acceleration_scale = min(1.0, 2.0 * dt / max(math.hypot(vx - old_vx, vy - old_vy), 1e-9))
            velocity = (old_vx + (vx - old_vx) * acceleration_scale,
                        old_vy + (vy - old_vy) * acceleration_scale)
            proposed = (position[0] + velocity[0] * dt, position[1] + velocity[1] * dt)
            clear = _wall_clear(position, proposed, w.radius_m, scene) and all(
                _segment_distance(position, proposed, other_position) >= w.radius_m + walkers[other].radius_m + 0.005
                for other, other_position in positions.items() if other != index
            )
            # Conservative stopping also prevents fast bodies tunneling through
            # each other. Priority is seeded, not fitted from real recordings.
            positions[index] = proposed if clear else position
            velocities[index] = velocity if clear else (0.0, 0.0)

    output = []
    for index in sorted(tapes):
        tape = tapes[index]
        if len(tape) < 2:
            continue
        begin, end = tape[0][0], tape[-1][0]
        output.append(replace(walkers[index].actor, start_ms=begin, end_ms=end,
                              floor_trajectory=tuple(((t - begin) / (end - begin), x, y) for t, x, y in tape)))
    if not output:
        raise ValueError("no goal walkers became observable within the simulation horizon")
    return tuple(output)
