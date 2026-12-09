"""Crowded synthetic world generators used by active Passage training."""

from __future__ import annotations

import dataclasses
import hashlib
import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

from pipeline.passage.training.physical_worlds import (
    Actor,
    Camera,
    ObservationStressProfile,
    Role,
    Scene,
    _StressState,
    _world_seed,
    articulated_body_points,
    ideal_detection,
    project_body,
    stressed_detection,
)


CrowdPattern = Literal[
    "opposite_close",
    "double_entry_close",
    "entry_hall_passby",
    "exit_inside_passby",
    "dual_passby_negative",
    "entry_retreat_close",
    "double_exit_close",
    "exit_inside_retreat_close",
    "edge_linger_pair_negative",
    "reverse_edge_linger_pair_negative",
    "exit_return_entry",
    "triple_entry_staggered",
    "triple_exit_staggered",
    "triple_entry_close",
    "triple_exit_close",
    "two_entry_one_exit",
    "two_exit_one_entry",
    "continuous_repeated_entry",
    "continuous_counterflow",
    "continuous_out_and_back",
    "continuous_no_crossing",
    "local_double_entry",
    "local_double_exit",
    "local_entry_single_confuser",
    "local_exit_single_confuser",
    "local_opposite_crossings",
    "local_dual_passby",
    "inside_fragmentation_negative",
    "sparse_exit_handoff",
    "inside_reacquisition_negative",
    "sparse_exit_reacquisition",
    "inside_extreme_edge_churn_negative",
    "sparse_exit_extreme_edge_churn",
    "inside_fragmented_retreat_negative",
    "fragmented_exit_handoff",
    "dense_entry",
    "dense_exit",
    "dense_double_entry",
    "dense_double_exit",
    "dense_counterflow",
    "dense_no_crossing",
    "dense_shuttle",
    "dense_turnback",
    "dense_sequential_exit",
    "dense_sequential_turnback",
    "dense_sequential_no_crossing",
    "tangential_edge_exit",
    "tangential_edge_turnback",
]


@dataclass(frozen=True, slots=True)
class CrowdedWorld:
    world_id: str
    split: str
    seed: int
    pattern: CrowdPattern
    actors: tuple[Actor, ...]
    scene: Scene = Scene()


@dataclass(frozen=True, slots=True)
class _ProjectedActor:
    actor_id: str
    bbox: tuple[float, float, float, float]
    depth: float
    confidence: float
    appearance_occluder_actor_id: str | None = None
    appearance_overlap_fraction: float = 0.0


def _active_actor_state(
    actor: Actor,
    timestamp_ms: float,
) -> tuple[tuple[float, float, float], tuple[float, float]] | None:
    """Use the active reconstruction motion model for crowded observations.

    ``worlds`` re-exports this module's generators, so importing its actor-state
    wrapper at module import time would create a cycle.  Resolve it lazily at
    generation time instead.  This keeps crowded detections and crossing truth
    on the same trajectory for reconstruction-only scenarios such as
    ``fragmented_jamb_exit`` while preserving historical scenarios unchanged.
    """

    from pipeline.passage.training.worlds import actor_state

    return actor_state(actor, timestamp_ms)


def generate_crowded_worlds(
    count: int,
    *,
    split: str,
    base_seed: int = 20260906,
) -> list[CrowdedWorld]:
    patterns: tuple[CrowdPattern, ...] = (
        "opposite_close",
        "double_entry_close",
        "entry_hall_passby",
        "exit_inside_passby",
        "dual_passby_negative",
        "entry_retreat_close",
    )
    worlds: list[CrowdedWorld] = []
    for index in range(count):
        seed = _world_seed(base_seed, split, index)
        rng = random.Random(seed)
        pattern = patterns[index % len(patterns)]
        base_x = rng.uniform(1.92, 2.55)
        separation = rng.uniform(0.22, 0.42)
        second_x = min(2.92, base_x + separation)
        delay_ms = rng.uniform(80.0, 420.0)
        first_height = rng.uniform(1.58, 1.91)
        second_height = rng.uniform(1.55, 1.94)

        def actor(
            suffix: str,
            scenario: str,
            x: float,
            height: float,
            start_ms: float,
        ) -> Actor:
            return Actor(
                actor_id=f"actor-{index:04d}-{suffix}",
                scenario=scenario,  # type: ignore[arg-type]
                x=x,
                height=height,
                start_ms=start_ms,
                end_ms=start_ms + 3900.0,
            )

        if pattern == "opposite_close":
            actors = (
                actor("a", "entry", base_x, first_height, 300.0),
                actor("b", "exit", second_x, second_height, 300.0 + delay_ms),
            )
        elif pattern == "double_entry_close":
            actors = (
                actor("a", "entry", base_x, first_height, 300.0),
                actor("b", "entry", second_x, second_height, 300.0 + delay_ms),
            )
        elif pattern == "entry_hall_passby":
            actors = (
                actor("a", "entry", base_x, first_height, 300.0 + delay_ms * 0.5),
                actor("b", "hall_passby", second_x, second_height, 300.0),
            )
        elif pattern == "exit_inside_passby":
            actors = (
                actor("a", "exit", base_x, first_height, 300.0 + delay_ms * 0.5),
                actor("b", "inside_passby", second_x, second_height, 300.0),
            )
        elif pattern == "dual_passby_negative":
            actors = (
                actor("a", "hall_passby", base_x, first_height, 300.0),
                actor("b", "inside_passby", second_x, second_height, 300.0 + delay_ms),
            )
        else:
            actors = (
                actor("a", "entry", base_x, first_height, 300.0),
                actor("b", "hall_retreat", second_x, second_height, 300.0 + delay_ms * 0.5),
            )
        worlds.append(
            CrowdedWorld(
                world_id=f"{split}-{index:04d}",
                split=split,
                seed=seed,
                pattern=pattern,
                actors=actors,
            )
        )
    return worlds


def generate_multi_crossing_worlds(
    count: int,
    *,
    split: str,
    base_seed: int = 20260928,
) -> list[CrowdedWorld]:
    """Generate physically staggered 3-person crossing episodes.

    These worlds exist to exercise cardinality overflow without widening the
    default historical curriculum. Actors share realistic doorway x-ranges but
    are separated in source time so the generator does not depend on impossible
    side-by-side body clearance.
    """

    patterns: tuple[CrowdPattern, ...] = (
        "triple_entry_staggered",
        "triple_exit_staggered",
        "triple_entry_close",
        "triple_exit_close",
        "two_entry_one_exit",
        "two_exit_one_entry",
    )
    worlds: list[CrowdedWorld] = []
    for index in range(count):
        seed = _world_seed(base_seed, split, index)
        rng = random.Random(seed)
        pattern = patterns[index % len(patterns)]
        base_x = rng.uniform(2.05, 2.55)
        heights = [rng.uniform(1.55, 1.94) for _ in range(3)]
        close_spacing = rng.uniform(420.0, 720.0)
        staggered_spacing = rng.uniform(950.0, 1450.0)
        spacing = close_spacing if "close" in pattern else staggered_spacing
        starts = [300.0 + spacing * actor_index for actor_index in range(3)]
        xs = [
            min(2.78, max(1.92, base_x + rng.uniform(-0.16, 0.16)))
            for _ in range(3)
        ]

        if pattern in {"triple_entry_staggered", "triple_entry_close"}:
            scenarios = ("entry", "entry", "entry")
        elif pattern in {"triple_exit_staggered", "triple_exit_close"}:
            scenarios = ("exit", "exit", "exit")
        elif pattern == "two_entry_one_exit":
            scenarios = ("entry", "exit", "entry")
        else:
            scenarios = ("exit", "entry", "exit")

        actors = tuple(
            Actor(
                actor_id=f"multi-{index:04d}-{actor_index}",
                scenario=scenario,  # type: ignore[arg-type]
                x=xs[actor_index],
                height=heights[actor_index],
                start_ms=starts[actor_index],
                end_ms=starts[actor_index] + 3900.0,
            )
            for actor_index, scenario in enumerate(scenarios)
        )
        worlds.append(
            CrowdedWorld(
                world_id=f"{split}-{index:04d}",
                split=split,
                seed=seed,
                pattern=pattern,
                actors=actors,
            )
        )
    return worlds


def generate_dense_crowd_worlds(
    count: int, *, split: str, base_seed: int = 20261001,
) -> list[CrowdedWorld]:
    """Simulate ongoing tasks, resampling worlds with invalid body motion.

    Room and hallway activity varies independently of entry/exit. Goals do not
    prescribe paths or labels. Invalid solver paths are never repaired or
    rendered; bounded retries draw new independent starts, goals and bodies.
    """
    from pipeline.passage.training.crowd_motion import GoalMotionCollision

    if count <= 0:
        raise ValueError("count must be positive")
    patterns: tuple[CrowdPattern, ...] = (
        "dense_entry", "dense_exit", "dense_double_entry", "dense_double_exit",
        "dense_counterflow", "dense_no_crossing", "dense_shuttle", "dense_turnback",
        "dense_entry", "dense_exit",
        "dense_no_crossing", "dense_turnback",
        "dense_no_crossing", "dense_turnback",
        "dense_no_crossing", "dense_turnback",
        "dense_sequential_exit", "dense_sequential_exit",
        "dense_sequential_turnback", "dense_sequential_no_crossing",
        "dense_sequential_exit", "dense_sequential_exit",
        "dense_sequential_turnback", "dense_sequential_no_crossing",
    )
    worlds = []
    for index in range(count):
        pattern = patterns[index % len(patterns)]
        attempts = 16 if pattern.startswith("dense_sequential_") else 8
        for attempt in range(attempts):
            namespace = f"{split}:{pattern}" if attempt == 0 else f"{split}:{pattern}:retry:{attempt}"
            seed = _world_seed(base_seed, namespace, index)
            try:
                world = _dense_goal_world(index, pattern=pattern, seed=seed, split=split)
            except GoalMotionCollision:
                if attempt == attempts - 1:
                    raise
            else:
                if pattern.startswith("dense_sequential_"):
                    from pipeline.passage.training.worlds import truth_for_crowded_world

                    truth = sorted(
                        truth_for_crowded_world(world),
                        key=lambda event: float(event.timestamp_ms),
                    )
                    if pattern == "dense_sequential_exit":
                        exits = [event for event in truth if event.direction == "exit"]
                        complete = (
                            len(exits) >= 3
                            and float(exits[-1].timestamp_ms)
                            - float(exits[0].timestamp_ms) >= 2_500.0
                        )
                    else:
                        complete = not truth
                    if not complete:
                        if attempt == attempts - 1:
                            raise RuntimeError(
                                f"could not realize dense sequential contract: {pattern}"
                            )
                        continue
                worlds.append(world)
                break
    return worlds


def _dense_goal_world(index: int, *, pattern: CrowdPattern, seed: int, split: str) -> CrowdedWorld:
    from pipeline.passage.training.crowd_motion import (
        GoalWalker,
        scene_for_walkers,
        simulate_goal_walkers,
    )
    from pipeline.passage.training.worlds import Actor as GoalActor

    rng = random.Random(seed)
    requested = {"dense_entry": ("entry",), "dense_exit": ("exit",),
                 "dense_double_entry": ("entry", "entry"),
                 "dense_double_exit": ("exit", "exit"),
                 "dense_counterflow": ("entry", "exit"),
                 "dense_no_crossing": (), "dense_shuttle": ("entry", "exit"),
                 "dense_turnback": (),
                 "dense_sequential_exit": ("exit", "exit", "exit", "exit"),
                 "dense_sequential_turnback": (),
                 "dense_sequential_no_crossing": ()}[pattern]
    sequential_pattern = pattern in {
        "dense_sequential_exit",
        "dense_sequential_turnback",
        "dense_sequential_no_crossing",
    }
    sequential_tasks = 4 if sequential_pattern else 0
    population = rng.randint(9, 11) if sequential_pattern else rng.randint(6, 16)
    inside_probability = rng.uniform(.85, .97) if sequential_pattern else rng.uniform(.65, .95)
    walkers = []
    sequence_base_start_ms = rng.uniform(850.0, 1_250.0)
    sequence_spacing_ms = rng.uniform(1_150.0, 1_550.0)

    def point(inside):
        return (rng.uniform(-1.8, 4.3), rng.uniform(.65, 4.5) if inside else rng.uniform(-2.8, -.65))

    def near_inside_point(person: int):
        if person % 2:
            x = rng.uniform(1.25, 1.58)
        else:
            x = rng.uniform(3.05, 3.38)
        return (x, rng.uniform(.72, 1.32))

    def sequence_source_point(person: int):
        return (
            rng.uniform(1.92, 2.72),
            1.80 + person * .68 + rng.uniform(-.10, .10),
        )

    def sequence_exit_goal():
        return (rng.uniform(1.92, 2.72), rng.uniform(-1.85, -.85))

    for person in range(population):
        crossing = person < len(requested)
        sequence_task = sequential_pattern and person < sequential_tasks
        inside = requested[person] == "exit" if crossing else (
            True if sequence_task else rng.random() < inside_probability
        )
        for _ in range(200):
            if sequence_task:
                start = sequence_source_point(person)
            elif sequential_pattern and person < sequential_tasks + 2:
                start = near_inside_point(person)
            else:
                start = point(inside)
            if all(math.dist(start, w.start) >= .58 for w in walkers):
                break
        else:
            raise RuntimeError("could not place the synthetic room population")
        persistent_near_door = (
            sequential_pattern
            and not sequence_task
            and person < sequential_tasks + 2
        )
        seated = (
            not persistent_near_door
            and not crossing
            and inside
            and rng.random() < .55
        )
        goal = (
            sequence_exit_goal()
            if pattern == "dense_sequential_exit" and sequence_task
            else point(not inside if crossing else inside)
        )
        if persistent_near_door:
            goal = start
        if pattern == "dense_sequential_turnback" and sequence_task:
            seated = False
            goal = (rng.uniform(1.85, 2.85), rng.uniform(.30, .48))
        elif pattern == "dense_sequential_no_crossing" and sequence_task:
            seated = False
            goal = (rng.uniform(1.45, 3.15), rng.uniform(.72, 1.10))
        if seated or (
            not sequence_task
            and not crossing
            and rng.random() < (.35 if inside else .1)
        ):
            goal = start
        subsequent = ()
        if pattern == "dense_sequential_exit" and sequence_task:
            subsequent = ()
        elif pattern == "dense_shuttle" and crossing:
            goal = (rng.uniform(2.0, 2.7), rng.uniform(.45, .9) * (1 if not inside else -1))
            subsequent = tuple((rng.uniform(2.0, 2.7), rng.uniform(.45, .9) *
                                (1 if (inside if task % 2 == 0 else not inside) else -1))
                               for task in range(rng.randint(3, 7)))
        elif pattern == "dense_turnback" and person == 0:
            seated = False
            goal = (rng.uniform(2.0, 2.7), rng.uniform(.3, .5) * (1 if inside else -1))
            subsequent = (start, goal, start)
        elif pattern == "dense_sequential_turnback" and sequence_task:
            subsequent = (start, goal, start)
        elif pattern == "dense_sequential_no_crossing" and sequence_task:
            subsequent = (start, goal, start)
        elif goal != start:
            destination_inside = not inside if crossing else inside
            subsequent = tuple(point(destination_inside) for _ in range(rng.randint(2, 5)))
        if sequential_pattern and sequence_task:
            sequence_start_ms = (
                sequence_base_start_ms
                + person * sequence_spacing_ms
                + rng.uniform(-90.0, 90.0)
            )
        else:
            sequence_start_ms = 0.0
        actor = GoalActor(actor_id=f"dense-{index:04d}-{person}", scenario="goal_walk",
            x=start[0], height=rng.uniform(1.48, 1.98),
            start_ms=(sequence_start_ms if sequence_task else
                      rng.uniform(1000, 2200) + person * rng.uniform(0, 650)
                      if crossing else 0),
            seated=seated)
        speed = rng.uniform(1.0, 1.45) if sequence_task else rng.uniform(.65, 1.55)
        walkers.append(GoalWalker(actor, start, goal, speed, rng.uniform(.20, .26),
                                  subsequent, rng.uniform(0, .8)))
    scene = scene_for_walkers(walkers, seed=seed)
    actors = simulate_goal_walkers(walkers, seed=seed, seconds=rng.uniform(20, 28), scene=scene)
    return CrowdedWorld(world_id=f"{split}-{index:04d}", split=split,
                              seed=seed, pattern=pattern, actors=actors, scene=scene)


def generate_continuous_stream_worlds(
    count: int,
    *,
    split: str,
    base_seed: int = 20260929,
) -> list[CrowdedWorld]:
    """Generate long interactions without resetting Passage runtime state.

    Every world keeps at least one non-crossing actor visible for most of the
    stream. Positive variants then place several independent crossings around
    that background activity. This directly exercises the product condition
    that a doorway event must settle even when the scene never becomes empty.
    """

    if count <= 0:
        raise ValueError("count must be positive")
    patterns: tuple[CrowdPattern, ...] = (
        "continuous_repeated_entry",
        "continuous_counterflow",
        "continuous_out_and_back",
        "continuous_no_crossing",
    )
    worlds: list[CrowdedWorld] = []
    for index in range(count):
        seed = _world_seed(base_seed, f"{split}:continuous", index)
        rng = random.Random(seed)
        pattern = patterns[index % len(patterns)]
        duration_ms = rng.uniform(18_000.0, 24_000.0)
        background_scenario = (
            "inside_edge_linger" if index % 2 == 0 else "outside_edge_linger"
        )
        background = Actor(
            actor_id=f"continuous-{index:04d}-background",
            scenario=background_scenario,
            x=(rng.uniform(1.44, 1.74) if background_scenario == "inside_edge_linger"
               else rng.uniform(1.98, 2.62)),
            height=rng.uniform(1.55, 1.93),
            start_ms=150.0,
            end_ms=duration_ms,
        )

        def crossing(suffix: str, scenario: str, start_ms: float) -> Actor:
            return Actor(
                actor_id=f"continuous-{index:04d}-{suffix}",
                scenario=scenario,  # type: ignore[arg-type]
                x=rng.uniform(1.95, 2.72),
                height=rng.uniform(1.55, 1.94),
                start_ms=start_ms,
                end_ms=start_ms + rng.uniform(3400.0, 4400.0),
            )

        if pattern == "continuous_repeated_entry":
            starts = (1_000.0, 7_000.0, 13_000.0)
            actors = (background,) + tuple(
                crossing(str(actor_index), "entry", start_ms + rng.uniform(-250.0, 250.0))
                for actor_index, start_ms in enumerate(starts)
            )
        elif pattern == "continuous_counterflow":
            actors = (
                background,
                crossing("entry-a", "entry", 1_000.0 + rng.uniform(-200.0, 200.0)),
                crossing("exit", "exit", 7_000.0 + rng.uniform(-250.0, 250.0)),
                crossing("entry-b", "entry", 13_000.0 + rng.uniform(-250.0, 250.0)),
            )
        elif pattern == "continuous_out_and_back":
            start_ms = 900.0 + rng.uniform(-150.0, 150.0)
            returner = Actor(
                actor_id=f"continuous-{index:04d}-returner",
                scenario="exit_return_entry",
                x=rng.uniform(1.95, 2.72),
                height=rng.uniform(1.55, 1.94),
                start_ms=start_ms,
                end_ms=min(duration_ms - 500.0, start_ms + rng.uniform(14_000.0, 18_000.0)),
            )
            actors = (background, returner)
        else:
            passby = Actor(
                actor_id=f"continuous-{index:04d}-passby",
                scenario=("hall_passby" if background_scenario == "inside_edge_linger" else "inside_passby"),
                x=rng.uniform(1.8, 2.7),
                height=rng.uniform(1.55, 1.94),
                start_ms=7_000.0 + rng.uniform(-500.0, 500.0),
                end_ms=12_000.0 + rng.uniform(-300.0, 700.0),
            )
            actors = (background, passby)
        worlds.append(
            CrowdedWorld(
                world_id=f"{split}-{index:04d}",
                split=split,
                seed=seed,
                pattern=pattern,
                actors=actors,
            )
        )
    return worlds


def generate_mirrored_crowded_worlds(
    count: int,
    *,
    split: str,
    base_seed: int = 20260906,
) -> list[CrowdedWorld]:
    """Exit-heavy mirror of ``generate_crowded_worlds`` for balanced training.

    Historical crowded splits remain untouched. Equal counts from the original
    and mirrored generators yield symmetric entry/exit truth pressure.
    """

    if count <= 0:
        raise ValueError("count must be positive")
    patterns: tuple[CrowdPattern, ...] = (
        "opposite_close",
        "double_exit_close",
        "exit_inside_passby",
        "entry_hall_passby",
        "dual_passby_negative",
        "exit_inside_retreat_close",
    )
    worlds: list[CrowdedWorld] = []
    for index in range(count):
        seed = _world_seed(base_seed, f"{split}:mirrored", index)
        rng = random.Random(seed)
        pattern = patterns[index % len(patterns)]
        base_x = rng.uniform(1.92, 2.55)
        separation = rng.uniform(0.22, 0.42)
        second_x = min(2.92, base_x + separation)
        delay_ms = rng.uniform(80.0, 420.0)
        first_height = rng.uniform(1.58, 1.91)
        second_height = rng.uniform(1.55, 1.94)

        def actor(
            suffix: str,
            scenario: str,
            x: float,
            height: float,
            start_ms: float,
        ) -> Actor:
            return Actor(
                actor_id=f"mirror-{index:04d}-{suffix}",
                scenario=scenario,  # type: ignore[arg-type]
                x=x,
                height=height,
                start_ms=start_ms,
                end_ms=start_ms + 3900.0,
            )

        if pattern == "opposite_close":
            actors = (
                actor("a", "entry", base_x, first_height, 300.0),
                actor("b", "exit", second_x, second_height, 300.0 + delay_ms),
            )
        elif pattern == "double_exit_close":
            actors = (
                actor("a", "exit", base_x, first_height, 300.0),
                actor("b", "exit", second_x, second_height, 300.0 + delay_ms),
            )
        elif pattern == "exit_inside_passby":
            actors = (
                actor("a", "exit", base_x, first_height, 300.0 + delay_ms * 0.5),
                actor("b", "inside_passby", second_x, second_height, 300.0),
            )
        elif pattern == "entry_hall_passby":
            actors = (
                actor("a", "entry", base_x, first_height, 300.0 + delay_ms * 0.5),
                actor("b", "hall_passby", second_x, second_height, 300.0),
            )
        elif pattern == "dual_passby_negative":
            actors = (
                actor("a", "hall_passby", base_x, first_height, 300.0),
                actor("b", "inside_passby", second_x, second_height, 300.0 + delay_ms),
            )
        else:
            actors = (
                actor("a", "exit", base_x, first_height, 300.0),
                actor("b", "inside_retreat", second_x, second_height, 300.0 + delay_ms * 0.5),
            )
        worlds.append(
            CrowdedWorld(
                world_id=f"{split}-{index:04d}",
                split=split,
                seed=seed,
                pattern=pattern,
                actors=actors,
            )
        )
    return worlds


def generate_local_multiplicity_worlds(
    count: int,
    *,
    split: str,
    base_seed: int = 20260929,
) -> list[CrowdedWorld]:
    """Stress one-vs-two local crossing multiplicity with matched confusers.

    Two genuine same-direction crossings can occur nearly together without any
    cross-camera identity.  The companion one-crossing and no-crossing worlds
    deliberately retain two people in the doorway region so a multiplicity
    head cannot learn "two visible people means two events".
    """

    if count <= 0:
        raise ValueError("count must be positive")
    patterns: tuple[CrowdPattern, ...] = (
        "local_double_entry",
        "local_double_exit",
        "local_entry_single_confuser",
        "local_exit_single_confuser",
        "local_opposite_crossings",
        "local_dual_passby",
    )
    worlds: list[CrowdedWorld] = []
    for index in range(count):
        seed = _world_seed(base_seed, f"{split}:local-multiplicity", index)
        rng = random.Random(seed)
        pattern = patterns[index % len(patterns)]
        first_x = rng.uniform(1.82, 2.18)
        separation = rng.uniform(0.48, 0.68)
        second_x = min(2.90, first_x + separation)
        delay_ms = rng.uniform(40.0, 320.0)
        first_start = rng.uniform(250.0, 550.0)
        second_start = first_start + delay_ms
        first_height = rng.uniform(1.55, 1.94)
        second_height = rng.uniform(1.55, 1.94)

        def actor(
            suffix: str,
            scenario: str,
            x: float,
            height: float,
            start_ms: float,
        ) -> Actor:
            duration_ms = rng.uniform(3_600.0, 4_300.0)
            return Actor(
                actor_id=f"local-multiplicity-{index:04d}-{suffix}",
                scenario=scenario,  # type: ignore[arg-type]
                x=x,
                height=height,
                start_ms=start_ms,
                end_ms=start_ms + duration_ms,
            )

        if pattern == "local_double_entry":
            actors = (
                actor("a", "entry", first_x, first_height, first_start),
                actor("b", "entry", second_x, second_height, second_start),
            )
        elif pattern == "local_double_exit":
            actors = (
                actor("a", "exit", first_x, first_height, first_start),
                actor("b", "exit", second_x, second_height, second_start),
            )
        elif pattern == "local_entry_single_confuser":
            actors = (
                actor("a", "entry", first_x, first_height, first_start),
                actor("b", "hall_passby", second_x, second_height, second_start),
            )
        elif pattern == "local_exit_single_confuser":
            actors = (
                actor("a", "exit", first_x, first_height, first_start),
                actor("b", "inside_passby", second_x, second_height, second_start),
            )
        elif pattern == "local_opposite_crossings":
            actors = (
                actor("a", "entry", first_x, first_height, first_start),
                actor("b", "exit", second_x, second_height, second_start),
            )
        else:
            actors = (
                actor("a", "hall_passby", first_x, first_height, first_start),
                actor("b", "inside_passby", second_x, second_height, second_start),
            )
        worlds.append(
            CrowdedWorld(
                world_id=f"{split}-{index:04d}",
                split=split,
                seed=seed,
                pattern=pattern,
                actors=actors,
            )
        )
    return worlds


def generate_reverse_edge_linger_worlds(
    count: int,
    *,
    split: str,
    base_seed: int = 20260906,
) -> list[CrowdedWorld]:
    """Generate no-passage worlds that can mimic a false *entry*.

    An unrelated outside person retires near the handoff region while a
    different inside person appears around the same time. This is the
    direction-reversed companion to the archive-derived false-exit family.
    """

    if count <= 0:
        raise ValueError("count must be positive")
    worlds: list[CrowdedWorld] = []
    for index in range(count):
        seed = _world_seed(base_seed, f"{split}:reverse_edge_linger_pair_negative", index)
        rng = random.Random(seed)
        outside_start = rng.uniform(250.0, 700.0)
        outside_duration = rng.uniform(1600.0, 4200.0)
        outside = Actor(
            actor_id=f"reverse-edge-{index:04d}-outside",
            scenario="outside_edge_linger",
            x=rng.uniform(1.98, 2.62),
            height=rng.uniform(1.55, 1.93),
            start_ms=outside_start,
            end_ms=outside_start + outside_duration,
        )
        inside_start = max(100.0, outside.end_ms + rng.uniform(-950.0, 250.0))
        inside = Actor(
            actor_id=f"reverse-edge-{index:04d}-inside",
            scenario="inside_edge_linger",
            x=rng.uniform(1.44, 1.74),
            height=rng.uniform(1.55, 1.93),
            start_ms=inside_start,
            end_ms=inside_start + rng.uniform(1400.0, 3600.0),
        )
        worlds.append(
            CrowdedWorld(
                world_id=f"{split}-{index:04d}",
                split=split,
                seed=seed,
                pattern="reverse_edge_linger_pair_negative",
                actors=(outside, inside),
            )
        )
    return worlds


def generate_handoff_robustness_worlds(
    count: int,
    *,
    split: str,
    base_seed: int = 20260906,
) -> list[CrowdedWorld]:
    """Generate matched same-side churn negatives and sparse-exit positives.

    The first three matched pairs contain the same long-lived inside-side
    wanderer. The fourth pair targets a different failure mode: the subject
    actor itself fragments immediately before the doorway, either completing a
    real exit or retreating without crossing. This prevents both shortcuts
    "tracker churn means no crossing" and "a respawned source track means exit".
    """

    if count <= 0:
        raise ValueError("count must be positive")
    worlds: list[CrowdedWorld] = []
    for index in range(count):
        variant = index % 8
        positive = variant in {1, 3, 5, 7}
        pattern: CrowdPattern = (
            "inside_fragmentation_negative",
            "sparse_exit_handoff",
            "inside_reacquisition_negative",
            "sparse_exit_reacquisition",
            "inside_extreme_edge_churn_negative",
            "sparse_exit_extreme_edge_churn",
            "inside_fragmented_retreat_negative",
            "fragmented_exit_handoff",
        )[variant]
        seed = _world_seed(base_seed, f"{split}:{pattern}", index)
        rng = random.Random(seed)
        if pattern in {
            "inside_fragmented_retreat_negative",
            "fragmented_exit_handoff",
        }:
            start_ms = rng.uniform(300.0, 700.0)
            duration_ms = rng.uniform(8_500.0, 9_500.0)
            subject = Actor(
                actor_id=f"handoff-{index:04d}-subject",
                scenario=("fragmented_jamb_exit" if positive else "inside_retreat"),
                x=rng.uniform(2.15, 2.55),
                height=rng.uniform(1.62, 1.99),
                start_ms=start_ms,
                end_ms=start_ms + duration_ms,
            )
            worlds.append(
                CrowdedWorld(
                    world_id=f"{split}-{index:04d}",
                    split=split,
                    seed=seed,
                    pattern=pattern,
                    actors=(subject,),
                )
            )
            continue

        churn_start_ms = rng.uniform(100.0, 500.0)
        churn_duration_ms = rng.uniform(15_000.0, 19_000.0)
        extreme_geometry = pattern in {
            "inside_extreme_edge_churn_negative",
            "sparse_exit_extreme_edge_churn",
        }
        churn_actor = Actor(
            actor_id=f"handoff-{index:04d}-churn",
            scenario=(
                "inside_extreme_edge_wander"
                if extreme_geometry
                else "inside_edge_wander"
            ),
            x=(rng.uniform(-0.12, 0.12) if extreme_geometry else rng.uniform(2.20, 2.50)),
            height=rng.uniform(1.48, 2.00),
            start_ms=churn_start_ms,
            end_ms=churn_start_ms + churn_duration_ms,
        )
        actors: list[Actor] = [churn_actor]
        if positive:
            start_ms = churn_start_ms + churn_duration_ms * rng.uniform(0.28, 0.48)
            duration_ms = rng.uniform(1_700.0, 7_500.0)
            actors.append(
                Actor(
                    actor_id=f"handoff-{index:04d}-exit",
                    scenario=rng.choice(("exit", "near_jamb_exit")),
                    x=rng.uniform(1.70, 3.00),
                    height=rng.uniform(1.50, 1.98),
                    start_ms=start_ms,
                    end_ms=start_ms + duration_ms,
                )
            )
        worlds.append(
            CrowdedWorld(
                world_id=f"{split}-{index:04d}",
                split=split,
                seed=seed,
                pattern=pattern,
                actors=tuple(actors),
            )
        )
    return worlds


def generate_slow_passage_worlds(
    count: int,
    *,
    split: str,
    base_seed: int = 20260906,
) -> list[CrowdedWorld]:
    """Generate slow out-and-back passages that stress short endpoint motion.

    The original archive-failure family deliberately remains unchanged. This
    companion family targets a fidelity gap exposed by reviewed real exits:
    genuine departures can move only a fraction of one box width during the
    final 600 ms before retirement. Longer crossing durations reduce the
    synthetic endpoint displacement without changing physical truth.
    """

    if count <= 0:
        raise ValueError("count must be positive")
    worlds: list[CrowdedWorld] = []
    for index in range(count):
        seed = _world_seed(base_seed, f"{split}:slow_exit_return_entry", index)
        rng = random.Random(seed)
        start_ms = rng.uniform(350.0, 850.0)
        duration = rng.uniform(19_000.0, 25_000.0)
        actor = Actor(
            actor_id=f"slow-passage-{index:04d}-returner",
            scenario="exit_return_entry",
            x=rng.uniform(1.90, 2.72),
            height=rng.uniform(1.56, 1.94),
            start_ms=start_ms,
            end_ms=start_ms + duration,
        )
        worlds.append(
            CrowdedWorld(
                world_id=f"{split}-{index:04d}",
                split=split,
                seed=seed,
                pattern="exit_return_entry",
                actors=(actor,),
            )
        )
    return worlds


def generate_archive_failure_family_worlds(
    count_per_pattern: int,
    *,
    split: str,
    base_seed: int = 20260906,
) -> list[CrowdedWorld]:
    """Generate varied development worlds reconstructed from real archive failures.

    This family is intentionally separate from ``generate_crowded_worlds`` so
    historical synthetic splits stay stable. The real clips define failure
    mechanisms only. Numeric world instances are randomized and remain
    development evidence, never acceptance evidence.
    """

    if count_per_pattern <= 0:
        raise ValueError("count_per_pattern must be positive")
    worlds: list[CrowdedWorld] = []
    index = 0
    for pattern in ("edge_linger_pair_negative", "exit_return_entry"):
        for local_index in range(count_per_pattern):
            seed = _world_seed(base_seed, f"{split}:{pattern}", local_index)
            rng = random.Random(seed)
            if pattern == "edge_linger_pair_negative":
                inside_start = rng.uniform(250.0, 700.0)
                duration = rng.uniform(1600.0, 4200.0)
                inside = Actor(
                    actor_id=f"archive-failure-{index:04d}-inside",
                    scenario="inside_edge_linger",
                    x=rng.uniform(1.44, 1.74),
                    height=rng.uniform(1.55, 1.93),
                    start_ms=inside_start,
                    end_ms=inside_start + duration,
                )
                outside_start = max(100.0, inside.end_ms + rng.uniform(-950.0, 250.0))
                outside = Actor(
                    actor_id=f"archive-failure-{index:04d}-outside",
                    scenario="outside_edge_linger",
                    x=rng.uniform(1.98, 2.62),
                    height=rng.uniform(1.52, 1.96),
                    start_ms=outside_start,
                    end_ms=outside_start + rng.uniform(1400.0, 3600.0),
                )
                actors = (inside, outside)
            else:
                start_ms = rng.uniform(250.0, 650.0)
                duration = rng.uniform(5200.0, 9000.0)
                actors = (
                    Actor(
                        actor_id=f"archive-failure-{index:04d}-returner",
                        scenario="exit_return_entry",
                        x=rng.uniform(1.90, 2.72),
                        height=rng.uniform(1.56, 1.94),
                        start_ms=start_ms,
                        end_ms=start_ms + duration,
                    ),
                )
            worlds.append(
                CrowdedWorld(
                    world_id=f"{split}-{index:04d}",
                    split=split,
                    seed=seed,
                    pattern=pattern,  # type: ignore[arg-type]
                    actors=actors,
                )
            )
            index += 1
    return worlds


def generate_doorway_pause_worlds(
    count: int,
    *,
    split: str,
    base_seed: int = 20261209,
) -> list[CrowdedWorld]:
    """Generate doorway crossings with 1.8-5.0s threshold blind-zone pauses.

    Models realistic slow doorway passages (stopping to turn off lights, close
    or lock the door, adjust a bag, or pause at the threshold) in both empty
    and populated scenes. Each trajectory crosses y=0.0 exactly once.
    """

    if count <= 0:
        raise ValueError("count must be positive")
    from pipeline.passage.training.worlds import Actor as ExtendedActor
    worlds: list[CrowdedWorld] = []
    for index in range(count):
        is_entry = (index % 2) == 0
        direction = "entry" if is_entry else "exit"
        seed = _world_seed(base_seed, f"{split}:doorway_pause_{direction}", index)
        rng = random.Random(seed)
        start_ms = rng.uniform(350.0, 950.0)
        approach_ms = rng.uniform(900.0, 1_700.0)
        pause_ms = rng.uniform(1_800.0, 5_000.0)
        depart_ms = rng.uniform(900.0, 1_700.0)
        dur_ms = approach_ms + pause_ms + depart_ms
        p1 = approach_ms / dur_ms
        p_mid = (approach_ms + 0.5 * pause_ms) / dur_ms
        p2 = (approach_ms + pause_ms) / dur_ms
        x_door = rng.uniform(1.88, 2.72)
        x_start = x_door + rng.uniform(-0.22, 0.22)
        x_end = x_door + rng.uniform(-0.35, 0.35)
        sway = rng.uniform(-0.07, 0.07)
        if is_entry:
            traj = (
                (0.0, x_start, -1.45),
                (p1, x_door, -0.07),
                (p_mid, x_door + sway, -0.03),
                (p2, x_door, -0.05),
                (1.0, x_end, 1.60),
            )
        else:
            traj = (
                (0.0, x_start, 1.60),
                (p1, x_door, 0.07),
                (p_mid, x_door + sway, 0.03),
                (p2, x_door, 0.05),
                (1.0, x_end, -1.45),
            )
        actors: list[Any] = [
            ExtendedActor(
                actor_id=f"doorway-pause-{index:04d}-crosser",
                scenario="goal_walk",
                x=x_door,
                height=rng.uniform(1.54, 1.94),
                start_ms=start_ms,
                end_ms=start_ms + dur_ms,
                floor_trajectory=traj,
            )
        ]
        if index % 2 == 1 or rng.random() < 0.5:
            n_bg = rng.randint(1, 3)
            bg_scenarios = (
                "inside_passby",
                "hall_passby",
                "inside_edge_linger",
                "outside_edge_linger",
                "inside_retreat",
            )
            for bg_idx in range(n_bg):
                bg_sc = bg_scenarios[rng.randrange(len(bg_scenarios))]
                bg_start = rng.uniform(150.0, max(300.0, start_ms + dur_ms * 0.55))
                bg_dur = rng.uniform(1_800.0, 4_600.0)
                bg_x = (
                    rng.uniform(1.35, 1.78)
                    if bg_sc == "inside_edge_linger"
                    else rng.uniform(1.85, 2.85)
                )
                actors.append(
                    Actor(
                        actor_id=f"doorway-pause-{index:04d}-bg{bg_idx}",
                        scenario=bg_sc,
                        x=bg_x,
                        height=rng.uniform(1.52, 1.95),
                        start_ms=bg_start,
                        end_ms=min(start_ms + dur_ms + 800.0, bg_start + bg_dur),
                    )
                )
        worlds.append(
            CrowdedWorld(
                world_id=f"{split}-doorway-pause-{index:04d}",
                split=split,
                seed=seed,
                pattern=f"doorway_pause_{direction}",  # type: ignore[arg-type]
                actors=tuple(actors),
            )
        )
    return worlds


def generate_long_gap_unrelated_worlds(
    count: int,
    *,
    split: str,
    base_seed: int = 20261209,
) -> list[CrowdedWorld]:
    """Generate hard negatives with 1.8-5.2s cross-camera unrelated endpoints.

    Pairs a non-crossing disappearance on camera 1 with an unrelated non-crossing
    appearance on camera 2 separated by 1.8-5.2s, directly stress-testing wider
    TrackPair/DoorwayFlow windows against false long-gap pairings.
    """

    if count <= 0:
        raise ValueError("count must be positive")
    worlds: list[CrowdedWorld] = []
    inside_negs = ("inside_retreat", "inside_edge_linger", "inside_passby")
    outside_negs = ("outside_edge_linger", "hall_passby")
    for index in range(count):
        outside_first = (index % 2) == 0
        seed = _world_seed(base_seed, f"{split}:long_gap_unrelated", index)
        rng = random.Random(seed)
        t1_start = rng.uniform(250.0, 800.0)
        t1_dur = rng.uniform(1_500.0, 3_400.0)
        t1_end = t1_start + t1_dur
        gap_ms = rng.uniform(1_800.0, 5_200.0)
        t2_start = t1_end + gap_ms
        t2_dur = rng.uniform(1_600.0, 3_500.0)
        if outside_first:
            sc1 = outside_negs[rng.randrange(len(outside_negs))]
            sc2 = inside_negs[rng.randrange(len(inside_negs))]
            x1 = rng.uniform(1.90, 2.75)
            x2 = rng.uniform(1.42, 1.80) if sc2 == "inside_edge_linger" else rng.uniform(1.80, 2.75)
        else:
            sc1 = inside_negs[rng.randrange(len(inside_negs))]
            sc2 = outside_negs[rng.randrange(len(outside_negs))]
            x1 = rng.uniform(1.42, 1.80) if sc1 == "inside_edge_linger" else rng.uniform(1.80, 2.75)
            x2 = rng.uniform(1.90, 2.75)
        actors: list[Actor] = [
            Actor(
                actor_id=f"long-gap-neg-{index:04d}-first",
                scenario=sc1,
                x=x1,
                height=rng.uniform(1.52, 1.95),
                start_ms=t1_start,
                end_ms=t1_end,
            ),
            Actor(
                actor_id=f"long-gap-neg-{index:04d}-second",
                scenario=sc2,
                x=x2,
                height=rng.uniform(1.52, 1.95),
                start_ms=t2_start,
                end_ms=t2_start + t2_dur,
            ),
        ]
        if rng.random() < 0.5:
            bg_sc = inside_negs[rng.randrange(len(inside_negs))] if rng.random() < 0.6 else outside_negs[rng.randrange(len(outside_negs))]
            bg_start = rng.uniform(200.0, t2_start)
            actors.append(
                Actor(
                    actor_id=f"long-gap-neg-{index:04d}-bg",
                    scenario=bg_sc,
                    x=rng.uniform(1.45, 2.75),
                    height=rng.uniform(1.52, 1.95),
                    start_ms=bg_start,
                    end_ms=bg_start + rng.uniform(1_800.0, 4_200.0),
                )
            )
        worlds.append(
            CrowdedWorld(
                world_id=f"{split}-long-gap-neg-{index:04d}",
                split=split,
                seed=seed,
                pattern="long_gap_unrelated_negative",  # type: ignore[arg-type]
                actors=tuple(actors),
            )
        )
    return worlds


def _bbox_area(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def _intersection_fraction(target: Sequence[float], blocker: Sequence[float]) -> float:
    x1 = max(float(target[0]), float(blocker[0]))
    y1 = max(float(target[1]), float(blocker[1]))
    x2 = min(float(target[2]), float(blocker[2]))
    y2 = min(float(target[3]), float(blocker[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return intersection / max(1.0, _bbox_area(target))


def crowded_detection_frame_count(world: CrowdedWorld, *, fps: float = 30.0) -> int:
    if fps <= 0.0:
        raise ValueError("fps must be positive")
    frame_period_ms = 1000.0 / fps
    final_ms = max(actor.end_ms for actor in world.actors) + 400.0
    return int(math.ceil(final_ms / frame_period_ms)) + 1


def generate_crowded_detection_stream(
    world: CrowdedWorld,
    *,
    cameras: dict[Role, Camera],
    scene: Scene,
    fps: float = 30.0,
    stress_profile: ObservationStressProfile | None = None,
    pair_source_skew_ms: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Generate shared ideal rows with a bounded person-person occlusion proxy.

    The proxy only suppresses a farther box when a nearer box covers most of
    it. It does not claim detector-equivalent crowd behavior or simulate merged
    YOLO boxes. Its purpose is to exercise production tracking/reconciliation
    with multiple simultaneous actors before a richer renderer is qualified.
    """

    frame_period_ms = 1000.0 / fps
    frame_count = crowded_detection_frame_count(world, fps=fps)
    if pair_source_skew_ms is not None and len(pair_source_skew_ms) != frame_count:
        raise ValueError(
            "pair_source_skew_ms must contain exactly one signed A-minus-B skew per frame"
        )
    frames: list[dict[Role, dict[str, Any]]] = []
    digest = hashlib.sha256()
    max_simultaneous = Counter()
    occlusion_drops = Counter()
    stress_drops = Counter()
    stress_states: dict[tuple[Role, str], _StressState] = {}
    for role in cameras:
        for actor in world.actors:
            digest_seed = hashlib.sha256(
                f"{world.seed}:crowd-stress:{role}:{actor.actor_id}".encode("utf-8")
            ).digest()
            stress_states[(role, actor.actor_id)] = _StressState(
                random.Random(int.from_bytes(digest_seed[:8], "big"))
            )

    for frame_index in range(frame_count):
        timestamp_ms = frame_index * frame_period_ms
        frame_payload: dict[Role, dict[str, Any]] = {}
        for role, camera in cameras.items():
            role_timestamp_ms = timestamp_ms
            if pair_source_skew_ms is not None:
                signed_skew_ms = float(pair_source_skew_ms[frame_index])
                role_timestamp_ms += (0.5 if role == "inside" else -0.5) * signed_skew_ms
            projected: list[_ProjectedActor] = []
            for actor in world.actors:
                state = _active_actor_state(actor, role_timestamp_ms)
                if state is None:
                    continue
                center, heading = state
                body = articulated_body_points(
                    center,
                    height=actor.height,
                    heading=heading,
                    gait_phase=role_timestamp_ms / 430.0 * math.tau,
                )
                body_projection = project_body(camera, body, scene)
                if stress_profile is None:
                    row = ideal_detection(body_projection, camera)
                else:
                    row, stress_dropped = stressed_detection(
                        body_projection,
                        camera,
                        profile=stress_profile,
                        state=stress_states[(role, actor.actor_id)],
                    )
                    if stress_dropped:
                        stress_drops[role] += 1
                if not len(row):
                    continue
                torso = camera.project((center[0], center[1], actor.height * 0.5))
                if torso is None:
                    continue
                projected.append(
                    _ProjectedActor(
                        actor_id=actor.actor_id,
                        bbox=tuple(float(value) for value in row[0, :4]),
                        depth=float(torso[2]),
                        confidence=float(row[0, 4]),
                    )
                )

            max_simultaneous[role] = max(max_simultaneous[role], len(projected))
            kept: list[_ProjectedActor] = []
            for candidate in sorted(projected, key=lambda item: item.depth):
                overlaps = [
                    (_intersection_fraction(candidate.bbox, nearer.bbox), nearer)
                    for nearer in kept
                ]
                covered, occluder = (
                    max(overlaps, key=lambda pair: pair[0])
                    if overlaps
                    else (0.0, None)
                )
                if covered >= 0.72:
                    occlusion_drops[role] += 1
                    continue
                confidence = max(0.05, candidate.confidence - 0.18 * covered)
                kept.append(
                    dataclasses.replace(
                        candidate,
                        confidence=confidence,
                        appearance_occluder_actor_id=(
                            None if occluder is None or covered <= 0.0 else occluder.actor_id
                        ),
                        appearance_overlap_fraction=float(covered),
                    )
                )

            rows = np.asarray(
                [(*item.bbox, item.confidence, 0.0) for item in kept],
                dtype=np.float32,
            )
            if not len(rows):
                rows = np.empty((0, 6), dtype=np.float32)
            actors = [item.actor_id for item in kept]
            crowd_overlap_fractions = [
                max(
                    (
                        _intersection_fraction(item.bbox, other.bbox)
                        for other in kept
                        if other.actor_id != item.actor_id
                    ),
                    default=0.0,
                )
                for item in kept
            ]
            frame_payload[role] = {
                "rows": rows,
                "actors": actors,
                "appearance_overlap": [
                    {
                        "occluder_actor_id": item.appearance_occluder_actor_id,
                        "fraction": item.appearance_overlap_fraction,
                    }
                    for item in kept
                ],
                "crowd_overlap_fraction": crowd_overlap_fractions,
            }
            if pair_source_skew_ms is not None:
                frame_payload[role]["source_timestamp_ms"] = float(role_timestamp_ms)
            digest.update(role.encode("ascii"))
            digest.update(frame_index.to_bytes(4, "little", signed=False))
            digest.update(rows.tobytes())
            digest.update("|".join(actors).encode("utf-8"))
        frames.append(frame_payload)

    return {
        "fps": fps,
        "frames": frames,
        "digest_sha256": digest.hexdigest(),
        "max_simultaneous_detections": dict(max_simultaneous),
        "occlusion_drops": dict(occlusion_drops),
        "stress_drops": dict(stress_drops),
        "stress_profile": None if stress_profile is None else dataclasses.asdict(stress_profile),
    }
