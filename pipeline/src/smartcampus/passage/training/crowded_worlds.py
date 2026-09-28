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

from .physical_worlds import (
    Actor,
    Camera,
    ObservationStressProfile,
    Role,
    Scene,
    _StressState,
    _world_seed,
    actor_state,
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
]


@dataclass(frozen=True, slots=True)
class CrowdedWorld:
    world_id: str
    split: str
    seed: int
    pattern: CrowdPattern
    actors: tuple[Actor, ...]


@dataclass(frozen=True, slots=True)
class _ProjectedActor:
    actor_id: str
    bbox: tuple[float, float, float, float]
    depth: float
    confidence: float
    appearance_occluder_actor_id: str | None = None
    appearance_overlap_fraction: float = 0.0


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
        # Empirically this range places the final 600 ms source motion in the
        # same order as reviewed installed-camera exits while keeping the
        # cross-camera transition inside the existing 2.6 s pairing window.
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
                # Outside person overlaps the inside retirement. The offset is
                # varied around that retirement so local-ID turnover, emergence
                # timing and appearance ambiguity can all be stressed later.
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
                # Camera A is the fixed inside view and Camera B is the fixed
                # outside view. Split the signed A-minus-B source skew around
                # the nominal pair center so neither camera receives a built-in
                # lead or lag bias.
                role_timestamp_ms += (0.5 if role == "inside" else -0.5) * signed_skew_ms
            projected: list[_ProjectedActor] = []
            for actor in world.actors:
                state = actor_state(actor, role_timestamp_ms)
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
                # Research-only metadata. The legacy detection digest below intentionally
                # remains rows+actor IDs only so every frozen pre-existing stream digest
                # keeps its original meaning. New appearance-stress plans must bind the
                # stress settings separately.
                "appearance_overlap": [
                    {
                        "occluder_actor_id": item.appearance_occluder_actor_id,
                        "fraction": item.appearance_overlap_fraction,
                    }
                    for item in kept
                ],
                # Observable crowding proxy. Unlike ``appearance_overlap`` this
                # does not use synthetic depth or identify a foreground actor;
                # it can be reproduced from production person boxes alone.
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
