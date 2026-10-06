"""Deterministic camera timing for active Passage synthetic training."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import random

from pipeline.passage.training.curriculum import CurriculumWorld


DEFAULT_CAMERA_TIMING_PROFILE = "installed_healthy_v1"
DEFAULT_TEMPORAL_PHASE_PROFILE = "random_preroll_v1"

_CAMERA_TIMING_PROFILES = frozenset({"synchronized_v1", "installed_healthy_v1"})
_TEMPORAL_PHASE_PROFILES = frozenset({"legacy_fixed_v1", "random_preroll_v1"})


def _derived_seed(world_seed: int, namespace: str) -> int:
    digest = hashlib.sha256(f"{int(world_seed)}:{namespace}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def apply_temporal_phase(
    item: CurriculumWorld,
    *,
    profile_name: str = DEFAULT_TEMPORAL_PHASE_PROFILE,
) -> CurriculumWorld:
    """Shift all actors in one world together to avoid absolute-clock aliases."""

    if profile_name not in _TEMPORAL_PHASE_PROFILES:
        raise ValueError(f"unknown temporal phase profile: {profile_name!r}")
    if profile_name == "legacy_fixed_v1":
        return item

    world = item.world
    single_actor = hasattr(world, "actor")
    actors = (world.actor,) if single_actor else tuple(world.actors)
    earliest_start_ms = min(float(actor.start_ms) for actor in actors)
    rng = random.Random(_derived_seed(int(world.seed), f"temporal-phase:{profile_name}"))
    offset_ms = rng.uniform(100.0, 1800.0) - earliest_start_ms
    shifted = tuple(
        replace(
            actor,
            start_ms=float(actor.start_ms) + offset_ms,
            end_ms=float(actor.end_ms) + offset_ms,
        )
        for actor in actors
    )
    shifted_world = (
        replace(world, actor=shifted[0])
        if single_actor
        else replace(world, actors=shifted)
    )
    return replace(item, world=shifted_world)


def camera_pair_source_skew_ms(
    *,
    world_seed: int,
    frame_count: int,
    fps: float,
    profile_name: str = DEFAULT_CAMERA_TIMING_PROFILE,
) -> list[float]:
    """Return deterministic signed Camera-A-minus-Camera-B source skew."""

    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    if fps <= 0.0:
        raise ValueError("fps must be positive")
    if profile_name not in _CAMERA_TIMING_PROFILES:
        raise ValueError(f"unknown camera timing profile: {profile_name!r}")
    if profile_name == "synchronized_v1":
        return [0.0] * frame_count

    rng = random.Random(_derived_seed(world_seed, f"camera-timing:{profile_name}"))
    base = max(-38.0, min(38.0, rng.gauss(0.0, 13.0)))
    frame_period_ms = 1000.0 / fps
    # The signed skew is split evenly across the two camera clocks. Bound its
    # per-frame change so neither synthetic capture timestamp can move backward.
    max_skew_step_ms = max(0.0, 2.0 * frame_period_ms - 1e-6)
    result: list[float] = []
    for frame_index in range(frame_count):
        if frame_index:
            innovation = rng.gauss(0.0, 1.3)
            if rng.random() < 0.15:
                innovation += rng.gauss(0.0, 3.0)
            base = max(-38.0, min(38.0, 0.99 * base + innovation))
        slip = 0.0
        if rng.random() < 0.006:
            slip = frame_period_ms if rng.random() < 0.5 else -frame_period_ms
        resolved = max(-45.0, min(45.0, base + slip))
        if result:
            resolved = max(
                result[-1] - max_skew_step_ms,
                min(result[-1] + max_skew_step_ms, resolved),
            )
        result.append(resolved)
    return result


__all__ = [
    "DEFAULT_CAMERA_TIMING_PROFILE",
    "DEFAULT_TEMPORAL_PHASE_PROFILE",
    "apply_temporal_phase",
    "camera_pair_source_skew_ms",
]
