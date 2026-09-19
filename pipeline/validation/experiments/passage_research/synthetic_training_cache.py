"""Build the active two-camera synthetic passage training cache.

The cache boundary is intentionally model-agnostic. Synthetic worlds are
rendered into person detections, passed through the production SFSORT adapter,
and serialized as runtime-safe two-camera observations. Synthetic actor IDs and
exact crossing truth are written to a separate labels file and never copied
into the runtime feature payload.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
for _import_root in (_REPO_ROOT, _PIPELINE_SRC):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from smartcampus.person.sfsort_adapter import SFSORTTracker

from .crowded_harness import (
    CrowdedWorld,
    crowded_detection_frame_count,
    generate_crowded_detection_stream,
)
from .physical_harness import (
    ObservationStressProfile,
    Scene,
    World,
    _tracker_args,
    calibrated_observation_stress_v1,
    calibrated_observation_stress_v2,
    installed_research_cameras,
    modest_observation_stress,
    sensitivity_research_cameras,
)
from .synthetic_curriculum import (
    DEFAULT_COUNTS,
    CurriculumCounts,
    CurriculumWorld,
    _truth,
    build_curriculum,
)


DEFAULT_TRACKER = Path("pipeline/src/smartcampus/person/sfsort.yaml")
DEFAULT_STRESS_PROFILE = "calibrated_v2"
DEFAULT_CAMERA_TIMING_PROFILE = "installed_healthy_v1"
DEFAULT_CAMERA_GEOMETRY_PROFILE = "installed_uncertainty_v1"
DEFAULT_TEMPORAL_PHASE_PROFILE = "random_preroll_v1"
DEFAULT_CACHE_ORDER_PROFILE = "sample_id_sha256_v1"
DEFAULT_WORKERS = min(16, max(1, (os.cpu_count() or 2) - 1))

CAMERA_TIMING_PROFILES: dict[str, dict[str, Any]] = {
    "synchronized_v1": {
        "name": "synchronized_v1",
        "description": "legacy synthetic assumption: Camera A and B have identical source timestamps",
    },
    "installed_healthy_v1": {
        "name": "installed_healthy_v1",
        "description": (
            "persistent unbiased A-minus-B source skew with small drift and rare one-frame pairing slips"
        ),
        "empirical_basis": {
            "recording_sessions": 378,
            "camera_pairs": 957205,
            "absolute_pair_skew_ms": {
                "p50": 9.162,
                "p95": 24.284,
                "p99": 30.202,
                "p999": 38.410,
            },
            "signed_a_minus_b_skew_ms": {
                "p50": -0.140,
                "a_newer_fraction": 0.496620,
                "b_newer_fraction": 0.503086,
            },
            "adjacent_absolute_skew_delta_ms_first_120_sessions": {
                "pairs": 55120,
                "p50": 0.656,
                "p90": 3.033,
                "p95": 6.161,
                "p99": 33.941,
            },
        },
        "model": {
            "initial_sigma_ms": 13.0,
            "ar_coefficient": 0.99,
            "ordinary_step_sigma_ms": 1.3,
            "larger_step_probability": 0.15,
            "larger_step_sigma_ms": 3.0,
            "pairing_slip_probability_per_frame": 0.006,
            "base_skew_clip_ms": 38.0,
            "total_skew_clip_ms": 45.0,
        },
        "notes": [
            "This is a bounded training-noise model, not a fitted probability law.",
            "Rare >45 ms source-skew tails are outside this nominal healthy profile and belong in a separately declared timing-stress family rather than being mixed into ordinary training.",
        ],
    },
}

CACHE_ORDER_PROFILES: dict[str, dict[str, Any]] = {
    "legacy_family_blocks_v1": {
        "name": "legacy_family_blocks_v1",
        "description": "preserve historical family-blocked curriculum order",
    },
    "sample_id_sha256_v1": {
        "name": "sample_id_sha256_v1",
        "description": (
            "sort worlds by SHA256(sample_id) so adjacent cross-world camera-contract donors are "
            "deterministically mixed without reading labels or synthetic actor identity"
        ),
    },
}


TEMPORAL_PHASE_PROFILES: dict[str, dict[str, Any]] = {
    "legacy_fixed_v1": {
        "name": "legacy_fixed_v1",
        "description": "preserve each historical generator's absolute actor start times",
    },
    "random_preroll_v1": {
        "name": "random_preroll_v1",
        "description": (
            "deterministic per-world common pre-roll phase; all actors keep their relative timing "
            "and trajectory durations while the earliest actor start varies across worlds"
        ),
        "earliest_actor_start_ms": [100.0, 1800.0],
        "notes": [
            "The phase shift is salted independently from camera timing and geometry.",
            "It removes absolute-clock aliases between unrelated scripted worlds without changing within-world physics.",
        ],
    },
}


CAMERA_GEOMETRY_PROFILES: dict[str, dict[str, Any]] = {
    "nominal_v1": {
        "name": "nominal_v1",
        "description": "one nominal checked-in installed-camera geometry for every world",
    },
    "installed_uncertainty_v1": {
        "name": "installed_uncertainty_v1",
        "description": (
            "world-level bounded installed-camera sensitivity envelope; Camera B stays near its documented view "
            "while Camera A varies more because its current horizontal FOV is unverified"
        ),
        "source": "physical_harness.sensitivity_research_cameras",
        "notes": [
            "The envelope is a robustness curriculum, not a probability model of the installed optics.",
            "Synthetic geometry stays centered on the fixed installed two-camera layout; camera relocation is not a successor architecture.",
        ],
    },
}

RUNTIME_OBSERVATION_KEYS = frozenset(
    {
        "slot_id",
        "camera_role",
        "local_track_id",
        "timestamp_ms",
        "frame_index",
        "bbox",
        "frame_size",
        "detection_confidence",
        "association",
    }
)

FORBIDDEN_RUNTIME_KEYS = frozenset(
    {
        "actor_id",
        "scorer_actor_id",
        "synthetic_actor_id",
        "scenario",
        "truth",
        "direction",
        "transfer",
        "occurrence",
        "crossing_timestamp_ms",
        "world_seed",
        "family",
    }
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_crowded_world(item: CurriculumWorld) -> CrowdedWorld:
    world = item.world
    if isinstance(world, CrowdedWorld):
        return world
    if not isinstance(world, World):
        raise TypeError(f"unsupported synthetic world type: {type(world)!r}")
    # The crowded generator is also the common observation generator for the
    # single-actor family. CrowdedWorld.pattern is diagnostic only; generation
    # and truth are driven by the actors themselves.
    return CrowdedWorld(
        world_id=world.world_id,
        split=world.split,
        seed=world.seed,
        pattern="ordinary",  # type: ignore[arg-type]
        actors=(world.actor,),
    )


def _stress_profile(name: str) -> ObservationStressProfile | None:
    profiles = {
        "ideal": None,
        "modest": modest_observation_stress(),
        "calibrated_v1": calibrated_observation_stress_v1(),
        "calibrated_v2": calibrated_observation_stress_v2(),
    }
    try:
        return profiles[name]
    except KeyError as exc:
        raise ValueError(f"unknown observation stress profile: {name}") from exc


def _derived_seed(world_seed: int, namespace: str) -> int:
    digest = hashlib.sha256(f"{int(world_seed)}:{namespace}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def order_curriculum_for_cache(
    items: Sequence[CurriculumWorld],
    *,
    profile_name: str = DEFAULT_CACHE_ORDER_PROFILE,
) -> tuple[CurriculumWorld, ...]:
    if profile_name not in CACHE_ORDER_PROFILES:
        raise ValueError(f"unknown cache order profile: {profile_name!r}")
    if profile_name == "legacy_family_blocks_v1":
        return tuple(items)
    return tuple(
        sorted(
            items,
            key=lambda item: hashlib.sha256(str(item.world.world_id).encode("utf-8")).digest(),
        )
    )


def apply_temporal_phase(
    item: CurriculumWorld,
    *,
    profile_name: str = DEFAULT_TEMPORAL_PHASE_PROFILE,
) -> CurriculumWorld:
    """Shift one world's actors together to remove absolute synthetic clock aliases."""

    if profile_name not in TEMPORAL_PHASE_PROFILES:
        raise ValueError(f"unknown temporal phase profile: {profile_name!r}")
    if profile_name == "legacy_fixed_v1":
        return item

    world = item.world
    actors = (world.actor,) if isinstance(world, World) else tuple(world.actors)
    earliest_start_ms = min(float(actor.start_ms) for actor in actors)
    rng = random.Random(_derived_seed(int(world.seed), f"temporal-phase:{profile_name}"))
    target_start_ms = rng.uniform(100.0, 1800.0)
    offset_ms = target_start_ms - earliest_start_ms
    shifted_actors = tuple(
        replace(
            actor,
            start_ms=float(actor.start_ms) + offset_ms,
            end_ms=float(actor.end_ms) + offset_ms,
        )
        for actor in actors
    )
    if isinstance(world, World):
        shifted_world: World | CrowdedWorld = replace(world, actor=shifted_actors[0])
    else:
        shifted_world = replace(world, actors=shifted_actors)
    return CurriculumWorld(family=item.family, world=shifted_world)


def camera_pair_source_skew_ms(
    *,
    world_seed: int,
    frame_count: int,
    fps: float,
    profile_name: str = DEFAULT_CAMERA_TIMING_PROFILE,
) -> list[float]:
    """Return deterministic signed Camera-A-minus-Camera-B source skew.

    The installed profile intentionally models the *shape* of measured healthy
    timing: persistent skew with small frame-to-frame movement and occasional
    one-frame pairing slips. It is not a fitted probability law and it excludes
    the severe source-gap tail that the validation recorder already treats as an
    acquisition-fault boundary.
    """

    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    if fps <= 0.0:
        raise ValueError("fps must be positive")
    if profile_name not in CAMERA_TIMING_PROFILES:
        raise ValueError(f"unknown camera timing profile: {profile_name!r}")
    if profile_name == "synchronized_v1":
        return [0.0] * frame_count

    rng = random.Random(_derived_seed(world_seed, f"camera-timing:{profile_name}"))
    base = max(-38.0, min(38.0, rng.gauss(0.0, 13.0)))
    frame_period_ms = 1000.0 / fps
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
        result.append(max(-45.0, min(45.0, base + slip)))
    return result


def cameras_for_world(
    *,
    world_seed: int,
    profile_name: str = DEFAULT_CAMERA_GEOMETRY_PROFILE,
) -> Mapping[str, Any]:
    """Resolve one deterministic fixed-pair geometry for a synthetic world."""

    if profile_name not in CAMERA_GEOMETRY_PROFILES:
        raise ValueError(f"unknown camera geometry profile: {profile_name!r}")
    if profile_name == "nominal_v1":
        return installed_research_cameras()
    return sensitivity_research_cameras(
        _derived_seed(world_seed, f"camera-geometry:{profile_name}")
    )


def _physical_transfer(direction: str) -> str:
    try:
        return {"entry": "B_to_A", "exit": "A_to_B"}[direction]
    except KeyError as exc:
        raise ValueError(f"unsupported passage direction: {direction!r}") from exc


def _association_payload(state: Any | None) -> dict[str, Any]:
    if state is None:
        return {"stage": None, "cost": None, "margin": None, "reciprocal": None}
    cost = getattr(state, "association_cost", None)
    margin = getattr(state, "association_margin", None)
    reciprocal = getattr(state, "association_reciprocal", None)
    return {
        "stage": getattr(state, "association_stage", None),
        "cost": None if cost is None else float(cost),
        "margin": None if margin is None else float(margin),
        "reciprocal": None if reciprocal is None else bool(reciprocal),
    }


def runtime_camera_source_timestamps_from_stream(
    detection_stream: Mapping[str, Any],
    *,
    cameras: Mapping[str, Any],
) -> dict[str, list[float]]:
    """Preserve one production-available source timestamp for every camera frame."""

    fps = float(detection_stream["fps"])
    frame_period_ms = 1000.0 / fps
    result = {str(role): [] for role in cameras}
    for frame_index, frame_payload in enumerate(detection_stream["frames"]):
        nominal_timestamp_ms = frame_index * frame_period_ms
        for role in cameras:
            result[str(role)].append(
                float(frame_payload[role].get("source_timestamp_ms", nominal_timestamp_ms))
            )
    return result


def _runtime_observations_and_optional_actor_labels_from_stream(
    detection_stream: Mapping[str, Any],
    *,
    cameras: Mapping[str, Any],
    tracker_args: SimpleNamespace,
    include_actor_labels: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run one synthetic detection stream through production SFSORT once.

    Runtime observations are always constructed only from production-available
    detector/tracker state. When requested, a parallel labels-only array uses
    synthetic detector actor IDs to annotate confident SFSORT observations for
    supervised cross-camera correspondence research. Those labels never enter
    the runtime observation dictionaries.
    """

    fps = float(detection_stream["fps"])
    frame_period_ms = 1000.0 / fps
    trackers = {
        role: SFSORTTracker(args=tracker_args, frame_rate=round(fps))
        for role in cameras
    }
    observations: list[dict[str, Any]] = []
    actor_labels: list[dict[str, Any]] = []
    for frame_index, frame_payload in enumerate(detection_stream["frames"]):
        nominal_timestamp_ms = frame_index * frame_period_ms
        for role, camera in cameras.items():
            role_name = str(role)
            timestamp_ms = float(
                frame_payload[role].get("source_timestamp_ms", nominal_timestamp_ms)
            )
            detections = np.asarray(frame_payload[role]["rows"], dtype=np.float32)
            tracked = trackers[role].update(detections)
            detection_actors: list[str] = []
            if include_actor_labels:
                detection_actors = [str(value) for value in frame_payload[role]["actors"]]
                if len(detection_actors) != len(detections):
                    raise RuntimeError("synthetic detector actor labels do not match detector rows")
            tracker_state_by_id = {
                int(state.track_id): state for state in trackers[role].tracked_stracks
            }
            for row in tracked:
                local_track_id = int(row[4])
                confidence = float(row[5])
                if not 0.0 <= confidence <= 1.0:
                    raise RuntimeError(
                        f"invalid detector confidence {confidence} for local track {local_track_id}"
                    )
                observation = {
                    "slot_id": str(camera.slot_id),
                    "camera_role": role_name,
                    "local_track_id": local_track_id,
                    "timestamp_ms": float(timestamp_ms),
                    "frame_index": int(frame_index),
                    "bbox": [int(round(float(value))) for value in row[:4]],
                    "frame_size": [int(camera.width), int(camera.height)],
                    "detection_confidence": confidence,
                    "association": _association_payload(
                        tracker_state_by_id.get(local_track_id)
                    ),
                }
                if frozenset(observation) != RUNTIME_OBSERVATION_KEYS:
                    raise RuntimeError("runtime observation schema changed unexpectedly")
                observations.append(observation)
                if include_actor_labels:
                    detection_index = int(row[7])
                    if not 0 <= detection_index < len(detection_actors):
                        raise RuntimeError(
                            "SFSORT output detector index cannot be resolved to a synthetic actor label"
                        )
                    actor_labels.append(
                        {
                            "slot_id": str(camera.slot_id),
                            "camera_role": role_name,
                            "local_track_id": local_track_id,
                            "timestamp_ms": float(timestamp_ms),
                            "frame_index": int(frame_index),
                            "actor_id": detection_actors[detection_index],
                        }
                    )
    return observations, actor_labels


def runtime_observations_from_stream(
    detection_stream: Mapping[str, Any],
    *,
    cameras: Mapping[str, Any],
    tracker_args: SimpleNamespace,
) -> list[dict[str, Any]]:
    """Return production-safe SFSORT observations without reading actor labels."""

    observations, _actor_labels = _runtime_observations_and_optional_actor_labels_from_stream(
        detection_stream,
        cameras=cameras,
        tracker_args=tracker_args,
        include_actor_labels=False,
    )
    return observations


def runtime_observations_and_actor_labels_from_stream(
    detection_stream: Mapping[str, Any],
    *,
    cameras: Mapping[str, Any],
    tracker_args: SimpleNamespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return runtime observations plus labels-only synthetic track assignments."""

    return _runtime_observations_and_optional_actor_labels_from_stream(
        detection_stream,
        cameras=cameras,
        tracker_args=tracker_args,
        include_actor_labels=True,
    )


def _runtime_record(
    item: CurriculumWorld,
    *,
    tracker_args: SimpleNamespace,
    stress_profile: ObservationStressProfile | None,
    camera_timing_profile_name: str,
    camera_geometry_profile_name: str,
    temporal_phase_profile_name: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    prepared_item = apply_temporal_phase(item, profile_name=temporal_phase_profile_name)
    world = _as_crowded_world(prepared_item)
    cameras = cameras_for_world(
        world_seed=world.seed,
        profile_name=camera_geometry_profile_name,
    )
    if set(cameras) != {"inside", "outside"}:
        raise RuntimeError(f"passage cache requires exactly inside+outside cameras: {set(cameras)}")
    fps = 30.0
    pair_source_skew = camera_pair_source_skew_ms(
        world_seed=world.seed,
        frame_count=crowded_detection_frame_count(world, fps=fps),
        fps=fps,
        profile_name=camera_timing_profile_name,
    )
    stream = generate_crowded_detection_stream(
        world,
        cameras=dict(cameras),
        scene=Scene(),
        fps=fps,
        stress_profile=stress_profile,
        pair_source_skew_ms=pair_source_skew,
    )
    observations, track_observation_labels = runtime_observations_and_actor_labels_from_stream(
        stream,
        cameras=cameras,
        tracker_args=tracker_args,
    )
    camera_source_timestamps_ms = runtime_camera_source_timestamps_from_stream(
        stream,
        cameras=cameras,
    )
    runtime = {
        "sample_id": world.world_id,
        "runtime": {
            "fps": float(stream["fps"]),
            "frame_count": int(len(stream["frames"])),
            "camera_source_timestamps_ms": camera_source_timestamps_ms,
            "observations": observations,
        },
    }
    truth = _truth(prepared_item.world)
    labels = {
        "sample_id": world.world_id,
        "labels": {
            "track_observations": track_observation_labels,
            "events": [
                {
                    "actor_id": str(event.actor_id),
                    "occurrence": int(event.occurrence),
                    "direction": str(event.direction),
                    "transfer": _physical_transfer(str(event.direction)),
                    "timestamp_ms": float(event.timestamp_ms),
                }
                for event in truth
            ]
        },
        "diagnostics": {
            "family": item.family,
            "world_seed": int(world.seed),
            "source_detection_digest_sha256": str(stream["digest_sha256"]),
        },
    }
    assert_runtime_feature_boundary(runtime)
    return runtime, labels


def assert_runtime_feature_boundary(record: Mapping[str, Any]) -> None:
    """Fail closed if label/scorer fields enter a runtime cache record."""

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            leaked = FORBIDDEN_RUNTIME_KEYS.intersection(str(key) for key in value)
            if leaked:
                raise RuntimeError(
                    f"forbidden synthetic label fields in runtime cache: {sorted(leaked)}"
                )
            for nested in value.values():
                visit(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                visit(nested)

    visit(record.get("runtime", record))


def iter_cache_records(
    items: Sequence[CurriculumWorld],
    *,
    tracker_args: SimpleNamespace,
    stress_profile: ObservationStressProfile | None,
    camera_timing_profile_name: str = DEFAULT_CAMERA_TIMING_PROFILE,
    camera_geometry_profile_name: str = DEFAULT_CAMERA_GEOMETRY_PROFILE,
    temporal_phase_profile_name: str = DEFAULT_TEMPORAL_PHASE_PROFILE,
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    for item in items:
        yield _runtime_record(
            item,
            tracker_args=tracker_args,
            stress_profile=stress_profile,
            camera_timing_profile_name=camera_timing_profile_name,
            camera_geometry_profile_name=camera_geometry_profile_name,
            temporal_phase_profile_name=temporal_phase_profile_name,
        )


_WORKER_TRACKER_ARGS: SimpleNamespace | None = None
_WORKER_STRESS_PROFILE: ObservationStressProfile | None = None
_WORKER_CAMERA_TIMING_PROFILE_NAME: str | None = None
_WORKER_CAMERA_GEOMETRY_PROFILE_NAME: str | None = None
_WORKER_TEMPORAL_PHASE_PROFILE_NAME: str | None = None


def _initialize_cache_worker(
    tracker_path: str,
    stress_profile_name: str,
    camera_timing_profile_name: str,
    camera_geometry_profile_name: str,
    temporal_phase_profile_name: str,
) -> None:
    global _WORKER_TRACKER_ARGS, _WORKER_STRESS_PROFILE
    global _WORKER_CAMERA_TIMING_PROFILE_NAME, _WORKER_CAMERA_GEOMETRY_PROFILE_NAME
    global _WORKER_TEMPORAL_PHASE_PROFILE_NAME
    _WORKER_TRACKER_ARGS = _tracker_args(Path(tracker_path))
    _WORKER_STRESS_PROFILE = _stress_profile(stress_profile_name)
    _WORKER_CAMERA_TIMING_PROFILE_NAME = camera_timing_profile_name
    _WORKER_CAMERA_GEOMETRY_PROFILE_NAME = camera_geometry_profile_name
    _WORKER_TEMPORAL_PHASE_PROFILE_NAME = temporal_phase_profile_name


def _cache_record_worker(
    item: CurriculumWorld,
) -> tuple[bytes, bytes, int, int]:
    if (
        _WORKER_TRACKER_ARGS is None
        or _WORKER_CAMERA_TIMING_PROFILE_NAME is None
        or _WORKER_CAMERA_GEOMETRY_PROFILE_NAME is None
        or _WORKER_TEMPORAL_PHASE_PROFILE_NAME is None
    ):
        raise RuntimeError("synthetic cache worker was not initialized")
    runtime, labels = _runtime_record(
        item,
        tracker_args=_WORKER_TRACKER_ARGS,
        stress_profile=_WORKER_STRESS_PROFILE,
        camera_timing_profile_name=_WORKER_CAMERA_TIMING_PROFILE_NAME,
        camera_geometry_profile_name=_WORKER_CAMERA_GEOMETRY_PROFILE_NAME,
        temporal_phase_profile_name=_WORKER_TEMPORAL_PHASE_PROFILE_NAME,
    )
    return (
        _canonical_line(runtime),
        _canonical_line(labels),
        len(runtime["runtime"]["observations"]),
        len(labels["labels"]["events"]),
    )


def _canonical_line(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")


class _DeterministicJsonlGzip:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.temporary_path = path.with_name(f"{path.name}.tmp")
        self.digest = hashlib.sha256()
        self.records = 0
        self.temporary_path.unlink(missing_ok=True)
        self._raw = self.temporary_path.open("wb")
        self._gzip = gzip.GzipFile(filename="", mode="wb", fileobj=self._raw, mtime=0)

    def write(self, payload: Mapping[str, Any]) -> None:
        self.write_line(_canonical_line(payload))

    def write_line(self, line: bytes) -> None:
        if not line.endswith(b"\n"):
            raise ValueError("JSONL record must end with a newline")
        self.digest.update(line)
        self._gzip.write(line)
        self.records += 1

    def close(self) -> dict[str, Any]:
        self._gzip.close()
        self._raw.close()
        self.temporary_path.replace(self.path)
        return {
            "path": self.path.name,
            "records": self.records,
            "content_sha256": self.digest.hexdigest(),
            "compressed_bytes": self.path.stat().st_size,
        }

    def abort(self) -> None:
        if not self._gzip.closed:
            self._gzip.close()
        if not self._raw.closed:
            self._raw.close()
        self.temporary_path.unlink(missing_ok=True)

    def __enter__(self) -> "_DeterministicJsonlGzip":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()


def write_training_cache(
    *,
    output_dir: Path,
    split: str,
    counts: CurriculumCounts = DEFAULT_COUNTS,
    base_seed: int = 20260916,
    tracker_path: Path = DEFAULT_TRACKER,
    stress_profile_name: str = DEFAULT_STRESS_PROFILE,
    camera_timing_profile_name: str = DEFAULT_CAMERA_TIMING_PROFILE,
    camera_geometry_profile_name: str = DEFAULT_CAMERA_GEOMETRY_PROFILE,
    temporal_phase_profile_name: str = DEFAULT_TEMPORAL_PHASE_PROFILE,
    cache_order_profile_name: str = DEFAULT_CACHE_ORDER_PROFILE,
    workers: int = 1,
    progress_every: int = 0,
) -> dict[str, Any]:
    """Build one split and persist runtime features and labels separately."""

    if not tracker_path.is_file():
        raise FileNotFoundError(tracker_path)
    if workers <= 0:
        raise ValueError("workers must be positive")
    if progress_every < 0:
        raise ValueError("progress_every must be non-negative")
    if camera_timing_profile_name not in CAMERA_TIMING_PROFILES:
        raise ValueError(f"unknown camera timing profile: {camera_timing_profile_name!r}")
    if camera_geometry_profile_name not in CAMERA_GEOMETRY_PROFILES:
        raise ValueError(f"unknown camera geometry profile: {camera_geometry_profile_name!r}")
    if temporal_phase_profile_name not in TEMPORAL_PHASE_PROFILES:
        raise ValueError(f"unknown temporal phase profile: {temporal_phase_profile_name!r}")
    if cache_order_profile_name not in CACHE_ORDER_PROFILES:
        raise ValueError(f"unknown cache order profile: {cache_order_profile_name!r}")
    output_dir.mkdir(parents=True, exist_ok=True)
    items = order_curriculum_for_cache(
        build_curriculum(split=split, counts=counts, base_seed=base_seed),
        profile_name=cache_order_profile_name,
    )
    tracker_args = _tracker_args(tracker_path)
    profile = _stress_profile(stress_profile_name)
    runtime_path = output_dir / "runtime.jsonl.gz"
    labels_path = output_dir / "labels.jsonl.gz"
    runtime_writer = _DeterministicJsonlGzip(runtime_path)
    labels_writer = _DeterministicJsonlGzip(labels_path)
    observation_count = 0
    truth_event_count = 0
    try:
        if workers == 1:
            object_records = iter_cache_records(
                items,
                tracker_args=tracker_args,
                stress_profile=profile,
                camera_timing_profile_name=camera_timing_profile_name,
                camera_geometry_profile_name=camera_geometry_profile_name,
                temporal_phase_profile_name=temporal_phase_profile_name,
            )
            records: Iterator[tuple[bytes, bytes, int, int]] = (
                (
                    _canonical_line(runtime),
                    _canonical_line(labels),
                    len(runtime["runtime"]["observations"]),
                    len(labels["labels"]["events"]),
                )
                for runtime, labels in object_records
            )
            executor = None
        else:
            executor = ProcessPoolExecutor(
                max_workers=workers,
                initializer=_initialize_cache_worker,
                initargs=(
                    str(tracker_path),
                    stress_profile_name,
                    camera_timing_profile_name,
                    camera_geometry_profile_name,
                    temporal_phase_profile_name,
                ),
            )
            records = executor.map(_cache_record_worker, items, chunksize=4)
        for index, (runtime_line, labels_line, observations, truth_events) in enumerate(
            records,
            start=1,
        ):
            runtime_writer.write_line(runtime_line)
            labels_writer.write_line(labels_line)
            observation_count += observations
            truth_event_count += truth_events
            if progress_every and (index % progress_every == 0 or index == len(items)):
                print(
                    f"synthetic cache: {index}/{len(items)} worlds",
                    file=sys.stderr,
                    flush=True,
                )
    except BaseException:
        runtime_writer.abort()
        labels_writer.abort()
        raise
    finally:
        if "executor" in locals() and executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    runtime_info = runtime_writer.close()
    labels_info = labels_writer.close()

    manifest = {
        "schema_version": 3,
        "purpose": "two-camera synthetic passage training cache",
        "split": split,
        "base_seed": int(base_seed),
        "counts": asdict(counts),
        "worlds": len(items),
        "runtime_observations": observation_count,
        "truth_events": truth_event_count,
        "generation_workers": int(workers),
        "runtime_boundary": {
            "camera_roles": ["inside", "outside"],
            "runtime_keys": ["camera_source_timestamps_ms", "fps", "frame_count", "observations"],
            "camera_source_timestamps_per_frame": True,
            "observation_keys": sorted(RUNTIME_OBSERVATION_KEYS),
            "appearance_embeddings": False,
            "synthetic_ids_or_truth": False,
            "forbidden_keys": sorted(FORBIDDEN_RUNTIME_KEYS),
        },
        "label_boundary": {
            "event_truth": True,
            "track_observation_actor_labels": True,
            "track_assignment_method": "production_sfsort_adapter_matched_detector_row_index",
            "synthetic_actor_ids_are_labels_only": True,
        },
        "observation_stress": (
            {"name": "ideal"}
            if profile is None
            else asdict(profile)
        ),
        "camera_timing": CAMERA_TIMING_PROFILES[camera_timing_profile_name],
        "camera_geometry": CAMERA_GEOMETRY_PROFILES[camera_geometry_profile_name],
        "temporal_phase": TEMPORAL_PHASE_PROFILES[temporal_phase_profile_name],
        "cache_order": CACHE_ORDER_PROFILES[cache_order_profile_name],
        "learned_event_contract": {
            "classes": ["no_transfer", "A_to_B", "B_to_A"],
            "fixed_slot_mapping": {"A": "inside", "B": "outside"},
            "product_mapping": {"A_to_B": "exit", "B_to_A": "entry"},
            "note": "entry/exit remain truth/scoring labels; the learned semantic is physical camera transfer",
        },
        "tracker": {
            "path": tracker_path.as_posix(),
            "sha256": _sha256(tracker_path),
            "implementation": "smartcampus.person.sfsort_adapter.SFSORTTracker",
        },
        "files": {
            "runtime": runtime_info,
            "labels": labels_info,
        },
        "rules": [
            "runtime.jsonl.gz contains production-available two-camera observations only",
            "labels.jsonl.gz contains synthetic actor IDs and exact crossing truth",
            "sample_id is a dataset join key and is not a model feature",
            "model inputs must be constructed only from each runtime record's runtime object",
            "camera source timing, camera geometry, and world pre-roll phase are generated from independent salted world seeds",
            "camera source timestamps are preserved on empty frames and do not imply a person detection",
            "runtime records are hash-ordered by sample_id before cross-world camera-contract pairing",
            "synthetic actor-to-local-track assignments are written only to labels.track_observations",
        ],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_temporary_path = output_dir / "manifest.json.tmp"
    manifest_temporary_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest_temporary_path.replace(manifest_path)
    return manifest


def _counts_from_args(args: argparse.Namespace) -> CurriculumCounts:
    counts = DEFAULT_COUNTS.scaled(args.scale)
    values = asdict(counts)
    for key in values:
        value = getattr(args, key)
        if value is not None:
            if key in {"near_jamb_transfer", "inside_edge_entry_transfer"}:
                if value < 0:
                    raise SystemExit("--near-jamb-transfer must be non-negative")
            elif value <= 0:
                raise SystemExit(f"--{key.replace('_', '-')} must be positive")
            values[key] = int(value)
    return CurriculumCounts(**values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--base-seed", type=int, default=20260916)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument(
        "--stress-profile",
        choices=("ideal", "modest", "calibrated_v1", "calibrated_v2"),
        default=DEFAULT_STRESS_PROFILE,
    )
    parser.add_argument(
        "--camera-timing-profile",
        choices=tuple(CAMERA_TIMING_PROFILES),
        default=DEFAULT_CAMERA_TIMING_PROFILE,
    )
    parser.add_argument(
        "--camera-geometry-profile",
        choices=tuple(CAMERA_GEOMETRY_PROFILES),
        default=DEFAULT_CAMERA_GEOMETRY_PROFILE,
    )
    parser.add_argument(
        "--temporal-phase-profile",
        choices=tuple(TEMPORAL_PHASE_PROFILES),
        default=DEFAULT_TEMPORAL_PHASE_PROFILE,
    )
    parser.add_argument(
        "--cache-order-profile",
        choices=tuple(CACHE_ORDER_PROFILES),
        default=DEFAULT_CACHE_ORDER_PROFILE,
    )
    parser.add_argument("--tracker", type=Path, default=DEFAULT_TRACKER)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--ordinary", type=int)
    parser.add_argument("--crowded", type=int)
    parser.add_argument("--mirrored-crowded", dest="mirrored_crowded", type=int)
    parser.add_argument("--reverse-edge-negative", dest="reverse_edge_negative", type=int)
    parser.add_argument("--slow-out-and-back", dest="slow_out_and_back", type=int)
    parser.add_argument("--near-jamb-transfer", dest="near_jamb_transfer", type=int)
    parser.add_argument(
        "--inside-edge-entry-transfer",
        dest="inside_edge_entry_transfer",
        type=int,
    )
    parser.add_argument(
        "--archive-failure-per-pattern",
        dest="archive_failure_per_pattern",
        type=int,
    )
    args = parser.parse_args()
    manifest = write_training_cache(
        output_dir=args.output_dir,
        split=args.split,
        counts=_counts_from_args(args),
        base_seed=args.base_seed,
        tracker_path=args.tracker,
        stress_profile_name=args.stress_profile,
        camera_timing_profile_name=args.camera_timing_profile,
        camera_geometry_profile_name=args.camera_geometry_profile,
        temporal_phase_profile_name=args.temporal_phase_profile,
        cache_order_profile_name=args.cache_order_profile,
        workers=args.workers,
        progress_every=args.progress_every,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
