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
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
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

from .crowded_harness import CrowdedWorld, generate_crowded_detection_stream
from .physical_harness import (
    ObservationStressProfile,
    Scene,
    World,
    _tracker_args,
    calibrated_observation_stress_v1,
    calibrated_observation_stress_v2,
    installed_research_cameras,
    modest_observation_stress,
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
DEFAULT_WORKERS = min(16, max(1, (os.cpu_count() or 2) - 1))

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


def runtime_observations_from_stream(
    detection_stream: Mapping[str, Any],
    *,
    cameras: Mapping[str, Any],
    tracker_args: SimpleNamespace,
) -> list[dict[str, Any]]:
    """Run one synthetic detection stream through production SFSORT.

    Only production-available observation fields are constructed here. The
    synthetic stream's actor arrays are deliberately never read.
    """

    fps = float(detection_stream["fps"])
    frame_period_ms = 1000.0 / fps
    trackers = {
        role: SFSORTTracker(args=tracker_args, frame_rate=round(fps))
        for role in cameras
    }
    observations: list[dict[str, Any]] = []
    for frame_index, frame_payload in enumerate(detection_stream["frames"]):
        timestamp_ms = frame_index * frame_period_ms
        for role, camera in cameras.items():
            detections = np.asarray(frame_payload[role]["rows"], dtype=np.float32)
            tracked = trackers[role].update(detections)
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
                    "camera_role": str(role),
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
    return observations


def _runtime_record(
    item: CurriculumWorld,
    *,
    cameras: Mapping[str, Any],
    tracker_args: SimpleNamespace,
    stress_profile: ObservationStressProfile | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    world = _as_crowded_world(item)
    stream = generate_crowded_detection_stream(
        world,
        cameras=dict(cameras),
        scene=Scene(),
        stress_profile=stress_profile,
    )
    observations = runtime_observations_from_stream(
        stream,
        cameras=cameras,
        tracker_args=tracker_args,
    )
    runtime = {
        "sample_id": world.world_id,
        "runtime": {
            "fps": float(stream["fps"]),
            "frame_count": int(len(stream["frames"])),
            "observations": observations,
        },
    }
    truth = _truth(item.world)
    labels = {
        "sample_id": world.world_id,
        "labels": {
            "events": [
                {
                    "actor_id": str(event.actor_id),
                    "occurrence": int(event.occurrence),
                    "direction": str(event.direction),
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
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    cameras = installed_research_cameras()
    if set(cameras) != {"inside", "outside"}:
        raise RuntimeError(f"passage cache requires exactly inside+outside cameras: {set(cameras)}")
    for item in items:
        yield _runtime_record(
            item,
            cameras=cameras,
            tracker_args=tracker_args,
            stress_profile=stress_profile,
        )


_WORKER_CAMERAS: Mapping[str, Any] | None = None
_WORKER_TRACKER_ARGS: SimpleNamespace | None = None
_WORKER_STRESS_PROFILE: ObservationStressProfile | None = None


def _initialize_cache_worker(tracker_path: str, stress_profile_name: str) -> None:
    global _WORKER_CAMERAS, _WORKER_TRACKER_ARGS, _WORKER_STRESS_PROFILE
    _WORKER_CAMERAS = installed_research_cameras()
    _WORKER_TRACKER_ARGS = _tracker_args(Path(tracker_path))
    _WORKER_STRESS_PROFILE = _stress_profile(stress_profile_name)


def _cache_record_worker(
    item: CurriculumWorld,
) -> tuple[bytes, bytes, int, int]:
    if _WORKER_CAMERAS is None or _WORKER_TRACKER_ARGS is None:
        raise RuntimeError("synthetic cache worker was not initialized")
    runtime, labels = _runtime_record(
        item,
        cameras=_WORKER_CAMERAS,
        tracker_args=_WORKER_TRACKER_ARGS,
        stress_profile=_WORKER_STRESS_PROFILE,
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
    output_dir.mkdir(parents=True, exist_ok=True)
    items = build_curriculum(split=split, counts=counts, base_seed=base_seed)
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
                initargs=(str(tracker_path), stress_profile_name),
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
        "schema_version": 1,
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
            "observation_keys": sorted(RUNTIME_OBSERVATION_KEYS),
            "appearance_embeddings": False,
            "synthetic_ids_or_truth": False,
            "forbidden_keys": sorted(FORBIDDEN_RUNTIME_KEYS),
        },
        "observation_stress": (
            {"name": "ideal"}
            if profile is None
            else asdict(profile)
        ),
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
            if value <= 0:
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
    parser.add_argument("--tracker", type=Path, default=DEFAULT_TRACKER)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--ordinary", type=int)
    parser.add_argument("--crowded", type=int)
    parser.add_argument("--mirrored-crowded", dest="mirrored_crowded", type=int)
    parser.add_argument("--reverse-edge-negative", dest="reverse_edge_negative", type=int)
    parser.add_argument("--slow-out-and-back", dest="slow_out_and_back", type=int)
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
        workers=args.workers,
        progress_every=args.progress_every,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
