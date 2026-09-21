"""Train/evaluate Passage using generated synthetic observations only.

Train bounded local or camera-context baselines and retain a failure ledger.
Model choices are mutable; all fitted weights must have synthetic-only provenance.
Inspect observation and data failures before adding model complexity or heuristics.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
import hashlib
import inspect
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any, Iterable, Mapping, Sequence

from filelock import FileLock
import torch
from torch.nn.utils.rnn import pad_sequence

from smartcampus.passage import track_sequence as track_sequence_module
from smartcampus.passage.track_sequence import (
    DECISION_CONTEXT_DIM,
    DECISION_CONTEXT_FEATURES,
    PassageRoutedTrackGRU,
    PassageTrackGRU,
    TRACK_STEP_DIM,
    TRACK_STEP_FEATURES,
    passage_crossing_prediction,
    pack_decision_context,
    parameter_count,
)
from smartcampus.passage.context_sequence import (
    CONTEXT_FUTURE_SECONDS,
    CONTEXT_HISTORY_SECONDS,
    CONTEXT_SAMPLE_HZ,
    CONTEXT_STEP_DIM,
    CONTEXT_STEP_FEATURES,
    PassageContextGRU,
    build_context_sequence,
    mask_context_sequence,
)
from smartcampus.passage.context_residual import PassageContextResidualGRU

from .worlds import (
    CrowdedWorld,
    Scene,
    World,
    _tracker_args,
    calibrated_observation_stress_v2,
)
from .curriculum import (
    DEFAULT_COUNTS,
    CurriculumCounts,
    CurriculumWorld,
    _truth,
    build_curriculum,
)
from .geometry import (
    CAMERA_GEOMETRY_PROFILE,
    DETECTOR_BOX_PROJECTION_PROFILE,
    recording_constrained_cameras,
)
from .failure_reconstruction import load_family_specs, validate_family_specs
from .motion import MOTION_STRESS_STYLES, NORMAL_MOTION_STYLES
from .metrics import probability_metrics
from .synthetic import (
    SyntheticCadenceProfile,
    SyntheticDetectorArtifactProfile,
    SyntheticPoseProfile,
    SyntheticVisibilityProfile,
    assert_runtime_boundary,
    camera_domain_variants,
    camera_pitch_variants,
    generate_passage_detection_stream,
    passage_detection_frame_count,
    runtime_track_replay,
)
from .runtime_tape import (
    BoundaryPrediction,
    LifecycleWindow,
    RuntimeTape,
    SettledEvent,
    lifecycle_windows,
    predicted_direction,
    settle_boundary_predictions,
)
from .timing import (
    DEFAULT_CAMERA_TIMING_PROFILE,
    DEFAULT_TEMPORAL_PHASE_PROFILE,
    apply_temporal_phase,
    camera_pair_source_skew_ms,
)


DEFAULT_TRACKER = Path("pipeline/src/smartcampus/person/sfsort.yaml")
DEFAULT_SAMPLE_HZ = 10.0
DEFAULT_HISTORY_SECONDS = 5.0
DEFAULT_EVENT_ASSOCIATION_MS = 3_000.0
DEFAULT_EVENT_SETTLEMENT_MS = 3_000.0
DEFAULT_START_OBSERVE_SECONDS = 1.0
DEFAULT_MIN_SEQUENCE_STEPS = 2
DEFAULT_SEED = 917
SUPPORTED_CLASS_WEIGHTING = ("inverse_frequency", "base_prior", "none")
DEFAULT_DATASET_WORKERS = 4
ACTIVE_CAMERA_GEOMETRY_PROFILE = CAMERA_GEOMETRY_PROFILE
DATASET_CACHE_SCHEMA_VERSION = 2
DATASET_CACHE_LOCK_TIMEOUT_SECONDS = 1800
_POSE_FEATURE_INDICES = tuple(
    index for index, name in enumerate(TRACK_STEP_FEATURES) if name.startswith("pose_")
)
PassageModel = (
    PassageTrackGRU
    | PassageRoutedTrackGRU
    | PassageContextGRU
    | PassageContextResidualGRU
)
ContextPassageModel = PassageContextGRU | PassageContextResidualGRU
_REPO_ROOT = Path(__file__).resolve().parents[5]
_DATASET_CACHE_SOURCE_PATHS = (
    "pipeline/src/smartcampus/passage/training/worlds.py",
    "pipeline/src/smartcampus/passage/training/crowd_motion.py",
    "pipeline/src/smartcampus/passage/training/curriculum.py",
    "pipeline/src/smartcampus/passage/training/failure_reconstruction.py",
    "pipeline/src/smartcampus/passage/training/timing.py",
    "pipeline/src/smartcampus/passage/training/geometry.py",
    "pipeline/src/smartcampus/passage/training/synthetic.py",
    "pipeline/src/smartcampus/passage/training/motion.py",
    "pipeline/src/smartcampus/passage/training/runtime_tape.py",
    "pipeline/src/smartcampus/passage/context_sequence.py",
    "pipeline/src/smartcampus/person/sfsort_adapter.py",
    "pipeline/src/smartcampus/person/vendor/sfsort.py",
    "pipeline/src/smartcampus/person/yolo_pose_frame.py",
    "pipeline/validation/experiments/passage_research/physical_harness.py",
    "pipeline/validation/experiments/passage_research/crowded_harness.py",
    "pipeline/validation/experiments/passage_research/synthetic_training_cache.py",
)


@dataclass(slots=True)
class RuntimeDecisionSample:
    """One runtime-eligible decision input with no scorer truth attached."""

    world_id: str
    sample_id: str
    family: str
    camera_role: str
    local_track_id: int
    boundary: str
    evidence_timestamp_ms: float
    window_start_ms: float
    decision_timestamp_ms: float
    decision_frame_index: int
    features: torch.Tensor
    context_features: torch.Tensor


@dataclass(slots=True)
class TrackSample(RuntimeDecisionSample):
    """A runtime decision input that also has unambiguous offline supervision."""

    actor_id: str
    label: int
    crossing_event_ms: float | None
    crossing_direction: str | None


@dataclass(frozen=True, slots=True)
class TruthEvent:
    world_id: str
    family: str
    actor_id: str
    direction: str
    timestamp_ms: float

    @property
    def key(self) -> tuple[str, str, str, float]:
        return (
            self.world_id,
            self.actor_id,
            self.direction,
            round(float(self.timestamp_ms), 6),
        )


@dataclass(slots=True)
class WorldSampleBuild:
    samples: list[TrackSample]
    runtime_samples: list[RuntimeDecisionSample]
    mixed_actor_tracks: int
    insufficient_observation_tracks: int
    ambiguous_scorer_windows: int
    redundant_event_endpoint_labels: int
    conflicting_identical_boundaries: int
    censored_track_ends: int
    missing_terminal_boundaries: int
    observable_event_keys: set[tuple[str, str, str, float]]
    sequence_omitted_event_keys: set[tuple[str, str, str, float]]


@dataclass(slots=True)
class DatasetBuild:
    samples: list[TrackSample]
    runtime_samples: list[RuntimeDecisionSample]
    worlds: int
    mixed_actor_tracks: int
    insufficient_observation_tracks: int
    ambiguous_scorer_windows: int
    redundant_event_endpoint_labels: int
    conflicting_identical_boundaries: int
    censored_track_ends: int
    missing_terminal_boundaries: int
    truth_events: int
    observable_truth_events: int
    sequence_omitted_truth_events: int
    truth_event_rows: tuple[TruthEvent, ...]
    observable_event_keys: frozenset[tuple[str, str, str, float]]
    unobservable_truth_preview: list[dict[str, Any]]
    sequence_omitted_truth_preview: list[dict[str, Any]]


def _zero_curriculum_counts() -> CurriculumCounts:
    return CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        near_jamb_transfer=0,
        inside_edge_entry_transfer=0,
    )


def _merge_dataset_builds(*parts: DatasetBuild) -> DatasetBuild:
    """Combine independently generated synthetic dataset parts without relabeling."""

    truth_rows: dict[tuple[str, str, str, float], TruthEvent] = {}
    observable: set[tuple[str, str, str, float]] = set()
    samples: list[TrackSample] = []
    runtime_samples: list[RuntimeDecisionSample] = []
    for part in parts:
        samples.extend(part.samples)
        runtime_samples.extend(part.runtime_samples)
        observable.update(part.observable_event_keys)
        for row in part.truth_event_rows:
            if row.key in truth_rows:
                raise RuntimeError(f"synthetic dataset parts share truth event key: {row.key}")
            truth_rows[row.key] = row
    return DatasetBuild(
        samples=samples,
        runtime_samples=runtime_samples,
        worlds=sum(part.worlds for part in parts),
        mixed_actor_tracks=sum(part.mixed_actor_tracks for part in parts),
        insufficient_observation_tracks=sum(part.insufficient_observation_tracks for part in parts),
        ambiguous_scorer_windows=sum(part.ambiguous_scorer_windows for part in parts),
        redundant_event_endpoint_labels=sum(part.redundant_event_endpoint_labels for part in parts),
        conflicting_identical_boundaries=sum(part.conflicting_identical_boundaries for part in parts),
        censored_track_ends=sum(part.censored_track_ends for part in parts),
        missing_terminal_boundaries=sum(part.missing_terminal_boundaries for part in parts),
        truth_events=sum(part.truth_events for part in parts),
        observable_truth_events=len(observable),
        sequence_omitted_truth_events=sum(part.sequence_omitted_truth_events for part in parts),
        truth_event_rows=tuple(truth_rows[key] for key in sorted(truth_rows)),
        observable_event_keys=frozenset(observable),
        unobservable_truth_preview=[
            row for part in parts for row in part.unobservable_truth_preview
        ][:30],
        sequence_omitted_truth_preview=[
            row for part in parts for row in part.sequence_omitted_truth_preview
        ][:30],
    )


def _automatic_dataset_cache_path(binding: Mapping[str, Any]) -> Path:
    cache_key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    return _REPO_ROOT / "output" / "passage" / "datasets" / f"{cache_key}.pt"


def _largest_cached_family_prefix(
    *,
    split: str,
    family_specs: Sequence[Mapping[str, Any]],
    family_count: int,
    base_seed: int,
    camera_pitch_sensitivity: bool,
    start_observe_seconds: float = DEFAULT_START_OBSERVE_SECONDS,
) -> int:
    """Find the largest already-cached leading family bundle.

    Reconstruction seeds are keyed by case_id rather than family position, so
    an older leading bundle can be merged with newly appended family shards
    without changing the generated worlds.
    """

    zero_counts = _zero_curriculum_counts()
    for prefix_count in range(len(family_specs), 1, -1):
        binding = _dataset_cache_binding(
            split=split,
            counts=zero_counts,
            base_seed=base_seed,
            tracker_path=DEFAULT_TRACKER,
            camera_pitch_sensitivity=camera_pitch_sensitivity,
            start_observe_seconds=start_observe_seconds,
            family_specs=family_specs[:prefix_count],
            family_count=family_count,
        )
        if _automatic_dataset_cache_path(binding).is_file():
            return prefix_count
    return 0


def _build_or_load_population(
    *,
    cache_path: Path | None,
    split: str,
    counts: CurriculumCounts,
    base_seed: int,
    camera_pitch_sensitivity: bool,
    start_observe_seconds: float = DEFAULT_START_OBSERVE_SECONDS,
    family_specs: Sequence[Mapping[str, Any]],
    family_count: int,
    family_count_overrides: Mapping[str, int] | None = None,
    dataset_workers: int = 1,
) -> tuple[DatasetBuild, dict[str, Any]]:
    """Reuse the base curriculum cache and build only new reconstructed-family deltas."""

    overrides = dict(family_count_overrides or {})
    if any(int(value) < 1 for value in overrides.values()):
        raise ValueError("reconstructed family count overrides must be positive")
    family_ids = {str(spec["case_id"]) for spec in family_specs}
    unknown_overrides = sorted(set(overrides) - family_ids)
    if unknown_overrides:
        raise ValueError(
            "reconstructed family count override references unknown case_id(s): "
            + ", ".join(unknown_overrides)
        )
    if cache_path is not None and overrides:
        raise ValueError(
            "per-family count overrides require automatic reconstruction shard caches"
        )
    if cache_path is not None or not family_specs:
        return _build_or_load_dataset(
            cache_path=cache_path,
            split=split,
            counts=counts,
            base_seed=base_seed,
            camera_pitch_sensitivity=camera_pitch_sensitivity,
            start_observe_seconds=start_observe_seconds,
            family_specs=family_specs,
            family_count=family_count,
            dataset_workers=dataset_workers,
        )
    base, base_receipt = _build_or_load_dataset(
        cache_path=None,
        split=split,
        counts=counts,
        base_seed=base_seed,
        camera_pitch_sensitivity=camera_pitch_sensitivity,
        start_observe_seconds=start_observe_seconds,
        dataset_workers=dataset_workers,
    )
    zero_counts = _zero_curriculum_counts()
    family_parts: list[DatasetBuild] = []
    family_receipts: list[dict[str, Any]] = []
    if overrides:
        for spec in family_specs:
            case_id = str(spec["case_id"])
            resolved_count = int(overrides.get(case_id, family_count))
            shard, receipt = _build_or_load_dataset(
                cache_path=None,
                split=split,
                counts=zero_counts,
                base_seed=base_seed,
                camera_pitch_sensitivity=camera_pitch_sensitivity,
                start_observe_seconds=start_observe_seconds,
                family_specs=(spec,),
                family_count=resolved_count,
                dataset_workers=dataset_workers,
            )
            family_parts.append(shard)
            family_receipts.append(
                {
                    "case_ids": [case_id],
                    "family_count": resolved_count,
                    "cache": receipt,
                }
            )
        return _merge_dataset_builds(base, *family_parts), {
            "mode": "composed_base_plus_reconstruction_shards",
            "base": base_receipt,
            "family_shards": family_receipts,
        }
    prefix_count = _largest_cached_family_prefix(
        split=split,
        family_specs=family_specs,
        family_count=family_count,
        base_seed=base_seed,
        camera_pitch_sensitivity=camera_pitch_sensitivity,
        start_observe_seconds=start_observe_seconds,
    )
    next_index = 0
    if prefix_count:
        prefix_specs = family_specs[:prefix_count]
        prefix, receipt = _build_or_load_dataset(
            cache_path=None,
            split=split,
            counts=zero_counts,
            base_seed=base_seed,
            camera_pitch_sensitivity=camera_pitch_sensitivity,
            start_observe_seconds=start_observe_seconds,
            family_specs=prefix_specs,
            family_count=family_count,
            dataset_workers=dataset_workers,
        )
        family_parts.append(prefix)
        family_receipts.append(
            {
                "case_ids": [str(spec["case_id"]) for spec in prefix_specs],
                "cache": receipt,
            }
        )
        next_index = prefix_count
    for spec in family_specs[next_index:]:
        shard, receipt = _build_or_load_dataset(
            cache_path=None,
            split=split,
            counts=zero_counts,
            base_seed=base_seed,
            camera_pitch_sensitivity=camera_pitch_sensitivity,
            start_observe_seconds=start_observe_seconds,
            family_specs=(spec,),
            family_count=family_count,
            dataset_workers=dataset_workers,
        )
        family_parts.append(shard)
        family_receipts.append(
            {"case_ids": [str(spec["case_id"])], "cache": receipt}
        )
    return _merge_dataset_builds(base, *family_parts), {
        "mode": "composed_base_plus_reconstruction_shards",
        "base": base_receipt,
        "family_shards": family_receipts,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset_cache_binding(
    *,
    split: str,
    counts: CurriculumCounts,
    base_seed: int,
    tracker_path: Path,
    camera_pitch_sensitivity: bool,
    start_observe_seconds: float = DEFAULT_START_OBSERVE_SECONDS,
    family_specs: Sequence[Mapping[str, Any]] = (),
    family_count: int = 100,
) -> dict[str, Any]:
    tracker = tracker_path.resolve()
    source_hashes = {
        relative: _sha256_file(_REPO_ROOT / relative)
        for relative in _DATASET_CACHE_SOURCE_PATHS
    }
    local_contract_source = "\n\n".join(
        inspect.getsource(function)
        for function in (
            _as_crowded_world,
            _destination_role,
            _source_role,
            _boundary_event,
            _redundant_event_endpoint_indices,
            _label_lifecycle_windows,
            samples_for_world,
            build_dataset,
        )
    )
    local_contract_sha256 = hashlib.sha256(
        local_contract_source.encode("utf-8")
    ).hexdigest()
    feature_contract_source = "\n\n".join(
        inspect.getsource(item)
        for item in (
            track_sequence_module.TrackSequenceObservation,
            track_sequence_module._clip,
            track_sequence_module._bbox_geometry,
            track_sequence_module._pose_features,
            track_sequence_module.pack_track_step,
            track_sequence_module.TrackSequenceBuffer,
        )
    )
    feature_contract_sha256 = hashlib.sha256(
        feature_contract_source.encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": DATASET_CACHE_SCHEMA_VERSION,
        "split": str(split),
        "counts": asdict(counts),
        "data_origin": "synthetic_only",
        "reconstructed_families": [
            {"case_id": spec["case_id"], "generator": spec["synthetic_family"]["generator"]}
            for spec in family_specs
        ],
        "family_count": family_count if family_specs else 0,
        "base_seed": int(base_seed),
        "tracker_path": str(tracker),
        "tracker_sha256": _sha256_file(tracker),
        "camera_pitch_sensitivity": bool(camera_pitch_sensitivity),
        "start_observe_seconds": float(start_observe_seconds),
        "camera_geometry_profile": ACTIVE_CAMERA_GEOMETRY_PROFILE,
        "detector_box_projection_profile": DETECTOR_BOX_PROJECTION_PROFILE,
        "pose_profile": asdict(SyntheticPoseProfile()),
        "cadence_profile": asdict(SyntheticCadenceProfile()),
        "detector_artifact_profile": asdict(SyntheticDetectorArtifactProfile()),
        "visibility_profile": asdict(SyntheticVisibilityProfile()),
        "local_dataset_contract_sha256": local_contract_sha256,
        "track_feature_contract": {
            "sha256": feature_contract_sha256,
            "step_dim": int(track_sequence_module.TRACK_STEP_DIM),
            "features": list(track_sequence_module.TRACK_STEP_FEATURES),
            "max_delta_seconds": float(track_sequence_module.MAX_DELTA_SECONDS),
            "keypoint_count": int(track_sequence_module.COCO_KEYPOINT_COUNT),
        },
        "context_feature_contract": {
            "step_dim": CONTEXT_STEP_DIM,
            "features": list(CONTEXT_STEP_FEATURES),
            "sample_hz": CONTEXT_SAMPLE_HZ,
            "history_seconds": CONTEXT_HISTORY_SECONDS,
            "future_seconds": CONTEXT_FUTURE_SECONDS,
        },
        "source_sha256": source_hashes,
    }


def _build_or_load_dataset(
    *,
    cache_path: Path | None,
    split: str,
    counts: CurriculumCounts,
    base_seed: int,
    tracker_path: Path = DEFAULT_TRACKER,
    camera_pitch_sensitivity: bool = False,
    start_observe_seconds: float = DEFAULT_START_OBSERVE_SECONDS,
    family_specs: Sequence[Mapping[str, Any]] = (),
    family_count: int = 100,
    dataset_workers: int = 1,
) -> tuple[DatasetBuild, dict[str, Any]]:
    validate_family_specs(family_specs)
    binding = _dataset_cache_binding(
        split=split,
        counts=counts,
        base_seed=base_seed,
        tracker_path=tracker_path,
        camera_pitch_sensitivity=camera_pitch_sensitivity,
        start_observe_seconds=start_observe_seconds,
        family_specs=family_specs,
        family_count=family_count,
    )
    if cache_path is None:
        cache_path = _automatic_dataset_cache_path(binding)
    def load_existing() -> tuple[DatasetBuild, dict[str, Any]] | None:
        if not cache_path.is_file():
            return None
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping):
            raise RuntimeError(f"dataset cache is not a mapping: {cache_path}")
        if payload.get("schema_version") != DATASET_CACHE_SCHEMA_VERSION:
            raise RuntimeError(f"dataset cache schema mismatch: {cache_path}")
        if payload.get("binding") != binding:
            raise RuntimeError(
                f"dataset cache binding mismatch; rebuild or choose a new path: {cache_path}"
            )
        dataset = payload.get("dataset")
        if not isinstance(dataset, DatasetBuild):
            raise RuntimeError(f"dataset cache payload is invalid: {cache_path}")
        return dataset, {
            "path": str(cache_path),
            "loaded": True,
            "sha256": _sha256_file(cache_path),
        }

    cached = load_existing()
    if cached is not None:
        return cached

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = cache_path.with_suffix(cache_path.suffix + ".lock")
    with FileLock(str(lock_path), timeout=DATASET_CACHE_LOCK_TIMEOUT_SECONDS):
        # Another process may have generated this deterministic population while
        # we waited. Re-check before spending minutes rebuilding it.
        cached = load_existing()
        if cached is not None:
            return cached

        dataset = build_dataset(
            split=split,
            counts=counts,
            base_seed=base_seed,
            tracker_path=tracker_path,
            camera_pitch_sensitivity=camera_pitch_sensitivity,
            start_observe_seconds=start_observe_seconds,
            family_specs=family_specs,
            family_count=family_count,
            dataset_workers=dataset_workers,
        )
        with tempfile.NamedTemporaryFile(
            prefix=cache_path.name + ".",
            suffix=".tmp",
            dir=cache_path.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        try:
            torch.save(
                {
                    "schema_version": DATASET_CACHE_SCHEMA_VERSION,
                    "binding": binding,
                    "dataset": dataset,
                },
                temporary,
            )
            temporary.replace(cache_path)
        finally:
            temporary.unlink(missing_ok=True)
        return dataset, {
            "path": str(cache_path),
            "loaded": False,
            "sha256": _sha256_file(cache_path),
        }


def _as_crowded_world(item: CurriculumWorld) -> CrowdedWorld:
    world = item.world
    if isinstance(world, CrowdedWorld):
        return world
    if isinstance(world, World):
        return CrowdedWorld(
            world_id=world.world_id,
            split=world.split,
            seed=world.seed,
            pattern="ordinary",  # type: ignore[arg-type]
            actors=(world.actor,),
        )
    raise TypeError(f"unsupported synthetic world type: {type(world)!r}")


def _destination_role(direction: str) -> str:
    if direction == "entry":
        return "inside"
    if direction == "exit":
        return "outside"
    raise ValueError(f"unsupported passage direction: {direction!r}")


def _source_role(direction: str) -> str:
    if direction == "entry":
        return "outside"
    if direction == "exit":
        return "inside"
    raise ValueError(f"unsupported passage direction: {direction!r}")


def _predicted_direction(*, camera_role: str, boundary: str) -> str:
    return str(predicted_direction(camera_role=camera_role, boundary=boundary))  # type: ignore[arg-type]


def _boundary_event(
    events: Sequence[tuple[str, float]],
    *,
    camera_role: str,
    boundary: str,
    boundary_timestamp_ms: float,
    decision_timestamp_ms: float,
    max_event_distance_ms: float,
) -> tuple[str, float] | None:
    """Associate scorer truth with one already-built runtime lifecycle window."""

    candidates: list[tuple[float, str, float]] = []
    for direction, event_ms_raw in events:
        event_ms = float(event_ms_raw)
        if boundary == "start":
            if _destination_role(direction) != camera_role or event_ms > decision_timestamp_ms:
                continue
        elif boundary == "end":
            if _source_role(direction) != camera_role:
                continue
        else:
            raise ValueError(f"unsupported lifecycle boundary: {boundary!r}")
        distance = abs(event_ms - boundary_timestamp_ms)
        if distance <= max_event_distance_ms:
            candidates.append((distance, str(direction), event_ms))
    if not candidates:
        return None
    _distance, direction, event_ms = min(candidates, key=lambda item: item[0])
    return direction, event_ms


def _scorer_sources(label: Mapping[str, Any]) -> tuple[str, ...]:
    actor_ids = label.get("actor_ids")
    if isinstance(actor_ids, Sequence) and not isinstance(actor_ids, (str, bytes)):
        return tuple(sorted({str(value) for value in actor_ids if value is not None}))
    actor_id = label.get("actor_id")
    return () if actor_id is None else (str(actor_id),)


def _redundant_event_endpoint_indices(samples: Sequence[TrackSample]) -> set[int]:
    """Find extra same-event endpoint witnesses that should not enter the loss.

    Fragmented camera-local tracks remain separate runtime inputs. Offline actor
    truth may identify that several fragments belong to the same physical event,
    but that hidden fact cannot make one observable fragment ``crossing`` and a
    nearly equivalent fragment ``no_crossing`` merely because one must "own" the
    event. Keep the closest witness as the supervised target and exclude the
    redundant witnesses from the loss. They remain runtime-eligible so event
    scoring still exposes duplicate or ambiguous predictions.
    """

    groups: dict[tuple[str, str, str, float, str], list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        if (
            sample.label != 1
            or sample.crossing_direction is None
            or sample.crossing_event_ms is None
        ):
            continue
        endpoint = "source" if sample.boundary == "end" else "destination"
        groups[
            (
                sample.world_id,
                sample.actor_id,
                sample.crossing_direction,
                round(float(sample.crossing_event_ms), 6),
                endpoint,
            )
        ].append(index)

    redundant: set[int] = set()
    for indices in groups.values():
        if len(indices) <= 1:
            continue
        winner = min(
            indices,
            key=lambda index: (
                abs(
                    samples[index].evidence_timestamp_ms
                    - float(samples[index].crossing_event_ms)
                ),
                samples[index].decision_timestamp_ms,
                samples[index].sample_id,
            ),
        )
        for index in indices:
            if index == winner:
                continue
            redundant.add(index)
    return redundant


def _label_lifecycle_windows(
    windows: Sequence[LifecycleWindow],
    scorer_labels: Sequence[Mapping[str, Any]],
    *,
    tape: RuntimeTape | None = None,
    world_id: str,
    family: str,
    events_by_actor: Mapping[str, Sequence[tuple[str, float]]],
    event_association_ms: float,
    lifecycle_counters: Mapping[str, int],
) -> WorldSampleBuild:
    """Attach offline truth only after causal windows are finalized."""

    runtime_tape = RuntimeTape(()) if tape is None else tape
    context_by_evidence_id = {
        window.evidence_id: build_context_sequence(runtime_tape, window) for window in windows
    }

    sources_by_key: dict[tuple[str, int, int], tuple[str, ...]] = {}
    actors_by_track: dict[tuple[str, int], set[str]] = defaultdict(set)
    for label in scorer_labels:
        key = (
            str(label["slot_id"]),
            int(label["local_track_id"]),
            int(label["frame_index"]),
        )
        sources = _scorer_sources(label)
        sources_by_key[key] = sources
        actors_by_track[(key[0], key[1])].update(sources)

    runtime_samples = [
        RuntimeDecisionSample(
            world_id=world_id,
            sample_id=f"{world_id}:{window.evidence_id}",
            family=family,
            camera_role=window.camera_role,
            local_track_id=window.local_track_id,
            boundary=window.boundary,
            evidence_timestamp_ms=window.evidence_timestamp_ms,
            window_start_ms=window.window_start_ms,
            decision_timestamp_ms=window.decision_timestamp_ms,
            decision_frame_index=window.decision_frame_index,
            features=window.features,
            context_features=context_by_evidence_id[window.evidence_id],
        )
        for window in windows
    ]
    candidates: list[TrackSample] = []
    ambiguous_scorer_windows = 0
    for window in windows:
        sources = sources_by_key.get(
            (window.slot_id, window.local_track_id, window.evidence_frame_index),
            (),
        )
        if len(sources) != 1:
            ambiguous_scorer_windows += 1
            continue
        actor_id = sources[0]
        matched = _boundary_event(
            events_by_actor.get(actor_id, ()),
            camera_role=window.camera_role,
            boundary=window.boundary,
            boundary_timestamp_ms=window.evidence_timestamp_ms,
            decision_timestamp_ms=window.decision_timestamp_ms,
            max_event_distance_ms=event_association_ms,
        )
        direction = None if matched is None else matched[0]
        event_ms = None if matched is None else matched[1]
        candidates.append(
            TrackSample(
                world_id=world_id,
                sample_id=f"{world_id}:{window.evidence_id}",
                family=family,
                camera_role=window.camera_role,
                local_track_id=window.local_track_id,
                actor_id=actor_id,
                boundary=window.boundary,
                label=int(matched is not None),
                evidence_timestamp_ms=window.evidence_timestamp_ms,
                window_start_ms=window.window_start_ms,
                decision_timestamp_ms=window.decision_timestamp_ms,
                decision_frame_index=window.decision_frame_index,
                crossing_event_ms=event_ms,
                crossing_direction=direction,
                features=window.features,
                context_features=context_by_evidence_id[window.evidence_id],
            )
        )

    redundant_indices = _redundant_event_endpoint_indices(candidates)
    redundant_event_endpoint_labels = len(redundant_indices)
    observable_event_keys = {
        (
            sample.world_id,
            sample.actor_id,
            str(sample.crossing_direction),
            round(float(sample.crossing_event_ms), 6),
        )
        for sample in candidates
        if sample.label == 1 and sample.crossing_event_ms is not None
    }

    # An identical observation sequence with the same lifecycle context cannot
    # legitimately be taught two opposite labels. Start and end are distinct
    # causal decisions and are represented explicitly by the classifier head.
    conflict_indices: set[int] = set()
    conflicting_identical_boundaries = 0
    by_track: dict[tuple[str, int, str], list[int]] = defaultdict(list)
    for index, sample in enumerate(candidates):
        by_track[(sample.camera_role, sample.local_track_id, sample.boundary)].append(index)
    for indices in by_track.values():
        for left_pos, left_index in enumerate(indices):
            for right_index in indices[left_pos + 1 :]:
                left = candidates[left_index]
                right = candidates[right_index]
                if (
                    left.features.shape == right.features.shape
                    and torch.equal(left.features, right.features)
                    and left.context_features.shape == right.context_features.shape
                    and torch.equal(left.context_features, right.context_features)
                    and left.label != right.label
                ):
                    conflict_indices.update((left_index, right_index))
                    conflicting_identical_boundaries += 1

    sequence_omitted_event_keys = {
        (
            sample.world_id,
            sample.actor_id,
            str(sample.crossing_direction),
            round(float(sample.crossing_event_ms), 6),
        )
        for index, sample in enumerate(candidates)
        if index in conflict_indices and sample.crossing_event_ms is not None
    }
    drop_indices = redundant_indices | conflict_indices
    samples = [
        sample for index, sample in enumerate(candidates) if index not in drop_indices
    ]
    return WorldSampleBuild(
        samples=samples,
        runtime_samples=runtime_samples,
        mixed_actor_tracks=sum(len(actors) > 1 for actors in actors_by_track.values()),
        insufficient_observation_tracks=int(lifecycle_counters.get("tracks_without_windows", 0)),
        ambiguous_scorer_windows=ambiguous_scorer_windows,
        redundant_event_endpoint_labels=redundant_event_endpoint_labels,
        conflicting_identical_boundaries=conflicting_identical_boundaries,
        censored_track_ends=int(lifecycle_counters.get("censored_end", 0)),
        missing_terminal_boundaries=int(lifecycle_counters.get("missing_terminal_boundary", 0)),
        observable_event_keys=observable_event_keys,
        sequence_omitted_event_keys=sequence_omitted_event_keys,
    )


def samples_for_world(
    item: CurriculumWorld,
    *,
    tracker_path: Path = DEFAULT_TRACKER,
    sample_hz: float = DEFAULT_SAMPLE_HZ,
    history_seconds: float = DEFAULT_HISTORY_SECONDS,
    event_association_ms: float = DEFAULT_EVENT_ASSOCIATION_MS,
    start_observe_seconds: float = DEFAULT_START_OBSERVE_SECONDS,
    min_sequence_steps: int = DEFAULT_MIN_SEQUENCE_STEPS,
    pose_profile: SyntheticPoseProfile | None = None,
    cadence_profile: SyntheticCadenceProfile | None = None,
    detector_artifact_profile: SyntheticDetectorArtifactProfile | None = None,
    camera_pitch_sensitivity: bool = False,
    retire_tracks: bool = True,
    include_pose: bool = True,
) -> WorldSampleBuild:
    """Build samples from one synthetic world through the shared runtime tape."""

    prepared = apply_temporal_phase(item, profile_name=DEFAULT_TEMPORAL_PHASE_PROFILE)
    world = _as_crowded_world(prepared)
    options = item.observation_options or {}
    styles = {style.name: style for style in (*MOTION_STRESS_STYLES, *NORMAL_MOTION_STYLES)}
    cameras = recording_constrained_cameras()
    if camera_pitch_sensitivity:
        cameras = camera_pitch_variants(cameras, world_seed=world.seed)
    cameras = camera_domain_variants(cameras, options.get("camera", {}), world_seed=world.seed)
    fps = float(options.get("fps", 30.0))
    pair_skew = camera_pair_source_skew_ms(
        world_seed=world.seed,
        frame_count=passage_detection_frame_count(world, fps=fps),
        fps=fps,
        profile_name=DEFAULT_CAMERA_TIMING_PROFILE,
    )
    stream = generate_passage_detection_stream(
        world,
        cameras=dict(cameras),
        scene=Scene(),
        fps=fps,
        stress_profile=replace(calibrated_observation_stress_v2(), **options.get("detector", {})),
        pair_source_skew_ms=pair_skew,
        motion_styles={actor_id: styles[name] for actor_id, name in options.get("motion_styles", {}).items()} or None,
        visibility_profile=SyntheticVisibilityProfile(**options.get("visibility", {})),
    )
    tape, labels = runtime_track_replay(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(tracker_path),
        scene=Scene(),
        pose_profile=pose_profile or SyntheticPoseProfile(**options.get("pose", {})),
        cadence_profile=cadence_profile or SyntheticCadenceProfile(**options.get("cadence", {})),
        detector_artifact_profile=detector_artifact_profile or SyntheticDetectorArtifactProfile(**options.get("detector_artifacts", {})),
        visibility_profile=SyntheticVisibilityProfile(**options.get("visibility", {})),
        retire_tracks=retire_tracks,
        include_pose=include_pose,
    )
    assert_runtime_boundary(tape.observations)
    if len(tape.observations) != len(labels):
        raise RuntimeError("runtime observations and synthetic labels are not aligned")
    for observation, label in zip(tape.observations, labels, strict=True):
        observation_key = (
            str(observation["slot_id"]),
            int(observation["local_track_id"]),
            int(observation["frame_index"]),
        )
        label_key = (
            str(label["slot_id"]),
            int(label["local_track_id"]),
            int(label["frame_index"]),
        )
        if observation_key != label_key:
            raise RuntimeError("runtime/label tracker observation alignment changed")

    windows, lifecycle_counters = lifecycle_windows(
        tape,
        sample_hz=sample_hz,
        history_seconds=history_seconds,
        start_observe_seconds=start_observe_seconds,
        min_sequence_steps=min_sequence_steps,
    )
    truth_by_actor: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for event in _truth(prepared.world):
        truth_by_actor[str(event.actor_id)].append(
            (str(event.direction), float(event.timestamp_ms))
        )
    return _label_lifecycle_windows(
        windows,
        labels,
        tape=tape,
        world_id=world.world_id,
        family=item.family,
        events_by_actor=truth_by_actor,
        event_association_ms=event_association_ms,
        lifecycle_counters=lifecycle_counters,
    )


def build_dataset(
    *,
    split: str,
    counts: CurriculumCounts,
    base_seed: int,
    tracker_path: Path = DEFAULT_TRACKER,
    camera_pitch_sensitivity: bool = False,
    start_observe_seconds: float = DEFAULT_START_OBSERVE_SECONDS,
    family_specs: Sequence[Mapping[str, Any]] = (),
    family_count: int = 100,
    dataset_workers: int = 1,
) -> DatasetBuild:
    if dataset_workers < 1:
        raise ValueError("dataset_workers must be positive")
    items = build_curriculum(split=split, counts=counts, base_seed=base_seed,
                             family_specs=family_specs, family_count=family_count)
    samples: list[TrackSample] = []
    runtime_samples: list[RuntimeDecisionSample] = []
    mixed_actor_tracks = 0
    insufficient_observation_tracks = 0
    ambiguous_scorer_windows = 0
    redundant_event_endpoint_labels = 0
    conflicting_identical_boundaries = 0
    censored_track_ends = 0
    missing_terminal_boundaries = 0
    observable_event_keys: set[tuple[str, str, str, float]] = set()
    sequence_omitted_event_keys: set[tuple[str, str, str, float]] = set()
    truth_event_rows: dict[tuple[str, str, str, float], TruthEvent] = {}
    worker = partial(
        samples_for_world,
        tracker_path=tracker_path,
        camera_pitch_sensitivity=camera_pitch_sensitivity,
        start_observe_seconds=start_observe_seconds,
    )
    executor: ProcessPoolExecutor | None = None
    if dataset_workers > 1 and len(items) > 1:
        executor = ProcessPoolExecutor(max_workers=dataset_workers)
        world_builds: Iterable[WorldSampleBuild] = executor.map(worker, items, chunksize=1)
    else:
        world_builds = map(worker, items)
    try:
        for item, world_build in zip(items, world_builds, strict=True):
            prepared = apply_temporal_phase(item, profile_name=DEFAULT_TEMPORAL_PHASE_PROFILE)
            for event in _truth(prepared.world):
                truth_event = TruthEvent(
                    world_id=str(prepared.world.world_id),
                    family=item.family,
                    actor_id=str(event.actor_id),
                    direction=str(event.direction),
                    timestamp_ms=float(event.timestamp_ms),
                )
                truth_event_rows[truth_event.key] = truth_event
            samples.extend(world_build.samples)
            runtime_samples.extend(world_build.runtime_samples)
            mixed_actor_tracks += world_build.mixed_actor_tracks
            insufficient_observation_tracks += world_build.insufficient_observation_tracks
            ambiguous_scorer_windows += world_build.ambiguous_scorer_windows
            redundant_event_endpoint_labels += world_build.redundant_event_endpoint_labels
            conflicting_identical_boundaries += world_build.conflicting_identical_boundaries
            censored_track_ends += world_build.censored_track_ends
            missing_terminal_boundaries += world_build.missing_terminal_boundaries
            observable_event_keys.update(world_build.observable_event_keys)
            sequence_omitted_event_keys.update(world_build.sequence_omitted_event_keys)
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    unobservable_truth_preview = [
        {
            "world_id": truth_event_rows[key].world_id,
            "family": truth_event_rows[key].family,
            "actor_id": truth_event_rows[key].actor_id,
            "direction": truth_event_rows[key].direction,
            "timestamp_ms": truth_event_rows[key].timestamp_ms,
        }
        for key in sorted(truth_event_rows)
        if key not in observable_event_keys
    ][:30]
    sequence_omitted_truth_preview = [
        {
            "world_id": truth_event_rows[key].world_id,
            "family": truth_event_rows[key].family,
            "actor_id": truth_event_rows[key].actor_id,
            "direction": truth_event_rows[key].direction,
            "timestamp_ms": truth_event_rows[key].timestamp_ms,
            "reason": "identical_numeric_boundary_conflict",
        }
        for key in sorted(sequence_omitted_event_keys)
        if key in truth_event_rows
    ][:30]
    return DatasetBuild(
        samples=samples,
        runtime_samples=runtime_samples,
        worlds=len(items),
        mixed_actor_tracks=mixed_actor_tracks,
        insufficient_observation_tracks=insufficient_observation_tracks,
        ambiguous_scorer_windows=ambiguous_scorer_windows,
        redundant_event_endpoint_labels=redundant_event_endpoint_labels,
        conflicting_identical_boundaries=conflicting_identical_boundaries,
        censored_track_ends=censored_track_ends,
        missing_terminal_boundaries=missing_terminal_boundaries,
        truth_events=len(truth_event_rows),
        observable_truth_events=len(observable_event_keys),
        sequence_omitted_truth_events=len(sequence_omitted_event_keys),
        truth_event_rows=tuple(truth_event_rows[key] for key in sorted(truth_event_rows)),
        observable_event_keys=frozenset(observable_event_keys),
        unobservable_truth_preview=unobservable_truth_preview,
        sequence_omitted_truth_preview=sequence_omitted_truth_preview,
    )


def _batches(
    samples: Sequence[RuntimeDecisionSample],
    *,
    batch_size: int,
    shuffle_seed: int | None,
) -> Iterable[list[RuntimeDecisionSample]]:
    pool: Sequence[RuntimeDecisionSample]
    if shuffle_seed is None:
        pool = samples
    else:
        # Derive one deterministic epoch key per sample instead of shuffling an
        # N-length index vector.  Adding a reconstruction sample can then only
        # insert into the existing order; it does not globally permute every old
        # sample merely because N changed.  This makes curriculum deltas much
        # easier to attribute while preserving deterministic shuffled epochs.
        def epoch_key(sample: RuntimeDecisionSample) -> tuple[bytes, str]:
            digest = hashlib.blake2b(
                f"{shuffle_seed}\0{sample.sample_id}".encode("utf-8"),
                digest_size=16,
            ).digest()
            return digest, sample.sample_id

        pool = sorted(samples, key=epoch_key)
    for start in range(0, len(pool), batch_size):
        yield list(pool[start : start + batch_size])


def _collate_inputs(
    batch: Sequence[RuntimeDecisionSample],
    *,
    device: torch.device,
    pose_dropout_mask: Sequence[bool] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sequences = [sample.features for sample in batch]
    lengths = torch.tensor([sequence.shape[0] for sequence in sequences], dtype=torch.long)
    padded = pad_sequence(sequences, batch_first=True).to(device)
    if pose_dropout_mask is not None:
        if len(pose_dropout_mask) != len(batch):
            raise ValueError("pose dropout mask must contain one value per batch item")
        pose_indices = torch.tensor(
            _POSE_FEATURE_INDICES,
            dtype=torch.long,
            device=device,
        )
        for batch_index, drop_pose in enumerate(pose_dropout_mask):
            if drop_pose:
                padded[batch_index].index_fill_(1, pose_indices, 0.0)
    decision_context = torch.tensor(
        [pack_decision_context(sample.boundary) for sample in batch],
        dtype=torch.float32,
        device=device,
    )
    return padded, lengths, decision_context


def _collate(
    batch: Sequence[TrackSample],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    padded, lengths, decision_context = _collate_inputs(batch, device=device)
    labels = torch.tensor([sample.label for sample in batch], dtype=torch.long, device=device)
    return padded, lengths, decision_context, labels


def _model_logits(
    model: PassageModel,
    batch: Sequence[RuntimeDecisionSample],
    *,
    device: torch.device,
    pose_dropout_mask: Sequence[bool] | None = None,
) -> torch.Tensor:
    padded, lengths, decision_context = _collate_inputs(
        batch,
        device=device,
        pose_dropout_mask=pose_dropout_mask,
    )
    if isinstance(model, (PassageContextGRU, PassageContextResidualGRU)):
        contexts = [
            mask_context_sequence(
                sample.context_features,
                target_camera_role=sample.camera_role,
                mode=model.context_mode,
            )
            for sample in batch
        ]
        context_lengths = torch.tensor(
            [context.shape[0] for context in contexts], dtype=torch.long
        )
        context_padded = pad_sequence(contexts, batch_first=True).to(device)
        return model(
            padded,
            lengths,
            decision_context=decision_context,
            context_sequences=context_padded,
            context_lengths=context_lengths,
        )
    return model(padded, lengths, decision_context=decision_context)


def _training_pose_dropout_mask(
    batch: Sequence[TrackSample],
    *,
    probability: float,
    seed: int,
    epoch: int,
) -> list[bool] | None:
    """Deterministically drop the full pose modality without consulting labels.

    The hash uses only the training seed, epoch, and stable sample id. Family,
    boundary, and truth are deliberately not inputs, preventing augmentation
    policy from becoming another synthetic label cue.
    """

    if not 0.0 <= probability <= 1.0:
        raise ValueError("pose modality dropout probability must be within [0, 1]")
    if probability == 0.0:
        return None
    threshold = int(probability * (1 << 64))
    return [
        int.from_bytes(
            hashlib.sha256(f"{seed}:{epoch}:{sample.sample_id}".encode()).digest()[:8],
            "big",
        )
        < threshold
        for sample in batch
    ]


def _predict_runtime(
    model: PassageModel,
    samples: Sequence[RuntimeDecisionSample],
    *,
    device: torch.device,
    batch_size: int,
) -> list[tuple[RuntimeDecisionSample, int]]:
    """Predict every runtime-eligible decision before consulting scorer truth."""

    model.eval()
    predicted_rows: list[tuple[RuntimeDecisionSample, int]] = []
    with torch.inference_mode():
        for batch in _batches(samples, batch_size=batch_size, shuffle_seed=None):
            probabilities = torch.softmax(
                _model_logits(model, batch, device=device),
                dim=-1,
            )[:, 1].cpu().tolist()
            predicted_rows.extend(
                (
                    sample,
                    passage_crossing_prediction(
                        model,
                        probability,
                        camera_role=sample.camera_role,
                        boundary=sample.boundary,
                    ),
                )
                for sample, probability in zip(batch, probabilities, strict=True)
            )
    return predicted_rows


def _sample_metrics(
    model: PassageModel,
    samples: Sequence[TrackSample],
    *,
    device: torch.device,
    batch_size: int,
) -> tuple[dict[str, Any], list[tuple[TrackSample, int]]]:
    model.eval()
    tp = fp = tn = fn = 0
    failures: list[dict[str, Any]] = []
    false_positive_preview: list[dict[str, Any]] = []
    false_negative_preview: list[dict[str, Any]] = []
    family_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    )
    boundary_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    )
    family_boundary_counts: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0})
    )
    predicted_rows: list[tuple[TrackSample, int]] = []
    all_probabilities: list[float] = []
    all_labels: list[int] = []
    with torch.inference_mode():
        for batch in _batches(samples, batch_size=batch_size, shuffle_seed=None):
            labels = torch.tensor(
                [sample.label for sample in batch], dtype=torch.long, device=device
            )
            logits = _model_logits(model, batch, device=device)
            probabilities = torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
            truth = labels.cpu().tolist()
            all_probabilities.extend(probabilities)
            all_labels.extend(truth)
            for sample, expected, probability in zip(batch, truth, probabilities, strict=True):
                predicted = passage_crossing_prediction(
                    model,
                    probability,
                    camera_role=sample.camera_role,
                    boundary=sample.boundary,
                )
                predicted_rows.append((sample, int(predicted)))
                key = (
                    "tp" if expected == 1 and predicted == 1 else
                    "fp" if expected == 0 and predicted == 1 else
                    "fn" if expected == 1 and predicted == 0 else
                    "tn"
                )
                if key == "tp":
                    tp += 1
                elif key == "fp":
                    fp += 1
                elif key == "fn":
                    fn += 1
                else:
                    tn += 1
                family_counts[sample.family][key] += 1
                boundary_counts[sample.boundary][key] += 1
                family_boundary_counts[sample.family][sample.boundary][key] += 1
                if predicted != expected:
                    receipt = {
                        "sample_id": sample.sample_id,
                        "family": sample.family,
                        "camera_role": sample.camera_role,
                        "boundary": sample.boundary,
                        "local_track_id": sample.local_track_id,
                        "label": PassageTrackGRU.CLASS_NAMES[expected],
                        "prediction": PassageTrackGRU.CLASS_NAMES[predicted],
                        "crossing_probability": probability,
                        "sequence_steps": int(sample.features.shape[0]),
                        "window_start_ms": sample.window_start_ms,
                        "decision_timestamp_ms": sample.decision_timestamp_ms,
                        "decision_frame_index": sample.decision_frame_index,
                        "crossing_event_ms": sample.crossing_event_ms,
                        "event_age_ms": (
                            None
                            if sample.crossing_event_ms is None
                            else sample.decision_timestamp_ms - sample.crossing_event_ms
                        ),
                    }
                    failures.append(receipt)
                    preview = false_positive_preview if key == "fp" else false_negative_preview
                    if len(preview) < 20:
                        preview.append(receipt)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / max(1, tp + fp + tn + fn)
    return {
        "samples": tp + fp + tn + fn,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "by_family": {family: dict(counts) for family, counts in sorted(family_counts.items())},
        "by_boundary": {
            boundary: dict(counts) for boundary, counts in sorted(boundary_counts.items())
        },
        "by_family_boundary": {
            family: {
                boundary: dict(counts)
                for boundary, counts in sorted(boundaries.items())
            }
            for family, boundaries in sorted(family_boundary_counts.items())
        },
        "false_positive_preview": false_positive_preview,
        "false_negative_preview": false_negative_preview,
        "failure_preview": failures[:20],
        "failures": failures,
        "calibration": probability_metrics(all_probabilities, all_labels),
    }, predicted_rows


def _quantile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = int(round((len(ordered) - 1) * fraction))
    return ordered[max(0, min(index, len(ordered) - 1))]


def _event_truth_distance(event: SettledEvent, truth: TruthEvent) -> float | None:
    if event.stream_id != truth.world_id or event.direction != truth.direction:
        return None
    if not event.evidence_timestamps_ms:
        return None
    return min(
        abs(float(timestamp_ms) - float(truth.timestamp_ms))
        for timestamp_ms in event.evidence_timestamps_ms
    )


def _settle_predictions_by_stream(
    predictions: Sequence[BoundaryPrediction],
    *,
    settle_ms: float,
) -> tuple[SettledEvent, ...]:
    """Settle independent streams separately, then restore global event order.

    The live settler's compatibility contract already requires equal stream IDs,
    so evidence from different synthetic worlds can never interact. Grouping here
    avoids making the runtime-safe settler carry hundreds of unrelated worlds in
    one pending list during offline evaluation.
    """

    by_stream: dict[str, list[BoundaryPrediction]] = defaultdict(list)
    for prediction in predictions:
        by_stream[prediction.stream_id].append(prediction)
    events = [
        event
        for stream_id in sorted(by_stream)
        for event in settle_boundary_predictions(by_stream[stream_id], settle_ms=settle_ms)
    ]
    events.sort(
        key=lambda event: (
            event.emitted_at_ms,
            event.stream_id,
            event.direction,
            event.evidence_ids,
        )
    )
    return tuple(events)


def _match_events_to_truth(
    events: Sequence[SettledEvent],
    truth_events: Sequence[TruthEvent],
    *,
    event_association_ms: float,
) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    """Return the existing deterministic anonymous event/truth assignment."""

    truth_by_stream_direction: dict[tuple[str, str], list[tuple[int, TruthEvent]]] = defaultdict(list)
    for truth_index, truth in enumerate(truth_events):
        truth_by_stream_direction[(truth.world_id, truth.direction)].append((truth_index, truth))

    candidate_matches: list[tuple[float, float, int, int]] = []
    for event_index, event in enumerate(events):
        for truth_index, truth in truth_by_stream_direction.get(
            (event.stream_id, event.direction), ()
        ):
            distance = _event_truth_distance(event, truth)
            if distance is None or distance > event_association_ms:
                continue
            candidate_matches.append(
                (
                    distance,
                    abs(float(event.emitted_at_ms) - float(truth.timestamp_ms)),
                    event_index,
                    truth_index,
                )
            )

    selected_pairs: list[tuple[int, int]] = []
    matched_events: set[int] = set()
    matched_truth: set[int] = set()
    for _distance, _latency_distance, event_index, truth_index in sorted(candidate_matches):
        if event_index in matched_events or truth_index in matched_truth:
            continue
        matched_events.add(event_index)
        matched_truth.add(truth_index)
        selected_pairs.append((event_index, truth_index))
    return selected_pairs, matched_events, matched_truth


def _event_metrics(
    predicted_rows: Sequence[tuple[RuntimeDecisionSample, int]],
    *,
    truth_events: Sequence[TruthEvent] | None = None,
    observable_event_keys: frozenset[tuple[str, str, str, float]] | set[tuple[str, str, str, float]] | None = None,
    event_association_ms: float = DEFAULT_EVENT_ASSOCIATION_MS,
    settlement_ms: float = DEFAULT_EVENT_SETTLEMENT_MS,
) -> dict[str, Any]:
    """Settle anonymous runtime evidence first, then compare events to truth."""

    sample_by_id = {sample.sample_id: sample for sample, _predicted in predicted_rows}
    predictions = [
        BoundaryPrediction(
            stream_id=sample.world_id,
            evidence_id=sample.sample_id,
            camera_role=sample.camera_role,
            local_track_id=sample.local_track_id,
            boundary=sample.boundary,  # type: ignore[arg-type]
            evidence_timestamp_ms=sample.evidence_timestamp_ms,
            decision_timestamp_ms=sample.decision_timestamp_ms,
        )
        for sample, predicted in predicted_rows
        if predicted == 1
    ]
    events = _settle_predictions_by_stream(predictions, settle_ms=settlement_ms)

    if truth_events is None:
        # Focused unit tests may pass only labelled samples. This fallback is
        # scorer-only bookkeeping and never participates in settlement.
        unique: dict[tuple[str, str, str, float], TruthEvent] = {}
        for sample, _predicted in predicted_rows:
            if not isinstance(sample, TrackSample):
                continue
            if sample.crossing_event_ms is None or sample.crossing_direction is None:
                continue
            truth = TruthEvent(
                world_id=sample.world_id,
                family=sample.family,
                actor_id=sample.actor_id,
                direction=sample.crossing_direction,
                timestamp_ms=float(sample.crossing_event_ms),
            )
            unique[truth.key] = truth
        truth_events = tuple(unique[key] for key in sorted(unique))
    if observable_event_keys is None:
        observable_event_keys = frozenset(truth.key for truth in truth_events)
    else:
        observable_event_keys = frozenset(observable_event_keys)

    selected_pairs, matched_events, matched_truth = _match_events_to_truth(
        events,
        truth_events,
        event_association_ms=event_association_ms,
    )
    observable_truth_events = tuple(
        truth for truth in truth_events if truth.key in observable_event_keys
    )
    observable_pairs, _observable_matched_events, _observable_matched_truth = (
        _match_events_to_truth(
            events,
            observable_truth_events,
            event_association_ms=event_association_ms,
        )
    )
    observable_matched_keys = {
        observable_truth_events[truth_index].key
        for _event_index, truth_index in observable_pairs
    }
    latencies_ms = [
        float(events[event_index].emitted_at_ms) - float(truth_events[truth_index].timestamp_ms)
        for event_index, truth_index in selected_pairs
    ]

    true_events = len(selected_pairs)
    false_events = len(events) - true_events
    false_negatives = len(truth_events) - true_events
    precision = true_events / len(events) if events else 0.0
    recall = true_events / len(truth_events) if truth_events else 0.0
    observable_recall = (
        len(observable_pairs) / len(observable_truth_events)
        if observable_truth_events
        else 0.0
    )
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0

    family_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0}
    )
    for sample, _prediction in predicted_rows:
        family_counts[sample.family]  # Retain clean negative families in reports.
    for _event_index, truth_index in selected_pairs:
        family_counts[truth_events[truth_index].family]["tp"] += 1
    for truth_index, truth in enumerate(truth_events):
        if truth_index not in matched_truth:
            family_counts[truth.family]["fn"] += 1
    for event_index, event in enumerate(events):
        if event_index in matched_events:
            continue
        family = "unknown"
        for evidence_id in event.evidence_ids:
            sample = sample_by_id.get(evidence_id)
            if sample is not None:
                family = sample.family
                break
        family_counts[family]["fp"] += 1

    truth_by_stream: dict[str, list[tuple[int, TruthEvent]]] = defaultdict(list)
    for truth_index, truth in enumerate(truth_events):
        truth_by_stream[truth.world_id].append((truth_index, truth))

    duplicates = 0
    wrong_direction = 0
    for event_index, event in enumerate(events):
        if event_index in matched_events:
            continue
        nearby_matched_same_direction = any(
            truth_index in matched_truth
            and (distance := _event_truth_distance(event, truth)) is not None
            and distance <= event_association_ms
            for truth_index, truth in truth_by_stream.get(event.stream_id, ())
        )
        if nearby_matched_same_direction:
            duplicates += 1
            continue
        for _truth_index, truth in truth_by_stream.get(event.stream_id, ()):
            if event.direction == truth.direction:
                continue
            if min(
                (abs(timestamp_ms - truth.timestamp_ms) for timestamp_ms in event.evidence_timestamps_ms),
                default=float("inf"),
            ) <= event_association_ms:
                wrong_direction += 1
                break

    false_event_preview: list[dict[str, Any]] = []
    false_event_evidence: Counter[str] = Counter()
    missed_truth_preview: list[dict[str, Any]] = []
    for event_index, event in enumerate(events):
        if event_index in matched_events:
            continue
        evidence = [
            {
                "sample_id": sample.sample_id,
                "family": sample.family,
                "camera_role": sample.camera_role,
                "boundary": sample.boundary,
                "evidence_timestamp_ms": sample.evidence_timestamp_ms,
            }
            for evidence_id in event.evidence_ids
            if (sample := sample_by_id.get(evidence_id)) is not None
        ]
        false_event_evidence.update(
            f"{row['camera_role']}:{row['boundary']}" for row in evidence
        )
        false_event_preview.append(
            {
                "kind": "false_event",
                "world_id": event.stream_id,
                "direction": event.direction,
                "emitted_at_ms": event.emitted_at_ms,
                "settlement": event.settlement,
                "evidence_ids": list(event.evidence_ids),
                "evidence": evidence,
            }
        )
    for truth_index, truth in enumerate(truth_events):
        if truth_index in matched_truth:
            continue
        missed_truth_preview.append(
            {
                "kind": "missed_truth_event",
                "world_id": truth.world_id,
                "family": truth.family,
                "direction": truth.direction,
                "crossing_event_ms": truth.timestamp_ms,
                "observable": truth.key in observable_event_keys,
                "covered_in_observable_scoring": truth.key in observable_matched_keys,
            }
        )

    return {
        "truth_events": len(truth_events),
        "observable_truth_events": len(observable_truth_events),
        "boundary_positive_predictions": len(predictions),
        "predicted_events": len(events),
        "settlement_counts": dict(Counter(event.settlement for event in events)),
        "duplicates": duplicates,
        "wrong_direction": wrong_direction,
        "confusion": {"tp": true_events, "fp": false_events, "fn": false_negatives},
        "precision": precision,
        "recall": recall,
        "observable_recall": observable_recall,
        "f1": f1,
        "latency_ms": {
            "p50": _quantile(latencies_ms, 0.50),
            "p95": _quantile(latencies_ms, 0.95),
            "min": min(latencies_ms) if latencies_ms else None,
            "max": max(latencies_ms) if latencies_ms else None,
            "early_predictions": sum(value < 0.0 for value in latencies_ms),
        },
        "by_family": {family: dict(counts) for family, counts in sorted(family_counts.items())},
        # Evidence contributions, not mutually exclusive event counts: a paired
        # false event contributes to both endpoint groups.
        "false_event_evidence_by_boundary": dict(sorted(false_event_evidence.items())),
        "false_event_preview": false_event_preview[:30],
        "missed_truth_preview": missed_truth_preview[:30],
        "failures": false_event_preview + missed_truth_preview,
        "failure_preview": (false_event_preview + missed_truth_preview)[:30],
    }


def _labelled_window_oracle_event_metrics(evaluation: DatasetBuild) -> dict[str, Any]:
    """Measure event handling with perfect labels on supervised windows only.

    This is intentionally not a production upper bound. Runtime-eligible windows
    whose scorer source is ambiguous remain absent rather than being repaired
    with synthetic identity. The control answers a narrower question: if the
    classifier were perfect on every window that can be supervised honestly,
    how much error would lifecycle multiplicity and anonymous settlement still
    create?
    """

    metrics = _event_metrics(
        [(sample, int(sample.label)) for sample in evaluation.samples],
        truth_events=evaluation.truth_event_rows,
        observable_event_keys=evaluation.observable_event_keys,
    )
    metrics["labelled_windows"] = len(evaluation.samples)
    metrics["runtime_eligible_windows"] = len(evaluation.runtime_samples)
    metrics["ambiguous_runtime_windows_abstained"] = (
        len(evaluation.runtime_samples) - len(evaluation.samples)
    )
    return metrics


def _training_hidden_size(
    requested: int | None, initial_local_model: PassageTrackGRU | None = None,
) -> int:
    if requested is not None and (type(requested) is not int or requested <= 0):
        raise ValueError("hidden_size must be a positive integer")
    if initial_local_model is not None:
        if requested is not None and requested != initial_local_model.hidden_size:
            raise ValueError("hidden_size must match the residual initializer")
        return initial_local_model.hidden_size
    return 32 if requested is None else requested


def train_model(
    train_samples: Sequence[TrackSample],
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    hidden_size: int | None = None,
    decision_head: str = "boundary_film_linear",
    feature_mode: str = "bbox_pose",
    context_mode: str = "none",
    context_architecture: str = "joint",
    initial_local_model: PassageTrackGRU | None = None,
    context_residual_boundary: str = "both",
    class_weighting: str = "none",
    family_weight_overrides: Mapping[str, float] | None = None,
    pose_modality_dropout_probability: float = 0.0,
) -> PassageModel:
    if not train_samples:
        raise ValueError("training dataset is empty")
    if context_mode not in {"none", "target_camera", "both"}:
        raise ValueError(f"unsupported Passage context mode: {context_mode!r}")
    if feature_mode not in PassageTrackGRU.FEATURE_MODES:
        raise ValueError(f"unsupported Passage feature mode: {feature_mode!r}")
    if context_mode != "none" and feature_mode != "bbox_pose":
        raise ValueError("Passage feature masking is supported only for local track models")
    if context_architecture not in {"joint", "residual"}:
        raise ValueError(f"unsupported Passage context architecture: {context_architecture!r}")
    if context_mode == "none" and context_architecture != "joint":
        raise ValueError("Passage residual context architecture requires context_mode")
    if context_architecture == "residual" and initial_local_model is None:
        raise ValueError("Passage residual context architecture requires an initial local model")
    if context_residual_boundary not in {"both", "start_only"}:
        raise ValueError(f"unsupported context residual boundary: {context_residual_boundary!r}")
    if context_architecture != "residual" and context_residual_boundary != "both":
        raise ValueError("context residual boundary applies only to residual context architecture")
    if not 0.0 <= float(pose_modality_dropout_probability) <= 1.0:
        raise ValueError("pose modality dropout probability must be within [0, 1]")
    if pose_modality_dropout_probability > 0.0 and (
        context_mode != "none" or feature_mode != "bbox_pose"
    ):
        raise ValueError(
            "pose modality dropout is supported only for local bbox_pose training"
        )
    family_weights = dict(family_weight_overrides or {})
    if any(not math.isfinite(float(value)) or float(value) <= 0.0 for value in family_weights.values()):
        raise ValueError("family loss weights must be finite and positive")
    torch.manual_seed(seed)
    resolved_hidden_size = _training_hidden_size(
        hidden_size, initial_local_model if context_architecture == "residual" else None,
    )
    model: PassageModel
    if context_mode == "none":
        model = PassageTrackGRU(
            hidden_size=resolved_hidden_size,
            decision_head=decision_head,
            feature_mode=feature_mode,
        ).to(device)
    elif context_architecture == "residual":
        assert initial_local_model is not None
        model = PassageContextResidualGRU(
            initial_local_model,
            context_hidden_size=16,
            context_mode=context_mode,  # type: ignore[arg-type]
            residual_boundary_mode=context_residual_boundary,
            freeze_local=True,
        ).to(device)
    else:
        model = PassageContextGRU(
            hidden_size=resolved_hidden_size,
            context_hidden_size=16,
            context_mode=context_mode,  # type: ignore[arg-type]
        ).to(device)
    weight_values = _class_weight_values(train_samples, class_weighting=class_weighting)
    if family_weights:
        class_weight_tensor = (
            None
            if weight_values is None
            else torch.tensor(weight_values, dtype=torch.float32, device=device)
        )
        criterion = torch.nn.CrossEntropyLoss(
            weight=class_weight_tensor,
            reduction="none",
        )
    elif weight_values is None:
        criterion = torch.nn.CrossEntropyLoss()
    else:
        criterion = torch.nn.CrossEntropyLoss(
            weight=torch.tensor(weight_values, dtype=torch.float32, device=device)
        )
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise RuntimeError("Passage model has no trainable parameters")
    optimizer = torch.optim.AdamW(trainable_parameters, lr=learning_rate, weight_decay=1e-4)

    for epoch in range(epochs):
        model.train()
        for batch in _batches(
            train_samples,
            batch_size=batch_size,
            shuffle_seed=seed + epoch,
        ):
            labels = torch.tensor(
                [sample.label for sample in batch], dtype=torch.long, device=device
            )
            optimizer.zero_grad(set_to_none=True)
            pose_dropout_mask = _training_pose_dropout_mask(
                batch,
                probability=pose_modality_dropout_probability,
                seed=seed,
                epoch=epoch,
            )
            losses = criterion(
                _model_logits(
                    model,
                    batch,
                    device=device,
                    pose_dropout_mask=pose_dropout_mask,
                ),
                labels,
            )
            if family_weights:
                sample_weights = torch.tensor(
                    [family_weights.get(sample.family, 1.0) for sample in batch],
                    dtype=torch.float32,
                    device=device,
                )
                denominator_weights = sample_weights
                if weight_values is not None:
                    denominator_weights = denominator_weights * torch.tensor(
                        [weight_values[sample.label] for sample in batch],
                        dtype=torch.float32,
                        device=device,
                    )
                loss = (losses * sample_weights).sum() / denominator_weights.sum()
            else:
                loss = losses
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=1.0)
            optimizer.step()
    return model


def _select_training_samples(
    samples: Sequence[TrackSample],
    *,
    training_scope: str,
) -> list[TrackSample]:
    if training_scope == "all":
        selected = list(samples)
    elif training_scope == "inside_start":
        selected = [
            sample
            for sample in samples
            if sample.camera_role == "inside" and sample.boundary == "start"
        ]
    else:
        raise ValueError(f"unsupported Passage training scope: {training_scope!r}")
    if not selected:
        raise ValueError(f"{training_scope} training scope produced no samples")
    return selected


def _class_weight_values(
    train_samples: Sequence[TrackSample],
    *,
    class_weighting: str,
) -> tuple[float, float] | None:
    """Return deterministic synthetic-only class weights for one training population."""

    if class_weighting not in SUPPORTED_CLASS_WEIGHTING:
        raise ValueError(f"unsupported class weighting: {class_weighting!r}")
    label_counts = Counter(sample.label for sample in train_samples)
    if set(label_counts) != {0, 1}:
        raise RuntimeError(f"training requires both classes, got {dict(label_counts)}")
    if class_weighting == "none":
        return None
    if class_weighting == "inverse_frequency":
        total = float(len(train_samples))
        return tuple(total / (2.0 * label_counts[index]) for index in range(2))  # type: ignore[return-value]

    base_counts = Counter(
        sample.label
        for sample in train_samples
        if not str(sample.family).startswith("reconstruction:")
    )
    if set(base_counts) != {0, 1}:
        raise RuntimeError(
            "base_prior class weighting requires both classes in the built-in base curriculum, "
            f"got {dict(base_counts)}"
        )
    negative_weight = (
        float(label_counts[1]) * float(base_counts[0])
        / (float(label_counts[0]) * float(base_counts[1]))
    )
    raw = (negative_weight, 1.0)
    normalizer = float(len(train_samples)) / sum(
        raw[index] * float(label_counts[index]) for index in range(2)
    )
    return (raw[0] * normalizer, raw[1] * normalizer)


def _class_weight_report(
    train_samples: Sequence[TrackSample],
    *,
    class_weighting: str,
    family_weight_overrides: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Expose loss composition so adding coverage cannot hide a changed prior."""
    weights = _class_weight_values(train_samples, class_weighting=class_weighting)
    family_weights = dict(family_weight_overrides or {})
    family_counts: dict[str, Counter[int]] = defaultdict(Counter)
    boundary_counts: dict[str, Counter[int]] = defaultdict(Counter)
    family_boundary_counts: dict[str, dict[str, Counter[int]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    family_endpoint_counts: dict[str, dict[str, Counter[int]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    base_counts: Counter[int] = Counter()
    counts: Counter[int] = Counter()
    for sample in train_samples:
        counts[sample.label] += 1
        family_counts[sample.family][sample.label] += 1
        boundary_counts[sample.boundary][sample.label] += 1
        family_boundary_counts[sample.family][sample.boundary][sample.label] += 1
        endpoint = f"{sample.camera_role}:{sample.boundary}"
        family_endpoint_counts[sample.family][endpoint][sample.label] += 1
        if not sample.family.startswith("reconstruction:"):
            base_counts[sample.label] += 1
    effective = weights if weights is not None else (1.0, 1.0)
    mass = [
        sum(
            effective[sample.label] * family_weights.get(sample.family, 1.0)
            for sample in train_samples
            if sample.label == label
        )
        for label in (0, 1)
    ]
    return {
        "class_weights": list(effective),
        "base_label_counts": {label: base_counts[label] for label in (0, 1)},
        "family_label_counts": {
            family: {label: labels[label] for label in (0, 1)}
            for family, labels in sorted(family_counts.items())
        },
        "boundary_label_counts": {
            boundary: {label: labels[label] for label in (0, 1)}
            for boundary, labels in sorted(boundary_counts.items())
        },
        "family_boundary_label_counts": {
            family: {
                boundary: {label: labels[label] for label in (0, 1)}
                for boundary, labels in sorted(boundaries.items())
            }
            for family, boundaries in sorted(family_boundary_counts.items())
        },
        "family_loss_weight_overrides": dict(sorted(family_weights.items())),
        "family_endpoint_label_counts": {
            family: {
                endpoint: {label: endpoints[endpoint][label] for label in (0, 1)}
                for endpoint in ("inside:start", "inside:end", "outside:start", "outside:end")
            }
            for family, endpoints in sorted(family_endpoint_counts.items())
        },
        "weighted_label_mass": mass,
        "weighted_positive_fraction": mass[1] / sum(mass),
        "meaning": (
            "Population loss weights, not calibrated probabilities or family balancing. "
            "CrossEntropyLoss mean normalizes by the weights present in each minibatch."
        ),
    }


def _load_synthetic_local_initializer(path: Path) -> tuple[PassageTrackGRU, dict[str, Any]]:
    from .installed_evaluation import _load_checkpoint

    model, metadata = _load_checkpoint(path)
    if not isinstance(model, PassageTrackGRU):
        raise ValueError("residual context initialization must be a local PassageTrackGRU checkpoint")
    provenance = metadata.get("training_provenance")
    if not isinstance(provenance, dict) or provenance.get("data_origin") != "synthetic_only":
        raise ValueError("context initialization requires verified synthetic_only training provenance")
    return model, {"path": str(path), "sha256": _sha256_file(path), "metadata": metadata}


def run_experiment(
    *,
    train_scale: float,
    evaluation_scale: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    device_name: str,
    camera_pitch_sensitivity: bool,
    hidden_size: int | None = None,
    start_observe_seconds: float = DEFAULT_START_OBSERVE_SECONDS,
    decision_head: str = "boundary_film_linear",
    feature_mode: str = "bbox_pose",
    training_scope: str = "all",
    context_mode: str = "none",
    context_architecture: str = "joint",
    context_init_model: Path | None = None,
    context_residual_boundary: str = "both",
    class_weighting: str = "none",
    train_inside_edge_entry: int = 0,
    train_dataset_cache: Path | None = None,
    evaluation_dataset_cache: Path | None = None,
    family_specs: Sequence[Mapping[str, Any]] = (),
    train_family_count: int = 100,
    evaluation_family_count: int = 100,
    train_family_count_overrides: Mapping[str, int] | None = None,
    train_family_weight_overrides: Mapping[str, float] | None = None,
    dataset_workers: int = 1,
    pose_modality_dropout_probability: float = 0.0,
) -> tuple[PassageModel, dict[str, Any]]:
    experiment_started = time.perf_counter()
    if not 0.1 <= float(start_observe_seconds) <= DEFAULT_HISTORY_SECONDS:
        raise ValueError(
            f"start_observe_seconds must be within 0.1..{DEFAULT_HISTORY_SECONDS}"
        )
    if training_scope != "all" and context_mode != "none":
        raise ValueError("specialist training scopes are supported only for local track models")
    # Reject incompatible or real-supervised initial weights before generating
    # data, even when the local component will be frozen during training.
    initial_local_model: PassageTrackGRU | None = None
    context_init_receipt: dict[str, Any] | None = None
    if context_architecture == "residual":
        if context_mode == "none":
            raise ValueError("residual context architecture requires target_camera or both context")
        if context_init_model is None:
            raise ValueError("residual context architecture requires context_init_model")
        initial_local_model, context_init_receipt = _load_synthetic_local_initializer(context_init_model)
    elif context_init_model is not None:
        raise ValueError("context_init_model is only valid with residual context architecture")
    hidden_size = _training_hidden_size(hidden_size, initial_local_model)
    train_counts = DEFAULT_COUNTS.scaled(train_scale)
    if train_inside_edge_entry < 0:
        raise ValueError("train_inside_edge_entry must be non-negative")
    train_counts = replace(
        train_counts,
        inside_edge_entry_transfer=int(train_inside_edge_entry),
    )
    evaluation_counts = DEFAULT_COUNTS.scaled(evaluation_scale)
    phase_started = time.perf_counter()
    train, train_cache_receipt = _build_or_load_population(
        cache_path=train_dataset_cache,
        split="track-sequence-train",
        family_specs=family_specs,
        family_count=train_family_count,
        family_count_overrides=train_family_count_overrides,
        counts=train_counts,
        base_seed=20260916,
        camera_pitch_sensitivity=camera_pitch_sensitivity,
        start_observe_seconds=start_observe_seconds,
        dataset_workers=dataset_workers,
    )
    train_dataset_seconds = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    evaluation, evaluation_cache_receipt = _build_or_load_population(
        cache_path=evaluation_dataset_cache,
        split="track-sequence-eval",
        family_specs=family_specs,
        family_count=evaluation_family_count,
        counts=evaluation_counts,
        base_seed=20260917,
        camera_pitch_sensitivity=camera_pitch_sensitivity,
        start_observe_seconds=start_observe_seconds,
        dataset_workers=dataset_workers,
    )
    evaluation_dataset_seconds = time.perf_counter() - phase_started
    training_samples = _select_training_samples(
        train.samples,
        training_scope=training_scope,
    )
    resolved_family_weight_overrides = {
        f"reconstruction:{case_id}": float(weight)
        for case_id, weight in (train_family_weight_overrides or {}).items()
    }
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    phase_started = time.perf_counter()
    model = train_model(
        training_samples,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        hidden_size=hidden_size,
        decision_head=decision_head,
        feature_mode=feature_mode,
        context_mode=context_mode,
        context_architecture=context_architecture,
        initial_local_model=initial_local_model,
        context_residual_boundary=context_residual_boundary,
        class_weighting=class_weighting,
        family_weight_overrides=resolved_family_weight_overrides,
        pose_modality_dropout_probability=pose_modality_dropout_probability,
    )
    training_seconds = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    sample_metrics, _labelled_predicted_rows = _sample_metrics(
        model,
        evaluation.samples,
        device=device,
        batch_size=batch_size,
    )
    labelled_evaluation_seconds = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    runtime_predicted_rows = _predict_runtime(
        model,
        evaluation.runtime_samples,
        device=device,
        batch_size=batch_size,
    )
    runtime_inference_seconds = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    event_metrics = _event_metrics(
        runtime_predicted_rows,
        truth_events=evaluation.truth_event_rows,
        observable_event_keys=evaluation.observable_event_keys,
    )
    event_scoring_seconds = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    labelled_window_oracle = _labelled_window_oracle_event_metrics(evaluation)
    oracle_scoring_seconds = time.perf_counter() - phase_started
    if isinstance(model, PassageTrackGRU):
        model_kind = "track_gru"
        report_mode = (
            "simple_per_track_bbox_motion_gru"
            if model.feature_mode == "bbox_motion"
            else "simple_per_track_bbox_pose_gru"
        )
    elif isinstance(model, PassageContextResidualGRU):
        model_kind = "track_context_residual_gru"
        report_mode = "frozen_local_plus_anonymous_camera_context_residual_gru"
    else:
        model_kind = "track_context_gru"
        report_mode = "target_track_plus_anonymous_camera_context_gru"
    report = {
        "schema_version": 14,
        "mode": report_mode,
        "model": {
            "kind": model_kind,
            "hidden_size": model.hidden_size,
            "parameters": parameter_count(model),
            "trainable_parameters": sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            ),
            "input_dim": TRACK_STEP_DIM,
            "decision_context_dim": DECISION_CONTEXT_DIM,
            "decision_context_features": list(DECISION_CONTEXT_FEATURES),
            "decision_head": getattr(model, "decision_head", "boundary_film_linear"),
            "feature_mode": getattr(model, "feature_mode", "bbox_pose"),
            "context_mode": getattr(model, "context_mode", "none"),
            "context_architecture": (
                "residual" if isinstance(model, PassageContextResidualGRU)
                else "joint" if isinstance(model, PassageContextGRU)
                else "none"
            ),
            "context_residual_boundary": getattr(
                model, "residual_boundary_mode", "both"
            ),
            "context_hidden_size": getattr(model, "context_hidden_size", 0),
            "context_input_dim": CONTEXT_STEP_DIM,
            "classes": list(PassageTrackGRU.CLASS_NAMES),
        },
        "features": list(TRACK_STEP_FEATURES),
        "context": {
            "features": list(CONTEXT_STEP_FEATURES),
            "sample_hz": CONTEXT_SAMPLE_HZ,
            "history_seconds": CONTEXT_HISTORY_SECONDS,
            "future_seconds": CONTEXT_FUTURE_SECONDS,
            "target_track_excluded": True,
            "identity_features": False,
        },
        "sequence": {
            "sample_hz": DEFAULT_SAMPLE_HZ,
            "max_history_seconds": DEFAULT_HISTORY_SECONDS,
            "start_observe_seconds": float(start_observe_seconds),
            "minimum_steps": DEFAULT_MIN_SEQUENCE_STEPS,
            "cadence_profile": SyntheticCadenceProfile().name,
            "cadence_note": (
                "ordinary replay adds no invented camera-update gaps; changing-cadence failure cases are explicit stress tests and actual elapsed time remains in features"
            ),
        },
        "camera_geometry": {
            "profile": ACTIVE_CAMERA_GEOMETRY_PROFILE,
            "pitch_sensitivity_enabled": camera_pitch_sensitivity,
            "detector_box_projection": DETECTOR_BOX_PROJECTION_PROFILE,
            "note": (
                "nominal mounting follows owner-reported directions/height/jamb in docs/cameras.md; both lenses share bounded mount position/spacing variation with per-view yaw, pitch and FOV uncertainty. Explicit family optical fields override those default draws. Pitch, FOV and exact wall-relative positions remain synthetic assumptions, not optical calibration"
            ),
        },
        "perception_simulation": {
            "detector_observation_profile": calibrated_observation_stress_v2().name,
            "detector_observation_provenance": (
                "historical installed-camera detector/tracker traces; retained as bounded development evidence, not re-fit to activity-selected Sep-17 clips"
            ),
            "pose_profile": SyntheticPoseProfile().name,
            "pose_observable_provenance": (
                "Sep-17 exact-frame sidecars constrain pose availability/confidence only; no external joint ground truth is available for coordinate-error fitting"
            ),
            "ordinary_pose_geometry_noise": {
                "coordinate_jitter_bbox_fraction": SyntheticPoseProfile().coordinate_jitter_bbox_fraction,
                "candidate_box_jitter_fraction": SyntheticPoseProfile().candidate_box_jitter_fraction,
            },
            "stress_only_unidentified_failures": [
                "detector duplicates",
                "detector merges",
                "pose coordinate jitter",
                "pose candidate-box jitter",
                "left/right keypoint swaps",
                "confidently wrong joints",
                "wrong-person pose candidate permutation",
                "invented camera cadence gaps",
            ],
        },
        "label_rule": {
            "description": (
                "at most one bounded start window and one bounded end window per camera-local tracker episode; "
                "one physical event supervises at most one source-end and one destination-start boundary; "
                "redundant same-event endpoint fragments are excluded from supervised loss rather than relabelled as negatives"
            ),
            "event_association_ms": DEFAULT_EVENT_ASSOCIATION_MS,
            "event_settlement_ms": DEFAULT_EVENT_SETTLEMENT_MS,
            "direction_mapping": {
                "start_inside": "entry",
                "start_outside": "exit",
                "end_inside": "exit",
                "end_outside": "entry",
            },
            "decision_context": "start/end is a causal model input separate from the observation sequence",
            "source_end_may_predict_blind_gap_crossing": True,
            "mixed_actor_tracks": (
                "retained as contaminated numeric history; synthetic actor truth is used only at the decision frame"
            ),
            "fragmented_event_endpoints": (
                "offline scorer truth keeps the same-event endpoint boundary whose evidence is closest to the physical crossing for supervised loss; redundant fragments remain runtime inputs and keep their physical-event label for diagnostics"
            ),
            "identical_start_end_windows": (
                "opposite-label identical inputs are excluded and counted; scorer truth never chooses one side"
            ),
            "end_boundary": (
                "created only after production SFSORT retires the track; clip boundaries are censored"
            ),
        },
        "training": {
            "reconstruction_specs": list(family_specs),
            "worlds_per_reconstructed_family": train_family_count if family_specs else 0,
            "reconstructed_family_count_overrides": dict(
                sorted((train_family_count_overrides or {}).items())
            ),
            "reconstructed_family_loss_weight_overrides": dict(
                sorted((train_family_weight_overrides or {}).items())
            ),
            "context_init_model": context_init_receipt,
            "scale": train_scale,
            "curriculum_counts": asdict(train_counts),
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "training_scope": training_scope,
            "class_weighting": class_weighting,
            "pose_modality_dropout_probability": float(
                pose_modality_dropout_probability
            ),
            "loss_composition": _class_weight_report(
                training_samples,
                class_weighting=class_weighting,
                family_weight_overrides=resolved_family_weight_overrides,
            ),
            "device": str(device),
            "train_worlds": train.worlds,
            "synthetic_train_samples": len(train.samples),
            "data_origin": "synthetic_only",
            "train_samples": len(training_samples),
            "dataset_cache": train_cache_receipt,
            "train_label_counts": dict(Counter(sample.label for sample in training_samples)),
            "train_mixed_actor_tracks_observed": train.mixed_actor_tracks,
            "train_insufficient_observation_tracks": train.insufficient_observation_tracks,
            "train_ambiguous_scorer_windows": train.ambiguous_scorer_windows,
            "train_redundant_event_endpoint_labels": train.redundant_event_endpoint_labels,
            "train_conflicting_identical_boundaries": train.conflicting_identical_boundaries,
            "train_censored_track_ends": train.censored_track_ends,
            "train_missing_terminal_boundaries": train.missing_terminal_boundaries,
        },
        "evaluation_dataset": {
            "scale": evaluation_scale,
            "curriculum_counts": asdict(evaluation_counts),
            "worlds": evaluation.worlds,
            "dataset_cache": evaluation_cache_receipt,
            "runtime_eligible_windows": len(evaluation.runtime_samples),
            "labelled_samples": len(evaluation.samples),
            "label_counts": dict(Counter(sample.label for sample in evaluation.samples)),
            "mixed_actor_tracks_observed": evaluation.mixed_actor_tracks,
            "insufficient_observation_tracks": evaluation.insufficient_observation_tracks,
            "ambiguous_scorer_windows": evaluation.ambiguous_scorer_windows,
            "redundant_event_endpoint_labels": evaluation.redundant_event_endpoint_labels,
            "conflicting_identical_boundaries": evaluation.conflicting_identical_boundaries,
            "censored_track_ends": evaluation.censored_track_ends,
            "missing_terminal_boundaries": evaluation.missing_terminal_boundaries,
            "truth_events": evaluation.truth_events,
            "observable_truth_events": evaluation.observable_truth_events,
            "sequence_omitted_truth_events": evaluation.sequence_omitted_truth_events,
            "observation_ceiling_recall": (
                evaluation.observable_truth_events / evaluation.truth_events
                if evaluation.truth_events
                else 0.0
            ),
            "unobservable_truth_preview": evaluation.unobservable_truth_preview,
            "sequence_omitted_truth_preview": evaluation.sequence_omitted_truth_preview,
        },
        "evaluation": {
            "worlds_per_reconstructed_family": (
                evaluation_family_count if family_specs else 0
            ),
            "event": event_metrics,
            "lifecycle_sample": sample_metrics,
            "labelled_window_oracle_event": labelled_window_oracle,
        },
        "timing_seconds": {
            "train_dataset": train_dataset_seconds,
            "evaluation_dataset": evaluation_dataset_seconds,
            "training": training_seconds,
            "labelled_evaluation": labelled_evaluation_seconds,
            "runtime_inference": runtime_inference_seconds,
            "event_scoring": event_scoring_seconds,
            "oracle_scoring": oracle_scoring_seconds,
            "total": time.perf_counter() - experiment_started,
        },
        "notes": [
            "This is a development baseline, not production qualification.",
            "Argmax is the only decision rule; no confidence-threshold search is performed.",
            "PassageNet is evaluated at track lifecycle boundaries in this baseline, not continuously on every prefix.",
            "There is no semantic minimum sequence duration; minimum_steps=2 is only the observability floor for motion.",
            "The 5 s history and 1 s start horizon are development bounds, not tuned product thresholds.",
            "Source-end positives can precede physical crossing in the camera blind gap; signed latency is reported explicitly.",
            "Event inference runs on every runtime-eligible lifecycle window; ambiguous scorer windows are excluded only from supervised sample metrics/loss, never from inference.",
            "Event settlement receives only anonymous boundary predictions; truth is used only after emission for scoring.",
            "The labelled-window oracle replaces the classifier with honest supervised boundary labels only; ambiguous runtime windows still abstain, so it diagnoses event handling but is not a production upper bound.",
            "Offline labels assign at most one supervised positive source boundary and one supervised positive destination boundary to each physical event; redundant same-endpoint fragments remain runtime inputs and are excluded from supervised loss rather than relabelled as negatives.",
            (
                "Start/end lifecycle context uses the selected tiny decision head; "
                "separate_boundary_linear keeps one shared GRU but permits boundary-specific linear decision surfaces."
            ),
            "Event latency includes SFSORT retirement for end evidence and settlement delay for unpaired evidence.",
            "Unidentifiable detector duplicate/merge and pose semantic/geometric corruption rates are zero in ordinary replay and exercised only as named stress tests.",
            "Training and learned calibration use generated synthetic observations only.",
        ],
    }
    return model, report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dev.ps1 validate passage train", description=__doc__,
    )
    parser.add_argument(
        "--train-scale",
        type=float,
        help="synthetic training-curriculum scale (default: 0.02)",
    )
    parser.add_argument(
        "--evaluation-scale",
        type=float,
        help="independent synthetic evaluation-curriculum scale (default: 0.02)",
    )
    parser.add_argument(
        "--scale",
        type=float,
        help="compatibility alias: set both --train-scale and --evaluation-scale",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--family-spec", type=Path, action="append", default=[], help="reconstruction JSON or folder of accumulated family specs")
    parser.add_argument(
        "--family-count",
        type=int,
        help="compatibility alias: set both --train-family-count and --evaluation-family-count",
    )
    parser.add_argument(
        "--train-family-count",
        type=int,
        help="worlds per reconstructed family in the training split (default: 100)",
    )
    parser.add_argument(
        "--train-family-count-override",
        action="append",
        default=[],
        metavar="CASE_ID=COUNT",
        help=(
            "override the training world count for one reconstructed family; repeat for "
            "multiple families while evaluation keeps --evaluation-family-count"
        ),
    )
    parser.add_argument(
        "--train-family-weight-override",
        action="append",
        default=[],
        metavar="CASE_ID=WEIGHT",
        help=(
            "override one reconstructed family's training loss weight without reducing "
            "its synthetic variation count; repeat for multiple families"
        ),
    )
    parser.add_argument(
        "--evaluation-family-count",
        type=int,
        help="worlds per reconstructed family in the independent evaluation split (default: 100)",
    )
    parser.add_argument(
        "--dataset-workers",
        type=int,
        default=DEFAULT_DATASET_WORKERS,
        help="parallel synthetic-world generation workers; dataset content is deterministic across worker counts",
    )
    parser.add_argument(
        "--start-observe-seconds",
        type=float,
        default=DEFAULT_START_OBSERVE_SECONDS,
        help=(
            "elapsed target-track evidence before a start decision; experiment-only timing "
            f"within 0.1..{DEFAULT_HISTORY_SECONDS} seconds"
        ),
    )
    parser.add_argument(
        "--train-inside-edge-entry",
        type=int,
        default=0,
        help="training-only Camera A diagonal entry worlds; evaluation remains on the fixed curriculum",
    )
    parser.add_argument(
        "--train-dataset-cache",
        type=Path,
        help="explicit hash-bound train dataset cache; existing incompatible caches fail closed",
    )
    parser.add_argument(
        "--evaluation-dataset-cache",
        type=Path,
        help="explicit hash-bound evaluation dataset cache; existing incompatible caches fail closed",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--hidden-size", type=int,
        help="local GRU width; default 32, or the inherited width for residual context",
    )
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--decision-head",
        choices=PassageTrackGRU.SUPPORTED_DECISION_HEADS,
        default="boundary_film_linear",
        help="tiny lifecycle decision head; runtime track features remain unchanged",
    )
    parser.add_argument(
        "--feature-mode",
        choices=PassageTrackGRU.FEATURE_MODES,
        default="bbox_pose",
        help=(
            "local track feature policy; bbox_motion masks pose coordinates/confidence "
            "inside the model while preserving the 80-D runtime/checkpoint contract"
        ),
    )
    parser.add_argument(
        "--training-scope",
        choices=("all", "inside_start"),
        default="all",
        help=(
            "training sample scope only; inside_start trains a routed specialist on "
            "Camera-A/inside lifecycle starts while evaluation remains full-population"
        ),
    )
    parser.add_argument(
        "--context-mode",
        choices=("none", "target_camera", "both"),
        default="none",
        help=(
            "optional anonymous synchronized camera context; target_camera masks the peer "
            "camera and both exposes both installed camera roles"
        ),
    )
    parser.add_argument(
        "--context-architecture",
        choices=("joint", "residual"),
        default="joint",
        help=(
            "joint retrains local+context together; residual freezes an existing local checkpoint "
            "and learns only an additive context correction"
        ),
    )
    parser.add_argument(
        "--context-init-model",
        type=Path,
        help="local schema-2 Passage checkpoint used as the frozen baseline for residual context",
    )
    parser.add_argument(
        "--context-residual-boundary",
        choices=("both", "start_only"),
        default="both",
        help=(
            "scope the residual context correction; start_only preserves the frozen "
            "local checkpoint exactly for end decisions"
        ),
    )
    parser.add_argument(
        "--class-weighting",
        choices=SUPPORTED_CLASS_WEIGHTING,
        default="none",
        help="training-loss class weighting; does not change runtime argmax or cached data",
    )
    parser.add_argument(
        "--pose-modality-dropout",
        type=float,
        default=0.0,
        help=(
            "training-only probability of masking all pose features for one synthetic "
            "sample; applied deterministically independent of family and label"
        ),
    )
    parser.add_argument(
        "--pitch-sensitivity",
        action="store_true",
        help="opt into broad uncalibrated camera-pitch sensitivity; not used by default",
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args(argv)

    if args.scale is not None and (
        args.train_scale is not None or args.evaluation_scale is not None
    ):
        parser.error("--scale cannot be combined with --train-scale or --evaluation-scale")
    if args.scale is not None:
        train_scale = evaluation_scale = float(args.scale)
    else:
        train_scale = 0.02 if args.train_scale is None else float(args.train_scale)
        evaluation_scale = (
            0.02 if args.evaluation_scale is None else float(args.evaluation_scale)
        )

    if args.family_count is not None and (
        args.train_family_count is not None or args.evaluation_family_count is not None
    ):
        parser.error(
            "--family-count cannot be combined with --train-family-count or --evaluation-family-count"
        )
    if args.family_count is not None:
        train_family_count = evaluation_family_count = int(args.family_count)
    else:
        train_family_count = (
            100 if args.train_family_count is None else int(args.train_family_count)
        )
        evaluation_family_count = (
            100 if args.evaluation_family_count is None else int(args.evaluation_family_count)
        )
    if train_family_count < 1 or evaluation_family_count < 1:
        parser.error("reconstructed family counts must be positive")
    family_specs = load_family_specs(args.family_spec)
    train_family_count_overrides: dict[str, int] = {}
    for raw_override in args.train_family_count_override:
        case_id, separator, raw_count = str(raw_override).partition("=")
        if not separator or not case_id.strip():
            parser.error("--train-family-count-override must use CASE_ID=COUNT")
        try:
            count = int(raw_count)
        except ValueError:
            parser.error("--train-family-count-override COUNT must be an integer")
        if count < 1:
            parser.error("--train-family-count-override COUNT must be positive")
        case_id = case_id.strip()
        if case_id in train_family_count_overrides:
            parser.error(f"duplicate --train-family-count-override for {case_id}")
        train_family_count_overrides[case_id] = count
    known_case_ids = {str(spec["case_id"]) for spec in family_specs}
    unknown_override_ids = sorted(set(train_family_count_overrides) - known_case_ids)
    if unknown_override_ids:
        parser.error(
            "--train-family-count-override references unknown case_id(s): "
            + ", ".join(unknown_override_ids)
        )
    train_family_weight_overrides: dict[str, float] = {}
    for raw_override in args.train_family_weight_override:
        case_id, separator, raw_weight = str(raw_override).partition("=")
        if not separator or not case_id.strip():
            parser.error("--train-family-weight-override must use CASE_ID=WEIGHT")
        try:
            weight = float(raw_weight)
        except ValueError:
            parser.error("--train-family-weight-override WEIGHT must be numeric")
        if not math.isfinite(weight) or weight <= 0.0:
            parser.error("--train-family-weight-override WEIGHT must be finite and positive")
        case_id = case_id.strip()
        if case_id in train_family_weight_overrides:
            parser.error(f"duplicate --train-family-weight-override for {case_id}")
        train_family_weight_overrides[case_id] = weight
    unknown_weight_ids = sorted(set(train_family_weight_overrides) - known_case_ids)
    if unknown_weight_ids:
        parser.error(
            "--train-family-weight-override references unknown case_id(s): "
            + ", ".join(unknown_weight_ids)
        )
    if args.hidden_size is not None and args.hidden_size <= 0:
        parser.error("--hidden-size must be positive")
    if not 0.1 <= args.start_observe_seconds <= DEFAULT_HISTORY_SECONDS:
        parser.error(
            f"--start-observe-seconds must be within 0.1..{DEFAULT_HISTORY_SECONDS}"
        )
    if not 0.0 <= args.pose_modality_dropout <= 1.0:
        parser.error("--pose-modality-dropout must be within [0, 1]")
    if args.pose_modality_dropout > 0.0 and (
        args.context_mode != "none" or args.feature_mode != "bbox_pose"
    ):
        parser.error(
            "--pose-modality-dropout is supported only with local bbox_pose training"
        )
    if args.context_architecture == "residual":
        if args.context_mode == "none":
            parser.error("--context-architecture residual requires --context-mode target_camera or both")
        if args.context_init_model is None:
            parser.error("--context-architecture residual requires --context-init-model")
    elif args.context_init_model is not None:
        parser.error("--context-init-model is only valid with --context-architecture residual")
    if args.context_architecture != "residual" and args.context_residual_boundary != "both":
        parser.error(
            "--context-residual-boundary start_only requires --context-architecture residual"
        )

    model, report = run_experiment(
        family_specs=family_specs,
        train_family_count=train_family_count,
        evaluation_family_count=evaluation_family_count,
        train_family_count_overrides=train_family_count_overrides,
        train_family_weight_overrides=train_family_weight_overrides,
        dataset_workers=args.dataset_workers,
        train_scale=train_scale,
        evaluation_scale=evaluation_scale,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        hidden_size=args.hidden_size,
        device_name=args.device,
        camera_pitch_sensitivity=args.pitch_sensitivity,
        start_observe_seconds=args.start_observe_seconds,
        decision_head=args.decision_head,
        feature_mode=args.feature_mode,
        training_scope=args.training_scope,
        context_mode=args.context_mode,
        context_architecture=args.context_architecture,
        context_init_model=args.context_init_model,
        context_residual_boundary=args.context_residual_boundary,
        class_weighting=args.class_weighting,
        train_inside_edge_entry=args.train_inside_edge_entry,
        train_dataset_cache=args.train_dataset_cache,
        evaluation_dataset_cache=args.evaluation_dataset_cache,
        pose_modality_dropout_probability=args.pose_modality_dropout,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    # The complete receipt stays on disk; routine agent loops do not need every
    # failure row repeated in their context window.
    print(json.dumps({
        "report": str(args.report.resolve()), "model": str(args.model.resolve()) if args.model else None,
        "training_worlds": report["training"]["train_worlds"],
        "data_origin": "synthetic_only",
        "event": {key: value for key, value in report["evaluation"]["event"].items()
                  if not isinstance(value, (list, dict))},
        "next": "Read the report's complete event/lifecycle failures and calibration before choosing the next experiment.",
    }, indent=2) if args.report else rendered)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    if args.model is not None:
        args.model.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_schema = (
            2 if isinstance(model, PassageTrackGRU)
            else 4 if isinstance(model, PassageContextResidualGRU)
            else 3
        )
        checkpoint = {
                "schema_version": checkpoint_schema,
                "mode": report["mode"],
                "model_kind": report["model"]["kind"],
                "input_dim": TRACK_STEP_DIM,
                "decision_context_dim": DECISION_CONTEXT_DIM,
                "decision_context_features": list(DECISION_CONTEXT_FEATURES),
                "decision_head": getattr(model, "decision_head", "boundary_film_linear"),
                "feature_mode": getattr(model, "feature_mode", "bbox_pose"),
                "hidden_size": model.hidden_size,
                "start_observe_seconds": float(report["sequence"]["start_observe_seconds"]),
                "classes": list(PassageTrackGRU.CLASS_NAMES),
                "features": list(TRACK_STEP_FEATURES),
                "training_provenance": {
                    "report_schema_version": report["schema_version"],
                    "seed": report["training"]["seed"],
                    "training_scope": report["training"]["training_scope"],
                    "class_weighting": report["training"]["class_weighting"],
                    "loss_composition": report["training"]["loss_composition"],
                    "data_origin": "synthetic_only",
                },
                "state_dict": model.cpu().state_dict(),
            }
        if isinstance(model, (PassageContextGRU, PassageContextResidualGRU)):
            checkpoint.update(
                {
                    "context_mode": model.context_mode,
                    "context_architecture": report["model"]["context_architecture"],
                    "context_hidden_size": model.context_hidden_size,
                    "context_input_dim": CONTEXT_STEP_DIM,
                    "context_features": list(CONTEXT_STEP_FEATURES),
                    "context_sample_hz": CONTEXT_SAMPLE_HZ,
                    "context_history_seconds": CONTEXT_HISTORY_SECONDS,
                    "context_future_seconds": CONTEXT_FUTURE_SECONDS,
                }
            )
        if isinstance(model, PassageContextResidualGRU):
            init_receipt = report["training"]["context_init_model"]
            checkpoint["training_provenance"]["initial_model"] = {
                "sha256": init_receipt["sha256"],
                "training_provenance": init_receipt["metadata"]["training_provenance"],
            }
            checkpoint.update(
                {
                    "base_model_sha256": init_receipt["sha256"],
                    "local_model_frozen": True,
                    "residual_boundary_mode": model.residual_boundary_mode,
                }
            )
        torch.save(checkpoint, args.model)


if __name__ == "__main__":
    main()
