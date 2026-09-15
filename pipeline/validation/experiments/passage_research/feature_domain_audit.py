"""Compare exact passage feature distributions between synthetic and spent real traces.

This is a diagnostic, not a qualification gate.  Both sides are rebuilt through
the same production ContinuityOwner -> SceneFeatureStream boundary.  The report
answers a simpler question than another model experiment: are real tracker
features inside the distribution the synthetic-trained passage model saw?
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
for _import_root in (_REPO_ROOT, _PIPELINE_SRC):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from smartcampus.passage.features import (
    LIFECYCLE_EVENT_KINDS,
    LIFECYCLE_FEATURES,
    SceneFeatureConfig,
    SceneFeatureSample,
)

from .spent_real_passage_suite import ReviewedSource, discover_reviewed_cases, parse_source
from .spent_trace_passage_replay import (
    _sha256,
    archival_truth_for_session,
    build_spent_feature_samples,
    continuity_streams_from_trace_row,
)
from .synthetic_scene_event_model import (
    FeatureConfig,
    build_scene_feature_samples,
    load_cache,
)


_CELL_NAME = re.compile(r"^(inside|outside)\.(visible|missing)\.r\d+c\d+\.(.+)$")
_GLOBAL_NAME = re.compile(r"^(inside|outside)\.global\.(.+)$")


@dataclass(frozen=True, slots=True)
class FeatureGroup:
    name: str
    indices: tuple[int, ...]
    count_indices: tuple[int, ...] | None


@dataclass(frozen=True, slots=True)
class DirectTraceSource:
    """One already-spent tracker trace plus its frozen review metadata.

    This keeps current-perception replays on the same feature-domain audit path
    as archived ``samples.jsonl`` cases without copying them into an archival
    media layout or teaching the audit about a particular profiler directory.
    """

    trace_path: Path
    truth_path: Path
    manifest_path: Path


def parse_direct_trace(value: str) -> DirectTraceSource:
    try:
        trace, truth, manifest = value.split("::", maxsplit=2)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "direct trace must be TRACE_JSONL::TRUTH_JSON::MANIFEST_JSON"
        ) from exc
    source = DirectTraceSource(Path(trace), Path(truth), Path(manifest))
    for label, path in (
        ("trace", source.trace_path),
        ("truth", source.truth_path),
        ("manifest", source.manifest_path),
    ):
        if not path.is_file():
            raise argparse.ArgumentTypeError(f"{label} file does not exist: {path}")
    return source


def _read_json_object(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _feature_groups(config: SceneFeatureConfig) -> tuple[FeatureGroup, ...]:
    grouped: dict[str, list[int]] = {}
    counts_by_cell: dict[str, int] = {}
    cell_prefix_by_index: dict[int, str] = {}
    for index, name in enumerate(config.feature_names):
        cell = _CELL_NAME.match(name)
        if cell is not None:
            role, bank, field = cell.groups()
            prefix, _field = name.rsplit(".", 1)
            cell_prefix_by_index[index] = prefix
            grouped.setdefault(f"{role}.{bank}.{field}", []).append(index)
            if field == "count":
                counts_by_cell[prefix] = index
            continue
        global_match = _GLOBAL_NAME.match(name)
        if global_match is None:
            raise ValueError(f"unrecognized passage feature name: {name}")
        role, field = global_match.groups()
        grouped.setdefault(f"{role}.global.{field}", []).append(index)

    result: list[FeatureGroup] = []
    for name, indices in sorted(grouped.items()):
        if ".global." in name:
            count_indices = None
        else:
            count_indices = tuple(counts_by_cell[cell_prefix_by_index[index]] for index in indices)
        result.append(FeatureGroup(name, tuple(indices), count_indices))
    return tuple(result)


def _selected_group_values(
    features: np.ndarray,
    group: FeatureGroup,
) -> tuple[np.ndarray, float]:
    values = features[:, group.indices].reshape(-1).astype(np.float64, copy=False)
    if group.count_indices is None:
        return values, 1.0
    active = features[:, group.count_indices].reshape(-1) > 0.0
    availability = float(np.mean(active)) if active.size else 0.0
    return values[active], availability


def _stats(values: np.ndarray) -> dict[str, float | int | None]:
    if values.size == 0:
        return {
            "samples": 0,
            "mean": None,
            "q01": None,
            "q05": None,
            "q50": None,
            "q95": None,
            "q99": None,
            "minimum": None,
            "maximum": None,
        }
    q01, q05, q50, q95, q99 = np.quantile(values, [0.01, 0.05, 0.5, 0.95, 0.99])
    return {
        "samples": int(values.size),
        "mean": float(np.mean(values)),
        "q01": float(q01),
        "q05": float(q05),
        "q50": float(q50),
        "q95": float(q95),
        "q99": float(q99),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
    }


def _compare_scalar_samples(
    synthetic_values: Sequence[float],
    real_values: Sequence[float],
) -> dict[str, Any]:
    synthetic = np.asarray(synthetic_values, dtype=np.float64)
    real = np.asarray(real_values, dtype=np.float64)
    synthetic_stats = _stats(synthetic)
    real_stats = _stats(real)
    drift_score: float | None = None
    outside_fraction: float | None = None
    if synthetic.size and real.size:
        syn_q05 = float(synthetic_stats["q05"])
        syn_q50 = float(synthetic_stats["q50"])
        syn_q95 = float(synthetic_stats["q95"])
        real_q05 = float(real_stats["q05"])
        real_q50 = float(real_stats["q50"])
        real_q95 = float(real_stats["q95"])
        scale = max(0.05, abs(syn_q95 - syn_q05))
        drift_score = float(
            np.mean(
                [
                    abs(real_q05 - syn_q05),
                    abs(real_q50 - syn_q50),
                    abs(real_q95 - syn_q95),
                ]
            )
            / scale
        )
        lower = float(synthetic_stats["q01"])
        upper = float(synthetic_stats["q99"])
        outside_fraction = float(np.mean((real < lower) | (real > upper)))
    return {
        "quantile_drift_score": drift_score,
        "real_outside_synthetic_q01_q99_fraction": outside_fraction,
        "synthetic": synthetic_stats,
        "real": real_stats,
    }


_TRACKER_OBSERVABLES = (
    "center_x",
    "center_y",
    "width",
    "height",
    "area",
    "foot_y",
    "confidence",
    "association_cost",
    "association_margin",
    "association_reciprocal",
)


def _normalized_tracker_observation(
    *,
    bbox: Sequence[float],
    frame_size: Sequence[int],
    confidence: float,
    association_cost: float | None,
    association_margin: float | None,
    association_reciprocal: bool | None,
) -> dict[str, float | None]:
    width_px = max(1.0, float(bbox[2]) - float(bbox[0]))
    height_px = max(1.0, float(bbox[3]) - float(bbox[1]))
    frame_width = max(1.0, float(frame_size[0]))
    frame_height = max(1.0, float(frame_size[1]))
    width = width_px / frame_width
    height = height_px / frame_height
    return {
        "center_x": ((float(bbox[0]) + float(bbox[2])) * 0.5) / frame_width,
        "center_y": ((float(bbox[1]) + float(bbox[3])) * 0.5) / frame_height,
        "width": width,
        "height": height,
        "area": width * height,
        "foot_y": float(bbox[3]) / frame_height,
        "confidence": float(confidence),
        "association_cost": association_cost,
        "association_margin": association_margin,
        "association_reciprocal": (
            None if association_reciprocal is None else float(bool(association_reciprocal))
        ),
    }


def _tracker_observation_domain(
    *,
    synthetic_runtime_records: Sequence[Mapping[str, Any]],
    real_trace_paths: Sequence[Path],
) -> dict[str, Any]:
    values: dict[str, dict[str, dict[str, list[float]]]] = {
        domain: {
            role: {name: [] for name in _TRACKER_OBSERVABLES}
            for role in ("inside", "outside")
        }
        for domain in ("synthetic", "real")
    }

    for record in synthetic_runtime_records:
        runtime = record.get("runtime") or {}
        for observation in runtime.get("observations") or ():
            role = str(observation["camera_role"])
            association = observation.get("association") or {}
            normalized = _normalized_tracker_observation(
                bbox=observation["bbox"],
                frame_size=observation["frame_size"],
                confidence=float(observation["detection_confidence"]),
                association_cost=(
                    None if association.get("cost") is None else float(association["cost"])
                ),
                association_margin=(
                    None if association.get("margin") is None else float(association["margin"])
                ),
                association_reciprocal=association.get("reciprocal"),
            )
            for name, value in normalized.items():
                if value is not None:
                    values["synthetic"][role][name].append(float(value))

    for trace_path in real_trace_paths:
        with trace_path.open("r", encoding="utf-8-sig") as handle:
            for raw_line in handle:
                if not raw_line.strip():
                    continue
                _timestamp_ms, streams = continuity_streams_from_trace_row(json.loads(raw_line))
                for stream in streams:
                    role = str(stream.camera_role)
                    for track in stream.tracks:
                        normalized = _normalized_tracker_observation(
                            bbox=track.bbox,
                            frame_size=stream.frame_size,
                            confidence=track.confidence,
                            association_cost=track.association_cost,
                            association_margin=track.association_margin,
                            association_reciprocal=track.association_reciprocal,
                        )
                        for name, value in normalized.items():
                            if value is not None:
                                values["real"][role][name].append(float(value))

    return {
        role: {
            name: _compare_scalar_samples(
                values["synthetic"][role][name],
                values["real"][role][name],
            )
            for name in _TRACKER_OBSERVABLES
        }
        for role in ("inside", "outside")
    }


def _compare_group(
    synthetic: np.ndarray,
    real: np.ndarray,
    group: FeatureGroup,
) -> dict[str, Any]:
    synthetic_values, synthetic_availability = _selected_group_values(synthetic, group)
    real_values, real_availability = _selected_group_values(real, group)
    synthetic_stats = _stats(synthetic_values)
    real_stats = _stats(real_values)
    drift_score: float | None = None
    outside_fraction: float | None = None
    if synthetic_values.size and real_values.size:
        syn_q05 = float(synthetic_stats["q05"])
        syn_q50 = float(synthetic_stats["q50"])
        syn_q95 = float(synthetic_stats["q95"])
        real_q05 = float(real_stats["q05"])
        real_q50 = float(real_stats["q50"])
        real_q95 = float(real_stats["q95"])
        scale = max(0.05, abs(syn_q95 - syn_q05))
        drift_score = float(
            np.mean(
                [
                    abs(real_q05 - syn_q05),
                    abs(real_q50 - syn_q50),
                    abs(real_q95 - syn_q95),
                ]
            )
            / scale
        )
        lower = float(synthetic_stats["q01"])
        upper = float(synthetic_stats["q99"])
        outside_fraction = float(np.mean((real_values < lower) | (real_values > upper)))
    return {
        "feature_group": group.name,
        "synthetic_availability": synthetic_availability,
        "real_availability": real_availability,
        "availability_delta": real_availability - synthetic_availability,
        "quantile_drift_score": drift_score,
        "real_outside_synthetic_q01_q99_fraction": outside_fraction,
        "synthetic": synthetic_stats,
        "real": real_stats,
    }


def _even_indices(total: int, requested: int) -> tuple[int, ...]:
    if total <= 0 or requested <= 0:
        raise ValueError("total and requested must be positive")
    if requested >= total:
        return tuple(range(total))
    return tuple((index * total) // requested for index in range(requested))


def _event_mask(
    timestamps_ms: np.ndarray,
    intervals_ms: Sequence[tuple[float, float]],
    *,
    tolerance_ms: float = 1_500.0,
) -> np.ndarray:
    mask = np.zeros(len(timestamps_ms), dtype=bool)
    for start_ms, end_ms in intervals_ms:
        mask |= (timestamps_ms >= start_ms - tolerance_ms) & (
            timestamps_ms <= end_ms + tolerance_ms
        )
    return mask


def _summarize_domain(
    synthetic: np.ndarray,
    real: np.ndarray,
    *,
    scene_config: SceneFeatureConfig,
) -> dict[str, Any]:
    comparisons = [
        _compare_group(synthetic, real, group) for group in _feature_groups(scene_config)
    ]
    ranked = sorted(
        comparisons,
        key=lambda row: (
            -1.0 if row["quantile_drift_score"] is None else row["quantile_drift_score"],
            abs(float(row["availability_delta"])),
        ),
        reverse=True,
    )
    return {
        "synthetic_ticks": int(len(synthetic)),
        "real_ticks": int(len(real)),
        "top_drift_groups": ranked[:20],
        "groups": comparisons,
        "grid_aggregation_collisions": {
            "synthetic": _grid_aggregation_collisions(synthetic, scene_config),
            "real": _grid_aggregation_collisions(real, scene_config),
        },
    }


def _grid_aggregation_collisions(
    features: np.ndarray,
    scene_config: SceneFeatureConfig,
) -> dict[str, Any]:
    """Describe where feature-v2 averages two or more tracks into one cell.

    The packed count feature is sufficient for this audit, so the calculation
    stays on the exact model input bytes rather than reconstructing a parallel
    tracker representation. Counts saturate at ``count_scale`` in feature-v2;
    represented track mass is therefore a lower bound when a cell contains
    more tracks than that cap.
    """

    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != scene_config.feature_count:
        raise ValueError("grid collision audit received an unexpected feature shape")

    names = scene_config.feature_names
    result: dict[str, Any] = {}
    for role in ("inside", "outside"):
        banks: dict[str, Any] = {}
        bank_names = ("visible", "missing") if scene_config.include_track_memory else ("visible",)
        for bank in bank_names:
            indices = [
                index
                for index, name in enumerate(names)
                if name.startswith(f"{role}.{bank}.") and name.endswith(".count")
            ]
            if not indices:
                continue
            counts = values[:, indices] * float(scene_config.count_scale)
            # Feature-v2 stores exact integer cell counts divided by count_scale
            # until the configured cap.  A value above 1.5 therefore means at
            # least two distinct tracks were averaged into one cell.
            active = counts > 0.5
            collided = counts > 1.5
            tick_has_tracks = np.any(active, axis=1)
            tick_has_collision = np.any(collided, axis=1)
            represented_mass = float(np.sum(counts))
            collided_mass = float(np.sum(np.where(collided, counts, 0.0)))
            active_cells = int(np.sum(active))
            collision_cells = int(np.sum(collided))
            banks[bank] = {
                "ticks": int(len(values)),
                "ticks_with_tracks": int(np.sum(tick_has_tracks)),
                "ticks_with_collision": int(np.sum(tick_has_collision)),
                "collision_tick_fraction_all": (
                    float(np.mean(tick_has_collision)) if len(values) else 0.0
                ),
                "collision_tick_fraction_when_active": (
                    float(np.sum(tick_has_collision) / max(1, np.sum(tick_has_tracks)))
                ),
                "active_cells": active_cells,
                "collision_cells": collision_cells,
                "collision_cell_fraction": collision_cells / max(1, active_cells),
                "represented_track_mass": represented_mass,
                "represented_track_mass_in_collided_cells": collided_mass,
                "collided_track_mass_fraction": collided_mass / max(1.0, represented_mass),
                "maximum_represented_cell_occupancy": (
                    float(np.max(counts)) if counts.size else 0.0
                ),
                "occupancy_cap": float(scene_config.count_scale),
            }
        result[role] = banks
    return result


def _append_lifecycle_samples(
    samples: Sequence[SceneFeatureSample],
    *,
    tick_mask: np.ndarray | None,
    rows: list[tuple[float, ...]],
    counts: list[int],
) -> None:
    if tick_mask is not None and len(tick_mask) != len(samples):
        raise ValueError("lifecycle tick mask must match sample count")
    for index, sample in enumerate(samples):
        if tick_mask is not None and not bool(tick_mask[index]):
            continue
        count = sum(bool(value) for value in sample.lifecycle_mask)
        counts.append(count)
        rows.extend(sample.lifecycle_values[:count])


def _lifecycle_side_summary(
    rows: np.ndarray,
    counts: np.ndarray,
) -> dict[str, Any]:
    ticks = int(len(counts))
    if rows.size == 0:
        kind_counts = {kind: 0 for kind in LIFECYCLE_EVENT_KINDS}
        role_counts = {role: 0 for role in ("inside", "outside")}
        nonbootstrap_events = 0
    else:
        kind_counts = {
            kind: int(np.sum(rows[:, LIFECYCLE_FEATURES.index(f"kind.{kind}")] > 0.5))
            for kind in LIFECYCLE_EVENT_KINDS
        }
        role_counts = {
            role: int(np.sum(rows[:, LIFECYCLE_FEATURES.index(f"role.{role}")] > 0.5))
            for role in ("inside", "outside")
        }
        nonbootstrap_events = int(len(rows) - kind_counts["bootstrap"])
    return {
        "ticks": ticks,
        "ticks_with_any_event": int(np.sum(counts > 0)) if ticks else 0,
        "ticks_with_any_event_fraction": float(np.mean(counts > 0)) if ticks else 0.0,
        "maximum_events_per_tick": int(np.max(counts)) if ticks else 0,
        "events": int(len(rows)),
        "events_per_1000_ticks": float(len(rows) * 1_000.0 / max(1, ticks)),
        "nonbootstrap_events": nonbootstrap_events,
        "nonbootstrap_events_per_1000_ticks": float(
            nonbootstrap_events * 1_000.0 / max(1, ticks)
        ),
        "kind_counts": kind_counts,
        "role_counts": role_counts,
    }


def _summarize_lifecycle_domain(
    synthetic_rows: Sequence[tuple[float, ...]],
    synthetic_counts: Sequence[int],
    real_rows: Sequence[tuple[float, ...]],
    real_counts: Sequence[int],
) -> dict[str, Any]:
    feature_count = len(LIFECYCLE_FEATURES)
    synthetic = np.asarray(synthetic_rows, dtype=np.float64).reshape((-1, feature_count))
    real = np.asarray(real_rows, dtype=np.float64).reshape((-1, feature_count))
    synthetic_count_array = np.asarray(synthetic_counts, dtype=np.int64)
    real_count_array = np.asarray(real_counts, dtype=np.int64)
    bootstrap_index = LIFECYCLE_FEATURES.index("kind.bootstrap")
    synthetic_nonbootstrap = synthetic[synthetic[:, bootstrap_index] < 0.5]
    real_nonbootstrap = real[real[:, bootstrap_index] < 0.5]
    scalar_features = tuple(
        name
        for name in LIFECYCLE_FEATURES
        if not name.startswith("kind.") and not name.startswith("role.")
    )

    def comparisons(first: np.ndarray, second: np.ndarray) -> dict[str, Any]:
        return {
            name: _compare_scalar_samples(
                first[:, LIFECYCLE_FEATURES.index(name)] if len(first) else (),
                second[:, LIFECYCLE_FEATURES.index(name)] if len(second) else (),
            )
            for name in scalar_features
        }

    by_role: dict[str, Any] = {}
    for role in ("inside", "outside"):
        role_index = LIFECYCLE_FEATURES.index(f"role.{role}")
        syn_role = synthetic_nonbootstrap[
            synthetic_nonbootstrap[:, role_index] > 0.5
        ]
        real_role = real_nonbootstrap[real_nonbootstrap[:, role_index] > 0.5]
        by_role[role] = {
            "synthetic_events": int(len(syn_role)),
            "real_events": int(len(real_role)),
            "features": comparisons(syn_role, real_role),
        }

    return {
        "synthetic": _lifecycle_side_summary(synthetic, synthetic_count_array),
        "real": _lifecycle_side_summary(real, real_count_array),
        "nonbootstrap_feature_domain": comparisons(
            synthetic_nonbootstrap,
            real_nonbootstrap,
        ),
        "nonbootstrap_by_role": by_role,
    }


def run_audit(
    *,
    model_path: Path,
    synthetic_cache_path: Path,
    sources: Sequence[ReviewedSource],
    direct_traces: Sequence[DirectTraceSource] = (),
    synthetic_worlds: int = 420,
) -> dict[str, Any]:
    metadata_path = Path(f"{model_path}.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    feature_config = FeatureConfig(**metadata["feature_config"])
    scene_config = feature_config.scene_feature_config
    cache = load_cache(synthetic_cache_path)
    selected = _even_indices(len(cache.runtime_records), synthetic_worlds)

    synthetic_rows: list[np.ndarray] = []
    synthetic_event_rows: list[np.ndarray] = []
    synthetic_lifecycle_rows: list[tuple[float, ...]] = []
    synthetic_lifecycle_counts: list[int] = []
    synthetic_event_lifecycle_rows: list[tuple[float, ...]] = []
    synthetic_event_lifecycle_counts: list[int] = []
    for index in selected:
        samples = build_scene_feature_samples(cache.runtime_records[index], config=feature_config)
        features = np.asarray([sample.values for sample in samples], dtype=np.float32).reshape(
            (-1, scene_config.feature_count)
        )
        timestamps = np.asarray([sample.timestamp_ms for sample in samples], dtype=np.float64)
        synthetic_rows.append(features)
        _append_lifecycle_samples(
            samples,
            tick_mask=None,
            rows=synthetic_lifecycle_rows,
            counts=synthetic_lifecycle_counts,
        )
        intervals = [
            (float(event["timestamp_ms"]), float(event["timestamp_ms"]))
            for event in cache.label_records[index]["labels"]["events"]
        ]
        mask = _event_mask(timestamps, intervals)
        if bool(mask.any()):
            synthetic_event_rows.append(features[mask])
        _append_lifecycle_samples(
            samples,
            tick_mask=mask,
            rows=synthetic_event_lifecycle_rows,
            counts=synthetic_event_lifecycle_counts,
        )

    real_rows: list[np.ndarray] = []
    real_event_rows: list[np.ndarray] = []
    real_lifecycle_rows: list[tuple[float, ...]] = []
    real_lifecycle_counts: list[int] = []
    real_event_lifecycle_rows: list[tuple[float, ...]] = []
    real_event_lifecycle_counts: list[int] = []
    cases = [case for source in sources for case in discover_reviewed_cases(source)]
    real_case_rows: list[dict[str, Any]] = []

    def add_real_case(
        *,
        trace_path: Path,
        truth_path: Path,
        manifest_path: Path,
        truth: Mapping[str, Any],
        manifest: Mapping[str, Any],
        source_kind: str,
    ) -> None:
        built = build_spent_feature_samples(
            trace_path,
            sample_hz=feature_config.sample_hz,
            history_ms=feature_config.history_ms,
            scene_config=scene_config,
        )
        samples = built.samples
        features = np.asarray([sample.values for sample in samples], dtype=np.float32).reshape(
            (-1, scene_config.feature_count)
        )
        timestamps = np.asarray([sample.timestamp_ms for sample in samples], dtype=np.float64)
        real_rows.append(features)
        _append_lifecycle_samples(
            samples,
            tick_mask=None,
            rows=real_lifecycle_rows,
            counts=real_lifecycle_counts,
        )
        reviewed = archival_truth_for_session(truth, manifest=manifest)
        intervals = [
            (float(event["start_seconds"]) * 1_000.0, float(event["end_seconds"]) * 1_000.0)
            for event in reviewed["events"]
        ]
        mask = _event_mask(timestamps, intervals)
        if bool(mask.any()):
            real_event_rows.append(features[mask])
        _append_lifecycle_samples(
            samples,
            tick_mask=mask,
            rows=real_event_lifecycle_rows,
            counts=real_event_lifecycle_counts,
        )
        real_case_rows.append(
            {
                "source_kind": source_kind,
                "session_id": reviewed.get("session_id"),
                "trace_path": str(trace_path),
                "trace_sha256": _sha256(trace_path),
                "truth_path": str(truth_path),
                "truth_sha256": _sha256(truth_path),
                "manifest_path": str(manifest_path),
                "manifest_sha256": _sha256(manifest_path),
                "ticks": int(len(features)),
                "reviewed_events": len(intervals),
            }
        )

    for case in cases:
        add_real_case(
            trace_path=case.trace_path,
            truth_path=case.truth_path,
            manifest_path=case.manifest_path,
            truth=case.truth,
            manifest=case.manifest,
            source_kind="reviewed_archive",
        )
    for source in direct_traces:
        add_real_case(
            trace_path=source.trace_path,
            truth_path=source.truth_path,
            manifest_path=source.manifest_path,
            truth=_read_json_object(source.truth_path),
            manifest=_read_json_object(source.manifest_path),
            source_kind="direct_spent_trace",
        )

    if not real_rows:
        raise ValueError("feature-domain audit discovered no real tracker traces")

    synthetic = np.concatenate(synthetic_rows, axis=0)
    real = np.concatenate(real_rows, axis=0)
    synthetic_events = (
        np.concatenate(synthetic_event_rows, axis=0)
        if synthetic_event_rows
        else np.empty((0, scene_config.feature_count), dtype=np.float32)
    )
    real_events = (
        np.concatenate(real_event_rows, axis=0)
        if real_event_rows
        else np.empty((0, scene_config.feature_count), dtype=np.float32)
    )
    tracker_observation_domain = _tracker_observation_domain(
        synthetic_runtime_records=[cache.runtime_records[index] for index in selected],
        real_trace_paths=[Path(row["trace_path"]) for row in real_case_rows],
    )
    return {
        "schema_version": 1,
        "mode": "passage_feature_domain_audit",
        "qualification_eligible": False,
        "model": {
            "path": str(model_path),
            "sha256": _sha256(model_path),
            "metadata_sha256": _sha256(metadata_path),
            "feature_count": scene_config.feature_count,
        },
        "synthetic_cache": {
            "path": str(synthetic_cache_path),
            "manifest_sha256": _sha256(synthetic_cache_path / "manifest.json"),
            "available_worlds": len(cache.runtime_records),
            "selected_worlds": len(selected),
            "selection": "evenly_spaced_over_frozen_cache_order",
        },
        "spent_real": {
            "cases": len(real_case_rows),
            "archive_cases": len(cases),
            "direct_trace_cases": len(direct_traces),
            "case_rows": real_case_rows,
        },
        "all_ticks": _summarize_domain(synthetic, real, scene_config=scene_config),
        "crossing_context": _summarize_domain(
            synthetic_events, real_events, scene_config=scene_config
        ),
        "lifecycle_domain": {
            "all_ticks": _summarize_lifecycle_domain(
                synthetic_lifecycle_rows,
                synthetic_lifecycle_counts,
                real_lifecycle_rows,
                real_lifecycle_counts,
            ),
            "crossing_context": _summarize_lifecycle_domain(
                synthetic_event_lifecycle_rows,
                synthetic_event_lifecycle_counts,
                real_event_lifecycle_rows,
                real_event_lifecycle_counts,
            ),
        },
        "tracker_observation_domain": tracker_observation_domain,
        "limitations": [
            "This is a distribution diagnostic, not a passage accuracy or promotion gate.",
            "Real rows are already-spent development traces; direct traces may come from a current-perception rerun while archive sources may predate the current tracker build.",
            "Synthetic worlds are sampled from the frozen cache without reading identity into model features.",
            "Crossing context uses the same +/-1500 ms physical occurrence tolerance as spent scoring.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--synthetic-cache", type=Path, required=True)
    parser.add_argument("--synthetic-worlds", type=int, default=420)
    parser.add_argument("--source", type=parse_source, action="append", default=[])
    parser.add_argument(
        "--direct-trace",
        type=parse_direct_trace,
        action="append",
        default=[],
        help="Spent tracker trace as TRACE_JSONL::TRUTH_JSON::MANIFEST_JSON. May be repeated.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_audit(
        model_path=args.model,
        synthetic_cache_path=args.synthetic_cache,
        sources=args.source,
        direct_traces=args.direct_trace,
        synthetic_worlds=args.synthetic_worlds,
    )
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
