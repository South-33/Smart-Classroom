"""Audit anonymous per-track handoff-relative features across synthetic and real data.

This is a representation diagnostic, not a qualification gate.  It compares
the same individual visible ``SceneTrack`` states before and after a camera-
specific handoff calibration transform.  Synthetic calibration is derived only
from the physical doorway volume plus the fixed nominal camera model; real
calibration comes from the checked-in installed handoff zones.  Truth is used
only to select crossing-context timestamps, never to construct model features.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
for _import_root in (_REPO_ROOT, _PIPELINE_SRC):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from smartcampus.passage.features import SceneFrame, SceneTrack
from smartcampus.passage.logic import HandoffZone

from .feature_domain_audit import _compare_scalar_samples, _even_indices
from .physical_harness import (
    Scene,
    geometry_calibration,
    installed_research_cameras,
    production_zones,
)
from .spent_trace_passage_replay import (
    archival_truth_for_session,
    build_spent_scene_frames,
)
from .synthetic_scene_event_model import build_scene_frames, load_cache


RAW_FEATURES = ("center_x", "foot_y", "box_height")
ZONE_FEATURES = (
    "x_coordinate",
    "x_interval_distance",
    "foot_coordinate",
    "foot_interval_distance",
    "height_ratio",
    "height_margin",
)
CONTEXT_TOLERANCE_MS = 1_500.0


def _read_json(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _coordinate(value: float, minimum: float, maximum: float) -> float:
    width = float(maximum) - float(minimum)
    if width <= 0.0:
        raise ValueError("handoff interval must have positive width")
    return (float(value) - float(minimum)) / width


def _interval_distance(coordinate: float) -> float:
    """Signed distance from [0, 1], with zero meaning inside the interval."""

    if coordinate < 0.0:
        return coordinate
    if coordinate > 1.0:
        return coordinate - 1.0
    return 0.0


def zone_relative_features(track: SceneTrack, zone: HandoffZone) -> dict[str, float]:
    """Convert one anonymous track to continuous handoff-relative coordinates."""

    x_coordinate = _coordinate(track.center_x, zone.minimum_x, zone.maximum_x)
    foot_coordinate = _coordinate(
        track.foot_y,
        zone.minimum_foot_y,
        zone.maximum_foot_y,
    )
    minimum_height = max(1e-6, float(zone.minimum_box_height))
    height_ratio = float(track.box_height) / minimum_height
    return {
        "x_coordinate": x_coordinate,
        "x_interval_distance": _interval_distance(x_coordinate),
        "foot_coordinate": foot_coordinate,
        "foot_interval_distance": _interval_distance(foot_coordinate),
        "height_ratio": height_ratio,
        "height_margin": height_ratio - 1.0,
    }


def _event_mask(
    timestamps_ms: np.ndarray,
    intervals_ms: Sequence[tuple[float, float]],
    *,
    tolerance_ms: float = CONTEXT_TOLERANCE_MS,
) -> np.ndarray:
    mask = np.zeros(len(timestamps_ms), dtype=bool)
    for start_ms, end_ms in intervals_ms:
        mask |= (timestamps_ms >= start_ms - tolerance_ms) & (
            timestamps_ms <= end_ms + tolerance_ms
        )
    return mask


def _collect_tracks(
    frames: Sequence[SceneFrame],
    *,
    zones: Mapping[str, HandoffZone],
    context_mask: np.ndarray | None = None,
) -> dict[str, dict[str, list[float]]]:
    if context_mask is not None and len(context_mask) != len(frames):
        raise ValueError("context mask must match scene frame count")
    result = {
        role: {
            **{name: [] for name in RAW_FEATURES},
            **{name: [] for name in ZONE_FEATURES},
        }
        for role in ("inside", "outside")
    }
    for frame_index, frame in enumerate(frames):
        if context_mask is not None and not bool(context_mask[frame_index]):
            continue
        for camera in frame.cameras:
            zone = zones[camera.camera_role]
            for track in camera.tracks:
                if not track.visible:
                    continue
                raw = {
                    "center_x": float(track.center_x),
                    "foot_y": float(track.foot_y),
                    "box_height": float(track.box_height),
                }
                relative = zone_relative_features(track, zone)
                for name, value in (*raw.items(), *relative.items()):
                    if np.isfinite(value):
                        result[camera.camera_role][name].append(float(value))
    return result


def _merge_track_values(
    destination: dict[str, dict[str, list[float]]],
    source: Mapping[str, Mapping[str, Iterable[float]]],
) -> None:
    for role, features in source.items():
        for name, values in features.items():
            destination[role][name].extend(float(value) for value in values)


def _empty_values() -> dict[str, dict[str, list[float]]]:
    return {
        role: {
            **{name: [] for name in RAW_FEATURES},
            **{name: [] for name in ZONE_FEATURES},
        }
        for role in ("inside", "outside")
    }


def _comparisons(
    synthetic: Mapping[str, Mapping[str, Sequence[float]]],
    real: Mapping[str, Mapping[str, Sequence[float]]],
) -> dict[str, Any]:
    by_role: dict[str, Any] = {}
    for role in ("inside", "outside"):
        by_role[role] = {
            name: _compare_scalar_samples(synthetic[role][name], real[role][name])
            for name in (*RAW_FEATURES, *ZONE_FEATURES)
        }
    return by_role


def _drift_score(row: Mapping[str, Any]) -> float | None:
    value = row.get("quantile_drift_score")
    return None if value is None else float(value)


def _paired_drift_summary(comparisons: Mapping[str, Any]) -> dict[str, Any]:
    pairs = {
        "center_x_to_x_coordinate": ("center_x", "x_coordinate"),
        "foot_y_to_foot_coordinate": ("foot_y", "foot_coordinate"),
        "box_height_to_height_ratio": ("box_height", "height_ratio"),
    }
    result: dict[str, Any] = {}
    for role in ("inside", "outside"):
        role_rows: dict[str, Any] = {}
        for label, (raw_name, relative_name) in pairs.items():
            raw = _drift_score(comparisons[role][raw_name])
            relative = _drift_score(comparisons[role][relative_name])
            role_rows[label] = {
                "raw_quantile_drift_score": raw,
                "relative_quantile_drift_score": relative,
                "relative_minus_raw": (
                    None if raw is None or relative is None else relative - raw
                ),
                "fractional_reduction": (
                    None
                    if raw is None or relative is None or raw <= 0.0
                    else (raw - relative) / raw
                ),
            }
        result[role] = role_rows
    return result


def run_audit(
    *,
    synthetic_cache_path: Path,
    case_receipt_path: Path,
    config_path: Path,
    synthetic_worlds: int = 420,
) -> dict[str, Any]:
    cache = load_cache(synthetic_cache_path)
    selected = _even_indices(len(cache.runtime_records), synthetic_worlds)
    config = _read_json(config_path)
    real_zones = production_zones(dict(config))
    synthetic_calibration = geometry_calibration(installed_research_cameras(), Scene())
    synthetic_zones = synthetic_calibration.zones

    synthetic_all = _empty_values()
    synthetic_crossing = _empty_values()
    for index in selected:
        frames = build_scene_frames(cache.runtime_records[index])
        labels = cache.label_records[index]
        intervals = [
            (float(event["timestamp_ms"]), float(event["timestamp_ms"]))
            for event in labels["labels"]["events"]
        ]
        timestamps = np.asarray([frame.timestamp_ms for frame in frames], dtype=np.float64)
        _merge_track_values(
            synthetic_all,
            _collect_tracks(frames, zones=synthetic_zones),
        )
        if intervals:
            _merge_track_values(
                synthetic_crossing,
                _collect_tracks(
                    frames,
                    zones=synthetic_zones,
                    context_mask=_event_mask(timestamps, intervals),
                ),
            )

    case_receipt = _read_json(case_receipt_path)
    cases = case_receipt.get("cases") or ()
    if not isinstance(cases, Sequence) or isinstance(cases, (str, bytes)):
        raise ValueError("case receipt must contain a cases array")
    real_all = _empty_values()
    real_crossing = _empty_values()
    case_rows: list[dict[str, Any]] = []
    for case in cases:
        if not isinstance(case, Mapping):
            raise ValueError("case receipt contains a non-object case")
        trace_path = Path(str(case["trace_path"]))
        truth_path = Path(str(case["truth_path"]))
        manifest_path = Path(str(case["manifest_path"]))
        built = build_spent_scene_frames(trace_path)
        truth = archival_truth_for_session(
            _read_json(truth_path),
            manifest=_read_json(manifest_path),
        )
        intervals = [
            (
                float(event["start_seconds"]) * 1_000.0,
                float(event["end_seconds"]) * 1_000.0,
            )
            for event in truth["events"]
        ]
        timestamps = np.asarray(
            [frame.timestamp_ms for frame in built.frames],
            dtype=np.float64,
        )
        _merge_track_values(real_all, _collect_tracks(built.frames, zones=real_zones))
        if intervals:
            _merge_track_values(
                real_crossing,
                _collect_tracks(
                    built.frames,
                    zones=real_zones,
                    context_mask=_event_mask(timestamps, intervals),
                ),
            )
        case_rows.append(
            {
                "session_id": truth.get("session_id"),
                "trace_path": str(trace_path),
                "frames": len(built.frames),
                "truth_events": len(intervals),
            }
        )

    all_comparisons = _comparisons(synthetic_all, real_all)
    crossing_comparisons = _comparisons(synthetic_crossing, real_crossing)
    return {
        "schema_version": 1,
        "mode": "zone_relative_track_domain_audit",
        "qualification_eligible": False,
        "representation": {
            "raw_features": list(RAW_FEATURES),
            "zone_relative_features": list(ZONE_FEATURES),
            "track_selection": "individual visible anonymous SceneTrack rows; no grid averaging",
            "truth_usage": "context-window selection only; never feature construction",
        },
        "calibration": {
            "real": {
                "source": str(config_path),
                "zones": {role: dataclasses.asdict(zone) for role, zone in real_zones.items()},
            },
            "synthetic": {
                "source": "physical_harness.geometry_calibration(installed_research_cameras(), Scene())",
                "zones": {
                    role: dataclasses.asdict(zone) for role, zone in synthetic_zones.items()
                },
                "doorway_line_fit_rmse": synthetic_calibration.doorway_line_fit_rmse,
                "label_free": True,
            },
        },
        "synthetic": {
            "cache": str(synthetic_cache_path),
            "available_worlds": len(cache.runtime_records),
            "selected_worlds": len(selected),
            "selection": "evenly_spaced_over_frozen_cache_order",
        },
        "spent_real": {
            "case_receipt": str(case_receipt_path),
            "cases": case_rows,
        },
        "all_visible_tracks": {
            "comparisons": all_comparisons,
            "paired_drift": _paired_drift_summary(all_comparisons),
        },
        "crossing_context_visible_tracks": {
            "context_tolerance_ms": CONTEXT_TOLERANCE_MS,
            "comparisons": crossing_comparisons,
            "paired_drift": _paired_drift_summary(crossing_comparisons),
        },
        "limitations": [
            "This is a representation-domain audit, not a passage accuracy gate.",
            "Synthetic nominal calibration inherits the known approximate research camera model; normalization is tested rather than assumed to repair that model.",
            "The six real sessions are already-spent development evidence and are too small for qualification.",
            "Absolute motion fields are intentionally not normalized in this first audit; the question is whether handoff-relative geometry itself transfers better.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-cache", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--synthetic-worlds", type=int, default=420)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_audit(
        synthetic_cache_path=args.synthetic_cache,
        case_receipt_path=args.cases,
        config_path=args.config,
        synthetic_worlds=args.synthetic_worlds,
    )
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
