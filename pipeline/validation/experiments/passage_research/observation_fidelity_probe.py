"""Compare synthetic detector observations with saved real YOLO trace statistics.

This is a development fidelity audit, not a certification score.  It compares
observable support/dropout, confidence, scale, and high-frequency box behavior
between saved session4 raw YOLO detections and deterministic synthetic crowd
streams.  The same physical worlds are generated once per observation mode.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal, Sequence

from pipeline.validation.experiments.passage_research.crowded_harness import (
    generate_crowded_detection_stream,
    generate_crowded_worlds,
)
from pipeline.validation.experiments.passage_research.physical_harness import (
    ObservationStressProfile,
    Scene,
    calibrated_observation_stress_v1,
    calibrated_observation_stress_v2,
    installed_research_cameras,
    modest_observation_stress,
)
from pipeline.validation.experiments.passage_research.real_detector_calibration import (
    HEIGHT_BANDS,
    _height_band,
    _summary,
)


StressMode = Literal["modest", "calibrated_v1", "calibrated_v2"]


def observation_stress_profile(mode: StressMode) -> ObservationStressProfile:
    if mode == "modest":
        return modest_observation_stress()
    if mode == "calibrated_v1":
        return calibrated_observation_stress_v1()
    if mode == "calibrated_v2":
        return calibrated_observation_stress_v2()
    raise ValueError(f"unsupported observation stress mode: {mode}")


def _box_observables(row: Sequence[float]) -> dict[str, float]:
    x1, y1, x2, y2 = (float(value) for value in row[:4])
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    return {
        "center_x": ((x1 + x2) * 0.5) / 1920.0,
        "center_y": ((y1 + y2) * 0.5) / 1080.0,
        "width_fraction": width / 1920.0,
        "height_fraction": height / 1080.0,
        "confidence": float(row[4]),
    }


def _burst_lengths(values: Sequence[bool]) -> list[int]:
    bursts: list[int] = []
    current = 0
    for present in values:
        if present:
            if current:
                bursts.append(current)
                current = 0
        else:
            current += 1
    if current:
        bursts.append(current)
    return bursts


def _actor_series(stream: dict[str, Any]) -> dict[tuple[str, str], dict[int, dict[str, float]]]:
    series: dict[tuple[str, str], dict[int, dict[str, float]]] = defaultdict(dict)
    for frame_index, frame in enumerate(stream["frames"]):
        for role, payload in frame.items():
            rows = payload["rows"]
            actors = payload["actors"]
            for row_index, actor_id in enumerate(actors):
                series[(role, actor_id)][frame_index] = _box_observables(rows[row_index])
    return series


def _mode_summary(
    streams: Sequence[dict[str, Any]],
    *,
    reference_streams: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    confidence: dict[str, list[float]] = defaultdict(list)
    edge_confidence: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"edge": [], "interior": []}
    )
    confidence_by_scale: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {
            "small_lt_0.20": [],
            "medium_0.20_0.45": [],
            "large_ge_0.45": [],
        }
    )
    confidence_by_height_band: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {key: [] for key in HEIGHT_BANDS}
    )
    height: dict[str, list[float]] = defaultdict(list)
    center_second: dict[str, list[float]] = defaultdict(list)
    log_width_second: dict[str, list[float]] = defaultdict(list)
    log_height_second: dict[str, list[float]] = defaultdict(list)
    dropout_bursts: dict[str, list[int]] = defaultdict(list)
    low_confidence_bursts: dict[str, list[int]] = defaultdict(list)
    eligible: dict[str, int] = defaultdict(int)
    supported: dict[str, int] = defaultdict(int)

    for stream_index, stream in enumerate(streams):
        current = _actor_series(stream)
        reference = None if reference_streams is None else _actor_series(reference_streams[stream_index])
        keys = set(current)
        if reference is not None:
            keys |= set(reference)
        for key in keys:
            role, _actor_id = key
            values = current.get(key, {})
            reference_values = values if reference is None else reference.get(key, {})
            if reference is not None and reference_values:
                frame_indices = range(min(reference_values), max(reference_values) + 1)
                presence: list[bool] = []
                for frame_index in frame_indices:
                    if frame_index not in reference_values:
                        continue
                    eligible[role] += 1
                    is_present = frame_index in values
                    supported[role] += int(is_present)
                    presence.append(is_present)
                dropout_bursts[role].extend(_burst_lengths(presence))

            ordered = sorted(values.items())
            low_tier_presence: list[bool] = []
            previous_frame_index: int | None = None
            for _frame_index, item in ordered:
                if previous_frame_index is not None and _frame_index != previous_frame_index + 1:
                    low_confidence_bursts[role].extend(_burst_lengths([not value for value in low_tier_presence]))
                    low_tier_presence = []
                low_tier_presence.append(0.05 <= item["confidence"] < 0.30)
                previous_frame_index = _frame_index
                confidence[role].append(item["confidence"])
                height[role].append(item["height_fraction"])
                if item["height_fraction"] < 0.20:
                    scale_key = "small_lt_0.20"
                elif item["height_fraction"] < 0.45:
                    scale_key = "medium_0.20_0.45"
                else:
                    scale_key = "large_ge_0.45"
                confidence_by_scale[role][scale_key].append(item["confidence"])
                confidence_by_height_band[role][_height_band(item["height_fraction"])].append(item["confidence"])
                edge = (
                    item["center_x"] - item["width_fraction"] * 0.5 <= 2.0 / 1920.0
                    or item["center_y"] - item["height_fraction"] * 0.5 <= 2.0 / 1080.0
                    or item["center_x"] + item["width_fraction"] * 0.5 >= 1.0 - 2.0 / 1920.0
                    or item["center_y"] + item["height_fraction"] * 0.5 >= 1.0 - 2.0 / 1080.0
                )
                edge_confidence[role]["edge" if edge else "interior"].append(item["confidence"])
            if low_tier_presence:
                low_confidence_bursts[role].extend(_burst_lengths([not value for value in low_tier_presence]))
            for offset in range(2, len(ordered)):
                f0, a = ordered[offset - 2]
                f1, b = ordered[offset - 1]
                f2, c = ordered[offset]
                if f1 != f0 + 1 or f2 != f1 + 1:
                    continue
                ax = c["center_x"] - 2.0 * b["center_x"] + a["center_x"]
                ay = c["center_y"] - 2.0 * b["center_y"] + a["center_y"]
                center_second[role].append(math.hypot(ax, ay))
                log_width_second[role].append(
                    abs(
                        math.log(c["width_fraction"])
                        - 2.0 * math.log(b["width_fraction"])
                        + math.log(a["width_fraction"])
                    )
                )
                log_height_second[role].append(
                    abs(
                        math.log(c["height_fraction"])
                        - 2.0 * math.log(b["height_fraction"])
                        + math.log(a["height_fraction"])
                    )
                )

    return {
        role: {
            "eligible_actor_frames": eligible.get(role),
            "supported_actor_frames": supported.get(role),
            "support_rate_vs_ideal": (
                None if not eligible.get(role) else supported.get(role, 0) / eligible[role]
            ),
            "confidence": _summary(confidence[role]),
            "confidence_tiers": {
                "low_0.05_to_0.30": sum(0.05 <= value < 0.30 for value in confidence[role]),
                "high_ge_0.30": sum(value >= 0.30 for value in confidence[role]),
            },
            "low_confidence_burst_frames": _summary(
                [float(value) for value in low_confidence_bursts[role]]
            ),
            "confidence_by_edge": {
                key: _summary(values) for key, values in edge_confidence[role].items()
            },
            "confidence_by_scale": {
                key: {
                    **_summary(values),
                    "low_0.05_to_0.30": sum(0.05 <= value < 0.30 for value in values),
                    "high_ge_0.30": sum(value >= 0.30 for value in values),
                }
                for key, values in confidence_by_scale[role].items()
            },
            "confidence_by_height_band": {
                key: {
                    **_summary(values),
                    "low_0.05_to_0.30": sum(0.05 <= value < 0.30 for value in values),
                    "high_ge_0.30": sum(value >= 0.30 for value in values),
                }
                for key, values in confidence_by_height_band[role].items()
            },
            "height_fraction": _summary(height[role]),
            "missing_burst_frames_vs_ideal": _summary([float(v) for v in dropout_bursts[role]]),
            "temporal_second_difference": {
                "center_frame_fraction": _summary(center_second[role]),
                "absolute_log_width": _summary(log_width_second[role]),
                "absolute_log_height": _summary(log_height_second[role]),
            },
        }
        for role in ("inside", "outside")
    }


def _compact_real(real: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for slot, role in (("A", "inside"), ("B", "outside")):
        payload = real["slots"][slot]
        result[role] = {
            "support_rate_vs_tracker_presence": payload["support_rate"],
            "confidence": payload["confidence"],
            "confidence_tiers": payload.get("confidence_tiers"),
            "confidence_by_edge": payload.get("confidence_by_edge"),
            "confidence_by_scale": payload.get("confidence_by_scale"),
            "confidence_by_height_band": payload.get("confidence_by_height_band"),
            "height_fraction": payload["height_fraction"],
            "width_fraction": payload.get("width_fraction"),
            "supported_edge_counts": payload.get("supported_edge_counts"),
            "unmatched_detector_rows": payload.get("unmatched_detector_rows"),
            "missing_burst_frames_vs_tracker_presence": payload["missing_burst_frames"],
            "temporal_change_per_frame": payload.get("temporal_change_per_frame"),
            "temporal_second_difference": payload["temporal_second_difference"],
        }
    return result


def run_probe(
    *,
    count: int,
    split: str,
    real_calibration: Path,
    observation_stress: StressMode = "modest",
) -> dict[str, Any]:
    cameras = installed_research_cameras()
    scene = Scene()
    worlds = generate_crowded_worlds(count, split=split)
    ideal = [
        generate_crowded_detection_stream(world, cameras=cameras, scene=scene)
        for world in worlds
    ]
    stress_profile = observation_stress_profile(observation_stress)
    stressed = [
        generate_crowded_detection_stream(
            world,
            cameras=cameras,
            scene=scene,
            stress_profile=stress_profile,
        )
        for world in worlds
    ]
    real = json.loads(real_calibration.read_text(encoding="utf-8"))
    return {
        "schema_version": 1,
        "purpose": "development sensor-model fidelity audit; not certification",
        "worlds": count,
        "split": split,
        "real_source": str(real_calibration),
        "real": _compact_real(real),
        "synthetic_ideal": _mode_summary(ideal),
        "synthetic_stressed": _mode_summary(stressed, reference_streams=ideal),
        "observation_stress": observation_stress,
        "stress_profile": dataclasses.asdict(stress_profile),
        "limitations": [
            "Real session4 trace has limited subjects/camera conditions and is development evidence.",
            "Real support rate is conditional on tracker persistence; synthetic support rate is conditional on ideal actor detection availability.",
            "Second differences contain gait/silhouette changes as well as detector noise in both domains.",
            "This probe does not qualify false detections, detector merges/splits, or pose errors.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--split", default="observation_fidelity_dev_v1")
    parser.add_argument("--real-calibration", type=Path, required=True)
    parser.add_argument(
        "--observation-stress",
        choices=("modest", "calibrated_v1", "calibrated_v2"),
        default="modest",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_probe(
        count=args.count,
        split=args.split,
        real_calibration=args.real_calibration,
        observation_stress=args.observation_stress,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
