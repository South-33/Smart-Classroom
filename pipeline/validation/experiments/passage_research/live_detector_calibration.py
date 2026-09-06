"""Calibrate detector persistence from saved live recording + tracker samples.

The archived Aug-29 detector videos are 960x540 while production tracker
samples retain 1920x1080 boxes.  This research-only probe rescales detector
rows into the tracker frame, filters them to the production SFSORT low tier,
then measures the same support/dropout and raw temporal statistics as the
session4 calibration.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from pipeline.validation.experiments.passage_research.real_detector_calibration import (
    HEIGHT_BANDS,
    _assign_detections_to_tracks,
    _burst_lengths,
    _height_band,
    _low_confidence_bursts,
    _iou,
    _summary,
)


def analyze_live_capture(
    *,
    detections_path: Path,
    samples_path: Path,
    slot: str = "A",
    minimum_iou: float = 0.35,
    minimum_raw_confidence: float = 0.05,
) -> dict[str, Any]:
    detector = json.loads(detections_path.read_text(encoding="utf-8"))
    samples = [json.loads(line) for line in samples_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(samples) != len(detector["frames"]):
        raise ValueError(
            f"sample/detection frame count mismatch: {len(samples)} vs {len(detector['frames'])}"
        )

    tracker_size = samples[0]["tracks"][slot]["frame_size"]
    source_width, source_height = (float(tracker_size[0]), float(tracker_size[1]))
    # These archived detector files were run on the saved 960x540 videos. Infer
    # their coordinate extent from the video convention instead of matching one
    # detection box, which may not touch the frame edges.
    detector_width = source_width / 2.0
    detector_height = source_height / 2.0
    scale_x = source_width / detector_width
    scale_y = source_height / detector_height

    per_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
    confidence: list[float] = []
    heights: list[float] = []
    widths: list[float] = []
    center_step: list[float] = []
    log_width_step: list[float] = []
    log_height_step: list[float] = []
    confidence_step: list[float] = []
    center_second: list[float] = []
    log_width_second: list[float] = []
    log_height_second: list[float] = []
    unsupported_best_iou: list[float] = []
    edge_confidence: dict[str, list[float]] = {"edge": [], "interior": []}
    unmatched_detection_confidence: list[float] = []
    unmatched_detection_frames = 0
    unmatched_overlap_with_matched_detection: list[float] = []
    unmatched_overlap_with_track: list[float] = []
    unmatched_categories = Counter()
    total_raw_detections = 0
    scale_bins = {
        "small_lt_0.20": 0,
        "medium_0.20_0.45": 0,
        "large_ge_0.45": 0,
    }
    confidence_by_scale: dict[str, list[float]] = defaultdict(list)
    confidence_by_height_band: dict[str, list[float]] = defaultdict(list)

    for local_index, sample in enumerate(samples):
        raw_rows = []
        for row in detector["frames"].get(str(local_index), []):
            if float(row[4]) < minimum_raw_confidence:
                continue
            raw_rows.append(
                [
                    float(row[0]) * scale_x,
                    float(row[1]) * scale_y,
                    float(row[2]) * scale_x,
                    float(row[3]) * scale_y,
                    float(row[4]),
                    float(row[5]),
                ]
            )
        total_raw_detections += len(raw_rows)
        tracks = sample["tracks"][slot].get("tracks", [])
        track_boxes = [track["bbox"] for track in tracks]
        assignments = _assign_detections_to_tracks(track_boxes, raw_rows, minimum_iou)
        matched_detection_indices = set(assignments.values())
        matched_rows = [raw_rows[index] for index in sorted(matched_detection_indices)]
        frame_unmatched = 0
        for row_index, row in enumerate(raw_rows):
            if row_index not in matched_detection_indices:
                unmatched_detection_confidence.append(float(row[4]))
                detector_overlap = max((_iou(row, other) for other in matched_rows), default=0.0)
                track_overlap = max((_iou(row, box) for box in track_boxes), default=0.0)
                unmatched_overlap_with_matched_detection.append(detector_overlap)
                unmatched_overlap_with_track.append(track_overlap)
                if detector_overlap >= 0.30:
                    unmatched_categories["strong_duplicate_overlap_ge_0.30"] += 1
                elif detector_overlap >= 0.05:
                    unmatched_categories["partial_overlap_0.05_to_0.30"] += 1
                else:
                    unmatched_categories["isolated_overlap_lt_0.05"] += 1
                if float(row[4]) >= 0.30:
                    unmatched_categories["high_confidence_ge_0.30"] += 1
                frame_unmatched += 1
        if frame_unmatched:
            unmatched_detection_frames += 1
        for track_index, track in enumerate(tracks):
            track_id = int(track["track_id"])
            match_index = assignments.get(track_index)
            best_iou = max((_iou(track["bbox"], row) for row in raw_rows), default=0.0)
            if match_index is None:
                per_track[track_id].append(
                    {"frame_index": local_index, "supported": False, "best_iou": best_iou}
                )
                unsupported_best_iou.append(best_iou)
                continue
            row = raw_rows[match_index]
            x1, y1, x2, y2 = row[:4]
            width = max(1.0, x2 - x1)
            height = max(1.0, y2 - y1)
            item = {
                "frame_index": local_index,
                "supported": True,
                "center_x": ((x1 + x2) * 0.5) / source_width,
                "center_y": ((y1 + y2) * 0.5) / source_height,
                "width_fraction": width / source_width,
                "height_fraction": height / source_height,
                "confidence": float(row[4]),
                "edge_clipped": x1 <= 4.0 or y1 <= 4.0 or x2 >= source_width - 4.0 or y2 >= source_height - 4.0,
            }
            per_track[track_id].append(item)
            confidence.append(item["confidence"])
            heights.append(item["height_fraction"])
            widths.append(item["width_fraction"])
            if item["height_fraction"] < 0.20:
                scale_key = "small_lt_0.20"
            elif item["height_fraction"] < 0.45:
                scale_key = "medium_0.20_0.45"
            else:
                scale_key = "large_ge_0.45"
            scale_bins[scale_key] += 1
            confidence_by_scale[scale_key].append(item["confidence"])
            confidence_by_height_band[_height_band(item["height_fraction"])].append(item["confidence"])
            edge_confidence["edge" if item["edge_clipped"] else "interior"].append(item["confidence"])

    bursts: list[int] = []
    low_confidence_bursts: list[int] = []
    track_summaries: dict[str, Any] = {}
    edge_counts = {"edge": 0, "interior": 0}
    for track_id, records in sorted(per_track.items()):
        records.sort(key=lambda item: item["frame_index"])
        supported = [bool(item["supported"]) for item in records]
        track_bursts = _burst_lengths(supported)
        track_low_confidence = _low_confidence_bursts(records)
        bursts.extend(track_bursts)
        low_confidence_bursts.extend(track_low_confidence)
        for item in records:
            if item["supported"]:
                edge_counts["edge" if item["edge_clipped"] else "interior"] += 1
        supported_records = [item for item in records if item["supported"]]
        for offset in range(1, len(supported_records)):
            a, b = supported_records[offset - 1 : offset + 1]
            if b["frame_index"] != a["frame_index"] + 1:
                continue
            dx = b["center_x"] - a["center_x"]
            dy = b["center_y"] - a["center_y"]
            center_step.append(math.hypot(dx, dy))
            log_width_step.append(abs(math.log(b["width_fraction"] / a["width_fraction"])))
            log_height_step.append(abs(math.log(b["height_fraction"] / a["height_fraction"])))
            confidence_step.append(abs(b["confidence"] - a["confidence"]))
        for offset in range(2, len(supported_records)):
            a, b, c = supported_records[offset - 2 : offset + 1]
            if b["frame_index"] != a["frame_index"] + 1 or c["frame_index"] != b["frame_index"] + 1:
                continue
            ax = c["center_x"] - 2.0 * b["center_x"] + a["center_x"]
            ay = c["center_y"] - 2.0 * b["center_y"] + a["center_y"]
            center_second.append(math.hypot(ax, ay))
            log_width_second.append(
                abs(
                    math.log(c["width_fraction"])
                    - 2.0 * math.log(b["width_fraction"])
                    + math.log(a["width_fraction"])
                )
            )
            log_height_second.append(
                abs(
                    math.log(c["height_fraction"])
                    - 2.0 * math.log(b["height_fraction"])
                    + math.log(a["height_fraction"])
                )
            )
        supported_count = sum(supported)
        track_summaries[str(track_id)] = {
            "frames": len(records),
            "supported_frames": supported_count,
            "support_rate": supported_count / max(1, len(records)),
            "missing_bursts": track_bursts,
            "low_confidence_bursts": track_low_confidence,
        }

    total = sum(len(records) for records in per_track.values())
    supported_total = sum(sum(bool(item["supported"]) for item in records) for records in per_track.values())
    return {
        "schema_version": 1,
        "source": {
            "detections": str(detections_path),
            "samples": str(samples_path),
            "detector_native_floor": detector.get("confidence"),
            "analysis_confidence_floor": minimum_raw_confidence,
            "detector_fps": detector.get("native_fps"),
            "tracker_frame_size": tracker_size,
            "detector_coordinate_scale": [scale_x, scale_y],
            "model": detector.get("model"),
        },
        "slot": slot,
        "minimum_detection_to_track_iou": minimum_iou,
        "tracker_frames_with_person": total,
        "supported_tracker_frames": supported_total,
        "support_rate": supported_total / max(1, total),
        "confidence": _summary(confidence),
        "confidence_tiers": {
            "below_low_0.05": sum(value < 0.05 for value in confidence),
            "low_0.05_to_0.30": sum(0.05 <= value < 0.30 for value in confidence),
            "high_ge_0.30": sum(value >= 0.30 for value in confidence),
        },
        "height_fraction": _summary(heights),
        "width_fraction": _summary(widths),
        "supported_scale_counts": scale_bins,
        "confidence_by_scale": {
            key: {
                **_summary(confidence_by_scale[key]),
                "low_0.05_to_0.30": sum(
                    0.05 <= value < 0.30 for value in confidence_by_scale[key]
                ),
                "high_ge_0.30": sum(value >= 0.30 for value in confidence_by_scale[key]),
            }
            for key in scale_bins
        },
        "confidence_by_height_band": {
            key: {
                **_summary(confidence_by_height_band[key]),
                "low_0.05_to_0.30": sum(
                    0.05 <= value < 0.30 for value in confidence_by_height_band[key]
                ),
                "high_ge_0.30": sum(value >= 0.30 for value in confidence_by_height_band[key]),
            }
            for key in HEIGHT_BANDS
        },
        "missing_burst_frames": _summary([float(value) for value in bursts]),
        "low_confidence_burst_frames": _summary(
            [float(value) for value in low_confidence_bursts]
        ),
        "unsupported_best_iou": _summary(unsupported_best_iou),
        "supported_edge_counts": edge_counts,
        "confidence_by_edge": {
            key: _summary(values) for key, values in edge_confidence.items()
        },
        "unmatched_detector_rows": {
            "total_raw_detections": total_raw_detections,
            "unmatched_rows": len(unmatched_detection_confidence),
            "frames_with_unmatched_row": unmatched_detection_frames,
            "confidence": _summary(unmatched_detection_confidence),
            "overlap_with_matched_detection": _summary(unmatched_overlap_with_matched_detection),
            "overlap_with_tracker_box": _summary(unmatched_overlap_with_track),
            "categories": dict(unmatched_categories),
        },
        "temporal_change_per_frame": {
            "center_distance_frame_fraction": _summary(center_step),
            "absolute_log_width_ratio": _summary(log_width_step),
            "absolute_log_height_ratio": _summary(log_height_step),
            "absolute_confidence_change": _summary(confidence_step),
        },
        "temporal_second_difference": {
            "center_frame_fraction": _summary(center_second),
            "absolute_log_width": _summary(log_width_second),
            "absolute_log_height": _summary(log_height_second),
        },
        "tracks": track_summaries,
        "limitations": [
            "Only camera A was archived with raw detector video for these captures.",
            "Tracker samples are used to identify persistent local tracks, not as box ground truth.",
            "The 15 FPS recorder samples every other-ish source frame, so burst lengths are in 15 FPS frames.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--slot", default="A")
    parser.add_argument("--minimum-iou", type=float, default=0.35)
    parser.add_argument("--minimum-raw-confidence", type=float, default=0.05)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze_live_capture(
        detections_path=args.detections,
        samples_path=args.samples,
        slot=args.slot,
        minimum_iou=args.minimum_iou,
        minimum_raw_confidence=args.minimum_raw_confidence,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()




