"""ARCHIVED legacy denoise/tracker stability benchmark.

This depends on the removed experiment-era ``benchmark_raw_denoise`` helpers
and the old single-stream tracker backend. It is retained only as historical
reference and is not a runnable production-equivalent benchmark.

YOLO26s tracking stability benchmark on raw denoised Arducam frames.

This script evaluates how different low-light denoise strategies affect
downstream YOLO tracking stability, specifically looking at:
- Track count stability (ideal is exactly 1 person)
- Track ID fragmentation (number of unique tracks generated)
- BBox center jitter (frame-to-frame center pixel drift)
- BBox area variance (frame-to-frame size stability)
- Detection/tracking confidence stability

Usage:
    python tools/benchmark_tracker_stability.py --person-dir "Arducam Noise/ardu_noise_capture_2026-05-21T18-17-09"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Import strategies from benchmark_raw_denoise
try:
    from tools.benchmark_raw_denoise import (
        load_png_frames,
        Baseline,
        GaussianBlur,
        MedianBlur,
        BilateralFilter,
        ChromaBox,
        ChromaMedian,
        ChromaPlusLumaSmooth,
        DownsampleBoxUpsample,
        GuidedFilter,
        LumaBilateralChromaBox,
        GaussianChromaBox,
        TemporalAlphaBlend,
        MotionMaskedTemporalAvg,
        TemporalMedian3,
        ChromaSpatialTemporalLuma,
        SpatialPlusMotionMaskedTemporal,
        DownsampleGuidedFilter,
    )
except ImportError as exc:
    print(f"Error importing denoise strategies from benchmark_raw_denoise.py: {exc}")
    sys.exit(1)

from smartcampus.backends.ultralytics_tracker import UltralyticsTrackerBackend  # noqa: E402


def _load_config(path: Path) -> dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def compute_bbox_center(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def compute_bbox_area(bbox: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = bbox
    return float(max(0, x2 - x1) * max(0, y2 - y1))


@dataclass
class TrackerStabilityResult:
    strategy_name: str
    unique_tracks: int
    active_frames: int
    total_frames: int
    mean_person_count: float
    std_person_count: float
    max_person_count: int
    ghost_frames: int  # frames where person_count > 1
    mean_bbox_center_drift: float  # average frame-to-frame center drift of the same track
    mean_bbox_area_drift_pct: float  # average frame-to-frame area change % of same track
    mean_confidence: float
    std_confidence: float
    execution_time_ms: float


def run_tracking_stability_benchmark(
    frames: list[np.ndarray],
    strategy: Any,
    model_name: str,
    tracker_name: str,
    confidence: float,
    detector_max_side: int | None,
    detector_iou: float | None,
) -> TrackerStabilityResult:
    # Reset strategy state
    strategy.reset()

    # Create a fresh tracker backend for this strategy to ensure no carried state
    tracker = UltralyticsTrackerBackend(
        model_name=model_name,
        tracker_name=tracker_name,
        confidence=confidence,
        detector_max_side=detector_max_side,
        detector_iou=detector_iou,
    )

    total_frames = len(frames)
    person_counts: list[int] = []
    unique_track_ids: set[int] = set()
    active_frames = 0
    ghost_frames = 0
    confidences: list[float] = []

    # Map to track previous bbox per track ID to compute drift
    prev_bbox_center: dict[int, tuple[float, float]] = {}
    prev_bbox_area: dict[int, float] = {}

    center_drift_samples: list[float] = []
    area_drift_samples: list[float] = []

    strategy_times_ms: list[float] = []

    # Process all frames
    for i, frame in enumerate(frames):
        # Apply denoise
        t0 = time.perf_counter()
        denoised = strategy.denoise(frame)
        strategy_times_ms.append((time.perf_counter() - t0) * 1000.0)

        # Run tracker
        tracks = tracker.track(denoised)

        person_count = len(tracks)
        person_counts.append(person_count)

        if person_count > 0:
            active_frames += 1
            if person_count > 1:
                ghost_frames += 1

        for track in tracks:
            unique_track_ids.add(track.track_id)
            confidences.append(track.confidence)

            center = compute_bbox_center(track.bbox)
            area = compute_bbox_area(track.bbox)

            # Compute drift if the same track ID was seen in the previous frame
            if track.track_id in prev_bbox_center:
                p_center = prev_bbox_center[track.track_id]
                p_area = prev_bbox_area[track.track_id]

                # Center distance (Euclidean)
                drift_dist = float(np.sqrt((center[0] - p_center[0]) ** 2 + (center[1] - p_center[1]) ** 2))
                center_drift_samples.append(drift_dist)

                # Area change ratio
                if p_area > 0:
                    area_pct = float(abs(area - p_area) / p_area * 100.0)
                    area_drift_samples.append(area_pct)

            # Store current coordinates for next frame
            prev_bbox_center[track.track_id] = center
            prev_bbox_area[track.track_id] = area

        # Clear previous records for any track ID NOT seen in this frame
        current_ids = {track.track_id for track in tracks}
        for tid in list(prev_bbox_center.keys()):
            if tid not in current_ids:
                del prev_bbox_center[tid]
                del prev_bbox_area[tid]

    # Calculate metrics
    mean_person = float(np.mean(person_counts)) if person_counts else 0.0
    std_person = float(np.std(person_counts)) if person_counts else 0.0
    max_person = int(np.max(person_counts)) if person_counts else 0

    mean_drift = float(np.mean(center_drift_samples)) if center_drift_samples else 0.0
    mean_area_drift = float(np.mean(area_drift_samples)) if area_drift_samples else 0.0

    mean_conf = float(np.mean(confidences)) if confidences else 0.0
    std_conf = float(np.std(confidences)) if confidences else 0.0

    avg_exec_ms = float(np.mean(strategy_times_ms)) if strategy_times_ms else 0.0

    return TrackerStabilityResult(
        strategy_name=strategy.name(),
        unique_tracks=len(unique_track_ids),
        active_frames=active_frames,
        total_frames=total_frames,
        mean_person_count=mean_person,
        std_person_count=std_person,
        max_person_count=max_person,
        ghost_frames=ghost_frames,
        mean_bbox_center_drift=mean_drift,
        mean_bbox_area_drift_pct=mean_area_drift,
        mean_confidence=mean_conf,
        std_confidence=std_conf,
        execution_time_ms=avg_exec_ms,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="YOLO26s tracking stability benchmark on raw denoised Arducam frames.",
    )
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "config.json")
    parser.add_argument("--person-dir", type=str,
                        default="Arducam Noise/ardu_noise_capture_2026-05-21T18-17-09",
                        help="Directory with person-moving PNG captures")
    parser.add_argument("--max-frames", type=int, default=44,
                        help="Max frames to load")
    parser.add_argument("--alpha-list", type=str, default="0.25,0.3,0.4",
                        help="Comma-separated TemporalIIR alpha values to evaluate")
    parser.add_argument("--output-json", type=str, default="output/denoise_benchmark/tracker_stability.json",
                        help="Path to save results JSON")
    args = parser.parse_args()

    # Load configuration
    config = _load_config(args.config)
    model_name = str(config.get("model", {}).get("yolo_model") or "models/person/yolo26s.pt")
    tracker_name = str(config.get("model", {}).get("tracker") or "configs/bytetrack_live.yaml")
    confidence = float(config.get("model", {}).get("person_confidence") or 0.25)
    detector_iou = config.get("model", {}).get("detector_iou")
    detector_max_side = config.get("model", {}).get("detector_max_side")

    # Override defaults for testing stability
    # If confidence in config is too low/high, we want to run at default 0.25 for standard comparisons,
    # but using the real config is best. Let's make sure it's at least 0.25 to avoid noise floor boxes.
    if confidence < 0.2:
        print(f"Warning: config.json has low person_confidence ({confidence}). Using 0.25 for benchmark.")
        confidence = 0.25

    detector_iou = float(detector_iou) if detector_iou is not None else None
    detector_max_side = int(detector_max_side) if detector_max_side is not None else None

    person_dir = Path(args.person_dir)
    if not person_dir.exists():
        print(f"Error: Directory {person_dir} does not exist.")
        sys.exit(1)

    print(f"Loading person clip frames from {person_dir}...")
    frames, meta = load_png_frames(person_dir, args.max_frames)
    if not frames:
        print("Error: No frames loaded.")
        sys.exit(1)

    alpha_values = [
        float(item.strip())
        for item in args.alpha_list.split(",")
        if item.strip()
    ]

    # Top candidates selected from the denoise tournament.
    benchmark_roster = [
        ("Baseline (raw)", Baseline()),
        *[(f"TemporalIIR alpha={alpha:g}", TemporalAlphaBlend(alpha)) for alpha in alpha_values],
        ("ChromaBox 5x5 everywhere", ChromaBox(5, dark_thresh=None)),
        ("ChromaBox 7x7 everywhere", ChromaBox(7, dark_thresh=None)),
        ("DsBox scale=0.5 k=7", DownsampleBoxUpsample(0.5, 7)),
        ("ChromaBox5+TemporalY a=0.4", ChromaSpatialTemporalLuma(5, 0.4)),
        ("Y-gauss3+CrCb-box5", GaussianChromaBox(3, 5)),
        ("Y-gauss3+CrCb-box5+MotionTemp", SpatialPlusMotionMaskedTemporal(GaussianChromaBox(3, 5), 0.3, 15)),
    ]

    print(f"\n====================================================================================================")
    print(f"YOLO26s TRACKING STABILITY TOURNEY ON RAW NOISY CLIP (flipV={meta.get('flipV', False)})")
    print(f"Model: {model_name} | Tracker: {tracker_name} | Conf: {confidence} | MaxSide: {detector_max_side}")
    print(f"====================================================================================================\n")

    results: list[TrackerStabilityResult] = []

    for label, strategy in benchmark_roster:
        print(f"Evaluating strategy: {label}...")
        t_start = time.perf_counter()
        res = run_tracking_stability_benchmark(
            frames=frames,
            strategy=strategy,
            model_name=model_name,
            tracker_name=tracker_name,
            confidence=confidence,
            detector_max_side=detector_max_side,
            detector_iou=detector_iou,
        )
        results.append(res)
        total_eval_time = time.perf_counter() - t_start
        print(f"  Done in {total_eval_time:.1f}s | Tracks={res.unique_tracks} | "
              f"MeanCount={res.mean_person_count:.2f} | CenterDrift={res.mean_bbox_center_drift:.2f} px")

    # Print results table
    print(f"\n{'=' * 155}")
    print(f"TRACKING STABILITY LEADERBOARD (ordered by unique track count - lower is better, ideal is 1)")
    print(f"{'=' * 155}")
    print(f"{'Strategy':<35} | "
          f"{'Tracks':>6} | {'ActFrm':>6} / {'Tot':>3} | "
          f"{'MeanCount':>9} {'StdCount':>8} {'Max':>4} | "
          f"{'GhostFrm':>8} | "
          f"{'CtrDrift':>8} {'AreaDrift%':>10} | "
          f"{'Conf':>5} +/- {'Std':>4} | "
          f"{'Denoise ms':>10}")
    print("-" * 155)

    # Sort results by unique tracks (fewer track id switches/fragmentation is better),
    # and secondarily by mean_person_count deviation from 1.0, and thirdly by bbox center drift
    sorted_results = sorted(results, key=lambda r: (r.unique_tracks, abs(r.mean_person_count - 1.0), r.mean_bbox_center_drift))

    for r in sorted_results:
        print(f"{r.strategy_name:<35} | "
              f"{r.unique_tracks:>6} | {r.active_frames:>6} / {r.total_frames:>3} | "
              f"{r.mean_person_count:>9.2f} {r.std_person_count:>8.2f} {r.max_person_count:>4} | "
              f"{r.ghost_frames:>8} | "
              f"{r.mean_bbox_center_drift:>8.2f} {r.mean_bbox_area_drift_pct:>10.1f} | "
              f"{r.mean_confidence:>5.2f} +/- {r.std_confidence:>4.2f} | "
              f"{r.execution_time_ms:>10.2f}")
    print("-" * 155)

    # Summary analysis
    print("\nKey Takeaways:")
    baseline_res = [r for r in results if r.strategy_name == "Baseline (raw)"][0]
    candidate_results = [r for r in results if r.strategy_name != "Baseline (raw)"]
    best_res = sorted(
        candidate_results,
        key=lambda r: (
            r.unique_tracks,
            r.ghost_frames,
            abs(r.mean_person_count - 1.0),
            -r.active_frames,
            r.mean_bbox_center_drift,
            r.execution_time_ms,
        ),
    )[0]

    print(f"- Raw Baseline tracker generated {baseline_res.unique_tracks} separate track IDs for a single moving person.")
    print(f"  This is a track fragmentation rate of {baseline_res.unique_tracks - 1} re-identifications!")
    print(f"  Average step-to-step center drift is {baseline_res.mean_bbox_center_drift:.2f} pixels.")

    print(f"- Best candidate by tracker stability: {best_res.strategy_name}, with {best_res.unique_tracks} track IDs and {best_res.ghost_frames} ghost frames.")
    reduction = (baseline_res.unique_tracks - best_res.unique_tracks) / baseline_res.unique_tracks * 100.0 if baseline_res.unique_tracks > 0 else 0
    print(f"  This is a {reduction:.1f}% reduction in track fragmentation!")
    drift_reduction = (baseline_res.mean_bbox_center_drift - best_res.mean_bbox_center_drift) / baseline_res.mean_bbox_center_drift * 100.0 if baseline_res.mean_bbox_center_drift > 0 else 0
    print(f"  Step-to-step center drift changed from {baseline_res.mean_bbox_center_drift:.2f} to {best_res.mean_bbox_center_drift:.2f} pixels ({drift_reduction:.1f}%).")

    temporal_results = [r for r in candidate_results if r.strategy_name.startswith("TemporalIIR ")]
    if temporal_results:
        best_temporal = sorted(
            temporal_results,
            key=lambda r: (
                r.unique_tracks,
                r.ghost_frames,
                abs(r.mean_person_count - 1.0),
                -r.active_frames,
                r.mean_bbox_center_drift,
            ),
        )[0]
        print(f"- Best TemporalIIR candidate: {best_temporal.strategy_name}, "
              f"{best_temporal.active_frames}/{best_temporal.total_frames} active frames, "
              f"{best_temporal.ghost_frames} ghost frames, "
              f"{best_temporal.mean_bbox_center_drift:.2f}px center drift.")

    # Save results
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized_results = [
        {
            "strategy_name": r.strategy_name,
            "unique_tracks": r.unique_tracks,
            "active_frames": r.active_frames,
            "total_frames": r.total_frames,
            "mean_person_count": r.mean_person_count,
            "std_person_count": r.std_person_count,
            "max_person_count": r.max_person_count,
            "ghost_frames": r.ghost_frames,
            "mean_bbox_center_drift": r.mean_bbox_center_drift,
            "mean_bbox_area_drift_pct": r.mean_bbox_area_drift_pct,
            "mean_confidence": r.mean_confidence,
            "std_confidence": r.std_confidence,
            "execution_time_ms": r.execution_time_ms,
        }
        for r in results
    ]
    with open(output_path, "w") as f:
        json.dump(serialized_results, f, indent=2)
    print(f"\nSaved JSON results to {output_path}")


if __name__ == "__main__":
    main()
