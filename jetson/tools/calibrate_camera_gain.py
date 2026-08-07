from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Sequence

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.camera_controls import (  # noqa: E402
    camera_control_bounds,
    read_camera_control,
    write_camera_control,
)

DEFAULT_REPORT_PERCENTILES = (10.0, 25.0, 50.0, 60.0, 75.0, 90.0)

def fit_response_power(
    gains: Sequence[float],
    lumas: Sequence[float],
) -> dict[str, float | int]:
    candidates = [
        (float(gain), float(luma))
        for gain, luma in zip(gains, lumas)
        if gain > 0 and 8.0 <= luma <= 235.0
    ]
    if len(candidates) < 3:
        raise ValueError("Need at least three unsaturated samples with luma between 8 and 235")
    
    response_ceiling = max(luma for _gain, luma in candidates) * 0.95
    cutoff = next(
        (index for index, (_gain, luma) in enumerate(candidates) if luma >= response_ceiling),
        len(candidates) - 1,
    )
    usable = candidates[: cutoff + 1]
    if len(usable) < 3:
        raise ValueError("Need at least three unsaturated samples with luma between 8 and 235")
        
    log_gain = np.log(np.asarray([item[0] for item in usable], dtype=np.float64))
    log_luma = np.log(np.asarray([item[1] for item in usable], dtype=np.float64))
    gamma, intercept = np.polyfit(log_gain, log_luma, 1)
    if not math.isfinite(float(gamma)) or gamma <= 0.05:
        raise ValueError("Measured luma did not increase reliably with gain")
        
    predicted = (gamma * log_gain) + intercept
    residual = float(np.sum((log_luma - predicted) ** 2))
    total = float(np.sum((log_luma - np.mean(log_luma)) ** 2))
    r_squared = 1.0 if total <= 1e-12 else max(0.0, 1.0 - (residual / total))
    return {
        "response_gamma": round(float(gamma), 6),
        "exposure_response_power": round(float(np.clip(1.0 / gamma, 0.25, 4.0)), 6),
        "r_squared": round(r_squared, 6),
        "usable_samples": len(usable),
        "fit_max_gain": int(round(usable[-1][0])),
        "fit_max_luma": round(usable[-1][1], 4),
    }

def _meter_frame_percentiles(
    frame: np.ndarray,
    percentiles: Sequence[float],
) -> dict[float, float]:
    height, width = frame.shape[:2]
    crop = frame[
        round(height * 0.1) : round(height * 0.9),
        round(width * 0.1) : round(width * 0.9),
    ]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sampled = gray[::4, ::4]
    return {
        float(percentile): float(np.percentile(sampled, float(percentile)))
        for percentile in percentiles
    }

def _read_frames(capture: cv2.VideoCapture, count: int) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for _ in range(max(1, count)):
        ok, frame = capture.read()
        if not ok or frame is None or frame.size == 0:
            raise RuntimeError("Camera stopped delivering frames during calibration")
        frames.append(frame)
    return frames

def _frame_signature(frame: np.ndarray) -> int:
    return hash(frame[::32, ::32].tobytes())

def _read_unique_frames(
    capture: cv2.VideoCapture,
    count: int,
    *,
    timeout_seconds: float,
) -> tuple[list[np.ndarray], int, float]:
    frames: list[np.ndarray] = []
    reads = 0
    last_signature: int | None = None
    started = time.monotonic()
    while len(frames) < max(1, count):
        if time.monotonic() - started >= timeout_seconds:
            raise RuntimeError(
                f"Only received {len(frames)} distinct frames after {reads} reads "
                f"in {timeout_seconds:.2f}s"
            )
        frame = _read_frames(capture, 1)[0]
        reads += 1
        signature = _frame_signature(frame)
        if signature == last_signature:
            continue
        frames.append(frame)
        last_signature = signature
    return frames, reads, max(1e-6, time.monotonic() - started)

def _settle_capture(
    capture: cv2.VideoCapture,
    *,
    minimum_frames: int,
    minimum_seconds: float,
    timeout_seconds: float,
) -> tuple[int, int]:
    started = time.monotonic()
    distinct_frames = 0
    reads = 0
    last_signature: int | None = None
    while distinct_frames < max(1, minimum_frames) or time.monotonic() - started < minimum_seconds:
        if time.monotonic() - started >= timeout_seconds:
            raise RuntimeError(
                f"Camera did not settle after {distinct_frames} distinct frames and {reads} reads "
                f"in {timeout_seconds:.2f}s"
            )
        frame = _read_frames(capture, 1)[0]
        reads += 1
        signature = _frame_signature(frame)
        if signature != last_signature:
            distinct_frames += 1
            last_signature = signature
    return distinct_frames, reads

def _write_profile_calibration(
    config_path: Path,
    profile_id: str,
    *,
    response_power: float,
    min_gain: int,
    max_gain: int,
) -> None:
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    profile = payload.setdefault("camera", {}).setdefault("profiles", {}).setdefault(profile_id, {})
    adaptive = profile.setdefault("adaptive_exposure", {})
    adaptive["available"] = True
    adaptive["control_name"] = "gain"
    adaptive["exposure_response_power"] = round(float(response_power), 6)
    adaptive["min_exposure"] = int(min_gain)
    adaptive["max_exposure"] = int(max_gain)
    adaptive["initial_exposure"] = max(
        int(min_gain),
        min(int(adaptive.get("initial_exposure", 100)), int(max_gain)),
    )
    
    temporary = config_path.with_suffix(config_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(config_path)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit the manual UVC gain-to-luma response. Close SmartCampus and keep the "
            "camera/lighting completely still while this runs."
        )
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--gains", type=int, nargs="+")
    parser.add_argument("--settle-frames", type=int, default=8)
    parser.add_argument("--settle-seconds", type=float, default=0.35)
    parser.add_argument("--sample-frames", type=int, default=8)
    parser.add_argument(
        "--percentile",
        type=float,
        default=25.0,
        help="Percentile used for the fitted response; 25 tracks shadowed faces better than scene median.",
    )
    parser.add_argument(
        "--minimum-r-squared",
        type=float,
        default=0.95,
        help="Reject the calibration before writing config when the response fit is weaker.",
    )
    parser.add_argument(
        "--write-config",
        type=Path,
        help="Optional runtime config to update with the fitted response power.",
    )
    parser.add_argument(
        "--profile-id",
        default="jetson_arducam_b0497_1080p60_yuyv",
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    camera_index = int(args.camera)
    
    bounds = camera_control_bounds(camera_index, "gain")
    if bounds is None:
        raise RuntimeError("Camera does not report Gain bounds")
    min_gain, max_gain = bounds
    
    if args.gains:
        sweep_gains = sorted({
            min_gain,
            max_gain,
            *(int(value) for value in args.gains if min_gain <= int(value) <= max_gain),
        })
    else:
        # Generate logarithmic sweep points
        if max_gain - min_gain > 500:
            sweep_gains = sorted(list({
                min_gain,
                max_gain,
                100, 200, 400, 800, 1600, 3200, 6400, 10000, 16000
            }))
            sweep_gains = [g for g in sweep_gains if min_gain <= g <= max_gain]
        else:
            sweep_gains = sorted(list({
                min_gain,
                max_gain,
                1, 5, 10, 20, 35, 50, 70, 85, 100
            }))
            sweep_gains = [g for g in sweep_gains if min_gain <= g <= max_gain]

    original_gain = int(round(float(read_camera_control(camera_index, "gain"))))
    
    capture = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open VideoCapture({camera_index})")
    
    try:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(args.width))
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(args.height))
        capture.set(cv2.CAP_PROP_FPS, float(args.fps))
        
        # Settle camera startup
        print(f"Settling camera {camera_index}...")
        _settle_capture(capture, minimum_frames=15, minimum_seconds=0.75, timeout_seconds=4.0)
        
        lumas: list[float] = []
        actual_gains: list[int] = []
        
        print("\nStarting Gain Sweep...")
        print("Gain     | Readback | Mean Luma (25th pct)")
        print("-" * 40)
        
        for g in sweep_gains:
            write_camera_control(camera_index, "gain", g)
            _settle_capture(
                capture,
                minimum_frames=int(args.settle_frames),
                minimum_seconds=float(args.settle_seconds),
                timeout_seconds=2.0,
            )
            
            # Read unique frames and average luma
            frames, _, _ = _read_unique_frames(capture, int(args.sample_frames), timeout_seconds=2.0)
            sample_lumas = [
                _meter_frame_percentiles(frame, [args.percentile])[args.percentile]
                for frame in frames
            ]
            luma = float(np.mean(sample_lumas))
            readback = int(round(float(read_camera_control(camera_index, "gain"))))
            
            print(f"{g:<8} | {readback:<8} | {luma:<10.2f}")
            lumas.append(luma)
            actual_gains.append(readback)
            
        fit = fit_response_power(actual_gains, lumas)
        print("\nCalibration successful:")
        print(f"  Fitted Response Power: {fit['exposure_response_power']}")
        print(f"  R-Squared Quality:     {fit['r_squared']}")
        print(f"  Usable samples:        {fit['usable_samples']}")
        
        if args.write_config:
            if fit["r_squared"] < args.minimum_r_squared:
                print(f"WARNING: Fit quality {fit['r_squared']} below target {args.minimum_r_squared}, not writing config.")
            else:
                _write_profile_calibration(
                    args.write_config,
                    args.profile_id,
                    response_power=float(fit["exposure_response_power"]),
                    min_gain=min_gain,
                    max_gain=max_gain,
                )
                print(f"Wrote calibration to: {args.write_config}")
                
    finally:
        capture.release()
        try:
            write_camera_control(camera_index, "gain", original_gain)
        except Exception:
            pass

if __name__ == "__main__":
    main()
