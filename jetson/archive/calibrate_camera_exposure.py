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

from smartcampus.cameras.camera_controls import (  # noqa: E402
    camera_control_bounds,
    read_camera_control,
    write_camera_control,
)


DEFAULT_EXPOSURES = (
    20,
    30,
    45,
    65,
    90,
    125,
    175,
    240,
    320,
    400,
    550,
    700,
    800,
    1000,
    1500,
    2500,
    4000,
    6500,
)
DEFAULT_REPORT_PERCENTILES = (10.0, 25.0, 50.0, 60.0, 75.0, 90.0)


def fit_response_power(
    exposures: Sequence[float],
    lumas: Sequence[float],
) -> dict[str, float | int]:
    candidates = [
        (float(exposure), float(luma))
        for exposure, luma in zip(exposures, lumas)
        if exposure > 0 and 8.0 <= luma <= 235.0
    ]
    if not candidates:
        raise ValueError("Need at least three unsaturated samples with luma between 8 and 235")
    response_ceiling = max(luma for _exposure, luma in candidates) * 0.95
    cutoff = next(
        (index for index, (_exposure, luma) in enumerate(candidates) if luma >= response_ceiling),
        len(candidates) - 1,
    )
    usable = candidates[: cutoff + 1]
    if len(usable) < 3:
        raise ValueError("Need at least three unsaturated samples with luma between 8 and 235")
    log_exposure = np.log(np.asarray([item[0] for item in usable], dtype=np.float64))
    log_luma = np.log(np.asarray([item[1] for item in usable], dtype=np.float64))
    gamma, intercept = np.polyfit(log_exposure, log_luma, 1)
    if not math.isfinite(float(gamma)) or gamma <= 0.05:
        raise ValueError("Measured luma did not increase reliably with exposure")
    predicted = (gamma * log_exposure) + intercept
    residual = float(np.sum((log_luma - predicted) ** 2))
    total = float(np.sum((log_luma - np.mean(log_luma)) ** 2))
    r_squared = 1.0 if total <= 1e-12 else max(0.0, 1.0 - (residual / total))
    return {
        "response_gamma": round(float(gamma), 6),
        "exposure_response_power": round(float(np.clip(1.0 / gamma, 0.25, 4.0)), 6),
        "r_squared": round(r_squared, 6),
        "usable_samples": len(usable),
        "fit_max_exposure": int(round(usable[-1][0])),
        "fit_max_luma": round(usable[-1][1], 4),
    }


def validate_fit_quality(fit: dict[str, float | int], minimum_r_squared: float) -> None:
    r_squared = float(fit["r_squared"])
    if r_squared < minimum_r_squared:
        raise ValueError(
            f"Exposure response fit is too weak: r_squared={r_squared:.4f} "
            f"< required {minimum_r_squared:.4f}"
        )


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


def _restore_controls(camera_index: int, controls: dict[str, int]) -> None:
    write_camera_control(camera_index, "auto_exposure", 1)
    write_camera_control(
        camera_index,
        "exposure_time_absolute",
        controls["exposure_time_absolute"],
    )
    write_camera_control(
        camera_index,
        "backlight_compensation",
        controls["backlight_compensation"],
    )
    write_camera_control(camera_index, "auto_exposure", controls["auto_exposure"])


def _assert_exposure_owned_profile(config_path: Path, profile_id: str) -> None:
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    profile = payload.get("camera", {}).get("profiles", {}).get(profile_id, {})
    adaptive = profile.get("adaptive_exposure", {})
    control_name = str(adaptive.get("control_name") or "exposure_time_absolute")
    if control_name != "exposure_time_absolute":
        raise RuntimeError(
            f"Profile {profile_id!r} is owned by adaptive control {control_name!r}; "
            "use jetson/calibration/calibrate_camera_gain.py for the current B0497 policy."
        )


def _write_profile_calibration(
    config_path: Path,
    profile_id: str,
    *,
    response_power: float,
    min_exposure: int,
    max_exposure: int,
) -> None:
    _assert_exposure_owned_profile(config_path, profile_id)
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    profile = payload.setdefault("camera", {}).setdefault("profiles", {}).setdefault(profile_id, {})
    adaptive = profile.setdefault("adaptive_exposure", {})
    adaptive["exposure_response_power"] = round(float(response_power), 6)
    adaptive["min_exposure"] = int(min_exposure)
    adaptive["max_exposure"] = int(max_exposure)
    controls = profile.setdefault("uvc_controls", {})
    initial_exposure = max(
        int(min_exposure),
        min(int(adaptive.get("initial_exposure", 150)), int(max_exposure)),
    )
    controls["exposure_time_absolute"] = initial_exposure
    if adaptive.get("firmware_low_light_available"):
        controls[str(adaptive["firmware_low_light_auto_control"])] = int(
            adaptive["firmware_low_light_manual_exposure_value"]
        )
        controls[str(adaptive["firmware_low_light_backlight_control"])] = int(
            adaptive["firmware_low_light_normal_backlight_value"]
        )
    temporary = config_path.with_suffix(config_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(config_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose a manual UVC exposure-to-luma response for an exposure-owned profile. "
            "The current B0497 profile is gain-owned; use jetson/calibration/calibrate_camera_gain.py for it. "
            "Close SmartCampus and keep the camera/lighting completely still while this runs."
        )
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--exposures", type=int, nargs="+", default=list(DEFAULT_EXPOSURES))
    parser.add_argument("--settle-frames", type=int, default=8)
    parser.add_argument("--settle-seconds", type=float, default=0.35)
    parser.add_argument("--sample-frames", type=int, default=8)
    parser.add_argument(
        "--exposure-unit-seconds",
        type=float,
        default=0.0001,
        help="UVC Exposure Time Absolute unit; B0497 follows the standard 100-microsecond unit.",
    )
    parser.add_argument(
        "--percentile",
        type=float,
        default=25.0,
        help="Percentile used for the fitted response; 25 tracks shadowed faces better than scene median.",
    )
    parser.add_argument(
        "--report-percentiles",
        type=float,
        nargs="+",
        default=list(DEFAULT_REPORT_PERCENTILES),
        help="Additional image percentiles recorded so shadows and highlights can be audited separately.",
    )
    parser.add_argument(
        "--minimum-r-squared",
        type=float,
        default=0.95,
        help="Reject the calibration before writing config when the response fit is weaker.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "output" / "camera_exposure_diagnostic.json",
    )
    parser.add_argument(
        "--write-config",
        type=Path,
        help="Optional runtime config to update with the fitted response power.",
    )
    parser.add_argument(
        "--profile-id",
        default="outside",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.write_config is not None:
        _assert_exposure_owned_profile(args.write_config, str(args.profile_id))
    camera_index = int(args.camera)
    bounds = camera_control_bounds(camera_index, "exposure_time_absolute")
    if bounds is None:
        raise RuntimeError("Camera does not report Exposure Time Absolute bounds")
    min_exposure, max_exposure = bounds
    sweep_exposures = sorted({
        min_exposure,
        max_exposure,
        *(int(value) for value in args.exposures if min_exposure <= int(value) <= max_exposure),
    })
    original = {
        name: int(round(float(read_camera_control(camera_index, name))))
        for name in ("auto_exposure", "exposure_time_absolute", "backlight_compensation")
    }
    capture = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
    if not capture.isOpened():
        raise RuntimeError(
            f"Unable to open /dev/video{camera_index}; close SmartCampus before calibrating"
        )
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(args.width))
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(args.height))
    capture.set(cv2.CAP_PROP_FPS, float(args.fps))
    negotiated_fps = float(capture.get(cv2.CAP_PROP_FPS))
    measured_lumas: list[float] = []
    readback_exposures: list[int] = []
    sample_read_seconds: list[float] = []
    sample_read_counts: list[int] = []
    report_percentiles = tuple(sorted({
        float(args.percentile),
        *(float(value) for value in args.report_percentiles),
    }))
    measured_percentiles = {percentile: [] for percentile in report_percentiles}
    try:
        _read_frames(capture, 3)
        write_camera_control(camera_index, "auto_exposure", 1)
        write_camera_control(camera_index, "backlight_compensation", 0)
        for exposure in sweep_exposures:
            write_camera_control(camera_index, "exposure_time_absolute", int(exposure))
            exposure_seconds = float(exposure) * float(args.exposure_unit_seconds)
            expected_frame_seconds = max(1.0 / max(1.0, float(args.fps)), exposure_seconds)
            settle_seconds = max(float(args.settle_seconds), expected_frame_seconds * 2.0)
            settle_timeout = max(5.0, expected_frame_seconds * int(args.settle_frames) * 3.0)
            settled_frames, settle_reads = _settle_capture(
                capture,
                minimum_frames=int(args.settle_frames),
                minimum_seconds=settle_seconds,
                timeout_seconds=settle_timeout,
            )
            readback = int(round(float(read_camera_control(camera_index, "exposure_time_absolute"))))
            sample_timeout = max(5.0, expected_frame_seconds * int(args.sample_frames) * 3.0)
            frames, sample_reads, sample_elapsed = _read_unique_frames(
                capture,
                int(args.sample_frames),
                timeout_seconds=sample_timeout,
            )
            frame_meters = [
                _meter_frame_percentiles(frame, report_percentiles)
                for frame in frames
            ]
            for percentile in report_percentiles:
                measured_percentiles[percentile].append(
                    float(np.median([meter[percentile] for meter in frame_meters]))
                )
            measured = measured_percentiles[float(args.percentile)][-1]
            measured_lumas.append(measured)
            readback_exposures.append(readback)
            sample_read_seconds.append(sample_elapsed)
            sample_read_counts.append(sample_reads)
            print(
                f"requested={int(exposure):4d} readback={readback:4d} "
                f"p{float(args.percentile):g}={measured:7.2f} "
                f"sample={sample_elapsed:5.2f}s/{sample_reads} reads "
                f"settled={settled_frames}/{settle_reads}"
            )
    finally:
        capture.release()
        _restore_controls(camera_index, original)

    result: dict[str, object] = {
        "camera_index": camera_index,
        "resolution": [int(args.width), int(args.height)],
        "requested_fps": float(args.fps),
        "negotiated_fps": negotiated_fps,
        "percentile": float(args.percentile),
        "driver_exposure_bounds": [min_exposure, max_exposure],
        "exposures": sweep_exposures,
        "readback_exposures": readback_exposures,
        "sample_read_seconds": [round(value, 4) for value in sample_read_seconds],
        "sample_read_counts": sample_read_counts,
        "measured_lumas": [round(value, 4) for value in measured_lumas],
        "measured_percentiles": {
            f"p{percentile:g}": [round(value, 4) for value in values]
            for percentile, values in measured_percentiles.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        fit = fit_response_power(readback_exposures, measured_lumas)
        result.update(fit)
        validate_fit_quality(fit, float(args.minimum_r_squared))
    except ValueError as exc:
        result["fit_error"] = str(exc)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        raise
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.write_config is not None:
        _write_profile_calibration(
            args.write_config,
            str(args.profile_id),
            response_power=float(fit["exposure_response_power"]),
            min_exposure=min_exposure,
            max_exposure=max_exposure,
        )
        print(f"updated {args.write_config}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
