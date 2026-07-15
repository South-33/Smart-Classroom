from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Sequence

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from smartcampus.camera_controls import read_camera_control, write_camera_control  # noqa: E402


DEFAULT_EXPOSURES = (20, 30, 45, 65, 90, 125, 145, 160)


def fit_response_power(
    exposures: Sequence[float],
    lumas: Sequence[float],
) -> dict[str, float | int]:
    usable = [
        (float(exposure), float(luma))
        for exposure, luma in zip(exposures, lumas)
        if exposure > 0 and 8.0 <= luma <= 235.0
    ]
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
    }


def validate_fit_quality(fit: dict[str, float | int], minimum_r_squared: float) -> None:
    r_squared = float(fit["r_squared"])
    if r_squared < minimum_r_squared:
        raise ValueError(
            f"Exposure response fit is too weak: r_squared={r_squared:.4f} "
            f"< required {minimum_r_squared:.4f}"
        )


def _meter_frame(frame: np.ndarray, percentile: float) -> float:
    height, width = frame.shape[:2]
    crop = frame[
        round(height * 0.1) : round(height * 0.9),
        round(width * 0.1) : round(width * 0.9),
    ]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(np.percentile(gray[::4, ::4], percentile))


def _read_frames(capture: cv2.VideoCapture, count: int) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for _ in range(max(1, count)):
        ok, frame = capture.read()
        if not ok or frame is None or frame.size == 0:
            raise RuntimeError("Camera stopped delivering frames during calibration")
        frames.append(frame)
    return frames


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


def _write_profile_calibration(
    config_path: Path,
    profile_id: str,
    *,
    response_power: float,
    max_exposure: int,
) -> None:
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    profile = payload.setdefault("camera", {}).setdefault("profiles", {}).setdefault(profile_id, {})
    adaptive = profile.setdefault("adaptive_exposure", {})
    adaptive["exposure_response_power"] = round(float(response_power), 6)
    adaptive["max_exposure"] = int(max_exposure)
    controls = profile.setdefault("uvc_controls", {})
    initial_exposure = min(int(adaptive.get("initial_exposure", 150)), int(max_exposure))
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
            "Fit the manual UVC exposure-to-luma response. Close SmartCampus and keep the "
            "camera/lighting completely still while this runs."
        )
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--exposures", type=int, nargs="+", default=list(DEFAULT_EXPOSURES))
    parser.add_argument("--settle-frames", type=int, default=8)
    parser.add_argument("--sample-frames", type=int, default=6)
    parser.add_argument("--percentile", type=float, default=60.0)
    parser.add_argument(
        "--minimum-r-squared",
        type=float,
        default=0.95,
        help="Reject the calibration before writing config when the response fit is weaker.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "runtime" / "camera_exposure_calibration.json",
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
    parser.add_argument(
        "--controller-max-exposure",
        type=int,
        default=160,
        help="Controller ceiling to save with an accepted calibration.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    camera_index = int(args.camera)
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
    measured_lumas: list[float] = []
    try:
        _read_frames(capture, 3)
        write_camera_control(camera_index, "auto_exposure", 1)
        write_camera_control(camera_index, "backlight_compensation", 0)
        for exposure in args.exposures:
            write_camera_control(camera_index, "exposure_time_absolute", int(exposure))
            _read_frames(capture, int(args.settle_frames))
            lumas = [
                _meter_frame(frame, float(args.percentile))
                for frame in _read_frames(capture, int(args.sample_frames))
            ]
            measured = float(np.median(lumas))
            measured_lumas.append(measured)
            print(f"exposure={int(exposure):4d} luma={measured:7.2f}")
    finally:
        capture.release()
        _restore_controls(camera_index, original)

    fit = fit_response_power(args.exposures, measured_lumas)
    validate_fit_quality(fit, float(args.minimum_r_squared))
    result = {
        "camera_index": camera_index,
        "resolution": [int(args.width), int(args.height)],
        "fps": float(args.fps),
        "percentile": float(args.percentile),
        "exposures": [int(value) for value in args.exposures],
        "measured_lumas": [round(value, 4) for value in measured_lumas],
        **fit,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.write_config is not None:
        _write_profile_calibration(
            args.write_config,
            str(args.profile_id),
            response_power=float(fit["exposure_response_power"]),
            max_exposure=int(args.controller_max_exposure),
        )
        print(f"updated {args.write_config}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
