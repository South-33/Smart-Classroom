from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.adaptive_exposure import AdaptiveExposureController  # noqa: E402
from smartcampus.config import AdaptiveExposureConfig, CameraProfile  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark subject-priority UVC metering without camera I/O.")
    parser.add_argument("--iterations", type=int, default=2_000)
    parser.add_argument("--width", type=int, default=1_920)
    parser.add_argument("--height", type=int, default=1_080)
    parser.add_argument("--updates-per-second", type=float, default=2.0)
    args = parser.parse_args()

    frame = np.random.default_rng(7).integers(
        0,
        256,
        (args.height, args.width, 3),
        dtype=np.uint8,
    )
    snapshots = [
        SimpleNamespace(
            bbox=(200, 120, 700, 1050),
            face_bbox=(320, 170, 540, 420),
            sample_age_frames=0,
        ),
        SimpleNamespace(
            bbox=(900, 160, 1300, 1040),
            face_bbox=(990, 210, 1190, 450),
            sample_age_frames=0,
        ),
    ]
    profile = CameraProfile(
        uvc_controls={"exposure_time_absolute": 150},
        adaptive_exposure=AdaptiveExposureConfig(
            enabled=True,
            update_interval_seconds=0.0,
            subject_hold_seconds=0.0,
            face_meter_percentile=25.0,
            person_meter_percentile=30.0,
        ),
    )
    controller = AdaptiveExposureController(0, profile, setter=lambda *_args: None)
    for _ in range(50):
        controller.observe(frame, snapshots)
    started = perf_counter()
    for _ in range(max(1, args.iterations)):
        controller.observe(frame, snapshots)
    elapsed = perf_counter() - started
    controller.close()

    mean_ms = elapsed * 1_000.0 / max(1, args.iterations)
    cpu_percent = (mean_ms / 1_000.0) * max(0.0, args.updates_per_second) * 100.0
    print(f"resolution={args.width}x{args.height} faces=2 iterations={args.iterations}")
    print(f"mean_meter_ms={mean_ms:.4f}")
    print(f"equivalent_one_core_percent_at_{args.updates_per_second:g}hz={cpu_percent:.4f}")


if __name__ == "__main__":
    main()
