"""Compare Jetson MJPEG capture/decode paths on a physical V4L2 camera."""
from __future__ import annotations

import argparse
import json
import statistics
import time

import cv2
import numpy as np

from smartcampus.linux_camera_capture import gstreamer_mjpeg_pipeline


def gstreamer_pipeline(
    *,
    camera_index: int,
    width: int,
    height: int,
    fps: int,
    hardware: bool,
) -> str:
    if not hardware:
        return gstreamer_mjpeg_pipeline(camera_index, width, height, fps)
    decoder = "nvjpegdec ! nvvidconv ! video/x-raw,format=I420" if hardware else "jpegdec"
    return (
        f"v4l2src device=/dev/video{camera_index} io-mode=2 ! "
        f"image/jpeg,width={width},height={height},framerate={fps}/1 ! "
        f"{decoder} ! videoconvert ! video/x-raw,format=BGR ! "
        "appsink drop=true max-buffers=1 sync=false"
    )


def open_capture(args: argparse.Namespace, mode: str) -> cv2.VideoCapture:
    if mode == "opencv":
        capture = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        capture.set(cv2.CAP_PROP_FPS, args.fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        return capture
    pipeline = gstreamer_pipeline(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        hardware=mode == "nvjpeg",
    )
    return cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)


def sample_signature(frame: np.ndarray) -> bytes:
    return frame[::32, ::32, 1].tobytes()


def run_mode(args: argparse.Namespace, mode: str) -> dict[str, object]:
    capture = open_capture(args, mode)
    if not capture.isOpened():
        capture.release()
        return {"mode": mode, "error": "capture did not open"}
    started = time.monotonic()
    deadline = started + args.seconds
    reads = 0
    unique = 0
    failures = 0
    read_ms: list[float] = []
    shape: list[int] | None = None
    previous_signature: bytes | None = None
    try:
        while time.monotonic() < deadline:
            before = time.perf_counter()
            ok, frame = capture.read()
            read_ms.append((time.perf_counter() - before) * 1000.0)
            if not ok or frame is None or not frame.size:
                failures += 1
                continue
            reads += 1
            shape = list(frame.shape)
            signature = sample_signature(frame)
            if signature != previous_signature:
                unique += 1
            previous_signature = signature
    finally:
        capture.release()
    elapsed = time.monotonic() - started
    ordered = sorted(read_ms)
    p95_index = min(len(ordered) - 1, int(len(ordered) * 0.95)) if ordered else 0
    return {
        "mode": mode,
        "elapsed_seconds": round(elapsed, 3),
        "frames": reads,
        "unique_frames": unique,
        "failures": failures,
        "fps": round(reads / elapsed, 2) if elapsed else None,
        "unique_fps": round(unique / elapsed, 2) if elapsed else None,
        "median_read_ms": round(statistics.median(read_ms), 2) if read_ms else None,
        "p95_read_ms": round(ordered[p95_index], 2) if ordered else None,
        "shape": shape,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=2320)
    parser.add_argument("--height", type=int, default=1744)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument(
        "--mode",
        action="append",
        choices=("opencv", "jpegdec", "nvjpeg"),
        help="Capture path to run; defaults to all three.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    modes = args.mode or ["opencv", "jpegdec", "nvjpeg"]
    results = []
    for index, mode in enumerate(modes):
        if index:
            time.sleep(0.5)
        row = run_mode(args, mode)
        results.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
    if all("error" in row for row in results):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
