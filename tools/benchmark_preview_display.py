from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.desktop import _VideoStageLabel, fit_frame_to_size  # noqa: E402

try:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget
except ImportError as exc:  # pragma: no cover - environment check
    raise SystemExit("PySide6 is required for this benchmark. Install the desktop extra first.") from exc


def _make_frame(width: int, height: int, index: int) -> np.ndarray:
    frame = np.empty((height, width, 3), dtype=np.uint8)
    x = np.linspace(0, 255, width, dtype=np.uint16)
    y = np.linspace(0, 255, height, dtype=np.uint16)
    frame[:, :, 0] = (x[None, :] + index * 3) % 255
    frame[:, :, 1] = (y[:, None] + index * 5) % 255
    frame[:, :, 2] = ((x[None, :] // 2) + (y[:, None] // 2) + index * 7) % 255
    return frame


def _qimage_from_frame(frame: np.ndarray) -> QImage:
    contiguous = np.ascontiguousarray(frame)
    height, width = contiguous.shape[:2]
    return QImage(
        contiguous.data,
        width,
        height,
        int(contiguous.strides[0]),
        QImage.Format.Format_BGR888,
    ).copy()


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((percentile / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def _summarize_stage(name: str, values_ms: list[float]) -> dict[str, Any]:
    if not values_ms:
        return {"name": name, "count": 0}
    return {
        "name": name,
        "count": len(values_ms),
        "avg_ms": round(statistics.fmean(values_ms), 3),
        "p50_ms": round(statistics.median(values_ms), 3),
        "p95_ms": round(float(_percentile(values_ms, 95.0)), 3),
        "max_ms": round(max(values_ms), 3),
    }


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    app = QApplication.instance() or QApplication([])
    root = QWidget()
    root.setWindowTitle("SmartCampus Preview Display Benchmark")
    layout = QVBoxLayout(root)
    layout.setContentsMargins(8, 8, 8, 8)
    stages: list[_VideoStageLabel] = []
    for stream_index in range(args.streams):
        stage = _VideoStageLabel(f"synthetic preview {stream_index + 1}")
        stage.setObjectName("stageLabel")
        stage.setAlignment(Qt.AlignmentFlag.AlignCenter)
        stage.setFixedSize(args.stage_width, args.stage_height)
        stages.append(stage)
    metric_label = QLabel("starting")
    for stage in stages:
        layout.addWidget(stage)
    layout.addWidget(metric_label)
    root.show()
    app.processEvents()

    frame_period = 1.0 / float(args.fps)
    deadline = time.perf_counter() + float(args.duration)
    next_frame_at = time.perf_counter()
    next_metrics_at = time.perf_counter()
    generated = 0
    displayed = 0
    source_frames = 0
    late_frames = 0
    resize_ms: list[float] = []
    qimage_ms: list[float] = []
    paint_submit_ms: list[float] = []
    diagnostics_ms: list[float] = []
    process_events_ms: list[float] = []
    generate_ms: list[float] = []
    reused_frame = _make_frame(args.width, args.height, 0) if args.reuse_frame else None

    while time.perf_counter() < deadline:
        now = time.perf_counter()
        if now < next_frame_at:
            app.processEvents()
            time.sleep(min(0.001, next_frame_at - now))
            continue
        if now - next_frame_at > frame_period:
            late_frames += 1
        next_frame_at += frame_period

        stage_start = time.perf_counter()
        frame = reused_frame if reused_frame is not None else _make_frame(args.width, args.height, generated)
        generate_ms.append((time.perf_counter() - stage_start) * 1000.0)
        source_frames += 1

        for stage in stages:
            stage_start = time.perf_counter()
            fitted = fit_frame_to_size(frame, stage.width(), stage.height())
            resize_ms.append((time.perf_counter() - stage_start) * 1000.0)

            stage_start = time.perf_counter()
            image = _qimage_from_frame(fitted)
            qimage_ms.append((time.perf_counter() - stage_start) * 1000.0)

            stage_start = time.perf_counter()
            stage.setFrameImage(image)
            displayed += 1
            paint_submit_ms.append((time.perf_counter() - stage_start) * 1000.0)
        generated += args.streams

        now = time.perf_counter()
        if now >= next_metrics_at:
            stage_start = time.perf_counter()
            metric_label.setText(f"displayed {displayed} / generated {generated}")
            diagnostics_ms.append((time.perf_counter() - stage_start) * 1000.0)
            next_metrics_at = now + (1.0 / float(args.diagnostics_hz))

        stage_start = time.perf_counter()
        app.processEvents()
        process_events_ms.append((time.perf_counter() - stage_start) * 1000.0)

    elapsed = float(args.duration)
    root.close()
    app.processEvents()
    return {
        "config": {
            "source": f"{args.width}x{args.height}@{args.fps}",
            "stage": f"{args.stage_width}x{args.stage_height}",
            "duration_seconds": args.duration,
            "diagnostics_hz": args.diagnostics_hz,
            "reuse_frame": args.reuse_frame,
            "streams": args.streams,
        },
        "source_frames": source_frames,
        "generated_frames": generated,
        "displayed_frames": displayed,
        "late_frames": late_frames,
        "source_fps": round(source_frames / elapsed, 2),
        "generated_fps": round(generated / elapsed, 2),
        "displayed_fps": round(displayed / elapsed, 2),
        "displayed_fps_per_stream": round((displayed / elapsed) / float(args.streams), 2),
        "stages": [
            _summarize_stage("synthetic_frame", generate_ms),
            _summarize_stage("resize_fit_frame_to_size", resize_ms),
            _summarize_stage("qimage_copy", qimage_ms),
            _summarize_stage("set_frame_image", paint_submit_ms),
            _summarize_stage("diagnostics_text", diagnostics_ms),
            _summarize_stage("qt_process_events", process_events_ms),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the desktop preview display path with synthetic frames.")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--stage-width", type=int, default=1100)
    parser.add_argument("--stage-height", type=int, default=620)
    parser.add_argument("--diagnostics-hz", type=float, default=4.0)
    parser.add_argument("--reuse-frame", action="store_true", help="Reuse one source frame to isolate display work.")
    parser.add_argument("--streams", type=int, default=1, help="Number of preview surfaces to update per source tick.")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a compact text summary.")
    args = parser.parse_args()
    result = run_benchmark(args)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(
        f"synthetic {result['config']['source']} -> stage {result['config']['stage']} "
        f"displayed={result['displayed_fps']:.2f} FPS generated={result['generated_fps']:.2f} FPS "
        f"per_stream={result['displayed_fps_per_stream']:.2f} FPS late={result['late_frames']}"
    )
    for stage in result["stages"]:
        if not stage.get("count"):
            continue
        print(
            f"{stage['name']}: avg {stage['avg_ms']:.3f} ms "
            f"p95 {stage['p95_ms']:.3f} ms max {stage['max_ms']:.3f} ms"
        )


if __name__ == "__main__":
    main()
