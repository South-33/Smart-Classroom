from __future__ import annotations

import argparse
import time
import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from smartcampus.backends.ultralytics_batched import UltralyticsBatchedByteTracker
from smartcampus.config import default_config_payload


def main() -> None:
    print("=== PROBING 2X PAIRED BATCH DETECTOR BREAKDOWN ===")
    model_path = PROJECT_ROOT / "yolo26n.engine"
    if not model_path.exists():
        model_path = PROJECT_ROOT / "yolo26n.pt"

    print(f"Loading detector model: {model_path}")
    tracker = UltralyticsBatchedByteTracker(
        model_name=str(model_path),
        tracker_name="bytetrack.yaml",
        confidence=0.35,
        detector_max_side=800,
        stream_count=2,
    )

    # Generate 2 synthetic 1920x1080 frames mimicking live dual cameras
    frame1 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame2 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # Add fake person shapes to trigger NMS & tracking logic
    frame1[300:700, 400:600] = 128
    frame2[200:800, 500:700] = 200

    # Warmup
    print("Warming up TensorRT engine...")
    for _ in range(5):
        tracker.track_frames([frame1, frame2], stream_indices=[0, 1])

    # Detailed Benchmark Breakdown
    iterations = 50
    t_predict_list = []
    t_bytetrack_list = []
    t_total_list = []

    for _ in range(iterations):
        t0 = time.perf_counter()

        # Step 1: Model Predict (TensorRT 2x batch pass + NMS)
        results = tracker.model.predict(
            [frame1, frame2],
            conf=0.35,
            verbose=False,
            imgsz=(480, 800)
        )
        t1 = time.perf_counter()

        # Step 2: ByteTrack Updates
        for stream_idx, result, frame in zip([0, 1], results, [frame1, frame2]):
            tr = tracker.trackers[stream_idx]
            tr.update(result.boxes.cpu(), img=frame)
        t2 = time.perf_counter()

        t_predict_list.append((t1 - t0) * 1000.0)
        t_bytetrack_list.append((t2 - t1) * 1000.0)
        t_total_list.append((t2 - t0) * 1000.0)

    avg_predict = np.mean(t_predict_list)
    avg_bytetrack = np.mean(t_bytetrack_list)
    avg_total = np.mean(t_total_list)

    print("\n-------------------------------------------------------")
    print("  PAIRED 2X BATCH TIMING BREAKDOWN (MILLISECONDS)")
    print("-------------------------------------------------------")
    print(f"TensorRT 2x Forward Pass + NMS : {avg_predict:.2f} ms ({avg_predict/avg_total*100:.1f}%)")
    print(f"ByteTrack CPU Kalman Updates   : {avg_bytetrack:.2f} ms ({avg_bytetrack/avg_total*100:.1f}%)")
    print(f"TOTAL 2X PAIRED TICK TIME      : {avg_total:.2f} ms")
    print(f"MAX EQUIVALENT PROCESSED FPS   : {2000.0 / avg_total:.2f} FPS across 2 streams")
    print("-------------------------------------------------------")


if __name__ == "__main__":
    main()
