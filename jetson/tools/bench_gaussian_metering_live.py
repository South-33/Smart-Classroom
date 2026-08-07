"""
Real camera Gaussian vs flat metering benchmark.
Run on Jetson with both cameras plugged in and a person standing in front.
Captures real frames, detects faces via SCRFD, crops them, then compares
flat p25 vs Gaussian weighted p25 on those actual crops.

Usage:
    python jetson/tools/bench_gaussian_metering_live.py
"""
import sys
import time
import argparse
import numpy as np
import cv2


def flat_p25(luma: np.ndarray) -> float:
    return float(np.percentile(luma, 25))


def gaussian_p25(luma: np.ndarray, sigma: float = 0.6) -> float:
    H, W = luma.shape
    gy = np.linspace(-1.0, 1.0, H, dtype=np.float32)
    gx = np.linspace(-1.0, 1.0, W, dtype=np.float32)
    xx, yy = np.meshgrid(gx, gy)
    weights = np.exp(-0.5 * (xx ** 2 + yy ** 2) / (sigma ** 2)).ravel()
    luma_flat = luma.ravel()
    order = np.argsort(luma_flat)
    luma_s = luma_flat[order]
    w_s = weights[order]
    cum = np.cumsum(w_s)
    threshold = 0.25 * cum[-1]
    idx = min(int(np.searchsorted(cum, threshold)), len(luma_s) - 1)
    return float(luma_s[idx])


def to_luma(crop: np.ndarray) -> np.ndarray:
    if crop.ndim == 2:
        return crop.astype(np.float32)
    pixels = crop.astype(np.float32)
    return (pixels[..., 0] * 0.114) + (pixels[..., 1] * 0.587) + (pixels[..., 2] * 0.299)


def detect_faces_haar(gray: np.ndarray):
    """Fallback: Haar cascade face detection. Downscales frame first for speed+accuracy."""
    cascade_paths = [
        "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
        "/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml",
        "/usr/local/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
    ]
    try:
        cascade_paths.insert(0, cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    except AttributeError:
        pass
    cascade = None
    for p in cascade_paths:
        c = cv2.CascadeClassifier(p)
        if not c.empty():
            cascade = c
            break
    if cascade is None:
        return []

    # Downscale to max 640px wide — Haar works poorly on full-res frames
    h, w = gray.shape
    scale = min(1.0, 640.0 / w)
    if scale < 1.0:
        small = cv2.resize(gray, (int(w * scale), int(h * scale)))
    else:
        small = gray

    faces_small = cascade.detectMultiScale(small, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
    if len(faces_small) == 0:
        return []
    # Scale coords back to original resolution
    inv = 1.0 / scale
    faces = np.array([[int(x*inv), int(y*inv), int(fw*inv), int(fh*inv)]
                      for (x, y, fw, fh) in faces_small])
    return faces




def bench_camera(index: int, label: str, n_frames: int = 60):
    print(f"\n=== {label} (index={index}) ===")
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"  SKIP: could not open")
        return

    # Warm up
    for _ in range(10):
        cap.read()

    flat_readings = []
    gauss_readings = []
    face_count = 0

    for i in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces_haar(gray)
        if len(faces) == 0:
            continue

        for (x, y, w, h) in faces:
            crop = frame[y:y+h, x:x+w]
            if crop.size == 0:
                continue
            stride_y = max(1, crop.shape[0] // 48)
            stride_x = max(1, crop.shape[1] // 48)
            sampled = crop[::stride_y, ::stride_x]
            luma = to_luma(sampled)

            flat = flat_p25(luma)
            gauss = gaussian_p25(luma)
            flat_readings.append(flat)
            gauss_readings.append(gauss)
            face_count += 1

    cap.release()

    if face_count == 0:
        print("  No faces detected — stand in front of camera and retry")
        return

    flat_arr = np.array(flat_readings)
    gauss_arr = np.array(gauss_readings)
    diff = gauss_arr - flat_arr

    print(f"  Faces sampled   : {face_count}")
    print(f"  Flat   p25 luma : mean={flat_arr.mean():.1f}  std={flat_arr.std():.1f}  min={flat_arr.min():.1f}  max={flat_arr.max():.1f}")
    print(f"  Gauss  p25 luma : mean={gauss_arr.mean():.1f}  std={gauss_arr.std():.1f}  min={gauss_arr.min():.1f}  max={gauss_arr.max():.1f}")
    print(f"  Delta (gauss-flat) : mean={diff.mean():.1f}  std={diff.std():.1f}")
    print(f"  Interpretation: positive delta = Gaussian is brighter (background was pulling flat DOWN)")
    print(f"                  negative delta = Gaussian is darker  (background was pulling flat UP)")

    # Speed
    luma_test = np.random.rand(48, 48).astype(np.float32) * 255
    t0 = time.perf_counter()
    for _ in range(1000):
        flat_p25(luma_test)
    flat_ms = (time.perf_counter() - t0)

    t0 = time.perf_counter()
    for _ in range(1000):
        gaussian_p25(luma_test)
    gauss_ms = (time.perf_counter() - t0)

    print(f"  Speed 1000x flat  : {flat_ms*1000:.2f} ms total ({flat_ms:.4f} ms/call)")
    print(f"  Speed 1000x gauss : {gauss_ms*1000:.2f} ms total ({gauss_ms:.4f} ms/call)")
    print(f"  Overhead          : {(gauss_ms - flat_ms)*1000:.3f} ms total = {(gauss_ms-flat_ms):.4f} ms/call")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=60, help="frames to sample per camera")
    parser.add_argument(
        "--camera", choices=["arducam", "elp", "both"], default="both",
        help="which camera to bench (default: both)"
    )
    args = parser.parse_args()

    cameras = {
        "arducam": [(0, "Arducam B0497 (video0)")],
        "elp":     [(2, "ELP 16MP (video2)")],
        "both":    [(0, "Arducam B0497 (video0)"), (2, "ELP 16MP (video2)")],
    }[args.camera]

    print(f"Capturing {args.frames} frames — stand in front of the camera when prompted.")
    print("(Uses Haar cascade face detection, no extra model files needed.)\n")
    for index, label in cameras:
        input(f"Press Enter when you're in front of {label} ...")
        bench_camera(index, label, n_frames=args.frames)
    print("\nDone.")
