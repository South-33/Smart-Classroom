from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smartcampus.camera_denoise import ConditionalLowLightDenoiser  # noqa: E402
from smartcampus.config import CameraProfile  # noqa: E402


def compute_temporal_luma_diff(gray1: np.ndarray, gray2: np.ndarray) -> float:
    """Mean absolute difference of luma between two frames."""
    return float(np.mean(cv2.absdiff(gray1, gray2)))

def compute_temporal_chroma_diff(ycrcb1: np.ndarray, ycrcb2: np.ndarray) -> float:
    """Mean absolute difference of chroma channels between two frames."""
    _, cr1, cb1 = cv2.split(ycrcb1)
    _, cr2, cb2 = cv2.split(ycrcb2)
    return float(np.mean(cv2.absdiff(cr1, cr2)) + np.mean(cv2.absdiff(cb1, cb2)))

def compute_pct_pixels_changed(frame1: np.ndarray, frame2: np.ndarray, thresh: int = 5) -> float:
    """Percentage of pixels whose BGR value changes beyond a small threshold."""
    diff = cv2.absdiff(frame1, frame2)
    max_diff = np.max(diff, axis=2)
    changed = np.sum(max_diff > thresh)
    return float(changed / max_diff.size * 100.0)

def compute_dark_chroma_speckle(frame: np.ndarray, dark_thresh: int = 35) -> float:
    """Dark-region chroma speckle metric using local box filter residual on Cr/Cb."""
    frame_ds = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_LINEAR)
    ycrcb = cv2.cvtColor(frame_ds, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    
    dark_mask = y < dark_thresh
    num_dark = np.sum(dark_mask)
    if num_dark < 100:
        return 0.0
        
    cr_blur = cv2.boxFilter(cr, -1, (3, 3))
    cb_blur = cv2.boxFilter(cb, -1, (3, 3))
    
    cr_diff = cv2.absdiff(cr, cr_blur)
    cb_diff = cv2.absdiff(cb, cb_blur)
    
    return float(np.mean(cr_diff[dark_mask]) + np.mean(cb_diff[dark_mask]))

def compute_high_frequency_residual(gray: np.ndarray) -> float:
    """Luma-based high frequency residual."""
    blurred = cv2.boxFilter(gray, -1, (3, 3))
    return float(np.mean(cv2.absdiff(gray, blurred)))

def compute_detail_metric(gray: np.ndarray) -> float:
    """Detail metric based on the mean absolute Laplacian magnitude."""
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return float(np.mean(np.abs(lap)))


class DenoiseStrategy:
    def name(self) -> str:
        raise NotImplementedError
        
    def reset(self):
        pass
        
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        raise NotImplementedError

class BaselineNoDenoise(DenoiseStrategy):
    def name(self) -> str:
        return "Baseline (No Denoise)"
        
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        return frame.copy()

class ChromaBoxFilter(DenoiseStrategy):
    def __init__(self, ksize: int = 5):
        self.ksize = ksize
        
    def name(self) -> str:
        return f"Chroma Box {self.ksize}x{self.ksize}"
        
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        cr_blur = cv2.boxFilter(cr, -1, (self.ksize, self.ksize))
        cb_blur = cv2.boxFilter(cb, -1, (self.ksize, self.ksize))
        merged = cv2.merge([y, cr_blur, cb_blur])
        return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

class ChromaMedianFilter(DenoiseStrategy):
    def __init__(self, ksize: int = 5):
        self.ksize = ksize
        
    def name(self) -> str:
        return f"Chroma Median {self.ksize}x{self.ksize}"
        
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        cr_blur = cv2.medianBlur(cr, self.ksize)
        cb_blur = cv2.medianBlur(cb, self.ksize)
        merged = cv2.merge([y, cr_blur, cb_blur])
        return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

class DarkMaskChromaBox(DenoiseStrategy):
    def __init__(self, ksize: int = 5, dark_thresh: int = 35):
        self.ksize = ksize
        self.dark_thresh = dark_thresh
        
    def name(self) -> str:
        return f"Dark Mask Chroma Box {self.ksize}x{self.ksize}"
        
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        dark_mask = y < self.dark_thresh
        cr_blur = cv2.boxFilter(cr, -1, (self.ksize, self.ksize))
        cb_blur = cv2.boxFilter(cb, -1, (self.ksize, self.ksize))
        cr_out = np.where(dark_mask, cr_blur, cr)
        cb_out = np.where(dark_mask, cb_blur, cb)
        merged = cv2.merge([y, cr_out, cb_out])
        return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

class FullyDownsampledBox(DenoiseStrategy):
    def __init__(self, ksize: int = 7, scale: float = 0.33):
        self.ksize = ksize
        self.scale = scale
        
    def name(self) -> str:
        return f"Fully Downsampled Box {self.ksize}x{self.ksize} (360p space)"
        
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        ds_w = int(w * self.scale)
        ds_h = int(h * self.scale)
        frame_ds = cv2.resize(frame, (ds_w, ds_h), interpolation=cv2.INTER_LINEAR)
        
        ycrcb = cv2.cvtColor(frame_ds, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        
        cr_blur = cv2.boxFilter(cr, -1, (self.ksize, self.ksize))
        cb_blur = cv2.boxFilter(cb, -1, (self.ksize, self.ksize))
        
        merged = cv2.merge([y, cr_blur, cb_blur])
        bgr_ds = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)
        return cv2.resize(bgr_ds, (w, h), interpolation=cv2.INTER_LINEAR)

class TemporalIIRStaticOnly(DenoiseStrategy):
    def __init__(self, alpha: float = 0.15, motion_thresh: float = 3.0):
        self.alpha = alpha
        self.motion_thresh = motion_thresh
        self.accum = None
        self.prev_gray = None
        
    def name(self) -> str:
        return f"Temporal IIR Static Only (alpha={self.alpha}, thresh={self.motion_thresh})"
        
    def reset(self):
        self.accum = None
        self.prev_gray = None
        
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        if self.accum is None:
            self.accum = frame.astype(np.float32)
            self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            return frame.copy()
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        temp_diff = np.mean(cv2.absdiff(gray, self.prev_gray))
        self.prev_gray = gray.copy()
        
        # Only blend when temporal difference is low (static scene/no motion)
        if temp_diff < self.motion_thresh:
            cv2.accumulateWeighted(frame, self.accum, self.alpha)
        else:
            # Sudden motion: reset accumulator to prevent severe ghosting
            self.accum = frame.astype(np.float32)
            
        return cv2.convertScaleAbs(self.accum)

class DownsampledBoxTemporalIIR(DenoiseStrategy):
    def __init__(self, ksize: int = 7, scale: float = 0.33, alpha: float = 0.15, motion_thresh: float = 3.0):
        self.spatial = FullyDownsampledBox(ksize, scale)
        self.temporal = TemporalIIRStaticOnly(alpha, motion_thresh)
        
    def name(self) -> str:
        return "Combined: Downsampled Box 7x7 + Temporal IIR"
        
    def reset(self):
        self.temporal.reset()
        
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        # Spatial denoise first
        f_spatial = self.spatial.denoise(frame)
        # Then temporal denoise
        return self.temporal.denoise(f_spatial)


class RuntimeDarkChromaDenoise(DenoiseStrategy):
    def __init__(self) -> None:
        self.denoiser = ConditionalLowLightDenoiser(
            CameraProfile(
                low_light_denoise_enabled=True,
                low_light_denoise_processing_size=(160, 90),
                low_light_denoise_kernel_size=7,
                low_light_denoise_dark_luma_threshold=45,
                low_light_denoise_luma_enabled=True,
                low_light_denoise_luma_threshold=32,
                low_light_denoise_luma_blend=0.85,
            )
        )

    def name(self) -> str:
        return "Runtime Conditional Dark-Chroma Denoise"

    def reset(self) -> None:
        self.denoiser.reset()

    def denoise(self, frame: np.ndarray) -> np.ndarray:
        return self.denoiser.process(frame).frame


class NoiseDetector:
    def __init__(self, trigger_on: float = 2.0, trigger_off: float = 1.0, ema_alpha: float = 0.2):
        self.trigger_on = trigger_on
        self.trigger_off = trigger_off
        self.ema_alpha = ema_alpha
        self.metric_ema = 0.0
        self.initialized = False
        self.active = False
        
    def reset(self):
        self.metric_ema = 0.0
        self.initialized = False
        self.active = False
        
    def update(self, frame: np.ndarray) -> tuple[float, bool]:
        metric = compute_dark_chroma_speckle(frame)
        if not self.initialized:
            self.metric_ema = metric
            self.initialized = True
        else:
            self.metric_ema = (1.0 - self.ema_alpha) * self.metric_ema + self.ema_alpha * metric
            
        if not self.active and self.metric_ema > self.trigger_on:
            self.active = True
        elif self.active and self.metric_ema < self.trigger_off:
            self.active = False
            
        return self.metric_ema, self.active


def load_frames(video_path: Path, max_frames: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Could not open video at {video_path}")
        return []
    frames = []
    for _ in range(max_frames):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames


def run_yolo_benchmark(model_name: str, video_path: Path, denoise_strat: DenoiseStrategy | None, max_frames: int):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Ultralytics not installed. Skipping YOLO benchmark.")
        return None
        
    model = YOLO(model_name)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
        
    counts = []
    confidences = []
    
    if denoise_strat:
        denoise_strat.reset()
        
    for _ in range(max_frames):
        ret, frame = cap.read()
        if not ret:
            break
            
        if denoise_strat:
            frame = denoise_strat.denoise(frame)
            
        results = model.predict(frame, verbose=False, conf=0.25)[0]
        boxes = getattr(results, "boxes", None)
        if boxes is None or len(boxes) == 0:
            counts.append(0)
            confidences.append(0.0)
            continue
            
        names = getattr(results, "names", {})
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy()
        
        person_confs = [float(c) for c, cls_id in zip(confs, clss) if names.get(int(cls_id)) == "person"]
        counts.append(len(person_confs))
        if person_confs:
            confidences.append(max(person_confs))
        else:
            confidences.append(0.0)
            
    cap.release()
    return {
        "avg_count": float(np.mean(counts)),
        "std_count": float(np.std(counts)),
        "avg_conf": float(np.mean(confidences)),
        "std_conf": float(np.std(confidences))
    }


def run_benchmark(args):
    noisy_path = Path(args.noisy_video)
    clean_path = Path(args.clean_video)
    
    if not noisy_path.exists():
        print(f"Error: Noisy video path does not exist: {noisy_path}")
        sys.exit(1)
    if not clean_path.exists():
        print(f"Error: Clean video path does not exist: {clean_path}")
        sys.exit(1)
        
    max_frames = args.frames
    print(f"Loading {max_frames} frames from NOISY clip: {noisy_path.name}")
    noisy_frames = load_frames(noisy_path, max_frames)
    
    print(f"Loading {max_frames} frames from CLEAN clip: {clean_path.name}")
    clean_frames = load_frames(clean_path, max_frames)
    
    if not noisy_frames or not clean_frames:
        print("Error: Could not read frames from one or both videos.")
        sys.exit(1)
        
    print(f"Successfully loaded {len(noisy_frames)} noisy and {len(clean_frames)} clean frames.")
    
    # Instantiate strategies
    strategies = [
        BaselineNoDenoise(),
        ChromaBoxFilter(5),
        ChromaMedianFilter(5),
        DarkMaskChromaBox(5, 35),
        RuntimeDarkChromaDenoise(),
        FullyDownsampledBox(7, 0.33),
        TemporalIIRStaticOnly(0.15, 3.0),
        DownsampledBoxTemporalIIR(7, 0.33, 0.15, 3.0)
    ]
    
    print("\n" + "=" * 115)
    print("NOISY STATIC CLIP BENCHMARK")
    print("=" * 115)
    print("Metrics below are for static-frame noise reduction. They do not prove runtime YOLO/tracking behavior.")
    print(f"{'Denoise Strategy':<45} | {'Temp Luma Diff':<15} | {'Chroma Speckle':<15} | {'% Changed':<10} | {'Runtime (ms)':<12}")
    print("-" * 115)
    
    for strat in strategies:
        strat.reset()
        
        # Benchmark timing
        times = []
        denoised_frames = []
        
        for frame in noisy_frames:
            t0 = time.perf_counter()
            d_frame = strat.denoise(frame)
            times.append((time.perf_counter() - t0) * 1000.0)
            denoised_frames.append(d_frame)
            
        avg_time = np.mean(times)
        
        # Compute metrics
        luma_diffs = []
        speckle_metrics = []
        pct_changed_list = []
        
        prev_gray = None
        prev_ycrcb = None
        
        for i, frame in enumerate(denoised_frames):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
            
            speckle = compute_dark_chroma_speckle(frame)
            speckle_metrics.append(speckle)
            
            if i > 0:
                luma_diff = compute_temporal_luma_diff(gray, prev_gray)
                pct_chg = compute_pct_pixels_changed(denoised_frames[i-1], frame, thresh=5)
                
                luma_diffs.append(luma_diff)
                pct_changed_list.append(pct_chg)
                
            prev_gray = gray.copy()
            prev_ycrcb = ycrcb.copy()
            
        avg_luma = np.mean(luma_diffs)
        avg_speckle = np.mean(speckle_metrics)
        avg_pct = np.mean(pct_changed_list)
        
        print(f"{strat.name():<45} | {avg_luma:<15.4f} | {avg_speckle:<15.4f} | {avg_pct:<10.2f}% | {avg_time:<12.3f}")
        
    print("-" * 115)
    
    # Run Detector Guardrail Check on Clean frames
    print("\n" + "=" * 115)
    print("DETECTOR GUARDRAIL CHECK ON CLEAN CLIP (STANDARD OPERATION)")
    print("=" * 115)
    
    detector = NoiseDetector()
    triggers = []
    ema_metrics = []
    
    for frame in clean_frames:
        ema, active = detector.update(frame)
        triggers.append(active)
        ema_metrics.append(ema)
        
    trigger_pct = sum(triggers) / len(clean_frames) * 100.0
    print(f"Noise detector trigger rate on Clean Clip: {trigger_pct:.1f}%")
    print(f"Clean Clip Noise Metric EMA - Min: {min(ema_metrics):.4f} | Max: {max(ema_metrics):.4f} | Mean: {np.mean(ema_metrics):.4f}")
    if trigger_pct > 0:
        print("WARNING: Detector false-triggered on clean clip!")
    else:
        print("Detector stayed OFF on this clean clip.")
        
    # Negative Control Check: Force Denoise ON for Clean frames
    print("\n" + "=" * 115)
    print("NEGATIVE CONTROL BENCHMARK ON CLEAN CLIP (FORCED ON)")
    print("=" * 115)
    print(f"{'Denoise Strategy':<45} | {'Avg Pixel Delta':<16} | {'Detail Metric':<15} | {'Detail Loss %':<13} | {'Temp Luma Diff':<15}")
    print("-" * 115)
    
    baseline_details = [compute_detail_metric(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for f in clean_frames]
    avg_baseline_detail = np.mean(baseline_details)
    
    for strat in strategies:
        strat.reset()
        
        # Apply denoise
        denoised_clean = [strat.denoise(f) for f in clean_frames]
        
        # Metrics
        deltas = []
        details = []
        luma_diffs = []
        prev_gray = None
        
        for orig, denoised in zip(clean_frames, denoised_clean):
            delta = float(np.mean(cv2.absdiff(orig, denoised)))
            deltas.append(delta)
            
            gray_den = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
            details.append(compute_detail_metric(gray_den))
            
            if prev_gray is not None:
                luma_diffs.append(compute_temporal_luma_diff(gray_den, prev_gray))
            prev_gray = gray_den.copy()
            
        avg_delta = np.mean(deltas)
        avg_detail = np.mean(details)
        detail_loss_pct = (1.0 - (avg_detail / avg_baseline_detail)) * 100.0 if avg_baseline_detail > 0 else 0.0
        avg_luma = np.mean(luma_diffs) if luma_diffs else 0.0

        print(f"{strat.name():<45} | {avg_delta:<16.4f} | {avg_detail:<15.4f} | {detail_loss_pct:<12.1f}% | {avg_luma:<15.4f}")
        
    print("-" * 115)
    
    # Optional YOLO Benchmark
    if args.yolo:
        print("\n" + "=" * 115)
        print("SECONDARY BENCHMARK: YOLO DETECTION COUNT & CONFIDENCE VOLATILITY")
        print("This is a quick detector-only comparison, not proof of live tracking behavior.")
        print("=" * 115)
        
        for label, video, strat in [
            ("NOISY CLIP - Baseline", noisy_path, None),
            ("NOISY CLIP - Denoised (Runtime Dark-Chroma)", noisy_path, RuntimeDarkChromaDenoise()),
            ("CLEAN CLIP - Baseline", clean_path, None),
            ("CLEAN CLIP - Denoised (Runtime Dark-Chroma)", clean_path, RuntimeDarkChromaDenoise()),
        ]:
            res = run_yolo_benchmark(args.yolo_model, video, strat, max_frames=min(max_frames, 30))
            if res:
                print(f"{label:<55} | Avg Count: {res['avg_count']:.2f} | Count Std (Jitter): {res['std_count']:.3f} | Max Conf Std: {res['std_conf']:.3f}")
            else:
                print(f"{label:<55} | Skipped or failed to run")
        print("=" * 115)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Low-Cost Camera Noise Probe and Denoise Benchmark Harness")
    parser.add_argument(
        "--noisy-video",
        type=str,
        default="Liveness test/arducam noise.mkv",
        help="Path to the primary noisy black fixture clip"
    )
    parser.add_argument(
        "--clean-video",
        type=str,
        default="Liveness test/2026-04-25 07-36-50.mkv",
        help="Path to the clean/normal guardrail clip"
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=60,
        help="Number of frames to process from each video"
    )
    parser.add_argument(
        "--yolo",
        action="store_true",
        help="Run secondary YOLO detection count & volatility stability check"
    )
    parser.add_argument(
        "--yolo-model",
        type=str,
        default="yolo26n.pt",
        help="Path to YOLO weights for detection stability checks"
    )
    args = parser.parse_args()
    
    run_benchmark(args)
