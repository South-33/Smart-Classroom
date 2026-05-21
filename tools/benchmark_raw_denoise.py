"""Comprehensive raw-frame Arducam low-light denoise benchmark.

Works on lossless PNG directories captured by the raw noise recorder,
NOT on OBS/codec-compressed video. This ensures we measure the true
sensor noise rather than codec-shaped artifacts.

Usage:
    python tools/benchmark_raw_denoise.py --person-dir "Arducam Noise/ardu_noise_capture_2026-05-21T18-17-09"
    python tools/benchmark_raw_denoise.py --black-dir "Arducam Noise/ardu_noise_capture_2026-05-21T18-20-28 black"
    python tools/benchmark_raw_denoise.py --all   # run both
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Frame loader
# ---------------------------------------------------------------------------

def load_png_frames(directory: Path, max_frames: int = 999) -> tuple[list[np.ndarray], dict]:
    """Load PNG frames from a raw capture directory, applying flipV if meta says so."""
    meta_path = directory / "meta.json"
    meta = {}
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)

    flip_v = meta.get("flipV", False)

    png_files = sorted(f for f in directory.iterdir() if f.suffix.lower() == ".png")
    if not png_files:
        raise FileNotFoundError(f"No PNG files in {directory}")

    frames = []
    for p in png_files[:max_frames]:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            print(f"  Warning: could not read {p.name}")
            continue
        if flip_v:
            img = cv2.flip(img, 0)
        frames.append(img)

    print(f"  Loaded {len(frames)} frames from {directory.name} "
          f"({'flipV applied' if flip_v else 'no flip'}), "
          f"shape={frames[0].shape if frames else 'N/A'}")
    return frames, meta


# ---------------------------------------------------------------------------
# Noise metrics
# ---------------------------------------------------------------------------

@dataclass
class SpatialNoiseStats:
    """Per-frame spatial noise characteristics."""
    b_std: float = 0.0
    g_std: float = 0.0
    r_std: float = 0.0
    b_hf: float = 0.0  # high-frequency residual per channel
    g_hf: float = 0.0
    r_hf: float = 0.0
    luma_hf: float = 0.0
    laplacian_var: float = 0.0  # detail metric
    dark_chroma_speckle: float = 0.0
    mean_luma: float = 0.0


@dataclass
class TemporalNoiseStats:
    """Between-frame temporal noise characteristics."""
    b_mad: float = 0.0  # mean absolute difference per channel
    g_mad: float = 0.0
    r_mad: float = 0.0
    max_ch_mad: float = 0.0  # max across channels
    pct_changed_5: float = 0.0  # % pixels with max-channel diff > 5
    pct_changed_10: float = 0.0
    pct_changed_20: float = 0.0
    ssim: float = 0.0


def compute_spatial_noise(frame: np.ndarray) -> SpatialNoiseStats:
    b, g, r = cv2.split(frame)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Per-channel std dev
    b_std = float(np.std(b))
    g_std = float(np.std(g))
    r_std = float(np.std(r))

    # High-frequency residual: pixel - local_mean (3x3 box)
    b_blur = cv2.boxFilter(b, -1, (3, 3))
    g_blur = cv2.boxFilter(g, -1, (3, 3))
    r_blur = cv2.boxFilter(r, -1, (3, 3))
    gray_blur = cv2.boxFilter(gray, -1, (3, 3))

    b_hf = float(np.mean(cv2.absdiff(b, b_blur)))
    g_hf = float(np.mean(cv2.absdiff(g, g_blur)))
    r_hf = float(np.mean(cv2.absdiff(r, r_blur)))
    luma_hf = float(np.mean(cv2.absdiff(gray, gray_blur)))

    # Laplacian variance (detail metric)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian_var = float(np.var(lap))

    # Dark chroma speckle (existing metric for comparison)
    frame_ds = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_LINEAR)
    ycrcb = cv2.cvtColor(frame_ds, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    dark_mask = y < 35
    dcs = 0.0
    if int(np.sum(dark_mask)) >= 100:
        cr_blur_s = cv2.boxFilter(cr, -1, (3, 3))
        cb_blur_s = cv2.boxFilter(cb, -1, (3, 3))
        dcs = float(np.mean(cv2.absdiff(cr, cr_blur_s)[dark_mask]) +
                     np.mean(cv2.absdiff(cb, cb_blur_s)[dark_mask]))

    return SpatialNoiseStats(
        b_std=b_std, g_std=g_std, r_std=r_std,
        b_hf=b_hf, g_hf=g_hf, r_hf=r_hf,
        luma_hf=luma_hf,
        laplacian_var=laplacian_var,
        dark_chroma_speckle=dcs,
        mean_luma=float(np.mean(gray)),
    )


def compute_temporal_noise(frame1: np.ndarray, frame2: np.ndarray) -> TemporalNoiseStats:
    b1, g1, r1 = cv2.split(frame1)
    b2, g2, r2 = cv2.split(frame2)

    b_diff = cv2.absdiff(b1, b2)
    g_diff = cv2.absdiff(g1, g2)
    r_diff = cv2.absdiff(r1, r2)

    b_mad = float(np.mean(b_diff))
    g_mad = float(np.mean(g_diff))
    r_mad = float(np.mean(r_diff))

    # Max-channel diff per pixel — what the tracker "sees"
    max_ch = np.maximum(np.maximum(b_diff, g_diff), r_diff)
    max_ch_mad = float(np.mean(max_ch))

    total_pixels = float(max_ch.size)
    pct5 = float(np.sum(max_ch > 5) / total_pixels * 100.0)
    pct10 = float(np.sum(max_ch > 10) / total_pixels * 100.0)
    pct20 = float(np.sum(max_ch > 20) / total_pixels * 100.0)

    # Grayscale SSIM (simplified — mean SSIM)
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    ssim_val = _ssim_gray(gray1, gray2)

    return TemporalNoiseStats(
        b_mad=b_mad, g_mad=g_mad, r_mad=r_mad,
        max_ch_mad=max_ch_mad,
        pct_changed_5=pct5, pct_changed_10=pct10, pct_changed_20=pct20,
        ssim=ssim_val,
    )


def _ssim_gray(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute mean SSIM between two grayscale images."""
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    img1f = img1.astype(np.float64)
    img2f = img2.astype(np.float64)

    mu1 = cv2.GaussianBlur(img1f, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2f, (11, 11), 1.5)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(img1f * img1f, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2f * img2f, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1f * img2f, (11, 11), 1.5) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return float(np.mean(ssim_map))


# ---------------------------------------------------------------------------
# Denoise strategies
# ---------------------------------------------------------------------------

class DenoiseStrategy:
    """Base class for denoise strategies."""

    def name(self) -> str:
        raise NotImplementedError

    def short_name(self) -> str:
        """Short name for table columns."""
        return self.name()[:30]

    def reset(self) -> None:
        pass

    def denoise(self, frame: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def is_temporal(self) -> bool:
        return False


# -- Baseline --

class Baseline(DenoiseStrategy):
    def name(self) -> str:
        return "Baseline (raw)"
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        return frame.copy()


# -- Simple spatial --

class GaussianBlur(DenoiseStrategy):
    def __init__(self, ksize: int = 3):
        self.ksize = ksize
    def name(self) -> str:
        return f"Gaussian {self.ksize}x{self.ksize}"
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(frame, (self.ksize, self.ksize), 0)


class MedianBlur(DenoiseStrategy):
    def __init__(self, ksize: int = 3):
        self.ksize = ksize
    def name(self) -> str:
        return f"Median {self.ksize}x{self.ksize}"
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        return cv2.medianBlur(frame, self.ksize)


class BilateralFilter(DenoiseStrategy):
    def __init__(self, d: int = 5, sigma_color: float = 30, sigma_space: float = 30):
        self.d = d
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space
    def name(self) -> str:
        return f"Bilateral d={self.d} sc={self.sigma_color:.0f}"
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        return cv2.bilateralFilter(frame, self.d, self.sigma_color, self.sigma_space)


# -- Chroma-only spatial --

class ChromaBox(DenoiseStrategy):
    """Box filter on Cr/Cb only, optionally dark-masked."""
    def __init__(self, ksize: int = 5, dark_thresh: int | None = None):
        self.ksize = ksize
        self.dark_thresh = dark_thresh
    def name(self) -> str:
        mask_str = f" dark<{self.dark_thresh}" if self.dark_thresh else " everywhere"
        return f"ChromaBox {self.ksize}x{self.ksize}{mask_str}"
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        cr_blur = cv2.boxFilter(cr, -1, (self.ksize, self.ksize))
        cb_blur = cv2.boxFilter(cb, -1, (self.ksize, self.ksize))
        if self.dark_thresh is not None:
            mask = y < self.dark_thresh
            cr_out = np.where(mask, cr_blur, cr)
            cb_out = np.where(mask, cb_blur, cb)
        else:
            cr_out = cr_blur
            cb_out = cb_blur
        return cv2.cvtColor(cv2.merge([y, cr_out, cb_out]), cv2.COLOR_YCrCb2BGR)


class ChromaMedian(DenoiseStrategy):
    """Median filter on Cr/Cb only, everywhere."""
    def __init__(self, ksize: int = 3):
        self.ksize = ksize
    def name(self) -> str:
        return f"ChromaMedian {self.ksize}x{self.ksize} everywhere"
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        cr_m = cv2.medianBlur(cr, self.ksize)
        cb_m = cv2.medianBlur(cb, self.ksize)
        return cv2.cvtColor(cv2.merge([y, cr_m, cb_m]), cv2.COLOR_YCrCb2BGR)


class ChromaPlusLumaSmooth(DenoiseStrategy):
    """Box on chroma + mild box on luma."""
    def __init__(self, luma_ksize: int = 3, chroma_ksize: int = 5):
        self.luma_ksize = luma_ksize
        self.chroma_ksize = chroma_ksize
    def name(self) -> str:
        return f"Chroma+Luma box Y{self.luma_ksize} CrCb{self.chroma_ksize}"
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y_blur = cv2.boxFilter(y, -1, (self.luma_ksize, self.luma_ksize))
        cr_blur = cv2.boxFilter(cr, -1, (self.chroma_ksize, self.chroma_ksize))
        cb_blur = cv2.boxFilter(cb, -1, (self.chroma_ksize, self.chroma_ksize))
        return cv2.cvtColor(cv2.merge([y_blur, cr_blur, cb_blur]), cv2.COLOR_YCrCb2BGR)


class DownsampleBoxUpsample(DenoiseStrategy):
    """Downsample, box filter chroma in small space, upsample."""
    def __init__(self, scale: float = 0.5, ksize: int = 5):
        self.scale = scale
        self.ksize = ksize
    def name(self) -> str:
        return f"DsBox scale={self.scale} k={self.ksize}"
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (int(w * self.scale), int(h * self.scale)),
                           interpolation=cv2.INTER_AREA)
        ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        cr_blur = cv2.boxFilter(cr, -1, (self.ksize, self.ksize))
        cb_blur = cv2.boxFilter(cb, -1, (self.ksize, self.ksize))
        merged = cv2.cvtColor(cv2.merge([y, cr_blur, cb_blur]), cv2.COLOR_YCrCb2BGR)
        return cv2.resize(merged, (w, h), interpolation=cv2.INTER_LINEAR)


class GuidedFilter(DenoiseStrategy):
    """Self-guided filter — edge-preserving smoother."""
    def __init__(self, radius: int = 4, eps: float = 0.01):
        self.radius = radius
        self.eps = eps  # eps relative to [0,1] range
    def name(self) -> str:
        return f"GuidedFilter r={self.radius} eps={self.eps}"
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        # Self-guided on each channel in float [0,1]
        frame_f = frame.astype(np.float32) / 255.0
        channels = cv2.split(frame_f)
        filtered = []
        for ch in channels:
            filtered.append(self._guided_single(ch, ch, self.radius, self.eps))
        result = cv2.merge(filtered)
        return np.clip(result * 255, 0, 255).astype(np.uint8)

    @staticmethod
    def _guided_single(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
        ksize = (2 * r + 1, 2 * r + 1)
        mean_I = cv2.boxFilter(I, -1, ksize)
        mean_p = cv2.boxFilter(p, -1, ksize)
        corr_Ip = cv2.boxFilter(I * p, -1, ksize)
        corr_II = cv2.boxFilter(I * I, -1, ksize)
        var_I = corr_II - mean_I * mean_I
        cov_Ip = corr_Ip - mean_I * mean_p
        a = cov_Ip / (var_I + eps)
        b = mean_p - a * mean_I
        mean_a = cv2.boxFilter(a, -1, ksize)
        mean_b = cv2.boxFilter(b, -1, ksize)
        return mean_a * I + mean_b


class NLMDenoise(DenoiseStrategy):
    """OpenCV fastNlMeansDenoisingColored — quality reference (slow)."""
    def __init__(self, h: float = 5, hcolor: float = 10, template: int = 7, search: int = 21):
        self.h = h
        self.hcolor = hcolor
        self.template = template
        self.search = search
    def name(self) -> str:
        return f"NLM h={self.h} hc={self.hcolor}"
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        return cv2.fastNlMeansDenoisingColored(frame, None, self.h, self.hcolor,
                                                self.template, self.search)


class LumaBilateralChromaBox(DenoiseStrategy):
    """Bilateral on luma channel + box on chroma."""
    def __init__(self, d: int = 5, sigma: float = 25, chroma_k: int = 5):
        self.d = d
        self.sigma = sigma
        self.chroma_k = chroma_k
    def name(self) -> str:
        return f"Y-bilateral+CrCb-box d={self.d} s={self.sigma:.0f}"
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y_filt = cv2.bilateralFilter(y, self.d, self.sigma, self.sigma)
        cr_filt = cv2.boxFilter(cr, -1, (self.chroma_k, self.chroma_k))
        cb_filt = cv2.boxFilter(cb, -1, (self.chroma_k, self.chroma_k))
        return cv2.cvtColor(cv2.merge([y_filt, cr_filt, cb_filt]), cv2.COLOR_YCrCb2BGR)


class GaussianChromaBox(DenoiseStrategy):
    """Gaussian on luma + box on chroma — cheaper than bilateral."""
    def __init__(self, luma_k: int = 3, chroma_k: int = 5):
        self.luma_k = luma_k
        self.chroma_k = chroma_k
    def name(self) -> str:
        return f"Y-gauss{self.luma_k}+CrCb-box{self.chroma_k}"
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y_filt = cv2.GaussianBlur(y, (self.luma_k, self.luma_k), 0)
        cr_filt = cv2.boxFilter(cr, -1, (self.chroma_k, self.chroma_k))
        cb_filt = cv2.boxFilter(cb, -1, (self.chroma_k, self.chroma_k))
        return cv2.cvtColor(cv2.merge([y_filt, cr_filt, cb_filt]), cv2.COLOR_YCrCb2BGR)


# -- Temporal strategies --

class TemporalAlphaBlend(DenoiseStrategy):
    """Simple IIR temporal filter: out = alpha*new + (1-alpha)*prev."""
    def __init__(self, alpha: float = 0.4):
        self.alpha = alpha
        self.accum = None
    def name(self) -> str:
        return f"TemporalIIR alpha={self.alpha}"
    def is_temporal(self) -> bool:
        return True
    def reset(self) -> None:
        self.accum = None
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        if self.accum is None:
            self.accum = frame.astype(np.float32)
            return frame.copy()
        cv2.accumulateWeighted(frame, self.accum, self.alpha)
        return cv2.convertScaleAbs(self.accum)


class MotionMaskedTemporalAvg(DenoiseStrategy):
    """Temporal blend only where pixels are static (per-pixel motion mask)."""
    def __init__(self, alpha: float = 0.3, motion_thresh: int = 15):
        self.alpha = alpha
        self.motion_thresh = motion_thresh
        self.accum = None
        self.prev = None
    def name(self) -> str:
        return f"MotionMask temporal a={self.alpha} t={self.motion_thresh}"
    def is_temporal(self) -> bool:
        return True
    def reset(self) -> None:
        self.accum = None
        self.prev = None
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        frame_f = frame.astype(np.float32)
        if self.accum is None:
            self.accum = frame_f.copy()
            self.prev = frame.copy()
            return frame.copy()

        # Per-pixel motion detection
        diff = cv2.absdiff(frame, self.prev)
        max_diff = np.max(diff, axis=2)
        static_mask = max_diff < self.motion_thresh

        # Blend only static pixels
        alpha_map = np.where(static_mask, self.alpha, 1.0).astype(np.float32)
        alpha_3ch = np.stack([alpha_map] * 3, axis=-1)

        self.accum = alpha_3ch * frame_f + (1.0 - alpha_3ch) * self.accum
        self.prev = frame.copy()
        return np.clip(self.accum, 0, 255).astype(np.uint8)


class TemporalMedian3(DenoiseStrategy):
    """Per-pixel median of last 3 frames."""
    def __init__(self):
        self.buffer: list[np.ndarray] = []
    def name(self) -> str:
        return "TemporalMedian (3-frame)"
    def is_temporal(self) -> bool:
        return True
    def reset(self) -> None:
        self.buffer = []
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        self.buffer.append(frame.copy())
        if len(self.buffer) > 3:
            self.buffer.pop(0)
        if len(self.buffer) < 3:
            return frame.copy()
        stack = np.stack(self.buffer, axis=0)
        return np.median(stack, axis=0).astype(np.uint8)


# -- Hybrid strategies --

class ChromaSpatialTemporalLuma(DenoiseStrategy):
    """Spatial chroma box everywhere + temporal IIR on luma only."""
    def __init__(self, chroma_k: int = 5, alpha: float = 0.4):
        self.chroma_k = chroma_k
        self.alpha = alpha
        self.y_accum = None
    def name(self) -> str:
        return f"ChromaBox{self.chroma_k}+TemporalY a={self.alpha}"
    def is_temporal(self) -> bool:
        return True
    def reset(self) -> None:
        self.y_accum = None
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)

        # Spatial: smooth chroma
        cr_filt = cv2.boxFilter(cr, -1, (self.chroma_k, self.chroma_k))
        cb_filt = cv2.boxFilter(cb, -1, (self.chroma_k, self.chroma_k))

        # Temporal: smooth luma
        y_f = y.astype(np.float32)
        if self.y_accum is None:
            self.y_accum = y_f.copy()
        else:
            cv2.accumulateWeighted(y_f, self.y_accum, self.alpha)
        y_out = np.clip(self.y_accum, 0, 255).astype(np.uint8)

        return cv2.cvtColor(cv2.merge([y_out, cr_filt, cb_filt]), cv2.COLOR_YCrCb2BGR)


class SpatialPlusMotionMaskedTemporal(DenoiseStrategy):
    """Chain: spatial denoise first, then motion-masked temporal on result."""
    def __init__(self, spatial: DenoiseStrategy, alpha: float = 0.3, motion_thresh: int = 12):
        self.spatial = spatial
        self.temporal = MotionMaskedTemporalAvg(alpha, motion_thresh)
    def name(self) -> str:
        return f"{self.spatial.name()[:20]}+MotionTemp"
    def is_temporal(self) -> bool:
        return True
    def reset(self) -> None:
        self.spatial.reset()
        self.temporal.reset()
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        spatial_out = self.spatial.denoise(frame)
        return self.temporal.denoise(spatial_out)


class DownsampleGuidedFilter(DenoiseStrategy):
    """Downsample, guided filter in small space, upsample."""
    def __init__(self, scale: float = 0.5, radius: int = 4, eps: float = 0.02):
        self.scale = scale
        self.radius = radius
        self.eps = eps
    def name(self) -> str:
        return f"DsGuided s={self.scale} r={self.radius}"
    def denoise(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        small_w, small_h = int(w * self.scale), int(h * self.scale)
        small = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_AREA)
        small_f = small.astype(np.float32) / 255.0
        channels = cv2.split(small_f)
        filtered = []
        for ch in channels:
            filtered.append(GuidedFilter._guided_single(ch, ch, self.radius, self.eps))
        merged = cv2.merge(filtered)
        result = np.clip(merged * 255, 0, 255).astype(np.uint8)
        return cv2.resize(result, (w, h), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------------------
# Benchmark engine
# ---------------------------------------------------------------------------

@dataclass
class StrategyResult:
    name: str
    # Noise reduction
    avg_temporal_b_mad: float = 0.0
    avg_temporal_g_mad: float = 0.0
    avg_temporal_r_mad: float = 0.0
    avg_temporal_max_ch_mad: float = 0.0
    avg_pct_changed_5: float = 0.0
    avg_pct_changed_10: float = 0.0
    avg_ssim: float = 0.0
    # Spatial noise
    avg_luma_hf: float = 0.0
    avg_chroma_hf: float = 0.0  # mean of B_hf + R_hf (color channels)
    # Detail preservation
    avg_laplacian_var: float = 0.0
    laplacian_retention_pct: float = 0.0  # vs baseline
    # Runtime
    avg_ms: float = 0.0
    p95_ms: float = 0.0


def run_strategy_benchmark(
    frames: list[np.ndarray],
    strategy: DenoiseStrategy,
    baseline_laplacian: float,
) -> StrategyResult:
    strategy.reset()

    times_ms: list[float] = []
    denoised_frames: list[np.ndarray] = []

    # Process all frames
    for frame in frames:
        t0 = time.perf_counter()
        out = strategy.denoise(frame)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        denoised_frames.append(out)

    # Compute metrics on denoised output
    spatial_stats: list[SpatialNoiseStats] = []
    temporal_stats: list[TemporalNoiseStats] = []

    for i, df in enumerate(denoised_frames):
        spatial_stats.append(compute_spatial_noise(df))
        if i > 0:
            temporal_stats.append(compute_temporal_noise(denoised_frames[i - 1], df))

    avg_lap = float(np.mean([s.laplacian_var for s in spatial_stats])) if spatial_stats else 0.0
    avg_luma_hf = float(np.mean([s.luma_hf for s in spatial_stats])) if spatial_stats else 0.0
    avg_chroma_hf = float(np.mean([(s.b_hf + s.r_hf) / 2.0 for s in spatial_stats])) if spatial_stats else 0.0

    result = StrategyResult(name=strategy.name())

    if temporal_stats:
        result.avg_temporal_b_mad = float(np.mean([t.b_mad for t in temporal_stats]))
        result.avg_temporal_g_mad = float(np.mean([t.g_mad for t in temporal_stats]))
        result.avg_temporal_r_mad = float(np.mean([t.r_mad for t in temporal_stats]))
        result.avg_temporal_max_ch_mad = float(np.mean([t.max_ch_mad for t in temporal_stats]))
        result.avg_pct_changed_5 = float(np.mean([t.pct_changed_5 for t in temporal_stats]))
        result.avg_pct_changed_10 = float(np.mean([t.pct_changed_10 for t in temporal_stats]))
        result.avg_ssim = float(np.mean([t.ssim for t in temporal_stats]))

    result.avg_luma_hf = avg_luma_hf
    result.avg_chroma_hf = avg_chroma_hf
    result.avg_laplacian_var = avg_lap
    result.laplacian_retention_pct = (avg_lap / baseline_laplacian * 100.0) if baseline_laplacian > 0 else 100.0

    result.avg_ms = float(np.mean(times_ms)) if times_ms else 0.0
    result.p95_ms = float(np.percentile(times_ms, 95)) if times_ms else 0.0

    return result


def get_all_strategies() -> list[DenoiseStrategy]:
    """Build the full tournament roster."""
    strategies: list[DenoiseStrategy] = [
        # Baseline
        Baseline(),

        # Simple spatial
        GaussianBlur(3),
        GaussianBlur(5),
        MedianBlur(3),
        MedianBlur(5),
        BilateralFilter(5, 30, 30),
        BilateralFilter(7, 50, 50),

        # Chroma-only
        ChromaBox(5, dark_thresh=45),     # existing approach
        ChromaBox(5, dark_thresh=None),   # same but everywhere
        ChromaBox(7, dark_thresh=None),
        ChromaMedian(3),
        ChromaMedian(5),

        # Chroma + luma
        ChromaPlusLumaSmooth(3, 5),
        GaussianChromaBox(3, 5),
        GaussianChromaBox(3, 7),
        LumaBilateralChromaBox(5, 25, 5),

        # Downsampled
        DownsampleBoxUpsample(0.5, 5),
        DownsampleBoxUpsample(0.5, 7),

        # Guided filter
        GuidedFilter(4, 0.01),
        GuidedFilter(4, 0.04),
        DownsampleGuidedFilter(0.5, 4, 0.02),

        # Reference quality (slow)
        NLMDenoise(5, 10),
        NLMDenoise(8, 15),

        # Temporal
        TemporalAlphaBlend(0.4),
        TemporalAlphaBlend(0.25),
        MotionMaskedTemporalAvg(0.3, 15),
        MotionMaskedTemporalAvg(0.3, 25),
        TemporalMedian3(),

        # Hybrid
        ChromaSpatialTemporalLuma(5, 0.4),
        SpatialPlusMotionMaskedTemporal(ChromaBox(5), 0.3, 12),
        SpatialPlusMotionMaskedTemporal(GaussianChromaBox(3, 5), 0.3, 15),
    ]
    return strategies


def get_quick_strategies() -> list[DenoiseStrategy]:
    """Small roster for fast raw-PNG loops on full-resolution captures."""
    return [
        Baseline(),
        TemporalAlphaBlend(0.2),
        TemporalAlphaBlend(0.25),
        TemporalAlphaBlend(0.3),
        TemporalAlphaBlend(0.35),
        TemporalAlphaBlend(0.4),
        TemporalAlphaBlend(0.45),
        TemporalAlphaBlend(0.5),
        ChromaBox(7, dark_thresh=None),
        DownsampleBoxUpsample(0.5, 7),
        GaussianChromaBox(3, 5),
        ChromaSpatialTemporalLuma(5, 0.4),
    ]


def is_expensive_strategy(strategy: DenoiseStrategy) -> bool:
    """Return True for reference-quality filters that are too slow for quick loops."""
    return isinstance(
        strategy,
        (
            GuidedFilter,
            DownsampleGuidedFilter,
            NLMDenoise,
            MotionMaskedTemporalAvg,
            SpatialPlusMotionMaskedTemporal,
        ),
    )


# ---------------------------------------------------------------------------
# Output / reporting
# ---------------------------------------------------------------------------

def print_noise_characterization(frames: list[np.ndarray], label: str) -> None:
    """Print noise stats for raw frames."""
    print(f"\n{'=' * 100}")
    print(f"NOISE CHARACTERIZATION: {label}")
    print(f"{'=' * 100}")

    spatial_all: list[SpatialNoiseStats] = []
    temporal_all: list[TemporalNoiseStats] = []

    for i, frame in enumerate(frames):
        spatial_all.append(compute_spatial_noise(frame))
        if i > 0:
            temporal_all.append(compute_temporal_noise(frames[i - 1], frame))

    # Spatial summary
    print(f"\n--- Spatial Noise (averaged over {len(frames)} frames) ---")
    print(f"  Mean luma:           {np.mean([s.mean_luma for s in spatial_all]):.1f}")
    print(f"  Per-channel std:     B={np.mean([s.b_std for s in spatial_all]):.2f}  "
          f"G={np.mean([s.g_std for s in spatial_all]):.2f}  "
          f"R={np.mean([s.r_std for s in spatial_all]):.2f}")
    print(f"  HF residual:         B={np.mean([s.b_hf for s in spatial_all]):.3f}  "
          f"G={np.mean([s.g_hf for s in spatial_all]):.3f}  "
          f"R={np.mean([s.r_hf for s in spatial_all]):.3f}  "
          f"Y={np.mean([s.luma_hf for s in spatial_all]):.3f}")
    print(f"  Laplacian variance:  {np.mean([s.laplacian_var for s in spatial_all]):.1f}")
    print(f"  Dark chroma speckle: {np.mean([s.dark_chroma_speckle for s in spatial_all]):.3f}")

    if temporal_all:
        print(f"\n--- Temporal Noise ({len(temporal_all)} consecutive pairs) ---")
        print(f"  Per-channel MAD:     B={np.mean([t.b_mad for t in temporal_all]):.3f}  "
              f"G={np.mean([t.g_mad for t in temporal_all]):.3f}  "
              f"R={np.mean([t.r_mad for t in temporal_all]):.3f}")
        print(f"  Max-channel MAD:     {np.mean([t.max_ch_mad for t in temporal_all]):.3f}")
        print(f"  % pixels diff > 5:  {np.mean([t.pct_changed_5 for t in temporal_all]):.1f}%")
        print(f"  % pixels diff > 10: {np.mean([t.pct_changed_10 for t in temporal_all]):.1f}%")
        print(f"  % pixels diff > 20: {np.mean([t.pct_changed_20 for t in temporal_all]):.1f}%")
        print(f"  SSIM:                {np.mean([t.ssim for t in temporal_all]):.4f}")


def print_tournament_results(results: list[StrategyResult], label: str) -> None:
    """Print the strategy tournament scoreboard."""
    print(f"\n{'=' * 160}")
    print(f"DENOISE TOURNAMENT: {label}")
    print(f"{'=' * 160}")

    # Header
    print(f"{'Strategy':<42} | "
          f"{'TempMAD':>7} | {'B':>5} {'G':>5} {'R':>5} | "
          f"{'%>5':>6} {'%>10':>6} | "
          f"{'SSIM':>6} | "
          f"{'LumaHF':>7} {'ChromHF':>7} | "
          f"{'LapVar':>8} {'Ret%':>5} | "
          f"{'Avg ms':>7} {'P95':>7}")
    print("-" * 160)

    for r in results:
        print(f"{r.name:<42} | "
              f"{r.avg_temporal_max_ch_mad:>7.3f} | "
              f"{r.avg_temporal_b_mad:>5.2f} {r.avg_temporal_g_mad:>5.2f} {r.avg_temporal_r_mad:>5.2f} | "
              f"{r.avg_pct_changed_5:>6.1f} {r.avg_pct_changed_10:>6.1f} | "
              f"{r.avg_ssim:>6.4f} | "
              f"{r.avg_luma_hf:>7.3f} {r.avg_chroma_hf:>7.3f} | "
              f"{r.avg_laplacian_var:>8.1f} {r.laplacian_retention_pct:>5.1f} | "
              f"{r.avg_ms:>7.2f} {r.p95_ms:>7.2f}")

    print("-" * 160)

    # Quick summary: sort by temporal stability (lower max_ch_mad = better)
    ranked = sorted(results, key=lambda r: r.avg_temporal_max_ch_mad)
    print(f"\n  TOP 5 by temporal stability (lowest max-channel MAD):")
    for i, r in enumerate(ranked[:5]):
        print(f"    {i+1}. {r.name:<40}  MAD={r.avg_temporal_max_ch_mad:.3f}  "
              f"Detail={r.laplacian_retention_pct:.0f}%  Cost={r.avg_ms:.1f}ms")

    # Best under budget
    budget_ms = 3.0
    affordable = [r for r in results if r.avg_ms < budget_ms and r.name != "Baseline (raw)"]
    if affordable:
        best_affordable = min(affordable, key=lambda r: r.avg_temporal_max_ch_mad)
        print(f"\n  BEST under {budget_ms}ms budget: {best_affordable.name}  "
              f"MAD={best_affordable.avg_temporal_max_ch_mad:.3f}  "
              f"Detail={best_affordable.laplacian_retention_pct:.0f}%  "
              f"Cost={best_affordable.avg_ms:.1f}ms")


def save_sample_outputs(
    frames: list[np.ndarray],
    strategies: list[DenoiseStrategy],
    output_dir: Path,
    sample_index: int = 0,
) -> None:
    """Save denoised sample of one frame per strategy for visual comparison."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if sample_index >= len(frames):
        sample_index = 0
    frame = frames[sample_index]

    # Save raw
    cv2.imwrite(str(output_dir / "00_baseline.png"), frame)

    for i, strat in enumerate(strategies):
        strat.reset()
        # For temporal strategies, feed a few frames first
        if strat.is_temporal():
            for f in frames[:sample_index]:
                strat.denoise(f)

        out = strat.denoise(frame)
        safe_name = strat.name().replace(" ", "_").replace("/", "_").replace("=", "")[:40]
        cv2.imwrite(str(output_dir / f"{i+1:02d}_{safe_name}.png"), out)

    print(f"  Saved {len(strategies) + 1} sample frames to {output_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Comprehensive raw-frame Arducam low-light denoise benchmark.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--person-dir", type=str,
                        default="Arducam Noise/ardu_noise_capture_2026-05-21T18-17-09",
                        help="Directory with person-moving PNG captures")
    parser.add_argument("--black-dir", type=str,
                        default="Arducam Noise/ardu_noise_capture_2026-05-21T18-20-28 black",
                        help="Directory with pure-black PNG captures")
    parser.add_argument("--all", action="store_true",
                        help="Run both person and black clips")
    parser.add_argument("--max-frames", type=int, default=30,
                        help="Max frames to load per clip")
    parser.add_argument("--sample-index", type=int, default=5,
                        help="Frame index for visual sample outputs")
    parser.add_argument("--save-samples", action="store_true",
                        help="Save denoised sample frames as PNGs")
    parser.add_argument("--output-dir", type=str, default="output/denoise_benchmark",
                        help="Directory for sample output PNGs")
    parser.add_argument("--skip-slow", action="store_true",
                        help="Skip guided/NLM/motion-mask strategies that are too slow for quick loops")
    parser.add_argument("--quick", action="store_true",
                        help="Run the small alpha-focused roster used for iterative tuning")
    parser.add_argument("--characterize-only", action="store_true",
                        help="Only run noise characterization, skip tournament")
    args = parser.parse_args()

    clips: list[tuple[str, Path]] = []

    if args.all or (not args.person_dir and not args.black_dir):
        clips.append(("person", Path(args.person_dir)))
        clips.append(("black", Path(args.black_dir)))
    else:
        if args.person_dir:
            clips.append(("person", Path(args.person_dir)))
        if args.black_dir:
            clips.append(("black", Path(args.black_dir)))

    strategies = get_quick_strategies() if args.quick else get_all_strategies()
    if args.skip_slow:
        strategies = [s for s in strategies if not is_expensive_strategy(s)]

    for label, clip_dir in clips:
        if not clip_dir.exists():
            print(f"Warning: {clip_dir} does not exist, skipping")
            continue

        print(f"\nLoading {label} clip from {clip_dir}...")
        frames, meta = load_png_frames(clip_dir, args.max_frames)

        if not frames:
            continue

        # Phase 1: Noise characterization
        print_noise_characterization(frames, f"{label} ({clip_dir.name})")

        if args.characterize_only:
            continue

        # Phase 2: Tournament
        print(f"\nRunning tournament on {label} clip ({len(frames)} frames, "
              f"{len(strategies)} strategies)...")

        # Get baseline laplacian for detail retention calculation
        baseline = Baseline()
        baseline_result = run_strategy_benchmark(frames, baseline, 1.0)
        baseline_lap = baseline_result.avg_laplacian_var
        baseline_result.laplacian_retention_pct = 100.0

        results: list[StrategyResult] = [baseline_result]
        for strat in strategies:
            if isinstance(strat, Baseline):
                continue
            print(f"  Benchmarking: {strat.name():<45}", end="", flush=True)
            r = run_strategy_benchmark(frames, strat, baseline_lap)
            results.append(r)
            print(f"  MAD={r.avg_temporal_max_ch_mad:.3f}  "
                  f"Detail={r.laplacian_retention_pct:.0f}%  "
                  f"Cost={r.avg_ms:.1f}ms")

        print_tournament_results(results, f"{label} ({clip_dir.name})")

        # Save samples
        if args.save_samples:
            sample_dir = Path(args.output_dir) / label
            save_sample_outputs(frames, strategies, sample_dir, args.sample_index)


if __name__ == "__main__":
    main()
