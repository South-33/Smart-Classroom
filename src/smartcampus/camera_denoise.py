from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from .config import CameraConfig, CameraProfile


@dataclass(slots=True)
class CameraDenoiseResult:
    frame: np.ndarray
    metric: float
    active: bool
    processing_ms: float


class ConditionalLowLightDenoiser:
    """Cheap dark-chroma smoother for Arducam low-light speckle.

    The trigger uses downsampled dark-region chroma residuals. When active, the
    reducer smooths Cr/Cb in dark regions. Profiles can also enable a stricter
    very-dark luma blend for black-frame sensor sparkle while leaving normal and
    bright pixels untouched.
    """

    def __init__(self, profile: CameraProfile) -> None:
        self.profile = profile
        self.metric_ema = 0.0
        self.initialized = False
        self.active = False

    def reset(self) -> None:
        self.metric_ema = 0.0
        self.initialized = False
        self.active = False

    def process(self, frame: np.ndarray) -> CameraDenoiseResult:
        started = perf_counter()
        metric = self._dark_chroma_speckle(frame)
        if not self.initialized:
            self.metric_ema = metric
            self.initialized = True
        else:
            alpha = self.profile.low_light_denoise_ema_alpha
            self.metric_ema = ((1.0 - alpha) * self.metric_ema) + (alpha * metric)

        if not self.active and self.metric_ema > self.profile.low_light_denoise_trigger_on:
            self.active = True
        elif self.active and self.metric_ema < self.profile.low_light_denoise_trigger_off:
            self.active = False

        output = self._denoise_dark_chroma(frame) if self.active else frame
        elapsed_ms = (perf_counter() - started) * 1000.0
        return CameraDenoiseResult(
            frame=output,
            metric=float(self.metric_ema),
            active=bool(self.active),
            processing_ms=elapsed_ms,
        )

    def _dark_chroma_speckle(self, frame: np.ndarray) -> float:
        frame_ds = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_LINEAR)
        ycrcb = cv2.cvtColor(frame_ds, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        dark_mask = y < self.profile.low_light_denoise_dark_luma_threshold
        if int(np.sum(dark_mask)) < 100:
            return 0.0

        cr_blur = cv2.boxFilter(cr, -1, (3, 3))
        cb_blur = cv2.boxFilter(cb, -1, (3, 3))
        cr_diff = cv2.absdiff(cr, cr_blur)
        cb_diff = cv2.absdiff(cb, cb_blur)
        return float(np.mean(cr_diff[dark_mask]) + np.mean(cb_diff[dark_mask]))

    def _denoise_dark_chroma(self, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        processing_size = self.profile.low_light_denoise_processing_size
        kernel_size = self.profile.low_light_denoise_kernel_size

        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)

        small = cv2.resize(frame, processing_size, interpolation=cv2.INTER_AREA)
        small_ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
        small_y, small_cr, small_cb = cv2.split(small_ycrcb)
        small_mask = small_y < self.profile.low_light_denoise_dark_luma_threshold
        small_cr_blur = cv2.boxFilter(small_cr, -1, (kernel_size, kernel_size))
        small_cb_blur = cv2.boxFilter(small_cb, -1, (kernel_size, kernel_size))

        filtered_cr = cv2.resize(small_cr_blur, (width, height), interpolation=cv2.INTER_LINEAR)
        filtered_cb = cv2.resize(small_cb_blur, (width, height), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(
            small_mask.astype(np.uint8) * 255,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

        output_y = y
        if self.profile.low_light_denoise_luma_enabled:
            small_y_blur = cv2.boxFilter(small_y, -1, (5, 5))
            filtered_y = cv2.resize(small_y_blur, (width, height), interpolation=cv2.INTER_LINEAR)
            luma_mask = (
                cv2.resize(
                    (small_y < self.profile.low_light_denoise_luma_threshold).astype(np.uint8) * 255,
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )
            )
            blend = self.profile.low_light_denoise_luma_blend
            blended_y = cv2.addWeighted(y, 1.0 - blend, filtered_y, blend, 0.0)
            output_y = cv2.copyTo(blended_y, luma_mask, y.copy())

        output_cr = cv2.copyTo(filtered_cr, mask, cr.copy())
        output_cb = cv2.copyTo(filtered_cb, mask, cb.copy())
        return cv2.cvtColor(cv2.merge([output_y, output_cr, output_cb]), cv2.COLOR_YCrCb2BGR)


def create_camera_denoiser(camera_cfg: CameraConfig) -> ConditionalLowLightDenoiser | None:
    profile = camera_cfg.active_profile()
    if not profile.low_light_denoise_enabled:
        return None
    return ConditionalLowLightDenoiser(profile)
