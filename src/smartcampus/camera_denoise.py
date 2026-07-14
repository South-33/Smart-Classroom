from __future__ import annotations

from dataclasses import dataclass
import logging
from time import perf_counter

import cv2
import numpy as np

from .config import CameraConfig, CameraProfile

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CameraDenoiseResult:
    frame: np.ndarray
    metric: float
    active: bool
    processing_ms: float


class ConditionalLowLightDenoiser:
    """Profile-scoped low-light denoiser for Arducam speckle.

    The trigger uses downsampled dark-region chroma residuals. When active, the
    configured strategy handles the frame; temporal IIR is the Arducam default
    because raw low-light PNGs show luma and chroma noise moving between frames.
    """

    def __init__(self, profile: CameraProfile) -> None:
        self.profile = profile
        self.metric_ema = 0.0
        self.initialized = False
        self.active = False
        self.frame_index = 0
        self._torch = None
        self._accum = None
        if profile.low_light_denoise_use_gpu:
            try:
                import torch
            except Exception as exc:  # pragma: no cover - optional runtime dependency
                logger.warning("Low-light GPU denoise unavailable: %s", exc)
            else:
                if torch.cuda.is_available():
                    self._torch = torch
                else:
                    logger.warning("Low-light GPU denoise requested but torch CUDA is unavailable")

    def reset(self) -> None:
        self.metric_ema = 0.0
        self.initialized = False
        self.active = False
        self.frame_index = 0
        self._accum = None

    def process(self, frame: np.ndarray) -> CameraDenoiseResult:
        started = perf_counter()
        self.frame_index += 1
        interval = max(1, int(self.profile.low_light_denoise_metric_interval))
        should_measure = (not self.initialized) or (not self.active) or ((self.frame_index - 1) % interval == 0)
        if should_measure:
            metric = self._dark_chroma_speckle(frame)
            if not self.initialized:
                self.metric_ema = metric
                self.initialized = True
            else:
                alpha = self.profile.low_light_denoise_ema_alpha
                self.metric_ema = ((1.0 - alpha) * self.metric_ema) + (alpha * metric)
        else:
            metric = self.metric_ema

        was_active = self.active
        if not self.active and self.metric_ema > self.profile.low_light_denoise_trigger_on:
            self.active = True
        elif self.active and self.metric_ema < self.profile.low_light_denoise_trigger_off:
            self.active = False

        if self.active:
            if not was_active or self._accum is None or self._accum.shape != frame.shape:
                self._accum = frame.astype(np.float32)
            output = self._apply_denoise(frame)
        else:
            self._accum = None
            output = frame
        elapsed_ms = (perf_counter() - started) * 1000.0
        return CameraDenoiseResult(
            frame=output,
            metric=float(self.metric_ema),
            active=bool(self.active),
            processing_ms=elapsed_ms,
        )

    def _dark_chroma_speckle(self, frame: np.ndarray) -> float:
        probe_size = self.profile.low_light_denoise_processing_size
        metric = self._dark_chroma_speckle_at_size(frame, probe_size)
        if 1.8 <= metric < self.profile.low_light_denoise_trigger_on and probe_size != (320, 180):
            return self._dark_chroma_speckle_at_size(frame, (320, 180))
        return metric

    def _dark_chroma_speckle_at_size(self, frame: np.ndarray, probe_size: tuple[int, int]) -> float:
        frame_ds = cv2.resize(frame, probe_size, interpolation=cv2.INTER_AREA)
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

    def _apply_denoise(self, frame: np.ndarray) -> np.ndarray:
        strategy = self.profile.low_light_denoise_strategy
        if strategy == "temporal_iir":
            return self._denoise_temporal_iir(frame)
        elif strategy == "dark_chroma":
            return self._denoise_dark_chroma(frame)
        else:
            return self._denoise_dark_chroma(frame)

    def _denoise_temporal_iir(self, frame: np.ndarray) -> np.ndarray:
        alpha = self.profile.low_light_denoise_iir_alpha
        if self._accum is None or self._accum.shape != frame.shape:
            self._accum = frame.astype(np.float32)
            return frame

        try:
            cv2.accumulateWeighted(frame, self._accum, alpha)
            return cv2.convertScaleAbs(self._accum)
        except Exception as exc:
            logger.warning("cv2.accumulateWeighted failed: %s, falling back to numpy blending", exc)
            blend = alpha * frame.astype(np.float32) + (1.0 - alpha) * self._accum
            self._accum = blend
            return np.clip(blend, 0, 255).astype(np.uint8)

    def _denoise_dark_chroma(self, frame: np.ndarray) -> np.ndarray:
        if self._torch is not None:
            return self._denoise_dark_chroma_torch_cuda(frame)
        return self._denoise_dark_chroma_cpu(frame)

    def _denoise_dark_chroma_cpu(self, frame: np.ndarray) -> np.ndarray:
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

        output_cr = cv2.copyTo(filtered_cr, mask, cr.copy())
        output_cb = cv2.copyTo(filtered_cb, mask, cb.copy())
        return cv2.cvtColor(cv2.merge([y, output_cr, output_cb]), cv2.COLOR_YCrCb2BGR)

    def _denoise_dark_chroma_torch_cuda(self, frame: np.ndarray) -> np.ndarray:
        torch = self._torch
        if torch is None:
            return self._denoise_dark_chroma_cpu(frame)

        height, width = frame.shape[:2]
        target_width, target_height = self.profile.low_light_denoise_processing_size
        kernel_size = self.profile.low_light_denoise_kernel_size
        padding = kernel_size // 2

        with torch.inference_mode():
            bgr = torch.from_numpy(frame).to(device="cuda", dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
            b = bgr[:, 0:1]
            g = bgr[:, 1:2]
            r = bgr[:, 2:3]
            y = (0.114 * b) + (0.587 * g) + (0.299 * r)
            cr = ((r - y) * 0.713) + 128.0
            cb = ((b - y) * 0.564) + 128.0
            small = torch.nn.functional.interpolate(
                torch.cat([y, cr, cb], dim=1),
                size=(target_height, target_width),
                mode="bilinear",
                align_corners=False,
            )
            small_y = small[:, 0:1]
            small_cr = small[:, 1:2]
            small_cb = small[:, 2:3]
            small_mask = small_y < float(self.profile.low_light_denoise_dark_luma_threshold)
            filtered_cr = torch.nn.functional.avg_pool2d(small_cr, kernel_size, stride=1, padding=padding)
            filtered_cb = torch.nn.functional.avg_pool2d(small_cb, kernel_size, stride=1, padding=padding)
            output_cr_small = torch.where(small_mask, filtered_cr, small_cr)
            output_cb_small = torch.where(small_mask, filtered_cb, small_cb)
            output_cr_cb = torch.nn.functional.interpolate(
                torch.cat([output_cr_small, output_cb_small], dim=1),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
            output_cr = output_cr_cb[:, 0:1]
            output_cb = output_cr_cb[:, 1:2]
            output_r = y + (1.403 * (output_cr - 128.0))
            output_b = y + (1.773 * (output_cb - 128.0))
            output_g = (y - (0.114 * output_b) - (0.299 * output_r)) / 0.587
            output = torch.cat([output_b, output_g, output_r], dim=1)
            return (
                output.clamp(0, 255)
                .to(dtype=torch.uint8)
                .squeeze(0)
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )


def create_camera_denoiser(
    camera_cfg: CameraConfig,
    *,
    enabled: bool | None = None,
) -> ConditionalLowLightDenoiser | None:
    profile = camera_cfg.active_profile()
    if enabled is None:
        enabled = profile.low_light_denoise_enabled
    if not enabled:
        return None
    return ConditionalLowLightDenoiser(profile)
