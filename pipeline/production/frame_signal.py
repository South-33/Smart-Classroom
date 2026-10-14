from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class FrameSignalGate:
    """Suppress model work only while the camera has no useful bright signal."""

    reject_below: float
    resume_above: float
    consecutive_frames: int = 3
    usable: bool = True
    luma: float | None = None
    _dark_frames: int = 0

    def observe(self, frame: np.ndarray) -> bool:
        # p95 rejects the camera's elevated black/noise floor while preserving
        # genuinely dim scenes that still contain useful highlights/structure.
        self.luma = sparse_bright_luma(frame)
        if self.usable:
            self._dark_frames = self._dark_frames + 1 if self.luma < self.reject_below else 0
            if self._dark_frames >= self.consecutive_frames:
                self.usable = False
        else:
            # Recovery is intentionally immediate. The gate still observes
            # every captured frame while inference is suppressed, so the first
            # frame with useful signal can return to YOLO in the same batch.
            if self.luma >= self.resume_above:
                self.usable = True
                self._dark_frames = 0
        return self.usable

    def payload(self) -> dict[str, bool | float | int | None]:
        return {
            "enabled": True,
            "usable": self.usable,
            "luma": None if self.luma is None else round(self.luma, 2),
            "luma_percentile": 95,
            "reject_below": self.reject_below,
            "resume_above": self.resume_above,
            "consecutive_frames": self.consecutive_frames,
        }


def sparse_bright_luma(frame: np.ndarray) -> float:
    """Return noise-resistant sparse p95 luma on the 0..255 scale."""

    luma = _sparse_luma(frame).reshape(-1)
    # Production 1920x1080 uint8 input yields a fixed 49x64 grid. Its linear
    # p95 is always 25% of the way from order statistic 2978 to 2979. Partition
    # the fresh luma array in place and avoid NumPy's generic percentile work.
    # Every other geometry/dtype retains the established implementation.
    if frame.dtype == np.uint8 and frame.shape[:2] == (1080, 1920):
        luma.partition((2978, 2979))
        lower = luma[2978]
        return float(lower + (luma[2979] - lower) * 0.25)
    return float(np.percentile(luma, 95.0))

def _sparse_luma(frame: np.ndarray) -> np.ndarray:
    """Return a bounded grid of noise-resistant luma samples.

    Four nearby pixels are averaged at each sparse location. That collapses
    uncorrelated dark sensor speckle without paying for a full-frame blur on
    every camera tick.
    """

    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError("frame must be an HWC color image")
    height, width = frame.shape[:2]
    if height < 3 or width < 3:
        sample = frame[..., :3].astype(np.float32, copy=False)
        return sample[..., 0] * 0.114 + sample[..., 1] * 0.587 + sample[..., 2] * 0.299

    step_y = max(1, height // 48)
    step_x = max(1, width // 64)
    if frame.dtype == np.uint8 and (height, width) == (1080, 1920):
        # Four uint8 samples sum to at most 1020, exactly representable in
        # uint16 and float32. Accumulate once before the float conversion.
        averaged = frame[
            0 : height - 2 : step_y, 0 : width - 2 : step_x, :3
        ].astype(np.uint16)
        averaged += frame[0 : height - 2 : step_y, 2:width:step_x, :3]
        averaged += frame[2:height:step_y, 0 : width - 2 : step_x, :3]
        averaged += frame[2:height:step_y, 2:width:step_x, :3]
        averaged = averaged.astype(np.float32)
        averaged *= 0.25
        return (
            averaged[..., 0] * 0.114
            + averaged[..., 1] * 0.587
            + averaged[..., 2] * 0.299
        )

    top_left = frame[0 : height - 2 : step_y, 0 : width - 2 : step_x, :3].astype(
        np.float32, copy=False
    )
    top_right = frame[0 : height - 2 : step_y, 2:width:step_x, :3].astype(
        np.float32, copy=False
    )
    bottom_left = frame[2:height:step_y, 0 : width - 2 : step_x, :3].astype(
        np.float32, copy=False
    )
    bottom_right = frame[2:height:step_y, 2:width:step_x, :3].astype(
        np.float32, copy=False
    )
    blue = (
        top_left[..., 0]
        + top_right[..., 0]
        + bottom_left[..., 0]
        + bottom_right[..., 0]
    ) * 0.25
    green = (
        top_left[..., 1]
        + top_right[..., 1]
        + bottom_left[..., 1]
        + bottom_right[..., 1]
    ) * 0.25
    red = (
        top_left[..., 2]
        + top_right[..., 2]
        + bottom_left[..., 2]
        + bottom_right[..., 2]
    ) * 0.25
    return blue * 0.114 + green * 0.587 + red * 0.299
