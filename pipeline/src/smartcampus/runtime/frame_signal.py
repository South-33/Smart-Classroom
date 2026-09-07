from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class FrameSignalGate:
    """Suppress model work only while a camera is consistently dark and flat."""

    reject_below: float
    resume_above: float
    reject_contrast_below: float = 12.0
    resume_contrast_above: float = 16.0
    consecutive_frames: int = 3
    usable: bool = True
    luma: float | None = None
    contrast: float | None = None
    _dark_frames: int = 0
    _signal_frames: int = 0

    def observe(self, frame: np.ndarray) -> bool:
        self.luma, self.contrast = sparse_luma_signal(frame)
        if self.usable:
            unusable = (
                self.luma < self.reject_below
                and self.contrast < self.reject_contrast_below
            )
            self._dark_frames = self._dark_frames + 1 if unusable else 0
            if self._dark_frames >= self.consecutive_frames:
                self.usable = False
                self._signal_frames = 0
        else:
            has_signal = (
                self.luma >= self.resume_above
                or self.contrast >= self.resume_contrast_above
            )
            self._signal_frames = self._signal_frames + 1 if has_signal else 0
            if self._signal_frames >= self.consecutive_frames:
                self.usable = True
                self._dark_frames = 0
        return self.usable

    def payload(self) -> dict[str, bool | float | int | None]:
        return {
            "enabled": True,
            "usable": self.usable,
            "luma": None if self.luma is None else round(self.luma, 2),
            "contrast": None if self.contrast is None else round(self.contrast, 2),
            "reject_below": self.reject_below,
            "resume_above": self.resume_above,
            "reject_contrast_below": self.reject_contrast_below,
            "resume_contrast_above": self.resume_contrast_above,
            "consecutive_frames": self.consecutive_frames,
        }


def sparse_luma_percentile(frame: np.ndarray, percentile: float = 75.0) -> float:
    """Measure useful scene signal from a bounded sparse sample of BGR pixels."""

    luma = _sparse_luma(frame)
    return float(np.percentile(luma, min(100.0, max(0.0, percentile))))


def sparse_luma_signal(frame: np.ndarray) -> tuple[float, float]:
    """Return sparse p75 luma and p95-p5 coherent contrast on the 0..255 scale."""

    luma = _sparse_luma(frame).reshape(-1)
    last = luma.size - 1
    positions = (last * 0.05, last * 0.75, last * 0.95)
    bounds = tuple(
        sorted(
            {
                index
                for position in positions
                for index in (int(position), min(last, int(position) + 1))
            }
        )
    )
    partitioned = np.partition(luma, bounds)

    def percentile_at(position: float) -> float:
        lower = int(position)
        upper = min(last, lower + 1)
        fraction = position - lower
        return float(
            partitioned[lower]
            + (partitioned[upper] - partitioned[lower]) * fraction
        )

    low, level, high = (percentile_at(position) for position in positions)
    return level, high - low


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
    top_left = frame[0 : height - 2 : step_y, 0 : width - 2 : step_x, :3].astype(
        np.float32,
        copy=False,
    )
    top_right = frame[0 : height - 2 : step_y, 2:width:step_x, :3].astype(
        np.float32,
        copy=False,
    )
    bottom_left = frame[2:height:step_y, 0 : width - 2 : step_x, :3].astype(
        np.float32,
        copy=False,
    )
    bottom_right = frame[2:height:step_y, 2:width:step_x, :3].astype(
        np.float32,
        copy=False,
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
