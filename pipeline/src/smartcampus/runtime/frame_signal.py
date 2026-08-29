from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class FrameSignalGate:
    """Suppress model work only after a camera is consistently unusably dark."""

    reject_below: float
    resume_above: float
    consecutive_frames: int = 3
    usable: bool = True
    luma: float | None = None
    _dark_frames: int = 0
    _bright_frames: int = 0

    def observe(self, frame: np.ndarray) -> bool:
        self.luma = sparse_luma_percentile(frame)
        if self.usable:
            self._dark_frames = self._dark_frames + 1 if self.luma < self.reject_below else 0
            if self._dark_frames >= self.consecutive_frames:
                self.usable = False
                self._bright_frames = 0
        else:
            self._bright_frames = self._bright_frames + 1 if self.luma >= self.resume_above else 0
            if self._bright_frames >= self.consecutive_frames:
                self.usable = True
                self._dark_frames = 0
        return self.usable

    def payload(self) -> dict[str, bool | float | int]:
        return {
            "enabled": True,
            "usable": self.usable,
            "luma": None if self.luma is None else round(self.luma, 2),
            "reject_below": self.reject_below,
            "resume_above": self.resume_above,
            "consecutive_frames": self.consecutive_frames,
        }


def sparse_luma_percentile(frame: np.ndarray, percentile: float = 75.0) -> float:
    """Measure useful scene signal from a bounded sparse sample of BGR pixels."""

    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError("frame must be an HWC color image")
    height, width = frame.shape[:2]
    sample = frame[:: max(1, height // 48), :: max(1, width // 64), :3].astype(
        np.float32,
        copy=False,
    )
    luma = sample[..., 0] * 0.114 + sample[..., 1] * 0.587 + sample[..., 2] * 0.299
    return float(np.percentile(luma, min(100.0, max(0.0, percentile))))
