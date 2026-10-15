from __future__ import annotations

from collections.abc import Callable
import threading

import numpy as np


class FrameLease:
    """Reference-counted ownership for a borrowed camera frame.

    A camera reader owns the underlying shared-memory slot until the final
    consumer releases this lease. Retainers must release exactly once; a
    repeated release is harmless so cleanup paths can be defensive.
    """

    __slots__ = ("frame", "_on_final_release", "_lock", "_references")

    def __init__(
        self,
        frame: np.ndarray,
        on_final_release: Callable[[], None],
    ) -> None:
        frame.flags.writeable = False
        self.frame = frame
        self._on_final_release = on_final_release
        self._lock = threading.Lock()
        self._references = 1

    def retain(self) -> "FrameLease":
        with self._lock:
            if self._references <= 0:
                raise RuntimeError("Cannot retain a released frame lease")
            self._references += 1
        return self

    def release(self) -> None:
        callback: Callable[[], None] | None = None
        with self._lock:
            if self._references <= 0:
                return
            self._references -= 1
            if self._references == 0:
                callback = self._on_final_release
        if callback is not None:
            callback()
