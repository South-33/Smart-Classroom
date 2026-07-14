from __future__ import annotations

from dataclasses import asdict, dataclass
import queue
import threading
import time
from typing import Callable, Sequence

import numpy as np

from .config import AdaptiveExposureConfig, CameraProfile
from .types import TrackSnapshot


@dataclass(slots=True)
class ExposureTelemetry:
    enabled: bool = True
    source: str = "idle"
    measured_luma: float | None = None
    target_luma: float | None = None
    exposure: int | None = None
    requested_exposure: int | None = None
    roi_count: int = 0
    clipped_fraction: float = 0.0
    updates: int = 0
    error: str | None = None

    def payload(self) -> dict[str, bool | float | int | str | None]:
        return {f"adaptive_exposure_{key}": value for key, value in asdict(self).items()}


class AdaptiveExposureController:
    """Face-priority UVC exposure controller with a non-blocking device writer."""

    def __init__(
        self,
        camera_index: int,
        profile: CameraProfile,
        *,
        setter: Callable[[int, str, int], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.camera_index = int(camera_index)
        self.config = profile.adaptive_exposure
        self._enabled = bool(self.config.enabled)
        self._clock = clock
        self._setter = setter or _set_uvc_control
        configured_exposure = profile.uvc_controls.get(self.config.control_name)
        self._exposure = int(round(float(
            configured_exposure if configured_exposure is not None else self.config.initial_exposure
        )))
        self._exposure = _clamp_int(self._exposure, self.config.min_exposure, self.config.max_exposure)
        self._last_metered_at = float("-inf")
        self._last_subject_at = float("-inf")
        self._telemetry = ExposureTelemetry(enabled=self._enabled, exposure=self._exposure)
        self._commands: queue.Queue[int | None] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._meter_lock = threading.Lock()
        self._last_source = "idle"
        self._writer = threading.Thread(
            target=self._writer_loop,
            name=f"adaptive-exposure-{self.camera_index}",
            daemon=True,
        )
        self._writer.start()

    def observe(
        self,
        frame: np.ndarray,
        snapshots: Sequence[TrackSnapshot],
        *,
        now: float | None = None,
    ) -> dict[str, bool | float | int | str | None]:
        with self._meter_lock:
            return self._observe_locked(frame, snapshots, now=now)

    def _observe_locked(
        self,
        frame: np.ndarray,
        snapshots: Sequence[TrackSnapshot],
        *,
        now: float | None = None,
    ) -> dict[str, bool | float | int | str | None]:
        if not self._enabled:
            return self.telemetry()
        current_time = self._clock() if now is None else float(now)
        source, regions = _metering_regions(frame.shape, snapshots, self.config)
        if regions:
            # Refresh subject presence on every AI observation even when the
            # slower UVC metering cadence suppresses this particular update.
            self._last_subject_at = current_time
        subject_priority = bool(regions) and self._last_source in {"idle", "scene"}
        if (
            not subject_priority
            and current_time - self._last_metered_at < self.config.update_interval_seconds
        ):
            return self.telemetry()
        self._last_metered_at = current_time

        if not regions:
            if current_time - self._last_subject_at < self.config.subject_hold_seconds:
                with self._lock:
                    self._telemetry.source = "subject_hold"
                return self.telemetry()
            source = "scene"
            regions = [_scene_region(frame.shape)]
        self._last_source = source

        meter_percentile = {
            "face": self.config.face_meter_percentile,
            "person": self.config.person_meter_percentile,
            "scene": self.config.scene_meter_percentile,
        }[source]
        samples = [_region_sample(frame, region, meter_percentile) for region in regions]
        samples = [sample for sample in samples if sample is not None]
        if not samples:
            return self.telemetry()

        lumas = [sample[0] for sample in samples]
        weights = [sample[1] for sample in samples]
        measured_luma = _weighted_quantile(lumas, weights, self.config.multi_subject_quantile)
        clipped_fraction = sum(sample[2] * sample[1] for sample in samples) / max(1.0, sum(weights))
        target_luma = {
            "face": self.config.face_target_luma,
            "person": self.config.person_target_luma,
            "scene": self.config.scene_target_luma,
        }[source]
        requested = self._next_exposure(measured_luma, target_luma, clipped_fraction, source)

        with self._lock:
            self._telemetry.source = source
            self._telemetry.measured_luma = round(measured_luma, 2)
            self._telemetry.target_luma = target_luma
            self._telemetry.roi_count = len(samples)
            self._telemetry.clipped_fraction = round(clipped_fraction, 4)
            self._telemetry.requested_exposure = requested
        if requested != self._exposure:
            self._queue_latest(requested)
        return self.telemetry()

    def telemetry(self) -> dict[str, bool | float | int | str | None]:
        with self._lock:
            return self._telemetry.payload()

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)
            self._telemetry.enabled = self._enabled
            self._telemetry.source = "idle" if self._enabled else "disabled"

    def set_current_exposure(self, exposure: int) -> None:
        value = _clamp_int(exposure, self.config.min_exposure, self.config.max_exposure)
        self._exposure = value
        with self._lock:
            self._telemetry.exposure = value
            self._telemetry.requested_exposure = value

    def close(self) -> None:
        self._stop.set()
        self._queue_latest(None)
        self._writer.join(timeout=1.0)

    def _next_exposure(
        self,
        measured: float,
        target: float,
        clipped_fraction: float,
        source: str,
    ) -> int:
        error = target - measured
        if abs(error) <= self.config.deadband_luma:
            return self._exposure
        ratio = target / max(8.0, measured)
        ratio = min(self.config.max_step_ratio, max(self.config.min_step_ratio, ratio))
        if clipped_fraction >= self.config.clipped_fraction_limit and (source == "scene" or error <= 0):
            ratio = min(ratio, self.config.clipped_step_ratio)
        raw_target = self._exposure * ratio
        filtered = self._exposure + self.config.filter_speed * (raw_target - self._exposure)
        requested = _clamp_int(round(filtered), self.config.min_exposure, self.config.max_exposure)
        minimum_change = max(1, round(self._exposure * self.config.min_change_ratio))
        if abs(requested - self._exposure) < minimum_change:
            requested = self._exposure + (minimum_change if error > 0 else -minimum_change)
            requested = _clamp_int(requested, self.config.min_exposure, self.config.max_exposure)
        return requested

    def _queue_latest(self, value: int | None) -> None:
        while True:
            try:
                self._commands.put_nowait(value)
                return
            except queue.Full:
                try:
                    self._commands.get_nowait()
                except queue.Empty:
                    return

    def _writer_loop(self) -> None:
        while not self._stop.is_set():
            try:
                requested = self._commands.get(timeout=0.25)
            except queue.Empty:
                continue
            if requested is None:
                return
            try:
                self._setter(self.camera_index, self.config.control_name, requested)
                self._exposure = requested
                with self._lock:
                    self._telemetry.exposure = requested
                    self._telemetry.updates += 1
                    self._telemetry.error = None
            except Exception as exc:  # pragma: no cover - hardware error surface
                with self._lock:
                    self._telemetry.error = f"{type(exc).__name__}: {exc}"


def create_adaptive_exposure_controller(
    camera_index: int,
    profile: CameraProfile,
) -> AdaptiveExposureController | None:
    if not profile.adaptive_exposure.available:
        return None
    return AdaptiveExposureController(camera_index, profile)


def _metering_regions(
    frame_shape: tuple[int, ...],
    snapshots: Sequence[TrackSnapshot],
    config: AdaptiveExposureConfig,
) -> tuple[str, list[tuple[int, int, int, int]]]:
    height, width = frame_shape[:2]
    faces: list[tuple[int, int, int, int]] = []
    people: list[tuple[int, int, int, int]] = []
    for snapshot in snapshots:
        person = _clip_bbox(snapshot.bbox, width, height)
        if person is None:
            continue
        face_is_current = getattr(snapshot, "sample_age_frames", None) in {None, 0}
        if snapshot.face_bbox is not None and face_is_current:
            face = _clip_bbox(snapshot.face_bbox, width, height)
            if face is not None and _intersection_ratio(face, person) >= 0.65:
                faces.append(_expand_bbox(face, width, height, config.face_padding_ratio))
                continue
        x1, y1, x2, y2 = person
        person_width = x2 - x1
        head_x_margin = round(person_width * (1.0 - config.head_width_ratio) / 2.0)
        head_y2 = y1 + max(1, round((y2 - y1) * config.head_height_ratio))
        people.append((x1 + head_x_margin, y1, x2 - head_x_margin, head_y2))
    if faces:
        return "face", faces
    if people:
        return "person", people
    return "scene", []


def _region_sample(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    percentile: float,
) -> tuple[float, float, float] | None:
    x1, y1, x2, y2 = bbox
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    stride_y = max(1, crop.shape[0] // 48)
    stride_x = max(1, crop.shape[1] // 48)
    sampled = crop[::stride_y, ::stride_x]
    if sampled.ndim == 2:
        luma = sampled.astype(np.float32)
    else:
        pixels = sampled.astype(np.float32)
        luma = (pixels[..., 0] * 0.114) + (pixels[..., 1] * 0.587) + (pixels[..., 2] * 0.299)
    measured = float(np.percentile(luma, max(0.0, min(100.0, percentile))))
    clipped = float(np.mean(luma >= 250.0))
    area_weight = max(1.0, float(np.sqrt((x2 - x1) * (y2 - y1))))
    return measured, area_weight, clipped


def _weighted_quantile(values: Sequence[float], weights: Sequence[float], quantile: float) -> float:
    ordered = sorted(zip(values, weights), key=lambda item: item[0])
    threshold = max(0.0, min(1.0, quantile)) * sum(weight for _, weight in ordered)
    cumulative = 0.0
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= threshold:
            return float(value)
    return float(ordered[-1][0])


def _scene_region(frame_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    return (round(width * 0.1), round(height * 0.1), round(width * 0.9), round(height * 0.9))


def _clip_bbox(
    bbox: tuple[int, int, int, int], width: int, height: int
) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = bbox
    clipped = (
        max(0, min(width, int(x1))),
        max(0, min(height, int(y1))),
        max(0, min(width, int(x2))),
        max(0, min(height, int(y2))),
    )
    return clipped if clipped[2] > clipped[0] and clipped[3] > clipped[1] else None


def _expand_bbox(
    bbox: tuple[int, int, int, int], width: int, height: int, ratio: float
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    pad_x = round((x2 - x1) * ratio)
    pad_y = round((y2 - y1) * ratio)
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def _intersection_ratio(
    inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]
) -> float:
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    inner_area = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return intersection / inner_area


def _clamp_int(value: int, minimum: int, maximum: int) -> int:
    return max(int(minimum), min(int(maximum), int(value)))


def _set_uvc_control(camera_index: int, name: str, value: int) -> None:
    from .camera_controls import write_camera_control

    write_camera_control(camera_index, name, value)
