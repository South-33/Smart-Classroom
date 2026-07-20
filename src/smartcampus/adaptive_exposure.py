from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from functools import lru_cache
import queue
import threading
import time
from typing import Callable, Sequence

import numpy as np

from .config import AdaptiveExposureConfig, CameraProfile
from .types import TrackSnapshot

logger = logging.getLogger(__name__)



@dataclass(slots=True)
class ExposureTelemetry:
    enabled: bool = True
    source: str = "idle"
    measured_luma: float | None = None
    target_luma: float | None = None
    exposure: int | None = None
    requested_exposure: int | None = None
    min_exposure: int | None = None
    max_exposure: int | None = None
    roi_count: int = 0
    clipped_fraction: float = 0.0
    scene_luma: float | None = None
    scene_clipped_fraction: float = 0.0
    firmware_low_light_active: bool = False
    firmware_exposure: int | None = None
    firmware_low_light_transitions: int = 0
    response_power: float = 1.0
    updates: int = 0
    error: str | None = None

    def payload(self) -> dict[str, bool | float | int | str | None]:
        return {f"adaptive_exposure_{key}": value for key, value in asdict(self).items()}


class AdaptiveExposureController:
    """Subject-priority UVC brightness controller with a non-blocking device writer."""

    def __init__(
        self,
        camera_index: int,
        profile: CameraProfile,
        *,
        setter: Callable[[int, str, int], None] | None = None,
        getter: Callable[[int, str], int | float] | None = None,
        exposure_bounds: tuple[int, int] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.camera_index = int(camera_index)
        self.config = profile.adaptive_exposure
        self._enabled = bool(self.config.enabled)
        self._clock = clock
        self._setter = setter or _set_uvc_control
        self._getter = getter or _get_uvc_control
        fallback_bounds = (int(self.config.min_exposure), int(self.config.max_exposure))
        self._min_exposure, self._max_exposure = exposure_bounds or fallback_bounds
        if self._min_exposure > self._max_exposure:
            self._min_exposure, self._max_exposure = fallback_bounds
        configured_exposure = profile.uvc_controls.get(self.config.control_name)
        self._exposure = int(round(float(
            configured_exposure if configured_exposure is not None else self.config.initial_exposure
        )))
        self._exposure = _clamp_int(self._exposure, self._min_exposure, self._max_exposure)

        self._shutter_control_name = self.config.shutter_control_name
        self._min_shutter_exposure = (
            self.config.min_shutter_exposure
            if self.config.min_shutter_exposure is not None
            else (5 if self.config.firmware_low_light_available else 20)
        )
        self._target_shutter_exposure = (
            self.config.target_shutter_exposure
            if self.config.target_shutter_exposure is not None
            else (30 if self.config.firmware_low_light_available else 150)
        )
        self._max_shutter_exposure = (
            self.config.max_shutter_exposure
            if self.config.max_shutter_exposure is not None
            else (100 if self.config.firmware_low_light_available else 667)
        )
        configured_shutter = profile.uvc_controls.get(self._shutter_control_name)
        self._shutter_exposure = int(round(float(configured_shutter if configured_shutter is not None else self._target_shutter_exposure)))
        self._shutter_exposure = _clamp_int(self._shutter_exposure, self._min_shutter_exposure, self._max_shutter_exposure)

        self._last_metered_at = float("-inf")
        self._last_subject_at = float("-inf")
        self._auto_exposure_control_value = int(profile.uvc_controls.get(
            self.config.firmware_low_light_auto_control,
            self.config.firmware_low_light_manual_exposure_value,
        ))
        self._backlight_control_value = int(profile.uvc_controls.get(
            self.config.firmware_low_light_backlight_control,
            self.config.firmware_low_light_normal_backlight_value,
        ))
        self._firmware_low_light_active = self._initial_firmware_low_light_state(profile)
        self._firmware_exposure: int | None = None
        self._last_firmware_probe_at = float("-inf")
        self._last_firmware_low_light_transition_at = float("-inf")
        self._firmware_low_light_candidate_since: float | None = None
        self._last_manual_exposure_write_at = float("-inf")
        self._prev_measured_luma: float | None = None
        self._prev_luma_source: str = "idle"
        self._telemetry = ExposureTelemetry(
            enabled=self._enabled,
            exposure=self._exposure,
            min_exposure=self._min_exposure,
            max_exposure=self._max_exposure,
            firmware_low_light_active=self._firmware_low_light_active,
            response_power=round(self.config.exposure_response_power, 4),
        )
        self._commands: queue.Queue[tuple[tuple[str, int], ...] | None] = queue.Queue(maxsize=1)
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
        self._last_observation_time = current_time
        source, regions = _metering_regions(frame.shape, snapshots, self.config)
        if regions:
            # Refresh subject presence on every AI observation even when the
            # slower UVC metering cadence suppresses this particular update.
            self._last_subject_at = current_time
        if (
            self.config.post_write_settle_seconds > 0.0
            and current_time - self._last_manual_exposure_write_at
            < self.config.post_write_settle_seconds
        ):
            with self._lock:
                self._telemetry.source = "settling"
            return self.telemetry()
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
        samples = [
            _region_sample(
                frame,
                region,
                meter_percentile,
                gaussian_weighted=(source in {"face", "person"}),
                gaussian_sigma=0.45,
            )
            for region in regions
        ]
        samples = [sample for sample in samples if sample is not None]
        if not samples:
            return self.telemetry()

        lumas = [sample[0] for sample in samples]
        weights = [sample[1] for sample in samples]
        measured_luma = _weighted_quantile(lumas, weights, self.config.multi_subject_quantile)
        # EMA smoothing across consecutive observations of the same source type.
        # Reset when the source type changes (e.g. face -> scene) to avoid stale
        # readings from a different region biasing the next estimate.
        if self._prev_luma_source == source and self._prev_measured_luma is not None:
            measured_luma = 0.65 * measured_luma + 0.35 * self._prev_measured_luma
        self._prev_measured_luma = measured_luma
        self._prev_luma_source = source
        clipped_fraction = sum(sample[2] * sample[1] for sample in samples) / max(1.0, sum(weights))
        target_luma = {
            "face": self.config.face_target_luma,
            "person": self.config.person_target_luma,
            "scene": self.config.scene_target_luma,
        }[source]
        if source == "scene":
            scene_luma = measured_luma
            scene_clipped_fraction = clipped_fraction
        else:
            scene_sample = _region_sample(
                frame,
                _scene_region(frame.shape),
                self.config.scene_meter_percentile,
            )
            scene_luma = measured_luma if scene_sample is None else scene_sample[0]
            scene_clipped_fraction = 0.0 if scene_sample is None else scene_sample[2]

        subject_transition = source in {"face", "person"} and self._last_source in {"scene", "idle", "subject_hold"}
        requested = self._exposure if self._firmware_low_light_active else self._next_exposure(
            measured_luma,
            target_luma,
            clipped_fraction,
            scene_clipped_fraction,
            source,
            subject_transition=subject_transition,
        )
        commands, requested = self._control_commands(
            requested,
            source=source,
            measured_luma=measured_luma,
            target_luma=target_luma,
            scene_luma=scene_luma,
            now=current_time,
        )

        with self._lock:
            self._telemetry.source = source
            self._telemetry.measured_luma = round(measured_luma, 2)
            self._telemetry.target_luma = target_luma
            self._telemetry.roi_count = len(samples)
            self._telemetry.clipped_fraction = round(clipped_fraction, 4)
            self._telemetry.scene_luma = round(scene_luma, 2)
            self._telemetry.scene_clipped_fraction = round(scene_clipped_fraction, 4)
            self._telemetry.requested_exposure = requested
        if commands:
            self._queue_latest(commands)
        return self.telemetry()

    def telemetry(self) -> dict[str, bool | float | int | str | None]:
        with self._lock:
            return self._telemetry.payload()

    def set_enabled(self, enabled: bool) -> None:
        reset_commands: tuple[tuple[str, int], ...] = ()
        with self._lock:
            self._enabled = bool(enabled)
            self._telemetry.enabled = self._enabled
            self._telemetry.source = "idle" if self._enabled else "disabled"
            if not self._enabled and self._firmware_low_light_active:
                reset_commands = self._leave_firmware_low_light_commands()
            if not self._enabled:
                self._firmware_low_light_candidate_since = None
        if reset_commands:
            self._queue_latest(reset_commands)

    def set_current_exposure(self, exposure: int) -> None:
        value = _clamp_int(exposure, self._min_exposure, self._max_exposure)
        self._exposure = value
        with self._lock:
            self._telemetry.exposure = value
            self._telemetry.requested_exposure = value
        if (
            self._enabled
            and not self._firmware_low_light_active
            and int(round(float(exposure))) != value
        ):
            self._queue_latest(((self.config.control_name, value),))

    def set_current_control(self, name: str, value: int | float | bool) -> None:
        normalized_name = str(name)
        if normalized_name == self.config.control_name:
            self.set_current_exposure(int(round(float(value))))
            return
        if normalized_name == self._shutter_control_name:
            self._shutter_exposure = int(round(float(value)))
            self._last_manual_exposure_write_at = self._clock()
            return
        if normalized_name == self.config.firmware_low_light_auto_control:
            self._auto_exposure_control_value = int(round(float(value)))
        elif normalized_name == self.config.firmware_low_light_backlight_control:
            self._backlight_control_value = int(round(float(value)))
        else:
            return
        active = (
            self.config.firmware_low_light_available
            and self._auto_exposure_control_value
            == self.config.firmware_low_light_auto_exposure_value
            and self._backlight_control_value
            == self.config.firmware_low_light_enabled_backlight_value
        )
        self._firmware_low_light_active = active
        self._firmware_low_light_candidate_since = None
        self._firmware_exposure = None
        self._last_firmware_low_light_transition_at = self._clock()
        with self._lock:
            self._telemetry.firmware_low_light_active = active
            self._telemetry.firmware_exposure = None

    def close(self) -> None:
        self._stop.set()
        self._queue_latest(None)
        self._writer.join(timeout=1.0)

    def _initial_firmware_low_light_state(self, profile: CameraProfile) -> bool:
        if not self.config.firmware_low_light_available:
            return False
        auto_value = profile.uvc_controls.get(self.config.firmware_low_light_auto_control)
        backlight_value = profile.uvc_controls.get(
            self.config.firmware_low_light_backlight_control
        )
        return (
            auto_value == self.config.firmware_low_light_auto_exposure_value
            and backlight_value == self.config.firmware_low_light_enabled_backlight_value
        )

    def _control_commands(
        self,
        requested_exposure: int,
        *,
        source: str,
        measured_luma: float,
        target_luma: float,
        scene_luma: float,
        now: float,
    ) -> tuple[tuple[tuple[str, int], ...], int]:
        overexposed = measured_luma > (target_luma + self.config.deadband_luma)
        underexposed = measured_luma < (target_luma - self.config.deadband_luma)
        dual_control = self._shutter_control_name is not None and self.config.control_name != self._shutter_control_name
        shutter_needs_scale_down = (
            dual_control
            and self._exposure <= self._min_exposure
            and self._shutter_exposure > self._min_shutter_exposure
            and overexposed
        )
        shutter_needs_scale_up = dual_control and underexposed and (
            self._shutter_exposure < self._target_shutter_exposure
            or (self._exposure >= self._max_exposure and self._shutter_exposure < self._max_shutter_exposure)
        )

        if shutter_needs_scale_down or shutter_needs_scale_up:
            target_ratio = (target_luma / max(8.0, measured_luma)) ** self.config.exposure_response_power
            target_ratio = min(self.config.max_step_ratio, max(self.config.min_step_ratio, target_ratio))
            target_shutter = _clamp_int(
                round(self._shutter_exposure * target_ratio),
                self._min_shutter_exposure,
                self._max_shutter_exposure,
            )
            if target_shutter != self._shutter_exposure:
                self._shutter_exposure = target_shutter
                return (
                    (self._shutter_control_name, target_shutter),
                    (self.config.control_name, self._min_exposure),
                ), self._min_exposure

        if not self.config.firmware_low_light_available:
            commands = () if requested_exposure == self._exposure else (
                (self.config.control_name, requested_exposure),
            )
            return commands, requested_exposure

        dwell_elapsed = (
            now - self._last_firmware_low_light_transition_at
            >= self.config.firmware_low_light_min_dwell_seconds
        )
        if self._firmware_low_light_active:
            firmware_has_headroom = (
                self._firmware_exposure is not None
                and self._firmware_exposure <= self.config.firmware_low_light_exit_exposure
            )
            subject_underexposed = (
                source in {"face", "person"}
                and measured_luma < target_luma - self.config.deadband_luma
            )
            recovered_without_subject = (
                source == "scene"
                and scene_luma >= self.config.firmware_low_light_disable_scene_luma
            )
            recovered_with_subject = firmware_has_headroom and not subject_underexposed
            if dwell_elapsed and (recovered_with_subject or recovered_without_subject):
                return self._leave_firmware_low_light_commands(), self._max_exposure
            return (), self._exposure

        dark_scene = scene_luma <= self.config.firmware_low_light_enable_scene_luma
        low_light_candidate = (
            self._exposure >= self._max_exposure
            and requested_exposure >= self._max_exposure
            and dark_scene
        )
        if not low_light_candidate:
            self._firmware_low_light_candidate_since = None
        elif self._firmware_low_light_candidate_since is None:
            self._firmware_low_light_candidate_since = now
        entry_hold_elapsed = (
            self._firmware_low_light_candidate_since is not None
            and now - self._firmware_low_light_candidate_since
            >= self.config.firmware_low_light_entry_hold_seconds
        )
        if dwell_elapsed and low_light_candidate and entry_hold_elapsed:
            self._firmware_low_light_candidate_since = None
            return self._enter_firmware_low_light_commands(), self._exposure
        commands = () if requested_exposure == self._exposure else (
            (self.config.control_name, requested_exposure),
        )
        return commands, requested_exposure

    def _enter_firmware_low_light_commands(self) -> tuple[tuple[str, int], ...]:
        return (
            (
                self.config.firmware_low_light_backlight_control,
                self.config.firmware_low_light_enabled_backlight_value,
            ),
            (
                self.config.firmware_low_light_auto_control,
                self.config.firmware_low_light_auto_exposure_value,
            ),
        )

    def _leave_firmware_low_light_commands(self) -> tuple[tuple[str, int], ...]:
        return (
            (
                self.config.firmware_low_light_auto_control,
                self.config.firmware_low_light_manual_exposure_value,
            ),
            (self.config.control_name, self._max_exposure),
            (
                self.config.firmware_low_light_backlight_control,
                self.config.firmware_low_light_normal_backlight_value,
            ),
        )

    def _next_exposure(
        self,
        measured: float,
        target: float,
        clipped_fraction: float,
        scene_clipped_fraction: float,
        source: str,
        *,
        subject_transition: bool = False,
    ) -> int:
        error = target - measured
        if abs(error) <= self.config.deadband_luma:
            return self._exposure
        response_power = max(0.25, min(4.0, self.config.exposure_response_power))
        ratio = (target / max(8.0, measured)) ** response_power
        ratio = min(self.config.max_step_ratio, max(self.config.min_step_ratio, ratio))
        if source in {"face", "person"}:
            if clipped_fraction >= 0.15:
                ratio = min(ratio, self.config.clipped_step_ratio)
            elif clipped_fraction >= 0.08 and error > 0:
                ratio = min(1.0, ratio)

        if source in {"face", "person"} and error > 0:
            hard_limit = 0.85 if source == "face" else self.config.subject_scene_clip_hard_limit
            soft_limit = 0.60 if source == "face" else self.config.subject_scene_clip_soft_limit
            if scene_clipped_fraction >= hard_limit:
                logger.info(
                    "Adaptive brightness: clipping brake HALTED increase for %s (luma: %.1f, target: %.1f). "
                    "Scene is %.1f%% clipped >= hard limit (%.1f%%).",
                    source, measured, target,
                    scene_clipped_fraction * 100.0,
                    hard_limit * 100.0
                )
                return self._exposure
            elif scene_clipped_fraction >= soft_limit:
                old_ratio = ratio
                ratio = min(ratio, self.config.subject_scene_clip_step_ratio)
                logger.info(
                    "Adaptive brightness: clipping brake limited increase ratio to %.2f (was %.2f) for %s. "
                    "Scene is %.1f%% clipped >= soft limit (%.1f%%).",
                    ratio, old_ratio, source,
                    scene_clipped_fraction * 100.0,
                    soft_limit * 100.0
                )
        if clipped_fraction >= self.config.clipped_fraction_limit and (source == "scene" or error <= 0):
            ratio = min(ratio, self.config.clipped_step_ratio)

        # Gain ranges commonly include zero. Use a one-unit multiplicative
        # seed so a dark frame can recover after the controller reaches zero.
        raw_target = max(1.0, float(self._exposure)) * ratio
        # On the first face/person observation after a scene/idle period, skip
        # the EMA filter and jump straight to the computed target so the face
        # brightens instantly rather than ramping over several seconds.
        effective_filter_speed = 1.0 if subject_transition else self.config.filter_speed
        filtered = self._exposure + effective_filter_speed * (raw_target - self._exposure)
        requested = _clamp_int(round(filtered), self._min_exposure, self._max_exposure)
        minimum_change = max(1, round(self._exposure * self.config.min_change_ratio))
        if abs(requested - self._exposure) < minimum_change:
            requested = self._exposure + (minimum_change if error > 0 else -minimum_change)
            requested = _clamp_int(requested, self._min_exposure, self._max_exposure)
        return requested

    def _queue_latest(self, value: tuple[tuple[str, int], ...] | None) -> None:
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
                commands = self._commands.get(timeout=0.25)
            except queue.Empty:
                self._maybe_probe_firmware_exposure()
                continue
            if commands is None:
                return
            for name, value in commands:
                try:
                    self._setter(self.camera_index, name, value)
                    self._record_successful_control(name, value)
                except Exception as exc:  # pragma: no cover - hardware error surface
                    with self._lock:
                        self._telemetry.error = f"{type(exc).__name__}: {exc}"
                    break
            self._maybe_probe_firmware_exposure()

    def _record_successful_control(self, name: str, value: int) -> None:
        write_time = getattr(self, "_last_observation_time", None)
        if write_time is None:
            write_time = self._clock()
        if name in {self.config.control_name, self._shutter_control_name}:
            if name == self.config.control_name:
                self._exposure = value
            elif name == self._shutter_control_name:
                self._shutter_exposure = value
            self._last_manual_exposure_write_at = write_time
        if name == self.config.firmware_low_light_backlight_control:
            self._backlight_control_value = value
        transitioned = False
        if name == self.config.firmware_low_light_auto_control:
            self._auto_exposure_control_value = value
            if value == self.config.firmware_low_light_auto_exposure_value:
                transitioned = not self._firmware_low_light_active
                self._firmware_low_light_active = True
                self._firmware_exposure = None
                self._last_firmware_probe_at = float("-inf")
            elif value == self.config.firmware_low_light_manual_exposure_value:
                transitioned = self._firmware_low_light_active
                self._firmware_low_light_active = False
                self._firmware_exposure = None
        if transitioned:
            self._firmware_low_light_candidate_since = None
            self._last_firmware_low_light_transition_at = self._clock()
        with self._lock:
            if name == self.config.control_name:
                self._telemetry.exposure = value
            self._telemetry.firmware_low_light_active = self._firmware_low_light_active
            self._telemetry.firmware_exposure = self._firmware_exposure
            if transitioned:
                self._telemetry.firmware_low_light_transitions += 1
            self._telemetry.updates += 1
            self._telemetry.error = None

    def _maybe_probe_firmware_exposure(self) -> None:
        if not self._firmware_low_light_active:
            return
        now = self._clock()
        if (
            now - self._last_firmware_probe_at
            < self.config.firmware_low_light_probe_interval_seconds
        ):
            return
        self._last_firmware_probe_at = now
        try:
            value = int(round(float(self._getter(self.camera_index, self.config.control_name))))
            self._firmware_exposure = value
            with self._lock:
                self._telemetry.firmware_exposure = value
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
    exposure_bounds = _get_uvc_control_bounds(camera_index, profile.adaptive_exposure.control_name)
    return AdaptiveExposureController(camera_index, profile, exposure_bounds=exposure_bounds)


def _get_uvc_control_bounds(camera_index: int, name: str) -> tuple[int, int] | None:
    try:
        from .camera_controls import camera_control_bounds

        return camera_control_bounds(camera_index, name)
    except Exception:
        return None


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
                faces.append(_inset_bbox(face, config.face_meter_inset_ratio))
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
    *,
    gaussian_weighted: bool = False,
    gaussian_sigma: float = 0.45,
) -> tuple[float, float, float] | None:
    """Sample luma from a bounding-box region.

    When *gaussian_weighted* is True (used for face ROIs) a 2-D Gaussian
    weight mask centred on the crop is applied before the weighted percentile
    so that hair, ears, and background pixels near the bbox boundary
    contribute far less than the central face skin pixels.
    The weight grid is cached by sample shape so continuous metering does not
    rebuild the same mesh on every camera observation.
    """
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

    if gaussian_weighted and luma.size >= 4:
        weights = _gaussian_sample_weights(luma.shape[0], luma.shape[1], gaussian_sigma)
        luma_flat = luma.ravel()
        q = max(0.0, min(1.0, percentile / 100.0))
        # Weighted quantile via sorted cumulative weights
        order = np.argsort(luma_flat)
        luma_s = luma_flat[order]
        w_s = weights[order]
        cum = np.cumsum(w_s)
        threshold = q * cum[-1]
        idx = int(np.searchsorted(cum, threshold))
        idx = min(idx, len(luma_s) - 1)
        measured = float(luma_s[idx])
    else:
        measured = float(np.percentile(luma, max(0.0, min(100.0, percentile))))

    clipped = float(np.mean(luma >= 250.0))
    area_weight = max(1.0, float(np.sqrt((x2 - x1) * (y2 - y1))))
    return measured, area_weight, clipped


@lru_cache(maxsize=32)
def _gaussian_sample_weights(height: int, width: int, sigma: float) -> np.ndarray:
    gy = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    gx = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    xx, yy = np.meshgrid(gx, gy)
    weights = np.exp(-0.5 * (xx**2 + yy**2) / (float(sigma) ** 2)).ravel()
    weights.setflags(write=False)
    return weights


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


def _inset_bbox(
    bbox: tuple[int, int, int, int], ratio: float
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    safe_ratio = max(0.0, min(0.35, float(ratio)))
    inset_x = round((x2 - x1) * safe_ratio)
    inset_y = round((y2 - y1) * safe_ratio)
    return (x1 + inset_x, y1 + inset_y, x2 - inset_x, y2 - inset_y)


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


def _get_uvc_control(camera_index: int, name: str) -> int | float:
    from .camera_controls import read_camera_control

    return read_camera_control(camera_index, name)
