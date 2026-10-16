from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
import queue
import threading
import time
from typing import Callable, Protocol, Sequence

import numpy as np

from pipeline.cameras.yuyv import is_yuyv_frame, sample_region_bgr
from pipeline.runtime.config import AdaptiveExposureConfig, CameraProfile


_LUMA_BLUE = np.float32(0.114)
_LUMA_GREEN = np.float32(0.587)
_LUMA_RED = np.float32(0.299)


class ExposureTrack(Protocol):
    bbox: tuple[int, int, int, int]
    face_bbox: tuple[int, int, int, int] | None
    metering_face_bbox: tuple[int, int, int, int] | None
    pose_keypoints: Sequence[Sequence[float]] | None
    face_age_frames: int | None

logger = logging.getLogger(__name__)

@dataclass(slots=True)
class ExposureTelemetry:
    enabled: bool = True
    metering_mode: str = "subject_priority"
    control_name: str | None = None
    shutter_control_name: str | None = None
    source: str = "idle"
    raw_measured_luma: float | None = None
    measured_luma: float | None = None
    target_luma: float | None = None
    measurement_samples: int = 0
    decision: str = "hold"
    exposure: int | None = None
    requested_exposure: int | None = None
    shutter_exposure: int | None = None
    max_shutter_exposure: int | None = None
    highlight_luma: float | None = None
    write_in_flight: bool = False
    stale_frames: int = 0
    control_direction: str = "hold"
    min_exposure: int | None = None
    max_exposure: int | None = None
    roi_count: int = 0
    clipped_fraction: float = 0.0
    scene_luma: float | None = None
    scene_clipped_fraction: float = 0.0
    firmware_low_light_active: bool = False
    firmware_exposure: int | None = None
    firmware_shutter_exposure: int | None = None
    firmware_low_light_transitions: int = 0
    response_power: float = 1.0
    updates: int = 0
    error: str | None = None

    def payload(self) -> dict[str, bool | float | int | str | None]:
        return {f"adaptive_exposure_{key}": value for key, value in asdict(self).items()}


@dataclass(frozen=True, slots=True)
class _MeteringRegion:
    bbox: tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class _RegionSample:
    measured_luma: float
    clipped_fraction: float
    highlight_luma: float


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
        role = str(profile.role).strip().lower()
        self._inside_policy = role == "inside_cam"
        self._outside_policy = role == "outside_cam"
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
        # Optional middle bound: shutter may climb this far before gain is
        # spent. Unset means the target itself is the gain-first boundary.
        self._extended_shutter_exposure = min(
            self._max_shutter_exposure,
            self.config.extended_shutter_exposure
            if self.config.extended_shutter_exposure is not None
            else self._target_shutter_exposure,
        )
        configured_shutter = profile.uvc_controls.get(self._shutter_control_name)
        self._shutter_exposure = int(round(float(configured_shutter if configured_shutter is not None else self._target_shutter_exposure)))
        self._shutter_exposure = _clamp_int(self._shutter_exposure, self._min_shutter_exposure, self._max_shutter_exposure)
        # UVC controls persist on the device across engine restarts while the
        # configured startup values do not. The engine calls sync_from_device()
        # once capture can answer control reads so this shadow model starts
        # matching the hardware.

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
        self._last_write_completed_at = float("-inf")
        self._write_in_flight = False
        self._stale_frames = 0
        self._last_control_direction = 0
        self._last_direction_change_at = float("-inf")
        self._last_shutter_direction = 0
        self._last_shutter_direction_change_at = float("-inf")
        # Indoor settle bypass is only allowed to reverse a completed brighten
        # when a newly available close face shows that the brighter setting is
        # unsafe. Darkening writes still get the full settle window.
        self._last_inside_command_direction = 0
        self._prev_measured_luma: float | None = None
        self._prev_luma_source: str = "idle"
        self._telemetry = ExposureTelemetry(
            enabled=self._enabled,
            metering_mode=self.config.metering_mode,
            control_name=self.config.control_name,
            shutter_control_name=self._shutter_control_name,
            exposure=self._exposure,
            requested_exposure=self._exposure,
            shutter_exposure=self._shutter_exposure,
            max_shutter_exposure=self._max_shutter_exposure,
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
        self._has_subject_metering = False
        self._writer = threading.Thread(
            target=self._writer_loop,
            name=f"adaptive-exposure-{self.camera_index}",
            daemon=True,
        )
        self._writer.start()

    def observe(
        self,
        frame: np.ndarray,
        snapshots: Sequence[ExposureTrack],
        *,
        now: float | None = None,
        captured_at: float | None = None,
    ) -> dict[str, bool | float | int | str | None]:
        """Meter a frame captured on the controller's monotonic clock.

        Capture timestamps let the controller reject AI-delayed frames that
        predate the most recently completed UVC write. Timestamp ordering is
        authoritative.
        """
        self.update(
            frame,
            snapshots,
            now=now,
            captured_at=captured_at,
        )
        return self.telemetry()

    def update(
        self,
        frame: np.ndarray,
        snapshots: Sequence[ExposureTrack],
        *,
        now: float | None = None,
        captured_at: float | None = None,
    ) -> None:
        """Apply the same metering/control logic without serializing telemetry.

        The live engine uses this hot-path form and snapshots telemetry later
        from its background status publisher. Public ``observe()`` retains the
        existing return contract for tests, tools, and non-engine callers.
        """
        with self._meter_lock:
            self._observe_locked(
                frame,
                snapshots,
                now=now,
                captured_at=captured_at,
            )

    def _observe_locked(
        self,
        frame: np.ndarray,
        snapshots: Sequence[ExposureTrack],
        *,
        now: float | None = None,
        captured_at: float | None = None,
    ) -> None:
        if not self._enabled:
            return
        current_time = self._clock() if now is None else float(now)
        capture_time = current_time if captured_at is None else float(captured_at)
        with self._lock:
            write_in_flight = self._write_in_flight
            last_write_completed_at = self._last_write_completed_at

        if write_in_flight:
            with self._lock:
                self._telemetry.source = "write_pending"
                self._telemetry.write_in_flight = True
            return

        if captured_at is not None and capture_time <= last_write_completed_at:
            self._stale_frames += 1
            with self._lock:
                self._telemetry.source = "stale_frame"
                self._telemetry.stale_frames = self._stale_frames
            return

        # Camera B looks into a much brighter exterior. A tracked person can
        # become a backlit silhouette with bright edge flare; using any frame
        # containing that person to steer exposure makes the controller chase
        # the subject/sun interaction instead of the slowly changing ambient
        # light. Freeze manual metering while any person is tracked, then keep
        # a short grace period after the last sighting so one dropped tracker
        # frame cannot reopen the loop. Day/night adaptation resumes from a
        # clear background frame. Firmware low-light, once active, remains the
        # camera's own night behavior and is intentionally not toggled here.
        if self._outside_policy and self.config.metering_mode == "scene":
            if snapshots:
                self._last_subject_at = current_time
            if current_time - self._last_subject_at < self.config.subject_hold_seconds:
                self._last_source = "subject_hold"
                self._prev_luma_source = "subject_hold"
                with self._lock:
                    self._telemetry.source = "subject_hold"
                    self._telemetry.decision = "outside_subject_hold"
                    self._telemetry.control_direction = "hold"
                return

        previous_source = self._last_source
        if self.config.metering_mode == "scene":
            source, regions = "scene", []
        elif self._inside_policy:
            source, regions = _inside_metering_regions(
                frame.shape,
                snapshots,
                self.config,
            )
        else:
            source, regions = _metering_regions(
                frame.shape,
                snapshots,
                self.config,
            )
        if regions:
            # Refresh subject presence on every AI observation even when the
            # slower UVC metering cadence suppresses this particular update.
            self._last_subject_at = current_time
        settle_time = capture_time if captured_at is not None else current_time
        settling = (
            self.config.post_write_settle_seconds > 0.0
            and settle_time - last_write_completed_at
            < self.config.post_write_settle_seconds
        )
        urgent_close_face_reversal = (
            self._inside_policy
            and self._last_inside_command_direction > 0
            and source == "face"
            and self._inside_face_is_close(frame.shape, regions)
        )
        if settling and not urgent_close_face_reversal:
            with self._lock:
                self._telemetry.source = "settling"
            return
        subject_priority = bool(regions) and previous_source in {
            "idle",
            "scene",
            "subject_hold",
        }
        if (
            not subject_priority
            and current_time - self._last_metered_at < self.config.update_interval_seconds
        ):
            return
        self._last_metered_at = current_time

        if not regions:
            if self._inside_policy:
                source = "scene"
            else:
                hold_subject = (
                    self.config.metering_mode == "subject_hold"
                    and self._has_subject_metering
                )
                if hold_subject or (
                    current_time - self._last_subject_at < self.config.subject_hold_seconds
                ):
                    self._last_source = "subject_hold"
                    self._prev_luma_source = "subject_hold"
                    with self._lock:
                        self._telemetry.source = "subject_hold"
                    return
                source = "scene"

        subject_transition = (
            source in {"face", "pose", "person"}
            and previous_source in {"scene", "idle", "subject_hold"}
        )
        self._last_source = source

        # The indoor ladder changes where we meter as evidence improves, but
        # pose/face/person all share one normal subject target so source
        # promotion does not also change the requested brightness.
        meter_percentile = (
            self.config.scene_meter_percentile
            if source == "scene"
            else self.config.face_meter_percentile
            if source == "face"
            else self.config.person_meter_percentile
        )
        region_samples: list[tuple[_MeteringRegion, _RegionSample]] = []
        room_sample: _RegionSample | None = None
        # Indoor face pixels are only an upper safety bound for a close face.
        # Meter the room first. If no face is geometrically close, or every
        # sampled face channel is already below the highlight headroom bound,
        # the weighted face percentiles provably cannot affect the decision.
        # The latter check is only an upper bound: any ambiguous/bright face
        # falls through to the exact weighted-percentile path below.
        if self._inside_policy and source == "face":
            room_sample = _inside_room_sample_stats(frame, self.config, snapshots)
            if room_sample is not None:
                close_face = self._inside_face_is_close(frame.shape, regions)
                safe_highlight_upper = None
                if not close_face:
                    safe_highlight_upper = float(room_sample.highlight_luma)
                elif not (settling and urgent_close_face_reversal):
                    safe_highlight_upper = _regions_luma_upper_bound_below(
                        frame,
                        regions,
                        float(self.config.close_face_highlight_target_luma)
                        - float(self.config.deadband_luma),
                    )
                if safe_highlight_upper is not None:
                    self._has_subject_metering = True
                    self._update_inside_control(
                        frame=frame,
                        snapshots=snapshots,
                        scene_room_sample=room_sample,
                        close_face_reversal_only=False,
                        source=source,
                        regions=regions,
                        samples=(),
                        raw_measured_luma=float(room_sample.measured_luma),
                        clipped_fraction=0.0,
                        highlight_luma=safe_highlight_upper,
                        roi_count=len(regions),
                    )
                    return
        if source == "scene":
            if self._inside_policy:
                room_sample = _inside_room_sample_stats(frame, self.config, snapshots)
                scene_sample = room_sample
            else:
                scene_sample = _scene_sample_stats(
                    frame,
                    meter_percentile,
                    snapshots=snapshots if self.config.metering_mode == "scene" else (),
                )
            samples = [] if scene_sample is None else [scene_sample]
        else:
            region_samples = _region_samples_stats(
                frame,
                regions,
                meter_percentile,
                gaussian_weighted=source == "face",
                gaussian_sigma=0.45,
            )
            samples = [sample for _region, sample in region_samples]
        if not samples:
            if self._inside_policy and source == "scene":
                with self._lock:
                    self._telemetry.source = "scene"
                    self._telemetry.raw_measured_luma = None
                    self._telemetry.measured_luma = None
                    self._telemetry.target_luma = float(self.config.scene_target_luma)
                    self._telemetry.measurement_samples = 0
                    self._telemetry.decision = "room_occluded_hold"
                    self._telemetry.roi_count = 0
                    self._telemetry.scene_luma = None
                    self._telemetry.control_direction = "hold"
            return
        if source in {"face", "pose", "person"}:
            self._has_subject_metering = True

        lumas = [sample.measured_luma for sample in samples]
        # Indoors we care about the darker useful subject when several people
        # are visible. A fixed quantile over all ROIs is stable across tracker
        # IDs because no individual track owns the exposure loop.
        raw_measured_luma = _linear_quantile(lumas, self.config.multi_subject_quantile)
        clipped_fraction = float(np.mean([sample.clipped_fraction for sample in samples]))
        highlight_luma = _linear_quantile(
            [sample.highlight_luma for sample in samples],
            0.75,
        )
        if self._inside_policy:
            self._update_inside_control(
                frame=frame,
                snapshots=snapshots,
                scene_room_sample=room_sample,
                close_face_reversal_only=(settling and urgent_close_face_reversal),
                source=source,
                regions=regions,
                samples=samples,
                raw_measured_luma=raw_measured_luma,
                clipped_fraction=clipped_fraction,
                highlight_luma=highlight_luma,
                roi_count=len(samples),
            )
            return

        face_safety_luma: float | None = None
        if source in {"face", "pose", "person"}:
            face_samples = _face_safety_samples(frame, snapshots, self.config)
            if face_samples:
                face_safety_luma = _linear_quantile(
                    [sample.measured_luma for sample in face_samples],
                    self.config.multi_subject_quantile,
                )
                clipped_fraction = float(
                    np.mean([sample.clipped_fraction for sample in face_samples])
                )
                highlight_luma = _linear_quantile(
                    [sample.highlight_luma for sample in face_samples],
                    0.75,
                )
            else:
                # Bright windows, shirts, and lights inside the broader
                # subject ROI are not face-overexposure evidence.
                clipped_fraction = 0.0
        target_luma = {
            "face": self.config.face_target_luma,
            "pose": self.config.person_target_luma,
            "person": self.config.person_target_luma,
            "scene": self.config.scene_target_luma,
        }[source]

        subject_clipped = (
            source in {"face", "pose", "person"}
            and face_safety_luma is not None
            and raw_measured_luma
            >= target_luma - self.config.deadband_luma
            and _face_clipping_requires_darken(
                face_safety_luma,
                self.config.face_target_luma,
                clipped_fraction,
                self.config.subject_clip_hard_fraction,
                self.config.deadband_luma,
            )
        )
        urgent_darken = subject_clipped
        measured_luma = raw_measured_luma
        # Person/pose/face are one continuous subject signal. Promotion changes
        # the ROI quality, not the temporal filter identity.
        smoothing_source = "subject" if source in {"face", "pose", "person"} else source
        if (
            not subject_transition
            and not urgent_darken
            and self._prev_luma_source == smoothing_source
            and self._prev_measured_luma is not None
        ):
            current_weight = 0.45 if source in {"face", "pose", "person"} else 0.65
            measured_luma = (
                current_weight * raw_measured_luma
                + (1.0 - current_weight) * self._prev_measured_luma
            )
        self._prev_measured_luma = measured_luma
        self._prev_luma_source = smoothing_source
        if source == "scene":
            # Firmware low-light thresholds use the current ambient frame;
            # smoothing remains limited to ordinary gain correction.
            scene_luma = raw_measured_luma
            scene_clipped_fraction = clipped_fraction
        else:
            scene_sample = _region_sample_stats(
                frame,
                _scene_region(frame.shape),
                self.config.scene_meter_percentile,
            )
            scene_luma = measured_luma if scene_sample is None else scene_sample.measured_luma
            scene_clipped_fraction = 0.0 if scene_sample is None else scene_sample.clipped_fraction

        requested = self._exposure if self._firmware_low_light_active else self._next_exposure(
            measured_luma,
            target_luma,
            clipped_fraction,
            scene_clipped_fraction,
            source,
            subject_transition=subject_transition,
            highlight_luma=highlight_luma,
            subject_clipped=subject_clipped,
            now=current_time,
        )
        commands, requested = self._control_commands(
            requested,
            source=source,
            measured_luma=measured_luma,
            target_luma=target_luma,
            scene_luma=scene_luma,
            scene_clipped_fraction=scene_clipped_fraction,
            subject_clipped=subject_clipped,
            highlight_luma=highlight_luma,
            now=current_time,
        )

        with self._lock:
            self._telemetry.source = source
            self._telemetry.measured_luma = round(measured_luma, 2)
            self._telemetry.target_luma = target_luma
            self._telemetry.roi_count = len(samples)
            self._telemetry.clipped_fraction = round(clipped_fraction, 4)
            self._telemetry.highlight_luma = round(highlight_luma, 2)
            self._telemetry.scene_luma = round(scene_luma, 2)
            self._telemetry.scene_clipped_fraction = round(scene_clipped_fraction, 4)
            self._telemetry.requested_exposure = requested
            self._telemetry.shutter_exposure = self._shutter_exposure
            self._telemetry.control_direction = self._command_direction(commands, requested)
            self._telemetry.stale_frames = self._stale_frames
        if commands:
            self._queue_latest(commands)

    def _inside_measurement(
        self,
        raw_luma: float,
        target_luma: float,
    ) -> tuple[float, int, str]:
        """Compare the newest settled frame directly with the active target."""
        measured = float(raw_luma)
        error = target_luma - measured
        if error > self.config.deadband_luma:
            return measured, 1, "underexposed"
        if error < -self.config.deadband_luma:
            return measured, -1, "overexposed"
        return measured, 0, "deadband"

    def _inside_control_commands(
        self,
        measured_luma: float,
        target_luma: float,
        direction: int,
        *,
        face_safety: bool = False,
    ) -> tuple[tuple[tuple[str, int], ...], int, str]:
        """One bounded indoor shutter/gain controller.

        The ELP response is monotonic and fast. The difficult part is noisy
        evidence selection, so this controller deliberately does not predict a
        final answer in one jump. It makes one bounded actuator move, clears
        old measurements, then waits for fresh post-write evidence.
        """
        if direction == 0 or self._shutter_control_name is None:
            return (), self._exposure, "hold"

        raw_ratio = target_luma / max(8.0, measured_luma)
        if face_safety and direction < 0:
            # A close-face brake is allowed to react faster than room control.
            # Keep that reaction bounded to 25%.  More importantly, the
            # face-safety branch below moves only one actuator per write.  The
            # old path could zero gain and shorten shutter at the same time,
            # which produced a visible dark step and then made the slower room
            # loop climb all the way back up.
            ratio = max(0.75, min(1.0, raw_ratio))
        else:
            # Normal room control deliberately moves only half the error and
            # remains capped at 12% per decision.
            ratio = 1.0 + 0.5 * (raw_ratio - 1.0)
            ratio = max(0.88, min(1.12, ratio))
        if direction > 0:
            ratio = max(1.0, ratio)
        else:
            ratio = min(1.0, ratio)

        shutter = self._shutter_exposure
        gain = self._exposure
        offset = max(0.0, float(self.config.control_response_offset))

        def shutter_target(upper: int | None = None) -> int:
            scaled = shutter * ratio
            # Keep exact ratio caps exact despite binary float noise. Without
            # the tiny tolerance, 100 * 1.12 can become 112.00000000000001
            # and ceil to 113.
            quantized = (
                math.ceil(scaled - 1e-9)
                if direction > 0
                else math.floor(scaled + 1e-9)
            )
            minimum_change = max(2, round(max(1, shutter) * self.config.min_change_ratio))
            if abs(quantized - shutter) < minimum_change:
                quantized = shutter + (minimum_change if direction > 0 else -minimum_change)
            return _clamp_int(
                quantized,
                self._min_shutter_exposure,
                self._max_shutter_exposure if upper is None else upper,
            )

        def gain_target() -> int:
            effective = max(1.0, gain + offset)
            scaled = (effective * ratio) - offset
            quantized = math.ceil(scaled) if direction > 0 else math.floor(scaled)
            minimum_change = max(1, round(max(1.0, effective) * self.config.min_change_ratio))
            if abs(quantized - gain) < minimum_change:
                quantized = gain + (minimum_change if direction > 0 else -minimum_change)
            return _clamp_int(quantized, self._min_exposure, self._max_exposure)

        if direction > 0:
            if shutter < self._extended_shutter_exposure:
                target = shutter_target(self._extended_shutter_exposure)
                if target != shutter:
                    return ((self._shutter_control_name, target),), gain, "brighten_shutter"
            if gain < self._max_exposure:
                target = gain_target()
                if target != gain:
                    return ((self.config.control_name, target),), target, "brighten_gain"
            if shutter < self._max_shutter_exposure:
                target = shutter_target()
                if target != shutter:
                    return ((self._shutter_control_name, target),), gain, "brighten_emergency_shutter"
        else:
            if face_safety:
                # Follow the same reverse ladder as ordinary darkening, but
                # with the faster close-face ratio.  One fresh measurement
                # must land between actuator changes so a transient hot face
                # cannot compound a gain drop with a shutter drop.
                if shutter > self._extended_shutter_exposure:
                    target = max(self._extended_shutter_exposure, shutter_target())
                    if target != shutter:
                        return ((self._shutter_control_name, target),), gain, "darken_face"
                if gain > self._min_exposure:
                    target = gain_target()
                    if target != gain:
                        return ((self.config.control_name, target),), target, "darken_face"
                if shutter > self._min_shutter_exposure:
                    target = shutter_target()
                    if target != shutter:
                        return ((self._shutter_control_name, target),), gain, "darken_face"
            # Reverse the normal brightening ladder so emergency shutter is
            # removed first, then gain, then normal shutter.
            if shutter > self._extended_shutter_exposure:
                target = shutter_target()
                target = max(self._extended_shutter_exposure, target)
                if target != shutter:
                    return ((self._shutter_control_name, target),), gain, "darken_emergency_shutter"
            if gain > self._min_exposure:
                target = gain_target()
                if target != gain:
                    return ((self.config.control_name, target),), target, "darken_gain"
            if shutter > self._min_shutter_exposure:
                target = shutter_target()
                if target != shutter:
                    return ((self._shutter_control_name, target),), gain, "darken_shutter"
        return (), gain, "endpoint"

    def _update_inside_control(
        self,
        *,
        frame: np.ndarray,
        snapshots: Sequence[ExposureTrack],
        scene_room_sample: _RegionSample | None,
        close_face_reversal_only: bool,
        source: str,
        regions: Sequence[_MeteringRegion],
        samples: Sequence[_RegionSample],
        raw_measured_luma: float,
        clipped_fraction: float,
        highlight_luma: float,
        roi_count: int,
    ) -> None:
        # Scene selection already sampled these exact native-frame pixels.
        # Do not mask and percentile the room a second time in the same update.
        # Face-source calls have already sampled the room before deciding
        # whether the cheap headroom proof can replace exact face metering.
        # Preserve a measured ``None`` (room occluded) instead of scanning the
        # same room grid a second time on the exact-face fallback.
        room_sample = (
            scene_room_sample
            if source == "face" or scene_room_sample is not None
            else _inside_room_sample_stats(frame, self.config, snapshots)
        )
        room_luma = None if room_sample is None else float(room_sample.measured_luma)
        scene_clipped_fraction = 0.0 if room_sample is None else room_sample.clipped_fraction

        # Camera A has one baseline objective: keep the useful room at its
        # calibrated brightness. Tracked people are masked out of that room
        # sample, so clothing or a close body can never make the room appear
        # darker. If too little real room remains, hold instead of guessing.
        control_source = "scene"
        target_luma = float(self.config.scene_target_luma)
        if room_luma is None:
            measured_luma = target_luma
            direction = 0
            decision = "room_occluded_hold"
        else:
            measured_luma, direction, decision = self._inside_measurement(
                room_luma,
                target_luma,
            )

        close_face = source == "face" and self._inside_face_is_close(frame.shape, regions)
        if close_face:
            # A close current recognition face is not a second brightness
            # target. It is only an upper safety bound: keep the room as bright
            # as possible for detector/pose/tracking, and reduce exposure only
            # when the bright end of the face is becoming unusable.
            face_highlight_target = float(self.config.close_face_highlight_target_luma)
            face_highlight = float(highlight_luma)

            darken_candidates: list[tuple[float, str, float, float]] = []
            if face_highlight > face_highlight_target:
                darken_candidates.append((
                    face_highlight_target / max(8.0, face_highlight),
                    "close_face_highlight",
                    face_highlight,
                    face_highlight_target,
                ))

            if darken_candidates:
                # Use whichever face constraint needs the larger reduction.
                _ratio, decision, measured_luma, target_luma = min(
                    darken_candidates,
                    key=lambda candidate: candidate[0],
                )
                control_source = "face"
                direction = -1
            else:
                # Room brightening is allowed only while the close face is
                # clearly below both limits. Near either limit, hold and wait
                # for the next fresh frame rather than stepping into clipping.
                face_has_headroom = (
                    face_highlight
                    < face_highlight_target - self.config.deadband_luma
                )
                if room_luma is None or (direction > 0 and not face_has_headroom):
                    control_source = "face"
                    measured_luma = face_highlight
                    target_luma = face_highlight_target
                    direction = 0
                    decision = "close_face_hold"

            if close_face_reversal_only and not (control_source == "face" and direction < 0):
                # We bypassed settle only to undo an unsafe brighten. Do not
                # stack another room correction on top of an unsettled frame.
                control_source = "face"
                measured_luma = face_highlight
                target_luma = face_highlight_target
                direction = 0
                decision = "close_face_settling_hold"

        commands, requested, actuator_decision = self._inside_control_commands(
            measured_luma,
            target_luma,
            direction,
            face_safety=(control_source == "face" and direction < 0),
        )
        if direction == 0:
            actuator_decision = decision

        telemetry_raw_luma = (
            float(raw_measured_luma)
            if control_source == "face"
            else room_luma
        )
        with self._lock:
            self._telemetry.source = control_source
            self._telemetry.raw_measured_luma = (
                None if telemetry_raw_luma is None else round(telemetry_raw_luma, 2)
            )
            self._telemetry.measured_luma = round(measured_luma, 2)
            self._telemetry.target_luma = target_luma
            self._telemetry.measurement_samples = (
                1 if control_source == "face" or room_sample is not None else 0
            )
            self._telemetry.decision = actuator_decision
            self._telemetry.roi_count = roi_count
            self._telemetry.clipped_fraction = round(
                clipped_fraction if control_source == "face" else 0.0,
                4,
            )
            self._telemetry.highlight_luma = round(
                highlight_luma
                if control_source == "face"
                else (room_sample.highlight_luma if room_sample is not None else highlight_luma),
                2,
            )
            self._telemetry.scene_luma = None if room_luma is None else round(room_luma, 2)
            self._telemetry.scene_clipped_fraction = round(scene_clipped_fraction, 4)
            self._telemetry.requested_exposure = requested
            self._telemetry.shutter_exposure = self._shutter_exposure
            self._telemetry.control_direction = self._command_direction(commands, requested)
            self._telemetry.stale_frames = self._stale_frames

        if commands:
            command_direction = self._command_direction(commands, requested)
            self._last_inside_command_direction = (
                1 if command_direction == "brighter" else -1 if command_direction == "darker" else 0
            )
            logger.info(
                "Inside AE %s source=%s measured=%.1f target=%.1f shutter=%d gain=%d command=%s",
                actuator_decision,
                control_source,
                measured_luma,
                target_luma,
                self._shutter_exposure,
                self._exposure,
                commands,
            )
            self._queue_latest(commands)

    def _inside_face_is_close(
        self,
        frame_shape: tuple[int, ...],
        regions: Sequence[_MeteringRegion],
    ) -> bool:
        # The current face regions are already inset by face_meter_inset_ratio.
        # Convert the configured original-face threshold to the equivalent
        # inset height so the threshold remains intuitive in config.
        frame_height = max(1, int(frame_shape[0]))
        inset_scale = max(0.30, 1.0 - (2.0 * self.config.face_meter_inset_ratio))
        close_threshold = self.config.close_face_height_ratio * inset_scale
        return any(
            (region.bbox[3] - region.bbox[1]) / frame_height >= close_threshold
            for region in regions
        )


    def _command_direction(
        self,
        commands: tuple[tuple[str, int], ...],
        requested_exposure: int,
    ) -> str:
        """Describe the real actuator move, including shutter-only changes."""
        for name, value in commands:
            if name == self._shutter_control_name:
                if value > self._shutter_exposure:
                    return "brighter"
                if value < self._shutter_exposure:
                    return "darker"
            elif name == self.config.control_name:
                if value > self._exposure:
                    return "brighter"
                if value < self._exposure:
                    return "darker"
        if requested_exposure > self._exposure:
            return "brighter"
        if requested_exposure < self._exposure:
            return "darker"
        return "hold"

    def recording_telemetry(self) -> dict[str, bool | float | int | None]:
        """Retain active control values; unknown firmware readbacks stay unknown."""
        with self._lock:
            state = self._telemetry
            return {
                "gain": state.firmware_exposure if state.firmware_low_light_active else state.exposure,
                "shutter": state.firmware_shutter_exposure if state.firmware_low_light_active else state.shutter_exposure,
                "firmware_low_light": state.firmware_low_light_active,
                "metered_luma": state.measured_luma,
                "clipped_fraction": state.scene_clipped_fraction,
            }

    def telemetry(self) -> dict[str, bool | float | int | str | None]:
        with self._lock:
            return self._telemetry.payload()

    def set_enabled(self, enabled: bool) -> None:
        reset_commands: tuple[tuple[str, int], ...] = ()
        with self._lock:
            was_enabled = self._enabled
            self._enabled = bool(enabled)
            self._telemetry.enabled = self._enabled
            self._telemetry.source = "idle" if self._enabled else "disabled"
            if not self._enabled and self._firmware_low_light_active:
                reset_commands = self._leave_firmware_low_light_commands()
            if not self._enabled:
                self._firmware_low_light_candidate_since = None
            elif not was_enabled:
                self._has_subject_metering = False
                self._last_source = "idle"
                self._prev_luma_source = "idle"
                self._prev_measured_luma = None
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
            self._telemetry.firmware_shutter_exposure = None

    def close(self) -> None:
        self._stop.set()
        self._queue_latest(None)
        self._writer.join(timeout=1.0)

    def _read_control_if_possible(self, name: str | None) -> int | None:
        if name is None:
            return None
        try:
            return int(round(float(self._getter(self.camera_index, name))))
        except Exception:
            return None

    def sync_from_device(self) -> None:
        """Adopt control values persisted on the device across restarts.

        The engine calls this once its capture worker can answer control
        reads. Without it, the shadow model would trust configured startup
        values while the hardware is still at whatever the previous run left.
        """
        shutter = self._read_control_if_possible(self._shutter_control_name)
        if shutter is not None:
            self._shutter_exposure = _clamp_int(
                shutter,
                self._min_shutter_exposure,
                self._max_shutter_exposure,
            )
            with self._lock:
                self._telemetry.shutter_exposure = self._shutter_exposure
        gain = self._read_control_if_possible(self.config.control_name)
        if gain is not None:
            self._exposure = _clamp_int(gain, self._min_exposure, self._max_exposure)
            with self._lock:
                self._telemetry.exposure = self._exposure
                self._telemetry.requested_exposure = self._exposure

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
        scene_clipped_fraction: float,
        subject_clipped: bool = False,
        highlight_luma: float | None = None,
        now: float,
    ) -> tuple[tuple[tuple[str, int], ...], int]:
        scene_clip_requires_darken = (
            not self.config.ignore_scene_clipping
            and source in {"face", "person"}
            and self.config.subject_scene_clip_step_ratio < 1.0
            and scene_clipped_fraction >= self.config.subject_scene_clip_soft_limit
        )
        overexposed = (
            subject_clipped
            or scene_clip_requires_darken
            or measured_luma > (target_luma + self.config.deadband_luma)
        )
        underexposed = (
            not subject_clipped
            and not scene_clip_requires_darken
            and measured_luma < (target_luma - self.config.deadband_luma)
        )
        dual_control = self._shutter_control_name is not None and self.config.control_name != self._shutter_control_name

        shutter_needs_scale_down = (
            dual_control
            and self._exposure <= self._min_exposure
            and self._shutter_exposure > self._min_shutter_exposure
            and overexposed
        )
        # Brightening ladder: shutter first up to the extended motion-tolerated
        # bound (shutter adds photons, gain only amplifies noise), then gain,
        # then the emergency range above the extended bound once gain is
        # exhausted.
        shutter_needs_scale_up = dual_control and underexposed and (
            self._shutter_exposure < self._extended_shutter_exposure
            or (self._exposure >= self._max_exposure and self._shutter_exposure < self._max_shutter_exposure)
        )

        if shutter_needs_scale_down or shutter_needs_scale_up:
            if subject_clipped:
                highlight_ratio = (
                    1.0
                    if highlight_luma is None
                    else self.config.subject_highlight_target_luma
                    / max(1.0, highlight_luma)
                )
                target_ratio = min(self.config.clipped_step_ratio, highlight_ratio)
            elif scene_clip_requires_darken:
                target_ratio = self.config.subject_scene_clip_step_ratio
            else:
                target_ratio = (
                    target_luma / max(8.0, measured_luma)
                ) ** self.config.exposure_response_power
            target_ratio = min(self.config.max_step_ratio, max(self.config.min_step_ratio, target_ratio))
            if not subject_clipped and not scene_clip_requires_darken:
                # Shutter is the preferred actuator on the inside camera, but
                # historically it bypassed the damping used by gain. That
                # turned the camera's delayed response into a two-point limit
                # cycle. Apply the same configured response filter to either
                # actuator; only clipping safety corrections remain immediate.
                response_speed = (
                    self.config.darken_filter_speed
                    if target_ratio < 1.0
                    else self.config.filter_speed
                )
                target_ratio = 1.0 + response_speed * (target_ratio - 1.0)
            if (
                shutter_needs_scale_up
                and source in {"face", "person"}
                and self.config.immediate_subject_shutter_restore
            ):
                # Restore the cadence-safe subject shutter immediately after
                # an empty bright scene shortened it; do not make a new face
                # wait through many multiplicative steps.
                target_ratio = max(
                    target_ratio,
                    self._target_shutter_exposure / max(1, self._shutter_exposure),
                )
            scaled_shutter = self._shutter_exposure * target_ratio
            # Shutter is also an integer UVC control. Preserve the requested
            # direction at the last few steps (2 * 0.75 must become 1, not
            # round back to 2) for the same reason as gain quantization.
            quantized_shutter = (
                math.floor(scaled_shutter)
                if shutter_needs_scale_down
                else math.ceil(scaled_shutter)
            )
            # A large underexposure ratio must not jump across the extended
            # motion-tolerated shutter boundary. Reach that boundary first,
            # spend gain, and permit the emergency shutter range only after
            # gain is already exhausted.
            shutter_upper_bound = self._max_shutter_exposure
            if (
                shutter_needs_scale_up
                and self._shutter_exposure < self._extended_shutter_exposure
            ):
                shutter_upper_bound = self._extended_shutter_exposure
            target_shutter = _clamp_int(
                quantized_shutter,
                self._min_shutter_exposure,
                shutter_upper_bound,
            )
            if target_shutter != self._shutter_exposure:
                shutter_direction = 1 if target_shutter > self._shutter_exposure else -1
                reversing_too_soon = (
                    self._last_shutter_direction not in {0, shutter_direction}
                    and now - self._last_shutter_direction_change_at
                    < self.config.direction_hold_seconds
                )
                # A clipped face may always force an immediate darkening
                # correction. In the opposite direction, wait for more than
                # one delayed ELP observation before brightening again; a
                # single stale/misaligned face ROI must not create a visible
                # shutter limit cycle.
                if reversing_too_soon and not (
                    shutter_direction < 0 and subject_clipped
                ):
                    return (), self._exposure
                if shutter_direction != self._last_shutter_direction:
                    self._last_shutter_direction = shutter_direction
                    self._last_shutter_direction_change_at = now
                if shutter_needs_scale_down:
                    return ((self._shutter_control_name, target_shutter),), self._exposure
                # Increasing shutter while also resetting gain to minimum
                # creates a severe dark/bright limit cycle. Keep the applied
                # gain and let the writer confirm only the shutter change.
                return ((self._shutter_control_name, target_shutter),), self._exposure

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
                restored_exposure = (
                    self._min_exposure
                    if self._outside_policy and self.config.metering_mode == "scene"
                    else self._max_exposure
                )
                return self._leave_firmware_low_light_commands(), restored_exposure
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
        # Firmware auto is allowed to lengthen the shutter while it is in
        # low-light mode.  Always restore the production-safe manual shutter
        # before handing control back to this controller; otherwise the next
        # manual frame can retain a value such as 292 even though the
        # controller's shadow state still says the manual motion-safe target.
        commands: list[tuple[str, int]] = [
            (
                self.config.firmware_low_light_auto_control,
                self.config.firmware_low_light_manual_exposure_value,
            )
        ]
        if (
            self._shutter_control_name is not None
            and self._shutter_control_name != self.config.control_name
        ):
            commands.append(
                (self._shutter_control_name, self._target_shutter_exposure)
            )
        restored_exposure = (
            int(self.config.initial_exposure)
            if self._outside_policy and self.config.metering_mode == "scene"
            else self._max_exposure
        )
        commands.extend(
            [
                (self.config.control_name, restored_exposure),
                (
                    self.config.firmware_low_light_backlight_control,
                    self.config.firmware_low_light_normal_backlight_value,
                ),
            ]
        )
        return tuple(commands)

    def _next_exposure(
        self,
        measured: float,
        target: float,
        clipped_fraction: float,
        scene_clipped_fraction: float,
        source: str,
        *,
        subject_transition: bool = False,
        highlight_luma: float | None = None,
        subject_clipped: bool = False,
        now: float | None = None,
    ) -> int:
        error = target - measured
        response_power = max(0.25, min(4.0, self.config.exposure_response_power))
        ratio = (target / max(8.0, measured)) ** response_power
        ratio = min(self.config.max_step_ratio, max(self.config.min_step_ratio, ratio))
        hard_subject_clip = bool(subject_clipped)
        if hard_subject_clip:
            highlight_ratio = (
                1.0
                if highlight_luma is None
                else self.config.subject_highlight_target_luma
                / max(1.0, highlight_luma)
            )
            ratio = min(ratio, self.config.clipped_step_ratio, highlight_ratio)
            error = min(error, -self.config.deadband_luma)

        if abs(error) <= self.config.deadband_luma and not hard_subject_clip:
            return self._exposure

        if (
            not self.config.ignore_scene_clipping
            and source in {"face", "person"}
            and error > 0
        ):
            hard_limit = self.config.subject_scene_clip_hard_limit
            soft_limit = self.config.subject_scene_clip_soft_limit
            if scene_clipped_fraction >= hard_limit:
                if self.config.subject_scene_clip_step_ratio < 1.0:
                    ratio = min(ratio, self.config.subject_scene_clip_step_ratio)
                    error = min(error, -self.config.deadband_luma)
                    logger.info(
                        "Adaptive brightness: clipping brake DARKENED %s despite low ROI luma. "
                        "Scene is %.1f%% clipped >= hard limit (%.1f%%).",
                        source,
                        scene_clipped_fraction * 100.0,
                        hard_limit * 100.0,
                    )
                else:
                    logger.info(
                        "Adaptive brightness: clipping brake HALTED increase for %s (luma: %.1f, target: %.1f). "
                        "Scene is %.1f%% clipped >= hard limit (%.1f%%).",
                        source, measured, target,
                        scene_clipped_fraction * 100.0,
                        hard_limit * 100.0,
                    )
                    return self._exposure
            elif scene_clipped_fraction >= soft_limit:
                old_ratio = ratio
                ratio = min(ratio, self.config.subject_scene_clip_step_ratio)
                if self.config.subject_scene_clip_step_ratio < 1.0:
                    error = min(error, -self.config.deadband_luma)
                logger.info(
                    "Adaptive brightness: clipping brake limited increase ratio to %.2f (was %.2f) for %s. "
                    "Scene is %.1f%% clipped >= soft limit (%.1f%%).",
                    ratio, old_ratio, source,
                    scene_clipped_fraction * 100.0,
                    soft_limit * 100.0
                )
        scene_clip_is_relevant = source != "scene" or not self.config.ignore_scene_clipping
        if (
            scene_clip_is_relevant
            and clipped_fraction >= self.config.clipped_fraction_limit
            and (source == "scene" or error <= 0)
        ):
            if error > 0:
                # Highlight blooms (streetlights through the glass door) clip
                # while the scene is still underexposed. A brake ratio below
                # 1.0 here would invert brightening into darkening and pump
                # against the bloom threshold forever; hold instead because the
                # lights clip regardless of exposure, so darkening only
                # starves the subject.
                ratio = min(ratio, 1.0)
            else:
                ratio = min(ratio, self.config.clipped_step_ratio)

        # Some gain controls are zero-based even though zero means the
        # camera's 1x baseline, not zero physical sensitivity. Calibrating
        # that baseline as an actuator offset lets a dark camera move directly
        # from gain zero to the gain needed for the target instead of creeping
        # upward from an arbitrary one-unit seed.
        response_offset = max(0.0, float(self.config.control_response_offset))
        response_value = max(1.0, float(self._exposure) + response_offset)
        raw_target = (response_value * ratio) - response_offset
        # On the first face/person observation after a scene/idle period, skip
        # the EMA filter and jump straight to the computed target so the face
        # brightens instantly rather than ramping over several seconds.
        if hard_subject_clip or subject_transition:
            effective_filter_speed = 1.0
        elif error < 0:
            effective_filter_speed = self.config.darken_filter_speed
        else:
            effective_filter_speed = self.config.filter_speed
        filtered = self._exposure + effective_filter_speed * (raw_target - self._exposure)
        # Integer UVC controls need directional rounding. Python's round(1.6)
        # leaves a gain of 2 unchanged, which can trap an overexposed camera
        # above its true minimum forever. Floor darkening requests and ceil
        # brightening requests so every correction that survives the deadband
        # can make one hardware step, including 2 -> 1 -> 0.
        if error < 0:
            quantized = math.floor(filtered)
        else:
            quantized = math.ceil(filtered)
        requested = _clamp_int(quantized, self._min_exposure, self._max_exposure)
        minimum_change = max(
            1,
            round(max(1, self._exposure) * self.config.min_change_ratio),
        )
        # Do not let the minimum-change hysteresis strand a severely dark
        # camera just below its physical ceiling (or a clipped camera just
        # above its floor).  The low-light fallback is intentionally gated on
        # reaching the exact ceiling, so the endpoint correction must win over
        # the normal noise filter when the error is clearly severe.
        endpoint_correction = (
            (
                requested == self._max_exposure
                and error >= 2.0 * self.config.deadband_luma
            )
            or (
                requested == self._min_exposure
                and error <= -2.0 * self.config.deadband_luma
            )
        )
        if (
            abs(requested - self._exposure) < minimum_change
            and not endpoint_correction
        ):
            return self._exposure

        direction = 1 if requested > self._exposure else -1
        current_time = self._clock() if now is None else float(now)
        strong_error = abs(error) >= max(2.0 * self.config.deadband_luma, 18.0)
        if (
            self._last_control_direction not in {0, direction}
            and current_time - self._last_direction_change_at
            < self.config.direction_hold_seconds
            and not hard_subject_clip
            and not strong_error
        ):
            return self._exposure
        if direction != self._last_control_direction:
            self._last_control_direction = direction
            self._last_direction_change_at = current_time
        return requested

    def _queue_latest(self, value: tuple[tuple[str, int], ...] | None) -> None:
        if value is not None:
            with self._lock:
                self._write_in_flight = True
                self._telemetry.write_in_flight = True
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
            wrote_control = False
            try:
                for name, value in commands:
                    try:
                        self._setter(self.camera_index, name, value)
                        self._record_successful_control(name, value)
                        wrote_control = True
                    except Exception as exc:  # pragma: no cover - hardware error surface
                        with self._lock:
                            self._telemetry.error = f"{type(exc).__name__}: {exc}"
                        break
            finally:
                if wrote_control:
                    completed_at = self._clock()
                    self._last_write_completed_at = completed_at
                    self._last_manual_exposure_write_at = completed_at
                with self._lock:
                    pending = not self._commands.empty()
                    self._write_in_flight = pending
                    self._telemetry.write_in_flight = pending
            self._maybe_probe_firmware_exposure()

    def _record_successful_control(self, name: str, value: int) -> None:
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
            elif name == self._shutter_control_name:
                self._telemetry.shutter_exposure = value
            self._telemetry.firmware_low_light_active = self._firmware_low_light_active
            self._telemetry.firmware_exposure = self._firmware_exposure
            if transitioned:
                self._telemetry.firmware_shutter_exposure = None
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
            shutter = (
                value
                if self._shutter_control_name == self.config.control_name
                else self._read_control_if_possible(self._shutter_control_name)
            )
            self._firmware_exposure = value
            with self._lock:
                self._telemetry.firmware_exposure = value
                # Auto mode can move shutter beyond our manual ceiling. Keep
                # its readback separate from the manual controller's state.
                self._telemetry.firmware_shutter_exposure = shutter
                self._telemetry.error = None
        except Exception as exc:  # pragma: no cover - hardware error surface
            with self._lock:
                self._telemetry.error = f"{type(exc).__name__}: {exc}"


def _metering_regions(
    frame_shape: tuple[int, ...],
    snapshots: Sequence[ExposureTrack],
    config: AdaptiveExposureConfig,
) -> tuple[str, list[_MeteringRegion]]:
    candidates = _metering_candidates(frame_shape, snapshots, config)
    for tier in ("face", "pose", "person"):
        if candidates[tier]:
            return tier, candidates[tier]
    return "scene", []


def _inside_metering_regions(
    frame_shape: tuple[int, ...],
    snapshots: Sequence[ExposureTrack],
    config: AdaptiveExposureConfig,
) -> tuple[str, list[_MeteringRegion]]:
    """Camera A uses the room unless a tracked close face needs protection."""
    height, width = frame_shape[:2]
    faces: list[_MeteringRegion] = []
    for snapshot in snapshots:
        if str(getattr(snapshot, "pose_direction", "")).upper() == "AWAY":
            continue
        person = _clip_bbox(snapshot.bbox, width, height)
        metering_face_bbox = getattr(snapshot, "metering_face_bbox", None)
        if metering_face_bbox is not None:
            # Recognition projects this box onto the current person track even
            # after a known identity stops frequent face re-checks. It is the
            # right geometry for exposure metering and does not imply identity.
            face_bbox = metering_face_bbox
        else:
            # Raw recognition boxes are safe only on the frame they were seen.
            if _face_age_frames(snapshot) not in {None, 0}:
                continue
            face_bbox = getattr(snapshot, "face_bbox", None)
        if person is None or face_bbox is None:
            continue
        face = _clip_bbox(face_bbox, width, height)
        if face is None or _intersection_ratio(face, person) < 0.65:
            continue
        faces.append(_MeteringRegion(_inset_bbox(face, config.face_meter_inset_ratio)))
    return ("face", faces) if faces else ("scene", [])


def _metering_candidates(
    frame_shape: tuple[int, ...],
    snapshots: Sequence[ExposureTrack],
    config: AdaptiveExposureConfig,
) -> dict[str, list[_MeteringRegion]]:
    height, width = frame_shape[:2]
    people: list[_MeteringRegion] = []
    posed_people: list[_MeteringRegion] = []
    faces: list[_MeteringRegion] = []
    for snapshot in snapshots:
        person = _clip_bbox(snapshot.bbox, width, height)
        if person is None:
            continue
        people.append(_MeteringRegion(_person_meter_bbox(person)))
        pose_bbox = _pose_torso_bbox(
            person,
            getattr(snapshot, "pose_keypoints", None),
            width,
            height,
        )
        if pose_bbox is not None:
            posed_people.append(_MeteringRegion(pose_bbox))

        # Face priority means a face actually observed on this frame. Cached or
        # projected face boxes would make the feedback signal depend on old
        # recognition state instead of the image being controlled now.
        face_bbox = snapshot.face_bbox
        face_age = _face_age_frames(snapshot)
        if (
            face_bbox is not None
            and face_age in {None, 0}
            and str(getattr(snapshot, "pose_direction", "")).upper() != "AWAY"
        ):
            face = _clip_bbox(face_bbox, width, height)
            if face is not None and _intersection_ratio(face, person) >= 0.65:
                faces.append(_MeteringRegion(_inset_bbox(face, config.face_meter_inset_ratio)))

    return {"person": people, "pose": posed_people, "face": faces}


def _person_meter_bbox(
    person: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Stable upper-body fallback that avoids desks, bags, and lower clutter."""
    x1, y1, x2, y2 = person
    width = x2 - x1
    height = y2 - y1
    return (
        x1 + round(width * 0.18),
        y1 + round(height * 0.08),
        x2 - round(width * 0.18),
        y1 + max(1, round(height * 0.58)),
    )


def _pose_torso_bbox(
    person: tuple[int, int, int, int],
    keypoints: Sequence[Sequence[float]] | None,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int] | None:
    """Return a torso meter from reliable COCO shoulders and hips."""
    if keypoints is None or len(keypoints) <= 12:
        return None
    indices = (5, 6, 11, 12)
    points: list[tuple[float, float]] = []
    for index in indices:
        point = keypoints[index]
        if len(point) < 3 or float(point[2]) < 0.35:
            return None
        points.append((float(point[0]), float(point[1])))

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    person_width = person[2] - person[0]
    person_height = person[3] - person[1]
    pad_x = max(2, round(person_width * 0.08))
    pad_y = max(2, round(person_height * 0.03))
    torso = _clip_bbox(
        (
            round(min(xs)) - pad_x,
            round(min(ys)) - pad_y,
            round(max(xs)) + pad_x,
            round(max(ys)) + pad_y,
        ),
        frame_width,
        frame_height,
    )
    if torso is None:
        return None
    if _intersection_ratio(torso, person) < 0.85:
        return None
    if (torso[2] - torso[0]) < max(4, round(person_width * 0.20)):
        return None
    if (torso[3] - torso[1]) < max(4, round(person_height * 0.18)):
        return None
    return torso


def _face_age_frames(snapshot: ExposureTrack) -> int | None:
    age = getattr(snapshot, "face_age_frames", None)
    if age is None:
        return None
    try:
        return max(0, int(age))
    except (TypeError, ValueError):
        return None


def _face_safety_samples(
    frame: np.ndarray,
    snapshots: Sequence[ExposureTrack],
    config: AdaptiveExposureConfig,
) -> list[_RegionSample]:
    """Sample fresh face crops only for overexposure protection."""
    height, width = frame.shape[:2]
    samples: list[_RegionSample] = []
    for snapshot in snapshots:
        if _face_age_frames(snapshot) not in {None, 0}:
            continue
        person = _clip_bbox(snapshot.bbox, width, height)
        face_bbox = getattr(snapshot, "face_bbox", None)
        if person is None or face_bbox is None:
            continue
        face = _clip_bbox(face_bbox, width, height)
        if face is None or _intersection_ratio(face, person) < 0.65:
            continue
        sample = _region_sample_stats(
            frame,
            _inset_bbox(face, config.face_meter_inset_ratio),
            config.face_meter_percentile,
            gaussian_weighted=True,
            gaussian_sigma=0.45,
        )
        if sample is not None:
            samples.append(sample)
    return samples


def _face_clipping_requires_darken(
    measured_luma: float,
    target_luma: float,
    clipped_fraction: float,
    clip_threshold: float,
    deadband_luma: float,
) -> bool:
    """Treat clipping as exposure evidence only when the face is not dark.

    A small face/head crop can contain a white window edge, specular highlight,
    or a few saturated pixels while the actual skin midtone is still far below
    target. Letting those pixels force a darker exposure creates a feedback
    inversion: the subject gets darker, the local highlight remains clipped,
    and the controller pumps. Widespread clipping on an already-bright face is
    still a valid reason to darken immediately.
    """
    return (
        clipped_fraction >= clip_threshold
        and measured_luma >= target_luma + deadband_luma
    )


def _region_sample_stats(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    percentile: float,
    *,
    gaussian_weighted: bool = False,
    gaussian_sigma: float = 0.45,
) -> _RegionSample | None:
    """Sample robust midtone, highlight, and clipping luma from one ROI.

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
    if is_yuyv_frame(frame):
        sampled = sample_region_bgr(frame, bbox)
    else:
        stride_y = max(1, crop.shape[0] // 48)
        stride_x = max(1, crop.shape[1] // 48)
        sampled = crop[::stride_y, ::stride_x]
    if sampled.ndim == 2:
        luma = sampled.astype(np.float32)
    else:
        luma = (
            sampled[..., 0] * _LUMA_BLUE
            + sampled[..., 1] * _LUMA_GREEN
            + sampled[..., 2] * _LUMA_RED
        )

    if gaussian_weighted and luma.size >= 4:
        weights = _gaussian_sample_weights(luma.shape[0], luma.shape[1], gaussian_sigma)
        luma_flat = luma.ravel()
        q = max(0.0, min(1.0, percentile / 100.0))
        measured, highlight = _weighted_array_quantiles(
            luma_flat,
            weights,
            (q, 0.90),
        )
        clipped = float(
            np.sum(weights[luma_flat >= 250.0]) / max(1e-6, np.sum(weights))
        )
    else:
        luma_flat = luma.ravel()
        quantiles = np.percentile(
            luma_flat,
            (max(0.0, min(100.0, percentile)), 90.0),
        )
        measured, highlight = float(quantiles[0]), float(quantiles[1])
        clipped = float(np.mean(luma_flat >= 250.0))

    return _RegionSample(measured, clipped, highlight)


def _region_samples_stats(
    frame: np.ndarray,
    regions: Sequence[_MeteringRegion],
    percentile: float,
    *,
    gaussian_weighted: bool = False,
    gaussian_sigma: float = 0.45,
) -> list[tuple[_MeteringRegion, _RegionSample]]:
    """Sample an ordered ROI batch while preserving scalar metering semantics."""
    if not regions:
        return []
    result: list[tuple[_MeteringRegion, _RegionSample]] = []
    for region in regions:
        sample = _region_sample_stats(
            frame,
            region.bbox,
            percentile,
            gaussian_weighted=gaussian_weighted,
            gaussian_sigma=gaussian_sigma,
        )
        if sample is not None:
            result.append((region, sample))
    return result


def _regions_luma_upper_bound_below(
    frame: np.ndarray,
    regions: Sequence[_MeteringRegion],
    threshold: float,
) -> float | None:
    """Return a safe face-luma upper bound only when every ROI is below it.

    Exposure's close-face brake uses luma, a positive weighted sum of B/G/R
    channels whose coefficients sum to one. Therefore the largest sampled
    channel is an upper bound on every sampled luma value and on every
    Gaussian-weighted luma percentile. This cheap scan can prove that the
    expensive weighted-percentile result is below *threshold* without
    approximating it. Any region that reaches the threshold uses the original
    exact metering path.
    """
    if not regions:
        return None
    upper_bound = 0.0
    for region in regions:
        x1, y1, x2, y2 = region.bbox
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        if is_yuyv_frame(frame):
            sampled = sample_region_bgr(frame, region.bbox)
        else:
            stride_y = max(1, crop.shape[0] // 48)
            stride_x = max(1, crop.shape[1] // 48)
            sampled = crop[::stride_y, ::stride_x]
        if sampled.size == 0:
            return None
        region_upper = float(np.max(sampled))
        if region_upper >= threshold:
            return None
        upper_bound = max(upper_bound, region_upper)
    return upper_bound


def _sample_start_index(value: int, origin: int, stride: int, count: int) -> int:
    """Lower bound in a regularly spaced sample grid, clamped to its length.

    The sample coordinates are ``origin + stride * np.arange(count)``.
    Integer arithmetic avoids allocating coordinates and calling NumPy four
    times per tracked person during room/background metering.
    """
    return max(0, min(count, (int(value) - origin + stride - 1) // stride))


def _inside_room_sample_stats(
    frame: np.ndarray,
    config: AdaptiveExposureConfig,
    snapshots: Sequence[ExposureTrack] = (),
) -> _RegionSample | None:
    """Meter stable room pixels, excluding tracked people and isolated glare."""
    x1, y1, x2, y2 = _normalized_region(frame.shape, config.room_meter_region)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    stride_y = max(1, crop.shape[0] // 48)
    stride_x = max(1, crop.shape[1] // 48)
    sampled = (
        sample_region_bgr(frame, (x1, y1, x2, y2))
        if is_yuyv_frame(frame)
        else crop[::stride_y, ::stride_x]
    )
    if sampled.ndim == 2:
        luma = sampled.astype(np.float32)
    else:
        luma = (
            sampled[..., 0] * _LUMA_BLUE
            + sampled[..., 1] * _LUMA_GREEN
            + sampled[..., 2] * _LUMA_RED
        )

    # A person walking close to Camera A can cover most of the fixed lower-room
    # ROI. That must not turn dark clothing into a false "dark room" signal.
    # Mask current tracked bodies before building the room histogram.
    keep = np.ones(luma.shape, dtype=bool)
    if snapshots:
        height, width = frame.shape[:2]
        for snapshot in snapshots:
            person = _clip_bbox(snapshot.bbox, width, height)
            if person is None:
                continue
            bx1, by1, bx2, by2 = person
            pad_x = round((bx2 - bx1) * 0.03)
            pad_y = round((by2 - by1) * 0.03)
            left = _sample_start_index(bx1 - pad_x, x1, stride_x, luma.shape[1])
            right = _sample_start_index(bx2 + pad_x, x1, stride_x, luma.shape[1])
            top = _sample_start_index(by1 - pad_y, y1, stride_y, luma.shape[0])
            bottom = _sample_start_index(by2 + pad_y, y1, stride_y, luma.shape[0])
            keep[top:bottom, left:right] = False

    all_values = luma[keep]
    minimum_room = max(16, round(luma.size * 0.20))
    if all_values.size < minimum_room:
        return None

    # A fixed bright window or doorway should not tell the indoor camera that
    # the room is bright. Ignore saturated samples when enough real room
    # midtones remain. If the remaining room is itself mostly saturated, fall
    # back to all unmasked samples so genuine room overexposure can recover.
    non_saturated = all_values[all_values < 250.0]
    values = non_saturated if non_saturated.size >= minimum_room else all_values
    measured, highlight = np.percentile(
        values,
        (
            max(0.0, min(100.0, config.scene_meter_percentile)),
            90.0,
        ),
    )
    clipped = float(np.mean(all_values >= 250.0))
    return _RegionSample(float(measured), clipped, float(highlight))


def _scene_sample_stats(
    frame: np.ndarray,
    percentile: float,
    *,
    snapshots: Sequence[ExposureTrack] = (),
) -> _RegionSample | None:
    """Meter the central scene while excluding tracked people.

    Outdoor backlighting makes a person's dark silhouette a poor global
    exposure signal. Sampling the remaining background prevents a person
    entering the frame from pulling the camera brighter.
    """
    x1, y1, x2, y2 = _scene_region(frame.shape)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    stride_y = max(1, crop.shape[0] // 48)
    stride_x = max(1, crop.shape[1] // 48)
    sampled = (
        sample_region_bgr(frame, (x1, y1, x2, y2))
        if is_yuyv_frame(frame)
        else crop[::stride_y, ::stride_x]
    )
    if sampled.ndim == 2:
        luma = sampled.astype(np.float32)
    else:
        luma = (
            sampled[..., 0] * _LUMA_BLUE
            + sampled[..., 1] * _LUMA_GREEN
            + sampled[..., 2] * _LUMA_RED
        )

    keep = np.ones(luma.shape, dtype=bool)
    if snapshots:
        height, width = frame.shape[:2]
        for snapshot in snapshots:
            bbox = _clip_bbox(snapshot.bbox, width, height)
            if bbox is None:
                continue
            bx1, by1, bx2, by2 = bbox
            pad_x = round((bx2 - bx1) * 0.05)
            pad_y = round((by2 - by1) * 0.05)
            left = _sample_start_index(bx1 - pad_x, x1, stride_x, luma.shape[1])
            right = _sample_start_index(bx2 + pad_x, x1, stride_x, luma.shape[1])
            top = _sample_start_index(by1 - pad_y, y1, stride_y, luma.shape[0])
            bottom = _sample_start_index(by2 + pad_y, y1, stride_y, luma.shape[0])
            keep[top:bottom, left:right] = False

    values = luma[keep]
    # A person extremely close to the camera can cover nearly the entire
    # metering area. Holding is safer than estimating from a tiny edge sliver.
    if values.size < max(16, round(luma.size * 0.10)):
        return None
    quantiles = np.percentile(
        values,
        (max(0.0, min(100.0, percentile)), 90.0),
    )
    measured, highlight = float(quantiles[0]), float(quantiles[1])
    clipped = float(np.mean(values >= 250.0))
    return _RegionSample(measured, clipped, highlight)


def _weighted_array_quantiles(
    values: np.ndarray,
    weights: np.ndarray,
    quantiles: Sequence[float],
) -> tuple[float, ...]:
    """Evaluate multiple weighted quantiles from one sorted sample."""
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    total_weight = cumulative[-1]
    results: list[float] = []
    for quantile in quantiles:
        threshold = max(0.0, min(1.0, float(quantile))) * total_weight
        index = int(np.searchsorted(cumulative, threshold, side="left"))
        results.append(float(sorted_values[min(index, len(sorted_values) - 1)]))
    return tuple(results)


@lru_cache(maxsize=128)
def _gaussian_sample_weights(height: int, width: int, sigma: float) -> np.ndarray:
    gy = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    gx = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    xx, yy = np.meshgrid(gx, gy)
    weights = np.exp(-0.5 * (xx**2 + yy**2) / (float(sigma) ** 2)).ravel()
    weights.setflags(write=False)
    return weights


def _linear_quantile(values: Sequence[float], quantile: float) -> float:
    """Return an equal-subject quantile without winner switching.

    Exposure is global, so a two-person scene must not abruptly switch which
    person owns the brightness target because one bbox became a few pixels
    larger. Linear interpolation keeps the subject signal continuous while a
    quantile below 0.5 can still bias toward the darker person when desired.
    """
    if not values:
        raise ValueError("values must not be empty")
    q = max(0.0, min(1.0, float(quantile)))
    if len(values) == 1:
        # Match the existing float32 conversion but avoid the full NumPy
        # quantile machinery for the common one-region/one-face observation.
        return float(np.float32(values[0]))
    ordered = np.sort(np.asarray(values, dtype=np.float32))
    position = (len(ordered) - 1) * q
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    lower = ordered[lower_index]
    if lower_index == upper_index:
        return float(lower)
    upper = ordered[upper_index]
    fraction = position - lower_index
    # Match NumPy's float32 linear-quantile interpolation exactly, including
    # its two-sided lerp that avoids avoidable precision loss near the upper
    # endpoint. The subject list is tiny (<= current tracked faces), so sorting
    # it directly avoids the much larger generic np.quantile dispatch path.
    difference = np.subtract(upper, lower)
    if fraction >= 0.5:
        return float(np.subtract(upper, difference * (1.0 - fraction)))
    return float(np.add(lower, difference * fraction))


def _scene_region(frame_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    return (round(width * 0.1), round(height * 0.1), round(width * 0.9), round(height * 0.9))


def _normalized_region(
    frame_shape: tuple[int, ...],
    region: Sequence[float],
) -> tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = (float(value) for value in region)
    return (
        round(width * x1),
        round(height * y1),
        round(width * x2),
        round(height * y2),
    )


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
    from pipeline.cameras.camera_controls import write_camera_control

    write_camera_control(camera_index, name, value)


def _get_uvc_control(camera_index: int, name: str) -> int | float:
    from pipeline.cameras.camera_controls import read_camera_control

    return read_camera_control(camera_index, name)
