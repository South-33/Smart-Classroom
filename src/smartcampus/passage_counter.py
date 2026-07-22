from __future__ import annotations

from dataclasses import dataclass, field, replace
from statistics import median
from typing import Iterable

from .types import DoorEvent, PersonTrack


# A decision needs a recent approach trajectory, not an unlimited record of a
# stationary person. At 5-15 AI FPS this retains 16-48 seconds of evidence.
MAX_PASSAGE_HISTORY_SAMPLES = 240


@dataclass(slots=True)
class PassageCounterConfig:
    min_track_frames: int = 8
    lost_frames: int = 8
    edge_margin: float = 0.08
    near_area_fraction: float = 0.08
    min_final_area_fraction: float = 0.10
    approach_growth_ratio: float = 1.7
    exit_shrink_ratio: float = 1.7
    reversal_tolerance: float = 0.75
    min_progress_ratio: float = 0.08
    min_secondary_progress_ratio: float = 0.08
    stable_window_fraction: float = 0.25
    event_direction: str = "auto"


@dataclass(slots=True)
class PassageSample:
    frame_index: int
    timestamp_ms: float
    cx: float
    cy: float
    width: float
    height: float
    area_fraction: float
    touches_edge: bool


@dataclass(slots=True)
class PassageTrackState:
    samples: list[PassageSample] = field(default_factory=list)
    sample_count_total: int = 0
    last_seen_frame: int = -1
    counted: bool = False
    label: str = "Guest"


@dataclass(slots=True)
class PassageDecision:
    track_id: int
    direction: str | None
    reason: str
    confidence: float
    first_area: float
    last_area: float
    growth_ratio: float
    shrink_ratio: float
    peak_area: float
    peak_to_last_ratio: float
    first_to_peak_ratio: float
    x_progress: float
    y_progress: float
    secondary_progress: float
    near_edge: bool
    frame_index: int
    timestamp_ms: float


class DoorPassageCounter:
    """Count doorway passage from track scale/trajectory, not feet.

    This is meant for side/near-door cameras where people approach and pass the
    camera, so lower-body ground contact may not be visible. It deliberately
    uses generic signals: track age, bbox scale trend, image-edge/near-camera
    termination, and trajectory progress.
    """

    def __init__(self, config: PassageCounterConfig | None = None) -> None:
        self.config = config or PassageCounterConfig()
        self.states: dict[int, PassageTrackState] = {}
        self.occupancy = 0
        self.decisions: list[PassageDecision] = []

    def update(
        self,
        *,
        tracks: Iterable[PersonTrack],
        frame_width: int,
        frame_height: int,
        frame_index: int,
        timestamp_ms: float,
        labels: dict[int, str] | None = None,
    ) -> list[DoorEvent]:
        labels = labels or {}
        seen_track_ids: set[int] = set()
        for track in tracks:
            seen_track_ids.add(track.track_id)
            state = self.states.setdefault(track.track_id, PassageTrackState())
            state.last_seen_frame = frame_index
            state.label = labels.get(track.track_id, state.label)
            state.samples.append(
                self._sample_from_track(
                    track,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                )
            )
            state.sample_count_total += 1
            overflow = len(state.samples) - MAX_PASSAGE_HISTORY_SAMPLES
            if overflow > 0:
                del state.samples[:overflow]

        events: list[DoorEvent] = []
        for track_id, state in list(self.states.items()):
            if track_id in seen_track_ids or state.counted:
                continue
            if frame_index - state.last_seen_frame < self.config.lost_frames:
                continue
            event = self._finalize_track(track_id, state)
            if event is not None:
                events.append(event)
            self.states.pop(track_id, None)
        return events

    def flush(self) -> list[DoorEvent]:
        events: list[DoorEvent] = []
        for track_id, state in list(self.states.items()):
            if state.counted:
                continue
            event = self._finalize_track(track_id, state)
            if event is not None:
                events.append(event)
            self.states.pop(track_id, None)
        return events

    def _sample_from_track(
        self,
        track: PersonTrack,
        *,
        frame_width: int,
        frame_height: int,
        frame_index: int,
        timestamp_ms: float,
    ) -> PassageSample:
        x1, y1, x2, y2 = track.bbox
        width = max(1.0, float(x2 - x1))
        height = max(1.0, float(y2 - y1))
        cx = ((float(x1) + float(x2)) / 2.0) / max(1, frame_width)
        cy = ((float(y1) + float(y2)) / 2.0) / max(1, frame_height)
        area_fraction = (width * height) / float(max(1, frame_width * frame_height))
        margin = self.config.edge_margin
        touches_edge = (
            x1 <= frame_width * margin
            or y1 <= frame_height * margin
            or x2 >= frame_width * (1.0 - margin)
            or y2 >= frame_height * (1.0 - margin)
        )
        return PassageSample(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            cx=cx,
            cy=cy,
            width=width / max(1, frame_width),
            height=height / max(1, frame_height),
            area_fraction=area_fraction,
            touches_edge=touches_edge,
        )

    def _finalize_track(self, track_id: int, state: PassageTrackState) -> DoorEvent | None:
        decision = self._decide(track_id, state)
        if self.config.event_direction in {"entry", "exit"} and decision.direction == "exit":
            # A lane camera sees a valid passage as approach/growth toward the
            # terminal. Shrink-away is a retreat from that camera, not the
            # configured semantic lane direction.
            decision = replace(
                decision,
                direction=None,
                reason="track shrank away from passage camera",
            )
        self.decisions.append(decision)
        if decision.direction is None:
            state.counted = True
            return None

        return self._event_from_decision(decision.track_id, state, decision)

    def _event_from_decision(self, track_id: int, state: PassageTrackState, decision: PassageDecision) -> DoorEvent:
        state.counted = True
        event_direction = self._event_direction(decision.direction)
        if event_direction == "entry":
            self.occupancy += 1
        else:
            self.occupancy = max(0, self.occupancy - 1)
        return DoorEvent(
            track_id=track_id,
            label=state.label,
            direction=event_direction,
            occupancy=self.occupancy,
            frame_index=decision.frame_index,
            timestamp_ms=decision.timestamp_ms,
            confidence=decision.confidence,
        )

    def _event_direction(self, detected_direction: str) -> str:
        if self.config.event_direction in {"entry", "exit"}:
            return self.config.event_direction
        return detected_direction

    def _decide(self, track_id: int, state: PassageTrackState) -> PassageDecision:
        samples = state.samples
        if len(samples) < self.config.min_track_frames:
            return self._decision(track_id, state, None, "short track", 0.0)

        window = max(2, int(round(len(samples) * self.config.stable_window_fraction)))
        first_window = samples[:window]
        last_window = samples[-window:]
        first_area = median(sample.area_fraction for sample in first_window)
        last_area = median(sample.area_fraction for sample in last_window)
        max_area = max(sample.area_fraction for sample in samples)
        peak_index = max(range(len(samples)), key=lambda index: samples[index].area_fraction)
        near_tail_start = max(window, peak_index - window + 1)
        near_tail = samples[near_tail_start:peak_index + 1] or last_window
        near_area = median(sample.area_fraction for sample in near_tail)
        peak_to_last_ratio = last_area / max(max_area, 1e-6)
        first_to_peak_ratio = first_area / max(max_area, 1e-6)
        first_peak_ratio = max(sample.area_fraction for sample in first_window) / max(max_area, 1e-6)
        growth_ratio = last_area / max(first_area, 1e-6)
        approach_ratio = near_area / max(first_area, 1e-6)
        shrink_ratio = first_area / max(last_area, 1e-6)
        x_progress = samples[-1].cx - samples[0].cx
        y_progress = samples[-1].cy - samples[0].cy
        near_tail_touches_edge = any(sample.touches_edge for sample in near_tail)
        near_edge = near_tail_touches_edge or max_area >= self.config.near_area_fraction
        progress = max(abs(x_progress), abs(y_progress))
        secondary_progress = min(abs(x_progress), abs(y_progress))
        has_path_progress = (
            progress >= self.config.min_progress_ratio
            and secondary_progress >= self.config.min_secondary_progress_ratio
        )
        direct_approach_growth = max(self.config.approach_growth_ratio + 0.8, self.config.approach_growth_ratio * 1.4)
        has_direct_approach = (
            self.config.event_direction in {"entry", "exit"}
            and approach_ratio >= direct_approach_growth
            and near_tail_touches_edge
            and near_area >= self.config.min_final_area_fraction
        )

        if (
            approach_ratio >= self.config.approach_growth_ratio
            and near_edge
            and near_area >= self.config.min_final_area_fraction
            and peak_index >= window
            and peak_to_last_ratio >= self.config.reversal_tolerance
            and (has_path_progress or has_direct_approach)
        ):
            confidence = min(1.0, 0.45 + 0.2 * approach_ratio + 2.0 * max_area + progress)
            return self._decision(track_id, state, "entry", "scale grew into near/edge region", confidence)

        if (
            shrink_ratio >= self.config.exit_shrink_ratio
            and any(sample.touches_edge for sample in first_window)
            and first_area >= self.config.min_final_area_fraction
            and first_peak_ratio >= self.config.reversal_tolerance
            and has_path_progress
        ):
            confidence = min(1.0, 0.45 + 0.2 * shrink_ratio + 2.0 * first_area + progress)
            return self._decision(track_id, state, "exit", "scale shrank away from near edge", confidence)

        if max_area >= self.config.near_area_fraction and growth_ratio < 1.15 and shrink_ratio < 1.15:
            return self._decision(track_id, state, None, "near camera but no clear direction", 0.2)
        return self._decision(track_id, state, None, "no stable passage pattern", 0.1)

    def _decision(
        self,
        track_id: int,
        state: PassageTrackState,
        direction: str | None,
        reason: str,
        confidence: float,
    ) -> PassageDecision:
        samples = state.samples
        if not samples:
            return PassageDecision(track_id, direction, reason, confidence, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, -1, 0.0)
        window = max(1, int(round(len(samples) * self.config.stable_window_fraction)))
        first_area = median(sample.area_fraction for sample in samples[:window])
        last_area = median(sample.area_fraction for sample in samples[-window:])
        peak_area = max(sample.area_fraction for sample in samples)
        return PassageDecision(
            track_id=track_id,
            direction=direction,
            reason=reason,
            confidence=float(confidence),
            first_area=float(first_area),
            last_area=float(last_area),
            growth_ratio=float(last_area / max(first_area, 1e-6)),
            shrink_ratio=float(first_area / max(last_area, 1e-6)),
            peak_area=float(peak_area),
            peak_to_last_ratio=float(last_area / max(peak_area, 1e-6)),
            first_to_peak_ratio=float(first_area / max(peak_area, 1e-6)),
            x_progress=float(samples[-1].cx - samples[0].cx),
            y_progress=float(samples[-1].cy - samples[0].cy),
            secondary_progress=float(min(abs(samples[-1].cx - samples[0].cx), abs(samples[-1].cy - samples[0].cy))),
            near_edge=bool(any(sample.touches_edge for sample in samples[-window:])),
            frame_index=samples[-1].frame_index,
            timestamp_ms=samples[-1].timestamp_ms,
        )
