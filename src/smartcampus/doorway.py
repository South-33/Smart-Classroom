from __future__ import annotations

from dataclasses import dataclass

from .config import DoorwayConfig
from .types import DoorEvent, PersonTrack
from .utils import normalized_axis_position


@dataclass(slots=True)
class TrackDoorState:
    stable_zone: str | None = None
    pending_zone: str | None = None
    pending_frames: int = 0
    anchor_zone: str | None = None


class DoorwayStateMachine:
    def __init__(self, config: DoorwayConfig) -> None:
        self.config = config
        self.states: dict[int, TrackDoorState] = {}
        self.occupancy = 0

    def zone_for_track(self, track: PersonTrack, frame_width: int, frame_height: int) -> str:
        position = normalized_axis_position(track.bbox, frame_width, frame_height, self.config.axis)
        if position <= self.config.outside_max:
            return "outside"
        if position >= self.config.inside_min:
            return "inside"
        return "door"

    def update(
        self,
        track: PersonTrack,
        frame_width: int,
        frame_height: int,
        label: str,
        frame_index: int,
        timestamp_ms: float
    ) -> DoorEvent | None:
        zone = self.zone_for_track(track, frame_width, frame_height)
        state = self.states.setdefault(track.track_id, TrackDoorState())

        if state.pending_zone == zone:
            state.pending_frames += 1
        else:
            state.pending_zone = zone
            state.pending_frames = 1

        if state.pending_frames < self.config.stable_frames:
            return None

        if state.stable_zone == zone:
            return None

        state.stable_zone = zone
        if zone == "door":
            return None

        if state.anchor_zone is None:
            state.anchor_zone = zone
            return None

        if state.anchor_zone == "outside" and zone == "inside":
            self.occupancy += 1
            state.anchor_zone = "inside"
            return DoorEvent(
                track_id=track.track_id,
                label=label,
                direction="entry",
                occupancy=self.occupancy,
                frame_index=frame_index,
                timestamp_ms=timestamp_ms
            )

        if state.anchor_zone == "inside" and zone == "outside":
            self.occupancy = max(0, self.occupancy - 1)
            state.anchor_zone = "outside"
            return DoorEvent(
                track_id=track.track_id,
                label=label,
                direction="exit",
                occupancy=self.occupancy,
                frame_index=frame_index,
                timestamp_ms=timestamp_ms
            )

        state.anchor_zone = zone
        return None
