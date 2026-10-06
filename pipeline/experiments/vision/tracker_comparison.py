"""Offline tracker comparisons. The live runtime never imports this module."""
from __future__ import annotations

from smartcampus.person.ultralytics_batched import BatchedPersonTracker


class ComparisonPersonTracker(BatchedPersonTracker):
    """Reuse detector preparation/decoding while changing association only."""

    def __init__(self, *, appearance_encoder=None, **kwargs):
        self.appearance_encoder = appearance_encoder
        super().__init__(**kwargs)

    def _configure_tracker(self) -> None:
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.trackers.oc_sort import OCSORT
        from ultralytics.trackers.track_tracker import TRACKTRACK

        types = {
            "bytetrack": BYTETracker,
            "botsort": BOTSORT,
            "ocsort": OCSORT,
            "tracktrack": TRACKTRACK,
        }
        self.tracker_type = str(self._tracker_cfg.tracker_type).strip().lower()
        if self.tracker_type not in types:
            raise ValueError(f"Unsupported comparison tracker: {self.tracker_type}")
        self._tracker_type = types[self.tracker_type]
        if self.appearance_encoder is not None and (
            self.tracker_type != "botsort" or not self._tracker_cfg.with_reid
        ):
            raise ValueError("appearance_encoder requires BoT-SORT with_reid: true")

    def _make_tracker(self, rate: int):
        try:
            tracker = self._tracker_type(args=self._tracker_cfg)
        except TypeError:
            tracker = self._tracker_type(args=self._tracker_cfg, frame_rate=max(1, rate))
        if self.appearance_encoder is not None:
            tracker.encoder = self.appearance_encoder
        return tracker

    def _update_tracker(self, tracker, boxes, frame):
        return tracker.update(
            boxes, img=frame if self.tracker_type in {"botsort", "ocsort"} else None,
        )
