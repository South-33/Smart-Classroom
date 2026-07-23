from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .ultralytics_tracker import PERSON_CLASS_NAME, detector_imgsz_for_shape, warmup_tensorrt_detector
from ..types import PersonTrack, SceneDetection


@dataclass(slots=True)
class BatchedTrackResult:
    person_tracks: list[PersonTrack]
    non_person_detections: list[SceneDetection]
    detector_imgsz: tuple[int, int] | None


def common_detector_imgsz(
    detector_imgszs: list[tuple[int, int] | None],
) -> tuple[int, int] | None:
    """Return the smallest rectangular canvas that fits every stream target."""
    resolved = [size for size in detector_imgszs if size is not None]
    if not resolved or len(resolved) != len(detector_imgszs):
        return None
    return (
        max(size[0] for size in resolved),
        max(size[1] for size in resolved),
    )


class UltralyticsBatchedByteTracker:
    def __init__(
        self,
        *,
        model_name: str,
        tracker_name: str,
        confidence: float,
        detector_max_side: int | None = None,
        detector_iou: float | None = None,
        stream_count: int = 2,
        frame_rate: int = 30,
        frame_rates: list[float | int | None] | tuple[float | int | None, ...] | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO
            from ultralytics.trackers.byte_tracker import BYTETracker
            from ultralytics.trackers.track import YAML, check_yaml
            from ultralytics.utils import IterableSimpleNamespace
        except ImportError as exc:
            raise RuntimeError("Ultralytics is not installed. Run: pip install -e .[prototype]") from exc

        self.model = YOLO(model_name, task="detect")
        warmup_tensorrt_detector(
            self.model,
            model_name,
            detector_max_side,
            batch_size=max(1, int(stream_count)),
        )
        tracker_cfg = IterableSimpleNamespace(**YAML.load(check_yaml(tracker_name)))
        self._byte_tracker_type = BYTETracker
        self._tracker_cfg = tracker_cfg
        self._tracker_count = max(1, int(stream_count))
        self._default_frame_rate = max(1, int(frame_rate))
        self.trackers = []
        self.frame_rates: tuple[int, ...] = ()
        self.set_frame_rates(frame_rates)
        self.confidence = confidence
        self.detector_max_side = detector_max_side
        self.detector_iou = detector_iou

    def set_frame_rates(
        self,
        frame_rates: list[float | int | None] | tuple[float | int | None, ...] | None,
    ) -> None:
        if frame_rates is None:
            resolved_frame_rates = [self._default_frame_rate] * self._tracker_count
        else:
            resolved_frame_rates = [
                int(round(float(rate)))
                if rate is not None and float(rate) > 0.0
                else self._default_frame_rate
                for rate in frame_rates
            ]
            if len(resolved_frame_rates) < self._tracker_count:
                resolved_frame_rates.extend(
                    [self._default_frame_rate] * (self._tracker_count - len(resolved_frame_rates))
                )
            resolved_frame_rates = resolved_frame_rates[: self._tracker_count]
        self.trackers = []
        for rate in resolved_frame_rates:
            try:
                tracker = self._byte_tracker_type(args=self._tracker_cfg)
            except TypeError:
                tracker = self._byte_tracker_type(args=self._tracker_cfg, frame_rate=max(1, rate))
            self.trackers.append(tracker)
        self.frame_rates = tuple(max(1, rate) for rate in resolved_frame_rates)

    def track_frames(
        self,
        frames: list[np.ndarray],
        stream_indices: list[int] | None = None,
    ) -> list[BatchedTrackResult]:
        if not frames:
            return []
        if stream_indices is None:
            stream_indices = list(range(len(frames)))
        if len(stream_indices) != len(frames):
            raise ValueError("stream_indices must match frames length")
        detector_imgszs = [detector_imgsz_for_shape(frame.shape, self.detector_max_side) for frame in frames]
        predict_kwargs: dict[str, Any] = {
            "conf": self.confidence,
            "verbose": False,
        }
        if self.detector_iou is not None:
            predict_kwargs["iou"] = float(self.detector_iou)
        batch_imgsz = common_detector_imgsz(detector_imgszs)
        if batch_imgsz is not None:
            # Ultralytics owns both letterboxing and coordinate restoration.
            # A mixed 4:3 + 16:9 pair at max_side=800 needs only 608x800,
            # rather than falling back to an unnecessarily square 800x800.
            predict_kwargs["imgsz"] = batch_imgsz
        results = self.model.predict(frames, **predict_kwargs)
        output: list[BatchedTrackResult] = []
        for stream_index, frame, result, detector_imgsz in zip(stream_indices, frames, results, detector_imgszs, strict=True):
            tracker = self.trackers[min(int(stream_index), len(self.trackers) - 1)]
            tracked = tracker.update(result.boxes.cpu(), img=frame)
            active_track_ids = {
                int(t.track_id)
                for t in getattr(tracker, "tracked_stracks", [])
                if getattr(t, "is_activated", True)
            }
            person_tracks: list[PersonTrack] = []
            non_person_detections: list[SceneDetection] = []
            for row in tracked:
                x1, y1, x2, y2, track_id, score, class_id = row[:7]
                if active_track_ids and int(track_id) not in active_track_ids:
                    continue
                class_index = int(class_id)
                class_name = self._class_name(result.names, class_index)
                detection = SceneDetection(
                    bbox=(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
                    confidence=float(score),
                    class_id=class_index,
                    class_name=class_name,
                    track_id=int(track_id),
                )
                if class_name == PERSON_CLASS_NAME:
                    person_tracks.append(
                        PersonTrack(
                            track_id=int(track_id),
                            bbox=detection.bbox,
                            confidence=detection.confidence,
                            class_id=detection.class_id,
                            class_name=detection.class_name,
                        )
                    )
                else:
                    non_person_detections.append(detection)
            output.append(
                BatchedTrackResult(
                    person_tracks=person_tracks,
                    non_person_detections=non_person_detections,
                    detector_imgsz=detector_imgsz,
                )
            )
        return output

    def reset(self) -> None:
        for tracker in self.trackers:
            tracker.reset()

    def _class_name(self, names: object, class_id: int | None) -> str | None:
        if class_id is None or names is None:
            return None
        if isinstance(names, dict):
            value = names.get(class_id)
            return str(value) if value is not None else None
        if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
            return str(names[class_id])
        return None
