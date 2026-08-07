from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from .ultralytics_tracker import PERSON_CLASS_NAME, detector_imgsz_for_shape, warmup_tensorrt_detector
from ..body_pose import PoseKeypoints, estimate_pose_direction
from ..types import PersonTrack


@dataclass(slots=True)
class BatchedTrackResult:
    person_tracks: list[PersonTrack]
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
        task: str = "detect",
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

        self.task = str(task).strip().lower()
        if self.task not in {"detect", "pose"}:
            raise ValueError("task must be 'detect' or 'pose'")
        self.model = YOLO(model_name, task=self.task)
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
        self.last_predict_ms = 0.0
        self.last_predict_breakdown_ms: dict[str, float] = {}
        self.last_pose_decode_ms = 0.0
        self.last_tracking_ms = 0.0
        self.last_tracking_ms_by_stream: tuple[float, ...] = ()
        self.last_detection_counts: tuple[int, ...] = ()
        self.last_tracker_state_counts: tuple[tuple[int, int], ...] = ()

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
            "classes": [0],
            "max_det": 50,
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
        predict_started = time.perf_counter()
        results = self.model.predict(frames, **predict_kwargs)
        self.last_predict_ms = (time.perf_counter() - predict_started) * 1000.0
        # Ultralytics reports each component per image and repeats the same
        # speed dictionary on every result. Convert it back to batch time so
        # it can be compared directly with the outer prediction measurement.
        speed = getattr(results[0], "speed", None) if results else None
        batch_size = len(results)
        self.last_predict_breakdown_ms = {
            name: float(speed.get(name, 0.0)) * batch_size
            for name in ("preprocess", "inference", "postprocess")
            if isinstance(speed, dict) and speed.get(name) is not None
        }
        output_decode_ms = 0.0
        tracking_ms = 0.0
        tracking_ms_by_stream: list[float] = []
        detection_counts: list[int] = []
        tracker_state_counts: list[tuple[int, int]] = []
        output: list[BatchedTrackResult] = []
        for stream_index, frame, result, detector_imgsz in zip(stream_indices, frames, results, detector_imgszs, strict=True):
            tracker = self.trackers[min(int(stream_index), len(self.trackers) - 1)]
            detection_count = len(result.boxes)
            detection_counts.append(detection_count)
            empty_scene = detection_count == 0
            stream_tracking_ms = 0.0
            if empty_scene and not self._tracker_has_live_state(tracker):
                # An empty update is useful only while ByteTrack has a tracked or
                # lost object to age. Avoid the CPU transfer and tracker machinery
                # for the common empty-scene case.
                tracked = np.empty((0, 7), dtype=np.float32)
                pose_data = None
            else:
                decode_started = time.perf_counter()
                # ByteTrack performs many tiny masks and slices. Keeping those
                # operations as PyTorch CPU tensors costs roughly twice as much
                # as NumPy on the Orin Nano for the common one-person case.
                boxes = result.boxes.cpu().numpy()
                pose_data = self._pose_data(result)
                output_decode_ms += (time.perf_counter() - decode_started) * 1000.0
                tracking_started = time.perf_counter()
                # ByteTrack has neither GMC nor ReID enabled. Passing the full
                # BGR frame only invites needless work in tracker extensions.
                tracked = tracker.update(boxes, img=None)
                stream_tracking_ms = (time.perf_counter() - tracking_started) * 1000.0
                tracking_ms += stream_tracking_ms
            tracking_ms_by_stream.append(stream_tracking_ms)
            tracker_state_counts.append(
                (
                    len(getattr(tracker, "tracked_stracks", ())),
                    len(getattr(tracker, "lost_stracks", ())),
                )
            )
            active_track_ids = {
                int(t.track_id)
                for t in getattr(tracker, "tracked_stracks", [])
                if getattr(t, "is_activated", True)
            }
            person_tracks: list[PersonTrack] = []
            for row in tracked:
                x1, y1, x2, y2, track_id, score, class_id = row[:7]
                if active_track_ids and int(track_id) not in active_track_ids:
                    continue
                class_index = int(class_id)
                class_name = self._class_name(result.names, class_index)
                if class_name != PERSON_CLASS_NAME:
                    continue
                bbox = (
                    int(round(x1)),
                    int(round(y1)),
                    int(round(x2)),
                    int(round(y2)),
                )
                pose_keypoints = self._pose_for_tracked_row(row, pose_data)
                person_tracks.append(
                    PersonTrack(
                        track_id=int(track_id),
                        bbox=bbox,
                        confidence=float(score),
                        class_id=class_index,
                        class_name=class_name,
                        pose_keypoints=pose_keypoints,
                        pose_direction=(
                            None
                            if pose_keypoints is None
                            else estimate_pose_direction(pose_keypoints, bbox)
                        ),
                    )
                )
            output.append(
                BatchedTrackResult(
                    person_tracks=person_tracks,
                    detector_imgsz=detector_imgsz,
                )
            )
        self.last_pose_decode_ms = output_decode_ms
        self.last_tracking_ms = tracking_ms
        self.last_tracking_ms_by_stream = tuple(tracking_ms_by_stream)
        self.last_detection_counts = tuple(detection_counts)
        self.last_tracker_state_counts = tuple(tracker_state_counts)
        return output

    def _pose_data(self, result: object) -> np.ndarray | None:
        if getattr(self, "task", "detect") != "pose":
            return None
        keypoints = getattr(result, "keypoints", None)
        data = getattr(keypoints, "data", None)
        if data is None:
            return None
        return np.asarray(data.detach().cpu().numpy(), dtype=np.float32)

    @staticmethod
    def _pose_for_tracked_row(
        row: np.ndarray,
        pose_data: np.ndarray | None,
    ) -> PoseKeypoints | None:
        if pose_data is None or len(row) < 8:
            return None
        detection_index = int(round(float(row[7])))
        if not 0 <= detection_index < len(pose_data):
            return None
        points = pose_data[detection_index]
        if points.ndim != 2 or points.shape[1] < 2:
            return None
        return tuple(
            (
                float(point[0]),
                float(point[1]),
                float(point[2]) if len(point) >= 3 else 1.0,
            )
            for point in points
        )

    @staticmethod
    def _tracker_has_live_state(tracker: object) -> bool:
        return bool(
            getattr(tracker, "tracked_stracks", ())
            or getattr(tracker, "lost_stracks", ())
        )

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
