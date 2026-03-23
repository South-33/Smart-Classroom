from __future__ import annotations

import numpy as np

from ..types import PersonTrack


class UltralyticsTrackerBackend:
    def __init__(self, model_name: str, tracker_name: str, confidence: float) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Ultralytics is not installed. Run: pip install -e .[prototype]") from exc

        self.model = YOLO(model_name)
        self.tracker_name = tracker_name
        self.confidence = confidence

    def track(self, frame: np.ndarray) -> list[PersonTrack]:
        results = self.model.track(
            frame,
            persist=True,
            tracker=self.tracker_name,
            classes=[0],
            conf=self.confidence,
            verbose=False
        )
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or boxes.id is None:
            return []

        xyxy = boxes.xyxy.cpu().numpy().astype(int)
        confidences = boxes.conf.cpu().numpy()
        track_ids = boxes.id.int().cpu().tolist()

        output: list[PersonTrack] = []
        for bbox, score, track_id in zip(xyxy, confidences, track_ids, strict=True):
            x1, y1, x2, y2 = bbox.tolist()
            output.append(
                PersonTrack(
                    track_id=int(track_id),
                    bbox=(x1, y1, x2, y2),
                    confidence=float(score)
                )
            )
        return output
