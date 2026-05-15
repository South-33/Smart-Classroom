from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import OPENCV_SFACE_BACKEND_ID
from ..config import FaceConfig
from ..types import FaceObservation, FaceSearchResult
from ..pose import estimate_face_pose
from ..utils import blur_score, brightness_score, clamp_box, pad_bbox_from_landmarks


class OpenCvSFaceEmbedder:
    backend_name = "opencv_sface"
    backend_id = OPENCV_SFACE_BACKEND_ID

    def __init__(
        self,
        detector_model: str | None,
        recognizer_model: str | None,
        face_config: FaceConfig
    ) -> None:
        if not hasattr(cv2, "FaceDetectorYN_create") or not hasattr(cv2, "FaceRecognizerSF_create"):
            raise RuntimeError("This OpenCV build does not expose FaceDetectorYN/FaceRecognizerSF")
        if detector_model is None or recognizer_model is None:
            raise RuntimeError("OpenCV SFace requires detector and recognizer model paths")

        detector_path = Path(detector_model)
        recognizer_path = Path(recognizer_model)
        if not detector_path.exists():
            raise RuntimeError(f"OpenCV YuNet detector model not found: {detector_path}")
        if not recognizer_path.exists():
            raise RuntimeError(f"OpenCV SFace recognizer model not found: {recognizer_path}")

        self.face_config = face_config
        self.detector = cv2.FaceDetectorYN_create(str(detector_path), "", (320, 320))
        self.recognizer = cv2.FaceRecognizerSF_create(str(recognizer_path), "")

    def best_face(self, frame: np.ndarray) -> FaceSearchResult:
        frame_height, frame_width = frame.shape[:2]
        self.detector.setInputSize((frame_width, frame_height))
        _ok, faces = self.detector.detect(frame)
        if faces is None or len(faces) == 0:
            if brightness_score(frame) < 45.0:
                return FaceSearchResult(observation=None, rejection_reason="Track crop too dark for a usable face")
            return FaceSearchResult(observation=None, rejection_reason="No face detected in track crop")

        candidates: list[FaceObservation] = []
        saw_large_face = False
        saw_confident_face = False
        for face in faces:
            det_score = float(face[-1])
            x, y, width, height = [int(round(value)) for value in face[:4]]
            if width < self.face_config.min_face_size or height < self.face_config.min_face_size:
                continue
            saw_large_face = True
            if det_score < self.face_config.min_det_score:
                continue
            saw_confident_face = True

            x1, y1, x2, y2 = clamp_box((x, y, x + width, y + height), frame_width, frame_height)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            crop_blur = blur_score(crop)
            if crop_blur < self.face_config.min_blur_score:
                continue
            crop_brightness = brightness_score(crop)
            landmarks = np.asarray(face[4:14], dtype=np.float32).reshape(5, 2)
            pad_bbox = pad_bbox_from_landmarks(landmarks, frame.shape[:2])
            pose = estimate_face_pose(
                landmarks,
                frame.shape[:2],
                min(x2 - x1, y2 - y1),
                self.face_config.enrollment_pose
            )

            aligned = self.recognizer.alignCrop(frame, face)
            embedding = np.asarray(self.recognizer.feature(aligned), dtype=np.float32).reshape(-1)
            candidates.append(
                FaceObservation(
                    embedding=embedding,
                    confidence=det_score,
                    bbox=(x1, y1, x2, y2),
                    blur_score=crop_blur,
                    brightness_score=crop_brightness,
                    crop=crop,
                    pose=pose,
                    pad_bbox=pad_bbox,
                    landmarks=np.asarray(landmarks, dtype=np.float32),
                )
            )

        if not candidates:
            if not saw_large_face:
                return FaceSearchResult(observation=None, rejection_reason="Face too small")
            if not saw_confident_face:
                if brightness_score(frame) < 55.0:
                    return FaceSearchResult(observation=None, rejection_reason="Track crop too dark for a usable face")
                return FaceSearchResult(observation=None, rejection_reason="Face confidence below minimum")
            return FaceSearchResult(observation=None, rejection_reason="Face too blurry")

        return FaceSearchResult(
            observation=max(candidates, key=lambda item: (item.confidence, item.blur_score)),
            rejection_reason=None
        )
