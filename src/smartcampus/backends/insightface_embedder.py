from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any
import numpy as np

from . import INSIGHTFACE_BACKEND_ID
from ..config import FaceConfig
from ..logging_config import concise_insightface_startup, preload_onnxruntime
from ..types import FaceObservation, FaceSearchResult
from ..pose import estimate_face_pose
from ..utils import blur_score, brightness_score, pad_bbox_from_landmarks


TRT_CACHE_ENV = "SMARTCAMPUS_TRT_CACHE_DIR"
JETSON_TRT_WORKSPACE_BYTES = 256 * 1024 * 1024


def resolve_face_providers(providers: tuple[str, ...]) -> list[Any]:
    resolved: list[Any] = list(providers)
    gpu_names = {"CUDAExecutionProvider", "TensorrtExecutionProvider"}
    if not gpu_names.intersection(providers):
        return resolved

    try:
        import torch  # noqa: F401
        ort = preload_onnxruntime()

        ort.preload_dlls()
    except Exception:
        pass

    if os.name == "nt":
        try:
            ctypes.WinDLL("cublasLt64_12.dll")
        except OSError:
            return ["CPUExecutionProvider"]

    if "TensorrtExecutionProvider" in providers:
        configured_cache = os.environ.get(TRT_CACHE_ENV, "").strip()
        cache_dir = Path(configured_cache).expanduser() if configured_cache else Path.home() / ".cache" / "smartcampus" / "tensorrt" / "scrfd"
        cache_dir.mkdir(parents=True, exist_ok=True)
        trt_options = {
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(cache_dir),
            "trt_engine_cache_prefix": "smartcampus_scrfd_fp32_mem256_v2",
            "trt_timing_cache_enable": True,
            "trt_timing_cache_path": str(cache_dir),
            # ORT's default is a 1 GiB TensorRT workspace. That transient
            # NvMap allocation can exhaust an 8 GiB Jetson once YOLO, AdaFace,
            # two camera buffers, and Qt are resident even though steady-state
            # inference fits comfortably. SCRFD-10G at 320x320 does not need a
            # workspace that large.
            "trt_max_workspace_size": JETSON_TRT_WORKSPACE_BYTES,
            "trt_auxiliary_streams": 0,
            "trt_context_memory_sharing_enable": True,
        }
        resolved = [
            (provider, trt_options) if provider == "TensorrtExecutionProvider" else provider
            for provider in providers
        ]

    return resolved


class InsightFaceEmbedder:
    backend_name = "insightface"
    backend_id = INSIGHTFACE_BACKEND_ID

    def __init__(
        self,
        det_size: tuple[int, int],
        providers: tuple[str, ...],
        face_config: FaceConfig
    ) -> None:
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise RuntimeError("InsightFace is not installed. Run: pip install -e .[prototype]") from exc

        self.face_config = face_config
        resolved_providers = resolve_face_providers(providers)
        with concise_insightface_startup():
            self.app = FaceAnalysis(name="buffalo_l", providers=resolved_providers)
            self.app.prepare(ctx_id=0, det_size=det_size)
        try:
            active_providers = self.app.models["detection"].session.get_providers()
            if "TensorrtExecutionProvider" in providers and "TensorrtExecutionProvider" not in active_providers:
                print("WARNING: TensorrtExecutionProvider was requested in config, but failed to load.")
                print(f"Active providers are: {active_providers}. SCRFD face detector will run with degraded performance.")
        except Exception:
            pass

    def best_face(self, frame: np.ndarray) -> FaceSearchResult:
        faces = self.app.get(frame)
        if not faces:
            if brightness_score(frame) < 45.0:
                return FaceSearchResult(observation=None, rejection_reason="Track crop too dark for a usable face")
            return FaceSearchResult(observation=None, rejection_reason="No face detected in track crop")

        candidates: list[FaceObservation] = []
        saw_large_face = False
        saw_confident_face = False
        for face in faces:
            x1, y1, x2, y2 = [int(value) for value in face.bbox]
            width = max(0, x2 - x1)
            height = max(0, y2 - y1)
            det_score = float(getattr(face, "det_score", 0.0))
            if width < self.face_config.min_face_size or height < self.face_config.min_face_size:
                continue
            saw_large_face = True
            if det_score < self.face_config.min_det_score:
                continue
            saw_confident_face = True

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            crop_blur = blur_score(crop)
            if crop_blur < self.face_config.min_blur_score:
                continue
            crop_brightness = brightness_score(crop)
            landmarks = np.asarray(getattr(face, "kps", None), dtype=np.float32) if getattr(face, "kps", None) is not None else None
            pad_bbox = None if landmarks is None else pad_bbox_from_landmarks(landmarks, frame.shape[:2])
            pose = estimate_face_pose(
                landmarks,
                frame.shape[:2],
                min(width, height),
                self.face_config.enrollment_pose
            )

            candidates.append(
                FaceObservation(
                    embedding=np.asarray(face.embedding, dtype=np.float32),
                    confidence=det_score,
                    bbox=(x1, y1, x2, y2),
                    blur_score=crop_blur,
                    brightness_score=crop_brightness,
                    crop=crop,
                    pose=pose,
                    pad_bbox=pad_bbox,
                    landmarks=None if landmarks is None else np.asarray(landmarks, dtype=np.float32),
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
