from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import threading
import time
import tempfile
from typing import Any
import urllib.request

import cv2
import numpy as np
import torch

from . import adaface_backend_id_for_model
from .detection import FaceDetection
from .adaface_net import build_model
from .scrfd_batched import (
    BatchedScrfdDetector,
    PreparedScrfdBatch,
    configured_scrfd_batch_limit,
    verified_scrfd_batch_model,
)
from .scrfd_runtime import resolve_face_providers
from ..config import FaceConfig
from ..timing_trace import stage_marker
from ..jetson_performance import is_jetson
from ..logging_config import concise_insightface_startup
from ..pipeline_contract import CANONICAL_ADAFACE_MODEL_SOURCE
from ..person.pose import estimate_face_pose
from ..types import FaceObservation, FaceSearchResult
from ..utils import blur_score, brightness_score, clamp_box


# ---------------------------------------------------------------------------
# Intermediate detection result (before AdaFace embedding)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _FaceDetection:
    """Internal: SCRFD detection result before AdaFace embedding.

    Produced by AdaFaceEmbedder.detect_best(); consumed by embed_detection().
    Carries the aligned 112x112 crop so AdaFace can be called separately
    without re-running SCRFD.
    bbox: crop-relative face coordinates (not full-frame).
    """
    bbox: tuple[int, int, int, int]
    confidence: float
    blur_score: float
    brightness_score: float
    crop: np.ndarray       # raw BGR face crop
    aligned: np.ndarray    # 112x112 aligned BGR crop before model conversion
    pose: object           # FacePose | None
    landmarks: np.ndarray  # crop-relative 5-point landmarks


ADAFACE_MODEL_URL = "https://huggingface.co/minchul/cvlface_adaface_ir101_webface12m/resolve/main/pretrained_model/model.pt"
DEFAULT_ADAFACE_MODEL_PATH = Path(__file__).resolve().parents[4] / CANONICAL_ADAFACE_MODEL_SOURCE
ADAFACE_ALIGNMENT_PADDING_RATIO = 0.00
# The active CVLFace IR101 checkpoints publish ``color_space: RGB``.  Capture,
# SCRFD, and OpenCV quality code remain BGR; conversion happens once at this
# model boundary so persisted embeddings follow the checkpoint contract.
ADAFACE_INPUT_COLOR_SPACE = "RGB"
_ARCFACE_REFERENCE_POINTS = np.asarray(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041]
    ],
    dtype=np.float32
)
_ALIGNMENT_OUTPUT_CENTER = np.asarray([56.0, 56.0], dtype=np.float32)
# Four face crops fit comfortably in the validated Jetson unified-memory
# budget and avoid serializing heavy multi-person scenes into serial batch-2 calls.
# Keep the environment override for rollback and controlled hardware probes.
JETSON_ADAFACE_MAX_BATCH_SIZE = 4
ADAFACE_MAX_BATCH_ENV = "SMARTCAMPUS_ADAFACE_MAX_BATCH_SIZE"
logger = logging.getLogger(__name__)


def _embedding_batch_limit(device: torch.device) -> int | None:
    configured = os.environ.get(ADAFACE_MAX_BATCH_ENV)
    if configured is not None:
        value = int(configured)
        return None if value <= 0 else value
    if device.type == "cuda" and is_jetson():
        return JETSON_ADAFACE_MAX_BATCH_SIZE
    return None


def _prepare_adaface_input(cpu_batch: torch.Tensor) -> torch.Tensor:
    """Convert a uint8 capture batch to the active checkpoint's color order."""
    if ADAFACE_INPUT_COLOR_SPACE == "RGB":
        return cpu_batch[:, [2, 1, 0], :, :].contiguous()
    if ADAFACE_INPUT_COLOR_SPACE == "BGR":
        return cpu_batch.contiguous()
    raise RuntimeError(f"Unsupported AdaFace input color space: {ADAFACE_INPUT_COLOR_SPACE}")


class AdaFaceEmbedder:
    backend_name = "adaface"

    def __init__(
        self,
        det_size: tuple[int, int],
        providers: tuple[str, ...],
        model_path: str | None,
        face_config: FaceConfig,
        engine_path: str | None = None,
        require_tensorrt: bool = False,
        shared_embedding_source: "AdaFaceEmbedder | None" = None,
        detection_enabled: bool = True,
    ) -> None:
        self.face_config = face_config
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.max_embedding_batch_size = _embedding_batch_limit(self.device)
        self.max_detection_batch_size = 1
        self.detector = None
        self._detector_lock = threading.RLock()
        self._owns_model = shared_embedding_source is None
        if shared_embedding_source is None:
            if detection_enabled:
                batch_model = verified_scrfd_batch_model() if is_jetson() else None
                if batch_model is not None:
                    self.max_detection_batch_size = configured_scrfd_batch_limit()
                    self.detector = BatchedScrfdDetector(
                        batch_model,
                        providers=providers,
                        max_batch_size=self.max_detection_batch_size,
                    )
                    logger.info(
                        "Using verified dynamic-batch SCRFD detector through B%d",
                        self.max_detection_batch_size,
                    )
                else:
                    try:
                        from insightface.app import FaceAnalysis
                    except ImportError as exc:
                        raise RuntimeError("SCRFD diagnostics require InsightFace; production uses pose crops.") from exc

                    resolved_providers = resolve_face_providers(providers)
                    with concise_insightface_startup():
                        self.detector = FaceAnalysis(
                            name="buffalo_l",
                            providers=resolved_providers,
                            allowed_modules=["detection"],
                        )
                        self.detector.prepare(ctx_id=0, det_size=det_size)
                # SCRFD/TensorRT can defer its largest workspace allocation until
                # the first real face arrives.  Allocate it during startup when
                # SCRFD is actually part of this runtime.
                self._warm_up_face_detector(det_size)
                try:
                    active_providers = self.detector.models["detection"].session.get_providers()
                    if "TensorrtExecutionProvider" in providers and "TensorrtExecutionProvider" not in active_providers:
                        print("WARNING: TensorrtExecutionProvider was requested in config, but failed to load.")
                        print(f"Active providers are: {active_providers}. SCRFD face detector will run with degraded performance.")
                except Exception:
                    pass
            self.model_path = self._ensure_model_file(model_path)
            self.backend_id = adaface_backend_id_for_model(self.model_path)
            self._tensorrt_runner = None
            if engine_path:
                try:
                    from .adaface_tensorrt import TensorRTAdaFaceRunner

                    self._tensorrt_runner = TensorRTAdaFaceRunner(
                        engine_path,
                        self.model_path,
                    )
                except Exception as exc:
                    if require_tensorrt:
                        raise RuntimeError(
                            "AdaFace TensorRT is required for this runtime, but the "
                            f"engine could not be initialized: {engine_path}"
                        ) from exc
                    logger.exception(
                        "AdaFace TensorRT engine unavailable; falling back to PyTorch"
                    )
            elif require_tensorrt:
                raise RuntimeError(
                    "AdaFace TensorRT is required for this runtime, but no engine "
                    "path was provided"
                )
            self.model = (
                None
                if self._tensorrt_runner is not None
                else self._load_model(self.model_path)
            )
            self.embedding_runtime = (
                self._tensorrt_runner.runtime_name
                if self._tensorrt_runner is not None
                else f"pytorch/{torch.__version__}"
            )
            self._model_lock = threading.RLock()
            self.forensic_trace_enabled = False
            self.last_model_timeline: dict[str, dict[str, object]] | None = None
            # CUDA libraries keep handles/workspaces per host thread. Running
            # one shared model from either downstream camera worker can create
            # a second late cuBLAS workspace after Jetson memory is already
            # full. Keep every AdaFace forward on one persistent host thread.
            self._model_executor = (
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="AdaFaceCuda")
                if self.device.type == "cuda"
                else None
            )
            # AdaFace is called with only batch 1 or 4 on the Jetson. Reuse
            # one normalized CUDA input tensor per shape so the allocator does
            # not create and discard a copy for every face check.
            self._cuda_input_buffers: dict[tuple[int, ...], torch.Tensor] = {}
            self.batch_seconds: dict[int, float] = {}
            if self._model_executor is not None:
                self._warm_up_cuda_model()
        else:
            if detection_enabled:
                self.detector = shared_embedding_source.detector
                self._detector_lock = shared_embedding_source._detector_lock
                self.max_detection_batch_size = getattr(
                    shared_embedding_source,
                    "max_detection_batch_size",
                    1,
                )
            self.model_path = shared_embedding_source.model_path
            self.backend_id = getattr(shared_embedding_source, "backend_id", None)
            if self.backend_id is None:
                self.backend_id = adaface_backend_id_for_model(self.model_path)
            self.model = shared_embedding_source.model
            self._tensorrt_runner = getattr(
                shared_embedding_source,
                "_tensorrt_runner",
                None,
            )
            if require_tensorrt and self._tensorrt_runner is None:
                raise RuntimeError(
                    "AdaFace TensorRT is required for this runtime, but the shared "
                    "embedding source is not using TensorRT"
                )
            self.embedding_runtime = getattr(
                shared_embedding_source,
                "embedding_runtime",
                f"pytorch/{torch.__version__}",
            )
            self._model_lock = shared_embedding_source._model_lock
            self.forensic_trace_enabled = False
            self.last_model_timeline = None
            self._model_executor = shared_embedding_source._model_executor
            self.batch_seconds = shared_embedding_source.batch_seconds
            self._cuda_input_buffers = getattr(
                shared_embedding_source,
                "_cuda_input_buffers",
                {},
            )

    def set_forensic_trace(self, enabled: bool) -> None:
        self.forensic_trace_enabled = bool(enabled)

    def close(self) -> None:
        """Release the host worker owned by a standalone embedder."""
        executor = self._model_executor
        if not self._owns_model or executor is None:
            return
        self._model_executor = None
        executor.shutdown(wait=True, cancel_futures=True)
        self._cuda_input_buffers = {}
        tensorrt_runner = getattr(self, "_tensorrt_runner", None)
        if tensorrt_runner is not None:
            tensorrt_runner.close()
            self._tensorrt_runner = None

    def _warm_up_cuda_model(self) -> None:
        """Create CUDA library state before long-running capture claims memory."""
        batch_sizes = (
            set(range(1, self.max_embedding_batch_size + 1))
            if self.max_embedding_batch_size is not None
            else {1}
        )
        for batch_size in sorted(batch_sizes):
            dummy = torch.zeros((batch_size, 3, 112, 112), dtype=torch.uint8)
            self._forward_model(dummy)
            durations = []
            for _ in range(2):
                started = time.monotonic()
                self._forward_model(dummy)
                durations.append(time.monotonic() - started)
            self.batch_seconds[batch_size] = max(durations)
        logger.info(
            "AdaFace CUDA owner warmed for batch sizes %s",
            ", ".join(str(value) for value in sorted(batch_sizes)),
        )

    def _warm_up_face_detector(self, det_size: tuple[int, int]) -> None:
        """Materialize SCRFD provider workspaces before capture starts."""

        width, height = (max(32, int(value)) for value in det_size)
        warmup_frame = np.zeros((height, width, 3), dtype=np.uint8)
        with self._detector_lock:
            batch_getter = getattr(self.detector, "get_batch", None)
            if callable(batch_getter) and self.max_detection_batch_size > 1:
                warm_sizes = {1, self.max_detection_batch_size}
                if self.max_detection_batch_size >= 3:
                    warm_sizes.add(3)
                for batch_size in sorted(warm_sizes):
                    batch_getter([warmup_frame] * batch_size)
            else:
                self.detector.get(warmup_frame)
        logger.info(
            "SCRFD face detector warmed at %sx%s through B%d",
            width,
            height,
            self.max_detection_batch_size,
        )

    def _require_detector(self) -> Any:
        if self.detector is None:
            raise RuntimeError("This AdaFace runtime was created without a face detector")
        return self.detector


    def detect_best(
        self, frame: np.ndarray
    ) -> tuple[_FaceDetection | None, str | None]:
        """Run SCRFD + quality gates; return the best face WITHOUT embedding.

        This is the fast first stage of the two-step pipeline API:
            detection, rejection = embedder.detect_best(crop)
            if detection is None: ...  # propagate rejection
            observation = embedder.embed_detection(detection)  # GPU: AdaFace

        Returns (detection, None) on success or (None, rejection_reason) on failure.
        """
        detector = self._require_detector()
        with self._detector_lock:
            faces = detector.get(frame)
        return self._best_detection_from_faces(frame, faces)

    def detect_best_batch(
        self,
        frames: list[np.ndarray],
    ) -> list[tuple[_FaceDetection | None, str | None]]:
        """Run a true SCRFD batch when the verified dynamic detector is active."""
        if not frames:
            return []
        if len(frames) > self.max_detection_batch_size:
            raise ValueError(
                f"SCRFD batch {len(frames)} exceeds maximum {self.max_detection_batch_size}"
            )
        detector = self._require_detector()
        prepare = getattr(detector, "prepare_batch", None)
        if not callable(prepare):
            return [self.detect_best(frame) for frame in frames]
        prepared = prepare(frames)
        return self.detect_prepared_batch(frames, prepared)

    def prepare_detection_batch(self, frames: list[np.ndarray]) -> PreparedScrfdBatch:
        """CPU-only SCRFD preparation, safe to execute outside the GPU queue."""
        detector = self._require_detector()
        prepare = getattr(detector, "prepare_batch", None)
        if not callable(prepare):
            raise RuntimeError("The active SCRFD detector does not support true batching")
        return prepare(frames)

    def detect_prepared_batch(
        self,
        frames: list[np.ndarray],
        prepared: PreparedScrfdBatch,
    ) -> list[tuple[_FaceDetection | None, str | None]]:
        outputs = self.forward_prepared_detection_batch(prepared)
        return self.finish_prepared_detection_batch(frames, prepared, outputs)

    def forward_prepared_detection_batch(
        self,
        prepared: PreparedScrfdBatch,
    ) -> list[np.ndarray]:
        detector = self._require_detector()
        detector_call = getattr(detector, "forward_prepared", None)
        if not callable(detector_call):
            raise RuntimeError("The active SCRFD detector does not support prepared batching")
        with self._detector_lock:
            return detector_call(prepared)

    def finish_prepared_detection_batch(
        self,
        frames: list[np.ndarray],
        prepared: PreparedScrfdBatch,
        outputs: list[np.ndarray],
    ) -> list[tuple[_FaceDetection | None, str | None]]:
        detector = self._require_detector()
        decoder = getattr(detector, "decode_prepared_batch", None)
        if not callable(decoder):
            raise RuntimeError("The active SCRFD detector does not support prepared batching")
        with self._detector_lock:
            face_batches = decoder(frames, prepared, outputs)
        return [
            self._best_detection_from_faces(frame, faces)
            for frame, faces in zip(frames, face_batches, strict=True)
        ]

    def _best_detection_from_faces(
        self,
        frame: np.ndarray,
        faces: list[Any],
    ) -> tuple[_FaceDetection | None, str | None]:
        if not faces:
            if brightness_score(frame) < 45.0:
                return None, "Track crop too dark for a usable face"
            return None, "No face detected in track crop"

        frame_height, frame_width = frame.shape[:2]
        best: _FaceDetection | None = None
        best_key: tuple[float, float] = (-1.0, -1.0)
        saw_large_face = False
        saw_confident_face = False

        for face in faces:
            det_score = float(getattr(face, "det_score", 0.0))
            x1, y1, x2, y2 = [int(round(v)) for v in getattr(face, "bbox", (0, 0, 0, 0))]
            x1, y1, x2, y2 = clamp_box((x1, y1, x2, y2), frame_width, frame_height)
            width = max(0, x2 - x1)
            height = max(0, y2 - y1)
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
            landmarks = (
                np.asarray(getattr(face, "kps", None), dtype=np.float32)
                if getattr(face, "kps", None) is not None else None
            )
            aligned = None if landmarks is None else self._align_face(frame, landmarks)
            if aligned is None:
                continue
            pose = estimate_face_pose(
                landmarks, frame.shape[:2], min(width, height), self.face_config.enrollment_pose
            )
            key = (det_score, crop_blur)
            if best is None or key > best_key:
                best = _FaceDetection(
                    bbox=(x1, y1, x2, y2),
                    confidence=det_score,
                    blur_score=crop_blur,
                    brightness_score=crop_brightness,
                    crop=crop,
                    aligned=aligned,
                    pose=pose,
                    landmarks=np.asarray(landmarks, dtype=np.float32),
                )
                best_key = key

        if best is None:
            if not saw_large_face:
                return None, "Face too small"
            if not saw_confident_face:
                if brightness_score(frame) < 55.0:
                    return None, "Track crop too dark for a usable face"
                return None, "Face confidence below minimum"
            return None, "Face too blurry"

        return best, None

    def materialize_detection(
        self,
        frame: np.ndarray,
        detection: FaceDetection,
    ) -> tuple[_FaceDetection | None, str | None]:
        """Turn detector-only geometry into one AdaFace-ready candidate.

        This is the detector-independent seam between face acquisition and
        recognition. YuNet, SCRFD, or another detector may own geometry; the
        AdaFace owner keeps crop quality, alignment, and embedding input rules.
        """

        frame_height, frame_width = frame.shape[:2]
        x1, y1, x2, y2 = clamp_box(detection.bbox, frame_width, frame_height)
        width = max(0, x2 - x1)
        height = max(0, y2 - y1)
        if width < self.face_config.min_face_size or height < self.face_config.min_face_size:
            return None, "Face too small"
        if detection.score < self.face_config.min_det_score:
            if brightness_score(frame) < 55.0:
                return None, "Track crop too dark for a usable face"
            return None, "Face confidence below minimum"

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None, "Face crop unavailable"
        crop_blur = blur_score(crop)
        if crop_blur < self.face_config.min_blur_score:
            return None, "Face too blurry"
        crop_brightness = brightness_score(crop)
        landmarks = np.asarray(detection.landmarks, dtype=np.float32).reshape(5, 2)
        aligned = self._align_face(frame, landmarks)
        if aligned is None:
            return None, "Face landmarks could not be aligned"
        pose = estimate_face_pose(
            landmarks,
            frame.shape[:2],
            min(width, height),
            self.face_config.enrollment_pose,
        )
        return (
            _FaceDetection(
                bbox=(x1, y1, x2, y2),
                confidence=float(detection.score),
                blur_score=float(crop_blur),
                brightness_score=float(crop_brightness),
                crop=crop,
                aligned=aligned,
                pose=pose,
                landmarks=landmarks,
            ),
            None,
        )

    def embed_detection(self, det: _FaceDetection) -> FaceObservation:
        """Compute an AdaFace embedding from an existing SCRFD detection."""
        embedding, embedding_norm = self._encode(det.aligned)
        return FaceObservation(
            embedding=embedding,
            confidence=det.confidence,
            bbox=det.bbox,
            blur_score=det.blur_score,
            brightness_score=det.brightness_score,
            crop=det.crop,
            pose=det.pose,
            landmarks=np.asarray(det.landmarks, dtype=np.float32),
            embedding_norm=embedding_norm,
        )

    def best_face(self, frame: np.ndarray) -> FaceSearchResult:
        """Run SCRFD and AdaFace in one call for archived replay tooling."""
        det, rejection = self.detect_best(frame)
        if det is None:
            return FaceSearchResult(observation=None, rejection_reason=rejection)
        return FaceSearchResult(observation=self.embed_detection(det), rejection_reason=None)

    def _ensure_model_file(self, model_path: str | None) -> Path:
        if model_path is None:
            target = DEFAULT_ADAFACE_MODEL_PATH
        else:
            target = Path(model_path)
            if not target.is_absolute():
                target = (Path(__file__).resolve().parents[4] / target).resolve()
        if target.exists():
            return target

        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".download", delete=False) as temp_file:
            temp_path = Path(temp_file.name)
        try:
            urllib.request.urlretrieve(ADAFACE_MODEL_URL, temp_path)
            temp_path.replace(target)
        except Exception as exc:
            temp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Unable to download the official AdaFace IR101 checkpoint to {target}. "
                "Set model.adaface_model_path to a local copy if offline."
            ) from exc
        return target

    def _load_model(self, model_path: Path):
        model = build_model("ir_101")
        state_dict = torch.load(model_path, map_location="cpu")
        if not isinstance(state_dict, dict):
            raise RuntimeError(f"AdaFace checkpoint at {model_path} is not a state dict")

        model_state = {key[4:]: value for key, value in state_dict.items() if key.startswith("net.")}
        if not model_state:
            model_state = {key[6:]: value for key, value in state_dict.items() if key.startswith("model.")}
        if not model_state:
            model_state = state_dict

        missing, unexpected = model.load_state_dict(model_state, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"AdaFace checkpoint at {model_path} did not match the expected IR101 architecture "
                f"(missing={len(missing)}, unexpected={len(unexpected)})"
            )
        model.eval()
        model = model.to(self.device)
        return model

    def _align_face(self, frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray | None:
        points = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
        if points.shape[0] < 5:
            return None
        target_points = _alignment_reference_points_with_padding(ADAFACE_ALIGNMENT_PADDING_RATIO)
        transform, _ = cv2.estimateAffinePartial2D(points[:5], target_points, method=cv2.LMEDS)
        if transform is None:
            return None
        return cv2.warpAffine(frame, transform, (112, 112), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    def _forward_model(self, cpu_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a model forward on the embedder's single persistent CUDA thread."""
        def _run() -> tuple[torch.Tensor, torch.Tensor]:
            timeline: dict[str, dict[str, object]] | None = (
                {} if bool(getattr(self, "forensic_trace_enabled", False)) else None
            )

            def mark(name: str) -> None:
                if timeline is not None:
                    timeline[name] = stage_marker(scheduler_detail=True)

            mark("owner_start")
            model_input = _prepare_adaface_input(cpu_batch)
            mark("input_ready")
            tensorrt_runner = getattr(self, "_tensorrt_runner", None)
            if tensorrt_runner is not None:
                mark("inference_start")
                with self._model_lock:
                    embeddings, norms = tensorrt_runner.forward(model_input)
                mark("inference_end")
            else:
                if self.device.type == "cuda":
                    shape = tuple(int(value) for value in model_input.shape)
                    batch = self._cuda_input_buffers.get(shape)
                    if batch is None:
                        batch = torch.empty(shape, device=self.device, dtype=torch.float32)
                        self._cuda_input_buffers[shape] = batch
                    batch.copy_(model_input)
                    batch.div_(255.0).sub_(0.5).div_(0.5)
                else:
                    batch = model_input.to(device=self.device, dtype=torch.float32)
                    batch = (batch / 255.0 - 0.5) / 0.5
                mark("inference_start")
                use_autocast = self.device.type == "cuda" and not is_jetson()
                with self._model_lock:
                    with torch.inference_mode():
                        with torch.autocast("cuda", enabled=use_autocast):
                            assert self.model is not None
                            embeddings, norms = self.model(batch)
                mark("inference_end")
            # Complete the device-to-host transfer on the same CUDA owner
            # thread before returning to either camera worker.
            result = embeddings.detach().cpu().float(), norms.detach().cpu().float()
            mark("owner_end")
            self.last_model_timeline = timeline
            return result

        if self._model_executor is None:
            return _run()
        return self._model_executor.submit(_run).result()

    def _encode(self, aligned_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        tensor = torch.from_numpy(aligned_bgr.transpose(2, 0, 1)).unsqueeze(0)
        embedding, norm = self._forward_model(tensor)
        return embedding.squeeze(0).numpy(), float(norm.squeeze().item())

    def _encode_batch_once(self, aligned_bgrs: list[np.ndarray]) -> tuple[list[np.ndarray], list[float]]:
        batch = torch.stack([
            torch.from_numpy(bgr.transpose(2, 0, 1))
            for bgr in aligned_bgrs
        ])
        result, norms = self._forward_model(batch)
        norm_result = norms.reshape(-1)
        return [result[i].numpy() for i in range(result.shape[0])], [float(norm_result[i].item()) for i in range(norm_result.shape[0])]

    def _encode_batch(self, aligned_bgrs: list[np.ndarray]) -> tuple[list[np.ndarray], list[float]]:
        """Batch-encode crops, chunking large Jetson batches to bound unified-memory peaks."""
        limit = self.max_embedding_batch_size
        if limit is None or len(aligned_bgrs) <= limit:
            return self._encode_batch_once(aligned_bgrs)

        logger.info("Chunking AdaFace batch of %d faces at %d per call", len(aligned_bgrs), limit)
        embeddings: list[np.ndarray] = []
        norms: list[float] = []
        for start in range(0, len(aligned_bgrs), limit):
            chunk_embeddings, chunk_norms = self._encode_batch_once(aligned_bgrs[start:start + limit])
            embeddings.extend(chunk_embeddings)
            norms.extend(chunk_norms)
        return embeddings, norms

    def embed_detections_batch(self, dets: list[_FaceDetection]) -> list[FaceObservation]:
        """Embed a list of pre-detected faces in a single GPU call.

        Accepts the opaque _FaceDetection objects returned by detect_best().
        Returns one FaceObservation per detection, in the same order.
        """
        if not dets:
            return []
        embeddings, embedding_norms = self._encode_batch([det.aligned for det in dets])
        return [
            FaceObservation(
                embedding=emb,
                confidence=det.confidence,
                bbox=det.bbox,
                blur_score=det.blur_score,
                brightness_score=det.brightness_score,
                crop=det.crop,
                pose=det.pose,
                landmarks=np.asarray(det.landmarks, dtype=np.float32),
                embedding_norm=embedding_norm,
            )
            for det, emb, embedding_norm in zip(dets, embeddings, embedding_norms)
        ]


def _alignment_reference_points_with_padding(padding_ratio: float) -> np.ndarray:
    scale = max(0.6, min(1.0, 1.0 - padding_ratio))
    return _ALIGNMENT_OUTPUT_CENTER + ((_ARCFACE_REFERENCE_POINTS - _ALIGNMENT_OUTPUT_CENTER) * scale)
