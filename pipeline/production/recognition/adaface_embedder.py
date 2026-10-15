from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import logging
from pathlib import Path
import threading
import time
import tempfile
import urllib.request

import numpy as np
import torch

from pipeline.production.recognition import adaface_backend_id_for_model
from pipeline.production.recognition.adaface_net import build_model
from pipeline.production.config import FaceConfig
from pipeline.production.timing_trace import stage_marker
from pipeline.production.jetson_performance import is_jetson
from pipeline.production.config import DEFAULT_ADAFACE_MODEL_SOURCE
from pipeline.production.types import FaceObservation


# ---------------------------------------------------------------------------
# Intermediate detection result (before AdaFace embedding)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _FaceDetection:
    """Pose-derived native crop and aligned AdaFace input, before embedding."""
    bbox: tuple[int, int, int, int]
    confidence: float
    blur_score: float
    brightness_score: float
    crop: np.ndarray       # raw BGR face crop
    aligned: np.ndarray    # 112x112 aligned BGR crop before model conversion
    pose: object           # FacePose | None
    landmarks: np.ndarray  # source-frame eyes/nose and inferred mouth points
    metrics: dict[str, float | int | None] = field(default_factory=dict)
    source_landmarks: np.ndarray | None = None


ADAFACE_MODEL_URL = "https://huggingface.co/minchul/cvlface_adaface_ir101_webface12m/resolve/main/pretrained_model/model.pt"
DEFAULT_ADAFACE_MODEL_PATH = Path(__file__).resolve().parents[3] / DEFAULT_ADAFACE_MODEL_SOURCE
# The active CVLFace IR101 checkpoints publish ``color_space: RGB``.  Capture,
# OpenCV crops remain BGR; conversion happens once at this
# model boundary so persisted embeddings follow the checkpoint contract.
ADAFACE_INPUT_COLOR_SPACE = "RGB"
# Four aligned crops fit the measured Jetson budget.
JETSON_ADAFACE_MAX_BATCH_SIZE = 4
logger = logging.getLogger(__name__)


def _prepare_adaface_input(aligned_bgrs: list[np.ndarray]) -> torch.Tensor:
    """Build one contiguous uint8 BCHW batch in the checkpoint's color order."""
    batch = np.empty((len(aligned_bgrs), 3, 112, 112), dtype=np.uint8)
    for index, aligned_bgr in enumerate(aligned_bgrs):
        if aligned_bgr.shape != (112, 112, 3) or aligned_bgr.dtype != np.uint8:
            raise ValueError("AdaFace aligned crops must be uint8 BGR 112x112x3")
        if ADAFACE_INPUT_COLOR_SPACE == "RGB":
            batch[index, 0] = aligned_bgr[:, :, 2]
            batch[index, 1] = aligned_bgr[:, :, 1]
            batch[index, 2] = aligned_bgr[:, :, 0]
        elif ADAFACE_INPUT_COLOR_SPACE == "BGR":
            batch[index, 0] = aligned_bgr[:, :, 0]
            batch[index, 1] = aligned_bgr[:, :, 1]
            batch[index, 2] = aligned_bgr[:, :, 2]
        else:
            raise RuntimeError(
                f"Unsupported AdaFace input color space: {ADAFACE_INPUT_COLOR_SPACE}"
            )
    return torch.from_numpy(batch)


class AdaFaceEmbedder:
    backend_name = "adaface"

    def __init__(
        self,
        model_path: str | None,
        face_config: FaceConfig,
        engine_path: str | None = None,
        require_tensorrt: bool = False,
        shared_embedding_source: "AdaFaceEmbedder | None" = None,
    ) -> None:
        self.face_config = face_config
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.max_embedding_batch_size = (
            JETSON_ADAFACE_MAX_BATCH_SIZE
            if self.device.type == "cuda" and is_jetson()
            else None
        )
        self._owns_model = shared_embedding_source is None
        if shared_embedding_source is None:
            self.model_path = self._ensure_model_file(model_path)
            self.backend_id = adaface_backend_id_for_model(self.model_path)
            self._tensorrt_runner = None
            if engine_path:
                try:
                    from pipeline.production.recognition.adaface_tensorrt import TensorRTAdaFaceRunner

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
            # AdaFace uses ready batches from B1 through B4 on the Jetson. Reuse
            # one normalized CUDA input tensor per shape so the allocator does
            # not create and discard a copy for every face check.
            self._cuda_input_buffers: dict[tuple[int, ...], torch.Tensor] = {}
            self.batch_seconds: dict[int, float] = {}
            if self._model_executor is not None:
                self._warm_up_cuda_model()
        else:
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


    def embed_detection(self, det: _FaceDetection) -> FaceObservation:
        """Compute an AdaFace embedding from an aligned pose crop."""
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


    def _ensure_model_file(self, model_path: str | None) -> Path:
        if model_path is None:
            target = DEFAULT_ADAFACE_MODEL_PATH
        else:
            target = Path(model_path)
            if not target.is_absolute():
                target = (Path(__file__).resolve().parents[3] / target).resolve()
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


    def _forward_model(self, model_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a prepared RGB/BGR model batch on the persistent CUDA thread."""
        def _run() -> tuple[torch.Tensor, torch.Tensor]:
            timeline: dict[str, dict[str, object]] | None = (
                {} if bool(getattr(self, "forensic_trace_enabled", False)) else None
            )

            def mark(name: str) -> None:
                if timeline is not None:
                    timeline[name] = stage_marker(scheduler_detail=True)

            mark("owner_start")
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
        embedding, norm = self._forward_model(_prepare_adaface_input([aligned_bgr]))
        return embedding.squeeze(0).numpy(), float(norm.squeeze().item())

    def _encode_batch_once(self, aligned_bgrs: list[np.ndarray]) -> tuple[list[np.ndarray], list[float]]:
        result, norms = self._forward_model(_prepare_adaface_input(aligned_bgrs))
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

        Accepts already aligned pose crops, preserving their source evidence.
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
