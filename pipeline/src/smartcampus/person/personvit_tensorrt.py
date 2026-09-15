"""Shared bounded TensorRT PersonViT body-ReID runner."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch

PERSONVIT_TENSORRT_SCHEMA = 1
PERSONVIT_MAX_BATCH = 8
PERSONVIT_MODEL_SHA256 = "2349528f4c97d519a80f99ff4d8950993de7f2e37801d4c3bc8a445448b37d23"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def engine_manifest_path(engine_path: str | Path) -> Path:
    engine = Path(engine_path)
    return engine.with_suffix(engine.suffix + ".json")


def validate_engine_manifest(
    manifest: dict[str, Any],
    *,
    model_path: str | Path,
    engine_path: str | Path,
    tensorrt_version: str,
) -> None:
    expected = {
        "schema_version": PERSONVIT_TENSORRT_SCHEMA,
        "architecture": "personvit_vits16_ain_unified_aug_n",
        "precision": "fp16",
        "input_color_space": "RGB",
        "input_shape": [3, 256, 128],
        "embedding_size": 384,
        "maximum_batch_size": PERSONVIT_MAX_BATCH,
    }
    for name, value in expected.items():
        if manifest.get(name) != value:
            raise RuntimeError(f"PersonViT TensorRT manifest has invalid {name}")
    model_sha = _sha256(Path(model_path))
    if model_sha != PERSONVIT_MODEL_SHA256:
        raise RuntimeError("Active PersonViT ONNX is not the frozen production model")
    if manifest.get("model_sha256") != model_sha:
        raise RuntimeError("PersonViT TensorRT engine does not match the ONNX model")
    engine = Path(engine_path)
    if manifest.get("engine_sha256") != _sha256(engine):
        raise RuntimeError("PersonViT TensorRT engine hash does not match its manifest")
    if int(manifest.get("engine_bytes") or -1) != engine.stat().st_size:
        raise RuntimeError("PersonViT TensorRT engine size does not match its manifest")
    built_version = str(manifest.get("tensorrt_version") or "")
    if built_version.split(".")[:2] != str(tensorrt_version).split(".")[:2]:
        raise RuntimeError("PersonViT TensorRT engine was built by an incompatible TensorRT version")


class TensorRTPersonViT:
    """Run at most eight person crops in one private CUDA stream."""

    input_height = 256
    input_width = 128

    def __init__(self, engine_path: str | Path, model_path: str | Path) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("PersonViT TensorRT requires CUDA")
        try:
            import tensorrt as trt
        except ImportError as exc:  # pragma: no cover - Jetson only
            raise RuntimeError("TensorRT Python bindings are unavailable") from exc
        self.engine_path = Path(engine_path).expanduser().resolve()
        self.model_path = Path(model_path).expanduser().resolve()
        manifest_path = engine_manifest_path(self.engine_path)
        if not self.engine_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError("PersonViT TensorRT engine or manifest is missing")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_engine_manifest(
            manifest,
            model_path=self.model_path,
            engine_path=self.engine_path,
            tensorrt_version=trt.__version__,
        )
        logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(logger)
        self._engine = self._runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if self._engine is None:
            raise RuntimeError("PersonViT TensorRT engine could not be deserialized")
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError("PersonViT TensorRT context could not be created")
        tensor_names = {
            self._engine.get_tensor_name(index)
            for index in range(self._engine.num_io_tensors)
        }
        for name in ("images", "embeddings"):
            if name not in tensor_names:
                raise RuntimeError(f"PersonViT TensorRT engine is missing tensor {name}")
            if self._engine.get_tensor_dtype(name) != trt.float32:
                raise RuntimeError(f"PersonViT TensorRT tensor {name} must expose float32 I/O")
        self._stream = torch.cuda.Stream()
        self._buffers: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.runtime_name = f"tensorrt-fp16/{trt.__version__}"
        self.last_inference_ms = 0.0
        self.inference_calls = 0
        self.inference_images = 0
        self._warm_up()

    def _warm_up(self) -> None:
        """Allocate every bounded live shape and pay TensorRT first-run cost at startup."""
        zero = np.zeros((self.input_height, self.input_width, 3), dtype=np.uint8)
        for batch_size in range(1, PERSONVIT_MAX_BATCH + 1):
            self.embed_crops([zero] * batch_size)
        self.last_inference_ms = 0.0
        self.inference_calls = 0
        self.inference_images = 0

    @staticmethod
    def crop(frame: np.ndarray, bbox: Sequence[int]) -> np.ndarray:
        x1, y1, x2, y2 = (int(value) for value in bbox[:4])
        left = max(0, min(frame.shape[1], x1))
        top = max(0, min(frame.shape[0], y1))
        right = max(0, min(frame.shape[1], x2))
        bottom = max(0, min(frame.shape[0], y2))
        if right <= left or bottom <= top:
            return np.zeros((256, 128, 3), dtype=np.uint8)
        crop = frame[top:bottom, left:right]
        # Resize the three BGR channels first, then swap them.  Linear resize
        # is channel-independent, so this is pixel-identical to converting the
        # full person crop to RGB first while doing substantially less color
        # conversion work on large close-person boxes.
        crop = cv2.resize(crop, (128, 256), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    def embed_crops(self, crops: Sequence[np.ndarray]) -> list[np.ndarray]:
        if not crops:
            return []
        batch_size = len(crops)
        if not 1 <= batch_size <= PERSONVIT_MAX_BATCH:
            raise ValueError(f"PersonViT TensorRT batch must be 1..{PERSONVIT_MAX_BATCH}")
        for crop in crops:
            if crop.shape != (256, 128, 3) or crop.dtype != np.uint8:
                raise ValueError("PersonViT crops must be uint8 RGB 256x128x3")
        shape = (batch_size, 3, 256, 128)
        buffers = self._buffers.get(batch_size)
        if buffers is None:
            buffers = (
                torch.empty((batch_size, 256, 128, 3), dtype=torch.uint8, pin_memory=True),
                torch.empty((batch_size, 256, 128, 3), dtype=torch.uint8, device="cuda"),
                torch.empty(shape, dtype=torch.float32, device="cuda"),
                torch.empty((batch_size, 384), dtype=torch.float32, device="cuda"),
                torch.empty((batch_size, 384), dtype=torch.float32, pin_memory=True),
            )
            self._buffers[batch_size] = buffers
        host_uint8, cuda_uint8, model_input, output, host_output = buffers
        host_np = host_uint8.numpy()
        for index, crop in enumerate(crops):
            np.copyto(host_np[index], crop, casting="no")
        started = torch.cuda.Event(enable_timing=True)
        ended = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self._stream):
            started.record(self._stream)
            cuda_uint8.copy_(host_uint8, non_blocking=True)
            model_input.copy_(cuda_uint8.permute(0, 3, 1, 2), non_blocking=True)
            model_input.mul_(1.0 / 127.5).sub_(1.0)
            if not self._context.set_input_shape("images", shape):
                raise RuntimeError(f"TensorRT rejected PersonViT input shape {shape}")
            self._context.set_tensor_address("images", model_input.data_ptr())
            self._context.set_tensor_address("embeddings", output.data_ptr())
            if not self._context.execute_async_v3(self._stream.cuda_stream):
                raise RuntimeError("PersonViT TensorRT execution failed")
            norms = torch.linalg.vector_norm(output, dim=1, keepdim=True).clamp_min_(1e-12)
            output.div_(norms)
            host_output.copy_(output, non_blocking=True)
            ended.record(self._stream)
        self._stream.synchronize()
        self.last_inference_ms = float(started.elapsed_time(ended))
        self.inference_calls += 1
        self.inference_images += batch_size
        return [np.ascontiguousarray(item) for item in host_output.numpy().copy()]

    def embed(self, frame: np.ndarray, boxes: Sequence[Sequence[int]]) -> list[np.ndarray]:
        return self.embed_crops([self.crop(frame, box) for box in boxes])

    def close(self) -> None:
        self._buffers.clear()
        self._context = None
        self._engine = None
        self._runtime = None
