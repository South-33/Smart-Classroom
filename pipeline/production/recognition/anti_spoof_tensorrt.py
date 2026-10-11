"""Validated TensorRT execution for the qualified MiniFASNetV2 ONNX model."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from pipeline.production.tensorrt_manifest import (
    TENSORRT_DEVICE_MANIFEST_SCHEMA,
    validate_build_device,
)

from pipeline.production.recognition.anti_spoof import (
    AntiSpoofResult,
    MINIFAS_MAX_BATCH_SIZE,
    minifas_results,
)


MINIFAS_TENSORRT_SCHEMA = TENSORRT_DEVICE_MANIFEST_SCHEMA
MINIFAS_TENSORRT_MAX_BATCH = MINIFAS_MAX_BATCH_SIZE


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
    tensorrt_version: str,
) -> None:
    schema_version = manifest.get("schema_version")
    if schema_version not in {1, MINIFAS_TENSORRT_SCHEMA}:
        raise RuntimeError("MiniFAS TensorRT manifest has invalid schema_version")
    expected = {
        "architecture": "minifasnetv2",
        "precision": "fp16",
        "input_color_space": "BGR",
        "input_shape": [3, 80, 80],
        "maximum_batch_size": MINIFAS_TENSORRT_MAX_BATCH,
    }
    for name, value in expected.items():
        if manifest.get(name) != value:
            raise RuntimeError(f"MiniFAS TensorRT manifest has invalid {name}")
    if manifest.get("model_sha256") != _sha256(Path(model_path)):
        raise RuntimeError("MiniFAS TensorRT engine does not match the active ONNX model")
    built_version = str(manifest.get("tensorrt_version") or "")
    if built_version.split(".")[:2] != str(tensorrt_version).split(".")[:2]:
        raise RuntimeError("MiniFAS TensorRT engine was built by an incompatible TensorRT version")
    # Legacy schema-1 plans remain loadable only for recovery after a stopped
    # rebuild. The builder considers them stale and emits schema 2 next time.
    if schema_version == MINIFAS_TENSORRT_SCHEMA:
        validate_build_device(manifest, artifact_name="MiniFAS")


class TensorRTMiniFasRunner:
    """Run MiniFAS B1-B6 on one private CUDA stream, synchronously to caller."""

    def __init__(self, engine_path: str | Path, model_path: str | Path) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("MiniFAS TensorRT requires CUDA")
        try:
            import tensorrt as trt
        except ImportError as exc:  # pragma: no cover - Jetson-only dependency
            raise RuntimeError("TensorRT Python bindings are unavailable") from exc

        self.engine_path = Path(engine_path).expanduser().resolve()
        manifest_path = engine_manifest_path(self.engine_path)
        if not self.engine_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError("MiniFAS TensorRT engine or manifest is missing")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_engine_manifest(
            manifest,
            model_path=model_path,
            tensorrt_version=trt.__version__,
        )
        logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(logger)
        self._engine = self._runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if self._engine is None:
            raise RuntimeError("MiniFAS TensorRT engine could not be deserialized")
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError("MiniFAS TensorRT execution context could not be created")
        tensor_names = {
            self._engine.get_tensor_name(index)
            for index in range(self._engine.num_io_tensors)
        }
        for name in ("input", "output"):
            if name not in tensor_names:
                raise RuntimeError(f"MiniFAS TensorRT engine is missing tensor {name}")
            if self._engine.get_tensor_dtype(name) != trt.float32:
                raise RuntimeError(
                    f"MiniFAS TensorRT tensor {name} must expose float32 I/O"
                )
        self._stream = torch.cuda.Stream()
        self._bound_batch_size: int | None = None
        self._buffers: dict[
            int,
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ],
        ] = {}
        self.max_batch_size = MINIFAS_TENSORRT_MAX_BATCH
        self.runtime_name = f"tensorrt-fp16/{trt.__version__}"

    def predict_batch(self, crops: Sequence[np.ndarray]) -> list[AntiSpoofResult]:
        if not crops:
            return []
        batch_size = len(crops)
        if not 1 <= batch_size <= MINIFAS_TENSORRT_MAX_BATCH:
            raise ValueError(
                f"MiniFAS TensorRT batch must be 1..{MINIFAS_TENSORRT_MAX_BATCH}"
            )
        for crop in crops:
            if crop.shape != (80, 80, 3) or crop.dtype != np.uint8:
                raise ValueError("MiniFAS crops must be uint8 BGR 80x80x3")
        shape = (batch_size, 3, 80, 80)
        buffers = self._buffers.get(batch_size)
        if buffers is None:
            buffers = (
                torch.empty(
                    (batch_size, 80, 80, 3),
                    dtype=torch.uint8,
                    pin_memory=True,
                ),
                torch.empty(
                    (batch_size, 80, 80, 3),
                    device="cuda",
                    dtype=torch.uint8,
                ),
                torch.empty(shape, device="cuda", dtype=torch.float32),
                torch.empty((batch_size, 3), device="cuda", dtype=torch.float32),
                torch.empty(
                    (batch_size, 3),
                    dtype=torch.float32,
                    pin_memory=True,
                ),
            )
            self._buffers[batch_size] = buffers
        host_uint8, cuda_uint8, model_input, output, host_output = buffers
        host_numpy = host_uint8.numpy()
        for index, crop in enumerate(crops):
            np.copyto(host_numpy[index], crop, casting="no")
        with torch.cuda.stream(self._stream):
            cuda_uint8.copy_(host_uint8, non_blocking=True)
            model_input.copy_(cuda_uint8.permute(0, 3, 1, 2), non_blocking=True)
            # Addresses and shapes are stable for a cached batch. TensorRT
            # keeps bindings until the next shape; do not reconfigure an
            # unchanged execution context on every PAD service call.
            self._bind_batch(batch_size, shape, model_input, output)
            if not self._context.execute_async_v3(self._stream.cuda_stream):
                raise RuntimeError("MiniFAS TensorRT execution failed")
            host_output.copy_(output, non_blocking=True)
        self._stream.synchronize()
        return minifas_results(host_output.numpy())

    def _bind_batch(self, batch_size: int, shape: tuple[int, ...], model_input: torch.Tensor, output: torch.Tensor) -> None:
        if self._bound_batch_size == batch_size:
            return
        if not self._context.set_input_shape("input", shape):
            raise RuntimeError(f"TensorRT rejected MiniFAS input shape {shape}")
        if not self._context.set_tensor_address("input", model_input.data_ptr()):
            raise RuntimeError("TensorRT rejected MiniFAS input binding")
        if not self._context.set_tensor_address("output", output.data_ptr()):
            raise RuntimeError("TensorRT rejected MiniFAS output binding")
        self._bound_batch_size = batch_size

    def close(self) -> None:
        self._buffers.clear()
        self._context = None
        self._engine = None
        self._runtime = None
