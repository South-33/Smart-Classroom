"""TensorRT execution for the canonical AdaFace IR101 checkpoint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from pipeline.runtime.tensorrt_manifest import (
    TENSORRT_DEVICE_MANIFEST_SCHEMA,
    engine_manifest_path,
    file_sha256 as _sha256,
    validate_build_device,
)


ADAFACE_TENSORRT_SCHEMA = TENSORRT_DEVICE_MANIFEST_SCHEMA
ADAFACE_TENSORRT_MAX_BATCH = 4


def _normalize_adaface_input_(model_input: torch.Tensor) -> torch.Tensor:
    """Normalize integer-valued float32 pixels with one fewer CUDA kernel.

    TensorRT input is populated from uint8 RGB, so every value is in 0..255.
    Across that complete domain, ``x / 127.5 - 1`` is bit-identical to the
    previous ``(x / 255 - 0.5) / 0.5`` float32 sequence while removing the
    final elementwise divide launch.
    """
    return model_input.div_(127.5).sub_(1.0)


def validate_engine_manifest(
    manifest: dict[str, Any],
    *,
    checkpoint_path: str | Path,
    tensorrt_version: str,
) -> None:
    checkpoint = Path(checkpoint_path)
    schema_version = manifest.get("schema_version")
    if schema_version not in {1, ADAFACE_TENSORRT_SCHEMA}:
        raise RuntimeError("AdaFace TensorRT manifest has invalid schema_version")
    expected = {
        "architecture": "adaface-ir101",
        "precision": "fp16",
        "input_color_space": "RGB",
        "input_shape": [3, 112, 112],
        "maximum_batch_size": ADAFACE_TENSORRT_MAX_BATCH,
    }
    for name, value in expected.items():
        if manifest.get(name) != value:
            raise RuntimeError(f"AdaFace TensorRT manifest has invalid {name}")
    if manifest.get("checkpoint_sha256") != _sha256(checkpoint):
        raise RuntimeError("AdaFace TensorRT engine does not match the active checkpoint")
    built_version = str(manifest.get("tensorrt_version") or "")
    if built_version.split(".")[:2] != str(tensorrt_version).split(".")[:2]:
        raise RuntimeError("AdaFace TensorRT engine was built by an incompatible TensorRT version")
    # Schema 1 predates device provenance. Builders treat it as stale and
    # replace it, but accepting it here lets the pilot recover if a monitored
    # multi-model rebuild aborts before every legacy artifact is replaced.
    if schema_version == ADAFACE_TENSORRT_SCHEMA:
        validate_build_device(manifest, artifact_name="AdaFace")


class TensorRTAdaFaceRunner:
    """Run a validated dynamic-batch TensorRT engine on one CUDA stream."""

    def __init__(self, engine_path: str | Path, checkpoint_path: str | Path) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("AdaFace TensorRT requires CUDA")
        try:
            import tensorrt as trt
        except ImportError as exc:  # pragma: no cover - Jetson-only dependency
            raise RuntimeError("TensorRT Python bindings are unavailable") from exc

        self.engine_path = Path(engine_path).expanduser().resolve()
        manifest_path = engine_manifest_path(self.engine_path)
        if not self.engine_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError("AdaFace TensorRT engine or manifest is missing")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_engine_manifest(
            manifest,
            checkpoint_path=checkpoint_path,
            tensorrt_version=trt.__version__,
        )
        logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(logger)
        self._engine = self._runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if self._engine is None:
            raise RuntimeError("AdaFace TensorRT engine could not be deserialized")
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError("AdaFace TensorRT execution context could not be created")
        tensor_names = {
            self._engine.get_tensor_name(index)
            for index in range(self._engine.num_io_tensors)
        }
        for name in ("input", "embedding", "norm"):
            if name not in tensor_names:
                raise RuntimeError(f"AdaFace TensorRT engine is missing tensor {name}")
        self._stream = torch.cuda.Stream()
        self._bound_shape: tuple[int, ...] | None = None
        self._buffers: dict[
            tuple[int, ...],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self.runtime_name = f"tensorrt-fp16/{trt.__version__}"

    def forward(self, rgb_cpu_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shape = tuple(int(value) for value in rgb_cpu_batch.shape)
        batch_size = shape[0] if shape else 0
        if len(shape) != 4 or shape[1:] != (3, 112, 112):
            raise ValueError(f"invalid AdaFace input shape: {shape}")
        if not 1 <= batch_size <= ADAFACE_TENSORRT_MAX_BATCH:
            raise ValueError(f"AdaFace TensorRT batch must be 1..{ADAFACE_TENSORRT_MAX_BATCH}")
        buffers = self._buffers.get(shape)
        if buffers is None:
            buffers = (
                torch.empty(shape, device="cuda", dtype=torch.float32),
                torch.empty((batch_size, 512), device="cuda", dtype=torch.float32),
                torch.empty((batch_size, 1), device="cuda", dtype=torch.float32),
                torch.empty(shape, dtype=rgb_cpu_batch.dtype, pin_memory=True),
                torch.empty((batch_size, 512), dtype=torch.float32, pin_memory=True),
                torch.empty((batch_size, 1), dtype=torch.float32, pin_memory=True),
            )
            self._buffers[shape] = buffers
        model_input, embeddings, norms, host_in, host_embeddings, host_norms = buffers
        host_in.copy_(rgb_cpu_batch)
        with torch.cuda.stream(self._stream):
            model_input.copy_(host_in, non_blocking=True)
            _normalize_adaface_input_(model_input)
            self._bind_batch(shape, model_input, embeddings, norms)
            if not self._context.execute_async_v3(self._stream.cuda_stream):
                raise RuntimeError("AdaFace TensorRT execution failed")
            host_embeddings.copy_(embeddings, non_blocking=True)
            host_norms.copy_(norms, non_blocking=True)
        self._stream.synchronize()
        return host_embeddings.clone(), host_norms.clone()

    def _bind_batch(
        self, shape: tuple[int, ...], model_input: torch.Tensor,
        embeddings: torch.Tensor, norms: torch.Tensor,
    ) -> None:
        # Cached batch buffers retain their addresses. Rebind only when a
        # different batch size replaces the current TensorRT context shape.
        if self._bound_shape == shape:
            return
        if not self._context.set_input_shape("input", shape):
            raise RuntimeError(f"TensorRT rejected AdaFace input shape {shape}")
        for name, tensor in (("input", model_input), ("embedding", embeddings), ("norm", norms)):
            if not self._context.set_tensor_address(name, tensor.data_ptr()):
                raise RuntimeError(f"TensorRT rejected AdaFace {name} binding")
        self._bound_shape = shape

    def close(self) -> None:
        self._stream.synchronize()
        self._buffers.clear()
        self._context = None
        self._engine = None
        self._runtime = None
