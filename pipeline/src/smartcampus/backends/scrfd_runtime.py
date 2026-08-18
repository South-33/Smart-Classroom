from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

from ..logging_config import preload_onnxruntime


TRT_CACHE_ENV = "SMARTCAMPUS_TRT_CACHE_DIR"
JETSON_TRT_WORKSPACE_BYTES = 256 * 1024 * 1024


def resolve_face_providers(providers: tuple[str, ...]) -> list[Any]:
    """Resolve SCRFD execution providers without allocating another model stack."""
    resolved: list[Any] = list(providers)
    gpu_names = {"CUDAExecutionProvider", "TensorrtExecutionProvider"}
    if not gpu_names.intersection(providers):
        return resolved

    try:
        import torch  # noqa: F401

        preload_onnxruntime().preload_dlls()
    except Exception:
        pass

    if os.name == "nt":
        try:
            ctypes.WinDLL("cublasLt64_12.dll")
        except OSError:
            return ["CPUExecutionProvider"]

    if "TensorrtExecutionProvider" not in providers:
        return resolved

    configured_cache = os.environ.get(TRT_CACHE_ENV, "").strip()
    cache_dir = (
        Path(configured_cache).expanduser()
        if configured_cache
        else Path.home() / ".cache" / "smartcampus" / "tensorrt" / "scrfd"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    options = {
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache_dir),
        "trt_engine_cache_prefix": "smartcampus_scrfd_fp16_mem256_v1",
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": str(cache_dir),
        "trt_fp16_enable": True,
        "trt_max_workspace_size": JETSON_TRT_WORKSPACE_BYTES,
        "trt_auxiliary_streams": 0,
        "trt_context_memory_sharing_enable": True,
    }
    return [
        (provider, options) if provider == "TensorrtExecutionProvider" else provider
        for provider in providers
    ]
