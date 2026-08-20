from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

from ..logging_config import preload_onnxruntime


TRT_CACHE_ENV = "SMARTCAMPUS_TRT_CACHE_DIR"
JETSON_TRT_WORKSPACE_BYTES = 256 * 1024 * 1024


def resolve_face_providers(
    providers: tuple[str, ...],
    *,
    scrfd_profile_max_batch: int | None = None,
) -> list[Any]:
    """Resolve SCRFD execution providers without allocating another model stack."""
    resolved: list[Any] = list(providers)
    gpu_names = {"CUDAExecutionProvider", "TensorrtExecutionProvider"}
    if not gpu_names.intersection(providers):
        return resolved

    try:
        __import__("torch")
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
    cache_prefix = "smartcampus_scrfd_fp16_mem256_v1"
    options: dict[str, Any] = {
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache_dir),
        "trt_engine_cache_prefix": cache_prefix,
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": str(cache_dir),
        "trt_fp16_enable": True,
        "trt_max_workspace_size": JETSON_TRT_WORKSPACE_BYTES,
        "trt_auxiliary_streams": 0,
        "trt_context_memory_sharing_enable": True,
    }
    if scrfd_profile_max_batch is not None:
        maximum = max(1, int(scrfd_profile_max_batch))
        optimum = min(4, maximum)
        options.update(
            {
                "trt_engine_cache_prefix": f"{cache_prefix}_batch{maximum}",
                "trt_profile_min_shapes": "input.1:1x3x320x320",
                "trt_profile_opt_shapes": f"input.1:{optimum}x3x320x320",
                "trt_profile_max_shapes": f"input.1:{maximum}x3x320x320",
            }
        )
    return [
        (provider, options) if provider == "TensorrtExecutionProvider" else provider
        for provider in providers
    ]
