"""Process environment shared by production and performance replay entry points."""

from __future__ import annotations

import os


_SINGLE_THREAD_ENV = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
)


def configure_inference_process_environment() -> None:
    """Apply resource settings before NumPy, OpenCV, or model imports."""

    os.environ.setdefault("MALLOC_ARENA_MAX", "2")
    # The tracker Kalman filter works on tiny matrices. BLAS fan-out is slower
    # on the Orin and competes with TensorRT launch/postprocess work.
    for variable in _SINGLE_THREAD_ENV:
        os.environ[variable] = "1"
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "garbage_collection_threshold:0.80,max_split_size_mb:128",
    )
