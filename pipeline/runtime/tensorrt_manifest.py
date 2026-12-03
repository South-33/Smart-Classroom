"""Shared device provenance for serialized TensorRT build artifacts."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping


TENSORRT_DEVICE_MANIFEST_SCHEMA = 2


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def engine_manifest_path(engine_path: str | Path) -> Path:
    engine = Path(engine_path)
    return engine.with_suffix(engine.suffix + ".json")


def build_device_fingerprint() -> dict[str, Any]:
    """Describe the CUDA device that owns a serialized TensorRT plan."""

    model_path = Path("/proc/device-tree/model")
    model = None
    if model_path.is_file():
        try:
            model = model_path.read_bytes().rstrip(b"\0").decode(
                "utf-8", errors="replace"
            )
        except OSError:
            model = None
    try:
        import torch

        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            capability = torch.cuda.get_device_capability(0)
            return {
                "platform_model": model,
                "cuda_device_name": str(properties.name),
                "cuda_compute_capability": [
                    int(capability[0]),
                    int(capability[1]),
                ],
                "cuda_multiprocessor_count": int(properties.multi_processor_count),
            }
    except (ImportError, RuntimeError):
        pass
    return {
        "platform_model": model,
        "cuda_device_name": None,
        "cuda_compute_capability": None,
        "cuda_multiprocessor_count": None,
    }


def validate_build_device(
    manifest: Mapping[str, Any],
    *,
    artifact_name: str,
) -> None:
    """Reject a TensorRT plan that was serialized for another CUDA device."""

    expected = build_device_fingerprint()
    if manifest.get("build_device") != expected:
        raise RuntimeError(
            f"{artifact_name} TensorRT engine was built for a different CUDA device"
        )
