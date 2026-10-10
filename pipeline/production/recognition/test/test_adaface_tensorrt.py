from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from pipeline.production.recognition.adaface_tensorrt import validate_engine_manifest
from pipeline.production.tensorrt_manifest import build_device_fingerprint


def _manifest(checkpoint: Path) -> dict[str, object]:
    return {
        "schema_version": 2,
        "architecture": "adaface-ir101",
        "precision": "fp16",
        "input_color_space": "RGB",
        "input_shape": [3, 112, 112],
        "maximum_batch_size": 4,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "tensorrt_version": "10.3.0",
        "build_device": build_device_fingerprint(),
    }


def test_engine_manifest_binds_execution_to_checkpoint(tmp_path: Path) -> None:
    checkpoint = tmp_path / "adaface.pt"
    checkpoint.write_bytes(b"checkpoint")

    validate_engine_manifest(
        _manifest(checkpoint),
        checkpoint_path=checkpoint,
        tensorrt_version="10.3.2",
    )


def test_engine_manifest_rejects_checkpoint_drift(tmp_path: Path) -> None:
    checkpoint = tmp_path / "adaface.pt"
    checkpoint.write_bytes(b"checkpoint")
    manifest = _manifest(checkpoint)
    checkpoint.write_bytes(b"changed")

    with pytest.raises(RuntimeError, match="checkpoint"):
        validate_engine_manifest(
            manifest,
            checkpoint_path=checkpoint,
            tensorrt_version="10.3.0",
        )


def test_engine_manifest_rejects_incompatible_tensorrt(tmp_path: Path) -> None:
    checkpoint = tmp_path / "adaface.pt"
    checkpoint.write_bytes(b"checkpoint")

    with pytest.raises(RuntimeError, match="TensorRT version"):
        validate_engine_manifest(
            _manifest(checkpoint),
            checkpoint_path=checkpoint,
            tensorrt_version="10.4.0",
        )


def test_engine_manifest_rejects_different_cuda_device(tmp_path: Path) -> None:
    checkpoint = tmp_path / "adaface.pt"
    checkpoint.write_bytes(b"checkpoint")
    manifest = _manifest(checkpoint)
    manifest["build_device"] = {
        **manifest["build_device"],
        "cuda_device_name": "another-gpu",
    }

    with pytest.raises(RuntimeError, match="different CUDA device"):
        validate_engine_manifest(
            manifest,
            checkpoint_path=checkpoint,
            tensorrt_version="10.3.0",
        )


def test_legacy_adaface_manifest_remains_loadable_for_rebuild_recovery(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "adaface.pt"
    checkpoint.write_bytes(b"checkpoint")
    manifest = _manifest(checkpoint)
    manifest["schema_version"] = 1
    manifest.pop("build_device")

    validate_engine_manifest(
        manifest,
        checkpoint_path=checkpoint,
        tensorrt_version="10.3.0",
    )
