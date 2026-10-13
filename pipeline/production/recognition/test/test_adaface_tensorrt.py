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


def test_adaface_normalization_preserves_all_uint8_values_exactly() -> None:
    import torch
    from pipeline.production.recognition.adaface_tensorrt import _normalize_adaface_input_

    values = torch.arange(256, dtype=torch.float32)
    expected = values.clone().div_(255.0).sub_(0.5).div_(0.5)
    actual = _normalize_adaface_input_(values.clone())

    assert torch.equal(actual, expected)

def test_adaface_binding_cache_reuses_unchanged_shape_and_rebinds(monkeypatch):
    from types import SimpleNamespace
    from pipeline.production.recognition.adaface_tensorrt import TensorRTAdaFaceRunner
    calls = []
    runner = object.__new__(TensorRTAdaFaceRunner)
    runner._bound_shape = None
    runner._context = SimpleNamespace(
        set_input_shape=lambda *args: calls.append(("shape", *args)) or True,
        set_tensor_address=lambda *args: calls.append(("address", *args)) or True,
    )
    values = [SimpleNamespace(data_ptr=lambda n=n: n) for n in (11, 22, 33)]
    a, b = (1, 3, 112, 112), (2, 3, 112, 112)
    runner._bind_batch(a, *values)
    runner._bind_batch(a, *values)
    assert len(calls) == 4
    runner._bind_batch(b, *values)
    assert len(calls) == 8
    assert runner._bound_shape == b


def test_adaface_binding_failure_does_not_cache_shape():
    from types import SimpleNamespace
    from pipeline.production.recognition.adaface_tensorrt import TensorRTAdaFaceRunner
    runner = object.__new__(TensorRTAdaFaceRunner)
    runner._bound_shape = None
    runner._context = SimpleNamespace(set_input_shape=lambda *_: True, set_tensor_address=lambda *_: False)
    tensor = SimpleNamespace(data_ptr=lambda: 1)
    with pytest.raises(RuntimeError, match="input binding"):
        runner._bind_batch((1, 3, 112, 112), tensor, tensor, tensor)
    assert runner._bound_shape is None
