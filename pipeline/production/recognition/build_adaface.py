"""Build and validate the Jetson-local TensorRT engine for AdaFace IR101."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import torch


ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "."
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from pipeline.production.config import PRODUCTION_CONFIG_PATH, load_production_config
from pipeline.production.tensorrt_manifest import (
    TENSORRT_DEVICE_MANIFEST_SCHEMA,
    build_device_fingerprint,
)

_SELECTED = load_production_config(PRODUCTION_CONFIG_PATH).app.model
DEFAULT_MODEL = Path(_SELECTED.adaface_model_path)
DEFAULT_ENGINE = Path(_SELECTED.adaface_engine_path)
MAX_BATCH = 4


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model(checkpoint: Path):
    from pipeline.production.recognition.adaface_net import build_model

    payload = torch.load(checkpoint, map_location="cpu")
    state = {key[4:]: value for key, value in payload.items() if key.startswith("net.")}
    if not state:
        state = payload
    model = build_model("ir_101")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"AdaFace checkpoint mismatch: missing={len(missing)} unexpected={len(unexpected)}"
        )
    return model.eval()


def _manifest(checkpoint: Path, trt_version: str) -> dict[str, object]:
    return {
        "schema_version": TENSORRT_DEVICE_MANIFEST_SCHEMA,
        "architecture": "adaface-ir101",
        "precision": "fp16",
        "input_color_space": "RGB",
        "input_shape": [3, 112, 112],
        "maximum_batch_size": MAX_BATCH,
        "checkpoint_sha256": _sha256(checkpoint),
        "tensorrt_version": str(trt_version),
        "build_device": build_device_fingerprint(),
    }


def _current(engine: Path, expected: dict[str, object]) -> bool:
    manifest_path = engine.with_suffix(engine.suffix + ".json")
    if not engine.is_file() or not manifest_path.is_file():
        return False
    try:
        actual = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return all(actual.get(key) == value for key, value in expected.items())


def _build(checkpoint: Path, engine_path: Path, workspace_mib: int) -> dict[str, object]:
    import tensorrt as trt

    expected = _manifest(checkpoint, trt.__version__)
    model = _model(checkpoint)
    with tempfile.TemporaryDirectory(prefix="adaface-trt-") as directory:
        onnx_path = Path(directory) / "adaface.onnx"
        torch.onnx.export(
            model,
            torch.zeros((1, 3, 112, 112), dtype=torch.float32),
            onnx_path,
            input_names=["input"],
            output_names=["embedding", "norm"],
            dynamic_axes={
                "input": {0: "batch"},
                "embedding": {0: "batch"},
                "norm": {0: "batch"},
            },
            opset_version=17,
            do_constant_folding=True,
        )
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(onnx_path.read_bytes()):
            errors = [str(parser.get_error(index)) for index in range(parser.num_errors)]
            raise RuntimeError("AdaFace ONNX parse failed: " + " | ".join(errors))
        config = builder.create_builder_config()
        config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE,
            max(256, int(workspace_mib)) * 2**20,
        )
        config.set_flag(trt.BuilderFlag.FP16)
        profile = builder.create_optimization_profile()
        profile.set_shape(
            "input",
            (1, 3, 112, 112),
            (2, 3, 112, 112),
            (MAX_BATCH, 3, 112, 112),
        )
        config.add_optimization_profile(profile)
        started = time.perf_counter()
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("AdaFace TensorRT build failed")
        serialized_bytes = bytes(serialized)
        expected["build_seconds"] = round(time.perf_counter() - started, 3)
        expected["engine_bytes"] = len(serialized_bytes)

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_engine = engine_path.with_suffix(engine_path.suffix + f".{os.getpid()}.tmp")
    temporary_manifest = engine_path.with_suffix(engine_path.suffix + f".{os.getpid()}.json.tmp")
    manifest_path = engine_path.with_suffix(engine_path.suffix + ".json")
    try:
        temporary_engine.write_bytes(serialized_bytes)
        temporary_manifest.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary_engine, engine_path)
        os.replace(temporary_manifest, manifest_path)
    finally:
        temporary_engine.unlink(missing_ok=True)
        temporary_manifest.unlink(missing_ok=True)
    return expected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_ENGINE)
    parser.add_argument("--workspace-mib", type=int, default=768)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    checkpoint = args.model.expanduser().resolve()
    engine = args.output.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"AdaFace checkpoint is missing: {checkpoint}")
    import tensorrt as trt

    expected = _manifest(checkpoint, trt.__version__)
    if not args.force and _current(engine, expected):
        print(f"AdaFace TensorRT engine already current: {engine}")
        return 0
    result = _build(checkpoint, engine, args.workspace_mib)
    print(json.dumps({"engine": str(engine), **result}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
