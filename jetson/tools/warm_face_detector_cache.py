from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.backends.adaface_embedder import AdaFaceEmbedder  # noqa: E402
from smartcampus.backends.scrfd_runtime import TRT_CACHE_ENV  # noqa: E402
from smartcampus.config import load_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or verify the configured SCRFD TensorRT engine cache.")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / ".codex" / "jetson_production_config.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if "TensorrtExecutionProvider" not in config.model.face_providers:
        raise SystemExit("Configured face providers do not include TensorrtExecutionProvider")

    cache_override = os.environ.get(TRT_CACHE_ENV, "").strip()
    cache_dir = Path(cache_override).expanduser() if cache_override else Path.home() / ".cache" / "smartcampus" / "tensorrt" / "scrfd"
    started = time.perf_counter()
    embedder = AdaFaceEmbedder(
        det_size=config.model.face_det_size,
        providers=config.model.face_providers,
        model_path=config.model.adaface_model_path,
        face_config=config.face,
    )
    initialization_seconds = time.perf_counter() - started

    warmup_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    inference_started = time.perf_counter()
    embedder.detect_best(warmup_frame)
    first_inference_seconds = time.perf_counter() - inference_started

    provider_names = embedder.detector.models["detection"].session.get_providers()
    cache_files = [
        {"name": path.name, "bytes": path.stat().st_size}
        for path in sorted(cache_dir.glob("*"))
        if path.is_file()
    ]
    if not any(path["name"].endswith(".engine") for path in cache_files):
        raise RuntimeError(f"TensorRT did not write an engine cache under {cache_dir}")
    print(
        json.dumps(
            {
                "config": str(args.config),
                "providers": provider_names,
                "cache_dir": str(cache_dir),
                "initialization_seconds": round(initialization_seconds, 3),
                "first_inference_seconds": round(first_inference_seconds, 3),
                "cache_files": cache_files,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
