"""Archived PersonViT appearance encoder used by old tracker experiments.

The production engine does not construct this class.  Evaluation code may
inject it into the canonical BoT-SORT adapter so the detector, crop source,
and association implementation remain the same while a released PersonViT
ONNX model is measured with its published 256x128 preprocessing contract.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PersonViTEncoder:
    """Run a released PersonViT ONNX encoder on BoT-SORT person crops."""

    input_height = 256
    input_width = 128

    def __init__(self, model_path: str | Path, *, device_id: int = 0) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - exercised on missing target deps
            raise RuntimeError(
                "PersonViT benchmarking requires onnxruntime or onnxruntime-gpu"
            ) from exc

        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)
        session_options = ort.SessionOptions()
        # Keep the encoder from creating a second CPU thread pool on the
        # production host. CUDA execution remains asynchronous while the
        # CPU fallback stays comparable across laptop and Jetson runs.
        session_options.intra_op_num_threads = 1
        session_options.inter_op_num_threads = 1
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        available = tuple(ort.get_available_providers())
        providers: list[Any] = []
        if "CUDAExecutionProvider" in available:
            providers.append(("CUDAExecutionProvider", {"device_id": int(device_id)}))
        providers.append("CPUExecutionProvider")
        self.providers_requested = [
            provider[0] if isinstance(provider, tuple) else provider for provider in providers
        ]
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=session_options,
            providers=providers,
        )
        self.providers_active = list(self.session.get_providers())
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or inputs[0].name != "images":
            raise RuntimeError(
                f"PersonViT input contract changed: expected one 'images' input, got "
                f"{[(item.name, item.shape) for item in inputs]}"
            )
        if len(outputs) != 1 or outputs[0].name != "embeddings":
            raise RuntimeError(
                f"PersonViT output contract changed: expected one 'embeddings' output, got "
                f"{[(item.name, item.shape) for item in outputs]}"
            )
        input_shape = list(inputs[0].shape)
        output_shape = list(outputs[0].shape)
        if input_shape[1:] != [3, self.input_height, self.input_width]:
            raise RuntimeError(f"Unexpected PersonViT input shape: {input_shape}")
        if len(output_shape) != 2 or output_shape[1] != 384:
            raise RuntimeError(f"Unexpected PersonViT embedding shape: {output_shape}")
        self.input_shape = input_shape
        self.output_shape = output_shape
        self.last_inference_ms = 0.0
        self.inference_calls = 0
        self.inference_images = 0

    @property
    def metadata(self) -> dict[str, object]:
        return {
            "kind": "PersonViT-S/16 S-ain-aug",
            "model_path": str(self.model_path),
            "model_sha256": _sha256(self.model_path),
            "model_bytes": self.model_path.stat().st_size,
            "input_name": "images",
            "input_shape": self.input_shape,
            "output_name": "embeddings",
            "output_shape": self.output_shape,
            "providers_requested": self.providers_requested,
            "providers_active": self.providers_active,
            "preprocessing": {
                "crop_format": "BGR frame, xywh detections converted to xyxy",
                "resize": [self.input_width, self.input_height],
                "rgb": True,
                "scale": "divide by 255",
                "mean": [0.5, 0.5, 0.5],
                "std": [0.5, 0.5, 0.5],
                "l2_normalize_output": True,
            },
        }

    @staticmethod
    def _crop(frame: np.ndarray, detection: np.ndarray) -> np.ndarray:
        center_x, center_y, width, height = [float(value) for value in detection[:4]]
        left = max(0, int(np.floor(center_x - width / 2.0)))
        top = max(0, int(np.floor(center_y - height / 2.0)))
        right = min(frame.shape[1], int(np.ceil(center_x + width / 2.0)))
        bottom = min(frame.shape[0], int(np.ceil(center_y + height / 2.0)))
        if right <= left or bottom <= top:
            return np.zeros((1, 1, 3), dtype=np.uint8)
        return frame[top:bottom, left:right]

    def __call__(self, frame: np.ndarray, detections: np.ndarray) -> list[np.ndarray]:
        detections = np.asarray(detections, dtype=np.float32)
        if detections.ndim != 2 or detections.shape[1] < 4:
            raise ValueError(f"PersonViT detections must be an Nx4+ array, got {detections.shape}")
        if not len(detections):
            return []
        batch = np.empty(
            (len(detections), 3, self.input_height, self.input_width),
            dtype=np.float32,
        )
        for index, detection in enumerate(detections):
            crop = self._crop(frame, detection)
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop = cv2.resize(
                crop,
                (self.input_width, self.input_height),
                interpolation=cv2.INTER_LINEAR,
            ).astype(np.float32)
            crop = (crop / 255.0 - 0.5) / 0.5
            batch[index] = np.transpose(crop, (2, 0, 1))
        started = time.perf_counter()
        embeddings = np.asarray(
            self.session.run(["embeddings"], {"images": batch})[0],
            dtype=np.float32,
        )
        self.last_inference_ms = (time.perf_counter() - started) * 1000.0
        self.inference_calls += 1
        self.inference_images += len(detections)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.maximum(norms, 1e-12)
        return [np.ascontiguousarray(embedding) for embedding in embeddings]
