"""Small passive face presentation-attack detection helpers.

The production path deliberately supports one qualified model family only:
MiniFASNetV2 at the original 2.7x / 80x80 crop.  The wrapper keeps image
preparation on CPU and exposes a tiny batch API so the live engine can schedule
PAD in the same observation-slack lane as deferred AdaFace without retaining a
camera frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Sequence

import cv2
import numpy as np

from pipeline.production.cameras.yuyv import is_yuyv_frame, materialize_region_bgr


MINIFAS_INPUT_SIZE = (80, 80)
MINIFAS_CROP_SCALE = 2.7
MINIFAS_LIVE_CLASS = 1
MINIFAS_CLASS_COUNT = 3
MINIFAS_MAX_BATCH_SIZE = 6


@dataclass(frozen=True, slots=True)
class AntiSpoofResult:
    live_score: float
    spoof_score: float
    predicted_class: int


def expanded_face_crop(
    frame: np.ndarray,
    face_bbox: tuple[int, int, int, int],
    *,
    scale: float = MINIFAS_CROP_SCALE,
    output_size: tuple[int, int] = MINIFAS_INPUT_SIZE,
) -> np.ndarray | None:
    """Return the MiniFAS-style source-space crop around one known face box.

    ``face_bbox`` is xyxy in the original camera image.  Expansion is centred
    on the face and clamped only by reducing the requested scale; padding is not
    synthesized because screen/edge texture is part of the PAD evidence.
    """

    if frame.ndim != 3 or frame.shape[2] not in {2, 3} or frame.size == 0:
        return None
    if scale < 1.0:
        raise ValueError("anti-spoof crop scale must be >= 1")
    out_width, out_height = (int(output_size[0]), int(output_size[1]))
    if min(out_width, out_height) < 16:
        raise ValueError("anti-spoof output size is too small")

    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (float(value) for value in face_bbox)
    x = int(x1)
    y = int(y1)
    box_width = int(x2 - x1)
    box_height = int(y2 - y1)
    if box_width < 2 or box_height < 2:
        return None

    # Match the released MiniFAS ONNX reference exactly: if a 2.7x crop would
    # leave the image, reduce the scale rather than pad with synthetic pixels,
    # clamp inclusive x2/y2, then resize that real-pixel crop.
    usable_scale = min(
        float(scale),
        (height - 1) / box_height,
        (width - 1) / box_width,
    )
    if usable_scale < 1.0:
        return None
    expanded_width = box_width * usable_scale
    expanded_height = box_height * usable_scale
    center_x = x + box_width / 2.0
    center_y = y + box_height / 2.0
    left = max(0, int(center_x - expanded_width / 2.0))
    top = max(0, int(center_y - expanded_height / 2.0))
    right = min(width - 1, int(center_x + expanded_width / 2.0))
    bottom = min(height - 1, int(center_y + expanded_height / 2.0))
    crop = (
        materialize_region_bgr(frame, (left, top, right + 1, bottom + 1))
        if is_yuyv_frame(frame)
        else frame[top : bottom + 1, left : right + 1]
    )
    if crop.size == 0 or min(crop.shape[:2]) < 2:
        return None
    return cv2.resize(crop, (out_width, out_height), interpolation=cv2.INTER_LINEAR)


def prepare_minifas_batch(crops: Sequence[np.ndarray]) -> np.ndarray:
    if not crops:
        return np.empty((0, 3, MINIFAS_INPUT_SIZE[1], MINIFAS_INPUT_SIZE[0]), dtype=np.float32)
    batch = np.empty(
        (len(crops), 3, MINIFAS_INPUT_SIZE[1], MINIFAS_INPUT_SIZE[0]),
        dtype=np.float32,
    )
    for index, crop in enumerate(crops):
        if crop.shape[:2] != (MINIFAS_INPUT_SIZE[1], MINIFAS_INPUT_SIZE[0]):
            crop = cv2.resize(
                crop,
                MINIFAS_INPUT_SIZE,
                interpolation=cv2.INTER_LINEAR,
            )
        if crop.ndim != 3 or crop.shape[2] != 3:
            raise ValueError("MiniFAS crop must be a BGR HxWx3 image")
        # Cast directly into the final contiguous batch. Building one float
        # array per crop and stacking them immediately afterward only adds an
        # allocation and full second copy of the same 80x80 pixels.
        batch[index] = np.transpose(crop, (2, 0, 1))
    return batch


def _softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float32)
    values = values - values.max(axis=1, keepdims=True)
    exponent = np.exp(values)
    return exponent / np.maximum(exponent.sum(axis=1, keepdims=True), 1e-12)


def minifas_results(logits: np.ndarray) -> list[AntiSpoofResult]:
    values = np.asarray(logits, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != MINIFAS_CLASS_COUNT:
        raise ValueError(f"invalid MiniFAS output shape: {values.shape}")
    probabilities = _softmax(values)
    results: list[AntiSpoofResult] = []
    for row in probabilities:
        live = float(row[MINIFAS_LIVE_CLASS])
        spoof = float(max(row[0], row[2]))
        results.append(
            AntiSpoofResult(
                live_score=live,
                spoof_score=spoof,
                predicted_class=int(np.argmax(row)),
            )
        )
    return results


class MiniFasOnnxRunner:
    """Single-thread ONNX Runtime reference/CPU backend for MiniFASNetV2."""

    def __init__(self, model_path: str | Path, *, providers: Sequence[str] | None = None) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - deployment dependency
            raise RuntimeError("onnxruntime is required for the MiniFAS CPU backend") from exc

        path = Path(model_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        requested = list(providers or ("CPUExecutionProvider",))
        self._session = ort.InferenceSession(
            str(path),
            sess_options=options,
            providers=requested,
        )
        input_meta = self._session.get_inputs()[0]
        output_meta = self._session.get_outputs()[0]
        if tuple(input_meta.shape[1:]) != (3, 80, 80):
            raise RuntimeError(f"unexpected MiniFAS input shape: {input_meta.shape}")
        if tuple(output_meta.shape[1:]) != (3,):
            raise RuntimeError(f"unexpected MiniFAS output shape: {output_meta.shape}")
        self._input_name = input_meta.name
        self._output_name = output_meta.name
        self.max_batch_size = MINIFAS_MAX_BATCH_SIZE
        self.runtime_name = "/".join(self._session.get_providers())

    def predict_batch(self, crops: Sequence[np.ndarray]) -> list[AntiSpoofResult]:
        if not crops:
            return []
        if len(crops) > self.max_batch_size:
            raise ValueError(f"MiniFAS batch must be 1..{self.max_batch_size}")
        batch = prepare_minifas_batch(crops)
        logits = self._session.run([self._output_name], {self._input_name: batch})[0]
        return minifas_results(logits)

    def close(self) -> None:
        self._session = None  # type: ignore[assignment]


class MiniFasRunner:
    """Production-facing MiniFAS runner with deterministic CPU/TRT selection."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        runtime: str,
        engine_path: str | Path | None = None,
    ) -> None:
        selected = str(runtime).strip().lower()
        self._runner: Any
        if selected == "cpu":
            self._runner = MiniFasOnnxRunner(model_path)
        elif selected == "tensorrt":
            if engine_path is None:
                raise ValueError("MiniFAS TensorRT runtime requires an engine path")
            from pipeline.production.recognition.anti_spoof_tensorrt import TensorRTMiniFasRunner

            self._runner = TensorRTMiniFasRunner(engine_path, model_path)
        else:
            raise ValueError("anti-spoof runtime must be 'cpu' or 'tensorrt'")
        self.max_batch_size = int(
            getattr(self._runner, "max_batch_size", MINIFAS_MAX_BATCH_SIZE)
        )
        self.runtime_name = self._runner.runtime_name
        self.batch_seconds: dict[int, float] = {}
        self._warmup()

    def _warmup(self) -> None:
        """Prime every supported live batch shape before cameras can dispatch work."""

        crop = np.zeros((80, 80, 3), dtype=np.uint8)
        for batch_size in range(1, self.max_batch_size + 1):
            self._runner.predict_batch((crop,) * batch_size)
            durations = []
            for _ in range(2):
                started = time.monotonic()
                self._runner.predict_batch((crop,) * batch_size)
                durations.append(time.monotonic() - started)
            self.batch_seconds[batch_size] = max(durations)

    def predict_batch(self, crops: Sequence[np.ndarray]) -> list[AntiSpoofResult]:
        started = time.monotonic()
        results = self._runner.predict_batch(crops)
        if crops:
            elapsed = time.monotonic() - started
            previous = self.batch_seconds.get(len(crops), elapsed)
            self.batch_seconds[len(crops)] = max(elapsed, previous * .98)
        return results

    def close(self) -> None:
        self._runner.close()
