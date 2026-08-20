from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .scrfd_runtime import resolve_face_providers
from ..jetson_performance import is_jetson


ROOT_DIR = Path(__file__).resolve().parents[4]
SCRFD_BATCH_MODEL_PATH = Path(__file__).resolve().parent / "models" / "scrfd_10g_320_batch.onnx"
SCRFD_BATCH_MODEL_SHA256 = "875763ba0b0725de5097f2bf2900fb3690667f53ab0f642a0ad31f94581483f8"
SCRFD_MAX_BATCH_ENV = "SMARTCAMPUS_SCRFD_MAX_BATCH_SIZE"
# B2 is the measured live-coexistence sweet spot. On the Orin Nano Super the
# enrollment forward p95 is ~13.1 ms at B2 versus ~20.3 ms at B4. Seven guided
# frames therefore use B2+B2+B2+B1, adding only ~12 ms total detector time
# while returning the GPU to the 60-FPS camera scheduler much sooner.
JETSON_SCRFD_MAX_BATCH_SIZE = 2


def configured_scrfd_batch_limit() -> int:
    configured = os.environ.get(SCRFD_MAX_BATCH_ENV)
    if configured is not None:
        return max(1, min(7, int(configured)))
    return JETSON_SCRFD_MAX_BATCH_SIZE if is_jetson() else 1


def verified_scrfd_batch_model(path: str | Path = SCRFD_BATCH_MODEL_PATH) -> Path | None:
    model_path = Path(path).expanduser().resolve()
    if not model_path.is_file():
        return None
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if digest != SCRFD_BATCH_MODEL_SHA256:
        raise RuntimeError(
            "Batched SCRFD model failed SHA-256 verification: "
            f"expected {SCRFD_BATCH_MODEL_SHA256}, got {digest}"
        )
    return model_path


@dataclass(slots=True)
class PreparedScrfdBatch:
    blob: np.ndarray
    scales: tuple[float, ...]

    @property
    def batch_size(self) -> int:
        return int(self.blob.shape[0])


def prepare_scrfd_batch(frames: list[np.ndarray]) -> PreparedScrfdBatch:
    if not frames:
        raise ValueError("SCRFD batch cannot be empty")
    prepared: list[np.ndarray] = []
    scales: list[float] = []
    for frame in frames:
        if frame is None or frame.size == 0:
            raise ValueError("SCRFD received an empty frame")
        height, width = frame.shape[:2]
        image_ratio = float(height) / float(width)
        if image_ratio > 1.0:
            new_height = 320
            new_width = int(new_height / image_ratio)
        else:
            new_width = 320
            new_height = int(new_width * image_ratio)
        resized = cv2.resize(frame, (new_width, new_height))
        canvas = np.zeros((320, 320, 3), dtype=np.uint8)
        canvas[:new_height, :new_width] = resized
        prepared.append(canvas)
        scales.append(float(new_height) / float(height))
    blob = cv2.dnn.blobFromImages(
        prepared,
        1.0 / 128.0,
        (320, 320),
        (127.5, 127.5, 127.5),
        swapRB=True,
    ).astype(np.float32, copy=False)
    return PreparedScrfdBatch(blob=blob, scales=tuple(scales))


class BatchedScrfdDetector:
    """True dynamic-batch SCRFD-10G runtime with InsightFace-compatible output."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        providers: tuple[str, ...],
        max_batch_size: int,
        det_thresh: float = 0.5,
        nms_thresh: float = 0.4,
    ) -> None:
        try:
            import onnxruntime as ort
            from insightface.model_zoo.scrfd import SCRFD
        except ImportError as exc:
            raise RuntimeError("Batched SCRFD requires InsightFace and ONNX Runtime") from exc
        verified = verified_scrfd_batch_model(model_path)
        if verified is None:
            raise FileNotFoundError(f"Batched SCRFD model is missing: {model_path}")
        self.model_path = verified
        self.max_batch_size = max(1, min(7, int(max_batch_size)))
        self.det_thresh = float(det_thresh)
        self.nms_thresh = float(nms_thresh)
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=resolve_face_providers(
                providers,
                scrfd_profile_max_batch=self.max_batch_size,
            ),
        )
        input_meta = self.session.get_inputs()[0]
        if input_meta.name != "input.1" or list(input_meta.shape[1:]) != [3, 320, 320]:
            raise RuntimeError(
                f"Unexpected batched SCRFD input contract: {input_meta.name} {input_meta.shape}"
            )
        self.input_name = input_meta.name
        self.output_names = [output.name for output in self.session.get_outputs()]
        self._decoder = SCRFD(session=self.session)
        self._decoder.prepare(
            ctx_id=0,
            input_size=(320, 320),
            det_thresh=self.det_thresh,
            nms_thresh=self.nms_thresh,
        )
        self.models = {"detection": self}
        self._anchor_centers: dict[int, np.ndarray] = {}
        self._io_bindings: dict[int, tuple[Any, Any]] = {}

    def prepare_batch(self, frames: list[np.ndarray]) -> PreparedScrfdBatch:
        if len(frames) > self.max_batch_size:
            raise ValueError(
                f"SCRFD batch {len(frames)} exceeds maximum {self.max_batch_size}"
            )
        return prepare_scrfd_batch(frames)

    def forward_prepared(self, prepared: PreparedScrfdBatch) -> list[np.ndarray]:
        if prepared.batch_size > self.max_batch_size:
            raise ValueError(
                f"SCRFD batch {prepared.batch_size} exceeds maximum {self.max_batch_size}"
            )
        binding_state = self._io_binding(prepared.batch_size)
        if binding_state is None:
            return self.session.run(
                self.output_names,
                {self.input_name: prepared.blob},
            )
        input_value, binding = binding_state
        input_value.update_inplace(prepared.blob)
        self.session.run_with_iobinding(binding)
        return binding.copy_outputs_to_cpu()

    def _io_binding(self, batch_size: int) -> tuple[Any, Any] | None:
        cached = self._io_bindings.get(batch_size)
        if cached is not None:
            return cached
        active = set(self.session.get_providers())
        if not {"TensorrtExecutionProvider", "CUDAExecutionProvider"}.intersection(active):
            return None
        try:
            import onnxruntime as ort

            input_value = ort.OrtValue.ortvalue_from_shape_and_type(
                [batch_size, 3, 320, 320],
                np.float32,
                "cuda",
                0,
            )
            binding = self.session.io_binding()
            binding.bind_ortvalue_input(self.input_name, input_value)
            for output_name in self.output_names:
                binding.bind_output(output_name, "cuda", 0)
            state = (input_value, binding)
            self._io_bindings[batch_size] = state
            return state
        except Exception:
            return None

    def detect_prepared_batch(
        self,
        frames: list[np.ndarray],
        prepared: PreparedScrfdBatch,
        *,
        max_num: int = 0,
        metric: str = "default",
    ) -> list[list[Any]]:
        if len(frames) != prepared.batch_size:
            raise ValueError("SCRFD frame/prepared batch size mismatch")
        outputs = self.forward_prepared(prepared)
        return self.decode_prepared_batch(
            frames,
            prepared,
            outputs,
            max_num=max_num,
            metric=metric,
        )

    def decode_prepared_batch(
        self,
        frames: list[np.ndarray],
        prepared: PreparedScrfdBatch,
        outputs: list[np.ndarray],
        *,
        max_num: int = 0,
        metric: str = "default",
    ) -> list[list[Any]]:
        if len(frames) != prepared.batch_size:
            raise ValueError("SCRFD frame/prepared batch size mismatch")
        return self._decode_faces(frames, prepared.scales, outputs, max_num=max_num, metric=metric)

    def get_batch(
        self,
        frames: list[np.ndarray],
        *,
        max_num: int = 0,
        metric: str = "default",
    ) -> list[list[Any]]:
        prepared = self.prepare_batch(frames)
        return self.detect_prepared_batch(frames, prepared, max_num=max_num, metric=metric)

    def get(self, frame: np.ndarray, max_num: int = 0, det_metric: str = "default") -> list[Any]:
        return self.get_batch([frame], max_num=max_num, metric=det_metric)[0]

    def _anchors(self, stride: int) -> np.ndarray:
        cached = self._anchor_centers.get(stride)
        if cached is not None:
            return cached
        height = 320 // stride
        width = 320 // stride
        centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
        centers = (centers * stride).reshape((-1, 2))
        centers = np.repeat(centers, 2, axis=0)
        self._anchor_centers[stride] = centers
        return centers

    def _decode_faces(
        self,
        frames: list[np.ndarray],
        scales: tuple[float, ...],
        outputs: list[np.ndarray],
        *,
        max_num: int,
        metric: str,
    ) -> list[list[Any]]:
        from insightface.app.common import Face
        from insightface.model_zoo.scrfd import distance2bbox, distance2kps

        result: list[list[Any]] = []
        for batch_index, (frame, scale) in enumerate(zip(frames, scales, strict=True)):
            scores_list: list[np.ndarray] = []
            boxes_list: list[np.ndarray] = []
            kps_list: list[np.ndarray] = []
            for output_index, stride in enumerate((8, 16, 32)):
                scores = np.asarray(outputs[output_index][batch_index]).reshape(-1)
                positive = np.flatnonzero(scores >= self.det_thresh)
                if positive.size == 0:
                    continue
                anchors = self._anchors(stride)[positive]
                bbox_pred = np.asarray(outputs[output_index + 3][batch_index])[positive] * stride
                kps_pred = np.asarray(outputs[output_index + 6][batch_index])[positive] * stride
                scores_list.append(scores[positive, None])
                boxes_list.append(distance2bbox(anchors, bbox_pred) / scale)
                keypoints = distance2kps(anchors, kps_pred).reshape((-1, 5, 2)) / scale
                kps_list.append(keypoints)
            if not scores_list:
                result.append([])
                continue
            scores = np.vstack(scores_list)
            boxes = np.vstack(boxes_list)
            keypoints = np.vstack(kps_list)
            order = scores.ravel().argsort()[::-1]
            pre_det = np.hstack((boxes, scores)).astype(np.float32, copy=False)[order]
            keypoints = keypoints[order]
            keep = self._decoder.nms(pre_det)
            det = pre_det[keep]
            keypoints = keypoints[keep]
            if max_num > 0 and det.shape[0] > max_num:
                area = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
                image_center = np.asarray(
                    [frame.shape[1] // 2, frame.shape[0] // 2],
                    dtype=np.float32,
                )
                centers = np.stack(
                    [(det[:, 0] + det[:, 2]) / 2, (det[:, 1] + det[:, 3]) / 2],
                    axis=1,
                )
                offsets = centers - image_center
                distance = np.sum(np.square(offsets), axis=1)
                values = area if metric == "max" else area - distance * 2.0
                selected = values.argsort()[::-1][:max_num]
                det = det[selected]
                keypoints = keypoints[selected]
            result.append(
                [
                    Face(
                        bbox=det[index, :4],
                        kps=keypoints[index],
                        det_score=det[index, 4],
                    )
                    for index in range(det.shape[0])
                ]
            )
        return result
