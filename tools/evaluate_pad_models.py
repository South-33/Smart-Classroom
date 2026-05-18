"""
Repeatable offline PAD comparison harness.

The purpose of this script is fairness, not convenience. Each runner should
match the model's *official/native* inference assumptions as closely as we can
within SmartCampus2:

  - shared detection source for face-region models: SCRFD via AdaFaceEmbedder
  - model-native crop geometry
  - model-native preprocessing
  - model-native decision threshold

This avoids the earlier mistake of judging every model through a FaceNox-shaped
pipeline.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from smartcampus.backends.factory import create_face_embedder
from smartcampus.config import load_config_payload
from smartcampus.liveness import FaceNoxAdapter
from smartcampus.utils import clamp_box


_FIXTURE_GROUP_FIELDS = ("label", "scenario", "pose", "lighting", "capture", "attack_type")
_DEFAULT_MN3_PATH = _PROJECT_ROOT / "tmp" / "kprokofi_downloads" / "spf_models" / "anti-spoof-mn3.onnx"
_DEFAULT_CVPR24_FACE_SWIN_PATH = _PROJECT_ROOT / "tmp" / "cvpr24_fas" / "face_swin_v2_base.pth"
_DEFAULT_CVPR24_REPO_PATH = _PROJECT_ROOT / "tmp" / "cvpr24_fas"
_DEFAULT_SILENT_FAS_V1SE_PATH = _PROJECT_ROOT / "tmp" / "yakhyo_face_anti_spoofing" / "weights" / "MiniFASNetV1SE.onnx"
_DEFAULT_SILENT_FAS_V2_PATH = _PROJECT_ROOT / "tmp" / "yakhyo_face_anti_spoofing" / "weights" / "MiniFASNetV2.onnx"
_STRESS_PRESETS = (
    "low-light",
    "low-light-noise",
    "motion-blur",
    "glare",
    "compression",
)


@dataclass(frozen=True)
class FixtureSpec:
    file: str
    label: str
    scenario: str
    pose: str | None = None
    lighting: str | None = None
    capture: str | None = None
    attack_type: str | None = None
    subject: str | None = None
    notes: str | None = None
    tags: tuple[str, ...] = ()

    @property
    def expected_live(self) -> bool:
        if self.label == "live":
            return True
        if self.label == "spoof":
            return False
        raise ValueError(f"Unsupported fixture label: {self.label}")


@dataclass(frozen=True)
class DetectionBundle:
    image_name: str
    raw_bbox: tuple[int, int, int, int]
    pad_bbox: tuple[int, int, int, int]
    frame_shape: tuple[int, int]


@dataclass(frozen=True)
class Prediction:
    runner: str
    image_name: str
    expected_live: bool
    predicted_live: bool
    live_score: float
    raw_output: list[float]
    threshold: float
    latency_ms: float
    details: dict[str, object]


def _require_non_empty_crop(crop: np.ndarray | None, context: str) -> np.ndarray:
    if crop is None or crop.size == 0:
        raise RuntimeError(f"{context} produced an empty PAD crop")
    return crop


@dataclass(frozen=True)
class EvaluationCase:
    fixture: FixtureSpec
    image: np.ndarray
    source_file: str
    stress: str | None = None


def _load_fixture_manifest(path: Path) -> list[FixtureSpec]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload.get("fixtures")
    if not isinstance(items, list):
        raise ValueError(f"Fixture manifest at {path} must contain a 'fixtures' list")

    fixtures: list[FixtureSpec] = []
    seen_files: set[str] = set()
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Fixture #{index} in {path} must be an object")

        file_name = str(item.get("file", "")).strip()
        label = str(item.get("label", "")).strip().lower()
        scenario = str(item.get("scenario", "")).strip()
        if not file_name:
            raise ValueError(f"Fixture #{index} in {path} is missing 'file'")
        if label not in {"live", "spoof"}:
            raise ValueError(f"Fixture '{file_name}' in {path} must use label 'live' or 'spoof'")
        if not scenario:
            raise ValueError(f"Fixture '{file_name}' in {path} is missing 'scenario'")
        if file_name in seen_files:
            raise ValueError(f"Duplicate fixture file in {path}: {file_name}")
        seen_files.add(file_name)

        raw_tags = item.get("tags") or []
        if not isinstance(raw_tags, list):
            raise ValueError(f"Fixture '{file_name}' in {path} must use a list for 'tags'")

        fixtures.append(
            FixtureSpec(
                file=file_name,
                label=label,
                scenario=scenario,
                pose=_maybe_str(item.get("pose")),
                lighting=_maybe_str(item.get("lighting")),
                capture=_maybe_str(item.get("capture")),
                attack_type=_maybe_str(item.get("attack_type")),
                subject=_maybe_str(item.get("subject")),
                notes=_maybe_str(item.get("notes")),
                tags=tuple(str(tag).strip() for tag in raw_tags if str(tag).strip()),
            )
        )

    return fixtures


def _maybe_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _load_bgr_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is not None:
        return image
    rgb = np.array(Image.open(path).convert("RGB"))
    return rgb[:, :, ::-1]


def _softmax(raw_output: np.ndarray) -> np.ndarray:
    arr = raw_output.astype(np.float32)
    if abs(float(arr.sum()) - 1.0) > 0.01:
        exp = np.exp(arr - arr.max())
        arr = exp / exp.sum()
    return arr


def _expand_rect_bbox(
    bbox: tuple[int, int, int, int],
    frame_shape: tuple[int, int],
    *,
    expand_x: float,
    expand_y: float,
) -> tuple[int, int, int, int]:
    h, w = frame_shape
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    half_w = bw * expand_x / 2.0
    half_h = bh * expand_y / 2.0
    nx1 = int(round(cx - half_w))
    ny1 = int(round(cy - half_h))
    nx2 = int(round(cx + half_w))
    ny2 = int(round(cy + half_h))
    return clamp_box((nx1, ny1, nx2, ny2), w, h)


def _expand_bbox_pixels(
    bbox: tuple[int, int, int, int],
    frame_shape: tuple[int, int],
    *,
    margin: int,
) -> tuple[int, int, int, int]:
    h, w = frame_shape
    x1, y1, x2, y2 = bbox
    return clamp_box((x1 - margin, y1 - margin, x2 + margin, y2 + margin), w, h)


def _apply_stress(image: np.ndarray, stress: str) -> np.ndarray:
    """Deterministic image stressors for sensitivity testing, not ground truth."""
    if stress == "low-light":
        return np.clip(image.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)
    if stress == "low-light-noise":
        dark = np.clip(image.astype(np.float32) * 0.38, 0, 255)
        rng = np.random.default_rng(1729)
        noise = rng.normal(0.0, 8.0, image.shape).astype(np.float32)
        return np.clip(dark + noise, 0, 255).astype(np.uint8)
    if stress == "motion-blur":
        kernel_size = 9
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        kernel[kernel_size // 2, :] = 1.0 / kernel_size
        return cv2.filter2D(image, -1, kernel)
    if stress == "glare":
        stressed = image.astype(np.float32).copy()
        h, w = image.shape[:2]
        cx, cy = int(w * 0.64), int(h * 0.34)
        radius = max(16, min(w, h) // 7)
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        mask = np.clip(1.0 - dist / radius, 0.0, 1.0) ** 2
        stressed += mask[..., np.newaxis] * 105.0
        return np.clip(stressed, 0, 255).astype(np.uint8)
    if stress == "compression":
        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 35])
        if not ok:
            return image.copy()
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        return image.copy() if decoded is None else decoded
    raise ValueError(f"Unknown stress preset: {stress}")


def _fixture_for_case(fixture: FixtureSpec, stress: str | None) -> FixtureSpec:
    if stress is None:
        return fixture
    tags = tuple(dict.fromkeys((*fixture.tags, "synthetic", f"stress:{stress}")))
    notes = (fixture.notes or "").strip()
    suffix = f"Synthetic stress variant: {stress}."
    return FixtureSpec(
        file=f"{fixture.file}::{stress}",
        label=fixture.label,
        scenario=f"{fixture.scenario}__{stress}",
        pose=fixture.pose,
        lighting=stress if stress in {"low-light", "low-light-noise", "glare"} else fixture.lighting,
        capture=fixture.capture,
        attack_type=fixture.attack_type,
        subject=fixture.subject,
        notes=f"{notes} {suffix}".strip(),
        tags=tags,
    )


def _build_evaluation_cases(
    fixture: FixtureSpec,
    image: np.ndarray,
    stress_presets: list[str],
) -> list[EvaluationCase]:
    cases = [EvaluationCase(fixture=fixture, image=image, source_file=fixture.file)]
    for stress in stress_presets:
        cases.append(
            EvaluationCase(
                fixture=_fixture_for_case(fixture, stress),
                image=_apply_stress(image, stress),
                source_file=fixture.file,
                stress=stress,
            )
        )
    return cases


def _video_fixture_for_frame(
    *,
    video_path: Path,
    label: str,
    frame_index: int,
    timestamp_ms: float | None,
) -> FixtureSpec:
    scenario = f"video_{label}"
    tags = ("local", label, "video_sample")
    return FixtureSpec(
        file=f"{video_path.name}::frame{frame_index:06d}",
        label=label,
        scenario=scenario,
        pose=None,
        lighting=None,
        capture="video",
        attack_type=None if label == "live" else "video_spoof",
        subject=None,
        notes=(
            f"Sampled from {video_path.name} at frame {frame_index}"
            + ("" if timestamp_ms is None else f" ({timestamp_ms:.1f} ms)")
        ),
        tags=tags,
    )


def _iter_video_cases(
    video_paths: list[Path],
    *,
    label: str,
    sample_every: int,
    max_frames_per_video: int | None,
) -> tuple[list[EvaluationCase], list[dict[str, str]]]:
    cases: list[EvaluationCase] = []
    skipped: list[dict[str, str]] = []
    for video_path in video_paths:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            skipped.append({"file": video_path.name, "reason": "video_open_failed"})
            continue
        try:
            frame_index = -1
            sampled = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index += 1
                if frame_index % sample_every != 0:
                    continue
                timestamp_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                fixture = _video_fixture_for_frame(
                    video_path=video_path,
                    label=label,
                    frame_index=frame_index,
                    timestamp_ms=None if timestamp_ms <= 0 else float(timestamp_ms),
                )
                cases.append(
                    EvaluationCase(
                        fixture=fixture,
                        image=frame,
                        source_file=video_path.name,
                        stress=None,
                    )
                )
                sampled += 1
                if max_frames_per_video is not None and sampled >= max_frames_per_video:
                    break
            if sampled == 0:
                skipped.append({"file": video_path.name, "reason": "video_no_sampled_frames"})
        finally:
            capture.release()
    return cases, skipped


class BaseRunner:
    name: str
    threshold: float

    def predict(self, image: np.ndarray, det: DetectionBundle) -> Prediction:
        raise NotImplementedError


class FaceNoxNativeRunner(BaseRunner):
    """
    Official/native FaceNox path:
      - face bbox input
      - square expand factor 1.5 around raw bbox
      - reflect padding
      - /255 only
      - live if live_prob >= 0.5
    """

    name = "FaceNox(native)"
    threshold = 0.5

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        self._adapter = FaceNoxAdapter()
        self._session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name

    def predict(self, image: np.ndarray, det: DetectionBundle) -> Prediction:
        crop = _require_non_empty_crop(
            self._adapter.crop(image, det.raw_bbox, expand=1.5),
            f"{self.name} {det.image_name}",
        )
        tensor = self._adapter.preprocess(crop, 128)
        raw = np.asarray(self._session.run(None, {self._input_name: tensor})[0]).flatten()
        live_prob = self._adapter.interpret(raw)
        return Prediction(
            runner=self.name,
            image_name=det.image_name,
            expected_live=False,  # filled by harness
            predicted_live=live_prob >= self.threshold,
            live_score=float(live_prob),
            raw_output=np.round(raw[:2], 6).tolist(),
            threshold=self.threshold,
            latency_ms=0.0,
            details={"crop_mode": "raw_bbox_square_expand", "input_size": 128},
        )


class FaceNoxSmartCampusRunner(BaseRunner):
    """
    Current tuned SmartCampus path for FaceNox:
      - landmark-guided PAD bbox
      - same FaceNox preprocess/interpreter
      - threshold 0.55 from current config
    """

    name = "FaceNox(smartcampus)"
    threshold = 0.55

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        self._adapter = FaceNoxAdapter()
        self._session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name

    def predict(self, image: np.ndarray, det: DetectionBundle) -> Prediction:
        crop = _require_non_empty_crop(
            self._adapter.crop(image, det.pad_bbox, expand=1.5),
            f"{self.name} {det.image_name}",
        )
        tensor = self._adapter.preprocess(crop, 128)
        raw = np.asarray(self._session.run(None, {self._input_name: tensor})[0]).flatten()
        live_prob = self._adapter.interpret(raw)
        return Prediction(
            runner=self.name,
            image_name=det.image_name,
            expected_live=False,
            predicted_live=live_prob >= self.threshold,
            live_score=float(live_prob),
            raw_output=np.round(raw[:2], 6).tolist(),
            threshold=self.threshold,
            latency_ms=0.0,
            details={"crop_mode": "landmark_pad_bbox_square_expand", "input_size": 128},
        )


class FaceNoxCropPolicyRunner(BaseRunner):
    """FaceNox crop ablation runner for SmartCampus PAD geometry experiments."""

    threshold = 0.55

    def __init__(self, model_path: Path, policy: str) -> None:
        import onnxruntime as ort

        self.policy = policy
        self.name = f"FaceNox({policy})"
        self._adapter = FaceNoxAdapter()
        self._session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name

    def _score_crop(self, image: np.ndarray, bbox: tuple[int, int, int, int], expand: float) -> tuple[float, list[float]]:
        crop = _require_non_empty_crop(
            self._adapter.crop(image, bbox, expand=expand),
            f"{self.name} bbox={bbox} expand={expand}",
        )
        tensor = self._adapter.preprocess(crop, 128)
        raw = np.asarray(self._session.run(None, {self._input_name: tensor})[0]).flatten()
        return float(self._adapter.interpret(raw)), np.round(raw[:2], 6).tolist()

    def _policy_scores(self, image: np.ndarray, det: DetectionBundle) -> list[tuple[str, float, list[float]]]:
        if self.policy == "raw-tight":
            score, raw = self._score_crop(image, det.raw_bbox, 1.1)
            return [("raw_bbox_square_expand_1.1", score, raw)]
        if self.policy == "raw-native":
            score, raw = self._score_crop(image, det.raw_bbox, 1.5)
            return [("raw_bbox_square_expand_1.5", score, raw)]
        if self.policy == "raw-loose":
            score, raw = self._score_crop(image, det.raw_bbox, 2.2)
            return [("raw_bbox_square_expand_2.2", score, raw)]
        if self.policy == "pad-current":
            score, raw = self._score_crop(image, det.pad_bbox, 1.5)
            return [("landmark_pad_bbox_square_expand_1.5", score, raw)]
        if self.policy == "pad-loose":
            score, raw = self._score_crop(image, det.pad_bbox, 2.2)
            return [("landmark_pad_bbox_square_expand_2.2", score, raw)]
        if self.policy == "pad-current-or-raw-native":
            pad_score, pad_raw = self._score_crop(image, det.pad_bbox, 1.5)
            raw_score, raw_raw = self._score_crop(image, det.raw_bbox, 1.5)
            return [
                ("landmark_pad_bbox_square_expand_1.5", pad_score, pad_raw),
                ("raw_bbox_square_expand_1.5", raw_score, raw_raw),
            ]
        if self.policy == "pad-current-or-raw-loose":
            pad_score, pad_raw = self._score_crop(image, det.pad_bbox, 1.5)
            loose_score, loose_raw = self._score_crop(image, det.raw_bbox, 2.2)
            return [
                ("landmark_pad_bbox_square_expand_1.5", pad_score, pad_raw),
                ("raw_bbox_square_expand_2.2", loose_score, loose_raw),
            ]
        raise ValueError(f"Unknown FaceNox crop policy: {self.policy}")

    def predict(self, image: np.ndarray, det: DetectionBundle) -> Prediction:
        scores = self._policy_scores(image, det)
        selected = max(scores, key=lambda item: item[1])
        live_prob = selected[1]
        return Prediction(
            runner=self.name,
            image_name=det.image_name,
            expected_live=False,
            predicted_live=live_prob >= self.threshold,
            live_score=live_prob,
            raw_output=selected[2],
            threshold=self.threshold,
            latency_ms=0.0,
            details={
                "policy": self.policy,
                "crop_mode": selected[0],
                "all_scores": [
                    {"crop_mode": mode, "live_score": round(score, 6), "raw_output": raw}
                    for mode, score, raw in scores
                ],
                "input_size": 128,
            },
        )


class MN3NativeRunner(BaseRunner):
    """
    Native kprokofi MN3 assumptions from official demo/wrappers:
      - face detector expands bbox by (1.1x width, 1.05x height)
      - resize interpolation = INTER_CUBIC
      - RGB mean/std = CelebA-Spoof stats
      - decision: spoof if spoof_prob > 0.4, else real
        -> live if live_prob >= 0.6
    """

    name = "MN3(native)"
    threshold = 0.6

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        self._session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        self._mean = np.array([0.5931, 0.4690, 0.4229], dtype=np.float32).reshape(3, 1, 1)
        self._std = np.array([0.2471, 0.2214, 0.2157], dtype=np.float32).reshape(3, 1, 1)

    def predict(self, image: np.ndarray, det: DetectionBundle) -> Prediction:
        x1, y1, x2, y2 = _expand_rect_bbox(
            det.raw_bbox,
            det.frame_shape,
            expand_x=1.1,
            expand_y=1.05,
        )
        crop = image[y1:y2, x1:x2]
        crop = _require_non_empty_crop(crop, f"{self.name} {det.image_name}")
        rgb = cv2.cvtColor(
            cv2.resize(crop, (128, 128), interpolation=cv2.INTER_CUBIC),
            cv2.COLOR_BGR2RGB,
        )
        tensor = (rgb.transpose(2, 0, 1).astype(np.float32) / 255.0 - self._mean) / self._std
        tensor = tensor[np.newaxis]
        raw = np.asarray(self._session.run(None, {self._input_name: tensor})[0]).flatten()
        probs = _softmax(raw[:2])
        live_prob = float(probs[0])
        return Prediction(
            runner=self.name,
            image_name=det.image_name,
            expected_live=False,
            predicted_live=live_prob >= self.threshold,
            live_score=live_prob,
            raw_output=np.round(probs[:2], 6).tolist(),
            threshold=self.threshold,
            latency_ms=0.0,
            details={
                "crop_mode": "raw_bbox_detector_expand_1.1x1.05",
                "input_size": 128,
                "interpolation": "INTER_CUBIC",
            },
        )


class SilentFASOnnxRunner(BaseRunner):
    """
    yakhyo/Silent-FAS ONNX assumptions from onnx_inference.py:
      - raw face bbox converted to xywh
      - crop scale 4.0 for V1SE, 2.7 for V2
      - resize to model input size
      - BGR input, CHW float32, no /255 normalization
      - output index 1 is Real
    """

    threshold = 0.5

    def __init__(
        self,
        model_path: Path,
        *,
        variant: str,
        scale: float,
        bbox_mode: str = "raw",
    ) -> None:
        import onnxruntime as ort

        if bbox_mode not in {"raw", "pad"}:
            raise ValueError(f"Unsupported SilentFAS bbox_mode: {bbox_mode}")
        default_scale = 4.0 if variant == "v1se" else 2.7
        if bbox_mode == "raw" and scale == default_scale:
            self.name = f"SilentFAS({variant})"
        else:
            self.name = f"SilentFAS({variant},{bbox_mode},scale={scale:g})"
        self.scale = scale
        self.bbox_mode = bbox_mode
        self._session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        input_cfg = self._session.get_inputs()[0]
        self._input_name = input_cfg.name
        raw_size = input_cfg.shape[2:]
        if len(raw_size) != 2 or any(not isinstance(dim, int) for dim in raw_size):
            raise RuntimeError(f"{self.name} must have static CHW input size, got {input_cfg.shape}")
        self._input_h = int(raw_size[0])
        self._input_w = int(raw_size[1])
        self._output_name = self._session.get_outputs()[0].name

    @staticmethod
    def _xyxy_to_xywh(bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = bbox
        return (x1, y1, x2 - x1, y2 - y1)

    def _crop_face(self, image: np.ndarray, bbox_xywh: tuple[int, int, int, int]) -> np.ndarray:
        src_h, src_w = image.shape[:2]
        x, y, box_w, box_h = bbox_xywh
        if box_w <= 0 or box_h <= 0:
            raise RuntimeError(f"{self.name} received invalid bbox: {bbox_xywh}")

        scale = min((src_h - 1) / box_h, (src_w - 1) / box_w, self.scale)
        new_w = box_w * scale
        new_h = box_h * scale
        center_x = x + box_w / 2
        center_y = y + box_h / 2

        x1 = max(0, int(center_x - new_w / 2))
        y1 = max(0, int(center_y - new_h / 2))
        x2 = min(src_w - 1, int(center_x + new_w / 2))
        y2 = min(src_h - 1, int(center_y + new_h / 2))
        crop = _require_non_empty_crop(image[y1 : y2 + 1, x1 : x2 + 1], f"{self.name} crop")
        return cv2.resize(crop, (self._input_w, self._input_h))

    def predict(self, image: np.ndarray, det: DetectionBundle) -> Prediction:
        source_bbox = det.pad_bbox if self.bbox_mode == "pad" else det.raw_bbox
        crop = self._crop_face(image, self._xyxy_to_xywh(source_bbox))
        tensor = crop.astype(np.float32).transpose(2, 0, 1)[np.newaxis]
        raw = np.asarray(self._session.run([self._output_name], {self._input_name: tensor})[0])
        probs = _softmax(raw.reshape(1, -1)[0])
        live_prob = float(probs[1])
        return Prediction(
            runner=self.name,
            image_name=det.image_name,
            expected_live=False,
            predicted_live=live_prob >= self.threshold,
            live_score=live_prob,
            raw_output=np.round(probs[:2], 6).tolist(),
            threshold=self.threshold,
            latency_ms=0.0,
            details={
                "crop_mode": f"{self.bbox_mode}_bbox_xywh_scale_{self.scale:g}",
                "input_size": [self._input_w, self._input_h],
                "live_index": 1,
            },
        )


class CVPR24FullResNetRunner(BaseRunner):
    """
    Official CVPR24 general-scenario full-image ResNet50 assumptions:
      - full image input
      - resize 224x224
      - RGB ImageNet mean/std
      - live=0 / spoof=1
      - decision by argmax / 0.5 boundary
    """

    name = "CVPR24(full_resnet50)"
    threshold = 0.5

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        self._session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    def predict(self, image: np.ndarray, det: DetectionBundle) -> Prediction:
        rgb = cv2.cvtColor(
            cv2.resize(image, (224, 224), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )
        tensor = (rgb.transpose(2, 0, 1).astype(np.float32) / 255.0 - self._mean) / self._std
        tensor = tensor[np.newaxis]
        raw = np.asarray(self._session.run(None, {self._input_name: tensor})[0]).flatten()
        probs = _softmax(raw[:2])
        live_prob = float(probs[0])
        return Prediction(
            runner=self.name,
            image_name=det.image_name,
            expected_live=False,
            predicted_live=live_prob >= self.threshold,
            live_score=live_prob,
            raw_output=np.round(probs[:2], 6).tolist(),
            threshold=self.threshold,
            latency_ms=0.0,
            details={"crop_mode": "full_frame", "input_size": 224},
        )


class CVPR24FaceSwinRunner(BaseRunner):
    """
    Official CVPR24 face-area Swin-v2 assumptions:
      - detected face crop with fixed 20px margin
      - resize 224x224
      - RGB ImageNet mean/std
      - live=0 / spoof=1
      - decision by argmax / 0.5 boundary

    The upstream Swin-v2 implementation hardcodes CUDA tensors in forward(),
    so this native path currently requires CUDA for a faithful load/inference.
    """

    name = "CVPR24(face_swin_v2_base)"
    threshold = 0.5

    def __init__(self, weights_path: Path, repo_root: Path) -> None:
        import torch

        if not weights_path.exists():
            raise FileNotFoundError(weights_path)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for CVPR24 face_swin_v2_base native inference")

        repo_path = str(repo_root)
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
        from nets.utils import get_model, load_pretrain  # type: ignore

        self._torch = torch
        self._device = torch.device("cuda")
        model = get_model("swin_v2_b", num_classes=2)
        model = load_pretrain(str(weights_path), model)
        model = model.to(self._device)
        model.eval()
        self._model = model
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    def predict(self, image: np.ndarray, det: DetectionBundle) -> Prediction:
        x1, y1, x2, y2 = _expand_bbox_pixels(det.raw_bbox, det.frame_shape, margin=20)
        crop = image[y1:y2, x1:x2]
        crop = _require_non_empty_crop(crop, f"{self.name} {det.image_name}")
        rgb = cv2.cvtColor(
            cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )
        tensor = (rgb.transpose(2, 0, 1).astype(np.float32) / 255.0 - self._mean) / self._std
        batched = self._torch.from_numpy(tensor[np.newaxis]).to(self._device)
        with self._torch.inference_mode():
            _, logits = self._model(batched)
            probs = self._torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        live_prob = float(probs[0])
        return Prediction(
            runner=self.name,
            image_name=det.image_name,
            expected_live=False,
            predicted_live=live_prob >= self.threshold,
            live_score=live_prob,
            raw_output=np.round(probs[:2], 6).tolist(),
            threshold=self.threshold,
            latency_ms=0.0,
            details={
                "crop_mode": "raw_bbox_plus_20px",
                "input_size": 224,
                "runtime": "native_pytorch_cuda",
            },
        )


def _prediction_with_expected(pred: Prediction, expected_live: bool) -> Prediction:
    return Prediction(
        runner=pred.runner,
        image_name=pred.image_name,
        expected_live=expected_live,
        predicted_live=pred.predicted_live,
        live_score=pred.live_score,
        raw_output=pred.raw_output,
        threshold=pred.threshold,
        latency_ms=pred.latency_ms,
        details=pred.details,
    )


def _timed_prediction(
    runner: BaseRunner,
    image: np.ndarray,
    bundle: DetectionBundle,
    expected_live: bool,
) -> Prediction:
    started = time.perf_counter()
    pred = runner.predict(image, bundle)
    latency_ms = (time.perf_counter() - started) * 1000.0
    pred = _prediction_with_expected(pred, expected_live)
    return Prediction(
        runner=pred.runner,
        image_name=pred.image_name,
        expected_live=pred.expected_live,
        predicted_live=pred.predicted_live,
        live_score=pred.live_score,
        raw_output=pred.raw_output,
        threshold=pred.threshold,
        latency_ms=latency_ms,
        details=pred.details,
    )


def _new_bucket() -> dict[str, Any]:
    return {
        "correct": 0,
        "total": 0,
        "accuracy": None,
        "balanced_accuracy": None,
        "live_total": 0,
        "live_false_rejects": 0,
        "live_false_reject_rate": None,
        "spoof_total": 0,
        "spoof_false_accepts": 0,
        "spoof_false_accept_rate": None,
        "latency_ms_avg": None,
        "_latency_ms_sum": 0.0,
    }


def _finalize_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    out = dict(bucket)
    total = int(out["total"])
    live_total = int(out["live_total"])
    spoof_total = int(out["spoof_total"])
    out["accuracy"] = (out["correct"] / total) if total else None
    out["live_false_reject_rate"] = (
        out["live_false_rejects"] / live_total if live_total else None
    )
    out["spoof_false_accept_rate"] = (
        out["spoof_false_accepts"] / spoof_total if spoof_total else None
    )
    if live_total and spoof_total:
        live_true_accept_rate = 1.0 - float(out["live_false_reject_rate"])
        spoof_true_reject_rate = 1.0 - float(out["spoof_false_accept_rate"])
        out["balanced_accuracy"] = (live_true_accept_rate + spoof_true_reject_rate) / 2.0
    out["latency_ms_avg"] = out["_latency_ms_sum"] / total if total else None
    out.pop("_latency_ms_sum", None)
    return out


def _update_bucket(bucket: dict[str, Any], pred: Prediction) -> None:
    is_correct = pred.predicted_live is pred.expected_live
    bucket["correct"] += int(is_correct)
    bucket["total"] += 1
    bucket["_latency_ms_sum"] += float(pred.latency_ms)
    if pred.expected_live:
        bucket["live_total"] += 1
        bucket["live_false_rejects"] += int(not pred.predicted_live)
    else:
        bucket["spoof_total"] += 1
        bucket["spoof_false_accepts"] += int(pred.predicted_live)


def _fixture_groups(fixture: FixtureSpec) -> list[tuple[str, str]]:
    groups = [("overall", "all")]
    for field_name in _FIXTURE_GROUP_FIELDS:
        value = getattr(fixture, field_name)
        if value:
            groups.append((field_name, str(value)))
    for tag in fixture.tags:
        groups.append(("tag", tag))
    return groups


def _summarize_predictions(
    fixtures: list[FixtureSpec],
    predictions: list[Prediction],
) -> dict[str, Any]:
    fixture_by_name = {fixture.file: fixture for fixture in fixtures}
    summary: dict[str, dict[str, Any]] = {}

    for pred in predictions:
        runner_summary = summary.setdefault(
            pred.runner,
            {
                "overall": _new_bucket(),
                "by_field": defaultdict(dict),
                "incorrect": [],
            },
        )
        is_correct = pred.predicted_live is pred.expected_live
        _update_bucket(runner_summary["overall"], pred)

        fixture = fixture_by_name.get(pred.image_name)
        if fixture is None:
            continue

        for field_name, value in _fixture_groups(fixture):
            buckets = runner_summary["by_field"][field_name]
            bucket = buckets.setdefault(value, _new_bucket())
            _update_bucket(bucket, pred)

        if not is_correct:
            runner_summary["incorrect"].append(
                {
                    "file": pred.image_name,
                    "expected": "live" if pred.expected_live else "spoof",
                    "predicted": "live" if pred.predicted_live else "spoof",
                    "live_score": round(pred.live_score, 6),
                    "scenario": fixture.scenario,
                    "pose": fixture.pose,
                    "lighting": fixture.lighting,
                    "capture": fixture.capture,
                    "attack_type": fixture.attack_type,
                    "tags": list(fixture.tags),
                }
            )

    finalized: dict[str, Any] = {}
    for runner_name, runner_summary in summary.items():
        by_field = {}
        for field_name, buckets in runner_summary["by_field"].items():
            by_field[field_name] = {
                value: _finalize_bucket(bucket)
                for value, bucket in sorted(buckets.items())
            }
        finalized[runner_name] = {
            "overall": _finalize_bucket(runner_summary["overall"]),
            "by_field": by_field,
            "incorrect": runner_summary["incorrect"],
        }
    return finalized


def _bucket_for_threshold(predictions: list[Prediction], threshold: float) -> dict[str, Any]:
    bucket = _new_bucket()
    for pred in predictions:
        adjusted = Prediction(
            runner=pred.runner,
            image_name=pred.image_name,
            expected_live=pred.expected_live,
            predicted_live=pred.live_score >= threshold,
            live_score=pred.live_score,
            raw_output=pred.raw_output,
            threshold=threshold,
            latency_ms=pred.latency_ms,
            details=pred.details,
        )
        _update_bucket(bucket, adjusted)
    return _finalize_bucket(bucket)


def _threshold_candidates(predictions: list[Prediction]) -> list[float]:
    candidates = {0.0, 1.0}
    scores = sorted({float(pred.live_score) for pred in predictions if np.isfinite(pred.live_score)})
    for score in scores:
        candidates.add(max(0.0, min(1.0, score)))
    for left, right in zip(scores, scores[1:]):
        candidates.add(max(0.0, min(1.0, (left + right) / 2.0)))
    return sorted(candidates)


def _threshold_sweep(predictions: list[Prediction]) -> dict[str, Any]:
    by_runner: dict[str, list[Prediction]] = defaultdict(list)
    for pred in predictions:
        by_runner[pred.runner].append(pred)

    sweep: dict[str, Any] = {}
    for runner_name, runner_preds in by_runner.items():
        rows = []
        for threshold in _threshold_candidates(runner_preds):
            bucket = _bucket_for_threshold(runner_preds, threshold)
            rows.append({"threshold": threshold, **bucket})

        def _rank_accuracy(row: dict[str, Any]) -> tuple[float, float, float]:
            return (
                float(row["accuracy"] or 0.0),
                -float(row["live_false_reject_rate"] or 0.0),
                -float(row["spoof_false_accept_rate"] or 0.0),
            )

        def _rank_balanced_accuracy(row: dict[str, Any]) -> tuple[float, float, float]:
            return (
                float(row["balanced_accuracy"] or 0.0),
                -float(row["live_false_reject_rate"] or 0.0),
                -float(row["spoof_false_accept_rate"] or 0.0),
            )

        far_zero_rows = [row for row in rows if row["spoof_false_accepts"] == 0]
        live_zero_rows = [row for row in rows if row["live_false_rejects"] == 0]
        sweep[runner_name] = {
            "best_accuracy": max(rows, key=_rank_accuracy) if rows else None,
            "best_balanced_accuracy": max(rows, key=_rank_balanced_accuracy) if rows else None,
            "best_spoof_far_zero": (
                min(
                    far_zero_rows,
                    key=lambda row: (
                        float(row["live_false_reject_rate"] or 0.0),
                        -float(row["accuracy"] or 0.0),
                        float(row["threshold"]),
                    ),
                )
                if far_zero_rows
                else None
            ),
            "best_live_frr_zero": (
                min(
                    live_zero_rows,
                    key=lambda row: (
                        float(row["spoof_false_accept_rate"] or 0.0),
                        -float(row["accuracy"] or 0.0),
                        -float(row["threshold"]),
                    ),
                )
                if live_zero_rows
                else None
            ),
        }
    return sweep


def _fmt_rate(value: object) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.2%}"


def _print_threshold_sweep(sweep: dict[str, Any]) -> None:
    if not sweep:
        return
    print("\nThreshold sweep")
    for runner_name, runner_sweep in sweep.items():
        print(f"  {runner_name}")
        for label, row in (
            ("best accuracy", runner_sweep.get("best_accuracy")),
            ("best balanced", runner_sweep.get("best_balanced_accuracy")),
            ("best FAR=0", runner_sweep.get("best_spoof_far_zero")),
            ("best FRR=0", runner_sweep.get("best_live_frr_zero")),
        ):
            if row is None:
                print(f"    {label:<13} n/a")
                continue
            print(
                f"    {label:<13} th={row['threshold']:.6f} "
                f"acc={_fmt_rate(row['accuracy'])} "
                f"bal_acc={_fmt_rate(row['balanced_accuracy'])} "
                f"live_FRR={_fmt_rate(row['live_false_reject_rate'])} "
                f"spoof_FAR={_fmt_rate(row['spoof_false_accept_rate'])}"
            )


def _print_summary(summary: dict[str, Any]) -> None:
    print("\nSummary")
    for runner_name, runner_summary in summary.items():
        overall = runner_summary["overall"]
        print(
            f"  {runner_name:<22} "
            f"{overall['correct']}/{overall['total']} correct "
            f"live_FRR={overall['live_false_reject_rate'] if overall['live_false_reject_rate'] is not None else 'n/a'} "
            f"spoof_FAR={overall['spoof_false_accept_rate'] if overall['spoof_false_accept_rate'] is not None else 'n/a'} "
            f"latency={overall['latency_ms_avg']:.2f}ms"
        )

        for field_name in ("scenario", "pose", "lighting", "attack_type"):
            buckets = runner_summary["by_field"].get(field_name)
            if not buckets:
                continue
            print(f"    by {field_name}:")
            for value, bucket in buckets.items():
                print(
                    f"      {value:<28} "
                    f"{bucket['correct']}/{bucket['total']} "
                    f"({bucket['accuracy']:.2%})"
                )

        incorrect = runner_summary["incorrect"]
        if incorrect:
            print("    misses:")
            for miss in incorrect:
                print(
                    f"      {miss['file']}: expected={miss['expected']} "
                    f"predicted={miss['predicted']} live={miss['live_score']:.4f} "
                    f"scenario={miss['scenario']}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair offline PAD comparison harness")
    parser.add_argument(
        "--fixtures-dir",
        default=str(_PROJECT_ROOT / "Liveness test"),
        help="Fixture image directory",
    )
    parser.add_argument(
        "--facenox",
        default=str(_PROJECT_ROOT / "data" / "models" / "antispoof.onnx"),
        help="FaceNox ONNX path",
    )
    parser.add_argument(
        "--mn3",
        default=str(_DEFAULT_MN3_PATH),
        help="Official MN3 ONNX path (optional local asset; skipped if missing)",
    )
    parser.add_argument(
        "--silent-fas-v1se",
        default=str(_DEFAULT_SILENT_FAS_V1SE_PATH),
        help="yakhyo/Silent-FAS MiniFASNetV1SE ONNX path (optional local asset)",
    )
    parser.add_argument(
        "--silent-fas-v2",
        default=str(_DEFAULT_SILENT_FAS_V2_PATH),
        help="yakhyo/Silent-FAS MiniFASNetV2 ONNX path (optional local asset)",
    )
    parser.add_argument(
        "--cvpr24",
        default=str(_PROJECT_ROOT / "data" / "models" / "full_resnet50.onnx"),
        help="Official exported CVPR24 full_resnet50 ONNX path",
    )
    parser.add_argument(
        "--cvpr24-face-swin",
        default=str(_DEFAULT_CVPR24_FACE_SWIN_PATH),
        help="Official CVPR24 face-area Swin-v2 weight path (optional local asset)",
    )
    parser.add_argument(
        "--cvpr24-repo",
        default=str(_DEFAULT_CVPR24_REPO_PATH),
        help="Official CVPR24 repo clone used for native face-area Swin inference",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Fixture manifest JSON path (defaults to <fixtures-dir>/manifest.json)",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional JSON output path for the full report",
    )
    parser.add_argument(
        "--include-videos",
        action="store_true",
        help="Also sample videos from fixtures-dir and evaluate sampled frames.",
    )
    parser.add_argument(
        "--video",
        action="append",
        default=[],
        help="Specific video path to sample. Can be passed multiple times.",
    )
    parser.add_argument(
        "--video-label",
        choices=("live", "spoof"),
        default="live",
        help="Ground-truth label for sampled video frames.",
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=30,
        help="Sample every Nth video frame when --include-videos or --video is used.",
    )
    parser.add_argument(
        "--max-video-samples",
        type=int,
        default=None,
        help="Maximum sampled frames per video.",
    )
    parser.add_argument(
        "--stress",
        action="append",
        choices=_STRESS_PRESETS,
        default=[],
        help="Add a deterministic synthetic stress variant for every fixture",
    )
    parser.add_argument(
        "--facenox-crop-ablation",
        action="store_true",
        help="Add experimental FaceNox crop policy runners",
    )
    parser.add_argument(
        "--silent-fas-crop-ablation",
        action="store_true",
        help="Add experimental Silent-FAS bbox/scale runners",
    )
    parser.add_argument(
        "--facenox-only",
        action="store_true",
        help="Only run FaceNox runners; useful for crop/stress experiments",
    )
    args = parser.parse_args()

    fixture_dir = Path(args.fixtures_dir)
    manifest_path = Path(args.manifest) if args.manifest else fixture_dir / "manifest.json"
    fixtures = _load_fixture_manifest(manifest_path)
    if args.sample_every < 1:
        raise SystemExit("--sample-every must be >= 1")
    if args.max_video_samples is not None and args.max_video_samples < 1:
        raise SystemExit("--max-video-samples must be >= 1 when provided")
    config = load_config_payload({})
    embedder = create_face_embedder(config)

    runners: list[BaseRunner] = []
    runner_init_failures: list[str] = []
    unavailable_optional_runners: list[str] = []

    def _try_add(name: str, factory: callable) -> None:
        try:
            runners.append(factory())
        except Exception as exc:
            runner_init_failures.append(f"{name}: {exc}")

    def _skip_optional(name: str, reason: str) -> None:
        unavailable_optional_runners.append(f"{name}: {reason}")

    _try_add("FaceNox(native)", lambda: FaceNoxNativeRunner(Path(args.facenox)))
    _try_add("FaceNox(smartcampus)", lambda: FaceNoxSmartCampusRunner(Path(args.facenox)))
    if args.facenox_crop_ablation:
        for policy in (
            "raw-tight",
            "raw-native",
            "raw-loose",
            "pad-current",
            "pad-loose",
            "pad-current-or-raw-native",
            "pad-current-or-raw-loose",
        ):
            _try_add(
                f"FaceNox({policy})",
                lambda policy=policy: FaceNoxCropPolicyRunner(Path(args.facenox), policy),
            )
    if not args.facenox_only:
        mn3_path = Path(args.mn3)
        if mn3_path.exists():
            _try_add("MN3(native)", lambda: MN3NativeRunner(mn3_path))
        else:
            _skip_optional("MN3(native)", f"missing asset: {mn3_path}")
        silent_fas_v1se_path = Path(args.silent_fas_v1se)
        if silent_fas_v1se_path.exists():
            _try_add(
                "SilentFAS(v1se)",
                lambda: SilentFASOnnxRunner(silent_fas_v1se_path, variant="v1se", scale=4.0),
            )
        else:
            _skip_optional("SilentFAS(v1se)", f"missing asset: {silent_fas_v1se_path}")
        silent_fas_v2_path = Path(args.silent_fas_v2)
        if silent_fas_v2_path.exists():
            _try_add(
                "SilentFAS(v2)",
                lambda: SilentFASOnnxRunner(silent_fas_v2_path, variant="v2", scale=2.7),
            )
        else:
            _skip_optional("SilentFAS(v2)", f"missing asset: {silent_fas_v2_path}")
        if args.silent_fas_crop_ablation:
            if silent_fas_v2_path.exists():
                for bbox_mode, scale in (
                    ("raw", 1.8),
                    ("raw", 2.2),
                    ("raw", 3.2),
                    ("raw", 4.0),
                    ("pad", 1.8),
                    ("pad", 2.2),
                    ("pad", 2.7),
                    ("pad", 3.2),
                    ("pad", 4.0),
                ):
                    _try_add(
                        f"SilentFAS(v2,{bbox_mode},scale={scale:g})",
                        lambda bbox_mode=bbox_mode, scale=scale: SilentFASOnnxRunner(
                            silent_fas_v2_path,
                            variant="v2",
                            scale=scale,
                            bbox_mode=bbox_mode,
                        ),
                    )
            if silent_fas_v1se_path.exists():
                for bbox_mode, scale in (
                    ("raw", 2.7),
                    ("pad", 2.7),
                    ("pad", 4.0),
                ):
                    _try_add(
                        f"SilentFAS(v1se,{bbox_mode},scale={scale:g})",
                        lambda bbox_mode=bbox_mode, scale=scale: SilentFASOnnxRunner(
                            silent_fas_v1se_path,
                            variant="v1se",
                            scale=scale,
                            bbox_mode=bbox_mode,
                        ),
                    )
        _try_add("CVPR24(full_resnet50)", lambda: CVPR24FullResNetRunner(Path(args.cvpr24)))
        cvpr24_face_swin_path = Path(args.cvpr24_face_swin)
        cvpr24_repo_path = Path(args.cvpr24_repo)
        if not cvpr24_face_swin_path.exists():
            _skip_optional(
                "CVPR24(face_swin_v2_base)",
                f"missing asset: {cvpr24_face_swin_path}",
            )
        elif not cvpr24_repo_path.exists():
            _skip_optional(
                "CVPR24(face_swin_v2_base)",
                f"missing repo clone: {cvpr24_repo_path}",
            )
        else:
            _try_add(
                "CVPR24(face_swin_v2_base)",
                lambda: CVPR24FaceSwinRunner(cvpr24_face_swin_path, cvpr24_repo_path),
            )

    if not runners:
        raise SystemExit("No PAD runners available; check configured model paths.")

    report: list[Prediction] = []
    evaluated_fixtures: list[FixtureSpec] = []
    skipped: list[dict[str, str]] = []

    stress_presets = list(dict.fromkeys(args.stress))
    image_cases: list[EvaluationCase] = []

    for fixture in fixtures:
        path = fixture_dir / fixture.file
        if not path.exists():
            skipped.append({"file": fixture.file, "reason": "missing_file"})
            continue
        image = _load_bgr_image(path)
        image_cases.extend(_build_evaluation_cases(fixture, image, stress_presets))

    video_paths = [Path(item) for item in args.video]
    if args.include_videos:
        video_paths.extend(
            sorted(
                path
                for path in fixture_dir.iterdir()
                if path.is_file() and path.suffix.lower() in {".mkv", ".mov", ".mp4", ".avi"}
            )
        )
    video_paths = list(dict.fromkeys(path.resolve() for path in video_paths))
    video_cases, video_skips = _iter_video_cases(
        video_paths,
        label=args.video_label,
        sample_every=args.sample_every,
        max_frames_per_video=args.max_video_samples,
    )
    skipped.extend(video_skips)

    all_cases = [*image_cases, *video_cases]

    for case in all_cases:
        det, rejection = embedder.detect_best(case.image)  # type: ignore[attr-defined]
        if det is None:
            print(f"{case.fixture.file}: detect_best failed ({rejection})")
            skipped.append(
                {
                    "file": case.fixture.file,
                    "source_file": case.source_file,
                    "stress": case.stress or "",
                    "reason": f"detect_best_failed:{rejection or 'unknown'}",
                }
            )
            continue

        evaluated_fixtures.append(case.fixture)
        bundle = DetectionBundle(
            image_name=case.fixture.file,
            raw_bbox=det.bbox,
            pad_bbox=det.pad_bbox,
            frame_shape=case.image.shape[:2],
        )

        print(case.fixture.file)
        for runner in runners:
            pred = _timed_prediction(runner, case.image, bundle, case.fixture.expected_live)
            report.append(pred)
            print(
                f"  {runner.name:<30} live={pred.live_score:.4f} "
                f"pred={'LIVE' if pred.predicted_live else 'SPOOF'} "
                f"expected={'LIVE' if case.fixture.expected_live else 'SPOOF'} "
                f"latency={pred.latency_ms:.2f}ms raw={pred.raw_output}"
            )

    summary = _summarize_predictions(evaluated_fixtures, report)
    threshold_sweep = _threshold_sweep(report)
    _print_summary(summary)
    _print_threshold_sweep(threshold_sweep)
    if unavailable_optional_runners:
        print("Unavailable optional runners")
        for item in unavailable_optional_runners:
            print(f"  {item}")
    if runner_init_failures:
        print("Runner init failures")
        for item in runner_init_failures:
            print(f"  {item}")
    if skipped:
        print("Skipped")
        for item in skipped:
            print(f"  {item['file']}: {item['reason']}")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "manifest": str(manifest_path),
            "stress_presets": stress_presets,
            "video_settings": {
                "included_videos": [str(path) for path in video_paths],
                "video_label": args.video_label,
                "sample_every": args.sample_every,
                "max_video_samples": args.max_video_samples,
            },
            "fixtures": [asdict(fixture) for fixture in evaluated_fixtures],
            "unavailable_optional_runners": unavailable_optional_runners,
            "runner_init_failures": runner_init_failures,
            "skipped": skipped,
            "summary": summary,
            "threshold_sweep": threshold_sweep,
            "predictions": [asdict(pred) for pred in report],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved report: {out_path}")


if __name__ == "__main__":
    main()
