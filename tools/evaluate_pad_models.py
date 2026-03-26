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
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from smartcampus.backends.factory import create_face_embedder
from smartcampus.config import load_config_payload
from smartcampus.liveness import FaceNoxAdapter
from smartcampus.utils import clamp_box


_EXPECTED_IS_LIVE: dict[str, bool] = {
    "image of man on phone.png": False,
    "man on monitor taken on iphone.jpg": False,
    "picture of man.jpg": True,
    "real chin down.png": True,
    "real chin up.png": True,
    "real human frontal screenshot.png": True,
    "real side face.png": True,
}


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
    details: dict[str, object]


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
        crop = self._adapter.crop(image, det.raw_bbox, expand=1.5)
        assert crop is not None and crop.size > 0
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
        crop = self._adapter.crop(image, det.pad_bbox, expand=1.5)
        assert crop is not None and crop.size > 0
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
            details={"crop_mode": "landmark_pad_bbox_square_expand", "input_size": 128},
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
        assert crop.size > 0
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
            details={
                "crop_mode": "raw_bbox_detector_expand_1.1x1.05",
                "input_size": 128,
                "interpolation": "INTER_CUBIC",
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
            details={"crop_mode": "full_frame", "input_size": 224},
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
        details=pred.details,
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
        default=str(_PROJECT_ROOT / "tmp" / "kprokofi_downloads" / "spf_models" / "anti-spoof-mn3.onnx"),
        help="Official MN3 ONNX path",
    )
    parser.add_argument(
        "--cvpr24",
        default=str(_PROJECT_ROOT / "data" / "models" / "full_resnet50.onnx"),
        help="Official exported CVPR24 full_resnet50 ONNX path",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional JSON output path for the full report",
    )
    args = parser.parse_args()

    fixture_dir = Path(args.fixtures_dir)
    config = load_config_payload({})
    embedder = create_face_embedder(config)

    runners: list[BaseRunner] = [
        FaceNoxNativeRunner(Path(args.facenox)),
        FaceNoxSmartCampusRunner(Path(args.facenox)),
        MN3NativeRunner(Path(args.mn3)),
        CVPR24FullResNetRunner(Path(args.cvpr24)),
    ]

    report: list[Prediction] = []

    for image_name, expected_is_live in _EXPECTED_IS_LIVE.items():
        path = fixture_dir / image_name
        if not path.exists():
            continue
        image = _load_bgr_image(path)
        det, rejection = embedder.detect_best(image)  # type: ignore[attr-defined]
        if det is None:
            print(f"{image_name}: detect_best failed ({rejection})")
            continue

        bundle = DetectionBundle(
            image_name=image_name,
            raw_bbox=det.bbox,
            pad_bbox=det.pad_bbox,
            frame_shape=image.shape[:2],
        )

        print(image_name)
        for runner in runners:
            pred = _prediction_with_expected(runner.predict(image, bundle), expected_is_live)
            report.append(pred)
            print(
                f"  {runner.name:<22} live={pred.live_score:.4f} "
                f"pred={'LIVE' if pred.predicted_live else 'SPOOF'} "
                f"expected={'LIVE' if expected_is_live else 'SPOOF'} "
                f"raw={pred.raw_output}"
            )

    print("\nSummary")
    summary: dict[str, tuple[int, int]] = {}
    for pred in report:
        correct, total = summary.get(pred.runner, (0, 0))
        summary[pred.runner] = (correct + int(pred.predicted_live is pred.expected_live), total + 1)
    for runner_name, (correct, total) in summary.items():
        print(f"  {runner_name:<22} {correct}/{total} correct")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": {
                runner_name: {"correct": correct, "total": total}
                for runner_name, (correct, total) in summary.items()
            },
            "predictions": [asdict(pred) for pred in report],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved report: {out_path}")


if __name__ == "__main__":
    main()
