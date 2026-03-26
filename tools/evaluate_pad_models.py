"""
Run a repeatable offline comparison across multiple PAD models.

This script is intentionally local-fixture oriented. It compares:
  - FaceNox (default repo model)
  - official kprokofi MN3 ONNX
  - official CVPR24 full_resnet50 ONNX

It uses the same adapter logic as SmartCampus2 where available and prints a
compact per-image score table plus summary accuracy counts.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from smartcampus.backends.factory import create_face_embedder
from smartcampus.config import load_config_payload
from smartcampus.liveness import _build_adapter, _detect_model_family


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
class ModelSpec:
    name: str
    path: Path
    threshold: float


def _load_bgr_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is not None:
        return image
    rgb = np.array(Image.open(path).convert("RGB"))
    return rgb[:, :, ::-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline PAD model comparison on local fixtures")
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
        help="MN3 ONNX path",
    )
    parser.add_argument(
        "--cvpr24",
        default=str(_PROJECT_ROOT / "data" / "models" / "full_resnet50.onnx"),
        help="CVPR24 ResNet50 ONNX path",
    )
    args = parser.parse_args()

    import onnxruntime as ort

    fixture_dir = Path(args.fixtures_dir)
    specs = [
        ModelSpec("FaceNox", Path(args.facenox), 0.55),
        ModelSpec("MN3", Path(args.mn3), 0.55),
        ModelSpec("CVPR24", Path(args.cvpr24), 0.55),
    ]

    payload = {}
    config = load_config_payload(payload)
    embedder = create_face_embedder(config)

    sessions: dict[str, ort.InferenceSession] = {}
    adapters = {}
    input_names = {}
    for spec in specs:
        sessions[spec.name] = ort.InferenceSession(str(spec.path), providers=["CPUExecutionProvider"])
        adapters[spec.name] = _build_adapter(spec.path, config)
        input_names[spec.name] = sessions[spec.name].get_inputs()[0].name

    summary: dict[str, tuple[int, int]] = {spec.name: (0, 0) for spec in specs}

    for image_name, expected_is_live in _EXPECTED_IS_LIVE.items():
        path = fixture_dir / image_name
        if not path.exists():
            continue

        image = _load_bgr_image(path)
        det, rejection = embedder.detect_best(image)  # type: ignore[attr-defined]
        if det is None:
            print(f"{image_name}: detect_best failed ({rejection})")
            continue

        print(image_name)
        for spec in specs:
            adapter = adapters[spec.name]
            crop = adapter.crop(image, det.pad_bbox, expand=1.5)
            if crop is None or crop.size == 0:
                print(f"  {spec.name:<7} crop failed")
                continue
            size = 224 if _detect_model_family(spec.path).startswith("cvpr24_") else 128
            tensor = adapter.preprocess(crop, size)
            raw = np.asarray(sessions[spec.name].run(None, {input_names[spec.name]: tensor})[0]).flatten()
            live_prob = adapter.interpret(raw)
            predicted_live = live_prob >= spec.threshold
            correct, total = summary[spec.name]
            summary[spec.name] = (correct + int(predicted_live is expected_is_live), total + 1)
            print(
                f"  {spec.name:<7} live={live_prob:.4f} "
                f"raw={np.round(raw[:2], 4).tolist()} "
                f"pred={'LIVE' if predicted_live else 'SPOOF'} "
                f"expected={'LIVE' if expected_is_live else 'SPOOF'}"
            )

    print("\nSummary")
    for spec in specs:
        correct, total = summary[spec.name]
        if total == 0:
            print(f"  {spec.name:<7} no samples")
            continue
        print(f"  {spec.name:<7} {correct}/{total} correct")


if __name__ == "__main__":
    main()
