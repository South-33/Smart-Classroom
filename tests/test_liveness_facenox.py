from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from smartcampus.backends.factory import create_face_embedder
from smartcampus.config import load_config_payload
from smartcampus.liveness import FaceNoxAdapter, _detect_model_family


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_MODEL_PATH = _PROJECT_ROOT / "data" / "models" / "antispoof.onnx"
_LIVENESS_TEST_DIR = _PROJECT_ROOT / "Liveness test"

_BBOXES: dict[str, tuple[int, int, int, int]] = {
    "image of man on phone.png": (418, 375, 608, 667),
    "man on monitor taken on iphone.jpg": (706, 313, 1015, 729),
    "picture of man.jpg": (241, 260, 554, 678),
    "real human frontal screenshot.png": (76, 143, 360, 550),
}

_EXPECTED_IS_LIVE: dict[str, bool] = {
    "image of man on phone.png": False,
    "man on monitor taken on iphone.jpg": False,
    "picture of man.jpg": True,
    "real human frontal screenshot.png": True,
}

_EXPECTED_WITH_LANDMARK_PAD: dict[str, bool] = {
    "image of man on phone.png": False,
    "man on monitor taken on iphone.jpg": False,
    "picture of man.jpg": True,
    "real chin down.png": True,
    "real chin up.png": True,
    "real human frontal screenshot.png": True,
}


def _require_local_fixtures() -> None:
    missing = [
        str(_LIVENESS_TEST_DIR / image_name)
        for image_name in _EXPECTED_IS_LIVE
        if not (_LIVENESS_TEST_DIR / image_name).exists()
    ]
    if missing:
        pytest.skip(f"Missing local liveness fixtures: {', '.join(missing)}")


def _load_bgr_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is not None:
        return image

    # Some local fixtures decode reliably through PIL but not OpenCV on Windows.
    rgb = np.array(Image.open(path).convert("RGB"))
    return rgb[:, :, ::-1]


def _reference_facenox_preprocess(crop_bgr: np.ndarray, size: int) -> np.ndarray:
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    old_height, old_width = rgb.shape[:2]
    ratio = float(size) / max(old_height, old_width)
    scaled_height = max(1, int(old_height * ratio))
    scaled_width = max(1, int(old_width * ratio))
    interpolation = cv2.INTER_LANCZOS4 if ratio > 1.0 else cv2.INTER_AREA
    resized = cv2.resize(
        rgb,
        (scaled_width, scaled_height),
        interpolation=interpolation,
    )
    delta_w = size - scaled_width
    delta_h = size - scaled_height
    top = delta_h // 2
    bottom = delta_h - top
    left = delta_w // 2
    right = delta_w - left
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_REFLECT_101,
    )
    return padded.transpose(2, 0, 1).astype(np.float32) / 255.0


def test_facenox_preprocess_matches_upstream_reference() -> None:
    _require_local_fixtures()
    adapter = FaceNoxAdapter()
    image = _load_bgr_image(_LIVENESS_TEST_DIR / "real human frontal screenshot.png")
    crop = adapter.crop(image, _BBOXES["real human frontal screenshot.png"], expand=1.5)

    assert crop is not None

    actual = adapter.preprocess(crop, 128)
    expected = _reference_facenox_preprocess(crop, 128)[np.newaxis]

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)


def test_model_family_detection_covers_new_cvpr24_variants() -> None:
    assert _detect_model_family(Path("full_resnet50.onnx")) == "cvpr24_full"
    assert _detect_model_family(Path("full_swin_v2_base.onnx")) == "cvpr24_full"
    assert _detect_model_family(Path("face_swin_v2_base.onnx")) == "cvpr24_face"
    assert _detect_model_family(Path("antispoof_mn3.onnx")) == "mn3"
    assert _detect_model_family(_MODEL_PATH) == "facenox"


def test_facenox_regression_dataset_matches_expected_labels() -> None:
    _require_local_fixtures()
    ort = pytest.importorskip("onnxruntime")
    if not _MODEL_PATH.exists():
        pytest.skip(f"Missing anti-spoof model: {_MODEL_PATH}")

    adapter = FaceNoxAdapter()
    session = ort.InferenceSession(str(_MODEL_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    for image_name, expected_is_live in _EXPECTED_IS_LIVE.items():
        image = _load_bgr_image(_LIVENESS_TEST_DIR / image_name)
        crop = adapter.crop(image, _BBOXES[image_name], expand=1.5)

        assert crop is not None, f"Crop failed for {image_name}"

        tensor = adapter.preprocess(crop, 128)
        raw_output = np.asarray(session.run(None, {input_name: tensor})[0]).flatten()
        live_prob = adapter.interpret(raw_output)

        assert (live_prob >= 0.55) is expected_is_live, (
            f"{image_name} expected is_live={expected_is_live} but got "
            f"live_prob={live_prob:.4f} raw={np.round(raw_output[:2], 4).tolist()}"
        )


def test_landmark_guided_pad_bbox_stabilizes_local_dataset() -> None:
    _require_local_fixtures()
    extra_missing = [
        str(_LIVENESS_TEST_DIR / image_name)
        for image_name in _EXPECTED_WITH_LANDMARK_PAD
        if not (_LIVENESS_TEST_DIR / image_name).exists()
    ]
    if extra_missing:
        pytest.skip(f"Missing local landmark-pad fixtures: {', '.join(extra_missing)}")

    ort = pytest.importorskip("onnxruntime")
    payload = {}
    config = load_config_payload(payload)
    try:
        embedder = create_face_embedder(config)
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"Face embedder unavailable: {exc}")

    if not hasattr(embedder, "detect_best"):
        pytest.skip("Current face backend does not expose detect_best()")

    adapter = FaceNoxAdapter()
    session = ort.InferenceSession(str(_MODEL_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    for image_name, expected_is_live in _EXPECTED_WITH_LANDMARK_PAD.items():
        image = _load_bgr_image(_LIVENESS_TEST_DIR / image_name)
        det, rejection = embedder.detect_best(image)  # type: ignore[attr-defined]
        assert det is not None, f"detect_best failed for {image_name}: {rejection}"

        crop = adapter.crop(image, det.pad_bbox, expand=1.5)
        assert crop is not None, f"Landmark PAD crop failed for {image_name}"

        tensor = adapter.preprocess(crop, 128)
        raw_output = np.asarray(session.run(None, {input_name: tensor})[0]).flatten()
        live_prob = adapter.interpret(raw_output)

        assert (live_prob >= 0.55) is expected_is_live, (
            f"{image_name} expected is_live={expected_is_live} with landmark PAD bbox "
            f"but got live_prob={live_prob:.4f} raw={np.round(raw_output[:2], 4).tolist()} "
            f"pad_bbox={det.pad_bbox}"
        )
