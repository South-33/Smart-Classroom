from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline.production.recognition.anti_spoof import (
    expanded_face_crop,
    minifas_results,
    prepare_minifas_batch,
)
from pipeline.production.recognition.anti_spoof_tensorrt import validate_engine_manifest


def _reference_crop(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    scale: float = 2.7,
) -> np.ndarray:
    src_h, src_w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    x = int(x1)
    y = int(y1)
    box_w = int(x2 - x1)
    box_h = int(y2 - y1)
    usable_scale = min((src_h - 1) / box_h, (src_w - 1) / box_w, scale)
    new_w = box_w * usable_scale
    new_h = box_h * usable_scale
    center_x = x + box_w / 2
    center_y = y + box_h / 2
    left = max(0, int(center_x - new_w / 2))
    top = max(0, int(center_y - new_h / 2))
    right = min(src_w - 1, int(center_x + new_w / 2))
    bottom = min(src_h - 1, int(center_y + new_h / 2))
    return cv2.resize(image[top : bottom + 1, left : right + 1], (80, 80))


@pytest.mark.parametrize(
    "bbox",
    [
        (90, 60, 150, 140),
        (2, 4, 72, 94),
        (248, 136, 318, 198),
    ],
)
def test_expanded_crop_matches_released_onnx_reference(
    bbox: tuple[int, int, int, int],
) -> None:
    y, x = np.indices((200, 320), dtype=np.uint16)
    frame = np.stack(
        [
            ((x * 3 + y) % 256).astype(np.uint8),
            ((x + y * 5) % 256).astype(np.uint8),
            ((x * 7 + y * 11) % 256).astype(np.uint8),
        ],
        axis=2,
    )

    actual = expanded_face_crop(frame, bbox)

    assert actual is not None
    np.testing.assert_array_equal(actual, _reference_crop(frame, bbox))


@pytest.mark.parametrize(
    "bbox",
    [
        (90, 60, 150, 140),
        (2, 4, 72, 94),
        (248, 136, 318, 198),
    ],
)
def test_expanded_crop_from_raw_yuyv_matches_full_bgr_exactly(
    bbox: tuple[int, int, int, int],
) -> None:
    raw = np.random.default_rng(sum(bbox)).integers(
        0, 256, (200, 320, 2), dtype=np.uint8
    )
    bgr = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_YUY2)

    expected = expanded_face_crop(bgr, bbox)
    actual = expanded_face_crop(raw, bbox)

    assert expected is not None and actual is not None
    np.testing.assert_array_equal(actual, expected)


def test_prepare_minifas_batch_keeps_raw_bgr_255_scale() -> None:
    crop = np.zeros((80, 80, 3), dtype=np.uint8)
    crop[..., 0] = 12
    crop[..., 1] = 34
    crop[..., 2] = 200

    batch = prepare_minifas_batch([crop])

    assert batch.shape == (1, 3, 80, 80)
    assert batch.dtype == np.float32
    assert float(batch[0, 0, 0, 0]) == 12.0
    assert float(batch[0, 1, 0, 0]) == 34.0
    assert float(batch[0, 2, 0, 0]) == 200.0


def test_prepare_minifas_batch_matches_individual_cast_and_stack_exactly() -> None:
    rng = np.random.default_rng(20261014)
    crops = [
        rng.integers(0, 256, (80, 80, 3), dtype=np.uint8),
        rng.integers(0, 256, (96, 72, 3), dtype=np.uint8),
        rng.random((80, 80, 3), dtype=np.float32) * 255.0,
    ]
    expected = np.ascontiguousarray(
        np.stack(
            [
                np.transpose(
                    crop
                    if crop.shape[:2] == (80, 80)
                    else cv2.resize(crop, (80, 80), interpolation=cv2.INTER_LINEAR),
                    (2, 0, 1),
                ).astype(np.float32, copy=False)
                for crop in crops
            ],
            axis=0,
        ),
        dtype=np.float32,
    )

    actual = prepare_minifas_batch(crops)

    assert actual.flags.c_contiguous
    np.testing.assert_array_equal(actual, expected)


def test_minifas_results_treats_only_class_one_as_bona_fide() -> None:
    results = minifas_results(
        np.asarray(
            [
                [-4.0, 8.0, -3.0],
                [9.0, -5.0, -4.0],
                [-3.0, -5.0, 9.0],
            ],
            dtype=np.float32,
        )
    )

    assert [result.predicted_class for result in results] == [1, 0, 2]
    assert results[0].live_score > 0.99
    assert results[1].spoof_score > 0.99
    assert results[2].spoof_score > 0.99


def _manifest(model: Path) -> dict[str, object]:
    from pipeline.production.tensorrt_manifest import build_device_fingerprint

    return {
        "schema_version": 2,
        "architecture": "minifasnetv2",
        "precision": "fp16",
        "input_color_space": "BGR",
        "input_shape": [3, 80, 80],
        "maximum_batch_size": 6,
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "tensorrt_version": "10.3.0",
        "build_device": build_device_fingerprint(),
    }


def test_minifas_engine_manifest_binds_model_and_tensorrt(tmp_path: Path) -> None:
    model = tmp_path / "minifas.onnx"
    model.write_bytes(b"model")

    validate_engine_manifest(
        _manifest(model),
        model_path=model,
        tensorrt_version="10.3.2",
    )

    manifest = _manifest(model)
    model.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="ONNX model"):
        validate_engine_manifest(
            manifest,
            model_path=model,
            tensorrt_version="10.3.0",
        )


def test_minifas_engine_manifest_rejects_different_cuda_device(tmp_path: Path) -> None:
    model = tmp_path / "minifas.onnx"
    model.write_bytes(b"model")
    manifest = _manifest(model)
    manifest["build_device"] = {
        **manifest["build_device"],
        "cuda_multiprocessor_count": 99,
    }

    with pytest.raises(RuntimeError, match="different CUDA device"):
        validate_engine_manifest(
            manifest,
            model_path=model,
            tensorrt_version="10.3.0",
        )


def test_legacy_minifas_manifest_remains_loadable_for_rebuild_recovery(
    tmp_path: Path,
) -> None:
    model = tmp_path / "minifas.onnx"
    model.write_bytes(b"model")
    manifest = _manifest(model)
    manifest["schema_version"] = 1
    manifest.pop("build_device")

    validate_engine_manifest(
        manifest,
        model_path=model,
        tensorrt_version="10.3.0",
    )
