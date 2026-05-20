from __future__ import annotations

import cv2
import numpy as np

from smartcampus.camera_denoise import ConditionalLowLightDenoiser, create_camera_denoiser
from smartcampus.config import CameraConfig, CameraProfile


def _static_dark_frame(value: int = 8) -> np.ndarray:
    return np.full((240, 320, 3), value, dtype=np.uint8)


def _dark_chroma_speckle_frame(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frame = np.full((240, 320, 3), 8, dtype=np.uint8)
    frame[:, :, 1] = rng.integers(0, 35, size=(240, 320), dtype=np.uint8)
    frame[:, :, 2] = rng.integers(0, 45, size=(240, 320), dtype=np.uint8)
    return frame


def test_camera_denoiser_stays_off_for_clean_dark_frames() -> None:
    denoiser = create_camera_denoiser(CameraConfig(low_light_denoise_enabled=True))
    assert denoiser is not None

    result = denoiser.process(_static_dark_frame())

    assert result.active is False
    assert result.metric < 0.5
    assert np.array_equal(result.frame, _static_dark_frame())


def test_camera_denoiser_triggers_for_dark_chroma_speckle_and_preserves_luma_by_default() -> None:
    denoiser = create_camera_denoiser(CameraConfig(low_light_denoise_enabled=True))
    assert denoiser is not None
    frame = _dark_chroma_speckle_frame(7)

    result = denoiser.process(frame)

    assert result.active is True
    before_y = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    after_y = cv2.cvtColor(result.frame, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    assert np.mean(cv2.absdiff(before_y, after_y)) < 1.0
    assert not np.array_equal(result.frame, frame)


def test_camera_denoiser_can_smooth_very_dark_luma_speckle() -> None:
    frame_a = _dark_chroma_speckle_frame(10)
    frame_b = _dark_chroma_speckle_frame(11)
    denoiser = ConditionalLowLightDenoiser(
        CameraProfile(
            low_light_denoise_enabled=True,
            low_light_denoise_luma_enabled=True,
            low_light_denoise_luma_threshold=32,
            low_light_denoise_luma_blend=0.85,
        )
    )

    output_a = denoiser.process(frame_a).frame
    output_b = denoiser.process(frame_b).frame

    before_y_a = cv2.cvtColor(frame_a, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    before_y_b = cv2.cvtColor(frame_b, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    after_y_a = cv2.cvtColor(output_a, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    after_y_b = cv2.cvtColor(output_b, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    before_delta = float(np.mean(cv2.absdiff(before_y_a, before_y_b)))
    after_delta = float(np.mean(cv2.absdiff(after_y_a, after_y_b)))

    assert after_delta < before_delta * 0.5


def test_camera_denoiser_is_disabled_by_default() -> None:
    assert create_camera_denoiser(CameraConfig()) is None
