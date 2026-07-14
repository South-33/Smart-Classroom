from __future__ import annotations

import cv2
import numpy as np

from smartcampus.camera_denoise import create_camera_denoiser
from smartcampus.config import CameraConfig


def _static_dark_frame(value: int = 8) -> np.ndarray:
    return np.full((240, 320, 3), value, dtype=np.uint8)


def _dark_chroma_speckle_frame(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frame = np.full((240, 320, 3), 8, dtype=np.uint8)
    frame[:, :, 1] = rng.integers(0, 35, size=(240, 320), dtype=np.uint8)
    frame[:, :, 2] = rng.integers(0, 45, size=(240, 320), dtype=np.uint8)
    return frame


def _clean_video_like_frame(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.linspace(20, 180, 320, dtype=np.float32)
    y = np.linspace(15, 120, 240, dtype=np.float32)[:, None]
    base = np.zeros((240, 320, 3), dtype=np.float32)
    base[:, :, 0] = x * 0.7
    base[:, :, 1] = y * 0.8
    base[:, :, 2] = (x[None, :] * 0.3) + (y * 0.4)
    noise = rng.normal(0.0, 1.5, size=base.shape)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def test_camera_denoiser_stays_off_for_clean_dark_frames() -> None:
    denoiser = create_camera_denoiser(CameraConfig(low_light_denoise_enabled=True))
    assert denoiser is not None

    result = denoiser.process(_static_dark_frame())

    assert result.active is False
    assert result.metric < 0.5
    assert np.array_equal(result.frame, _static_dark_frame())


def test_camera_denoiser_stays_off_for_clean_video_like_frames() -> None:
    denoiser = create_camera_denoiser(CameraConfig(low_light_denoise_enabled=True))
    assert denoiser is not None

    result = None
    for seed in range(12):
        frame = _clean_video_like_frame(seed)
        result = denoiser.process(frame)
        assert result.active is False
        assert np.array_equal(result.frame, frame)

    assert result is not None
    assert result.metric < 2.0


def test_camera_denoiser_triggers_for_dark_chroma_speckle_and_preserves_luma() -> None:
    denoiser = create_camera_denoiser(
        CameraConfig(
            low_light_denoise_enabled=True,
            low_light_denoise_strategy="dark_chroma"
        )
    )
    assert denoiser is not None
    frame = _dark_chroma_speckle_frame(7)

    result = denoiser.process(frame)

    assert result.active is True
    before_y = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    after_y = cv2.cvtColor(result.frame, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    assert np.mean(cv2.absdiff(before_y, after_y)) < 1.0
    assert not np.array_equal(result.frame, frame)


def test_camera_denoiser_is_disabled_by_default() -> None:
    assert create_camera_denoiser(CameraConfig()) is None


def test_camera_denoiser_can_be_created_when_live_software_toggle_enables_it() -> None:
    denoiser = create_camera_denoiser(CameraConfig(), enabled=True)

    assert denoiser is not None


def test_camera_denoiser_temporal_iir_blending_and_active_transition() -> None:
    cfg = CameraConfig(
        low_light_denoise_enabled=True,
        low_light_denoise_strategy="temporal_iir",
        low_light_denoise_iir_alpha=0.4,
        low_light_denoise_trigger_on=2.0,
        low_light_denoise_trigger_off=1.0,
    )
    denoiser = create_camera_denoiser(cfg)
    assert denoiser is not None
    assert denoiser._accum is None

    # Process first frame (dirty, should activate)
    frame1 = _dark_chroma_speckle_frame(7)
    res1 = denoiser.process(frame1)
    assert res1.active is True
    assert denoiser._accum is not None
    # On first active frame, it initializes accumulator and returns original frame
    assert np.array_equal(res1.frame, frame1)

    # Process second frame (dirty)
    frame2 = _dark_chroma_speckle_frame(8)
    res2 = denoiser.process(frame2)
    assert res2.active is True
    
    # Expected temporal blend: 0.4 * frame2 + 0.6 * frame1
    expected = (0.4 * frame2.astype(np.float32) + 0.6 * frame1.astype(np.float32)).round()
    expected_uint8 = np.clip(expected, 0, 255).astype(np.uint8)
    
    # Check that they match within rounding errors (cv2.accumulateWeighted and numpy might have minor 1-pixel rounding deltas)
    diff = cv2.absdiff(res2.frame, expected_uint8)
    assert np.mean(diff) < 1.0

    # Test dynamic deactivation when clean frames arrive
    clean_frame = _static_dark_frame()
    for _ in range(20):
        res_clean = denoiser.process(clean_frame)
    
    assert res_clean.active is False
    assert denoiser._accum is None
    assert np.array_equal(res_clean.frame, clean_frame)


def test_active_temporal_iir_can_skip_metric_frames(monkeypatch) -> None:
    cfg = CameraConfig(
        low_light_denoise_enabled=True,
        low_light_denoise_strategy="temporal_iir",
        low_light_denoise_trigger_on=2.0,
        low_light_denoise_trigger_off=1.0,
        low_light_denoise_metric_interval=3,
    )
    denoiser = create_camera_denoiser(cfg)
    assert denoiser is not None

    calls = 0

    def fake_metric(frame):
        nonlocal calls
        calls += 1
        return 3.0

    monkeypatch.setattr(denoiser, "_dark_chroma_speckle", fake_metric)
    frame = _static_dark_frame()

    for _ in range(5):
        result = denoiser.process(frame)
        assert result.active is True

    assert calls == 2


def test_camera_denoiser_temporal_iir_numpy_fallback() -> None:
    cfg = CameraConfig(
        low_light_denoise_enabled=True,
        low_light_denoise_strategy="temporal_iir",
        low_light_denoise_iir_alpha=0.4,
    )
    denoiser = create_camera_denoiser(cfg)
    assert denoiser is not None

    frame1 = _dark_chroma_speckle_frame(7)
    denoiser.process(frame1)

    # Force fallback branch by modifying or deleting cv2.accumulateWeighted temporarily or catching exception
    # Since we can mock or trigger an error by passing mismatching or malformed accumulator shape/dtype
    # Or we can just test the fallback logic directly by causing cv2.accumulateWeighted to fail
    orig_accum = denoiser._accum
    denoiser._accum = orig_accum.astype(np.float64)  # cv2.accumulateWeighted requires float32 accumulator

    frame2 = _dark_chroma_speckle_frame(8)
    res = denoiser._apply_denoise(frame2)

    # NumPy fallback should handle the mismatched float64 or other exceptions elegantly and return uint8
    assert res.dtype == np.uint8
    expected = (0.4 * frame2.astype(np.float64) + 0.6 * orig_accum.astype(np.float64)).round()
    expected_uint8 = np.clip(expected, 0, 255).astype(np.uint8)
    assert np.array_equal(res, expected_uint8)
