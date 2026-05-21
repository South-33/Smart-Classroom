from __future__ import annotations

import numpy as np

from tools import probe_camera_noise


def _static_dark_frame(value: int = 8) -> np.ndarray:
    return np.full((240, 320, 3), value, dtype=np.uint8)


def _dark_chroma_speckle_frame(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frame = np.full((240, 320, 3), 8, dtype=np.uint8)
    frame[:, :, 1] = rng.integers(0, 35, size=(240, 320), dtype=np.uint8)
    frame[:, :, 2] = rng.integers(0, 45, size=(240, 320), dtype=np.uint8)
    return frame


def test_dark_chroma_speckle_metric_separates_static_dark_from_color_noise() -> None:
    clean_metric = probe_camera_noise.compute_dark_chroma_speckle(_static_dark_frame())
    noisy_metric = probe_camera_noise.compute_dark_chroma_speckle(_dark_chroma_speckle_frame(1))

    assert clean_metric < 0.5
    assert noisy_metric > clean_metric + 5.0


def test_noise_detector_hysteresis_triggers_on_repeated_noisy_frames() -> None:
    detector = probe_camera_noise.NoiseDetector(trigger_on=2.0, trigger_off=1.0, ema_alpha=0.4)

    active_states = [
        detector.update(_dark_chroma_speckle_frame(seed))[1]
        for seed in range(5)
    ]
    clean_states = [
        detector.update(_static_dark_frame())[1]
        for _ in range(8)
    ]

    assert active_states[0] is True
    assert active_states == [True] * 5
    assert clean_states[-1] is False


def test_baseline_denoise_does_not_mutate_frame() -> None:
    frame = _dark_chroma_speckle_frame(5)
    output = probe_camera_noise.BaselineNoDenoise().denoise(frame)

    assert np.array_equal(output, frame)
    assert output is not frame
