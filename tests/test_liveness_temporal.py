from __future__ import annotations

from collections import deque

import numpy as np
import pytest

import smartcampus.liveness as liveness_mod
from smartcampus.config import LivenessConfig
from smartcampus.liveness import LivenessGate, _TrackState


class _FakeAntiSpoofModel:
    def __init__(self, scores: list[float]) -> None:
        self._scores = deque(scores)

    def score(self, frame, face_bbox, track_id=None, frame_counter=None):  # noqa: ANN001
        if not self._scores:
            raise AssertionError("Fake anti-spoof model exhausted")
        return self._scores.popleft()


def test_antispoof_recovers_quickly_after_two_strong_live_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        liveness_mod,
        "AntiSpoofModel",
        lambda config: _FakeAntiSpoofModel([0.10, 0.10, 0.10, 0.10, 0.10, 0.74, 0.83]),
    )
    gate = LivenessGate(
        LivenessConfig(
            antispoof_enabled=True,
            antispoof_threshold=0.55,
            antispoof_smoothing_window=5,
            variance_enabled=False,
        )
    )

    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    bbox = (0, 0, 10, 10)

    for _ in range(6):
        result = gate.check_antispoof(frame, bbox, track_id=1)
        assert result.is_live is False

    result = gate.check_antispoof(frame, bbox, track_id=1)
    assert result.is_live is True
    assert result.antispoof_score is not None
    assert result.antispoof_score >= 0.74


def test_antispoof_gray_zone_defers_instead_of_confirming_spoof(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        liveness_mod,
        "AntiSpoofModel",
        lambda config: _FakeAntiSpoofModel([0.21]),
    )
    gate = LivenessGate(
        LivenessConfig(
            antispoof_enabled=True,
            antispoof_threshold=0.55,
            antispoof_defer_enabled=True,
            antispoof_defer_threshold=0.10,
            variance_enabled=False,
        )
    )

    result = gate.check_antispoof(np.zeros((10, 10, 3), dtype=np.uint8), (0, 0, 10, 10), track_id=1)

    assert result.is_live is False
    assert result.status == "uncertain"
    assert result.reason is not None
    assert "uncertain" in result.reason


def test_antispoof_below_gray_zone_is_confirmed_spoof(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        liveness_mod,
        "AntiSpoofModel",
        lambda config: _FakeAntiSpoofModel([0.04]),
    )
    gate = LivenessGate(
        LivenessConfig(
            antispoof_enabled=True,
            antispoof_threshold=0.55,
            antispoof_defer_enabled=True,
            antispoof_defer_threshold=0.10,
            variance_enabled=False,
        )
    )

    result = gate.check_antispoof(np.zeros((10, 10, 3), dtype=np.uint8), (0, 0, 10, 10), track_id=1)

    assert result.is_live is False
    assert result.status == "spoof"
