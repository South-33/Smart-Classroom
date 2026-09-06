from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from pipeline.validation.experiments.passage_research.recording_overlay_probe import (
    overlay_change_bounds,
)


def test_overlay_change_bounds_recovers_drawn_rectangle(tmp_path: Path) -> None:
    clean = np.zeros((120, 200, 3), dtype=np.uint8)
    overlay = clean.copy()
    cv2.rectangle(overlay, (40, 30), (170, 110), (0, 255, 255), 2, cv2.LINE_8)
    clean_path = tmp_path / "clean.png"
    overlay_path = tmp_path / "overlay.png"
    assert cv2.imwrite(str(clean_path), clean)
    assert cv2.imwrite(str(overlay_path), overlay)

    result = overlay_change_bounds(clean_path, overlay_path)

    assert result["bounds"] == [39, 29, 171, 111]
    assert result["width"] == 200
    assert result["height"] == 120


def test_overlay_change_bounds_reports_no_change(tmp_path: Path) -> None:
    frame = np.full((30, 50, 3), 20, dtype=np.uint8)
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    assert cv2.imwrite(str(first), frame)
    assert cv2.imwrite(str(second), frame)

    result = overlay_change_bounds(first, second)

    assert result["bounds"] is None
    assert result["changed_pixels"] == 0
