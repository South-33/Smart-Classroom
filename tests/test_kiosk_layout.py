from __future__ import annotations

import numpy as np

from smartcampus.edge.kiosk_layout import (
    attendance_canvas,
    attendance_signature,
    portrait_attendance_height,
    portrait_pane_height,
)


def test_portrait_geometry_preserves_full_16_by_9_camera_frames() -> None:
    assert portrait_pane_height(1024) == 338
    assert portrait_attendance_height(1024) == 348


def test_attendance_signature_ignores_unrelated_status_fields() -> None:
    status = {
        "health": {"uptime_seconds": 1},
        "passage": {
            "occupancy": {
                "total": 1,
                "named_details": [{"label": "Alice", "confidence": 0.91}],
                "anonymous": 0,
            },
            "last_event": {"direction": "in", "identity_label": "Alice"},
        },
    }
    changed = {**status, "health": {"uptime_seconds": 2}}

    assert attendance_signature(status) == attendance_signature(changed)


def test_attendance_signature_does_not_redraw_for_hidden_confidence_changes() -> None:
    status = {
        "passage": {
            "occupancy": {
                "total": 1,
                "named_details": [{"label": "Alice", "confidence": 0.91}],
            }
        }
    }
    changed = {
        "passage": {
            "occupancy": {
                "total": 1,
                "named_details": [{"label": "Alice", "confidence": 0.63}],
            }
        }
    }

    assert attendance_signature(status) == attendance_signature(changed)


def test_attendance_canvas_uses_profile_image_and_initials_fallback() -> None:
    status = {
        "passage": {
            "occupancy": {
                "total": 2,
                "named_details": [
                    {"label": "Alice Example", "confidence": 0.91},
                    {"label": "Bob", "confidence": 0.89},
                ],
            }
        }
    }
    profile = np.full((80, 60, 3), (20, 140, 220), dtype=np.uint8)

    canvas = attendance_canvas(
        600,
        portrait_attendance_height(1024),
        status,
        profile_images={"Alice Example": profile, "Bob": None},
    )

    assert canvas.shape == (portrait_attendance_height(1024), 600, 3)
    assert canvas.dtype == np.uint8
    assert np.any(canvas != np.full_like(canvas, (10, 19, 25)))
