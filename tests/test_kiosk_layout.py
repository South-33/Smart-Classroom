from __future__ import annotations

import numpy as np

from smartcampus.edge.kiosk_layout import attendance_canvas, attendance_signature, portrait_canvas


def test_portrait_canvas_keeps_fixed_lcd_shape_with_waiting_camera() -> None:
    status = {
        "passage": {
            "occupancy": {
                "total": 1,
                "named_details": [{"label": "Alice", "confidence": 0.91}],
            }
        }
    }
    canvas = portrait_canvas(
        {"A": np.zeros((120, 200, 3), dtype=np.uint8), "B": None},
        600,
        1024,
        status,
    )

    assert canvas.shape == (1024, 600, 3)
    assert canvas.dtype == np.uint8


def test_portrait_canvas_reuses_byte_identical_attendance_panel() -> None:
    status = {
        "passage": {
            "occupancy": {
                "total": 1,
                "named_details": [{"label": "Alice", "confidence": 0.91}],
            }
        }
    }
    frames = {
        "A": np.zeros((120, 200, 3), dtype=np.uint8),
        "B": np.full((160, 200, 3), 23, dtype=np.uint8),
    }
    attendance = attendance_canvas(600, 276, status)

    direct = portrait_canvas(frames, 600, 1024, status)
    cached = portrait_canvas(
        frames,
        600,
        1024,
        status,
        attendance_frame=attendance,
    )

    np.testing.assert_array_equal(cached, direct)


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
