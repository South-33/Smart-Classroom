from __future__ import annotations

import numpy as np

from smartcampus.edge.kiosk_layout import (
    attendance_canvas,
    attendance_signature,
    attendance_panel_height,
    portrait_attendance_height,
    portrait_pane_height,
    portrait_canvas,
)


def test_portrait_geometry_keeps_fixed_readable_roster() -> None:
    assert attendance_panel_height(1024) == 312
    assert portrait_pane_height(1024) == 356
    assert portrait_attendance_height(1024) == 312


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


def test_portrait_canvas_places_outside_arducam_on_top() -> None:
    first_height = portrait_pane_height(1024)
    frames = {
        "A": np.full((first_height, 600, 3), 17, dtype=np.uint8),
        "B": np.full((first_height, 600, 3), 231, dtype=np.uint8),
    }

    canvas = portrait_canvas(frames, 600, 1024, status=None)

    assert np.all(canvas[: first_height - 2] == 231)
    assert np.all(canvas[first_height + 1 : 2 * first_height] == 17)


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
    attendance = attendance_canvas(600, portrait_attendance_height(1024), status)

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
