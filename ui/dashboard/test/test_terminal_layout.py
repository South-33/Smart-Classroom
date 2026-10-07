from __future__ import annotations

import numpy as np
import pytest

from ui.dashboard.terminal.layout import (
    attendance_canvas,
    attendance_signature,
    inside_count,
    portrait_attendance_height,
)


def test_attendance_redraw_follows_visible_presence_only() -> None:
    status = {
        "health": {"uptime_seconds": 1},
        "presence": {"available": True, "total": 1, "named": ["Alice"], "anonymous": 0},
        "streams": {"A": {"tracks": [{"label": "Alice", "decision_score": 0.91}]}}
    }
    changed = {
        **status,
        "health": {"uptime_seconds": 2},
        "streams": {"A": {"tracks": [{"label": "Alice", "decision_score": 0.63}]}}
    }
    assert attendance_signature(status) == attendance_signature(changed)
    changed["presence"] = {**status["presence"], "named": ["Bob"]}
    assert attendance_signature(status) != attendance_signature(changed)


def test_inside_count_uses_shared_presence_snapshot() -> None:
    status = {
        "presence": {"available": True, "total": 3, "named": [], "anonymous": 3},
        "streams": {
            "A": {
                "camera": {"role": "inside_cam", "profile_id": "inside"},
                "tracks": [{"track_id": 1}, {"track_id": 2}, {"track_id": 3}],
            },
            "B": {
                "camera": {"role": "outside_cam", "profile_id": "outside"},
                "tracks": [{"track_id": 9}],
            },
        },
    }

    assert inside_count(status) == 3
    assert attendance_signature(status)[0] == 3


@pytest.mark.parametrize("presence, expected", [
    ({"available": True, "total": 2, "named": ["Alice"], "anonymous": 1},
     (2, ("Alice",), 1, True)),
    ({"available": True, "total": 0, "named": [], "anonymous": 0},
     (0, (), 0, True)),
    (None, (0, (), 0, False)),
])
def test_attendance_uses_current_presence_even_with_stale_other_data(presence, expected) -> None:
    status = {
        "passage": {
            "occupancy": {
                "total": 4,
                "named": ["Alice", "Bob"],
                "anonymous": 2,
            }
        },
    }
    if presence is not None:
        status["presence"] = presence
    assert inside_count(status) == expected[0]
    assert attendance_signature(status) == expected


def test_attendance_canvas_renders_names_without_profile_images() -> None:
    status = {
        "presence": {
            "available": True,
            "total": 2,
            "named": ["Alice Example", "Bob"],
            "anonymous": 0,
        }
    }
    canvas = attendance_canvas(
        600,
        portrait_attendance_height(1024),
        status,
    )

    assert canvas.shape == (portrait_attendance_height(1024), 600, 3)
    assert canvas.dtype == np.uint8
    anonymous = attendance_canvas(
        600,
        portrait_attendance_height(1024),
        {"presence": {"available": True, "total": 2, "named": [], "anonymous": 2}},
    )
    assert not np.array_equal(canvas, anonymous)
