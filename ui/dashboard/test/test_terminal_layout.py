from __future__ import annotations

import numpy as np

from ui.dashboard.terminal.layout import (
    attendance_canvas,
    attendance_signature,
    inside_count,
    portrait_attendance_height,
    portrait_pane_height,
)


def test_portrait_geometry_preserves_full_16_by_9_camera_frames() -> None:
    assert portrait_pane_height(1024) == 338
    assert portrait_attendance_height(1024) == 348

    # The production portrait panel is currently exposed by xrandr as
    # 1080x1920; the same layout must grow without leaving a fixed-size black
    # margin around the fullscreen client.
    assert portrait_pane_height(1920, 1080) == 608
    assert portrait_attendance_height(1920, 1080) == 704


def test_attendance_signature_ignores_unrelated_status_fields() -> None:
    status = {
        "health": {"uptime_seconds": 1},
        "presence": {"available": True, "total": 1, "named": ["Alice"], "anonymous": 0},
    }
    changed = {**status, "health": {"uptime_seconds": 2}}

    assert attendance_signature(status) == attendance_signature(changed)


def test_attendance_signature_does_not_redraw_for_hidden_confidence_changes() -> None:
    status = {
        "presence": {"available": True, "total": 1, "named": ["Alice"], "anonymous": 0},
        "streams": {"A": {"tracks": [{"label": "Alice", "decision_score": 0.91}]}}
    }
    changed = {
        "presence": {"available": True, "total": 1, "named": ["Alice"], "anonymous": 0},
        "streams": {"A": {"tracks": [{"label": "Alice", "decision_score": 0.63}]}}
    }

    assert attendance_signature(status) == attendance_signature(changed)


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


def test_live_presence_does_not_merge_retired_passage_occupancy() -> None:
    status = {
        "presence": {"available": True, "total": 1, "named": ["Alice"], "anonymous": 0},
        "passage": {
            "occupancy": {
                "total": 4,
                "named": ["Alice", "Bob", "Carol", "Dara"],
            }
        },
    }

    assert inside_count(status) == 1
    assert attendance_signature(status) == (1, ("Alice",), 0, True)


def test_missing_live_presence_is_unavailable_not_retired_passage_fallback() -> None:
    status = {
        "passage": {
            "occupancy": {
                "total": 4,
                "named": ["Alice", "Bob", "Carol", "Dara"],
            }
        }
    }

    assert inside_count(status) == 0
    assert attendance_signature(status) == (0, (), 0, False)


def test_attendance_uses_shared_live_presence_snapshot() -> None:
    status = {
        "presence": {"available": True, "total": 2, "named": ["Alice"], "anonymous": 1},
    }

    assert attendance_signature(status) == (2, ("Alice",), 1, True)


def test_stale_anonymous_ledger_does_not_keep_empty_room_occupied() -> None:
    status = {
        "presence": {"available": True, "total": 0, "named": [], "anonymous": 0},
        "passage": {"occupancy": {"total": 1, "anonymous": 1, "named": []}},
    }

    assert inside_count(status) == 0
    assert attendance_signature(status) == (0, (), 0, True)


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
    assert np.any(canvas != np.full_like(canvas, (10, 19, 25)))


def test_attendance_canvas_uses_neutral_black_panel() -> None:
    height = portrait_attendance_height(1024)
    canvas = attendance_canvas(
        600,
        height,
        {"presence": {"available": True, "total": 0, "named": [], "anonymous": 0}},
    )

    assert tuple(int(value) for value in canvas[height - 20, 300]) == (0, 0, 0)
