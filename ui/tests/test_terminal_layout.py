from __future__ import annotations

import numpy as np

from ui.terminal.layout import (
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


def test_inside_count_uses_visible_inside_tracks_as_immediate_lower_bound() -> None:
    status = {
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
        "passage": {"occupancy": {"total": 0}},
    }

    assert inside_count(status) == 3
    assert attendance_signature(status)[0] == 3


def test_inside_count_preserves_passage_occupants_when_tracks_are_lost() -> None:
    status = {
        "streams": {
                "A": {
                    "camera": {"role": "Inside Camera"},
                    "tracks": [{"track_id": 1, "is_known": True, "label": "Alice"}],
                }
            },
        "passage": {
            "occupancy": {
                "total": 4,
                "named": ["Alice", "Bob", "Carol", "Dara"],
            }
        },
    }

    assert inside_count(status) == 4


def test_inside_count_falls_back_to_passage_when_inside_stream_is_absent() -> None:
    status = {
        "passage": {
            "occupancy": {
                "total": 4,
                "named": ["Alice", "Bob", "Carol", "Dara"],
            }
        }
    }

    assert inside_count(status) == 4


def test_attendance_ignores_stale_anonymous_ledger_and_uses_live_unknowns() -> None:
    status = {
        "streams": {
            "A": {
                "camera": {"role": "inside_cam"},
                "tracks": [
                    {"track_id": 1, "label": "Alice", "is_known": True},
                    {"track_id": 2, "label": "Unknown-2", "is_known": False},
                ],
            }
        },
        "passage": {
            "occupancy": {
                "total": 5,
                "named": ["Alice", "Stale name"],
                "anonymous": 3,
            }
        },
    }

    assert attendance_signature(status) == (3, ("Alice", "Stale name"), 1)


def test_stale_anonymous_ledger_does_not_keep_empty_room_occupied() -> None:
    status = {
        "streams": {
            "A": {
                "camera": {"role": "inside_cam"},
                "tracks": [],
            }
        },
        "passage": {"occupancy": {"total": 1, "anonymous": 1, "named": []}},
    }

    assert inside_count(status) == 0
    assert attendance_signature(status) == (0, (), 0)


def test_attendance_canvas_renders_names_without_profile_images() -> None:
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
    canvas = attendance_canvas(600, height, {"passage": {"occupancy": {"total": 0}}})

    assert tuple(int(value) for value in canvas[height - 20, 300]) == (0, 0, 0)
