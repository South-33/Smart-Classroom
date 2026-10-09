from __future__ import annotations

import pytest

from ui.dashboard.terminal.layout import attendance_signature, inside_count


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
        "streams": {
            "A": {
                "camera": {"role": "inside_cam"},
                "tracks": [{"track_id": 1}, {"track_id": 2}, {"track_id": 3}],
            },
        },
    }
    if presence is not None:
        status["presence"] = presence
    assert inside_count(status) == expected[0]
    assert attendance_signature(status) == expected
