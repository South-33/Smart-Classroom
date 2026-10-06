from __future__ import annotations

from pipeline.production.presence import live_room_presence


def _inside(tracks, *, usable=True, frame_index=10):
    return {
        "A": {
            "camera": {"role": "inside_cam", "profile_id": "inside"},
            "frame_index": frame_index,
            "detector_signal": {"enabled": True, "usable": usable},
            "tracks": tracks,
        }
    }


def test_live_room_presence_is_one_current_inside_track_projection() -> None:
    payload = live_room_presence(
        _inside(
            [
                {"track_id": 1, "is_known": True, "label": "Alice"},
                {"track_id": 2, "is_known": False, "label": "Unknown-2"},
                {"track_id": 3, "is_known": True, "label": "Alice"},
            ]
        )
    )

    assert payload == {
        "available": True,
        "source": "inside_tracks",
        "total": 2,
        "named": ["Alice"],
        "anonymous": 1,
    }


def test_live_room_presence_fails_unavailable_instead_of_claiming_empty() -> None:
    assert live_room_presence({})["available"] is False
    assert live_room_presence(_inside([], frame_index=None))["available"] is False
    assert live_room_presence(_inside([], frame_index=-1))["available"] is False
    assert live_room_presence(_inside([], usable=False))["available"] is False


def test_live_room_presence_requires_accepted_hard_identity_for_name() -> None:
    payload = live_room_presence(
        _inside(
            [
                {
                    "track_id": 1,
                    "is_known": True,
                    "label": "Alice",
                    "decision_label": "Alice",
                    "decision_status": "rejected",
                }
            ]
        )
    )

    assert payload["total"] == 1
    assert payload["named"] == []
    assert payload["anonymous"] == 1
