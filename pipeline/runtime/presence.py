from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def live_room_presence(streams: Mapping[str, Any]) -> dict[str, Any]:
    """Project current inside-camera tracks into one live room snapshot.

    This is deliberately not a ledger. It is derived from the already-owned
    status track payload so every client sees the same current-room answer.
    """

    inside: Mapping[str, Any] | None = None
    for candidate in streams.values():
        if not isinstance(candidate, Mapping):
            continue
        camera = candidate.get("camera")
        camera = camera if isinstance(camera, Mapping) else {}
        role = str(camera.get("role") or "").casefold()
        profile = str(camera.get("profile_id") or "").casefold()
        if "inside" in role or "inside" in profile:
            inside = candidate
            break

    unavailable = {
        "available": False,
        "source": "inside_tracks",
        "total": 0,
        "named": [],
        "anonymous": 0,
    }
    frame_index = inside.get("frame_index") if inside is not None else None
    if not isinstance(frame_index, int) or frame_index < 0:
        return unavailable

    signal = inside.get("detector_signal")
    if isinstance(signal, Mapping) and signal.get("enabled") is True and signal.get("usable") is False:
        return unavailable

    raw_tracks = inside.get("tracks")
    tracks = raw_tracks if isinstance(raw_tracks, list) else []
    named: set[str] = set()
    anonymous = 0
    for raw_track in tracks:
        if not isinstance(raw_track, Mapping):
            anonymous += 1
            continue
        label = str(raw_track.get("decision_label") or raw_track.get("label") or "").strip()
        decision_status = str(raw_track.get("decision_status") or "").casefold()
        accepted = decision_status == "accepted" if decision_status else bool(raw_track.get("is_known"))
        known = (
            bool(raw_track.get("is_known"))
            and accepted
            and bool(label)
            and not label.casefold().startswith("unknown")
        )
        if known:
            named.add(label)
        else:
            anonymous += 1

    return {
        "available": True,
        "source": "inside_tracks",
        "total": len(named) + anonymous,
        "named": sorted(named, key=str.casefold),
        "anonymous": anonymous,
    }
