from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def event_group_timeline(catalog: dict[str, Any], event_id: str) -> dict[str, Any]:
    recordings = catalog.get("recordings") or []
    owner = None
    event = None
    for recording in recordings:
        for candidate in recording.get("passage_events") or []:
            if str(candidate.get("event_id") or "") == event_id:
                owner = recording
                event = candidate
                break
        if owner is not None:
            break
    if owner is None or event is None:
        raise KeyError(f"passage event not found: {event_id}")

    group_id = owner.get("event_group_id")
    group = [
        recording
        for recording in recordings
        if group_id is not None and recording.get("event_group_id") == group_id
    ]
    group.sort(key=lambda item: str(item.get("started_at") or ""))

    def compact(recording: dict[str, Any]) -> dict[str, Any]:
        cameras = recording.get("cameras") or {}
        return {
            "session_id": recording.get("session_id"),
            "retention_class": recording.get("retention_class"),
            "target_fps": recording.get("target_fps"),
            "duration_seconds": recording.get("duration_seconds"),
            "started_at": recording.get("started_at"),
            "finished_at": recording.get("finished_at"),
            "camera_activity": {
                slot: {
                    "first_person_at_seconds": (cameras.get(slot) or {}).get(
                        "first_person_at_seconds"
                    ),
                    "last_person_at_seconds": (cameras.get(slot) or {}).get(
                        "last_person_at_seconds"
                    ),
                    "unique_tracks": (cameras.get(slot) or {}).get("unique_tracks"),
                }
                for slot in ("A", "B")
            },
            "passage_events": [
                {
                    "event_id": item.get("event_id"),
                    "direction": item.get("direction"),
                    "status": item.get("status"),
                    "source_camera": item.get("source_camera"),
                    "arrival_camera": item.get("arrival_camera"),
                    "at_seconds": item.get("at_seconds"),
                }
                for item in recording.get("passage_events") or []
            ],
        }

    return {
        "event": event,
        "owner_session_id": owner.get("session_id"),
        "event_group_id": group_id,
        "recordings": [compact(recording) for recording in group],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--event-id", required=True)
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    print(json.dumps(event_group_timeline(catalog, args.event_id), indent=2))


if __name__ == "__main__":
    main()
