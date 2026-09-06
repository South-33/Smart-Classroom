#!/usr/bin/env bash
set -euo pipefail

python - <<'PY'
from __future__ import annotations

import json

from smartcampus.runtime.recording_browser import RecordingLibrary


library = RecordingLibrary()
try:
    catalog = library.list_day("2026-09-04")
finally:
    library.close()

recordings = catalog.get("recordings") or []
usable = [
    item
    for item in recordings
    if all((item.get("videos") or {}).get(slot) for slot in ("A", "B"))
]
crowded = [item for item in usable if int(item.get("peak_people") or 0) >= 2]
crowded3 = [item for item in usable if int(item.get("peak_people") or 0) >= 3]
confirmed = [item for item in usable if int(item.get("entries") or 0) + int(item.get("exits") or 0) > 0]
unconfirmed = [item for item in usable if int(item.get("unconfirmed_passages") or 0) > 0]

def compact(item: dict) -> dict:
    return {
        "session_id": item.get("session_id"),
        "started_at": item.get("started_at"),
        "duration_seconds": item.get("duration_seconds"),
        "retention_class": item.get("retention_class"),
        "event_group_id": item.get("event_group_id"),
        "peak_people": item.get("peak_people"),
        "entries": item.get("entries"),
        "exits": item.get("exits"),
        "unconfirmed_passages": item.get("unconfirmed_passages"),
        "known_labels": item.get("known_labels"),
        "cameras": item.get("cameras"),
        "passage_events": item.get("passage_events"),
    }

selection = sorted(
    usable,
    key=lambda item: (
        -int(item.get("peak_people") or 0),
        -int(item.get("entries") or 0) - int(item.get("exits") or 0),
        -int(item.get("unconfirmed_passages") or 0),
        str(item.get("session_id") or ""),
    ),
)

print(json.dumps({
    "date": catalog.get("date"),
    "revision": catalog.get("revision"),
    "recordings": len(recordings),
    "paired_usable": len(usable),
    "crowded_peak_ge_2": len(crowded),
    "crowded_peak_ge_3": len(crowded3),
    "with_confirmed_passage": len(confirmed),
    "with_unconfirmed_passage": len(unconfirmed),
    "top_selection_pool": [compact(item) for item in selection[:80]],
}, indent=2))
PY
