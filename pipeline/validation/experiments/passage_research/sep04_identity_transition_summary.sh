#!/usr/bin/env bash
set -euo pipefail

python - <<'PY'
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime

from smartcampus.runtime.recording_browser import RecordingLibrary


def stamp(item: dict, offset: float) -> float:
    started = datetime.fromisoformat(str(item["started_at"]).replace("Z", "+00:00"))
    return started.timestamp() + float(offset)


library = RecordingLibrary()
try:
    catalog = library.list_day("2026-09-04")
finally:
    library.close()

by_label: dict[str, list[dict]] = defaultdict(list)
for item in catalog.get("recordings") or []:
    for presence in item.get("known_presence") or []:
        label = str(presence.get("identity_label") or "").strip()
        camera = str(presence.get("camera") or "").upper()
        first = presence.get("first_at_seconds")
        last = presence.get("last_at_seconds")
        if not label or camera not in {"A", "B"} or first is None or last is None:
            continue
        by_label[label].append({
            "session_id": item.get("session_id"),
            "event_group_id": item.get("event_group_id"),
            "peak_people": item.get("peak_people"),
            "camera": camera,
            "first_epoch": stamp(item, float(first)),
            "last_epoch": stamp(item, float(last)),
            "first_at_seconds": first,
            "last_at_seconds": last,
            "samples": presence.get("samples"),
        })

transitions = []
for label, rows in sorted(by_label.items()):
    rows.sort(key=lambda row: (row["first_epoch"], row["last_epoch"]))
    # Collapse overlapping/adjacent presences from recorder rotations on the
    # same camera so a segment boundary is not mistaken for a new observation.
    merged = []
    for row in rows:
        if (
            merged
            and merged[-1]["camera"] == row["camera"]
            and row["first_epoch"] <= merged[-1]["last_epoch"] + 2.0
        ):
            merged[-1]["last_epoch"] = max(merged[-1]["last_epoch"], row["last_epoch"])
            merged[-1]["peak_people"] = max(int(merged[-1]["peak_people"] or 0), int(row["peak_people"] or 0))
            merged[-1]["session_ids"].append(row["session_id"])
            continue
        merged.append({
            **row,
            "session_ids": [row["session_id"]],
        })
    for left, right in zip(merged, merged[1:]):
        if left["camera"] == right["camera"]:
            continue
        gap = right["first_epoch"] - left["last_epoch"]
        if gap < -1.0 or gap > 15.0:
            continue
        transitions.append({
            "identity_label": label,
            "source_camera": left["camera"],
            "arrival_camera": right["camera"],
            "direction": "exit" if left["camera"] == "A" else "entry",
            "gap_seconds": gap,
            "peak_people": max(int(left["peak_people"] or 0), int(right["peak_people"] or 0)),
            "source_session_ids": left["session_ids"],
            "arrival_session_ids": right["session_ids"],
            "source_last_epoch": left["last_epoch"],
            "arrival_first_epoch": right["first_epoch"],
        })

print(json.dumps({
    "date": "2026-09-04",
    "known_identities": len(by_label),
    "known_presence_rows": sum(len(rows) for rows in by_label.values()),
    "transition_count": len(transitions),
    "direction_counts": dict(Counter(row["direction"] for row in transitions)),
    "crowded_transition_count_peak_ge_2": sum(int(row["peak_people"] >= 2) for row in transitions),
    "crowded_transition_count_peak_ge_3": sum(int(row["peak_people"] >= 3) for row in transitions),
    "transitions": transitions,
}, indent=2))
PY
