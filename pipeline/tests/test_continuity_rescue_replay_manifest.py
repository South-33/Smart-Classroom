from __future__ import annotations

import json
from pathlib import Path

from pipeline.validation.build_continuity_rescue_replay_manifest import build_manifest


def _session(
    root: Path,
    name: str,
    *,
    group: str,
    started_at: str,
    duration: float,
    reason: str = "doorway_person",
) -> Path:
    session = root / name
    session.mkdir(parents=True)
    (session / "camera_a.mp4").write_bytes(b"a")
    (session / "camera_b.mp4").write_bytes(b"b")
    (session / "manifest.json").write_text(
        json.dumps(
            {
                "state": "complete",
                "started_at": started_at,
                "duration_seconds": duration,
                "videos": {"A": "camera_a.mp4", "B": "camera_b.mp4"},
                "metadata": {
                    "retention_class": "event",
                    "event_group_id": group,
                    "trigger_reasons": [reason],
                },
            }
        ),
        encoding="utf-8",
    )
    return session


def test_manifest_selects_longest_chunk_from_latest_distinct_groups(tmp_path: Path) -> None:
    _session(tmp_path, "old-long", group="g1", started_at="2026-09-15T10:00:00+00:00", duration=60)
    _session(tmp_path, "old-latest-short", group="g1", started_at="2026-09-15T12:30:00+00:00", duration=10)
    _session(tmp_path, "new", group="g2", started_at="2026-09-15T12:00:00+00:00", duration=20)
    _session(
        tmp_path,
        "ignored",
        group="g3",
        started_at="2026-09-15T13:00:00+00:00",
        duration=90,
        reason="manual",
    )

    manifest = build_manifest(tmp_path, max_groups=2)

    assert manifest["qualification_eligible"] is False
    assert [row["source_session"] for row in manifest["workloads"]] == ["old-long", "new"]
    assert len({row["source_event_group_id"] for row in manifest["workloads"]}) == 2

