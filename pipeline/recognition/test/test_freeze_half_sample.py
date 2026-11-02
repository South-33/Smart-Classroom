"""Native half-enrollment sample freezing is read-only and source-bound."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

import pytest

from pipeline.recognition.freeze_half_sample import freeze_half_sample


def _source_gallery(path: Path) -> None:
    with sqlite3.connect(path) as database:
        database.executescript(
            """
            CREATE TABLE captures (
                capture_id TEXT PRIMARY KEY,
                encounter_id TEXT NOT NULL,
                created_at REAL NOT NULL,
                run_id TEXT NOT NULL,
                slot_id TEXT NOT NULL,
                frame_index INTEGER NOT NULL
            );
            CREATE TABLE capture_scenes (
                run_id TEXT NOT NULL,
                slot_id TEXT NOT NULL,
                frame_index INTEGER NOT NULL,
                jpeg BLOB NOT NULL,
                PRIMARY KEY (run_id,slot_id,frame_index)
            );
            CREATE TABLE review_actions (sequence INTEGER);
            CREATE TABLE deleted_encounters (encounter_id TEXT);
            CREATE TABLE source_confirmations (source_face_sha256 TEXT);
            """
        )
        rows = [
            ("before", "E0", 90.0, "run", "A", 9),
            ("one", "E1", 100.0, "run", "A", 10),
            ("two", "E1", 110.0, "run", "A", 11),
            ("three", "E2", 120.0, "run", "B", 12),
            ("after", "E3", 130.0, "run", "B", 13),
        ]
        database.executemany(
            "INSERT INTO captures VALUES (?,?,?,?,?,?)",
            rows,
        )
        database.executemany(
            "INSERT INTO capture_scenes VALUES (?,?,?,?)",
            [("run", slot, frame, b"jpeg") for *_prefix, slot, frame in rows],
        )
        database.execute("INSERT INTO review_actions VALUES (1)")
        database.execute("INSERT INTO deleted_encounters VALUES ('deleted')")
        database.execute("INSERT INTO source_confirmations VALUES ('sha')")
        database.commit()


def test_freeze_half_sample_is_half_open_and_strips_review_topology(tmp_path: Path) -> None:
    source = tmp_path / "source.sqlite3"
    _source_gallery(source)
    registry = tmp_path / "registry.json"
    registry.write_text('{"stores":[]}', encoding="utf-8")
    status = tmp_path / "status.json"
    status.write_text('{"state":"running"}', encoding="utf-8")
    output = tmp_path / "frozen"
    start = datetime.fromtimestamp(100.0, timezone.utc)
    end = datetime.fromtimestamp(130.0, timezone.utc)

    before = source.read_bytes()
    payload = freeze_half_sample(
        source_gallery=source,
        registry_path=registry,
        status_path=status,
        output_dir=output,
        start=start,
        end=end,
    )

    assert source.read_bytes() == before
    assert payload["selection"]["captures"] == 3
    assert payload["selection"]["encounters"] == 2
    assert payload["selection"]["slots"] == {"A": 2, "B": 1}
    assert payload["selection"]["captures_per_encounter"] == {"1": 1, "2": 1}
    assert payload["selection"]["scene_frames"] == 3
    assert payload["review_topology_cleared"] == [
        "review_actions",
        "deleted_encounters",
        "source_confirmations",
    ]
    with sqlite3.connect(output / "gallery-full.sqlite3") as database:
        assert database.execute("SELECT count(*) FROM captures").fetchone()[0] == 5
    with sqlite3.connect(output / "gallery-sample.sqlite3") as database:
        assert [
            row[0]
            for row in database.execute(
                "SELECT capture_id FROM captures ORDER BY created_at"
            )
        ] == ["one", "two", "three"]
        assert database.execute("SELECT count(*) FROM capture_scenes").fetchone()[0] == 3
        for table in ("review_actions", "deleted_encounters", "source_confirmations"):
            assert database.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
    assert json.loads((output / "enrollment-registry.json").read_text()) == {
        "stores": []
    }
    assert json.loads((output / "status-at-freeze.json").read_text()) == {
        "state": "running"
    }
    manifest = json.loads((output / "freeze-manifest.json").read_text())
    assert manifest["tool"].endswith("/v1")
    assert len(manifest["tool_source_sha256"]) == 64
    assert set(manifest["files"]) == {
        "gallery-full.sqlite3",
        "gallery-sample.sqlite3",
        "enrollment-registry.json",
        "status-at-freeze.json",
    }


def test_freeze_half_sample_refuses_overwrite_and_bad_time_ranges(tmp_path: Path) -> None:
    source = tmp_path / "source.sqlite3"
    _source_gallery(source)
    registry = tmp_path / "registry.json"
    registry.write_text("{}", encoding="utf-8")
    status = tmp_path / "status.json"
    status.write_text("{}", encoding="utf-8")
    output = tmp_path / "frozen"
    output.mkdir()

    with pytest.raises(FileExistsError):
        freeze_half_sample(
            source_gallery=source,
            registry_path=registry,
            status_path=status,
            output_dir=output,
            start=datetime.fromtimestamp(100, timezone.utc),
            end=datetime.fromtimestamp(110, timezone.utc),
        )
    output.rmdir()
    with pytest.raises(ValueError):
        freeze_half_sample(
            source_gallery=source,
            registry_path=registry,
            status_path=status,
            output_dir=output,
            start=datetime.fromtimestamp(110, timezone.utc),
            end=datetime.fromtimestamp(100, timezone.utc),
        )
    assert not output.exists()


def test_freeze_half_sample_rejects_partial_json_evidence(tmp_path: Path) -> None:
    source = tmp_path / "source.sqlite3"
    _source_gallery(source)
    registry = tmp_path / "registry.json"
    registry.write_text('{"stores":[]}', encoding="utf-8")
    status = tmp_path / "status.json"
    status.write_text('{"state":', encoding="utf-8")
    output = tmp_path / "frozen"

    with pytest.raises(json.JSONDecodeError):
        freeze_half_sample(
            source_gallery=source,
            registry_path=registry,
            status_path=status,
            output_dir=output,
            start=datetime.fromtimestamp(100, timezone.utc),
            end=datetime.fromtimestamp(130, timezone.utc),
        )

    assert not output.exists()


def test_freeze_half_sample_compacts_filtered_database(tmp_path: Path) -> None:
    source = tmp_path / "source.sqlite3"
    _source_gallery(source)
    with sqlite3.connect(source) as database:
        database.executemany(
            "INSERT INTO captures VALUES (?,?,?,?,?,?)",
            [
                (
                    f"outside-{index:05d}",
                    "E" + ("x" * 500) + str(index),
                    10.0,
                    "run",
                    "A",
                    1000 + index,
                )
                for index in range(4000)
            ],
        )
        database.commit()
    registry = tmp_path / "registry.json"
    registry.write_text('{"stores":[]}', encoding="utf-8")
    status = tmp_path / "status.json"
    status.write_text('{"state":"running"}', encoding="utf-8")
    output = tmp_path / "frozen"

    freeze_half_sample(
        source_gallery=source,
        registry_path=registry,
        status_path=status,
        output_dir=output,
        start=datetime.fromtimestamp(100.0, timezone.utc),
        end=datetime.fromtimestamp(130.0, timezone.utc),
    )

    full = output / "gallery-full.sqlite3"
    sample = output / "gallery-sample.sqlite3"
    assert sample.stat().st_size < full.stat().st_size / 4
    with sqlite3.connect(sample) as database:
        assert database.execute("PRAGMA freelist_count").fetchone()[0] == 0
