from __future__ import annotations

import json

from pipeline.validation.experiments.passage_research.paired_recording_timeline_review import (
    _read_candidate_manifest,
)


def test_read_candidate_manifest_skips_invalid_archive_entries(tmp_path) -> None:
    empty = tmp_path / "empty.json"
    empty.write_text("", encoding="utf-8")
    assert _read_candidate_manifest(empty) is None

    non_object = tmp_path / "array.json"
    non_object.write_text("[]", encoding="utf-8")
    assert _read_candidate_manifest(non_object) is None


def test_read_candidate_manifest_returns_valid_object(tmp_path) -> None:
    path = tmp_path / "manifest.json"
    payload = {"started_at": "2026-09-07T01:00:00+00:00"}
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert _read_candidate_manifest(path) == payload
