"""Offline gallery evidence checks; no runtime models, cameras or identity writes."""

from __future__ import annotations

import json
import gzip
from pathlib import Path

import numpy as np
import pytest

from pipeline.production.recognition.pilot_gallery_eval import (
    ranked_anchor_scores,
    review_candidates,
    registry_diagnostics,
    reviewed_visit_diagnostics,
)


def _write_visits(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _visit(person: str, encounter: str, split: str, vector: list[float], *,
           group: str | None = None, reviewed: bool = True,
           backend: str = "rgb-v1") -> dict:
    return {
        "person_id": person, "encounter_id": encounter,
        "capture_group_id": group or encounter, "split": split,
        "embedding": vector, "reviewed": reviewed, "backend": backend,
    }


def test_frozen_anchors_do_not_chain_through_a_bad_probe() -> None:
    a = np.array([[1.0, 0.0]], dtype=np.float32)
    b = np.array([[0.8, 0.6]], dtype=np.float32)
    c = np.array([[0.28, 0.96]], dtype=np.float32)
    # A resembles B, and B resembles C, but C does not match anchor A.
    assert float((a @ b.T)[0, 0]) > 0.75
    assert float((b @ c.T)[0, 0]) > 0.75
    original_anchor = a.copy()
    assert ranked_anchor_scores(c, {"A": a})[0][1] < 0.5
    assert ranked_anchor_scores(b, {"A": a})[0][1] > 0.75
    # A provisional matching proposal does not mutate the original reference.
    np.testing.assert_array_equal(a, original_anchor)
    assert ranked_anchor_scores(c, {"A": a})[0][1] < 0.5


def test_reviewed_cross_visit_counts_known_and_nonmember_once_per_visit(tmp_path: Path) -> None:
    source = tmp_path / "reviewed.jsonl"
    rows = [
        _visit("p1", "r1", "reference", [1, 0, 0], group="day1"),
        _visit("p2", "r2", "reference", [0, 1, 0], group="day1"),
        _visit("p1", "v1", "probe", [0.95, 0.05, 0], group="day2"),
        _visit("p1", "v1", "probe", [0.96, 0.04, 0], group="day2"),
        _visit("p3", "v2", "probe", [0, 0, 1], group="day3"),
    ]
    _write_visits(source, rows)
    report = reviewed_visit_diagnostics(source, thresholds=(0.5,), margins=(0.06,))
    assert report["reference_identities"] == 2
    assert report["held_out_probe_encounters"] == 2
    assert report["held_out_known_encounters"] == 1
    assert report["held_out_nonmember_encounters"] == 1
    assert report["experimental_operating_points"] == [{
        "threshold": 0.5, "margin": 0.06,
        "known_correct": 1, "known_wrong_identity": 0, "known_abstained": 0,
        "unknown_false_identified": 0, "unknown_rejected": 1,
    }]


def test_reviewed_visit_refuses_automatic_labels_and_session_leakage(tmp_path: Path) -> None:
    source = tmp_path / "reviewed.jsonl"
    rows = [
        _visit("p1", "r1", "reference", [1, 0], group="same"),
        _visit("p1", "v1", "probe", [1, 0], group="same"),
    ]
    _write_visits(source, rows)
    with pytest.raises(ValueError, match="leakage"):
        reviewed_visit_diagnostics(source)
    rows[1]["capture_group_id"] = "another"
    rows[1]["reviewed"] = False
    _write_visits(source, rows)
    with pytest.raises(ValueError, match="review"):
        reviewed_visit_diagnostics(source)


def test_reviewed_visit_rejects_backend_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "reviewed.jsonl"
    rows = [
        _visit("p1", "r1", "reference", [1, 0]),
        _visit("p1", "v1", "probe", [1, 0], backend="legacy"),
    ]
    _write_visits(source, rows)
    with pytest.raises(ValueError, match="namespaces"):
        reviewed_visit_diagnostics(source)


def test_nonmember_near_one_anchor_is_counted_as_false_identification(tmp_path: Path) -> None:
    source = tmp_path / "reviewed.jsonl"
    _write_visits(source, [
        _visit("p1", "r1", "reference", [1, 0, 0], group="reference_day"),
        _visit("p2", "r2", "reference", [0, 1, 0], group="reference_day"),
        _visit("p3", "v1", "probe", [0.99, 0.1, 0], group="other_day"),
    ])
    report = reviewed_visit_diagnostics(source, thresholds=(0.5,), margins=(0.06,))
    assert report["experimental_operating_points"][0]["unknown_false_identified"] == 1
    assert report["experimental_operating_points"][0]["unknown_rejected"] == 0


def test_registry_reports_anonymous_in_sample_results(tmp_path: Path) -> None:
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"stores": [{
        "embedding_backend": "test-rgb-v1",
        "identities": [
            {"label": "private-1", "embeddings": [[1, 0], [0.9, 0.1]]},
            {"label": "private-2", "embeddings": [[0, 1], [0.1, 0.9]]},
        ],
    }]}), encoding="utf-8")
    report = registry_diagnostics(path)
    assert "private-1" not in json.dumps(report)
    assert report["cross_visit_accuracy"] == "not_measured"
    assert report["stores"][0]["samples_with_competing_profiles"] == 4
    assert report["stores"][0]["samples_closer_to_own_profile"] == 4


def test_review_candidates_selects_only_one_moment_per_camera_track(tmp_path: Path) -> None:
    recording = tmp_path / "20261014_test"
    recording.mkdir()
    sidecar = recording / "samples.jsonl.gz"
    with gzip.open(sidecar, "wt", encoding="utf-8") as stream:
        for index, quality in enumerate((0.4, 0.8, 0.6)):
            track = {
                "track_id": 7, "face_bbox": [0, 0, 110, 110],
                "face_quality_score": quality, "pad_status": "live",
                "decision_status": "unknown",
            }
            stream.write(json.dumps({"sample_index": index, "tracks": {
                "A": {"tracks": [track]}, "B": {"tracks": []},
            }}) + "\n")
    report = review_candidates(tmp_path)
    assert len(report["candidate_moments"]) == 1
    assert report["candidate_moments"][0]["sample_index"] == 1
    assert report["candidate_moments"][0]["track_id"] == 7
    assert "identity_label" not in json.dumps(report)
