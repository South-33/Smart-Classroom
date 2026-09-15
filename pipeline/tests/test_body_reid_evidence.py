from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest


MODULE_PATH = Path(__file__).parents[1] / "validation" / "run_body_reid_evidence.py"
SPEC = importlib.util.spec_from_file_location("body_reid_evidence", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
BODY = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = BODY
SPEC.loader.exec_module(BODY)


def _track(track_id: int, *, label: str | None = None, bbox=(100, 80, 220, 360)) -> dict:
    row = {
        "track_id": track_id,
        "bbox": list(bbox),
        "confidence": 0.9,
        "is_known": label is not None,
        "decision_status": "accepted" if label is not None else "unknown",
    }
    if label is not None:
        row["decision_label"] = label
    return row


def _sample(timestamp_ms: float, tracks: list[dict]) -> dict:
    return {
        "A": {"captured_at_ns": int(timestamp_ms * 1_000_000)},
        "tracks": {"A": {"frame_size": [640, 480], "tracks": tracks}},
    }


def _observation(
    session: str,
    camera: str,
    sample_index: int,
    timestamp_ms: float,
    track_id: int,
    label: str,
    bbox=(100, 80, 220, 360),
):
    return BODY.Observation(
        session,
        camera,
        sample_index,
        timestamp_ms,
        track_id,
        label,
        bbox,
        (640, 480),
        0.9,
    )


def test_plan_rejects_non_spent_or_blind_inputs(tmp_path: Path) -> None:
    samples = tmp_path / "samples.jsonl"
    video = tmp_path / "camera_a.mp4"
    samples.write_text("{}\n", encoding="utf-8")
    video.write_bytes(b"video")
    plan = tmp_path / "plan.json"
    payload = {
        "schema_version": 1,
        "evidence_scope": "spent_development_only",
        "qualification_eligible": False,
        "sessions": [
            {
                "session_id": "s1",
                "evidence_state": "untouched",
                "samples_path": str(samples),
                "videos": {"A": str(video)},
            }
        ],
    }
    plan.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="explicitly marked spent"):
        BODY.load_plan(plan)

    with pytest.raises(ValueError, match="refuses blind/prospective"):
        BODY._safe_path(Path("output/automatic_recordings/validation_audit/session/samples.jsonl"))


def test_ambiguity_census_requires_the_actual_failure_mode_and_later_face_truth() -> None:
    first = _track(1, label="alice")
    first["track_association"] = {"ambiguous": False}
    ambiguous_a = _track(1)
    ambiguous_a["track_association"] = {"ambiguous": True}
    ambiguous_b = _track(1)
    ambiguous_b["track_association"] = {"ambiguous": True}
    replacement = _track(2)
    replacement["track_association"] = {"ambiguous": False}
    confirmed = _track(2, label="alice")
    confirmed["track_association"] = {"ambiguous": False}
    samples = [
        _sample(1_000.0, [first]),
        _sample(1_100.0, [ambiguous_a]),
        _sample(1_200.0, [ambiguous_b]),
        _sample(1_300.0, [replacement]),
        _sample(1_400.0, [confirmed]),
    ]

    census = BODY.association_ambiguity_census(samples, ("A",))

    assert census["track_rows"] == 5
    assert census["association_metadata_rows"] == 5
    assert census["ambiguous_track_rows"] == 2
    assert census["ambiguity_episodes"] == 1
    assert census["episodes_with_pre_ambiguity_hard_face"] == 1
    assert census["episodes_face_reconfirmed_same_identity_any_raw"] == 1
    assert census["episodes_face_reconfirmed_same_identity_same_raw"] == 0
    assert census["episodes_face_reconfirmed_same_identity_different_raw"] == 1
    assert census["episodes_same_raw_face_conflict"] == 0


def test_fragment_truth_comes_from_later_hard_face_acceptance(tmp_path: Path) -> None:
    session = BODY.SessionSpec("s1", tmp_path / "samples.jsonl", {"A": tmp_path / "a.mp4"}, "test")
    samples = [
        _sample(1_000.0, [_track(1, label="alice")]),
        _sample(1_100.0, []),
        _sample(1_200.0, [_track(2)]),
        _sample(1_300.0, [_track(2, label="alice")]),
    ]

    fragments = BODY.collect_fragments(session, samples)

    assert len(fragments) == 1
    assert fragments[0].truth == "same"
    assert fragments[0].future_label == "alice"


def test_pair_builder_covers_useful_same_and_different_relations() -> None:
    observations = [
        _observation("s1", "A", 0, 1_000.0, 1, "alice"),
        _observation("s1", "A", 5, 1_500.0, 1, "alice"),
        _observation("s1", "A", 6, 1_600.0, 2, "alice"),
        _observation("s1", "B", 7, 1_700.0, 5, "alice"),
        _observation("s2", "A", 0, 2_000.0, 7, "bob"),
        _observation("s2", "B", 1, 2_100.0, 8, "bob"),
    ]

    pairs = BODY.collect_pair_candidates(observations, max_per_relation=4)
    relations = {pair.relation for pair in pairs}

    assert "same_label_same_track" in relations
    assert "same_label_different_track" in relations
    assert "same_label_cross_camera" in relations
    assert "different_label_same_camera" in relations
    assert "different_label_cross_camera" in relations


def test_pair_result_never_serializes_raw_identity_labels() -> None:
    source = _observation("s1", "A", 0, 1_000.0, 1, "alice")
    candidate = _observation("s2", "A", 0, 2_000.0, 2, "bob")
    pair = BODY.PairCandidate("different_label_same_camera", source, candidate)

    class Store:
        @staticmethod
        def read(_observation):
            return np.zeros((480, 640, 3), dtype=np.uint8), (100, 80, 220, 360)

    result = BODY.evaluate_pair(pair, store=Store(), encoder=None)
    serialized = json.dumps(result)

    assert "alice" not in serialized
    assert "bob" not in serialized
    assert result["truth_relation"] == "different"
    assert "source_label" not in result
    assert "candidate_label" not in result


def test_rank_probability_is_threshold_free_and_handles_ties() -> None:
    assert BODY._rank_probability([0.9, 0.5], [0.5, 0.1]) == pytest.approx(0.875)
    assert BODY._rank_probability([], [0.1]) is None
