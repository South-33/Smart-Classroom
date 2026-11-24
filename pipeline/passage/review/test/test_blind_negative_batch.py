import json

import pytest

from pipeline.passage.review.blind_negative_batch import batch
from pipeline.passage.review.recordings import _write
from pipeline.passage.training.source_binding import sha256_file


@pytest.fixture
def example(tmp_path):
    sid = "20261117_101250_730f2097"
    base = tmp_path / "reviews"
    folder = base / f"adjudicate-{sid}"
    folder.mkdir(parents=True)
    retained = folder / "review.mp4"
    retained.write_bytes(b"review video")
    cached = tmp_path / "cached.mp4"
    cached.write_bytes(retained.read_bytes())
    media = "review-000-test.mp4"
    safe = base / f"safe-inspect-{sid}.json"
    raw = folder / "raw.json"
    _write(safe, {"session_id": sid, "independent_audit_eligible": True, "reviewed_media": [media],
                  "source_cadence": {"verified": True, "elapsed_seconds": 10.0,
                                     "cameras": {k: {"verified": True, "distinct_source_frames": 150,
                                                     "max_source_gap_ms": 100.0} for k in "AB"}},
                  "minimum_measured_source_fps": 15.0, "clips": [{"media": media, "video": str(cached),
                    "sha256": sha256_file(retained), "bounds": {"start_frame": 0, "end_frame": 149}}]})
    _write(raw, {"status": "SUCCESS", "structured_output": {"reviewed_all": True, "view_quality": "usable",
                "crossings": [], "unclear": [], "first_frame_observed": 1, "last_frame_observed": 148,
                "hard_negatives": [{}]}})
    geometry, diagnostic = tmp_path / "geometry.json", tmp_path / "diagnostic.json"
    _write(geometry, {"sessions": [{"session": sid, "visual_geometry_at_three_samples": "classroom_view_present",
                    "frames": {"a": 150, "b": 150}, "source_timing_sha256": "a" * 64, "source_seconds": 10.0}]})
    _write(diagnostic, {"sessions": []})
    label, manifest, decisions = (tmp_path / n for n in ("truth.json", "heldout.json", "decisions.json"))
    _write(label, {"session_id": sid, "events": [], "review": {"candidate_output_opened_before_truth": False,
                  "selection_integrity": "candidate_blind_navigation"}, "hard_negative_intervals": [{
                  "start_seconds": 1 / 15, "end_seconds": 148 / 15, "details": {"review_timing": {
                      "input_clock": "source_frames", "media": media, "source_start_frame": 1, "source_end_frame": 148,
                      "recorded_start_at": "2026-11-17T10:00:00+07:00", "recorded_end_at": "2026-11-17T10:00:09.8+07:00"}}}]})
    trace = tmp_path / "observations"
    trace.mkdir()
    for camera in "AB":
        (trace / f"camera_{camera}.samples.jsonl.gz").write_bytes(b"opaque observation bytes")
    _write(manifest, {"sessions": [{"session_id": sid, "split": "heldout", "aggregate_metrics": True,
                                   "ground_truth": str(label), "trace_dir": str(trace)}]})
    return base, geometry, diagnostic, [sid], manifest, decisions, label, raw, cached


def test_prepare_and_verify_retired_media(example):
    base, geometry, diagnostic, ids, manifest, decisions, label, _, cached = example
    before = sha256_file(diagnostic)
    payload = batch(base, geometry, diagnostic, ids)
    assert payload["sessions"][0]["decisions"] == [{"truth": "no_crossing", "start_frame": 1, "end_frame": 148}]
    _write(decisions, payload)
    cached.unlink()
    with pytest.raises(ValueError, match="cached review media missing"):
        batch(base, geometry, diagnostic, ids)
    result = batch(base, geometry, diagnostic, ids, manifest=manifest, decisions=decisions, diagnostic_sha256=before)
    assert result["totals"] == {"sessions": 1, "truth_crossings": 0, "labeled_media_seconds": 9.8}
    assert result["sessions"][0]["truth_sha256"] == sha256_file(label)
    assert sha256_file(diagnostic) == before
    assert all(b"\r\n" not in p.read_bytes() for p in (manifest, label, decisions))
    t = json.loads(label.read_bytes())
    t["hard_negative_intervals"][0]["details"]["review_timing"]["source_start_frame"] = 0
    _write(label, t)
    with pytest.raises(ValueError, match="frame bounds or media differ"):
        batch(base, geometry, diagnostic, ids, manifest=manifest, decisions=decisions, diagnostic_sha256=before)


@pytest.mark.parametrize("field,value,message", [
    ("crossings", [{}], "explicit review decisions"),
    ("unclear", [{}], "explicit review decisions"),
    ("reviewed_all", False, "incomplete or unusable"),
    ("last_frame_observed", 150, "invalid inspected frame bounds"),
])
def test_reject_unsafe_review(example, field, value, message):
    base, geometry, diagnostic, ids, _, _, _, raw, _ = example
    r = json.loads(raw.read_bytes())
    r["structured_output"][field] = value
    _write(raw, r)
    with pytest.raises(ValueError, match=message):
        batch(base, geometry, diagnostic, ids)


def test_reject_changed_media_or_diagnostic_membership(example):
    base, geometry, diagnostic, ids, _, _, _, _, cached = example
    cached.write_bytes(b"other video")
    with pytest.raises(ValueError, match="cached media digest mismatch"):
        batch(base, geometry, diagnostic, ids)
    _write(diagnostic, {"sessions": [{"session_id": ids[0]}]})
    with pytest.raises(ValueError, match="diagnostic overlap"):
        batch(base, geometry, diagnostic, ids)


def test_reject_inconsistent_source_clock(example):
    base, geometry, diagnostic, ids, *_ = example
    safe = base / f"safe-inspect-{ids[0]}.json"
    item = json.loads(safe.read_bytes())
    item["source_cadence"]["cameras"]["B"]["max_source_gap_ms"] = 10001
    _write(safe, item)
    with pytest.raises(ValueError, match="inconsistent source clock"):
        batch(base, geometry, diagnostic, ids)
    item["source_cadence"]["elapsed_seconds"] = 11.0
    _write(safe, item)
    with pytest.raises(ValueError, match="source elapsed clock differs"):
        batch(base, geometry, diagnostic, ids)


def test_explicit_tail_exclusion(example):
    base, geometry, diagnostic, ids, manifest, decisions, label, *_ = example
    cutoff = {ids[0]: 120}
    for bad in ({ids[0]: 149}, {ids[0]: 1}, {"other": 120}):
        with pytest.raises(ValueError, match="tail exclusion"):
            batch(base, geometry, diagnostic, ids, end_frames=bad)
    payload = batch(base, geometry, diagnostic, ids, end_frames=cutoff)
    assert payload["sessions"][0]["decisions"][0]["end_frame"] == 120
    _write(decisions, payload)
    truth = json.loads(label.read_bytes())
    interval = truth["hard_negative_intervals"][0]
    interval["end_seconds"] = 8.0
    interval["details"]["review_timing"]["source_end_frame"] = 120
    _write(label, truth)
    kwargs = dict(manifest=manifest, decisions=decisions, diagnostic_sha256=sha256_file(diagnostic))
    with pytest.raises(ValueError, match="save decisions differ"):
        batch(base, geometry, diagnostic, ids, **kwargs)
    result = batch(base, geometry, diagnostic, ids, end_frames=cutoff, **kwargs)["sessions"][0]
    assert result["independent_inspected_source_frame_bounds"] == [1, 148]
    assert result["inspected_source_frame_bounds"] == [1, 120]
    assert result["deferred_tail_source_frame_bounds"] == [121, 148]
