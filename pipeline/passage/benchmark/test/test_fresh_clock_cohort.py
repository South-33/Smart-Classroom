"""Pre-data, prediction-independent clock cohort integrity checks."""

from __future__ import annotations

from datetime import date
import json

import pytest

from pipeline.passage.benchmark import fresh_clock_cohort as clock


def test_four_provisional_nonholiday_weekdays_are_frozen_before_footage() -> None:
    assert clock.DATES == (
        "2026-11-10", "2026-11-11", "2026-11-12", "2026-11-13"
    )
    assert "2026-11-09" in clock.EXCLUDED_PUBLIC_HOLIDAYS
    assert all(date.fromisoformat(value).weekday() < 5 for value in clock.DATES)
    assert min(clock.DATES) > "2026-11-08"


def test_clock_population_is_complete_and_hash_stable() -> None:
    slots = clock.selected_clock_minutes()
    assert len(slots) == 1440
    assert len(set(slots)) == len(slots)
    assert slots[0] == "2026-11-10T08:00:00+07:00"
    assert slots[-1] == "2026-11-13T16:59:00+07:00"
    assert clock._slot_digest(slots) == (
        "47d8425b3098f1f85c29875a34d6cb0c1b23f9c99957d2cf7f24726edd648008"
    )


def test_frozen_audit_source_and_truth_gates_remain_bound() -> None:
    frozen = json.loads(clock.RECEIPT.read_text(encoding="utf-8"))
    assert clock.verify()["status"] == "predata_selection_integrity_pass"
    assert frozen["sources"]["frozen_p065_sha256"] == clock.sha256_file(clock.P065)
    assert frozen["collection_contract"]["minimum_measured_source_fps_per_camera"] == 10.0
    assert frozen["collection_contract"]["min_confirmed_attended_school_days_for_headline"] >= 3
    assert frozen["collection_contract"]["min_independent_blind_reviewed_crossings_for_headline"] >= 200
    assert frozen["collection_contract"]["min_frozen_hard_negative_intervals_for_headline"] >= 102
    assert frozen["production_action"] == "none_P065_retained"
    with pytest.raises(RuntimeError, match="already frozen"):
        clock.freeze()


def test_frozen_config_accepts_checkout_line_endings_only(tmp_path, monkeypatch) -> None:
    lf = clock.CONFIG.read_bytes().replace(b"\r\n", b"\n")
    config = tmp_path / "config.json"
    monkeypatch.setattr(clock, "CONFIG", config)
    for raw in (lf, lf.replace(b"\n", b"\r\n")):
        config.write_bytes(raw)
        assert clock.verify()["status"] == "predata_selection_integrity_pass"

    config.write_bytes(lf + b" ")
    with pytest.raises(RuntimeError, match="differs from calendar, source or policy"):
        clock.read_frozen_selection()


def test_recorder_update_reports_drift_and_keeps_frozen_provenance(tmp_path, monkeypatch) -> None:
    frozen = json.loads(clock.RECEIPT.read_bytes())
    recorder = tmp_path / "recorder.py"
    recorder.write_text("# later recorder maintenance\n", encoding="utf-8")
    monkeypatch.setattr(clock, "RECORDER", recorder)

    assert clock.read_frozen_selection() == frozen
    status = clock.verify()
    assert status["status"] == "predata_selection_integrity_pass"
    assert status["current_recorder_matches_freeze"] is False
    assert status["headline_accuracy_claim_allowed"] is False
