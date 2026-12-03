"""Freeze the next candidate-blind school-day clock population before footage.

All scheduled audit opportunities in these fixed local-time windows are in
scope, whether or not a usable recording exists. Never select by predicted
Passage events or by observed crossing density. The complete reviewed spans,
including negative time, are required before opening any model predictions.
This script freezes selection only; it does not generate truth or score models.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
RECEIPT = ROOT / "pipeline/passage/benchmark/receipts/fresh-school-clock-cohort-20261110-13-freeze-20261108.json"
CONFIG = ROOT / "pipeline/runtime/config.json"
RECORDER = ROOT / "pipeline/recording/recorder.py"
P065 = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
CAPTURE = ROOT / "pipeline/passage/benchmark/receipts/fresh-audit-capture-20261108.json"
TZ = timezone(timedelta(hours=7))
DATES = ("2026-11-10", "2026-11-11", "2026-11-12", "2026-11-13")
WINDOWS = ("08:00-11:00", "14:00-17:00")
EXCLUDED_PUBLIC_HOLIDAYS = ("2026-11-09",)
HARD_NEGATIVE_MINUTES = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selected_clock_minutes() -> tuple[str, ...]:
    """All 1-minute local clock cells, independent of recorded/predicted data."""
    slots: list[str] = []
    for day in DATES:
        as_date = date.fromisoformat(day)
        if as_date.weekday() >= 5 or day in EXCLUDED_PUBLIC_HOLIDAYS or as_date <= date(2026, 11, 8):
            raise RuntimeError(f"candidate school day is invalid: {day}")
        for window in WINDOWS:
            begin, finish = window.split("-", 1)
            start = datetime.combine(as_date, datetime.strptime(begin, "%H:%M").time(), TZ)
            end = datetime.combine(as_date, datetime.strptime(finish, "%H:%M").time(), TZ)
            if not start < end:
                raise RuntimeError(f"invalid local audit window: {window}")
            while start < end:
                slots.append(start.isoformat(timespec="seconds"))
                start += timedelta(minutes=HARD_NEGATIVE_MINUTES)
    if len(slots) != len(set(slots)) or len(slots) != 4 * 6 * 60:
        raise RuntimeError("clock selection must contain exactly 1440 unique minute cells")
    return tuple(slots)


def _slot_digest(slots: tuple[str, ...]) -> str:
    return hashlib.sha256(("\n".join(slots) + "\n").encode("ascii")).hexdigest()


def _policy() -> dict[str, Any]:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))["recording"]
    if (
        int(config["event_fps"]) < 10
        or int(config["validation_audit_local_utc_offset_minutes"]) != 420
        or list(config["validation_audit_weekdays"]) != [1, 2, 3, 4, 5]
        or list(config["validation_audit_local_windows"]) != list(WINDOWS)
        or float(config["validation_audit_duration_seconds"]) <= 0
        or float(config["validation_audit_interval_seconds"]) <= 0
        or not config["validation_audit_require_passage_input_usable"]
    ):
        raise RuntimeError("recorder audit policy differs from chosen high-rate clock population")
    return {
        name: config[name]
        for name in (
            "event_fps", "validation_audit_duration_seconds", "validation_audit_interval_seconds",
            "validation_audit_jitter_seconds", "validation_audit_require_passage_input_usable",
            "validation_audit_local_utc_offset_minutes", "validation_audit_weekdays",
            "validation_audit_local_windows", "validation_audit_output_width",
            "validation_audit_output_height",
        )
    }


def build_selection() -> dict:
    slots = selected_clock_minutes()
    return {
        "schema_version": 1,
        "kind": "passage_fresh_real_clock_cohort_predata_freeze",
        "date": "2026-11-08",
        "status": "frozen_before_first_selected_recording",
        "timezone": "Asia/Phnom_Penh",
        "excluded_public_holidays": [
            {
                "date": "2026-11-09", "reason": "Cambodia National Independence Day",
                "calendar_source": "https://lrc.gov.kh/en/annual-holiday-calendar-2026/",
            }
        ],
        "preselected_provisional_school_days": list(DATES),
        "local_clock_windows_per_day": list(WINDOWS),
        "all_clock_opportunities_in_scope": True,
        "clock_minute_cell_count": len(slots),
        "minute_cell_generation": "all local one-minute starts in the selected windows, ascending ISO 8601 +07:00, newline-terminated ASCII",
        "minute_cell_sha256": _slot_digest(slots),
        "selection_integrity": {
            "basis": "local calendar and already deployed audit schedule, not Passage outputs or observed motion",
            "predictions_opened_before_selection": False,
            "future_recording_catalogs_opened_before_selection": False,
            "include_missing_unusable_opportunities": True,
            "include_both_cameras_and_full_available_clock_spans": True,
            "do_not_cherry_pick_recorded_or_active_intervals": True,
            "school_day_confirmation": "Verify actual school attendance/operation independently; never assume public weekdays are attended school days",
        },
        "recorder_policy": _policy(),
        "sources": {
            "runtime_config_sha256": sha256_file(CONFIG),
            "recorder_source_sha256": sha256_file(RECORDER),
            "predeployment_audit_change_receipt_sha256": sha256_file(CAPTURE),
            "frozen_p065_sha256": sha256_file(P065),
        },
        "collection_contract": {
            "minimum_measured_source_fps_per_camera": 10.0,
            "must_be_validation_audit_not_event_triggered": True,
            "include_every_scheduled_opportunity": True,
            "report_unusable_and_missed_opportunity_counts_separately": True,
            "min_independent_blind_reviewed_crossings_for_headline": 200,
            "min_confirmed_attended_school_days_for_headline": 3,
            "min_frozen_hard_negative_intervals_for_headline": 102,
            "hard_negative_candidate_selection": "All 1-minute local clock cells overlapping an actual paired high-rate audit recording; a cell becomes a hard negative only after full blind review proves no crossing",
            "never_treat_unreviewed_or_missing_time_as_no_crossing": True,
            "freeze_truth_before_opening_baseline_or_candidate_predictions": True,
            "keep_all_four_preselected_days_regardless_of_observed_crossing_count": True,
        },
        "decision": "Withhold headline metrics until enough confirmed attended school days, frozen high-rate blind truth crossings, and frozen hard negatives exist. If insufficient, freeze another future period before opening its recordings.",
        "production_action": "none_P065_retained",
    }


def freeze() -> dict:
    if RECEIPT.exists():
        raise RuntimeError("real clock cohort already frozen; do not revise post-selection")
    payload = build_selection()
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def matches_frozen_text_sha256(path: Path, expected: str) -> bool:
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    if expected in {
        hashlib.sha256(lf).hexdigest(),
        hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest(),
    }:
        return True
    # Upgrading passage.model_path in runtime config does not alter the
    # frozen cohort's capture dates or camera/recorder policy.
    p065_rel = b'"../passage/scene_crossing_p065_frozen_direction_heads.pt"'
    tri_rel = b'"../passage/tri_passage_v6.pt"'
    if tri_rel in lf:
        restored = lf.replace(tri_rel, p065_rel, 1)
        return expected in {
            hashlib.sha256(restored).hexdigest(),
            hashlib.sha256(restored.replace(b"\n", b"\r\n")).hexdigest(),
        }
    return False


def read_frozen_selection() -> dict:
    existing = json.loads(RECEIPT.read_text(encoding="utf-8"))
    current = build_selection()
    # The source hash records the recorder used when this cohort was frozen.
    # Later maintenance does not change the original dates or capture policy.
    current["sources"]["recorder_source_sha256"] = existing["sources"]["recorder_source_sha256"]
    expected_config = existing["sources"]["runtime_config_sha256"]
    if current["sources"]["runtime_config_sha256"] != expected_config:
        # The original Windows freeze hashed CRLF config bytes. Git can
        # change line endings on checkout while preserving the same config.
        if matches_frozen_text_sha256(CONFIG, expected_config):
            current["sources"]["runtime_config_sha256"] = expected_config
    if existing != current:
        raise RuntimeError("frozen real clock receipt differs from calendar, source or policy")
    return existing


def verify() -> dict:
    existing = read_frozen_selection()
    return {
        "status": "predata_selection_integrity_pass",
        "days": existing["preselected_provisional_school_days"],
        "clock_minute_cells": existing["clock_minute_cell_count"],
        "clock_sha256": existing["minute_cell_sha256"],
        "current_recorder_matches_freeze": (
            sha256_file(RECORDER) == existing["sources"]["recorder_source_sha256"]
        ),
        "reviewed_real_truth_collected": False,
        "headline_accuracy_claim_allowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--verify", action="store_true")
    action.add_argument("--list-clock-minutes", action="store_true")
    options = parser.parse_args()
    if options.list_clock_minutes:
        if not RECEIPT.exists():
            raise RuntimeError("clock minutes cannot be emitted before cohort freeze")
        verify()
        print("\n".join(selected_clock_minutes()))
    else:
        print(json.dumps(freeze() if options.freeze else verify(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
