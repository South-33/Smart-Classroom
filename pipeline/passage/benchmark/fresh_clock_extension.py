"""Freeze an additional future school-clock cohort before any footage exists.

If an offline device or unattended school days make the November 10-13
selection unusable, this independently preselected November 16-20 backup
remains available. Selection is by calendar only: all potential audit starts,
including missing footage, stay in scope. This does NOT trigger recording,
prove school attendance, collect labels, or qualify any model.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
import json

from pipeline.passage.benchmark import fresh_clock_cohort as original


RECEIPT = (original.ROOT / "pipeline/passage/benchmark/receipts/"
           "fresh-school-clock-cohort-extension-20261116-20-freeze-20261110.json")
BACKUP_DATES = ("2026-11-16", "2026-11-17", "2026-11-18",
                "2026-11-19", "2026-11-20")
FROZEN_ON = "2026-11-10"


def clock_minutes() -> tuple[str, ...]:
    slots = []
    previous_end = date.fromisoformat(original.DATES[-1])
    for text in BACKUP_DATES:
        day = date.fromisoformat(text)
        if day.weekday() >= 5 or day <= previous_end:
            raise ValueError("extension must cover future weekdays after first cohort")
        for period in original.WINDOWS:
            start_clock, end_clock = period.split("-", 1)
            start = datetime.combine(
                day, datetime.strptime(start_clock, "%H:%M").time(), original.TZ)
            finish = datetime.combine(
                day, datetime.strptime(end_clock, "%H:%M").time(), original.TZ)
            while start < finish:
                slots.append(start.isoformat(timespec="seconds"))
                start += timedelta(minutes=1)
    if len(slots) != 5 * 6 * 60 or len(slots) != len(set(slots)):
        raise ValueError("five complete school audit clock days required")
    return tuple(slots)


def build() -> dict:
    previous = original.read_frozen_selection()
    policy = previous["recorder_policy"]
    if (date.fromisoformat(FROZEN_ON) >= date.fromisoformat(BACKUP_DATES[0])
        or date.fromisoformat(FROZEN_ON) < date.fromisoformat(original.DATES[0])):
        raise ValueError("backup freeze date must precede future recordings")
    slots = clock_minutes()
    contract = dict(previous["collection_contract"])
    contract.pop("keep_all_four_preselected_days_regardless_of_observed_crossing_count")
    contract["keep_all_five_backup_days_regardless_of_observed_crossing_count"] = True
    contract["extension_evidence_requires_independent_truth_before_predictions"] = True
    contract["original_cohort_remains_separate_until_scope_and_coverage_are_audited"] = True
    return dict(
        schema_version=1,
        kind="passage_fresh_real_clock_cohort_predata_extension_freeze",
        date=FROZEN_ON,
        timezone="Asia/Phnom_Penh",
        status="preselected_before_first_backup_recording",
        original_cohort_receipt_sha256=original.sha256_file(original.RECEIPT),
        preselected_provisional_school_days=list(BACKUP_DATES),
        local_clock_windows_per_day=list(original.WINDOWS),
        clock_minute_cell_count=len(slots),
        minute_cell_generation=previous["minute_cell_generation"],
        minute_cell_sha256=original._slot_digest(slots),
        all_clock_opportunities_in_scope=True,
        school_attendance_and_holiday_status="unverified; independently confirm per day",
        selection_integrity=dict(previous["selection_integrity"]),
        recorder_policy=policy,
        sources=previous["sources"],
        collection_contract=contract,
        decision=(
            "Keep all five future provisional weekdays in scope even if the Jetson "
            "is offline, footage is missing, or school attendance is unconfirmed. "
            "Do not call any unreviewed or missing period a hard negative. "
            "Freeze physical truth before scoring P065 or a challenger. "
            "Keep original and backup cohorts distinct until coverage, source FPS, "
            "and independent review are verified."),
        production_action="none_keep_P065",
        real_precision_recall_claim_allowed=False,
    )


def freeze() -> dict:
    if RECEIPT.exists():
        raise FileExistsError("backup cohort already frozen")
    payload = build()
    RECEIPT.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n",
                       encoding="utf-8", newline="\n")
    return payload


def verify() -> dict:
    payload = json.loads(RECEIPT.read_bytes())
    current = build()
    expected_original = payload["original_cohort_receipt_sha256"]
    if current["original_cohort_receipt_sha256"] != expected_original:
        if original.matches_frozen_text_sha256(original.RECEIPT, expected_original):
            current["original_cohort_receipt_sha256"] = expected_original
    if payload != current:
        raise ValueError("frozen backup cohort no longer matches calendar or source")
    return dict(status="predata_backup_selection_integrity_pass",
                days=payload["preselected_provisional_school_days"],
                cells=payload["clock_minute_cell_count"],
                cells_sha256=payload["minute_cell_sha256"],
                footage_coverage_verified=False,
                physical_truth_reviewed=False,
                production_action="none_keep_P065")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else verify(), indent=2,
                     sort_keys=True))
