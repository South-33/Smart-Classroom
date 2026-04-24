from __future__ import annotations

from smartcampus.desktop import format_enrollment_session_summary, format_metric_value, format_work_split_parts


def test_format_enrollment_session_summary_includes_instruction_and_rejection() -> None:
    summary = format_enrollment_session_summary(
        {
            "status": "collecting",
            "accepted_count": 0,
            "target_count": 8,
            "instruction": "Look forward",
            "latest_rejection_reason": "No usable face embedding yet",
        },
        "fallback",
    )

    assert summary == "collecting | 0/8 | Look forward | No usable face embedding yet"


def test_format_enrollment_session_summary_uses_fallback_when_session_missing() -> None:
    assert format_enrollment_session_summary(None, "Waiting for face evidence") == "Waiting for face evidence"


def test_format_metric_value_formats_numbers_and_missing_values() -> None:
    assert format_metric_value(16.222) == "16.22"
    assert format_metric_value(38.84, decimals=1, suffix=" ms") == "38.8 ms"
    assert format_metric_value(None) == "--"


def test_format_work_split_parts_use_fixed_short_segments() -> None:
    assert format_work_split_parts(33.8, None, 2.6) == ("det 33.8", "face --", "draw 2.6")
