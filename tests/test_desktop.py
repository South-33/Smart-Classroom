from __future__ import annotations

from smartcampus.desktop import format_enrollment_session_summary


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
