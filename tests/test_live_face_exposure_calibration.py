from __future__ import annotations

from tools.calibrate_live_face_exposure import (
    choose_recommended_summary,
    generate_gain_sweep,
    summarize_gain_rows,
)


def _row(
    *,
    quality: float,
    luma: float,
    highlight: float,
    white_clip: float,
    target_accepted: bool,
) -> dict:
    return {
        "person_detected": True,
        "face_detected": True,
        "usable_for_face_id": quality >= 0.6,
        "quality_score": quality,
        "metered_luma": luma,
        "highlight_luma": highlight,
        "white_clip_ratio": white_clip,
        "black_clip_ratio": 0.01,
        "laplacian_var": 80.0,
        "target_score": 0.71 if target_accepted else 0.55,
        "match_margin": 0.12 if target_accepted else 0.03,
        "target_accepted": target_accepted,
        "pad_live_score": 0.7,
    }


def test_linear_gain_sweep_includes_bounds_and_profile_initial_value() -> None:
    sweep = generate_gain_sweep((0, 100), 25, count=5)

    assert sweep == [0, 25, 50, 75, 100]


def test_log_gain_sweep_is_compact_and_includes_initial_value() -> None:
    sweep = generate_gain_sweep((100, 16000), 800, count=7)

    assert sweep[0] == 100
    assert sweep[-1] == 16000
    assert 800 in sweep
    assert sweep == sorted(set(sweep))
    assert len(sweep) <= 8


def test_summary_keeps_pad_diagnostic_separate_from_face_objective() -> None:
    rows = [
        _row(quality=0.78, luma=120.0, highlight=220.0, white_clip=0.0, target_accepted=True),
        _row(quality=0.74, luma=125.0, highlight=225.0, white_clip=0.0, target_accepted=True),
    ]
    summary = summarize_gain_rows(
        50,
        50,
        rows,
        target_label="South",
        pad_threshold=0.8,
    )

    assert summary["target_accept_rate"] == 1.0
    assert summary["pad_live_rate"] == 0.0
    assert summary["objective_score"] > 0.8


def test_recommendation_avoids_clipped_high_gain_and_prefers_lower_near_tie() -> None:
    moderate = summarize_gain_rows(
        50,
        50,
        [
            _row(quality=0.78, luma=120.0, highlight=225.0, white_clip=0.0, target_accepted=True),
            _row(quality=0.76, luma=122.0, highlight=228.0, white_clip=0.0, target_accepted=True),
        ],
        target_label="South",
        pad_threshold=None,
    )
    high = summarize_gain_rows(
        100,
        100,
        [
            _row(quality=0.79, luma=190.0, highlight=255.0, white_clip=0.24, target_accepted=True),
            _row(quality=0.77, luma=195.0, highlight=255.0, white_clip=0.30, target_accepted=True),
        ],
        target_label="South",
        pad_threshold=None,
    )

    recommendation = choose_recommended_summary([moderate, high])

    assert recommendation is moderate
    assert recommendation["readback_gain"] == 50
