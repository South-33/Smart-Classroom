from __future__ import annotations

from smartcampus.config import CameraConfig, CameraProfile
from tools.calibrate_live_face_exposure import (
    CameraTarget,
    ExposureCandidate,
    choose_recommended_summary,
    generate_exposure_candidates,
    generate_gain_sweep,
    summarize_exposure_rows,
)


def _row(
    *,
    quality: float,
    luma: float,
    highlight: float,
    white_clip: float,
    target_accepted: bool,
    blur: float = 80.0,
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
        "laplacian_var": blur,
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


def _target(name: str, profile_id: str, bounds: tuple[int, int]) -> CameraTarget:
    profile = CameraProfile()
    profile.adaptive_exposure.control_name = "gain"
    profile.adaptive_exposure.initial_exposure = bounds[0]
    camera = CameraConfig(profile_id=profile_id, profiles={profile_id: profile})
    return CameraTarget(0, name, camera, profile_id, profile, bounds, 313)


def test_elp_sweep_matches_shorter_shutters_with_more_gain() -> None:
    candidates = generate_exposure_candidates(
        _target("16MP USB Camera", "jetson_16mp_usb_720p25_mjpg", (0, 100))
    )

    assert ExposureCandidate(313, 12) in candidates
    assert ExposureCandidate(250, 25) in candidates
    assert ExposureCandidate(200, 38) in candidates
    assert ExposureCandidate(160, 50) in candidates
    assert all(0 <= candidate.gain <= 100 for candidate in candidates)


def test_arducam_sweep_uses_minimum_gain_and_short_shutters() -> None:
    candidates = generate_exposure_candidates(
        _target("Arducam B0497", "jetson_arducam_b0497_1080p60_yuyv", (100, 20_000))
    )

    assert [candidate.shutter for candidate in candidates] == [
        5,
        10,
        18,
        25,
        40,
        60,
        80,
        100,
    ]
    assert {candidate.gain for candidate in candidates} == {100}


def test_summary_keeps_pad_diagnostic_separate_from_face_objective() -> None:
    rows = [
        _row(quality=0.78, luma=120.0, highlight=220.0, white_clip=0.0, target_accepted=True),
        _row(quality=0.74, luma=125.0, highlight=225.0, white_clip=0.0, target_accepted=True),
    ]
    summary = summarize_exposure_rows(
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
    moderate = summarize_exposure_rows(
        50,
        50,
        [
            _row(quality=0.78, luma=120.0, highlight=225.0, white_clip=0.0, target_accepted=True),
            _row(quality=0.76, luma=122.0, highlight=228.0, white_clip=0.0, target_accepted=True),
        ],
        target_label="South",
        pad_threshold=None,
    )
    high = summarize_exposure_rows(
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


def test_recommendation_selects_shorter_shutter_when_motion_score_improves() -> None:
    slower_rows = [
        _row(quality=0.78, luma=150.0, highlight=225.0, white_clip=0.0, target_accepted=True),
        _row(quality=0.76, luma=152.0, highlight=228.0, white_clip=0.0, target_accepted=True),
    ]
    faster_rows = [
        _row(
            quality=0.78,
            luma=150.0,
            highlight=225.0,
            white_clip=0.0,
            target_accepted=True,
            blur=120.0,
        ),
        _row(
            quality=0.76,
            luma=152.0,
            highlight=228.0,
            white_clip=0.0,
            target_accepted=True,
            blur=120.0,
        ),
    ]
    slower = summarize_exposure_rows(
        12,
        12,
        slower_rows,
        requested_shutter=313,
        readback_shutter=313,
        target_label="South",
        pad_threshold=None,
    )
    faster = summarize_exposure_rows(
        25,
        25,
        faster_rows,
        requested_shutter=250,
        readback_shutter=250,
        target_label="South",
        pad_threshold=None,
    )

    assert choose_recommended_summary([slower, faster]) is faster
