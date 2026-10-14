from __future__ import annotations

from pipeline.production.recognition.experiment.gallery_growth_stress import (
    anchor_count_bias,
    impostor_score_envelope,
    minority_contamination_visibility,
)


def test_more_anchors_create_a_mechanical_unrelated_score_advantage() -> None:
    report = anchor_count_bias(
        dimension=128,
        trials=8_000,
        small_anchor_count=1,
        large_anchor_count=5,
        seed=7,
    )
    assert report["large_profile_win_rate"] > 0.75
    assert report["large_score_p99"] > report["small_score_p99"]


def test_equal_anchor_budgets_are_symmetric() -> None:
    report = anchor_count_bias(
        dimension=128,
        trials=8_000,
        small_anchor_count=5,
        large_anchor_count=5,
        seed=11,
    )
    assert 0.47 <= report["large_profile_win_rate"] <= 0.53


def test_gallery_wide_impostor_envelope_rises_with_anchor_count() -> None:
    rows = impostor_score_envelope(
        (1, 3, 5),
        dimension=128,
        profiles=40,
        probes=1_500,
        seed=13,
    )
    assert [row["anchors_per_profile"] for row in rows] == [1, 3, 5]
    assert rows[0]["p99"] < rows[1]["p99"] < rows[2]["p99"]


def test_per_sample_lower_tail_exposes_small_minority_cluster() -> None:
    rows = minority_contamination_visibility()
    seven_plus_one = rows[0]
    # A global median looks pristine because majority-majority pairs dominate.
    assert seven_plus_one["pairwise_median"] > 0.99
    # The minority sample itself is inconsistent with the encounter, which is
    # visible when every retained sample must explain itself against the rest.
    assert seven_plus_one["minimum_sample_median_to_rest"] < 0.1

    five_plus_three = rows[2]
    assert five_plus_three["pairwise_median"] < 0.2
    assert five_plus_three["minimum_sample_median_to_rest"] < 0.1
