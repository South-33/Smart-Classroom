"""Deterministic stress checks for frozen-anchor gallery scoring.

This module uses synthetic unit vectors only. It measures a mechanical scoring
effect: when identity score is the maximum similarity over that identity's
anchors, identities with more anchors receive more chances for a lucky high
impostor score. The experiment does not estimate real AdaFace accuracy.
"""

from __future__ import annotations

import argparse
import json
from typing import Iterable

import numpy as np


def _unit_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 0.0):
        raise ValueError("synthetic vectors must have positive norm")
    return values / norms


def anchor_count_bias(
    *,
    dimension: int = 512,
    trials: int = 20_000,
    small_anchor_count: int = 1,
    large_anchor_count: int = 5,
    seed: int = 20261014,
) -> dict[str, float | int]:
    """Compare two unrelated profiles with unequal frozen anchor counts."""
    if dimension < 2 or trials < 1:
        raise ValueError("dimension must be >=2 and trials must be positive")
    if small_anchor_count < 1 or large_anchor_count < 1:
        raise ValueError("anchor counts must be positive")
    rng = np.random.default_rng(seed)
    probes = _unit_rows(rng.normal(size=(trials, dimension)))
    small = _unit_rows(
        rng.normal(size=(trials * small_anchor_count, dimension))
    ).reshape(trials, small_anchor_count, dimension)
    large = _unit_rows(
        rng.normal(size=(trials * large_anchor_count, dimension))
    ).reshape(trials, large_anchor_count, dimension)
    small_scores = np.einsum("td,tad->ta", probes, small).max(axis=1)
    large_scores = np.einsum("td,tad->ta", probes, large).max(axis=1)
    ties = np.isclose(small_scores, large_scores, rtol=0.0, atol=1e-8)
    large_wins = large_scores > small_scores
    return {
        "dimension": dimension,
        "trials": trials,
        "small_anchor_count": small_anchor_count,
        "large_anchor_count": large_anchor_count,
        "large_profile_win_rate": round(float(large_wins.mean()), 4),
        "tie_rate": round(float(ties.mean()), 6),
        "small_score_p99": round(float(np.quantile(small_scores, 0.99)), 4),
        "large_score_p99": round(float(np.quantile(large_scores, 0.99)), 4),
    }


def impostor_score_envelope(
    anchor_counts: Iterable[int] = (1, 3, 5, 8),
    *,
    dimension: int = 512,
    profiles: int = 100,
    probes: int = 4_000,
    seed: int = 20261014,
) -> list[dict[str, float | int]]:
    """Measure gallery-wide unrelated max-score growth as anchors increase."""
    counts = tuple(int(value) for value in anchor_counts)
    if not counts or any(value < 1 for value in counts):
        raise ValueError("anchor counts must be positive")
    if dimension < 2 or profiles < 1 or probes < 1:
        raise ValueError("dimension must be >=2; profiles/probes must be positive")
    maximum = max(counts)
    rng = np.random.default_rng(seed)
    gallery = _unit_rows(
        rng.normal(size=(profiles * maximum, dimension))
    ).reshape(profiles, maximum, dimension)
    probe_vectors = _unit_rows(rng.normal(size=(probes, dimension)))
    result: list[dict[str, float | int]] = []
    for count in counts:
        global_scores: list[np.ndarray] = []
        anchors = gallery[:, :count, :]
        for start in range(0, probes, 256):
            batch = probe_vectors[start : start + 256]
            similarities = np.einsum("bd,pad->bpa", batch, anchors)
            per_profile = similarities.max(axis=2)
            global_scores.append(per_profile.max(axis=1))
        scores = np.concatenate(global_scores)
        result.append({
            "anchors_per_profile": count,
            "profiles": profiles,
            "probes": probes,
            "p95": round(float(np.quantile(scores, 0.95)), 4),
            "p99": round(float(np.quantile(scores, 0.99)), 4),
            "p999": round(float(np.quantile(scores, 0.999)), 4),
            "max": round(float(scores.max()), 4),
        })
    return result


def stress_report() -> dict[str, object]:
    balanced = anchor_count_bias(small_anchor_count=5, large_anchor_count=5)
    unequal = anchor_count_bias(small_anchor_count=1, large_anchor_count=5)
    return {
        "unequal_profile_competition": unequal,
        "balanced_profile_competition": balanced,
        "gallery_wide_impostor_envelope": impostor_score_envelope(),
        "interpretation": (
            "Synthetic geometry only: max-over-anchor scoring mechanically favors profiles with more anchors. "
            "Keep the trusted anchor budget small and bounded per profile, and compare policies with equalized anchor counts. "
            "Do not use these synthetic values as AdaFace production thresholds."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(stress_report(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
