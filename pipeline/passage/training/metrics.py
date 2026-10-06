"""Read-only probability diagnostics shared by synthetic and real evaluation."""

from __future__ import annotations

import math
from typing import Sequence


def probability_metrics(probabilities: Sequence[float], labels: Sequence[int], *, bins: int = 10) -> dict:
    """Brier score and equal-width crossing-probability reliability, without fitting."""
    if bins < 1 or len(probabilities) != len(labels):
        raise ValueError("positive bins and aligned probabilities/labels required")
    buckets = [[] for _ in range(bins)]
    for probability, label in zip(probabilities, labels, strict=True):
        if not math.isfinite(probability) or not 0 <= probability <= 1 or label not in (0, 1):
            raise ValueError("finite probabilities in [0, 1] and binary labels required")
        buckets[min(bins - 1, int(probability * bins))].append((probability, label))
    total = len(labels)
    reliability = []
    ece = 0.0
    for index, bucket in enumerate(buckets):
        mean = sum(p for p, _ in bucket) / len(bucket) if bucket else None
        rate = sum(y for _, y in bucket) / len(bucket) if bucket else None
        if bucket:
            ece += len(bucket) / total * abs(mean - rate)
        reliability.append({"lower": index / bins, "upper": (index + 1) / bins,
                            "count": len(bucket), "mean_probability": mean, "crossing_rate": rate})
    return {
        "samples": total,
        "brier": sum((p - y) ** 2 for p, y in zip(probabilities, labels, strict=True)) / total if total else None,
        "ece": ece if total else None,
        "reliability": reliability,
        "meaning": "labeled-window probability reliability; not event recall or a guarantee on unseen behavior",
    }
