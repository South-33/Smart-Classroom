from __future__ import annotations

import numpy as np

from pipeline.cameras.adaptive_exposure import (
    _face_clipping_requires_darken,
    _intersection_ratio,
    _linear_quantile,
    _weighted_array_quantiles,
)


def test_linear_quantile_properties() -> None:
    rng = np.random.default_rng(101)
    for _ in range(200):
        arr = rng.uniform(0.0, 255.0, size=int(rng.integers(1, 20))).astype(np.float32)
        q1, q2 = sorted(rng.uniform(0.0, 1.0, size=2).tolist())
        v1 = _linear_quantile(arr.tolist(), q1)
        v2 = _linear_quantile(arr.tolist(), q2)
        assert v1 <= v2 + 1e-6
        assert float(arr.min()) - 1e-6 <= v1 <= float(arr.max()) + 1e-6
        assert abs(v1 - float(np.quantile(arr, q1))) <= 1e-5
        perm = rng.permutation(arr)
        assert _linear_quantile(perm.tolist(), q1) == v1


def test_weighted_array_quantiles_monotonic_and_scale_invariant() -> None:
    rng = np.random.default_rng(202)
    qs = (0.05, 0.25, 0.5, 0.75, 0.95)
    for _ in range(200):
        n = int(rng.integers(2, 50))
        vals = rng.uniform(0.0, 255.0, size=n).astype(np.float32)
        weights = rng.uniform(0.01, 10.0, size=n).astype(np.float64)
        res = _weighted_array_quantiles(vals, weights, qs)
        assert list(res) == sorted(res)
        assert float(vals.min()) <= res[0] <= res[-1] <= float(vals.max())
        scaled = _weighted_array_quantiles(vals, weights * 17.5, qs)
        assert scaled == res


def test_face_clipping_never_darkens_dark_face() -> None:
    rng = np.random.default_rng(303)
    for _ in range(200):
        target = float(rng.uniform(80.0, 160.0))
        deadband = float(rng.uniform(5.0, 25.0))
        dark_luma = float(rng.uniform(0.0, target + deadband - 1e-3))
        clip_frac = float(rng.uniform(0.0, 1.0))
        clip_th = float(rng.uniform(0.0, 1.0))
        assert not _face_clipping_requires_darken(dark_luma, target, clip_frac, clip_th, deadband)


def test_intersection_ratio_bounds_and_containment() -> None:
    rng = np.random.default_rng(404)
    for _ in range(200):
        x1, y1 = int(rng.integers(0, 200)), int(rng.integers(0, 200))
        x2, y2 = x1 + int(rng.integers(1, 200)), y1 + int(rng.integers(1, 200))
        ox1, oy1 = int(rng.integers(0, 200)), int(rng.integers(0, 200))
        ox2, oy2 = ox1 + int(rng.integers(1, 200)), oy1 + int(rng.integers(1, 200))
        ratio = _intersection_ratio((x1, y1, x2, y2), (ox1, oy1, ox2, oy2))
        assert 0.0 <= ratio <= 1.0
        assert _intersection_ratio((x1, y1, x2, y2), (x1, y1, x2, y2)) == 1.0
        assert _intersection_ratio((x1, y1, x2, y2), (x2 + 10, y2 + 10, x2 + 50, y2 + 50)) == 0.0
