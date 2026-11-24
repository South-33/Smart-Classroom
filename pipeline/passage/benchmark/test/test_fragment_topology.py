from itertools import combinations
import json

import pytest

from pipeline.passage.benchmark.fragment_topology import audit_cache, audit_group, source_index
from pipeline.passage.training.source_binding import sha256_file


def test_chain_bound_matches_exhaustive_nonoverlapping_subsets():
    spans = [(0, 5, 4), (3, 6, 4), (7, 9, 3), (15, 20, 5), (22, 24, 2)]
    horizons = (1, 2, 3, 6)
    report = audit_group(spans, horizons)
    for gap in (*horizons, None):
        weights = []
        for size in range(1, len(spans) + 1):
            for subset in combinations(sorted(spans), size):
                if all(0 < right[0] - left[1] and (gap is None or right[0] - left[1] <= gap)
                       for left, right in zip(subset, subset[1:])):
                    weights.append(sum(s[2] for s in subset))
        assert report["chain_best"][str(gap) if gap is not None else "any"] == max(weights)
    assert report["rows"] == 18
    assert report["single_best"] == 5
    assert report["pair_gaps"]["overlap"] == 1


def test_equal_frame_endpoints_cannot_be_chained():
    report = audit_group([(0, 2, 3), (2, 4, 3)], (1, 3))
    assert report["chain_best"] == {"1": 3, "3": 3, "any": 3}
    assert report["pair_gaps"] == {"overlap": 1}


@pytest.mark.parametrize("spans,horizons", [([], (1,)), ([(1, 0, 1)], (1,)),
                                           ([(0, 0, 2)], (1,)), ([(0, 1, 1)], (0,)),
                                           ([(0, 1, 1)], (1, 1))])
def test_invalid_spans_or_horizons(spans, horizons):
    with pytest.raises(ValueError):
        audit_group(spans, horizons)


def test_source_index_uses_actual_frame_number_not_row_position():
    times = [(100., 5), (200., 8)]
    assert source_index(times, 200.01) == 8
    with pytest.raises(ValueError):
        source_index(times, 150.)


def test_cache_binding_rejects_changed_bytes(tmp_path):
    import torch

    cache = tmp_path / "cache"
    cache.mkdir()
    file = cache / "scene-0000.pt"
    torch.save({"scene": "example", "tracks": [
        {"role": "inside", "actor_id": "audit:one:1.0", "timestamps_ms": torch.tensor([0., 100.])},
        {"role": "inside", "actor_id": "audit:one:1.0", "timestamps_ms": torch.tensor([300.])},
        {"role": "inside", "actor_id": "audit:two:0.5", "timestamps_ms": torch.tensor([200.])},
    ]}, file)
    render = tmp_path / "renders"
    manifest = render / "example" / "render-manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"images": [
        {"role": "inside", "source_frame": i, "timestamp_ms": i * 100.}
        for i in range(4)
    ]}), encoding="utf-8")
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"rows": [{"scene": "example", "source_sha256": sha256_file(file)}]}), encoding="utf-8")
    result = audit_cache(cache, render, receipt, (1, 2))
    assert result["summary"]["chain_best"] == {"1": 2, "2": 3, "any": 3}
    assert result["summary"]["unknown_rows"] == 1
    assert result["scenes"][0]["manifest_sha256"] == sha256_file(manifest)
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="unbound cache"):
        audit_cache(cache, render, receipt, (1, 2))
