import pytest

from pipeline.passage.training import source_binding as binding


def test_cache_reuse_requires_exact_recipe_files_and_sources(tmp_path, monkeypatch):
    sources = {"generator.py": "original"}
    monkeypatch.setattr(binding, "source_bindings", lambda **kwargs: dict(sources))
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"weights")
    parameters = dict(seed=3, pair_min_gap_ms=-500.)
    inputs = dict(model=checkpoint)
    original = binding.synthetic_cache_binding(parameters, inputs)
    cached = dict(binding=original, records=["prepared"])
    binding.require_cache_binding(cached, binding.synthetic_cache_binding(parameters, inputs))
    for changed in (
        binding.synthetic_cache_binding({**parameters, "pair_min_gap_ms": -950.}, inputs),
        binding.synthetic_cache_binding(parameters, {}),
    ):
        with pytest.raises(ValueError, match="new cache"):
            binding.require_cache_binding(cached, changed)
    checkpoint.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="new cache"):
        binding.require_cache_binding(cached, binding.synthetic_cache_binding(parameters, inputs))
    sources["generator.py"] = "changed"
    with pytest.raises(ValueError, match="new cache"):
        binding.require_cache_binding(cached, binding.synthetic_cache_binding(parameters, inputs))


@pytest.mark.parametrize("legacy", [[], {"records": []}])
def test_unbound_cache_is_rejected_without_modifying_it(legacy):
    with pytest.raises(ValueError, match="unbound"):
        binding.require_cache_binding(legacy, {"parameters": {}})
    assert legacy == ([] if isinstance(legacy, list) else {"records": []})
