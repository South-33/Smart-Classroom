from dataclasses import replace
import json
from pathlib import Path

import pytest

from pipeline.passage.experiment.transfer_feasibility.production_cohort import (
    ProductionCohort, Scene, validate_partition, unique_index, bound_json,
)
from pipeline.passage.training.source_binding import sha256_file


def partition():
    return tuple(Scene((f"family-{f}-{g}", str(a)), f, f"layout-{f}-{g}", Path("tape"), "hash",
                       (("entry", 1000.),) * (2 if a in (0, 2) else 1) if g < 8 else ())
                 for f in range(4) for g in range(10) for a in range(3 if g < 8 else 1))


def test_partition_rejects_family_and_layout_leakage():
    scenes = partition()
    validate_partition(scenes)
    for changed in (replace(scenes[-1], key=scenes[0].key),
                    replace(scenes[-1], layout_sha256=scenes[0].layout_sha256)):
        with pytest.raises(ValueError, match="crosses"):
            validate_partition(scenes[:-1] + (changed,))


def test_manifest_exposes_only_anonymous_features_and_targets(tmp_path):
    rows = [dict(key=list(s.key), fold=s.fold, layout_sha256=s.layout_sha256,
                 tape_path=str(s.tape_path), tape_sha256=s.tape_sha256,
                 targets=[dict(direction=d, timestamp_ms=t) for d,t in s.targets],
                 audit_binding={"actor_id": "privileged"}) for s in partition()]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(dict(schema_version=1, scope="consumed_synthetic_training", rows=rows)))
    digest = sha256_file(path)
    cohort = ProductionCohort(path, digest)
    train, held = cohort.held_fold(0)
    assert len(train) == 78 and len(held) == 26
    assert not set(s.key[0] for s in train) & set(s.key[0] for s in held)
    assert not hasattr(held[0], "audit_binding") and not hasattr(held[0], "events")
    assert held[0].targets == (("entry", 1000.), ("entry", 1000.))
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="bound file"):
        bound_json(path, digest)
    with pytest.raises(ValueError, match="duplicate"):
        unique_index([rows[0], rows[0]], lambda r: tuple(r["key"]))
