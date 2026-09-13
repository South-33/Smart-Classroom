from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from pipeline.validation.experiments.passage_research.fresh_market_cache import census


def _touch_market(root: Path, person_id: int, camera_id: int, count: int) -> None:
    for index in range(count):
        (root / f"{person_id:04d}_c{camera_id}s1_{index:06d}_00.jpg").touch()


def _write_manifest(path: Path, person_ids: list[int]) -> str:
    path.write_text(
        json.dumps({"identities": [{"person_id": value} for value in person_ids]}) + "\n",
        encoding="utf-8",
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_census_excludes_hash_bound_prior_identities_and_reports_frame_richness(
    tmp_path: Path,
) -> None:
    _touch_market(tmp_path, 1, 1, 4)
    _touch_market(tmp_path, 1, 2, 4)
    _touch_market(tmp_path, 2, 1, 4)
    _touch_market(tmp_path, 2, 2, 4)
    _touch_market(tmp_path, 3, 1, 3)
    _touch_market(tmp_path, 3, 2, 3)
    _touch_market(tmp_path, 4, 1, 2)
    _touch_market(tmp_path, 4, 2, 1)

    manifest = tmp_path / "prior.json"
    manifest_sha = _write_manifest(manifest, [1])
    plan = {
        "dataset_root": str(tmp_path),
        "exclude_manifests": [{"path": str(manifest), "sha256": manifest_sha}],
        "selection_rule": {"require_frames_per_camera": 2},
        "census_frames_per_camera": [2, 3, 4],
        "boundary_rule": {
            "minimum_eligible_identities_to_continue": 2,
            "train_fraction_numerator": 1,
            "train_fraction_denominator": 2,
            "minimum_holdout_identities": 1,
            "if_capacity_fails": "blocked",
        },
    }

    report = census(plan)

    assert report["positive_identity_count"] == 4
    assert report["excluded_identity_count"] == 1
    assert report["unused_identity_count"] == 3
    assert report["unused_person_ids"] == [2, 3, 4]
    assert report["eligible_identity_count"] == 2
    assert report["eligible_person_ids"] == [2, 3]
    assert report["eligibility_by_frames_per_camera"]["1"]["identity_count"] == 3
    assert report["eligibility_by_frames_per_camera"]["3"]["person_ids"] == [2, 3]
    assert report["eligibility_by_frames_per_camera"]["4"]["person_ids"] == [2]
    assert report["boundary"]["capacity_passed"] is True
    assert report["boundary"]["train_person_ids"] == [2]
    assert report["boundary"]["holdout_person_ids"] == [3]


def test_census_boundary_fails_closed_when_sequence_capacity_is_too_small(
    tmp_path: Path,
) -> None:
    _touch_market(tmp_path, 1, 1, 2)
    _touch_market(tmp_path, 1, 2, 2)
    report = census(
        {
            "dataset_root": str(tmp_path),
            "exclude_manifests": [],
            "selection_rule": {"require_frames_per_camera": 2},
            "boundary_rule": {
                "minimum_eligible_identities_to_continue": 2,
                "train_fraction_numerator": 1,
                "train_fraction_denominator": 2,
                "minimum_holdout_identities": 1,
                "if_capacity_fails": "get fresh identities",
            },
        }
    )

    assert report["eligible_identity_count"] == 1
    assert report["boundary"]["capacity_passed"] is False
    assert report["boundary"]["train_person_ids"] == []
    assert report["boundary"]["holdout_person_ids"] == []
    assert report["boundary"]["blocked_reason"] == "get fresh identities"


def test_census_rejects_changed_exclusion_manifest(tmp_path: Path) -> None:
    _touch_market(tmp_path, 1, 1, 2)
    _touch_market(tmp_path, 1, 2, 2)
    manifest = tmp_path / "prior.json"
    manifest_sha = _write_manifest(manifest, [1])
    manifest.write_text(json.dumps({"identities": []}) + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="exclusion manifest hash changed"):
        census(
            {
                "dataset_root": str(tmp_path),
                "exclude_manifests": [{"path": str(manifest), "sha256": manifest_sha}],
                "selection_rule": {"require_frames_per_camera": 2},
            }
        )


def test_census_rejects_changed_source_archive(tmp_path: Path) -> None:
    archive = tmp_path / "source.zip"
    archive.write_bytes(b"original")
    archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.write_bytes(b"changed")

    with pytest.raises(RuntimeError, match="source archive hash changed"):
        census(
            {
                "dataset_root": str(tmp_path),
                "source_archive": {"path": str(archive), "sha256": archive_sha},
                "exclude_manifests": [],
                "selection_rule": {"require_frames_per_camera": 2},
            }
        )
