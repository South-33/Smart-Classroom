from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from pipeline.validation.experiments.passage_research.archive.rejected_learning.fresh_market_cache import (
    boundary_selection,
    census,
)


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
    assert report["exclusion_provenance_identity_count"] == 1
    assert report["excluded_present_identity_count"] == 1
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


def test_census_can_exclude_person_ids_from_frozen_census_field(tmp_path: Path) -> None:
    for person_id in (1, 2, 3):
        _touch_market(tmp_path, person_id, 1, 2)
        _touch_market(tmp_path, person_id, 2, 2)
    prior = tmp_path / "prior_census.json"
    prior.write_text(json.dumps({"eligible_person_ids": [1, 3]}) + "\n", encoding="utf-8")
    prior_sha = hashlib.sha256(prior.read_bytes()).hexdigest()

    report = census(
        {
            "dataset_root": str(tmp_path),
            "exclude_manifests": [
                {
                    "path": str(prior),
                    "sha256": prior_sha,
                    "person_ids_field": "eligible_person_ids",
                }
            ],
            "selection_rule": {"require_frames_per_camera": 2},
        }
    )

    assert report["excluded_identity_count"] == 2
    assert report["unused_person_ids"] == [2]
    assert report["exclusion_provenance_identity_count"] == 2
    assert report["excluded_present_identity_count"] == 2
    assert report["eligible_person_ids"] == [2]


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


def test_boundary_selection_replays_frozen_identity_split_and_image_choice(
    tmp_path: Path,
) -> None:
    for person_id in (2, 3, 4, 5):
        _touch_market(tmp_path, person_id, 1, 3)
        _touch_market(tmp_path, person_id, 2, 3)
    plan_path = tmp_path / "plan.json"
    plan = {
        "dataset_root": str(tmp_path),
        "exclude_manifests": [],
        "selection_rule": {"require_frames_per_camera": 2},
        "boundary_rule": {
            "minimum_eligible_identities_to_continue": 4,
            "train_fraction_numerator": 3,
            "train_fraction_denominator": 4,
            "minimum_holdout_identities": 1,
            "if_capacity_fails": "blocked",
        },
    }
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    frozen = census(plan)
    frozen = {
        "schema_version": 1,
        "selection_plan": str(plan_path),
        "selection_plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        **frozen,
    }
    census_path = tmp_path / "census.json"
    census_path.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")

    _, train, _ = boundary_selection(
        plan_path=plan_path,
        census_path=census_path,
        split="train",
    )
    _, holdout, _ = boundary_selection(
        plan_path=plan_path,
        census_path=census_path,
        split="holdout",
    )

    assert [item["person_id"] for item in train] == [2, 3, 4]
    assert [item["person_id"] for item in holdout] == [5]
    assert train[0]["camera_ids"] == [1, 2]
    assert train[0]["images"] == [
        ["0002_c1s1_000000_00.jpg", "0002_c1s1_000001_00.jpg"],
        ["0002_c2s1_000000_00.jpg", "0002_c2s1_000001_00.jpg"],
    ]


def test_boundary_selection_rejects_census_from_another_plan(tmp_path: Path) -> None:
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "dataset_root": str(tmp_path),
                "exclude_manifests": [],
                "selection_rule": {"require_frames_per_camera": 2},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    census_path = tmp_path / "census.json"
    census_path.write_text(
        json.dumps({"selection_plan_sha256": "0" * 64, "boundary": {"capacity_passed": True}})
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="does not match selection plan hash"):
        boundary_selection(
            plan_path=plan_path,
            census_path=census_path,
            split="train",
        )
