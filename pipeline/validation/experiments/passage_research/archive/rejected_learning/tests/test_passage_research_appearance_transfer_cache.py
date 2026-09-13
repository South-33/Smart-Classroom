from __future__ import annotations

from pathlib import Path

from pipeline.validation.experiments.passage_research.archive.rejected_learning.appearance_transfer_cache import (
    select_market_identities,
)
from pipeline.validation.experiments.passage_research.archive.rejected_learning.sequence_reid_cache import (
    select_two_camera_sequence_identities,
)


def _touch_market(root: Path, person_id: int, camera_id: int, count: int) -> None:
    for index in range(count):
        (root / f"{person_id:04d}_c{camera_id}s1_{index:06d}_00.jpg").touch()


def test_market_transfer_selection_skips_prefix_and_requires_two_rich_cameras(
    tmp_path: Path,
) -> None:
    _touch_market(tmp_path, 1, 1, 5)
    _touch_market(tmp_path, 1, 2, 5)
    _touch_market(tmp_path, 2, 1, 5)
    _touch_market(tmp_path, 2, 2, 4)  # not eligible
    _touch_market(tmp_path, 3, 2, 6)
    _touch_market(tmp_path, 3, 4, 5)
    _touch_market(tmp_path, 3, 5, 5)
    _touch_market(tmp_path, 4, 1, 5)
    _touch_market(tmp_path, 4, 3, 5)

    selected = select_market_identities(
        tmp_path,
        skip_positive_identities=1,
        count=2,
        frames_per_camera=5,
    )

    assert [item["person_id"] for item in selected] == [3, 4]
    assert selected[0]["camera_ids"] == [2, 4]
    assert all(len(images) == 5 for item in selected for images in item["images"])


def test_sequence_transfer_selection_is_two_camera_and_evenly_spaced(tmp_path: Path) -> None:
    for camera in ("cam1", "cam2"):
        for person in (1, 2, 3):
            sequence = tmp_path / camera / f"person{person:03d}"
            sequence.mkdir(parents=True)
            frame_count = 7 if person != 2 or camera == "cam1" else 2
            for index in range(frame_count):
                (sequence / f"frame_{index:03d}.png").touch()

    selected = select_two_camera_sequence_identities(
        {
            "dataset_root": str(tmp_path),
            "camera_dirs": ["cam1", "cam2"],
            "selection_rule": {
                "identity_regex": r"^person(?P<id>\d+)$",
                "image_glob": "*.png",
                "frames_per_camera": 3,
                "identity_count": 2,
                "frame_sampling": "evenly_spaced_filename_order",
                "exclude_person_ids": [],
            },
        }
    )

    assert [item["person_id"] for item in selected] == [1, 3]
    assert selected[0]["camera_dirs"] == ["cam1", "cam2"]
    assert [Path(value).as_posix() for value in selected[0]["images"][0]] == [
        "cam1/person001/frame_000.png",
        "cam1/person001/frame_003.png",
        "cam1/person001/frame_006.png",
    ]


def test_sequence_transfer_selection_never_fills_past_frozen_identity_range(
    tmp_path: Path,
) -> None:
    for camera in ("cam1", "cam2"):
        for person in (1, 2, 3):
            sequence = tmp_path / camera / f"person{person:03d}"
            sequence.mkdir(parents=True)
            frame_count = 5 if person != 2 or camera == "cam1" else 2
            for index in range(frame_count):
                (sequence / f"frame_{index:03d}.png").touch()

    plan = {
        "dataset_root": str(tmp_path),
        "camera_dirs": ["cam1", "cam2"],
        "selection_rule": {
            "identity_regex": r"^person(?P<id>\d+)$",
            "image_glob": "*.png",
            "frames_per_camera": 3,
            "identity_count": 2,
            "minimum_person_id": 1,
            "maximum_person_id": 2,
            "frame_sampling": "evenly_spaced_filename_order",
            "exclude_person_ids": [],
        },
    }

    import pytest

    with pytest.raises(RuntimeError, match="requires 2 identities, found 1"):
        select_two_camera_sequence_identities(plan)
