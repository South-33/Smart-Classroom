from __future__ import annotations

from pathlib import Path

from pipeline.validation.experiments.passage_research.appearance_transfer_cache import (
    select_market_identities,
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
