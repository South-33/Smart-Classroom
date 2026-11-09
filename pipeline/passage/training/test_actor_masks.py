import cv2
import numpy as np
import pytest

from pipeline.passage.training.actor_masks import validate_visible_actor_masks


def _source(tmp_path):
    source = {"source_frames": 2, "actors": [{"actor_id": "left"}, {"actor_id": "right"}],
              "mask_semantics": "visible_actor_one_hot_aov_threshold_without_amodal_fill",
              "samples": [{"actors": [{"actor_id": "left", "actor_present": True},
                                      {"actor_id": "right", "actor_present": frame == 1}]}
                          for frame in range(2)],
              "actor_masks": [], "images": []}
    for frame in range(2):
        for role in ("inside", "outside"):
            image_path = f"{role}-{frame}.png"
            cv2.imwrite(str(tmp_path / image_path), np.zeros((9, 14, 3), np.uint8))
            source["images"].append({"role": role, "source_frame": frame, "path": image_path})
            for index, actor in enumerate(("left", "right")):
                mask = np.zeros((9, 14), np.uint8)
                if index == 0:
                    mask[2:7, 0:5] = 255
                elif frame == 1:
                    mask[2:7, 8:13] = 255
                path = f"{role}-{frame}-actor-{index}.png"
                cv2.imwrite(str(tmp_path / path), mask)
                source["actor_masks"].append({
                    "role": role, "source_frame": frame,
                    "actor_index": index, "actor_id": actor, "path": path,
                })
    return source


def test_visible_mask_contract_includes_clipped_people_and_absent_actors(tmp_path):
    manifest = _source(tmp_path)
    result = validate_visible_actor_masks(tmp_path, manifest)
    assert result["actor_mask_files"] == 8
    assert result["visible_actor_camera_frames"] == 6
    assert result["edge_clipped_visible_instances"] == 4
    assert result["foreground_pixels"] == 150
    assert len(result["decoded_visible_mask_sha256"]) == 64


def test_rejects_overlapping_actor_masks(tmp_path):
    manifest = _source(tmp_path)
    row = manifest["actor_masks"][-1]
    cv2.imwrite(str(tmp_path / row["path"]), np.full((9, 14), 255, np.uint8))
    with pytest.raises(ValueError, match="same visible pixel"):
        validate_visible_actor_masks(tmp_path, manifest)


def test_rejects_fabricated_actor_presence(tmp_path):
    manifest = _source(tmp_path)
    row = next(row for row in manifest["actor_masks"] if row["actor_index"] == 1
               and row["source_frame"] == 0)
    mask = np.zeros((9, 14), np.uint8)
    mask[4, 8] = 255
    cv2.imwrite(str(tmp_path / row["path"]), mask)
    with pytest.raises(ValueError, match="absent physical actor"):
        validate_visible_actor_masks(tmp_path, manifest)


def test_incomplete_or_unbound_mask_fails_closed(tmp_path):
    manifest = _source(tmp_path)
    manifest["actor_masks"].pop()
    with pytest.raises(ValueError, match="missing actor masks"):
        validate_visible_actor_masks(tmp_path, manifest)
    manifest = _source(tmp_path)
    manifest["actor_masks"][0]["path"] = "../../other.png"
    with pytest.raises(ValueError, match="inside the rendered source"):
        validate_visible_actor_masks(tmp_path, manifest)
