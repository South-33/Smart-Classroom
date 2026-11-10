import numpy as np
import pytest

from pipeline.passage.experiment.local_motion_transfer.visual_domain_probe import (
    procedural_background, source_image_paths,
)


def test_procedural_camera_backgrounds_are_deterministic_and_distinct():
    inside = procedural_background("inside")
    outside = procedural_background("outside")
    assert inside.shape == outside.shape == (240, 320, 3)
    assert inside.dtype == outside.dtype == np.uint8
    assert np.array_equal(inside, procedural_background("inside"))
    assert not np.array_equal(inside, outside)
    with pytest.raises(ValueError, match="camera role"):
        procedural_background("camera_unknown")


def test_source_frame_map_rejects_missing_camera_masks():
    source = {
        "source_frames": 2,
        "images": [
            {"role": role, "source_frame": f, "path": f"{role}-{f}.png"}
            for role in ("outside", "inside") for f in range(2)
        ],
        "actor_masks": [
            {"role": role, "source_frame": f, "path": f"{role}-{f}-actor.png"}
            for role in ("outside", "inside") for f in range(2)
        ],
    }
    images, masks = source_image_paths(source)
    assert len(images) == len(masks) == 4
    source["actor_masks"].pop()
    with pytest.raises(ValueError, match="synchronized"):
        source_image_paths(source)
