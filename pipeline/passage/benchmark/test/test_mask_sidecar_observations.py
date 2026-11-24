import json

import cv2
import numpy as np
import pytest

from pipeline.passage.benchmark.mask_sidecar_observations import sidecar_source
from pipeline.passage.training.rendered_observation import rendered_frame_set_sha256
from pipeline.passage.training.source_binding import sha256_file


@pytest.fixture
def source(tmp_path):
    folder = tmp_path / "render"
    sidecar = tmp_path / "sidecar"
    folder.mkdir()
    sidecar.mkdir()
    images, masks = [], []
    for role in ("inside", "outside"):
        path = f"{role}.png"
        assert cv2.imwrite(str(folder / path), np.zeros((4, 4, 3), np.uint8))
        assert cv2.imwrite(str(sidecar / path), np.zeros((4, 4), np.uint8))
        images.append(dict(role=role, source_frame=0, timestamp_ms=0, path=path))
        masks.append(dict(role=role, source_frame=0, actor_id="actor", path=path))
    manifest = dict(images=images, source_frames=1, actors=[dict(actor_id="actor")])
    path = folder / "render-manifest.json"
    path.write_text(json.dumps(manifest))
    m = sha256_file(path)
    f = rendered_frame_set_sha256(folder, manifest)
    payload = dict(original_manifest_sha256=m, expected_frames_sha256=f,
                   rerendered_frames_sha256=f, actor_masks=masks,
                   checks=dict(decoded_rgb_sha_exact_match=True, actor_mask_integrity=True))
    (sidecar / "sidecar-manifest.json").write_text(json.dumps(payload))
    return folder, sidecar, m, f, payload


def test_source_binding_includes_current_mask_bytes(source):
    folder, sidecar, m, f, _ = source
    rows, masks, before = sidecar_source(folder, sidecar, m, f)
    assert len(rows) == len(masks) == 2
    assert cv2.imwrite(str(sidecar / "inside.png"), np.full((4, 4), 255, np.uint8))
    assert sidecar_source(folder, sidecar, m, f)[2] != before


def test_missing_mask_row_rejected(source):
    folder, sidecar, m, f, payload = source
    payload["actor_masks"].pop()
    (sidecar / "sidecar-manifest.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="mask coverage"):
        sidecar_source(folder, sidecar, m, f)


def test_changed_rgb_rejected(source):
    folder, sidecar, m, f, _ = source
    assert cv2.imwrite(str(folder / "inside.png"), np.full((4, 4, 3), 255, np.uint8))
    with pytest.raises(ValueError, match="decoded RGB"):
        sidecar_source(folder, sidecar, m, f)


def test_unvalidated_sidecar_rejected(source):
    folder, sidecar, m, f, payload = source
    payload["checks"]["actor_mask_integrity"] = False
    (sidecar / "sidecar-manifest.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="provenance"):
        sidecar_source(folder, sidecar, m, f)
