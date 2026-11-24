import hashlib
import json

import cv2
import numpy as np
import pytest

from pipeline.passage.benchmark import mask_audit_evidence as audit
from pipeline.passage.benchmark.mask_observations import pack
from pipeline.passage.training.source_binding import sha256_file


def source(tmp_path):
    folder = tmp_path / "scene"
    folder.mkdir()
    images, masks = [], []
    visible = np.array([[255, 0], [0, 0]], np.uint8)
    empty = np.zeros_like(visible)
    for role in ("inside", "outside"):
        image = f"{role}.png"
        assert cv2.imwrite(str(folder / image), empty)
        images.append(dict(role=role, source_frame=0, timestamp_ms=0, path=image))
        mask = f"{role}-actor.png"
        assert cv2.imwrite(str(folder / mask), visible if role == "inside" else empty)
        masks.append(dict(role=role, source_frame=0, actor_id="actor", path=mask))
    manifest = dict(mask_semantics="visible_actor_one_hot_aov_threshold_without_amodal_fill",
                    images=images, actor_masks=masks)
    raw = json.dumps(manifest).encode()
    (folder / "render-manifest.json").write_bytes(raw)
    digest = hashlib.sha256(raw)
    for image, mask in zip(images, masks, strict=True):
        for row in (image, mask):
            digest.update((folder / row["path"]).read_bytes())
    source_sha = digest.hexdigest()
    observation = tmp_path / "observations.npz"
    np.savez_compressed(observation, binding=json.dumps(dict(source_sha256=source_sha, model_sha256="model")),
                        shape=[2, 2], offsets=[0, 2, 2],
                        masks=[pack(visible > 0), pack(visible == 0)],
                        boxes=np.zeros((2, 4)), confidence=[.9, .8])
    return folder, source_sha, observation, sha256_file(observation), "model"


def test_reuse_and_source_byte_verification(tmp_path, monkeypatch):
    args = source(tmp_path)
    cache = tmp_path / "cache"
    result, hit, path = audit.evidence(*args, cache)
    assert not hit
    assert result == {"visible": [True, False], "credits": [["actor", 1.0], [None, 0.0]]}

    def unexpected_build(*_):
        pytest.fail("cache hit decoded masks again")

    monkeypatch.setattr(audit, "build", unexpected_build)
    assert audit.evidence(*args, cache) == (result, True, path)
    with pytest.raises(ValueError, match="provenance"):
        audit.evidence(*args[:-1], "other-model", cache)
    args[2].write_bytes(b"changed observation")
    with pytest.raises(ValueError, match="observation binding"):
        audit.evidence(*args, cache)


def test_reject_changed_source_and_cache_payload(tmp_path):
    args = source(tmp_path)
    cache = tmp_path / "cache"
    _, _, path = audit.evidence(*args, cache)
    payload = json.loads(path.read_bytes())
    payload["evidence"]["visible"][0] = False
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="evidence digest"):
        audit.evidence(*args, cache)
    (args[0] / "inside-actor.png").write_bytes(b"changed source")
    with pytest.raises(ValueError, match="source binding"):
        audit.evidence(*args, cache)
