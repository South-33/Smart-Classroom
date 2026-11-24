"""Source-bound synthetic visibility and actor credit, never runtime features."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

from pipeline.passage.benchmark import mask_observations, mask_state_rows
from pipeline.passage.training.source_binding import sha256_file

CACHE = Path(__file__).resolve().parent / "output/mask-audit-evidence"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def build(data, mask_rows, folder):
    visible = []
    for row in mask_rows:
        mask = cv2.imread(str(folder / row["path"]), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != tuple(data["shape"]):
            raise ValueError("missing or incompatible audit mask")
        visible.append(bool(mask.any()))
    return dict(visible=visible, credits=[list(c) for c in mask_state_rows.audit_credits(data, mask_rows, folder)])


def evidence(folder: Path, expected_source: str, observation: Path, expected_observation: str,
             expected_model: str, cache: Path = CACHE) -> tuple[dict, bool, Path]:
    """Verify original bytes even on a hit; cache only compact synthetic audit truth.

    Visibility is indexed by the manifest's actor-mask rows, credit by the
    observation's original mask index. Callers must enforce their split policy.
    Never supply the returned actor credit to a runtime model.
    """
    frames, source = mask_observations.source_rows(folder, expected_source)
    if sha256_file(observation) != expected_observation:
        raise ValueError("observation binding mismatch")
    with np.load(observation, allow_pickle=False) as raw:
        observed = json.loads(str(raw["binding"].item()))
    if observed["source_sha256"] != source or observed["model_sha256"] != expected_model:
        raise ValueError("observation provenance mismatch")
    manifest = json.loads((folder / "render-manifest.json").read_bytes())
    mask_rows = manifest["actor_masks"]
    data = mask_observations.read_cache(observation, observed, frames)
    binding = dict(source_sha256=source, observation_sha256=expected_observation,
                   model_sha256=expected_model, producer_sha256=sha256_file(Path(__file__)),
                   credit_sha256=sha256_file(Path(mask_state_rows.__file__)),
                   observation_reader_sha256=sha256_file(Path(mask_observations.__file__)),
                   opencv=cv2.__version__, numpy=np.__version__)
    path = cache / (hashlib.sha256(canonical(binding)).hexdigest() + ".json")
    hit = path.is_file()
    if hit:
        payload = json.loads(path.read_bytes())
        if payload["binding"] != binding:
            raise ValueError("audit evidence binding mismatch")
        result = payload["evidence"]
        if hashlib.sha256(canonical(result)).hexdigest() != payload["evidence_sha256"]:
            raise ValueError("audit evidence digest mismatch")
    else:
        result = build(data, mask_rows, folder)
    actors = {r["actor_id"] for r in mask_rows}
    if (len(result["visible"]) != len(mask_rows) or any(type(v) is not bool for v in result["visible"]) or
            len(result["credits"]) != len(data["masks"]) or any(
                not isinstance(c, list) or len(c) != 2 or
                not isinstance(c[1], (int, float)) or not 0 <= c[1] <= 1 or
                (c[0] is None and c[1] != 0) or (c[0] is not None and (c[0] not in actors or c[1] == 0))
                for c in result["credits"])):
        raise ValueError("invalid audit evidence coverage or credit")
    if not hit:
        cache.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(suffix=".json", dir=cache)
        os.close(fd)
        try:
            payload = dict(binding=binding, evidence=result,
                           evidence_sha256=hashlib.sha256(canonical(result)).hexdigest())
            Path(temp).write_bytes(canonical(payload))
            os.replace(temp, path)
        finally:
            Path(temp).unlink(missing_ok=True)
    return result, hit, path
