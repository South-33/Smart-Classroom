"""Verify historical synthetic RGB and separate visible-mask sidecars without copies."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pipeline.passage.benchmark.mask_observations import CACHE, observe_verified
from pipeline.passage.training.rendered_observation import rendered_frame_set_sha256
from pipeline.passage.training.source_binding import sha256_file


def sidecar_source(folder: Path, sidecar: Path, expected_manifest: str,
                   expected_frames: str) -> tuple[list[dict], list[dict], str]:
    manifest_path = folder / "render-manifest.json"
    if sha256_file(manifest_path) != expected_manifest:
        raise ValueError("original manifest binding mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sidecar_path = sidecar / "sidecar-manifest.json"
    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    checks = payload.get("checks", {})
    if (payload.get("original_manifest_sha256") != expected_manifest
            or payload.get("expected_frames_sha256") != expected_frames
            or payload.get("rerendered_frames_sha256") != expected_frames
            or checks.get("decoded_rgb_sha_exact_match") is not True
            or checks.get("actor_mask_integrity") is not True):
        raise ValueError("sidecar provenance mismatch")
    rows = sorted(manifest["images"], key=lambda r: (r["role"], r["source_frame"]))
    frame_keys = {(r["role"], r["source_frame"]) for r in rows}
    if (len(rows) != len(frame_keys) or frame_keys != {
            (role, frame) for role in ("inside", "outside")
            for frame in range(int(manifest["source_frames"]))}):
        raise ValueError("invalid paired frame coverage")
    actors = [r["actor_id"] for r in manifest["actors"]]
    masks = payload["actor_masks"]
    mask_keys = {(r["role"], r["source_frame"], r["actor_id"]) for r in masks}
    if len(masks) != len(mask_keys) or mask_keys != {
            (role, frame, actor) for role, frame in frame_keys for actor in actors}:
        raise ValueError("invalid sidecar mask coverage")
    for row in rows + masks:
        rel = Path(row["path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("invalid source-relative path")
    if rendered_frame_set_sha256(folder, manifest) != expected_frames:
        raise ValueError("decoded RGB binding mismatch")
    # Bind the actual retained mask bytes, not only the historical validation flag.
    digest = hashlib.sha256()
    for item in (expected_manifest, expected_frames, sha256_file(sidecar_path),
                 sha256_file(Path(__file__))):
        digest.update(item.encode("ascii"))
    for row in sorted(masks, key=lambda r: (r["role"], r["source_frame"], r["actor_id"])):
        digest.update(sha256_file(sidecar / row["path"]).encode("ascii"))
    return rows, masks, digest.hexdigest()


def observe_sidecar(folder: Path, sidecar: Path, model: Path, expected_manifest: str,
                    expected_frames: str, expected_model: str, cache: Path = CACHE):
    """Return observations and separate mask rows for synthetic audit credit."""
    rows, masks, source = sidecar_source(folder, sidecar, expected_manifest, expected_frames)
    data, hit, path = observe_verified(folder, rows, source, model, expected_model, cache)
    return data, masks, hit, path
