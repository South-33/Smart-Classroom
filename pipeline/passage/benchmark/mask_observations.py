"""Lossless, source-bound synthetic instance-mask observations, before tracking.

No actor labels are stored in prediction rows. Read synthetic truth separately
for audit credit. The fixed settings reproduce the consumed mask diagnostics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np

from pipeline.passage.training.source_binding import sha256_file

P = Path(__file__).resolve().parents[1]
RENDERS = P / "training/output/rendered-observation"
CACHE = P / "benchmark/output/mask-observations"
SETTINGS = dict(imgsz=640, conf=.25, iou=.7, classes=[0], device=0,
                verbose=False, stream=False)
BATCH = 16


def source_rows(folder: Path, expected: str) -> tuple[list[dict], str]:
    """Verify the same manifest/RGB/visible truth bytes as the earlier audit."""
    raw = (folder / "render-manifest.json").read_bytes()
    manifest = json.loads(raw)
    if manifest.get("mask_semantics") != "visible_actor_one_hot_aov_threshold_without_amodal_fill":
        raise ValueError("expected synthetic visible-actor source")
    digest = hashlib.sha256(raw)
    rows = []
    for role in ("inside", "outside"):
        frames = sorted((r for r in manifest["images"] if r["role"] == role),
                        key=lambda r: r["source_frame"])
        if not frames or len({r["source_frame"] for r in frames}) != len(frames):
            raise ValueError("missing or duplicate source frames")
        for row in frames + [r for r in manifest["actor_masks"] if r["role"] == role]:
            path = Path(row["path"])
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("invalid source-relative path")
            digest.update((folder / path).read_bytes())
        rows.extend(frames)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"source binding mismatch: {actual} != {expected}")
    return rows, actual


def pack(mask: np.ndarray) -> np.ndarray:
    return np.packbits(mask.reshape(-1), bitorder="little")


def unpack(packed: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return np.unpackbits(packed, count=shape[0]*shape[1], bitorder="little").reshape(shape).astype(bool)


def read_cache(path: Path, binding: dict, rows: list[dict]) -> dict:
    with np.load(path, allow_pickle=False) as f:
        if json.loads(str(f["binding"].item())) != binding:
            raise ValueError("cache binding mismatch")
        data = {k: f[k] for k in ("shape", "offsets", "masks", "boxes", "confidence")}
    offsets = data["offsets"]
    shape = tuple(data["shape"])
    n = len(data["masks"])
    if (len(shape) != 2 or min(shape) <= 0 or
            offsets.shape != (len(rows)+1,) or offsets[0] != 0 or offsets[-1] != n or
            np.any(np.diff(offsets) < 0) or data["masks"].shape != (n, (shape[0]*shape[1]+7)//8)
            or data["boxes"].shape != (n, 4) or data["confidence"].shape != (n,)):
        raise ValueError("invalid observation cache dimensions")
    return {**data, "rows": rows, "binding": binding}


def capture(folder: Path, rows: list[dict], model_path: Path) -> dict:
    from ultralytics import YOLO
    model = YOLO(str(model_path), task="segment")
    masks, boxes, confidence, offsets = [], [], [], [0]
    shape = None
    for role in ("inside", "outside"):
        frames = [r for r in rows if r["role"] == role]
        for start in range(0, len(frames), BATCH):
            paths = [str(folder / r["path"]) for r in frames[start:start+BATCH]]
            predictions = model.predict(source=paths, **SETTINGS)
            if len(predictions) != len(paths):
                raise RuntimeError("missing prediction frames")
            for result in predictions:
                current = tuple(result.orig_shape)
                if shape is None:
                    shape = current
                if current != shape:
                    raise ValueError("source frame dimensions differ")
                if result.masks is not None:
                    for m, box, conf in zip(result.masks.data.cpu().numpy(),
                                            result.boxes.xyxy.cpu().numpy(),
                                            result.boxes.conf.cpu().numpy(), strict=True):
                        mask = cv2.resize((m > .5).astype(np.uint8), (shape[1], shape[0]),
                                          interpolation=cv2.INTER_NEAREST).astype(bool)
                        if mask.any():
                            masks.append(pack(mask))
                            boxes.append(box)
                            confidence.append(conf)
                offsets.append(len(masks))
    if shape is None:
        raise ValueError("empty source")
    return dict(shape=np.asarray(shape), offsets=np.asarray(offsets, dtype=np.int64),
                masks=np.asarray(masks, dtype=np.uint8).reshape(-1, (shape[0]*shape[1]+7)//8),
                boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                confidence=np.asarray(confidence, dtype=np.float32))


def observe(folder: Path, model: Path, expected_source: str, expected_model: str,
            cache: Path = CACHE) -> tuple[dict, bool, Path]:
    rows, source = source_rows(folder, expected_source)
    return observe_verified(folder, rows, source, model, expected_model, cache)


def observe_verified(folder: Path, rows: list[dict], source: str, model: Path,
                     expected_model: str, cache: Path = CACHE) -> tuple[dict, bool, Path]:
    """Internal cache path for already verified synthetic sources."""
    import torch
    import ultralytics
    if sha256_file(model) != expected_model:
        raise ValueError("model binding mismatch")
    binding = dict(source_sha256=source, model_sha256=expected_model,
                   producer_sha256=sha256_file(Path(__file__)), settings=SETTINGS, batch=BATCH,
                   torch=str(torch.__version__), ultralytics=ultralytics.__version__,
                   opencv=cv2.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(0))
    key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    path = cache / (key + ".npz")
    if path.is_file():
        return read_cache(path, binding, rows), True, path
    data = capture(folder, rows, model)
    cache.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".npz", dir=cache)
    os.close(fd)
    try:
        np.savez_compressed(tmp, binding=json.dumps(binding, sort_keys=True), **data)
        # Verify lossless serialization before publishing.
        reread = read_cache(Path(tmp), binding, rows)
        if not all(np.array_equal(v, reread[k]) for k, v in data.items()):
            raise RuntimeError("cache round-trip differs")
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return reread, False, path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--model-sha256", required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    data, hit, path = observe(RENDERS / args.scene, args.model, args.source_sha256, args.model_sha256)
    print(json.dumps(dict(hit=hit, seconds=time.perf_counter()-start, path=str(path),
                          bytes=path.stat().st_size, sha256=sha256_file(path),
                          frames=len(data["rows"]), mask_rows=len(data["masks"])), indent=2))


if __name__ == "__main__":
    main()
