"""Shared single-mask rows and synthetic audit credit for paired grouping tests.

The observation index is the original packed-mask index. Runtime grouping uses
only observation rows; actor credit is a separate synthetic audit input.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.passage.benchmark.mask_observations import unpack


def mask_feature(mask: np.ndarray) -> torch.Tensor:
    ys,xs=np.nonzero(mask)
    h,w=mask.shape
    x1,x2,y1,y2=int(xs.min()),int(xs.max()+1),int(ys.min()),int(ys.max()+1)
    geom=[(x1+x2)*.5/w,(y1+y2)*.5/h,(x2-x1)/w,(y2-y1)/h,y2/h,len(xs)/(w*h)]
    # Shape within each visible bounding box, independent of absolute location.
    # Four vertical bands, normalized horizontal mass centroid and spread,
    # plus fill fraction; retain the visible truncation pattern over time.
    crop=mask[y1:y2,x1:x2]
    raster=cv2.resize(crop.astype(np.float32),(8,8),interpolation=cv2.INTER_AREA)
    bands=[]
    for band in np.split(raster,4,axis=0):
        weights=band.sum(0)
        xx=(np.arange(8)+.5)/8
        mass=float(weights.sum())
        center=float((weights*xx).sum()/max(mass,1e-8))
        spread=float(np.sqrt((weights*(xx-center)**2).sum()/max(mass,1e-8)))
        bands.extend([float(band.mean()),center,spread])
    return torch.tensor(geom+bands,dtype=torch.float32)


def observation_rows(data: dict) -> list[dict]:
    """Retain every predicted mask, with no actor credit or state labels."""
    rows = []
    shape = tuple(data["shape"])
    for i, frame in enumerate(data["rows"]):
        lo, hi = data["offsets"][i:i+2]
        for j in range(lo, hi):
            mask = unpack(data["masks"][j], shape)
            rows.append(dict(index=j, role=frame["role"],
                             source_frame=frame["source_frame"],
                             timestamp_ms=float(frame["timestamp_ms"]),
                             box=data["boxes"][j],
                             confidence=float(data["confidence"][j]),
                             features=mask_feature(mask)))
    if len(rows) != len(data["masks"]):
        raise ValueError("observation row coverage mismatch")
    return rows


def audit_credits(data: dict, mask_rows: list[dict], mask_root: Path) -> list[tuple[str | None, float]]:
    """Compute historical overlap credit separately, including unknown masks."""
    credit = defaultdict(list)
    for row in mask_rows:
        credit[(row["role"], row["source_frame"])].append(row)
    result = []
    for i, frame in enumerate(data["rows"]):
        lo, hi = data["offsets"][i:i+2]
        if lo == hi:
            continue
        truth = []
        for r in credit[(frame["role"], frame["source_frame"])]:
            mask = cv2.imread(str(mask_root / r["path"]), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != tuple(data["shape"]):
                raise ValueError("missing or incompatible audit mask")
            truth.append((r["actor_id"], mask > 0))
        if not truth:
            raise ValueError("missing audit frame credit")
        for j in range(lo, hi):
            mask = unpack(data["masks"][j], tuple(data["shape"]))
            overlaps = sorted(((int(np.count_nonzero(mask & m)), a) for a, m in truth), reverse=True)
            overlap, actor = overlaps[0]
            result.append((actor if overlap else None, overlap / int(mask.sum())))
    if len(result) != len(data["masks"]):
        raise ValueError("audit row coverage mismatch")
    return result


def make_track(rows: list[dict], indices: list[int]) -> dict:
    """Convert a same-camera group into the unchanged classifier input."""
    if any(i < 0 or i >= len(rows) for i in indices):
        raise ValueError("invalid observation index")
    group = sorted((rows[i] for i in indices), key=lambda r: r["timestamp_ms"])
    if not group or len({r["role"] for r in group}) != 1:
        raise ValueError("expected a nonempty same-camera group")
    times = [r["timestamp_ms"] for r in group]
    if len(set(times)) != len(times):
        raise ValueError("multiple observations at one group timestamp")
    return dict(role=group[0]["role"], timestamps_ms=torch.tensor(times),
                features=torch.stack([r["features"] for r in group]))


def runtime_tracks(rows: list[dict], groups: list[list[int]]) -> list[dict]:
    """Require an exact partition so no observation is silently lost or reused."""
    if sorted(i for group in groups for i in group) != list(range(len(rows))):
        raise ValueError("runtime groups must partition all observation indices")
    return [make_track(rows, group) for group in groups]


def ideal_tracks(rows: list[dict], credits: list[tuple[str | None, float]], targets: list[dict]) -> list[dict]:
    """Reproduce the original synthetic oracle grouping and deduplication."""
    by = defaultdict(dict)
    for i, (row, (actor, share)) in enumerate(zip(rows, credits, strict=True)):
        if actor is None or share < .5:
            continue
        key = (row["role"], actor)
        time = row["timestamp_ms"]
        rank = (share, row["confidence"])
        previous = by[key].get(time)
        if previous is None or rank > previous[0]:
            by[key][time] = (rank, i)
    tracks = []
    for t in targets:
        values = by[(t["role"], t["actor_id"])]
        if values:
            track = make_track(rows, [i for _, i in values.values()])
            tracks.append({**track, "actor_id": t["actor_id"], "label": t["label"]})
    return tracks
