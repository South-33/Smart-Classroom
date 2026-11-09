"""Synthetic upper-bound probe: physical transfer with delayed source-return check.

This reads only pixelwise anonymous foreground unions, not actor identities,
per-person boxes, appearance or cross-camera matches. Source masks are an
oracle; this is not a live RGB detector. The scanned event path uses only
past observations; emitted timestamps may be backdated after confirmation.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.training.actor_masks import validate_visible_actor_masks


ROOT = Path(__file__).resolve().parents[4]
RENDERS = ROOT / "pipeline/passage/training/output/rendered-observation"
OUTPUT = Path(__file__).with_name("output")

# Fixed synthetic-development policy. Source-side visual disappearance by
# itself is not a crossing: reject if the source foreground comes back.
SOURCE_WAS_VISIBLE_PERCENT = 5.0
SOURCE_LOST_PERCENT = 2.0
SOURCE_RETURNED_PERCENT = 3.0
SOURCE_LOOKBACK_FRAMES = 20
ARRIVAL_EDGE_COLUMNS = 24   # 24/320 pixels, the left entrance image edge
ARRIVAL_NEW_PERCENT = 6.0
ARRIVAL_OCCUPIED_PERCENT = 10.0
ARRIVAL_MAX_GAP_FRAMES = 24
CONFIRM_AFTER_SOURCE_FRAMES = 30
CONFIRM_AFTER_ARRIVAL_FRAMES = 12
EVENT_TIMESTAMP_OFFSET_FRAMES = 2
REFRACTORY_MS = 1400.0
MAX_SETTLEMENT_LATENCY_MS = 3000.0


def _hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def anonymous_foreground(folder: Path, manifest: dict) -> np.ndarray:
    """Only union-visible foreground per camera, without actor ownership."""
    frames = int(manifest["source_frames"])
    actors = int(manifest["actor_count"])
    if frames < 40 or actors < 1:
        raise ValueError("insufficient masked scene")
    image_rows = {(role, i): [] for role in ("outside", "inside")
                  for i in range(frames)}
    for row in manifest.get("actor_masks", []):
        image_rows[(row["role"], int(row["source_frame"]))].append(row["path"])
    result = np.zeros((frames, 2, 240, 320), dtype=np.bool_)
    for i in range(frames):
        for role_index, role in enumerate(("outside", "inside")):
            paths = image_rows[(role, i)]
            if len(paths) != actors:
                raise ValueError(f"mask count changed for {role}/{i}")
            for path in paths:
                mask = cv2.imread(str(folder / path), cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape != (240, 320):
                    raise ValueError(f"bad actor-visible pixel file: {folder / path}")
                result[i, role_index] |= mask != 0
    return result


def anonymous_signals(unions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full source occupancy, destination edge occupancy and newly seen pixels."""
    if unions.ndim != 4 or unions.shape[1:] != (2, 240, 320):
        raise ValueError("expected timestamped, 2-camera, 240x320 foreground unions")
    outside = unions[:, 0].mean(axis=(1, 2)) * 100
    inside = unions[:, 1, :, :ARRIVAL_EDGE_COLUMNS]
    area = inside.mean(axis=(1, 2)) * 100
    additions = np.zeros(len(unions), dtype=float)
    additions[1:] = (inside[1:] & ~inside[:-1]).mean(axis=(1, 2)) * 100
    return outside, area, additions


def propose(outside: np.ndarray, inside_area: np.ndarray, inside_new: np.ndarray,
            *, fps: float) -> list[dict]:
    """Scan source-clock frames causally and defer until a return is ruled out.

    The 2-frame timing correction interpolates a visibility gap and is
    *not* an actor-identity match or a per-family timestamp oracle.
    """
    if not (len(outside) == len(inside_area) == len(inside_new)) or fps < 10:
        raise ValueError("all source-frame signals must align at >=10 FPS")
    losses: list[dict] = []
    events: list[dict] = []
    for frame in range(1, len(outside)):
        occupancy = float(outside[frame])
        if (float(outside[frame - 1]) >= SOURCE_LOST_PERCENT
            and occupancy < SOURCE_LOST_PERCENT
            and max(outside[max(0, frame - SOURCE_LOOKBACK_FRAMES):frame])
                >= SOURCE_WAS_VISIBLE_PERCENT):
            losses.append({"frame": frame, "arrival": None, "returned": False,
                           "emitted": False})

        for loss in losses:
            if loss["emitted"]:
                continue
            # Source return is observed *after* an actual loss, not before.
            if frame > loss["frame"] and occupancy >= SOURCE_RETURNED_PERCENT:
                loss["returned"] = True
            if loss["returned"]:
                continue
            gap = frame - loss["frame"]
            if (loss["arrival"] is None and 0 <= gap <= ARRIVAL_MAX_GAP_FRAMES
                and inside_area[frame] >= ARRIVAL_OCCUPIED_PERCENT
                and inside_new[frame] >= ARRIVAL_NEW_PERCENT):
                loss["arrival"] = frame
            arrival = loss["arrival"]
            if arrival is None:
                continue
            if frame < max(loss["frame"] + CONFIRM_AFTER_SOURCE_FRAMES,
                           arrival + CONFIRM_AFTER_ARRIVAL_FRAMES):
                continue
            estimated_frame = (loss["frame"] + arrival) / 2 + EVENT_TIMESTAMP_OFFSET_FRAMES
            estimated_ms = estimated_frame * 1000 / fps
            emitted_ms = frame * 1000 / fps
            if emitted_ms - estimated_ms > MAX_SETTLEMENT_LATENCY_MS:
                loss["emitted"] = True
                continue
            if events and estimated_ms - events[-1]["timestamp_ms"] <= REFRACTORY_MS:
                loss["emitted"] = True
                continue
            events.append({"direction": "entry", "timestamp_ms": round(estimated_ms, 6),
                           "emitted_ms": round(emitted_ms, 6)})
            loss["emitted"] = True
    return events


def evaluate(source_path: Path, result_path: Path, *, split: str) -> dict:
    if result_path.exists():
        raise FileExistsError("source-bound result cannot be overwritten")
    raw = source_path.read_bytes()
    freeze = json.loads(raw)
    if freeze.get("kind") != "synthetic_doorway_flow_source_freeze_v1":
        raise ValueError("unsupported source freeze")
    if split not in ("train", "holdout"):
        raise ValueError("invalid selected split")
    rows = []
    counts = {name: 0 for name in ("tp", "fp", "fn")}
    for group in freeze["groups"]:
        if group["split"] != split:
            continue
        for arm in ("positive", "control"):
            bound = group["arms"][arm]
            folder = RENDERS / bound["scene"]
            manifest_path = folder / "render-manifest.json"
            if _hash(manifest_path) != bound["manifest_sha256"]:
                raise AssertionError(f"source manifest changed: {folder}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            validity = validate_visible_actor_masks(folder, manifest)
            if validity["decoded_visible_mask_sha256"] != bound["visible_mask_sha256"]:
                raise AssertionError(f"visible-person source pixels changed: {folder}")
            unions = anonymous_foreground(folder, manifest)
            signals = anonymous_signals(unions)
            events = propose(*signals, fps=float(bound["fps"]))
            truth = [bound["truth"]] if bound["truth"] else []
            credit = credit_events(events, truth)
            for metric in counts:
                counts[metric] += credit[metric]
            rows.append(dict(family=group["name"], arm=arm,
                             source_mask_sha256=bound["visible_mask_sha256"],
                             truth=truth, events=events, credit=credit))
    if not rows:
        raise ValueError("selected split has no scenes")
    result = dict(kind="anonymous_source_return_causal_synthetic_gate_v1",
                  split=split, source_freeze_sha256=sha256(raw).hexdigest(),
                  candidate_source_sha256=_hash(Path(__file__)),
                  counts=counts, rows=rows,
                  qualification_claim_allowed=False,
                  oracle_mask_not_rgb_detector=True,
                  development_passed=(counts["fp"] == 0 and counts["tp"] >= 4)
                  if split == "train" else None)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "holdout"), required=True)
    parser.add_argument("--development", type=Path)
    args = parser.parse_args()
    if args.split == "holdout":
        if args.development is None:
            parser.error("holdout requires a frozen, passing development result")
        earlier = json.loads(args.development.read_text(encoding="utf-8"))
        if not earlier.get("development_passed") or earlier.get("split") != "train":
            parser.error("development gate failed; holdout must remain unopened")
        if earlier.get("candidate_source_sha256") != _hash(Path(__file__)) or (
            earlier.get("source_freeze_sha256") != _hash(args.source)
        ):
            parser.error("code or source changed after development gate")
    result = evaluate(args.source, args.result, split=args.split)
    print(json.dumps({"counts": result["counts"], "split": args.split,
                      "development_passed": result["development_passed"]}))


if __name__ == "__main__":
    main()
