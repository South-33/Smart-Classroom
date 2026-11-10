"""Does camera-local visible-person gating rescue signed RGB motion events?

Use only the renderer's anonymous UNION of visible synthetic person masks to
limit an already-frozen 12x16 optical-flow field. Actor IDs, physical-event
ownership and cross-camera matches never enter the resulting input. The same
frozen model, event thresholds and settlement score full and masked flow.

The tested source families were previously consumed by development; this is a
diagnostic, not independent generalization or deployable real segmentation.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer import (
    edge_camera_fit, edge_camera_gate, fine_motion_head as fine,
    fine_settlement, motion_tape, viewpoint_diversity_sources as diversity,
)
from pipeline.passage.training.actor_masks import validate_visible_actor_masks


ROOT = Path(__file__).resolve().parents[4]
OUTPUT = ROOT / "pipeline/passage/experiment/local_motion_transfer/output"
SOURCE = diversity.SOURCE
MOTION_CACHE = OUTPUT / "viewpoint-diversity-12x16-holdout-v1"
GRID = (12, 16)
VISIBILITY_THRESHOLD = .01
DILATE_PIXELS = 1


def visible_union_grid(masks: list[np.ndarray]) -> np.ndarray:
    """No per-person label or association survives the mask union."""
    if not masks:
        raise ValueError("missing frozen source-visible person masks")
    combined = np.zeros((240, 320), dtype=np.uint8)
    for mask in masks:
        if mask is None or mask.shape != combined.shape or mask.dtype != np.uint8:
            raise ValueError("source mask dimensions or format changed")
        combined |= (mask != 0).astype(np.uint8)
    pooled = cv2.resize(combined.astype(np.float32),
                        (GRID[1], GRID[0]), interpolation=cv2.INTER_AREA)
    binary = (pooled > VISIBILITY_THRESHOLD).astype(np.uint8)
    return cv2.dilate(binary, np.ones((3, 3), np.uint8),
                      iterations=DILATE_PIXELS).astype(np.float32)


def masked_field(scene: fine.FineScene, source_bound: dict) -> tuple[np.ndarray, dict]:
    folder = motion_tape.RENDERS / source_bound["scene"]
    manifest_file = folder / "render-manifest.json"
    if motion_tape.digest(manifest_file) != source_bound["manifest_sha256"]:
        raise AssertionError("source render manifest changed")
    manifest = json.loads(manifest_file.read_bytes())
    audit = validate_visible_actor_masks(folder, manifest)
    if audit["decoded_visible_mask_sha256"] != source_bound["masks_sha256"]:
        raise AssertionError("visible mask bytes changed")
    records = {(role, i): [] for role in motion_tape.ROLES
               for i in range(int(source_bound["source_frames"]))}
    for row in manifest["actor_masks"]:
        key = row["role"], int(row["source_frame"])
        if key not in records:
            raise ValueError("mask source is not on the paired camera clock")
        records[key].append(folder / row["path"])
    occupied = np.zeros((int(source_bound["source_frames"]),
                         2, *GRID), dtype=np.float32)
    for camera, role in enumerate(motion_tape.ROLES):
        for frame in range(len(occupied)):
            paths = records[role, frame]
            occupied[frame, camera] = visible_union_grid([
                cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in paths
            ])
    cache = json.loads((MOTION_CACHE / "manifest.json").read_bytes())
    record = next(row for row in cache["records"]
                  if (row["family"], row["arm"]) ==
                  (scene.family, scene.arm))
    file = MOTION_CACHE / record["file"]
    if (motion_tape.digest(file) != record["sha256"]
        or record["rgb_sha256"] != source_bound["frames_sha256"]):
        raise AssertionError("source RGB flow was not frozen")
    with np.load(file, allow_pickle=False) as archive:
        full_flow = archive["flow"]
    if full_flow.shape[:4] != occupied.shape or full_flow.shape[-1] != 6:
        raise ValueError("source flow and foreground clock differ")
    # Farneback source frame N depends on N-1 and N. Retain motion touching
    # either source-frame foreground, never one actor's private identity.
    support = np.maximum(occupied, np.roll(occupied, 1, axis=0))
    support[0] = occupied[0]
    masked = full_flow * support[..., None]
    return masked, dict(family=scene.family, arm=scene.arm,
                        masked_fraction=round(float(support.mean()), 6),
                        mask_sha256=audit["decoded_visible_mask_sha256"],
                        source_flow_sha256=record["sha256"])


def run(path: Path) -> dict:
    if path.exists():
        raise FileExistsError("consumed source diagnostic may not be overwritten")
    source = json.loads(SOURCE.read_bytes())
    selected = {(group["name"], arm): group["arms"][arm]
                for group in source["groups"] if group["split"] == "holdout"
                for arm in ("positive", "control")}
    if len(selected) != 8:
        raise ValueError("expected four complete previously consumed physical pairs")
    scenes = fine.read_fine_scenes(
        SOURCE, OUTPUT / "viewpoint-diversity-8x8-holdout-v1", MOTION_CACHE)
    if {(s.family, s.arm) for s in scenes} != set(selected):
        raise ValueError("source-bound holdout clips differ")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, meta, _ = edge_camera_gate._frozen_candidate(
        edge_camera_fit.FUTURE_PLAN, device)
    rows = []
    for scene in scenes:
        field, provenance = masked_field(scene, selected[scene.family, scene.arm])
        windows, times, targets = fine.make_fine_windows(field, scene.fps, scene.truth)
        if not np.array_equal(times, scene.times):
            raise AssertionError("masked flow altered the physical event clock")
        altered = replace(scene, window=windows, targets=targets)
        row = dict(**provenance, physical_truth=scene.truth)
        for label, candidate_scene in (("full_flow", scene),
                                       ("person_union_flow", altered)):
            scores = {d: fine.predict(model, candidate_scene, device)
                      for d, model in models.items()}
            events = fine_settlement.settle_both(
                candidate_scene.times, scores["entry"], scores["exit"],
                candidate_scene.fps, entry_threshold=.95, exit_threshold=.95)
            row[label] = dict(events=events,
                              credit=credit_events(events, scene.truth))
        rows.append(row)
        print(scene.family, scene.arm,
              "full", tuple(row["full_flow"]["credit"][m]
                            for m in ("tp", "fp", "fn")),
              "union", tuple(row["person_union_flow"]["credit"][m]
                            for m in ("tp", "fp", "fn")), flush=True)
    totals = {name: {m: sum(row[name]["credit"][m] for row in rows)
                     for m in ("tp", "fp", "fn")}
              for name in ("full_flow", "person_union_flow")}
    if totals["full_flow"] != {"tp": 5, "fp": 2, "fn": 5}:
        raise AssertionError("replay of frozen predecessor drifted")
    report = dict(
        kind="consumed_synthetic_anonymous_person_union_flow_diagnostic_v1",
        code_sha256=motion_tape.digest(Path(__file__)),
        source_sha256=motion_tape.digest(SOURCE),
        model_weights_sha256=meta["new_weights_sha256s"],
        support_policy=dict(grid=list(GRID),
                            area_fraction_threshold=VISIBILITY_THRESHOLD,
                            spatial_dilate_cells=DILATE_PIXELS,
                            prior_frame_union=True),
        model_thresholds={"entry": .95, "exit": .95},
        model_refractory_ms=400,
        source_families=sorted({scene.family for scene in scenes}),
        source_clips=len(rows),
        truths=sum(len(scene.truth) for scene in scenes),
        totals=totals, event_rows=rows,
        uses_synthetic_oracle_person_masks=True,
        actor_ids_in_model_features=False,
        cross_camera_identity_matching=False,
        model_weights_changed=False,
        source_is_consumed_not_independent=True,
        real_accuracy_claim_allowed=False,
        production_action="none_keep_P065",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8", newline="\n")
    print("full versus union masked", totals, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    run(args.result)
