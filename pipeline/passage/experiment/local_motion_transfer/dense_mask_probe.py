"""Synthetic oracle test: can *anonymous* dense silhouettes settle crossings?

Uses previously consumed geometry/edge source worlds and actor-visible masks
only to reconstruct a camera-local *union* foreground field. Actor identities,
individual instance masks, world positions and cross-camera associations never
enter the model. This is NOT deployable RGB perception and not an independent
gate. It answers whether a richer mask representation merits RGB research.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer import (
    fine_settlement, motion_tape, temporal_net,
)
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.rendered_observation import rendered_frame_set_sha256


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
OUT = ROOT / "pipeline/passage/experiment/local_motion_transfer/output"
SOURCE_FILES = (
    "geometry-occlusion-independent-source-20261110.json",
    "geometry-adaptive-successor-source-20261110.json",
    "camera-edge-training-source-20261110.json",
)
VALIDATION = frozenset({
    "geometry-occlusion-2026118107",
    "geometry-occlusion-2026118307",
    "edge-camera-2026119107",
})
SEED = 20261211
EPOCHS = 45
BATCH = 48
LR = .0007
GATE = {"min_tp": 5, "max_fp": 0}
ROLES = ("outside", "inside")


@dataclass
class MaskScene:
    family: str
    arm: str
    fps: float
    truth: list[dict]
    x: np.ndarray
    times: np.ndarray
    manifest_hash: str
    decoded_mask_hash: str
    tensor_hash: str


def anonymous_occupancy(mask_files: list[Path], shape: tuple[int, int]) -> np.ndarray:
    """Combine visible pixels before features; never preserve actor ownership."""
    if not mask_files:
        raise ValueError("missing source masks")
    union = np.zeros(shape, dtype=np.uint8)
    for path in mask_files:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != shape or np.any(
            (image != 0) & (image != 255)
        ):
            raise ValueError("invalid visible-person mask")
        union |= (image == 255).astype(np.uint8)
    return cv2.resize(union.astype(np.float32), (16, 12),
                      interpolation=cv2.INTER_AREA)


def build_mask_scene(family: str, arm: str, bound: dict) -> MaskScene:
    folder = motion_tape.RENDERS / bound["scene"]
    manifest_path = folder / "render-manifest.json"
    if motion_tape.digest(manifest_path) != bound["manifest_sha256"]:
        raise AssertionError("source manifest changed")
    manifest = json.loads(manifest_path.read_bytes())
    if rendered_frame_set_sha256(folder, manifest) != bound["frames_sha256"]:
        raise AssertionError("source RGB changed")
    masks_audit = validate_visible_actor_masks(folder, manifest)
    frames = int(bound["source_frames"])
    if frames != manifest["source_frames"] or bound["fps"] < 10:
        raise ValueError("source clock mismatch")
    expected = {(role, index) for role in ROLES for index in range(frames)}
    grouped: dict[tuple[str, int], list[Path]] = {}
    for mask in manifest["actor_masks"]:
        key = (mask["role"], int(mask["source_frame"]))
        relative = Path(mask["path"])
        if (relative.is_absolute() or ".." in relative.parts
            or key not in expected):
            raise ValueError("unsafe synthetic mask path")
        grouped.setdefault(key, []).append(folder / relative)
    if set(grouped) != expected:
        raise ValueError("incomplete source masks")
    # Two channels only: the unlabeled per-camera foreground occupancy.
    # Temporal edges and within-camera motion are learned by the 3D network.
    occupancy = np.zeros((frames, len(ROLES), 12, 16), np.float32)
    for role_index, role in enumerate(ROLES):
        for index in range(frames):
            occupancy[index, role_index] = anonymous_occupancy(
                grouped[role, index], (240, 320))
    length = temporal_net.WINDOW
    x = np.stack([occupancy[end-length+1:end+1].transpose(1, 0, 2, 3)
                  for end in range(length-1, frames)], axis=0)
    times = (np.arange(length-1, frames) -
             temporal_net.DECISION_DELAY_FRAMES) * 1000. / float(bound["fps"])
    return MaskScene(family, arm, float(bound["fps"]), bound["truth_events"],
                     x, times, motion_tape.digest(manifest_path),
                     masks_audit["decoded_visible_mask_sha256"],
                     hashlib.sha256(occupancy.tobytes()).hexdigest())


def source_rows():
    records = []
    sources = []
    seen = set()
    for name in SOURCE_FILES:
        path = RECEIPTS / name
        source = json.loads(path.read_bytes())
        if source["kind"] != "synthetic_doorway_flow_source_freeze_v1":
            raise ValueError("unknown synthetic source")
        sources.append({"path": name, "sha256": motion_tape.digest(path)})
        for group in source["groups"]:
            for arm in ("positive", "control"):
                key = group["name"], arm
                if key in seen:
                    raise ValueError("duplicate physical source")
                seen.add(key)
                records.append((key[0], arm, group["arms"][arm]))
    if (len(records) != 24 or len({r[0] for r in records}) != 12
        or sum(len(r[2]["truth_events"]) for r in records) != 30):
        raise ValueError("expected all twelve consumed paired families")
    return records, sources


class CausalMaskNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(2, 16, (5, 3, 3), padding=(2, 1, 1)),
            nn.GELU(),
            nn.Conv3d(16, 16, (5, 3, 3), padding=(2, 1, 1)),
            nn.GELU(),
            nn.AdaptiveAvgPool3d((4, 3, 4)),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(16 * 4 * 3 * 4, 32), nn.GELU(),
            nn.Dropout(.25), nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.classifier(self.encoder(x)).squeeze(-1)


def targets(scene: MaskScene, direction: str) -> np.ndarray:
    return np.array([
        any(item["direction"] == direction
            and abs(float(item["timestamp_ms"]) - time)
            <= temporal_net.TRAIN_TARGET_RADIUS_MS
            for item in scene.truth)
        for time in scene.times
    ], dtype=np.float32)


def predict(model: CausalMaskNet, scene: MaskScene, device):
    model.eval()
    with torch.inference_mode():
        x = torch.from_numpy(scene.x)
        return np.concatenate([
            torch.sigmoid(model(batch.to(device))).cpu().numpy()
            for batch in x.split(64)
        ])


def event_credit(scenes, models, device):
    rows = []
    for scene in scenes:
        scores = {d: predict(model, scene, device) for d, model in models.items()}
        events = fine_settlement.settle_both(
            scene.times, scores["entry"], scores["exit"], scene.fps,
            entry_threshold=.95, exit_threshold=.95)
        rows.append(dict(family=scene.family, arm=scene.arm,
                         truth=scene.truth, events=events,
                         credit=credit_events(events, scene.truth)))
    totals = {key: sum(row["credit"][key] for row in rows)
              for key in ("tp", "fp", "fn")}
    return totals, rows


def run(report_path: Path, stem: Path):
    weights = {direction: stem.with_name(f"{stem.name}-{direction}.pt")
               for direction in ("entry", "exit")}
    if report_path.exists() or any(path.exists() for path in weights.values()):
        raise FileExistsError("no overwriting a completed oracle experiment")
    source_list, source_hashes = source_rows()
    scenes = []
    for family, arm, bound in source_list:
        scene = build_mask_scene(family, arm, bound)
        scenes.append(scene)
        print("mask source verified", family, arm, flush=True)
    train = [scene for scene in scenes if scene.family not in VALIDATION]
    validation = [scene for scene in scenes if scene.family in VALIDATION]
    if (len(train), len(validation),
        sum(len(s.truth) for s in validation)) != (18, 6, 6):
        raise ValueError("family-disjoint development split invalid")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(np.concatenate([s.x for s in train]))
    models = {}
    for direction in ("entry", "exit"):
        torch.manual_seed(SEED + int(direction == "exit"))
        model = CausalMaskNet().to(device)
        y = torch.from_numpy(np.concatenate([targets(s, direction) for s in train]))
        positives = float(y.sum())
        if not 0 < positives < len(y):
            raise ValueError("missing both event and no-event labels")
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(min(8., (len(y) - positives) / positives),
                                    device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.001)
        for epoch in range(EPOCHS):
            model.train()
            for indices in torch.randperm(len(x)).split(BATCH):
                a, b = x[indices].to(device), y[indices].to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(a), b)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
            if (epoch + 1) % 9 == 0:
                print(direction, "epoch", epoch+1, "loss",
                      round(float(loss.item()), 6), flush=True)
        models[direction] = model.eval()
    training_credit, _ = event_credit(train, models, device)
    validation_credit, rows = event_credit(validation, models, device)
    passed = validation_credit["tp"] >= GATE["min_tp"] and validation_credit["fp"] == 0
    for direction, path in weights.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in
                    models[direction].state_dict().items()}, path)
    report = dict(
        kind="consumed_synthetic_anonymous_dense_mask_continuity_development_v1",
        source_hashes=source_hashes,
        code_sha256=motion_tape.digest(Path(__file__)),
        weights_sha256={d: motion_tape.digest(p) for d, p in weights.items()},
        source_masks=[dict(family=s.family, arm=s.arm,
                           manifest_sha256=s.manifest_hash,
                           mask_sha256=s.decoded_mask_hash,
                           dense_union_occupancy_sha256=s.tensor_hash)
                      for s in scenes],
        training_families=sorted({s.family for s in train}),
        validation_families=sorted(VALIDATION),
        train_truths=sum(len(s.truth) for s in train),
        validation_truths=sum(len(s.truth) for s in validation),
        train_credit=training_credit, validation_credit=validation_credit,
        validation_rows=rows,
        gate=GATE, development_passed=passed,
        seed=SEED, epochs=EPOCHS, lr=LR, batch=BATCH,
        source_type="oracle_visible_person_union_mask_not_RGB",
        model_inputs="two_camera_local_occupancy_channels",
        cross_camera_person_matching=False,
        uses_actor_identifiers_as_model_features=False,
        independent_source_scored=False,
        real_school_accuracy_claim_allowed=False,
        production_action="none_keep_P065",
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True)+"\n",
                           encoding="utf-8", newline="\n")
    print("dense mask development", validation_credit,
          "train", training_credit, "passed", passed, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--model-stem", type=Path, required=True)
    args = parser.parse_args()
    run(args.result, args.model_stem)
