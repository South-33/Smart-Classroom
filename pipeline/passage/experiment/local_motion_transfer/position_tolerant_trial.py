"""Test position-tolerant causal flow encoding on consumed synthetic families.

The existing fine-flow head pools to a fixed 3x4 image grid. This separate
experiment shares a local 3D flow encoder between cameras, then pools spatial
mean and maxima *without preserving absolute camera pixel coordinates*.
Temporal ordering and camera role remain explicit. No actor IDs, mask oracle,
person matching, real images or independent holdout enter training.

All development scores are computed once after both heads have finished.
The family-disjoint validation worlds are already consumed research worlds,
not a fresh independent gate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.passage.experiment.local_motion_transfer import (
    edge_camera_fit, exit_head, fine_motion_gate,
    fine_motion_head as fine, geometry_adaptive_fit, motion_tape,
)


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
OUTPUT = ROOT / "pipeline/passage/experiment/local_motion_transfer/output"
VALIDATION_FAMILIES = frozenset((
    "geometry-occlusion-2026118107",
    "geometry-occlusion-2026118307",
    "edge-camera-2026119107",
))

SEED = 20261212
EPOCHS = 42
LR = 0.0006
BATCH = 48
GEOMETRY_REPEAT = 2
EDGE_REPEAT = 3
THRESHOLD = 0.95
ORIGINAL_GATE = {"min_tp": 112, "max_fp": 1}
HELD_FAMILY_GATE = {"min_tp": 5, "max_fp": 0}


class RolePooledFlowHead(nn.Module):
    """Share local motion filters but keep outside/inside temporal sequences."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(6, 16, (5, 3, 3), padding=(2, 1, 1)),
            nn.GELU(),
            nn.Conv3d(16, 16, (5, 3, 3), padding=(2, 1, 1)),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(2 * 16 * 8 * 2, 64),
            nn.GELU(),
            nn.Dropout(.25),
            nn.Linear(64, 1),
        )

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        if windows.ndim != 5 or windows.shape[1:] != (12, 32, 12, 16):
            raise ValueError("expected 12-channel synchronized 12x16 flow clock")
        batch = windows.shape[0]
        cameras = windows.reshape(batch * 2, 6, 32, 12, 16)
        encoded = self.encoder(cameras)
        mean = F.adaptive_avg_pool3d(encoded, (8, 1, 1))
        maximum = F.adaptive_max_pool3d(encoded, (8, 1, 1))
        evidence = torch.cat((mean, maximum), dim=1)
        evidence = evidence.reshape(batch, 2 * 16 * 8 * 2)
        return self.classifier(evidence).squeeze(-1)


def split_family_disjoint(old: list, geometry: list, edge: list):
    changed = [*geometry, *edge]
    families = {}
    for scene in changed:
        families.setdefault(scene.family, set()).add(scene.arm)
    if (len(old) != 124 or len(geometry) != 16 or len(edge) != 8
        or len(families) != 12
        or any(arms != {"positive", "control"} for arms in families.values())
        or len(VALIDATION_FAMILIES - families.keys()) > 0):
        raise ValueError("development requires twelve complete physical pairs")
    train_geometry = [scene for scene in geometry
                      if scene.family not in VALIDATION_FAMILIES]
    train_edge = [scene for scene in edge
                  if scene.family not in VALIDATION_FAMILIES]
    held = [scene for scene in changed if scene.family in VALIDATION_FAMILIES]
    if (len(train_geometry), len(train_edge), len(held),
        sum(len(scene.truth) for scene in held)) != (12, 6, 6, 6):
        raise ValueError("family validation must remain untrained")
    return train_geometry, train_edge, held


def passes(counts: dict, gate: dict) -> bool:
    return counts["tp"] >= gate["min_tp"] and counts["fp"] <= gate["max_fp"]


def score_scenes(scenes, models, device):
    return geometry_adaptive_fit.count_events(scenes, models, device)


def run(output: Path, weights_stem: Path):
    weights = {d: weights_stem.with_name(weights_stem.name + "-" + d + ".pt")
               for d in ("entry", "exit")}
    if output.exists() or any(path.exists() for path in weights.values()):
        raise FileExistsError("do not overwrite finished position-tolerant trial")
    old, geometry, edge, sources = edge_camera_fit.load_consumed()
    train_geometry, train_edge, validation = split_family_disjoint(
        old, geometry, edge)
    training = [(scene, geometry_adaptive_fit.selected_window_indices(
        scene, entire=False)) for scene in old]
    training += [
        (scene, geometry_adaptive_fit.selected_window_indices(
            scene, entire=True))
        for scene in train_geometry for _ in range(GEOMETRY_REPEAT)
    ]
    training += [
        (scene, geometry_adaptive_fit.selected_window_indices(
            scene, entire=True))
        for scene in train_edge for _ in range(EDGE_REPEAT)
    ]
    x = torch.from_numpy(np.concatenate(
        [scene.window[idx] for scene, idx in training]))
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("role-pooled train", len(old), "original scenes,",
          len(train_geometry) // 2, "geometry pairs,",
          len(train_edge) // 2, "edge pairs,",
          len(validation) // 2, "withheld pairs,",
          len(x), "causal training windows", flush=True)

    models = {}
    last_losses = {}
    for direction in ("entry", "exit"):
        torch.manual_seed(SEED + int(direction == "exit"))
        model = RolePooledFlowHead().to(device)
        y = torch.from_numpy(np.concatenate([
            (scene.targets if direction == "entry"
             else exit_head.exit_targets(scene.times, scene.truth))[indices]
            for scene, indices in training
        ]))
        positives = float(y.sum().item())
        if not 0 < positives < len(y):
            raise ValueError("training requires event and no-event windows")
        weight = min(8., max(1., (len(y) - positives) / positives))
        loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(weight, device=device))
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LR, weight_decay=.001)
        for epoch in range(EPOCHS):
            model.train()
            for indexes in torch.randperm(len(x)).split(BATCH):
                xb, yb = x[indexes].to(device), y[indexes].to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
            if (epoch + 1) % 7 == 0:
                print(direction, "epoch", epoch + 1,
                      "last-loss", round(float(loss.item()), 5), flush=True)
        models[direction] = model.eval()
        last_losses[direction] = round(float(loss.item()), 6)

    baseline = fine_motion_gate._load_frozen(
        fine.MODEL_DIR / "fine-spatial-v1",
        RECEIPTS / "spatial-resolution-independent-plan-20261110.json",
        device)
    original_models = {d: item["model"] for d, item in baseline.items()}
    comparison = {name: score_scenes(group, original_models, device)
                  for name, group in (("original", old),
                                      ("withheld", validation))}
    candidate = {name: score_scenes(group, models, device)
                 for name, group in (("original", old),
                                     ("withheld", validation))}
    passed = (passes(candidate["original"], ORIGINAL_GATE)
              and passes(candidate["withheld"], HELD_FAMILY_GATE))
    for direction, file in weights.items():
        file.parent.mkdir(parents=True, exist_ok=True)
        torch.save({name: value.detach().cpu()
                    for name, value in models[direction].state_dict().items()},
                   file)
    result = dict(
        kind="synthetic_position_tolerant_camera_role_flow_development_v1",
        code_sha256=motion_tape.digest(Path(__file__)),
        source_tapes=sources,
        candidate_model_sha256s={d: motion_tape.digest(file)
                                 for d, file in weights.items()},
        baseline_sha256s={d: item["model_sha256"]
                          for d, item in baseline.items()},
        seed=SEED, epochs=EPOCHS, lr=LR, batch=BATCH,
        train_original_scenes=len(old),
        train_geometry_families=sorted({s.family for s in train_geometry}),
        train_edge_families=sorted({s.family for s in train_edge}),
        held_validation_families=sorted(VALIDATION_FAMILIES),
        held_truth_count=sum(len(s.truth) for s in validation),
        training_windows=len(x), geometry_repeat=GEOMETRY_REPEAT,
        edge_repeat=EDGE_REPEAT, fixed_thresholds={"entry": THRESHOLD,
                                                  "exit": THRESHOLD},
        refractory_ms=400,
        baseline=comparison, candidate=candidate,
        original_gate=ORIGINAL_GATE, held_family_gate=HELD_FAMILY_GATE,
        last_losses=last_losses, development_passed=passed,
        evaluation_stage="consumed_family_disjoint_synthetic_development",
        independent_real_school_evidence=False,
        holdout_evidence_unopened=True,
        real_precision_recall_claim_allowed=False,
        production_action="none_keep_P065",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n",
                      encoding="utf-8", newline="\n")
    print("role-pooled development", candidate, "baseline", comparison,
          "passed", passed, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--model-stem", type=Path, required=True)
    args = parser.parse_args()
    run(args.result, args.model_stem)
