"""Compact camera-local 12x16 flow head for physical doorway transfers.

Only source-bound consumed RGB can train or select this challenger. Reuse the
frozen original 8x8 convolution weights, but preserve more location detail
with 3x4 final spatial pooling. A fresh independent source is bound by its
precommitted plan hash, never opened before both heads and thresholds freeze.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer import (
    exit_head, motion_tape, spatial_tape, temporal_net,
    two_way_crowd_fit, two_way_crowd_gate, two_way_gate,
)


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
CACHE = ROOT / "pipeline/passage/experiment/local_motion_transfer/output"
MODEL_DIR = Path(__file__).resolve().parent
FINE_GRID = spatial_tape.FINE_GRID
SEED = 20261110
EPOCHS = 65
LEARNING_RATE = .0008
BATCH = 48
THRESHOLDS = (.35, .50, .65, .80, .90, .95)
MIN_DEVELOPMENT_TP = 90
MAX_DEVELOPMENT_FP = 2

CONSUMED = (*two_way_crowd_fit.OLD_TAPES,
            ("local-motion-two-way-source-freeze-20261110.json", "two-way-motion-v1"),
            ("local-motion-two-way-successor-source-freeze-20261110.json",
             "two-way-successor-motion-v1"),
            ("local-motion-count-stream-source-freeze-20261110.json",
             "count-stream-fresh-tape-v1"),
            ("quiet-burst-physical-source-20261110.json", "quiet-burst-heldout-v1"))


@dataclass
class FineScene:
    family: str
    arm: str
    source_sha256: str
    fps: float
    truth: list[dict]
    window: np.ndarray
    times: np.ndarray
    targets: np.ndarray


def make_fine_windows(flow: np.ndarray, fps: float, truth: list[dict]):
    """Identical causal clock and label policy as frozen 8x8 head."""
    if (flow.ndim != 5 or flow.shape[1:] != (2, *FINE_GRID, 6)
        or fps < 10 or len(flow) <= temporal_net.WINDOW):
        raise ValueError("expected complete 12x16 synchronized motion source")
    w = temporal_net.WINDOW
    # Keep source-time ordering, including the original 16-tick delayed credit.
    windows = np.asarray([
        np.log1p(np.clip(flow[end-w+1:end+1], 0, 32))
        .transpose(1, 4, 0, 2, 3).reshape(12, w, *FINE_GRID)
        for end in range(w-1, len(flow))
    ], dtype=np.float32)
    times = np.arange(w-1, len(flow), dtype=np.float64)
    times = (times-temporal_net.DECISION_DELAY_FRAMES)*1000./fps
    targets = np.asarray([
        any(row["direction"] == "entry"
            and abs(float(row["timestamp_ms"])-tick)
                <= temporal_net.TRAIN_TARGET_RADIUS_MS for row in truth)
        for tick in times
    ], dtype=np.float32)
    return windows, times, targets


class FineMotionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(12, 12, (5, 3, 3), padding=(2, 1, 1)),
            nn.GELU(),
            nn.Conv3d(12, 16, (5, 3, 3), padding=(2, 1, 1)),
            nn.GELU(),
            nn.AdaptiveAvgPool3d((4, 3, 4)),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(16*4*3*4, 32), nn.GELU(),
            nn.Dropout(p=.25), nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.classifier(self.encoder(x)).squeeze(-1)


def read_fine_scenes(source_path: Path, coarse_dir: Path, fine_dir: Path):
    """Bind every fine feature to old motion fields and the sealed source RGB."""
    raw = source_path.read_bytes()
    source = json.loads(raw)
    coarse_manifest = coarse_dir / "manifest.json"
    meta_path = fine_dir / "manifest.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if (source.get("kind") != "synthetic_doorway_flow_source_freeze_v1"
        or meta.get("kind") != "camera_local_spatial_flow_tape_v1"
        or meta.get("source_sha256") != sha256(raw).hexdigest()
        or meta.get("original_tape_manifest_sha256") != motion_tape.digest(coarse_manifest)
        or meta.get("new_extractor_sha256") != motion_tape.digest(Path(spatial_tape.__file__))
        or meta.get("original_extractor_sha256") != motion_tape.digest(Path(motion_tape.__file__))
        or meta.get("grid") != list(FINE_GRID)):
        raise ValueError("12x16 flow tape is not bound to the frozen original RGB")
    groups = {g["name"]: g for g in source["groups"] if g["split"] == meta["split"]}
    expected = {(g, arm) for g in groups for arm in ("positive", "control")}
    records = {(r["family"], r["arm"]): r for r in meta["records"]}
    if len(records) != len(meta["records"]) or set(records) != expected:
        raise ValueError("missing or duplicated paired source in fine tape")
    scenes = []
    for key in sorted(records):
        record = records[key]
        original = groups[key[0]]["arms"][key[1]]
        path = fine_dir / record["file"]
        if (motion_tape.digest(path) != record["sha256"]
            or record["rgb_sha256"] != original["frames_sha256"]
            or original["source_frames"] != record["frames"]):
            raise AssertionError("fine motion or source RGB hashes changed")
        truth = original.get("truth_events")
        if truth is None:
            truth = [original["truth"]] if original["truth"] else []
        with np.load(path, allow_pickle=False) as archive:
            flow = archive["flow"]
        if len(flow) != record["frames"]:
            raise ValueError("fine source clock is incomplete")
        x, times, targets = make_fine_windows(flow, float(original["fps"]), truth)
        scenes.append(FineScene(key[0], key[1], meta["source_sha256"],
                                float(original["fps"]), truth, x, times, targets))
    return scenes


def predict(model: FineMotionNet, scene: FineScene, device: torch.device):
    model.eval()
    with torch.inference_mode():
        x = torch.from_numpy(scene.window).to(device)
        return np.concatenate([torch.sigmoid(model(batch)).cpu().numpy()
                               for batch in x.split(64)])


def event_counts(scored, entry_threshold: float, exit_threshold: float):
    result = dict(tp=0, fp=0, fn=0)
    for scene, scores in scored:
        events = two_way_gate.settled_two_way_events(
            scene.times, scores["entry"], scores["exit"], scene.fps,
            entry_threshold=entry_threshold, exit_threshold=exit_threshold)
        credit = credit_events(events, scene.truth)
        for key in result:
            result[key] += credit[key]
    return result


def fit(reserved_plan: Path, model_stem: Path, receipt_path: Path):
    outputs = {direction: model_stem.with_name(f"{model_stem.name}-{direction}.pt")
               for direction in ("entry", "exit")}
    meta_path = model_stem.with_suffix(".json")
    if (receipt_path.exists() or meta_path.exists()
        or any(path.exists() for path in outputs.values())):
        raise FileExistsError("the spatial model freeze may not be replaced")
    frozen_bytes = reserved_plan.read_bytes()
    future = json.loads(frozen_bytes)
    if (future.get("kind") != "independent_quiet_burst_physical_source_plan_v1"
        or len(future["cases"]) != 6
        or future.get("training_or_threshold_selection_allowed") is not False
        or future.get("predeclared_gate") != {"min_tp": 14, "max_fp": 0}):
        raise ValueError("six untouched precommitted physical families required")
    scenes = []
    input_receipts = []
    for source, cache in CONSUMED:
        coarse = CACHE / cache
        fine = CACHE / f"fine-{cache}"
        if cache == "quiet-burst-heldout-v1":
            fine = CACHE / "quiet-burst-spatial-12x16-v2"
        loaded = read_fine_scenes(RECEIPTS/source, coarse, fine)
        scenes.extend(loaded)
        input_receipts.append(dict(source_sha256=motion_tape.digest(RECEIPTS/source),
                                   coarse_manifest_sha256=motion_tape.digest(coarse/"manifest.json"),
                                   fine_manifest_sha256=motion_tape.digest(fine/"manifest.json"),
                                   scenes=len(loaded)))
    # 64 initial single-scene arms, 48 earlier two-way crowd arms, and the
    # final 12 consumed quiet/burst arms are all intentionally retained.
    if len(scenes) != 124 or sum(len(s.truth) for s in scenes) != 118:
        raise ValueError("complete 124 consumed training/control scenes required")
    # A small crowd repeat emphasizes nearby people without discarding old
    # simple-entry preservation controls or mutating the original source tapes.
    training = scenes + scenes[64:]
    print(f"loaded {len(scenes)} consumed scenes, {len(training)} training instances; "
          f"{sum(len(scene.window) for scene in training)} causal windows", flush=True)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = two_way_crowd_gate._load_frozen_models(
        MODEL_DIR / "crowd-refit-v1",
        RECEIPTS / "local-motion-two-way-successor-plan-20261110.json", device)
    x = torch.from_numpy(np.concatenate([s.window for s in training])).to(device)
    models = {}
    for direction, path in outputs.items():
        torch.manual_seed(SEED + (1 if direction == "exit" else 0))
        model = FineMotionNet().to(device)
        old_state = base[direction]["model"].state_dict()
        model.encoder[0].load_state_dict(dict(weight=old_state["encoder.0.weight"],
                                              bias=old_state["encoder.0.bias"]))
        model.encoder[2].load_state_dict(dict(weight=old_state["encoder.2.weight"],
                                              bias=old_state["encoder.2.bias"]))
        y = torch.from_numpy(np.concatenate([
            scene.targets if direction == "entry" else
            exit_head.exit_targets(scene.times, scene.truth) for scene in training
        ])).to(device)
        positive = float(y.sum().item())
        if not 0 < positive < len(y):
            raise ValueError("both physical positive and negative windows required")
        weight = min(8., max(1., (len(y) - positive)/positive))
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight,device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                      weight_decay=.001)
        for epoch in range(EPOCHS):
            model.train()
            permutation = torch.randperm(len(x), device=device)
            for idx in permutation.split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x[idx]), y[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
            if (epoch+1) % 15 == 0 or epoch+1 == EPOCHS:
                print(f"{direction} epoch {epoch+1}/{EPOCHS}: {loss.item():.4f}", flush=True)
        models[direction] = model.eval()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({name: tensor.detach().cpu()
                    for name, tensor in model.state_dict().items()}, path)
        print(f"frozen {direction}: {motion_tape.digest(path)}", flush=True)
    scored = [(scene, {direction: predict(model, scene, device)
                       for direction, model in models.items()}) for scene in scenes]
    choices = []
    for a in THRESHOLDS:
        for b in THRESHOLDS:
            counts = event_counts(scored, a, b)
            old_counts = event_counts(scored[:64], a, b)
            crowd_counts = event_counts(scored[64:], a, b)
            choices.append(dict(entry=a, exit=b, counts=counts,
                                single_scene_counts=old_counts,
                                crowd_counts=crowd_counts))
    eligible = [row for row in choices
                if row["counts"]["tp"] >= MIN_DEVELOPMENT_TP
                and row["counts"]["fp"] <= MAX_DEVELOPMENT_FP]
    chosen = max(eligible, key=lambda row: (
        row["counts"]["tp"], -row["counts"]["fp"],
        row["crowd_counts"]["tp"], row["entry"], row["exit"]
    )) if eligible else None
    meta = dict(kind="frozen_spatial_fine_motion_heads_v1",
                reserved_plan_sha256=sha256(frozen_bytes).hexdigest(),
                fit_code_sha256=motion_tape.digest(Path(__file__)),
                feature_code_sha256=motion_tape.digest(Path(spatial_tape.__file__)),
                original_encoder_code_sha256=motion_tape.digest(Path(temporal_net.__file__)),
                baseline_model_sha256s={d: row["model_sha256"] for d, row in base.items()},
                source_tapes=input_receipts,
                architecture="Original 3D convolutions, 3x4 rather than 2x2 spatial pooled map",
                trained_on_consumed_scenes=len(scenes),
                training_instances=len(training),
                selected_thresholds=({"entry": chosen["entry"], "exit": chosen["exit"]}
                                     if chosen else None),
                model_sha256s={d: motion_tape.digest(path) for d, path in outputs.items()},
                development_passed=chosen is not None,
                holdout_opened=False,
                production_action="none_keep_P065")
    meta_path.write_text(json.dumps(meta, sort_keys=True, indent=2)+"\n",encoding="utf-8")
    receipt = dict(kind="source_bound_spatial_motion_consumed_development_v1",
                   model_sha256s=meta["model_sha256s"],
                   reserved_plan_sha256=meta["reserved_plan_sha256"],
                   threshold_trials=choices, selected=chosen,
                   development_passed=chosen is not None,
                   evaluation="consumed_synthetic_sources_only",
                   holdout_opened=False, production_action="none_keep_P065")
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, sort_keys=True, indent=2)+"\n",encoding="utf-8")
    print(f"consumed threshold selection: {chosen}", flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserved-plan", required=True, type=Path)
    parser.add_argument("--model-stem", required=True, type=Path)
    parser.add_argument("--development", required=True, type=Path)
    args = parser.parse_args()
    fit(args.reserved_plan, args.model_stem, args.development)


if __name__ == "__main__":
    main()
