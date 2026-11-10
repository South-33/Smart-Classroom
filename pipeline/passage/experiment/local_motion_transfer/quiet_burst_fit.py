"""Probe sparse/occluded RGB-motion training without changing the deployed path.

The only additional training signal comes from already consumed, hash-bound
synthetic optical flow. Insert stationary RGB-equivalent holds and independent
brief flow bursts from fully negative rendered scenes. Event times shift with
the hold; they never feed the model. The independent Blender cohort is not
read until both weights and decision thresholds have been frozen.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer import (
    count_stream_head, exit_head, motion_tape, temporal_net,
    two_way_crowd_fit, two_way_crowd_gate, two_way_gate,
)


ROOT = Path(__file__).resolve().parents[4]
BENCH = ROOT / "pipeline/passage/benchmark/receipts"
CACHE = ROOT / "pipeline/passage/experiment/local_motion_transfer/output"
MODEL_DIR = Path(__file__).resolve().parent
RESERVED_PLAN_KIND = "independent_quiet_burst_physical_source_plan_v1"
OLD = two_way_crowd_fit.OLD_TAPES
CROWDS = (*count_stream_head.CONSUMED,
          ("local-motion-count-stream-source-freeze-20261110.json",
           "count-stream-fresh-tape-v1",
           "9f0d7d1d65725a75bb9698af453f2b3504a0a2fbbf4c280b9f662508de30b3d6"))
EPOCHS = 34
LEARNING_RATE = .0004
BATCH = 80
SEED = 20261110
ENTRY_THRESHOLDS = (.75, .80, .85, .90, .95)
EXIT_THRESHOLDS = (.35, .45, .55, .65, .75)
MIN_DEVELOPMENT_TP = 90
MAX_DEVELOPMENT_FP = 1


def _source_bound_scenes():
    items = []
    old = []
    for source_name, cache_name in OLD:
        folder = CACHE / cache_name
        scenes = temporal_net.load_scenes([(BENCH / source_name, folder)])
        records = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["records"]
        if len(scenes) != len(records):
            raise AssertionError("missing consumed single-person records")
        for scene, record in zip(scenes, records, strict=True):
            if (scene.family, scene.arm) != (record["family"], record["arm"]):
                raise AssertionError("single-person scene order changed")
            with np.load(folder / record["file"], allow_pickle=False) as data:
                flow = data["flow"]
            old.append((scene, flow))
    if len(old) != 64:
        raise ValueError("the 64 preconsumed preservation sources are incomplete")
    items.extend(old)
    for source, cache, frozen_hash in CROWDS:
        scenes = count_stream_head.load_consumed(source, cache, frozen_hash)
        folder = CACHE / cache
        records = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["records"]
        if len(scenes) != len(records):
            raise AssertionError("crowd scene count differs from frozen tape")
        for scene, record in zip(scenes, records, strict=True):
            if (scene.family, scene.arm) != (record["family"], record["arm"]):
                raise AssertionError("crowd source order changed")
            with np.load(folder / record["file"], allow_pickle=False) as data:
                flow = data["flow"]
            items.append((scene, flow))
    if len(items) != 112 or sum(len(s.truth) for s, _ in items) != 102:
        raise ValueError("all consumed source-bound physical transfers required")
    return items


def augmented_scene(scene: temporal_net.Scene, flow: np.ndarray,
                    negative_donors: list[np.ndarray], *, variant: int = 0):
    """Deterministic source-time augmentation; matched arms share burst policy."""
    seed = int(sha256(f"{scene.source_sha256}:{scene.family}:{variant}".encode()).hexdigest()[:15], 16)
    rng = np.random.default_rng(seed)
    fps = scene.fps
    pre = int(rng.integers(38, 85))  # 2.5-5.6 quiet seconds before the source
    post = int(rng.integers(30, 78))
    padded = np.zeros((pre+len(flow)+post, *flow.shape[1:]), dtype=flow.dtype)
    padded[pre:pre+len(flow)] = flow
    # A no-crossing donor contributes an independent, brief, sometimes strong
    # same-camera burst. Its source label is never used as a model feature.
    for j in range(2):
        donor = negative_donors[int(rng.integers(len(negative_donors)))]
        count = int(rng.integers(5, 12))
        source_start = int(rng.integers(1, len(donor)-count))
        camera = int(rng.integers(0, 2))
        regions = (
            max(1, pre//2),
            max(1, pre+int(rng.integers(len(flow)//3, max(len(flow)//3+1, len(flow)*2//3)))),
            min(len(padded)-count-1, pre+len(flow)+post//2),
        )
        region = regions[0] if j == 0 else regions[int(rng.integers(1, 3))]
        region = min(region, len(padded)-count)
        strength = float(rng.choice((2., 3., 5., 7.)))
        burst = donor[source_start:source_start+count, camera].copy()
        # Motion fraction is a bounded fraction, not pixel displacement.
        # Scaling it above one creates an impossible synthetic shortcut.
        burst[..., :5] = np.clip(burst[..., :5]*strength, 0., 32.)
        padded[region:region+count, camera] = np.maximum(
            padded[region:region+count, camera], burst)
    # The extra prefix shifts the physical event timestamps exactly. No truth
    # or timestamp is ever encoded in the model input or donor selection.
    shift_ms = pre*1000./fps
    truth = [dict(row, timestamp_ms=row["timestamp_ms"]+shift_ms)
             for row in scene.truth]
    windows, times, labels = temporal_net.make_windows(padded, fps, truth)
    return temporal_net.Scene(scene.family, scene.arm, scene.source_sha256,
                              "synthetic_augmented_consumed", fps, truth,
                              windows, times, labels)


def _evaluate(scored, thresholds):
    reports = []
    for entry_threshold in thresholds["entry"]:
        for exit_threshold in thresholds["exit"]:
            totals = dict(tp=0, fp=0, fn=0)
            for scene, predictions in scored:
                events = two_way_gate.settled_two_way_events(
                    scene.times, predictions["entry"], predictions["exit"],
                    scene.fps, entry_threshold=entry_threshold,
                    exit_threshold=exit_threshold)
                credit = credit_events(events, scene.truth)
                for name in totals:
                    totals[name] += credit[name]
            reports.append(dict(entry_threshold=entry_threshold,
                                exit_threshold=exit_threshold, counts=totals))
    return reports


def fit(reserved_plan: Path, output_stem: Path, development_path: Path):
    model_paths = {d: output_stem.with_name(f"{output_stem.name}-{d}.pt")
                   for d in ("entry", "exit")}
    metadata_path = output_stem.with_suffix(".json")
    if (development_path.exists() or metadata_path.exists() or
        any(p.exists() for p in model_paths.values())):
        raise FileExistsError("refit results are immutable")
    raw_plan = reserved_plan.read_bytes()
    frozen = json.loads(raw_plan)
    if (frozen.get("kind") != RESERVED_PLAN_KIND or
        len(frozen["cases"]) != 6 or
        frozen.get("training_or_threshold_selection_allowed") is not False or
        frozen.get("predeclared_gate") != dict(min_tp=14, max_fp=0)):
        raise ValueError("valid uninspected physical holdout plan required")
    source = _source_bound_scenes()
    donors = [flow for scene, flow in source if not scene.truth]
    if len(donors) < 12:
        raise ValueError("no-crossing donor sources incomplete")
    augmented = [augmented_scene(scene, flow, donors)
                 for scene, flow in source]
    # Repeat physically crowded augmented scenes to avoid 64 original simple
    # events dominating rare multi-person camera-flow interference.
    crowded_augmented = augmented[64:]
    train_scenes = [scene for scene, _ in source] + augmented + crowded_augmented
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline = two_way_crowd_gate._load_frozen_models(
        MODEL_DIR/"crowd-refit-v1",
        BENCH/"local-motion-two-way-successor-plan-20261110.json", device)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    x = torch.from_numpy(np.concatenate([scene.window for scene in train_scenes])).to(device)
    print(f"training with {len(source)} unique consumed scenes and "
          f"{len(train_scenes)-len(source)} quiet/burst synthetic variants "
          f"({len(x)} windows)", flush=True)
    models = {}
    for direction in ("entry", "exit"):
        model = baseline[direction]["model"]
        y = torch.from_numpy(np.concatenate([
            scene.targets if direction == "entry" else
            exit_head.exit_targets(scene.times, scene.truth)
            for scene in train_scenes
        ])).to(device)
        count = float(y.sum().item())
        weight = min(8., max(1., (len(y)-count)/max(count, 1.)))
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight,device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                      weight_decay=.001)
        for epoch in range(EPOCHS):
            model.train()
            permutation = torch.randperm(len(x), device=device)
            for indices in permutation.split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x[indices]), y[indices])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
            if (epoch+1) % 10 == 0 or epoch+1 == EPOCHS:
                print(f"{direction} epoch {epoch+1}/{EPOCHS} loss {loss.item():.5f}",flush=True)
        models[direction] = model.eval()
        model_paths[direction].parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
                   model_paths[direction])
        print(f"saved {direction} frozen candidate", flush=True)
    def scored(scenes):
        return [(scene, {d: temporal_net.probabilities(models[d], scene, device)
                         for d in models}) for scene in scenes]
    original_scores = scored([scene for scene, _ in source])
    altered_scores = scored(augmented)
    thresholds = dict(entry=ENTRY_THRESHOLDS, exit=EXIT_THRESHOLDS)
    original_trials = _evaluate(original_scores, thresholds)
    augmented_trials = _evaluate(altered_scores, thresholds)
    merged = [{**row, "augmented": a["counts"]}
              for row, a in zip(original_trials, augmented_trials, strict=True)]
    eligible = [row for row in merged
                if row["counts"]["fp"] <= MAX_DEVELOPMENT_FP
                and row["counts"]["tp"] >= MIN_DEVELOPMENT_TP
                and row["augmented"]["fp"] <= MAX_DEVELOPMENT_FP]
    chosen = max(eligible, key=lambda row: (
        row["counts"]["tp"], row["augmented"]["tp"],
        -row["counts"]["fp"], row["entry_threshold"], row["exit_threshold"]
    )) if eligible else None
    model_sha = {d: motion_tape.digest(path) for d, path in model_paths.items()}
    metadata = dict(kind="quiet_burst_source_bound_refit_v1",
                    reserved_plan_sha256=sha256(raw_plan).hexdigest(),
                    consumed_source_sha256s=[item[2] for item in CROWDS],
                    model_sha256s=model_sha,
                    code_sha256=motion_tape.digest(Path(__file__)),
                    architecture_sha256=motion_tape.digest(Path(temporal_net.__file__)),
                    original_head_sha256s={d: baseline[d]["model_sha256"]
                                           for d in baseline},
                    training_unique_scenes=len(source),
                    training_augmented_variants=len(train_scenes)-len(source),
                    development_gate=dict(min_tp=MIN_DEVELOPMENT_TP,
                                          max_fp=MAX_DEVELOPMENT_FP),
                    selected_thresholds=(dict(entry=chosen["entry_threshold"],
                                              exit=chosen["exit_threshold"])
                                         if chosen else None),
                    development_passed=chosen is not None,
                    independent_rgb_opened=False,
                    production_action="none_keep_P065")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True)+"\n",encoding="utf-8")
    report = dict(kind="quiet_burst_consumed_development_v1",
                  model_sha256s=model_sha, reserved_plan_sha256=metadata["reserved_plan_sha256"],
                  scored_on="consumed_synthetic_only", threshold_grid=merged,
                  selected=chosen, development_passed=chosen is not None,
                  real_school_claim_allowed=False,
                  production_action="none_keep_P065")
    development_path.parent.mkdir(parents=True, exist_ok=True)
    development_path.write_text(json.dumps(report, indent=2, sort_keys=True)+"\n",encoding="utf-8")
    print(f"development selection: {chosen}",flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserved-plan", type=Path, required=True)
    parser.add_argument("--model-stem", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    args = parser.parse_args()
    fit(args.reserved_plan, args.model_stem, args.development)


if __name__ == "__main__":
    main()
