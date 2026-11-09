"""Synthetic causal RGB-motion event head, independent of person detections.

Flow is computed once per source pair and bound to RGB hashes. A compact
spatiotemporal head predicts physical entry time from prior per-camera flow;
it sees no actor identity, mask or cross-camera match. Reserved families may
only be opened after a development gate and committed model freeze.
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
from pipeline.passage.experiment.local_motion_transfer import motion_tape

digest = motion_tape.digest


WINDOW = 32                     # 2.13 s at 15 FPS
DECISION_DELAY_FRAMES = 16      # 1.07 s, no future input at decision time
TRAIN_TARGET_RADIUS_MS = 200.0
REFRACTORY_MS = 1400.0
MIN_ACTIVE_FRAMES = 2           # reject isolated one-frame probability spikes
MIN_QUIET_FRAMES = 2            # close and timestamp the completed score episode
EPOCHS = 65
LEARNING_RATE = 0.0015
BATCH = 64
SEED = 20261109
THRESHOLDS = (0.35, 0.50, 0.65, 0.80, 0.90, 0.96)


@dataclass
class Scene:
    family: str
    arm: str
    source_sha256: str
    split: str
    fps: float
    truth: list[dict]
    window: np.ndarray
    times: np.ndarray
    targets: np.ndarray


def make_windows(flow: np.ndarray, fps: float, truth: list[dict]):
    """Build decision windows from past flow only; source time is never a feature."""
    if flow.ndim != 5 or flow.shape[1:] != (2, 8, 8, 6) or fps < 10:
        raise ValueError("invalid synchronized source motion tape")
    if len(flow) < WINDOW + 1:
        raise ValueError("not enough source frames for a causal decision")
    windows = []
    times = []
    for end in range(WINDOW - 1, len(flow)):
        # Input channel ordering is fixed: outside then inside, six signed
        # physical optical-flow channels per camera, never a person identity.
        sub = np.log1p(np.clip(flow[end - WINDOW + 1:end + 1], 0, 32))
        windows.append(sub.transpose(1, 4, 0, 2, 3).reshape(12, WINDOW, 8, 8))
        times.append((end - DECISION_DELAY_FRAMES) * 1000.0 / fps)
    clock = np.asarray(times, dtype=np.float64)
    labels = np.asarray([
        any(row["direction"] == "entry"
            and abs(float(row["timestamp_ms"]) - tick) <= TRAIN_TARGET_RADIUS_MS
            for row in truth)
        for tick in clock
    ], dtype=np.float32)
    return np.asarray(windows, dtype=np.float32), clock, labels


class CausalMotionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(12, 12, (5, 3, 3), padding=(2, 1, 1)),
            nn.GELU(),
            nn.Conv3d(12, 16, (5, 3, 3), padding=(2, 1, 1)),
            nn.GELU(),
            nn.AdaptiveAvgPool3d((4, 2, 2)),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(16 * 4 * 2 * 2, 32), nn.GELU(),
            nn.Dropout(p=.25), nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.classifier(self.encoder(x)).squeeze(-1)


def load_scenes(pairs: list[tuple[Path, Path]]) -> list[Scene]:
    scenes = []
    seen = set()
    for source_path, cache_dir in pairs:
        raw = source_path.read_bytes()
        source = json.loads(raw)
        source_sha = sha256(raw).hexdigest()
        meta = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
        if meta.get("kind") != "causal_camera_local_rgb_motion_tape_v1" or (
            meta["source_sha256"] != source_sha
        ):
            raise ValueError("motion cache not bound to source freeze")
        if meta.get("feature_code_sha256") != digest(Path(motion_tape.__file__)):
            raise ValueError("optical-flow feature code changed after caching")
        groups = {item["name"]: item for item in source["groups"]}
        expected = {(item["name"], arm) for item in source["groups"]
                    if item["split"] == meta["split"]
                    for arm in ("positive", "control")}
        observed = set()
        for record in meta["records"]:
            name, arm = record["family"], record["arm"]
            key = name, arm
            if key in seen or name not in groups or arm not in ("positive", "control"):
                raise ValueError("duplicate or unknown source scene")
            seen.add(key)
            observed.add(key)
            group = groups[name]
            if group["split"] != meta["split"]:
                raise ValueError("motion cache crossed frozen training/holdout split")
            bound = group["arms"][arm]
            if bound["frames_sha256"] != record["rgb_sha256"]:
                raise ValueError("motion cache RGB hash disagrees with frozen camera")
            file = cache_dir / record["file"]
            if digest(file) != record["sha256"]:
                raise AssertionError("motion artifact changed")
            with np.load(file, allow_pickle=False) as archive:
                flow = archive["flow"]
            if len(flow) != bound["source_frames"]:
                raise AssertionError("motion frames differ from frozen source")
            truth = [bound["truth"]] if bound["truth"] else []
            x, times, targets = make_windows(flow, bound["fps"], truth)
            scenes.append(Scene(name, arm, source_sha, group["split"],
                                bound["fps"], truth, x, times, targets))
        if expected != observed:
            raise ValueError("incomplete physical positive/control pair cache")
    return scenes


def train(scenes: list[Scene], device: torch.device) -> CausalMotionNet:
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    x = torch.from_numpy(np.concatenate([s.window for s in scenes])).to(device)
    y = torch.from_numpy(np.concatenate([s.targets for s in scenes])).to(device)
    positive = int(y.sum().item())
    if positive == 0 or positive == len(y):
        raise ValueError("training requires physical positives and negative controls")
    weight = min(8.0, max(1.0, (len(y) - positive) / max(positive, 1)))
    model = CausalMotionNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=.001)
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(weight, device=device),
    )
    for epoch in range(EPOCHS):
        model.train()
        indices = torch.randperm(len(x), device=device)
        for batch in indices.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            output = model(x[batch])
            loss = loss_fn(output, y[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        if (epoch + 1) % 20 == 0 or epoch + 1 == EPOCHS:
            print(f"epoch {epoch + 1}/{EPOCHS} loss {loss.item():.4f}", flush=True)
    return model


def probabilities(model: CausalMotionNet, scene: Scene, device: torch.device):
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(scene.window).to(device))
    return torch.sigmoid(pred).detach().cpu().numpy()


def emit(times: np.ndarray, scores: np.ndarray, threshold: float,
         *, fps: float) -> list[dict]:
    """Causally settle sustained event evidence, not its premature first peak.

    A posterior episode is *not* a physical crossing on first activation.
    Require two high source ticks, then two quiet ticks; timestamp the last
    supported source tick and report the actual later emission time. Neither
    the actor truth nor any camera identity is used to choose this timestamp.
    No event is flushed from an unfinished episode at end-of-clip.
    """
    if len(times) != len(scores) or fps < 10:
        raise ValueError("scores must follow the source clock at >=10 FPS")
    events = []
    active_count = 0
    quiet_count = 0
    last_active_ms = None
    for tick, score in zip(times, scores, strict=True):
        if score >= threshold:
            active_count += 1
            quiet_count = 0
            last_active_ms = float(tick)
            continue
        if not active_count:
            continue
        quiet_count += 1
        if quiet_count < MIN_QUIET_FRAMES:
            continue
        if active_count >= MIN_ACTIVE_FRAMES and (
            not events or last_active_ms - events[-1]["timestamp_ms"] > REFRACTORY_MS
        ):
            events.append({"direction": "entry",
                           "timestamp_ms": round(last_active_ms, 6),
                           "emitted_ms": round(float(tick +
                               DECISION_DELAY_FRAMES * 1000 / fps), 6)})
        active_count = 0
        quiet_count = 0
        last_active_ms = None
    return events


def evaluate(scored: list[tuple[Scene, np.ndarray]], threshold: float) -> dict:
    totals = dict(tp=0, fp=0, fn=0)
    rows = []
    for scene, scores in scored:
        events = emit(scene.times, scores, threshold, fps=scene.fps)
        credit = credit_events(events, scene.truth)
        for key in totals:
            totals[key] += credit[key]
        rows.append(dict(family=scene.family, arm=scene.arm,
                         source_sha256=scene.source_sha256,
                         times_ms=[round(float(x), 6) for x in scene.times],
                         scores=[round(float(x), 6) for x in scores],
                         events=events, credit=credit))
    return dict(counts=totals, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tape", nargs=2, action="append", metavar=("SOURCE", "CACHE"),
                        required=True)
    parser.add_argument("--new-source", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--development", type=Path)
    parser.add_argument("--mode", required=True, choices=("develop", "fit", "holdout"))
    args = parser.parse_args()
    if args.result.exists():
        parser.error("results are immutable")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    new_hash = digest(args.new_source)
    current_hash = digest(Path(__file__))
    input_tapes = [(Path(a), Path(b)) for a, b in args.tape]
    scenes = load_scenes(input_tapes)
    tape_hashes = sorted(digest(cache / "manifest.json") for _, cache in input_tapes)
    new_train = [s for s in scenes if s.source_sha256 == new_hash and s.split == "train"]
    new_test = [s for s in scenes if s.source_sha256 == new_hash and s.split == "holdout"]
    consumed = [s for s in scenes if s.source_sha256 != new_hash]
    if args.mode in ("develop", "fit") and new_test:
        parser.error("reserved holdout tape must not be loaded during development")
    if len({s.family for s in new_train}) != 6 or len({s.family for s in consumed}) < 6:
        parser.error("new train six physical pairs and consumed training sources required")

    if args.mode == "develop":
        scored = []
        for family in sorted({s.family for s in new_train}):
            fit = consumed + [s for s in new_train if s.family != family]
            test = [s for s in new_train if s.family == family]
            print(f"left-out family {family} ({len(fit)} train scenes)", flush=True)
            fitted = train(fit, device)
            scored.extend((scene, probabilities(fitted, scene, device)) for scene in test)
        policies = []
        for threshold in THRESHOLDS:
            result = evaluate(scored, threshold)
            policies.append(dict(threshold=threshold, counts=result["counts"]))
        eligible = [p for p in policies if p["counts"]["tp"] > 0]
        selected = min(eligible, key=lambda p: (
            p["counts"]["fp"], -p["counts"]["tp"], p["threshold"],
        )) if eligible else None
        result = dict(kind="causal_rgb_motion_temporal_development_v1",
                      source_sha256=new_hash, candidate_sha256=current_hash,
                      input_tape_manifest_hashes=tape_hashes,
                      counts=selected["counts"] if selected else None,
                      chosen_threshold=selected["threshold"] if selected else None,
                      policies=policies, fold_scene_scores=[
                          {"family": scene.family, "arm": scene.arm,
                           "scores": [round(float(q), 6) for q in score]}
                          for scene, score in scored],
                      gate_passed=bool(selected and selected["counts"]["fp"] == 0
                                       and selected["counts"]["tp"] >= 4),
                      holdout_opened=False)
    else:
        if args.development is None or args.model is None:
            parser.error("fit/holdout requires development result and model path")
        dev = json.loads(args.development.read_text(encoding="utf-8"))
        if not dev.get("gate_passed") or dev["source_sha256"] != new_hash or (
            dev["candidate_sha256"] != current_hash
        ):
            parser.error("source/code changed or development gate failed")
        if args.mode == "fit":
            if args.model.exists():
                parser.error("model checkpoint exists")
            fitted = train(consumed + new_train, device)
            state = {key: val.detach().cpu() for key, val in fitted.state_dict().items()}
            torch.save(state, args.model)
            result = dict(kind="causal_rgb_motion_frozen_challenger_v1",
                          model_sha256=digest(args.model),
                          code_sha256=current_hash,
                          source_sha256=new_hash,
                          development_sha256=digest(args.development),
                          input_tape_manifest_hashes=tape_hashes,
                          threshold=dev["chosen_threshold"],
                          holdout_opened=False)
        else:
            if len({s.family for s in new_test}) != 4:
                parser.error("all four reserved physical families must be present")
            frozen = json.loads(args.model.with_suffix(".json").read_text(encoding="utf-8"))
            if frozen["model_sha256"] != digest(args.model) or (
                frozen["development_sha256"] != digest(args.development)
            ):
                parser.error("checkpoint does not match pre-holdout freeze")
            state = torch.load(args.model, map_location="cpu", weights_only=True)
            fitted = CausalMotionNet().to(device)
            fitted.load_state_dict(state)
            scored = [(scene, probabilities(fitted, scene, device)) for scene in new_test]
            report = evaluate(scored, dev["chosen_threshold"])
            result = dict(kind="causal_rgb_motion_heldout_event_credit_v1",
                          model_sha256=digest(args.model),
                          source_sha256=new_hash,
                          counts=report["counts"], rows=report["rows"],
                          development_sha256=digest(args.development),
                          reviewed_real_accuracy_claim_allowed=False)
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("fold_scene_scores", "policies", "rows")},
                     sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
