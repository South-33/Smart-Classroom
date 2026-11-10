"""Causal *camera-local* instance-motion information test on consumed worlds.

Each frame's synthetic one-hot visible-person masks are converted into an
UNORDERED set of visible-instance boxes. Mask actor indexes are discarded.
Greedy causal geometric association creates temporary tracklets separately on
each camera. A DeepSets-style event head is invariant to tracklet ordering and
never links tracks between cameras. Neither renderer actor identity nor real
footage can enter the model. This is an oracle-perception research test only.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer import (
    edge_camera_fit, fine_settlement, geometry_adaptive_fit,
    motion_tape, temporal_net,
)
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.rendered_observation import rendered_frame_set_sha256


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
RENDERS = motion_tape.RENDERS
ROLES = motion_tape.ROLES
OUT = ROOT / "pipeline/passage/experiment/local_motion_transfer/output"
SOURCES = (
    "geometry-occlusion-independent-source-20261110.json",
    "geometry-adaptive-successor-source-20261110.json",
    "camera-edge-training-source-20261110.json",
)
VALIDATION = frozenset((
    "geometry-occlusion-2026118107",
    "geometry-occlusion-2026118307",
    "edge-camera-2026119107",
))
WINDOW = temporal_net.WINDOW
MAX_TRACKS = 4
CHANNELS = 9
SEED = 20261213
EPOCHS = 55
LR = .00065
BATCH = 48
GATE = {"min_tp": 5, "max_fp": 0}


@dataclass
class LocalTrack:
    """One temporary *within-camera* geometric association, never a person ID."""

    last: int
    center: np.ndarray
    log_area: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    observations: dict[int, np.ndarray] = field(default_factory=dict)


def observation(mask: np.ndarray) -> np.ndarray | None:
    """Extract a visible box without reading renderer actor ownership."""
    yy, xx = np.nonzero(mask)
    if len(xx) < 18:
        return None
    x = float((xx.min() + xx.max()) / (2 * mask.shape[1]))
    y = float((yy.min() + yy.max()) / (2 * mask.shape[0]))
    width = float((xx.max() - xx.min() + 1) / mask.shape[1])
    height = float((yy.max() - yy.min() + 1) / mask.shape[0])
    log_area = float(np.log1p(len(xx)) / 10)
    return np.asarray((x, y, width, height, log_area), dtype=np.float32)


def associate_frame(tracks: list[LocalTrack], frame: int,
                    detections: list[np.ndarray]) -> None:
    """Past-only matching on one camera. No cross-camera associations."""
    live = [i for i, track in enumerate(tracks) if frame - track.last <= 4]
    matched = set()
    if live and detections:
        cost = np.zeros((len(live), len(detections)), np.float64)
        for i, index in enumerate(live):
            track = tracks[index]
            gap = frame - track.last
            predicted = track.center + gap * track.velocity
            for j, det in enumerate(detections):
                cost[i, j] = (np.linalg.norm((predicted - det[:2]) * [1, 1])
                              + .12 * abs(track.log_area - float(det[4])))
        # Few visible people per camera. Choose low-cost one-to-one pairs
        # directly, without a heavyweight assignment dependency.
        pairs = sorted((float(cost[i, j]), i, j)
                       for i in range(len(live))
                       for j in range(len(detections)))
        matched_tracks = set()
        for distance, i, j in pairs:
            if distance > .27:
                break
            if i in matched_tracks or j in matched:
                continue
            track = tracks[live[i]]
            det = detections[j]
            gap = frame - track.last
            velocity = (det[:2] - track.center) / gap
            d_log_area = (float(det[4]) - track.log_area) / gap
            track.observations[frame] = np.asarray([
                1., *det, *(velocity * 10), d_log_area * 10,
            ], dtype=np.float32)
            track.velocity = .6 * track.velocity + .4 * velocity
            track.center = det[:2].copy()
            track.log_area = float(det[4])
            track.last = frame
            matched_tracks.add(i)
            matched.add(j)
    for j, det in enumerate(detections):
        if j in matched:
            continue
        track = LocalTrack(frame, det[:2].copy(), float(det[4]))
        track.observations[frame] = np.asarray([
            1., *det, 0., 0., 0.,
        ], dtype=np.float32)
        tracks.append(track)


def encode_tracklets(tracks_by_camera: list[list[LocalTrack]], frames: int) -> np.ndarray:
    """Make chronological windows from past-only temporary tracks."""
    if len(tracks_by_camera) != 2 or frames <= WINDOW:
        raise ValueError("expected paired source clock and 32-tick history")
    tensor = np.zeros((frames - WINDOW + 1, 2, MAX_TRACKS,
                       CHANNELS, WINDOW), dtype=np.float32)
    for end in range(WINDOW - 1, frames):
        first = end - WINDOW + 1
        for camera, tracks in enumerate(tracks_by_camera):
            eligible = []
            for track in tracks:
                ticks = [t for t in track.observations if first <= t <= end]
                if ticks:
                    eligible.append((len(ticks), ticks[-1], track))
            # Rank by evidence observed *up to end*, not global lifespan.
            eligible.sort(key=lambda item: (-item[0], -item[1],
                                            float(item[2].center[0]),
                                            float(item[2].center[1])))
            for slot, (_, _, track) in enumerate(eligible[:MAX_TRACKS]):
                for tick, value in track.observations.items():
                    if first <= tick <= end:
                        tensor[end - WINDOW + 1, camera, slot, :, tick-first] = value
    return tensor


def source_rows() -> tuple[dict, list]:
    records, dependencies = {}, []
    for name in SOURCES:
        path = RECEIPTS / name
        source = json.loads(path.read_bytes())
        if source.get("kind") != "synthetic_doorway_flow_source_freeze_v1":
            raise ValueError("unsupported immutable synthetic source")
        dependencies.append({"source": name, "sha256": motion_tape.digest(path)})
        for group in source["groups"]:
            for arm in ("positive", "control"):
                key = (group["name"], arm)
                if key in records:
                    raise ValueError("duplicate synthetic physical source")
                records[key] = group["arms"][arm]
    if (len(records) != 24 or len({key[0] for key in records}) != 12
        or sum(len(bound["truth_events"]) for bound in records.values()) != 30):
        raise ValueError("expected 12 complete consumed physical pairs")
    return records, dependencies


def scene_features(family: str, arm: str, bound: dict) -> tuple[np.ndarray, dict]:
    folder = RENDERS / bound["scene"]
    manifest_path = folder / "render-manifest.json"
    if motion_tape.digest(manifest_path) != bound["manifest_sha256"]:
        raise AssertionError("visible-source manifest changed")
    manifest = json.loads(manifest_path.read_bytes())
    if rendered_frame_set_sha256(folder, manifest) != bound["frames_sha256"]:
        raise AssertionError("frozen RGB source has changed")
    audit = validate_visible_actor_masks(folder, manifest)
    frames = int(bound["source_frames"])
    if frames != manifest["source_frames"] or float(bound["fps"]) != 15.:
        raise ValueError("source clock mismatch")
    frame_masks: dict[tuple[str, int], list[Path]] = {}
    for row in manifest["actor_masks"]:
        key = row["role"], int(row["source_frame"])
        rel = Path(row["path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("unsafe visible-instance path")
        frame_masks.setdefault(key, []).append(folder / rel)
    expected = {(role, tick) for role in ROLES for tick in range(frames)}
    if set(frame_masks) != expected:
        raise ValueError("incomplete camera-local visible masks")
    tracks_by_camera = []
    for role in ROLES:
        tracks: list[LocalTrack] = []
        for tick in range(frames):
            detections = []
            for file in frame_masks[role, tick]:
                mask = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape != (240, 320):
                    raise ValueError("missing source-visible mask")
                box = observation(mask)
                if box is not None:
                    detections.append(box)
            # Source one-hot actor mask filenames never affect associations.
            detections.sort(key=lambda row: (float(row[0]), float(row[1])))
            associate_frame(tracks, tick, detections)
        tracks_by_camera.append(tracks)
    tensor = encode_tracklets(tracks_by_camera, frames)
    return tensor, dict(
        family=family, arm=arm,
        manifest_sha256=motion_tape.digest(manifest_path),
        decoded_mask_sha256=audit["decoded_visible_mask_sha256"],
        local_tracklet_input_sha256=hashlib.sha256(tensor.tobytes()).hexdigest(),
        local_tracklet_counts=[len(tracks) for tracks in tracks_by_camera],
    )


class LocalTrackSetNet(nn.Module):
    """Shared temporal encoder + per-camera permutation-invariant pooling."""

    def __init__(self):
        super().__init__()
        self.track_encoder = nn.Sequential(
            nn.Conv1d(CHANNELS, 24, 5, padding=2), nn.GELU(),
            nn.Conv1d(24, 32, 5, padding=2), nn.GELU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(),
            nn.Linear(32 * 4, 32), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * 32 * 2, 32), nn.GELU(),
            nn.Dropout(.25), nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5 or x.shape[1:] != (2, MAX_TRACKS, CHANNELS, WINDOW):
            raise ValueError("expected anonymous paired 32-tick tracklet set")
        batch = x.shape[0]
        encoded = self.track_encoder(x.reshape(-1, CHANNELS, WINDOW))
        encoded = encoded.reshape(batch, 2, MAX_TRACKS, 32)
        present = x[..., 0, :].amax(dim=-1) > 0
        # Missing padding tracks never contribute, including to max pooling.
        maximum = encoded.masked_fill(~present[..., None], -1e6).amax(dim=2)
        maximum = torch.where(present.any(dim=2)[..., None], maximum,
                              torch.zeros_like(maximum))
        mean = (encoded * present[..., None]).sum(dim=2) / present.sum(
            dim=2).clamp_min(1)[..., None]
        return self.head(torch.cat((mean, maximum), dim=-1).flatten(1)).squeeze(-1)


def event_labels(times: np.ndarray, truth: list[dict], direction: str) -> np.ndarray:
    return np.asarray([
        any(item["direction"] == direction and
            abs(float(item["timestamp_ms"]) - tick) <=
            temporal_net.TRAIN_TARGET_RADIUS_MS for item in truth)
        for tick in times
    ], dtype=np.float32)


def probabilities(model: LocalTrackSetNet, x: np.ndarray, device):
    with torch.inference_mode():
        return np.concatenate([
            torch.sigmoid(model(part.to(device))).cpu().numpy()
            for part in torch.from_numpy(x).split(64)
        ])


def settled_score(scenes, models, device):
    rows = []
    for family, arm, bound, tensor, times in scenes:
        scores = {d: probabilities(model, tensor, device)
                  for d, model in models.items()}
        events = fine_settlement.settle_both(
            times, scores["entry"], scores["exit"], float(bound["fps"]),
            entry_threshold=.95, exit_threshold=.95)
        rows.append(dict(family=family, arm=arm,
                         truth=bound["truth_events"], events=events,
                         credit=credit_events(events, bound["truth_events"])))
    return {m: sum(r["credit"][m] for r in rows) for m in ("tp", "fp", "fn")}, rows


def run(result_path: Path, stem: Path):
    weights = {d: stem.with_name(stem.name + "-" + d + ".pt")
               for d in ("entry", "exit")}
    if result_path.exists() or any(path.exists() for path in weights.values()):
        raise FileExistsError("do not overwrite tracklet development evidence")
    bound, dependencies = source_rows()
    prepared, provenance = [], []
    for (family, arm), source in sorted(bound.items()):
        tensor, source_hash = scene_features(family, arm, source)
        times = (np.arange(WINDOW-1, int(source["source_frames"]))
                 - temporal_net.DECISION_DELAY_FRAMES) * 1000. / float(source["fps"])
        prepared.append((family, arm, source, tensor, times))
        provenance.append(source_hash)
        print("verified camera-local tracklets", family, arm,
              source_hash["local_tracklet_counts"], flush=True)
    train = [scene for scene in prepared if scene[0] not in VALIDATION]
    validation = [scene for scene in prepared if scene[0] in VALIDATION]
    if (len(train), len(validation),
        sum(len(scene[2]["truth_events"]) for scene in validation)) != (18, 6, 6):
        raise ValueError("three complete synthetic physical families must be withheld")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(np.concatenate([scene[3] for scene in train]))
    models, losses = {}, {}
    for direction in ("entry", "exit"):
        torch.manual_seed(SEED + int(direction == "exit"))
        model = LocalTrackSetNet().to(device)
        y = torch.from_numpy(np.concatenate([
            event_labels(scene[4], scene[2]["truth_events"], direction)
            for scene in train
        ]))
        count = float(y.sum())
        if not 0 < count < len(y):
            raise ValueError("missing synthetic positive and negative event windows")
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
            min(8., (len(y)-count)/count), device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.001)
        for epoch in range(EPOCHS):
            model.train()
            for idx in torch.randperm(len(x)).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x[idx].to(device)), y[idx].to(device))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
            if (epoch+1) % 11 == 0:
                print(direction, "epoch", epoch+1,
                      "last_loss", round(float(loss.detach()), 5), flush=True)
        models[direction] = model.eval()
        losses[direction] = round(float(loss.detach()), 6)
    training_credit, _ = settled_score(train, models, device)
    held_credit, events = settled_score(validation, models, device)
    for direction, path in weights.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({name: value.detach().cpu() for name, value in
                    models[direction].state_dict().items()}, path)
    result = dict(
        kind="anonymous_within_camera_tracklet_development_v1",
        code_sha256=motion_tape.digest(Path(__file__)),
        synthetic_sources=dependencies,
        frozen_weights_sha256={d: motion_tape.digest(path)
                               for d, path in weights.items()},
        visible_mask_source_bindings=provenance,
        validation_families=sorted(VALIDATION),
        training_families=sorted({scene[0] for scene in train}),
        train_truth_count=sum(len(scene[2]["truth_events"]) for scene in train),
        validation_truth_count=6,
        train_credit=training_credit, validation_credit=held_credit,
        validation_event_rows=events,
        gate=GATE,
        development_passed=held_credit["tp"] >= GATE["min_tp"]
        and held_credit["fp"] <= GATE["max_fp"],
        model_type="oracle_visible_instances_geometric_local_tracklets_not_RGB",
        model_features="short_lived_per_camera_centroids_sizes_velocities_no_cross_camera_association",
        real_training_examples=0,
        no_actor_indices_in_features=True,
        independent_evaluation=False,
        production_action="none_keep_P065",
        seed=SEED, epochs=EPOCHS, lr=LR, batch=BATCH, losses=losses,
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    print("tracklet development train", training_credit,
          "held", held_credit, "passed", result["development_passed"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--model-stem", type=Path, required=True)
    args = parser.parse_args()
    run(args.result, args.model_stem)
