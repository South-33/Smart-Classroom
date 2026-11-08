"""Test learned stale tracklet recognition before P065 scene pooling.

Prior score denoisers suppressed detector echoes but lost genuine close exits.
This model instead learns a camera-local *birth* decision from the new
tracklet's appearance and earlier local observation history. At inference
route IDs are used only for continuity/equality, not as neural inputs.
No actor identity, face features, cross-camera matching or future data.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.passage.experiment.auxiliary_relation_event_path import run as source
from pipeline.passage.experiment.echo_exit_relearn import run as controls
from pipeline.passage.experiment.post_crossing_detector_echo import run as echo
from pipeline.passage.experiment.post_handoff_route_churn import run as route
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.crowded_worlds import (
    generate_continuous_stream_worlds, generate_dense_crowd_worlds,
    generate_local_multiplicity_worlds, generate_multi_crossing_worlds,
)
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.runtime_tape import RuntimeTape
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _truth_events, samples_for_world

ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "causal-token-echo-recognition-v1-freeze-20261108.json"
RESULT = RECEIPTS / "causal-token-echo-recognition-v1-result-20261108.json"
RUN_STATE = ROOT / "pipeline/passage/experiment/causal_token_echo/output/run-state.json"
MODEL_PATH = ROOT / "pipeline/passage/experiment/causal_token_echo/output/selected-v1.pt"
DATE = "2026-11-08"
PATTERNS = ("local_exit_single_confuser", "local_double_exit", "local_dual_passby")
PROTOCOL = {
    "train_seed": 2026134801, "validation_seed": 2026134802,
    "independent_seed": 2026134803,
    "train_count": 288, "validation_count": 192, "independent_count": 192,
    "broad_train_seed": 2026134811, "broad_validation_seed": 2026134812,
    "broad_independent_seed": 2026134813,
    "broad_train_each": 24, "broad_validation_each": 12, "broad_independent_each": 12,
    "model_seed": 2026134821,
    "lookback_ms": 3500.0, "stale_min_age_ms": 100.0,
    "candidate_roles": ["inside"],
    "feature_version": "camera_local_previous_tracklet_geometry_pose_v1",
    "echo_frames": 2, "echo_jitter_px": 4,
    "jitter": "deterministic per-world isotropic source bbox+pose translation",
    "train_jitter": False, "validation_jitter": True,
    "epochs": 40, "batch_size": 128, "learning_rate": 0.001,
    "balanced_positive_weight_max": 32.0,
    "calibration": "strictly_above_maximum_negative_birth_probability_on_validation",
    "min_train_positive_routes": 40,
    "min_validation_positive_routes": 20,
    "min_validation_removed_echo_routes": 2,
    "min_validation_removed_fp": 2,
    "required_tp_delta": 0,
    "minimum_real_precision": 0.99, "minimum_real_recall": 0.95,
}


def _sources() -> dict[str, Path]:
    return {
        "runner": Path(__file__), "p065": source.SOURCE,
        "echo": Path(echo.__file__), "worlds": ROOT / "pipeline/passage/training/crowded_worlds.py",
        "simulator": ROOT / "pipeline/passage/training/train.py",
        "scorer": ROOT / "pipeline/passage/training/scene_crossing.py",
        "scene": ROOT / "pipeline/passage/scene_crossing.py",
        "runtime_tape": ROOT / "pipeline/passage/training/runtime_tape.py",
        "route": Path(route.__file__),
        "causality_tests": ROOT / "pipeline/passage/experiment/causal_token_echo/test/test_run.py",
    }


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    source._write_json(path, payload)


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, MODEL_PATH)):
        raise RuntimeError("causal token echo trial already frozen or started")
    prior = json.loads((RECEIPTS / "causal-logit-support-counterfactual-v1-result-20261108.json").read_text(encoding="utf-8"))
    if prior.get("causal_hypothesis") != "neural_score_sufficient":
        raise RuntimeError("prior causal echo mechanism is unqualified")
    payload = {
        "schema_version": 1, "kind": "passage_causal_token_echo_recognition_v1_freeze",
        "date": DATE, "status": "frozen_before_synthetic_generation",
        "question": "Can a camera-local causal birth recognizer reject brief false detector echoes before scene pooling while keeping all genuine close crossings?",
        "architecture": "Small MLP trained on source-only birth geometry and pose difference against earlier distinct tracklets; suppress a classified newly born route at the model input, never veto a settled event.",
        "training_labels": "Synthetic false route label from the added observation key; no actor identity or cross-camera ID enters learned features.",
        "validation": "New synthetic local echo and unmodified dense/multi/continuous controls; calibrated threshold strictly above the highest genuine birth probability. Both exact and jittered echo arms required to benefit.",
        "protocol": PROTOCOL,
        "sources": {name: sha256_file(path) for name, path in _sources().items()},
        "safety": "No change to production P065, thresholds, tracker, or Jetson. Never promote without independent synthetic, runtime parity, and fresh blind-reviewed real gates.",
    }
    _write(FREEZE, payload)
    return payload


def _verify() -> dict[str, Any]:
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    if payload["protocol"] != PROTOCOL or any(payload["sources"].get(name) != sha256_file(path) for name, path in _sources().items()):
        raise RuntimeError("frozen causal token trial changed")
    return payload


def _key(row: Mapping[str, Any]) -> tuple[str, int]:
    return str(row["slot_id"]), int(row["local_track_id"])


def _bbox(row: Mapping[str, Any]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in row["bbox"])
    return (x1 + x2) / 2, (y1 + y2) / 2, max(1.0, x2 - x1), max(1.0, y2 - y1)


def _pose_distance(a: Mapping[str, Any], b: Mapping[str, Any]) -> tuple[float, float]:
    first = a.get("pose_keypoints")
    second = b.get("pose_keypoints")
    if first is None or second is None or len(first) == 0 or len(second) == 0:
        return 1.0, 0.0
    ax, ay, aw, ah = _bbox(a)
    bx, by, bw, bh = _bbox(b)
    error: list[float] = []
    for left, right in zip(first[:17], second[:17]):
        if len(left) < 3 or len(right) < 3 or min(float(left[2]), float(right[2])) <= 0.05:
            continue
        error.append(math.hypot(
            (float(left[0]) - ax) / aw - (float(right[0]) - bx) / bw,
            (float(left[1]) - ay) / ah - (float(right[1]) - by) / bh,
        ))
    return (min(2.0, sum(error) / len(error)) if error else 1.0,
            len(error) / 17.0)


FEATURES = (
    "prior_present", "prior_gap_3500ms", "prior_span_3s", "prior_observation_count_60",
    "center_distance_heights", "dx_heights", "dy_heights",
    "log_width_ratio", "log_height_ratio", "box_iou", "pose_distance", "pose_coverage",
    "current_confidence", "prior_confidence", "current_width", "current_height",
    "current_cx", "current_cy", "prior_cx", "prior_cy",
    "prior_velocity_x", "prior_velocity_y", "nearby_prior_routes",
    "current_stage_new", "current_association_margin", "current_association_cost",
)


def _feature(row: Mapping[str, Any], prior: Sequence[Mapping[str, Any]]) -> tuple[float, ...]:
    """Only observations strictly earlier than this birth may appear in prior."""
    cx, cy, cw, ch = _bbox(row)
    fw, fh = (max(1.0, float(value)) for value in row["frame_size"])
    now = float(row["timestamp_ms"])
    eligible = [
        prev for prev in prior
        if _key(prev) != _key(row)
        and str(prev["slot_id"]) == str(row["slot_id"])
        and PROTOCOL["stale_min_age_ms"] <= now - float(prev["timestamp_ms"]) <= PROTOCOL["lookback_ms"]
    ]
    nearby = len({_key(prev) for prev in eligible})
    candidate = None
    if eligible:
        def distance(prev):
            px, py, pw, ph = _bbox(prev)
            return (
                math.hypot(cx - px, cy - py) / max(1.0, ph)
                + abs(math.log(cw / pw)) + abs(math.log(ch / ph))
                + _pose_distance(row, prev)[0]
            )
        candidate = min(eligible, key=distance)
    association = row.get("association") or {}
    if candidate is None:
        values = (0.0,) * 12
        prior_vx, prior_vy = 0.0, 0.0
    else:
        px, py, pw, ph = _bbox(candidate)
        dx, dy = (cx - px) / ph, (cy - py) / ph
        left = (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)
        right = (px - pw / 2, py - ph / 2, px + pw / 2, py + ph / 2)
        intersection = max(0.0, min(left[2], right[2]) - max(left[0], right[0])) * max(
            0.0, min(left[3], right[3]) - max(left[1], right[1]),
        )
        iou = intersection / max(1.0, cw * ch + pw * ph - intersection)
        pose, coverage = _pose_distance(row, candidate)
        earlier_route = sorted(
            (previous for previous in eligible
             if _key(previous) == _key(candidate)
             and float(previous["timestamp_ms"]) <= float(candidate["timestamp_ms"])),
            key=lambda previous: float(previous["timestamp_ms"]),
        )
        prior_span = (
            (float(earlier_route[-1]["timestamp_ms"]) - float(earlier_route[0]["timestamp_ms"]))
            / 3000.0 if len(earlier_route) >= 2 else 0.0
        )
        prior_vx, prior_vy = 0.0, 0.0
        if len(earlier_route) >= 2:
            previous = earlier_route[-2]
            span = float(candidate["timestamp_ms"]) - float(previous["timestamp_ms"])
            if span > 1.0:
                ox, oy, _, _ = _bbox(previous)
                prior_vx = max(-4.0, min(4.0, (px - ox) / ph * 1000.0 / span))
                prior_vy = max(-4.0, min(4.0, (py - oy) / ph * 1000.0 / span))
        values = (
            1.0,
            (now - float(candidate["timestamp_ms"])) / 3500.0,
            min(1.0, prior_span), min(1.0, len(earlier_route) / 60.0),
            min(4.0, math.hypot(dx, dy)), max(-4.0, min(4.0, dx)), max(-4.0, min(4.0, dy)),
            max(-2.0, min(2.0, math.log(cw / pw))),
            max(-2.0, min(2.0, math.log(ch / ph))),
            iou, pose, coverage,
        )
    feature = (
        *values,
        min(1.0, float(row.get("detection_confidence") or 0.0)),
        0.0 if candidate is None else min(1.0, float(candidate.get("detection_confidence") or 0.0)),
        min(1.0, cw / fw), min(1.0, ch / fh), cx / fw, cy / fh,
        0.0 if candidate is None else _bbox(candidate)[0] / fw,
        0.0 if candidate is None else _bbox(candidate)[1] / fh,
        prior_vx, prior_vy, min(1.0, nearby / 8.0),
        float(association.get("stage") == "new"),
        max(-1.0, min(1.0, float(association.get("margin") or 0.0))),
        max(0.0, min(1.0, float(association.get("cost") or 0.0))),
    )
    if len(feature) != len(FEATURES) or any(not math.isfinite(value) for value in feature):
        raise RuntimeError("invalid causal birth feature vector")
    return feature


@dataclass(frozen=True)
class Birth:
    route: tuple[str, int]
    features: tuple[float, ...]
    is_echo: bool


def birth_features(
    tape: RuntimeTape, *, echo_keys: frozenset[tuple[str, int]] = frozenset(),
) -> tuple[Birth, ...]:
    """Causal birth features invariant to local ID renumbering and tape ordering."""
    rows = sorted(
        tape.observations,
        key=lambda row: (float(row["timestamp_ms"]), int(row["frame_index"]), str(row["slot_id"]), int(row["local_track_id"])),
    )
    seen: set[tuple[str, int]] = set()
    history: list[Mapping[str, Any]] = []
    outputs: list[Birth] = []
    cursor = 0
    while cursor < len(rows):
        timestamp = float(rows[cursor]["timestamp_ms"])
        end = cursor
        while end < len(rows) and abs(float(rows[end]["timestamp_ms"]) - timestamp) < 1e-6:
            end += 1
        batch = rows[cursor:end]
        history = [
            previous for previous in history
            if timestamp - float(previous["timestamp_ms"]) <= PROTOCOL["lookback_ms"]
        ]
        for row in batch:
            key = _key(row)
            if key in seen or key in tape.censored_births:
                continue
            if str(row["camera_role"]) in PROTOCOL["candidate_roles"]:
                outputs.append(Birth(key, _feature(row, history), key in echo_keys))
        for row in batch:
            seen.add(_key(row))
        history.extend(batch)
        cursor = end
    return tuple(outputs)


def _remove_routes(tape: RuntimeTape, routes: frozenset[tuple[str, int]]) -> RuntimeTape:
    if not routes:
        return tape
    return replace(
        tape,
        observations=tuple(row for row in tape.observations if _key(row) not in routes),
        boundaries=tuple(
            row for row in tape.boundaries if (str(row.slot_id), int(row.local_track_id)) not in routes
        ),
        censored_births=tape.censored_births - routes,
    )


def _jitter_ghost(
    tape: RuntimeTape, added: frozenset[tuple[str, int]], *, world_id: str,
) -> RuntimeTape:
    """Translation-only detector perturbation; physical truth and clock unchanged."""
    seed = int.from_bytes(hashlib.sha256(world_id.encode("utf-8")).digest()[:8], "big")
    rng = random.Random(seed)
    moved = []
    for row in tape.observations:
        if _key(row) not in added:
            moved.append(row)
            continue
        sx = rng.choice((-1, 1)) * rng.uniform(1.0, PROTOCOL["echo_jitter_px"])
        sy = rng.choice((-1, 1)) * rng.uniform(1.0, PROTOCOL["echo_jitter_px"])
        x1, y1, x2, y2 = (int(value) for value in row["bbox"])
        dx, dy = int(round(sx)), int(round(sy))
        new_row = dict(row)
        new_row["bbox"] = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
        if row.get("pose_keypoints") is not None:
            new_row["pose_keypoints"] = [
                [float(point[0]) + dx, float(point[1]) + dy, *point[2:]]
                for point in row["pose_keypoints"]
            ]
        moved.append(new_row)
    return replace(tape, observations=tuple(moved))


@dataclass(frozen=True)
class Case:
    item: CurriculumWorld
    tape: RuntimeTape
    observable: frozenset[tuple[str, str, str, float]]
    family: str
    ghost_keys: frozenset[tuple[str, int]] = frozenset()


def _cases(split: str) -> tuple[list[Case], dict[str, Any]]:
    is_train = split == "train"
    count = PROTOCOL[f"{split}_count"]
    seed = PROTOCOL[f"{split}_seed"]
    worlds = generate_local_multiplicity_worlds(
        count, split=f"causal-token-echo-v1-{split}", base_seed=seed,
    )
    cases: list[Case] = []
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"worlds": 0, "injected": 0})
    for world in worlds:
        if world.pattern not in PATTERNS:
            continue
        item = CurriculumWorld(family=world.pattern, world=world)
        built = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
        if built.tape is None:
            raise RuntimeError("causal token trial lost source tape")
        truth = _truth_events(item)
        actor = next((event.actor_id for event in truth if event.direction == "exit"), None)
        if actor is None:
            actor = next((person.actor_id for person in world.actors if person.scenario == "inside_passby"), None)
        if actor is None:
            raise RuntimeError("negative control has no inside actor")
        destination = actor
        if not any(
            label.get("actor_id") == actor and label.get("camera_role") == "outside"
            for label in built.scorer_labels
        ):
            destination = next((person.actor_id for person in world.actors if person.scenario == "hall_passby"), "")
        tape, info = echo._inject(
            built.tape, built.scorer_labels, actor=actor, destination_actor=destination,
            echo_frames=PROTOCOL["echo_frames"], destination_rebirth=False,
        )
        counts[world.pattern]["worlds"] += 1
        if info.get("ghost_frames") != PROTOCOL["echo_frames"]:
            continue
        original_routes = {_key(row) for row in built.tape.observations}
        added = frozenset({_key(row) for row in tape.observations} - original_routes)
        if len(added) != 1 or any(
            (str(row["camera_role"]) != "inside") for row in tape.observations if _key(row) in added
        ):
            raise RuntimeError("injected route identity cannot be isolated from physical source")
        counts[world.pattern]["injected"] += 1
        observable = frozenset(built.observable_event_keys)
        cases.append(Case(item, built.tape, observable, f"echo_{world.pattern}_clean"))
        cases.append(Case(item, tape, observable, f"echo_{world.pattern}_ghost", added))
        if not is_train and PROTOCOL["validation_jitter"]:
            cases.append(Case(
                item, _jitter_ghost(tape, added, world_id=world.world_id), observable,
                f"echo_{world.pattern}_jitter", added,
            ))
    broad_seed = PROTOCOL[f"broad_{split}_seed"]
    generators = {
        "dense_crowd": generate_dense_crowd_worlds,
        "multi_crossing": generate_multi_crossing_worlds,
        "continuous_stream": generate_continuous_stream_worlds,
    }
    for index, (family, generator) in enumerate(generators.items()):
        broad = generator(
            PROTOCOL[f"broad_{split}_each"],
            split=f"causal-token-echo-v1-{split}-{family}",
            base_seed=broad_seed + index * 101,
        )
        for world in broad:
            item = CurriculumWorld(family=family, world=world)
            built = samples_for_world(item, retain_scorer_labels=False, start_observe_seconds=1.0)
            if built.tape is None:
                raise RuntimeError("broad control lost tape")
            cases.append(Case(item, built.tape, frozenset(built.observable_event_keys), family))
    return cases, {
        "total_cases": len(cases),
        "echo_population": dict(counts),
        "broad_cases": sum(case.family in generators for case in cases),
        "ghost_births": sum(len(case.ghost_keys) for case in cases if case.family.endswith("_ghost")),
    }


class CausalBirthModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(len(FEATURES), 24), nn.ReLU(),
            nn.Linear(24, 12), nn.ReLU(), nn.Linear(12, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def _birth_rows(cases: Sequence[Case], *, train: bool) -> list[Birth]:
    output = []
    for case in cases:
        if train and case.family.endswith(("_clean", "_jitter")):
            continue
        output.extend(birth_features(case.tape, echo_keys=case.ghost_keys))
    return output


def _fit(rows: Sequence[Birth]) -> tuple[CausalBirthModel, dict[str, Any]]:
    x = torch.tensor([row.features for row in rows], dtype=torch.float32)
    y = torch.tensor([float(row.is_echo) for row in rows], dtype=torch.float32)
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives < PROTOCOL["min_train_positive_routes"] or negatives <= positives:
        raise RuntimeError("inadequate positive or hard-negative birth labels")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(PROTOCOL["model_seed"])
    model = CausalBirthModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PROTOCOL["learning_rate"], weight_decay=0.001)
    weight = min(PROTOCOL["balanced_positive_weight_max"], negatives / positives)
    generator = torch.Generator().manual_seed(PROTOCOL["model_seed"])
    history = []
    for epoch in range(1, PROTOCOL["epochs"] + 1):
        model.train()
        order = torch.randperm(len(y), generator=generator)
        losses = []
        for indices in order.split(PROTOCOL["batch_size"]):
            logits = model(x[indices].to(device))
            targets = y[indices].to(device)
            loss = F.binary_cross_entropy_with_logits(
                logits, targets, pos_weight=logits.new_tensor(weight),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append({"epoch": epoch, "train_loss": sum(losses) / len(losses)})
        if epoch % 10 == 0:
            print(json.dumps({"phase": "fit", **history[-1]}), flush=True)
    return model.eval().cpu(), {
        "positive_births": positives, "negative_births": negatives,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "training_history": history,
    }


@torch.no_grad()
def _probabilities(model: CausalBirthModel, rows: Sequence[Birth]) -> list[float]:
    if not rows:
        return []
    x = torch.tensor([row.features for row in rows], dtype=torch.float32)
    return torch.sigmoid(model(x)).tolist()


def _classification(model: CausalBirthModel, cases: Sequence[Case]) -> tuple[float, dict[str, Any]]:
    labeled = _birth_rows(cases, train=False)
    scores = _probabilities(model, labeled)
    negatives = [p for row, p in zip(labeled, scores, strict=True) if not row.is_echo]
    positives = [p for row, p in zip(labeled, scores, strict=True) if row.is_echo]
    if len(positives) < PROTOCOL["min_validation_positive_routes"] or not negatives:
        raise RuntimeError("validation does not support a birth threshold")
    # This threshold is selected on birth labels only. The event scorer
    # cannot tune the classifier after seeing its own error decomposition.
    threshold = max(0.5, math.nextafter(max(negatives), math.inf))
    removed = sum(p >= threshold for p in positives)
    negative_removed = sum(p >= threshold for p in negatives)
    if negative_removed:
        raise RuntimeError("strict calibration incorrectly removed a genuine birth")
    pos = np.asarray(positives, dtype=np.float64)
    neg = np.asarray(negatives, dtype=np.float64)
    auc = float(((pos[:, None] > neg).mean() + 0.5 * (pos[:, None] == neg).mean()))
    return threshold, {
        "auc": auc, "threshold": threshold,
        "positive_births": len(positives), "genuine_births": len(negatives),
        "positive_removed": removed, "genuine_removed": negative_removed,
        "max_genuine_score": max(negatives),
        "max_echo_score": max(positives),
        "min_echo_score": min(positives),
    }


def _predict_removals(
    model: CausalBirthModel, tape: RuntimeTape, *, threshold: float,
) -> frozenset[tuple[str, int]]:
    births = birth_features(tape)  # No synthetic labels in runtime inference.
    probabilities = _probabilities(model, births)
    return frozenset(
        birth.route for birth, score in zip(births, probabilities, strict=True)
        if score >= threshold
    )


def _model_example(case: Case, tape: RuntimeTape) -> training.SceneCrossingExample:
    example = route._example(case.item, tape, set(case.observable))
    if case.family.startswith("echo_"):
        arm = case.family.rsplit("_", 1)[-1]
        return controls._rekey(example, arm=arm, pattern=case.item.family)
    return example


def _eval(
    model: Any, cases: Sequence[Case], classifier: CausalBirthModel,
    threshold: float, *, thresholds: tuple[tuple[float, float], ...],
    prominence: float, device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    original = [_model_example(case, case.tape) for case in cases]
    removals = [_predict_removals(classifier, case.tape, threshold=threshold) for case in cases]
    adjusted = [
        _model_example(case, _remove_routes(case.tape, deleted))
        if deleted else reference
        for case, deleted, reference in zip(cases, removals, original, strict=True)
    ]
    with torch.inference_mode():
        base_logits = training._logits_for_examples(model, original, device=device)
        candidate_logits = [
            base if not deleted else training._logits_for_examples(model, [test], device=device)[0]
            for base, test, deleted in zip(base_logits, adjusted, removals, strict=True)
        ]
        baseline = training._evaluate_logits(original, base_logits, thresholds=thresholds, peak_prominence=prominence)
        candidate = training._evaluate_logits(adjusted, candidate_logits, thresholds=thresholds, peak_prominence=prominence)
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {
        "cases": 0, "removed_routes": 0, "removed_actual_echo_routes": 0,
        "removed_genuine_routes": 0,
    })
    for case, deleted in zip(cases, removals, strict=True):
        row = counts[case.family]
        row["cases"] += 1
        row["removed_routes"] += len(deleted)
        row["removed_actual_echo_routes"] += len(deleted & case.ghost_keys)
        row["removed_genuine_routes"] += len(deleted - case.ghost_keys)
    return baseline, candidate, dict(counts)


def _gate(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any], removals: Mapping[str, Any],
) -> dict[str, Any]:
    base = baseline["confusion"]
    test = candidate["confusion"]
    families = sorted(set(baseline["by_family"]) | set(candidate["by_family"]))
    checks = {
        "true_crossings_preserved": test["tp"] >= base["tp"],
        "false_positives_reduced": base["fp"] - test["fp"] >= PROTOCOL["min_validation_removed_fp"],
        "duplicates_not_increased": candidate["duplicates"] <= baseline["duplicates"],
        "wrong_directions_not_increased": candidate["wrong_direction"] <= baseline["wrong_direction"],
        "all_genuine_births_preserved": all(row["removed_genuine_routes"] == 0 for row in removals.values()),
        "exact_echo_routes_removed": sum(
            row["removed_actual_echo_routes"] for family, row in removals.items()
            if family.endswith("_ghost")
        ) >= PROTOCOL["min_validation_removed_echo_routes"],
        "jittered_echo_routes_removed": sum(
            row["removed_actual_echo_routes"] for family, row in removals.items()
            if family.endswith("_jitter")
        ) >= PROTOCOL["min_validation_removed_echo_routes"],
    }
    for family in families:
        before = baseline["by_family"].get(family, {})
        after = candidate["by_family"].get(family, {})
        checks[f"family_{family}"] = (
            int(after.get("fp", 0)) + int(after.get("fn", 0))
            <= int(before.get("fp", 0)) + int(before.get("fn", 0))
        )
    return {
        "pass": all(checks.values()), "checks": checks,
        "tp_delta": int(test["tp"]) - int(base["tp"]),
        "fp_delta": int(test["fp"]) - int(base["fp"]),
        "duplicates_delta": int(candidate["duplicates"]) - int(baseline["duplicates"]),
    }


def run() -> dict[str, Any]:
    _verify()
    if RESULT.exists() or RUN_STATE.exists() or MODEL_PATH.exists():
        raise RuntimeError("causal token run has already started")
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action="causal-token-echo-recognition-v1"):
        _write(RUN_STATE, {"date": DATE, "stage": "building_frozen_train"})
        train, train_info = _cases("train")
        _write(RUN_STATE, {"date": DATE, "stage": "training_birth_recognizer", "train_population": train_info})
        classifier, fit = _fit(_birth_rows(train, train=True))
        _write(RUN_STATE, {"date": DATE, "stage": "building_new_validation", "train_population": train_info, "fit": {
            "positive_births": fit["positive_births"], "negative_births": fit["negative_births"],
        }})
        dev, dev_info = _cases("validation")
        _verify()
        dev_population = all(
            dev_info["echo_population"].get(pattern, {}).get("injected", 0) >= 20
            for pattern in PATTERNS
        )
        threshold, classification = _classification(classifier, dev)
        model, metadata, source_digest = source._source_model()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        _write(RUN_STATE, {"date": DATE, "stage": "validating_production_event_scoring",
                           "dev_population": dev_info, "classification": classification})
        baseline, candidate, removed = _eval(
            model, dev, classifier, threshold, thresholds=thresholds,
            prominence=prominence, device=device,
        )
        gate = _gate(baseline, candidate, removed)
        result = {
            "schema_version": 1, "kind": "passage_causal_token_echo_recognition_v1_result",
            "date": DATE, "freeze_sha256": sha256_file(FREEZE),
            "source_p065_sha256": source_digest,
            "train_population": train_info, "validation_population": dev_info,
            "fit": fit, "classification": classification,
            "dev_population_gate": dev_population,
            "baseline": source._compact(baseline), "candidate": source._compact(candidate),
            "removal_counts": removed, "validation_gate": gate,
            "data_policy": "synthetic-only, new validation; reviewed-real and independent unopened",
            "production_action": "none_P065_retained",
        }
        if not dev_population or not gate["pass"]:
            result.update(
                decision="reject_causal_token_echo_recognizer_before_independent",
                independent_generated=False,
                next_action="Do not re-tune classification threshold on consumed validation. Identify missing discriminative observation history, not another post-event veto.",
            )
            _write(RESULT, result)
            RUN_STATE.unlink(missing_ok=True)
            return result

        # Freeze model and threshold before independent generation.
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "architecture": "camera-local-causal-birth-mlp-v1",
            "feature_names": FEATURES, "threshold": threshold,
            "source_p065_sha256": source_digest, "freeze_sha256": sha256_file(FREEZE),
            "state_dict": classifier.state_dict(),
        }, MODEL_PATH)
        digest = sha256_file(MODEL_PATH)
        _write(RUN_STATE, {
            "date": DATE, "stage": "frozen_challenger_before_independent",
            "model_sha256": digest, "threshold": threshold,
        })
        independent, independent_info = _cases("independent")
        independent_baseline, independent_candidate, independent_removals = _eval(
            model, independent, classifier, threshold,
            thresholds=thresholds, prominence=prominence, device=device,
        )
        independent_gate = _gate(independent_baseline, independent_candidate, independent_removals)
        independent_population = all(
            independent_info["echo_population"].get(pattern, {}).get("injected", 0) >= 20
            for pattern in PATTERNS
        )
        accepted = independent_gate["pass"] and independent_population
        result.update(
            decision=(
                "supports_causal_birth_candidate_for_live_parity_and_reviewed_real"
                if accepted else "reject_causal_birth_model_on_independent"
            ),
            independent_generated=True, independent_population=independent_info,
            independent_population_gate=independent_population,
            independent_baseline=source._compact(independent_baseline),
            independent_candidate=source._compact(independent_candidate),
            independent_removal_counts=independent_removals,
            independent_gate=independent_gate,
            selected_model_sha256=digest,
            next_action="If accepted, implement bounded birth-filter in live Passage, prove runtime parity and reviewed-real blind regression before production promotion. Synthetic alone is never sufficient.",
        )
        _write(RESULT, result)
        RUN_STATE.unlink(missing_ok=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--freeze", action="store_true")
    modes.add_argument("--run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2), flush=True)
