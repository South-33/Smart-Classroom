"""Geometry-light passage learner over shared anonymous lifecycle events.

This research candidate deliberately avoids the two failure-prone structures in
the earlier passage branches: dense spatial-grid averaging and cross-camera
pair enumeration. Each model tick contains only camera-local lifecycle changes
already emitted by ``SceneFeatureStream``. A shared event encoder is summed over
the set, then a tiny GRU owns the same persistent five-state passage contract as
the frozen feature-v2 control.

The frozen v1 screen excludes absolute box geometry and all body-ReID evidence.
It is development-only and must not be wired into production unless later gates
explicitly qualify the exact model bytes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
for _import_root in (_REPO_ROOT, _PIPELINE_SRC):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from smartcampus.passage.features import (
    LIFECYCLE_FEATURES,
    SceneFeatureSample,
)
from smartcampus.passage.model import STATE_NAMES, decode_passage_events

from .spent_trace_passage_replay import (
    _sha256,
    archival_truth_for_session,
    build_spent_feature_samples,
    score_interval_events,
)
from .synthetic_scene_event_model import FeatureConfig, build_scene_feature_samples, load_cache
from .synthetic_scene_toggle_event_model import build_toggle_targets, estimate_transition_matrix


ARCHITECTURE = "lifecycle_set_toggle_gru_v1"
PLAN_PATH = Path(
    "pipeline/validation/experiments/passage_research/frozen/"
    "lifecycle_set_toggle_v1_spent_screen_plan.json"
)
EVENT_FEATURE_NAMES: tuple[str, ...] = (
    "kind.appeared",
    "kind.disappeared",
    "kind.reappeared",
    "role.inside",
    "role.outside",
    "velocity_x",
    "velocity_y",
    "scale_change",
    "track_age",
    "missing_age",
    "tracker_confidence",
    "association_reciprocal",
    "association_cost",
    "association_margin",
)
EVENT_FEATURE_INDICES = tuple(LIFECYCLE_FEATURES.index(name) for name in EVENT_FEATURE_NAMES)
BOOTSTRAP_INDEX = LIFECYCLE_FEATURES.index("kind.bootstrap")


def _read_json(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _validate_frozen_plan(plan_path: Path) -> Mapping[str, Any]:
    plan = _read_json(plan_path)
    if str(plan.get("plan_id")) != "lifecycle_set_toggle_v1_spent_screen":
        raise RuntimeError("unexpected lifecycle candidate plan")
    expected_features = tuple(plan["candidate"]["event_input_features"])
    if expected_features != EVENT_FEATURE_NAMES:
        raise RuntimeError("implementation feature list does not match frozen plan")
    bindings = plan.get("source_bindings") or {}
    bound_paths = {
        "passage_features.py": Path("pipeline/src/smartcampus/passage/features.py"),
        "continuity.py": Path("pipeline/src/smartcampus/continuity.py"),
        "synthetic_scene_event_model.py": Path(
            "pipeline/validation/experiments/passage_research/synthetic_scene_event_model.py"
        ),
        "spent_trace_passage_replay.py": Path(
            "pipeline/validation/experiments/passage_research/spent_trace_passage_replay.py"
        ),
    }
    for key, path in bound_paths.items():
        if _sha256(path) != str(bindings[key]):
            raise RuntimeError(f"frozen source binding changed before training: {key}")
    training = plan["training"]
    manifest_path = Path(str(training["cache_path"])) / "manifest.json"
    if _sha256(manifest_path) != str(training["cache_manifest_sha256"]):
        raise RuntimeError("frozen synthetic training cache manifest changed")
    evidence = plan["evidence_basis"]
    for name in ("current_trace_gate", "lifecycle_domain_audit"):
        row = evidence[name]
        if _sha256(Path(str(row["path"]))) != str(row["sha256"]):
            raise RuntimeError(f"frozen evidence receipt changed: {name}")
    return plan


def lifecycle_event_tensor(
    samples: Sequence[SceneFeatureSample],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack only the frozen geometry-light non-bootstrap lifecycle features."""

    selected_by_tick: list[np.ndarray] = []
    timestamps = np.asarray([sample.timestamp_ms for sample in samples], dtype=np.float64)
    maximum = 1
    for sample in samples:
        valid_rows = [
            row
            for row, valid in zip(sample.lifecycle_values, sample.lifecycle_mask, strict=True)
            if bool(valid) and float(row[BOOTSTRAP_INDEX]) < 0.5
        ]
        selected = np.asarray(
            [[float(row[index]) for index in EVENT_FEATURE_INDICES] for row in valid_rows],
            dtype=np.float32,
        ).reshape((-1, len(EVENT_FEATURE_NAMES)))
        selected_by_tick.append(selected)
        maximum = max(maximum, len(selected))

    events = np.zeros(
        (len(samples), maximum, len(EVENT_FEATURE_NAMES)),
        dtype=np.float32,
    )
    mask = np.zeros((len(samples), maximum), dtype=bool)
    for tick, selected in enumerate(selected_by_tick):
        count = len(selected)
        if count:
            events[tick, :count] = selected
            mask[tick, :count] = True
    return events, mask, timestamps


class LifecycleSetToggleGRU(nn.Module):
    def __init__(
        self,
        *,
        event_input_size: int = len(EVENT_FEATURE_NAMES),
        event_hidden_size: int = 16,
        temporal_hidden_size: int = 32,
    ) -> None:
        super().__init__()
        self.event_encoder = nn.Sequential(
            nn.Linear(event_input_size, event_hidden_size),
            nn.ReLU(),
            nn.Linear(event_hidden_size, event_hidden_size),
            nn.ReLU(),
        )
        self.gru = nn.GRU(
            input_size=event_hidden_size,
            hidden_size=temporal_hidden_size,
            batch_first=True,
        )
        self.head = nn.Linear(temporal_hidden_size, len(STATE_NAMES))

    def forward(
        self,
        events: torch.Tensor,
        event_mask: torch.Tensor,
        *,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        encoded = self.event_encoder(events)
        pooled = (encoded * event_mask.unsqueeze(-1).to(encoded.dtype)).sum(dim=2)
        if lengths is None:
            recurrent, _hidden = self.gru(pooled)
        else:
            packed = pack_padded_sequence(
                pooled,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            packed_recurrent, _hidden = self.gru(packed)
            recurrent, _ = pad_packed_sequence(
                packed_recurrent,
                batch_first=True,
                total_length=events.shape[1],
            )
        return self.head(recurrent)


@dataclass(frozen=True, slots=True)
class LifecycleWorld:
    events: np.ndarray
    mask: np.ndarray
    targets: np.ndarray


class LifecycleWorldDataset(Dataset[LifecycleWorld]):
    def __init__(self, cache: Any, *, config: FeatureConfig) -> None:
        self.rows: list[LifecycleWorld] = []
        state_counts = np.zeros(len(STATE_NAMES), dtype=np.int64)
        transition_events = 0
        for runtime_record, label_record in zip(cache.runtime_records, cache.label_records, strict=True):
            samples = build_scene_feature_samples(runtime_record, config=config)
            events, mask, timestamps = lifecycle_event_tensor(samples)
            targets = build_toggle_targets(timestamps, label_record, config=config)
            self.rows.append(LifecycleWorld(events=events, mask=mask, targets=targets))
            state_counts += np.bincount(targets, minlength=len(STATE_NAMES))
            transition_events += int(mask.sum())
        self.stats = {
            "worlds": len(self.rows),
            "ticks": int(sum(len(row.targets) for row in self.rows)),
            "lifecycle_events": transition_events,
            "state_counts": {
                STATE_NAMES[index]: int(value) for index, value in enumerate(state_counts)
            },
        }

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> LifecycleWorld:
        return self.rows[index]


def _collate_worlds(
    rows: Sequence[LifecycleWorld],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([len(row.targets) for row in rows], dtype=torch.int64)
    max_ticks = int(lengths.max())
    max_events = max(row.events.shape[1] for row in rows)
    batch = len(rows)
    events = torch.zeros(
        (batch, max_ticks, max_events, len(EVENT_FEATURE_NAMES)),
        dtype=torch.float32,
    )
    masks = torch.zeros((batch, max_ticks, max_events), dtype=torch.bool)
    targets = torch.full((batch, max_ticks), -100, dtype=torch.int64)
    for index, row in enumerate(rows):
        ticks = len(row.targets)
        event_slots = row.events.shape[1]
        events[index, :ticks, :event_slots] = torch.from_numpy(row.events)
        masks[index, :ticks, :event_slots] = torch.from_numpy(row.mask)
        targets[index, :ticks] = torch.from_numpy(row.targets)
    return events, masks, targets, lengths


def train_model(
    cache: Any,
    *,
    config: FeatureConfig,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    event_hidden_size: int = 16,
    temporal_hidden_size: int = 32,
) -> tuple[LifecycleSetToggleGRU, dict[str, Any]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    dataset = LifecycleWorldDataset(cache, config=config)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=_collate_worlds,
    )
    model = LifecycleSetToggleGRU(
        event_hidden_size=event_hidden_size,
        temporal_hidden_size=temporal_hidden_size,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    loss_function = nn.CrossEntropyLoss(ignore_index=-100)
    losses: list[float] = []
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        total_ticks = 0
        for events, masks, targets, lengths in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(events, masks, lengths=lengths)
            loss = loss_function(logits.reshape(-1, len(STATE_NAMES)), targets.reshape(-1))
            loss.backward()
            optimizer.step()
            valid_ticks = int(lengths.sum())
            total_loss += float(loss.detach()) * valid_ticks
            total_ticks += valid_ticks
        epoch_loss = total_loss / max(1, total_ticks)
        losses.append(epoch_loss)
        print(
            f"lifecycle toggle epoch {epoch + 1}/{epochs}: loss={epoch_loss:.8f}",
            file=sys.stderr,
            flush=True,
        )
    model.eval()
    return model, {
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "seed": seed,
        "loss": "state_cross_entropy",
        "epoch_losses": losses,
        "dataset": dataset.stats,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }


@torch.inference_mode()
def replay_spent_case(
    model: LifecycleSetToggleGRU,
    *,
    trace_path: Path,
    truth_path: Path,
    manifest_path: Path,
    config: FeatureConfig,
    transition_matrix: np.ndarray,
    tolerance_ms: float,
) -> dict[str, Any]:
    built = build_spent_feature_samples(
        trace_path,
        sample_hz=config.sample_hz,
        history_ms=config.history_ms,
        scene_config=config.scene_feature_config,
    )
    events, mask, timestamps = lifecycle_event_tensor(built.samples)
    logits = model(
        torch.from_numpy(events).unsqueeze(0),
        torch.from_numpy(mask).unsqueeze(0),
    )[0]
    decoded = decode_passage_events(
        logits,
        timestamps,
        decision_delay_ms=config.decision_delay_ms,
        transition_matrix=transition_matrix,
    )
    truth = _read_json(truth_path)
    manifest = _read_json(manifest_path)
    reviewed = archival_truth_for_session(truth, manifest=manifest)
    score = score_interval_events(decoded, reviewed, tolerance_ms=tolerance_ms)
    return {
        "session_id": str(manifest["session_id"]),
        "trace_path": str(trace_path),
        "trace_sha256": _sha256(trace_path),
        "truth_path": str(truth_path),
        "truth_sha256": _sha256(truth_path),
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "ticks": len(built.samples),
        "lifecycle_events": int(mask.sum()),
        "events": decoded,
        "score": score,
    }


def _aggregate_scores(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    expected = sum(int(row["score"]["expected_events"]) for row in rows)
    matched = sum(int(row["score"]["matched_events"]) for row in rows)
    false_events = sum(len(row["score"]["false_events"]) for row in rows)
    missed = sum(len(row["score"]["missed_events"]) for row in rows)
    precision = matched / max(1, matched + false_events)
    recall = matched / max(1, expected)
    negatives = [row for row in rows if int(row["score"]["expected_events"]) == 0]
    return {
        "expected_events": expected,
        "matched_events": matched,
        "missed_events": missed,
        "false_events": false_events,
        "precision": precision,
        "recall": recall,
        "f1": 2.0 * precision * recall / max(1e-12, precision + recall),
        "negative_cases": len(negatives),
        "negative_cases_with_zero_events": sum(
            not row["score"]["false_events"] for row in negatives
        ),
    }


def run_frozen_screen(
    *,
    plan_path: Path = PLAN_PATH,
    output_path: Path,
) -> dict[str, Any]:
    plan = _validate_frozen_plan(plan_path)
    training = plan["training"]
    candidate = plan["candidate"]
    config = FeatureConfig()
    cache = load_cache(Path(str(training["cache_path"])))
    model, train_stats = train_model(
        cache,
        config=config,
        epochs=int(training["epochs"]),
        batch_size=int(training["batch_size"]),
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        seed=int(training["seed"]),
        event_hidden_size=16,
        temporal_hidden_size=32,
    )
    transition_matrix = estimate_transition_matrix(cache, config=config)

    model_path = Path(str(candidate["model_path"]))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    model_sha256 = _sha256(model_path)
    metadata = {
        "schema_version": 1,
        "architecture": ARCHITECTURE,
        "plan_path": str(plan_path),
        "plan_sha256": _sha256(plan_path),
        "model_sha256": model_sha256,
        "event_feature_names": list(EVENT_FEATURE_NAMES),
        "event_input_size": len(EVENT_FEATURE_NAMES),
        "event_hidden_size": 16,
        "temporal_hidden_size": 32,
        "state_names": list(STATE_NAMES),
        "sample_hz": config.sample_hz,
        "decision_delay_ms": config.decision_delay_ms,
        "state_transition_model": {
            "method": "training_label_counts_add_one_on_legal_transitions",
            "matrix": transition_matrix.tolist(),
        },
        "training": train_stats,
    }
    metadata_path = Path(f"{model_path}.json")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    gate_path = Path(str(plan["evidence_basis"]["current_trace_gate"]["path"]))
    gate = _read_json(gate_path)
    rows: list[dict[str, Any]] = []
    tolerance_ms = float(plan["spent_real_screen"]["occurrence_tolerance_ms"])
    for case in gate["cases"]:
        rows.append(
            replay_spent_case(
                model,
                trace_path=Path(str(case["trace_path"])),
                truth_path=Path(str(case["truth_path"])),
                manifest_path=Path(str(case["manifest_path"])),
                config=config,
                transition_matrix=transition_matrix,
                tolerance_ms=tolerance_ms,
            )
        )
    aggregate = _aggregate_scores(rows)
    rule = plan["spent_real_screen"]["pass_only_if"]
    passed = (
        aggregate["expected_events"] == int(rule["expected_events"])
        and aggregate["matched_events"] >= int(rule["matched_events_minimum"])
        and aggregate["false_events"] <= int(rule["false_events_maximum"])
        and aggregate["f1"] >= float(rule["f1_minimum"])
        and aggregate["negative_cases"] == int(rule["negative_cases"])
        and aggregate["negative_cases_with_zero_events"]
        == int(rule["negative_cases_with_zero_events"])
    )
    result = {
        "schema_version": 1,
        "mode": "frozen_lifecycle_set_toggle_spent_real_screen",
        "qualification_eligible": False,
        "plan_path": str(plan_path),
        "plan_sha256": _sha256(plan_path),
        "model": {
            "path": str(model_path),
            "sha256": model_sha256,
            "metadata_path": str(metadata_path),
            "metadata_sha256": _sha256(metadata_path),
            "parameter_count": train_stats["parameter_count"],
        },
        "training": train_stats,
        "aggregate": aggregate,
        "cases": rows,
        "gate": {
            "passed": passed,
            "decision": (
                "advance_to_new_coherent_synthetic_screen"
                if passed
                else "reject_lifecycle_only_family_without_rescue"
            ),
            "rule": rule,
        },
        "limitations": [
            "All real cases are already-spent development evidence.",
            "This screen cannot qualify or promote a production passage replacement.",
            "The candidate uses no raw identity, body-ReID, absolute box geometry, or cross-camera pair edges.",
            "A pass only earns a separately frozen fresh coherent synthetic screen.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN_PATH)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/experiments/passage_research/_lifecycle_set_toggle_v1_spent_screen.json"),
    )
    args = parser.parse_args()
    result = run_frozen_screen(plan_path=args.plan, output_path=args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
