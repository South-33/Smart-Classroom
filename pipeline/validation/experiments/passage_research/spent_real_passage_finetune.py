"""Fine-tune a synthetic-pretrained passage GRU on spent reviewed real traces.

This is a development experiment.  It deliberately keeps the production
architecture, feature schema, decoder, and transition filter unchanged.  The
only question it asks is whether exposing the network to installed-camera
tracker dynamics improves transfer to independent spent real sessions.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
import copy
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from smartcampus.passage.model import (
    DIRECTION_TO_TRANSFER,
    STATE_NAMES,
    STATE_TO_INDEX,
    TRANSFER_TO_DIRECTION,
    load_passage_model,
)

from .spent_real_passage_suite import ReviewedCase, ReviewedSource, discover_reviewed_cases, parse_source
from .spent_trace_passage_replay import (
    _sha256,
    archival_truth_for_session,
    build_spent_feature_sequence,
)


def _state_index(parity: int, direction: str) -> int:
    transfer = DIRECTION_TO_TRANSFER[direction]
    suffix = TRANSFER_TO_DIRECTION[transfer]
    return STATE_TO_INDEX[f"{'odd' if parity else 'even'}_{suffix}"]


def build_reviewed_targets(
    timestamps_ms: np.ndarray,
    reviewed_window: Mapping[str, Any],
    *,
    decision_delay_ms: float,
) -> np.ndarray:
    targets = np.full(len(timestamps_ms), STATE_TO_INDEX["initial"], dtype=np.int64)
    timestamp_list = timestamps_ms.tolist()
    events = sorted(
        reviewed_window.get("events") or (),
        key=lambda row: (float(row["start_seconds"]), float(row["end_seconds"])),
    )
    parity = 0
    previous_step = 0
    current_state = STATE_TO_INDEX["initial"]
    for event in events:
        physical_ms = (
            (float(event["start_seconds"]) + float(event["end_seconds"]))
            * 0.5
            * 1_000.0
        )
        decision_ms = physical_ms + decision_delay_ms
        step = bisect_left(timestamp_list, decision_ms)
        if step >= len(targets):
            # A reviewed crossing can occur very near the recording tail.  In
            # that case there is no causal post-decision target tick to learn
            # from, so retain the pre-event state rather than fabricating one.
            continue
        targets[previous_step:step] = current_state
        parity ^= 1
        current_state = _state_index(parity, str(event["direction"]))
        previous_step = step
    targets[previous_step:] = current_state
    return targets


def build_training_rows(
    cases: Sequence[ReviewedCase],
    *,
    base_model_path: Path,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
    loaded = load_passage_model(base_model_path)
    rows: list[tuple[torch.Tensor, torch.Tensor]] = []
    state_counts = np.zeros(len(STATE_NAMES), dtype=np.int64)
    case_receipts: list[dict[str, Any]] = []
    for case in cases:
        sequence = build_spent_feature_sequence(
            case.trace_path,
            sample_hz=loaded.config.sample_hz,
            history_ms=loaded.config.history_ms,
            scene_config=loaded.config.scene_features,
        )
        reviewed = archival_truth_for_session(case.truth, manifest=case.manifest)
        targets = build_reviewed_targets(
            sequence.timestamps_ms,
            reviewed,
            decision_delay_ms=loaded.config.decision_delay_ms,
        )
        rows.append(
            (
                torch.from_numpy(sequence.features),
                torch.from_numpy(targets),
            )
        )
        state_counts += np.bincount(targets, minlength=len(STATE_NAMES))
        case_receipts.append(
            {
                "window_id": case.window_id,
                "session_id": case.session_id,
                "trace_sha256": _sha256(case.trace_path),
                "manifest_sha256": _sha256(case.manifest_path),
                "truth_sha256": _sha256(case.truth_path),
                "ticks": len(targets),
                "truth_events": len(reviewed["events"]),
            }
        )
    return rows, {
        "event_target_time": "reviewed_interval_midpoint_plus_frozen_decision_delay",
        "cases": case_receipts,
        "state_counts": {
            STATE_NAMES[index]: int(value) for index, value in enumerate(state_counts)
        },
    }


def _collate(
    rows: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    features = pad_sequence([row[0] for row in rows], batch_first=True)
    targets = pad_sequence([row[1] for row in rows], batch_first=True, padding_value=-100)
    lengths = torch.tensor([len(row[1]) for row in rows], dtype=torch.int64)
    return features, targets, lengths


def finetune(
    *,
    base_model_path: Path,
    cases: Sequence[ReviewedCase],
    epochs: int,
    learning_rate: float,
    seed: int,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    if epochs <= 0 or learning_rate <= 0.0:
        raise ValueError("epochs and learning_rate must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    loaded = load_passage_model(base_model_path)
    model = copy.deepcopy(loaded.model)
    rows, dataset_receipt = build_training_rows(cases, base_model_path=base_model_path)
    features, targets, lengths = _collate(rows)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss(ignore_index=-100)
    losses: list[float] = []
    model.train()
    for _epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(features, lengths=lengths)
        loss = loss_function(logits.reshape(-1, len(STATE_NAMES)), targets.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    return model, {
        "epochs": epochs,
        "learning_rate": learning_rate,
        "seed": seed,
        "losses": losses,
        "dataset": dataset_receipt,
    }


def save_finetuned_model(
    *,
    base_model_path: Path,
    model: torch.nn.Module,
    output_path: Path,
    training_receipt: Mapping[str, Any],
) -> dict[str, Any]:
    base_metadata_path = Path(f"{base_model_path}.json")
    metadata = json.loads(base_metadata_path.read_text(encoding="utf-8"))
    metadata["development_finetune"] = {
        "mode": "spent_reviewed_real_tracker_boundary",
        "qualification_eligible": False,
        "base_model_path": str(base_model_path),
        "base_model_sha256": _sha256(base_model_path),
        "base_metadata_sha256": _sha256(base_metadata_path),
        **training_receipt,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    metadata_path = Path(f"{output_path}.json")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "model_path": str(output_path),
        "model_sha256": _sha256(output_path),
        "metadata_path": str(metadata_path),
        "metadata_sha256": _sha256(metadata_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--source", type=parse_source, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20260915)
    args = parser.parse_args()
    sources: Sequence[ReviewedSource] = args.source
    cases = [case for source in sources for case in discover_reviewed_cases(source)]
    if not cases:
        parser.error("no exhaustive replayable reviewed cases were found")
    model, receipt = finetune(
        base_model_path=args.base_model,
        cases=cases,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    artifact = save_finetuned_model(
        base_model_path=args.base_model,
        model=model,
        output_path=args.output,
        training_receipt=receipt,
    )
    print(json.dumps({"artifact": artifact, "training": receipt}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
