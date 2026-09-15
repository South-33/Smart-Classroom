"""Frozen-base shared-body residual adapter LOSO screen on spent real data.

This is a research screen, not a production candidate. The 686D passage GRU
is loaded from frozen bytes and never trained. The only trainable module sees
the already-shared bounded anonymous body-relation rows plus detached frozen
base logits and can add a small causal residual to the five state logits.

The experiment is fixed by
``frozen/shared_body_residual_adapter_loso_plan_v1.json``. It performs one
leave-one-session-out fold for each of the six already-spent current-tracker
sessions. It never reads untouched prospective evidence.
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
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[4]
PIPELINE_SRC = ROOT / "pipeline" / "src"
if str(PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(PIPELINE_SRC))

from smartcampus.continuity import ContinuityOwner
from smartcampus.passage.features import (
    BODY_RELATION_FEATURES,
    SceneFeatureStream,
    scene_frame_from_continuity,
)
from smartcampus.passage.model import (
    STATE_NAMES,
    decode_passage_events,
    load_passage_model,
)
from smartcampus.passage.v30_runtime import V30PassageRuntime, V30Track

from .current_tracker_body_relation_gate import _reviewed_case
from .real_recording_v8_replay import _embedding_key, _load_embedding_cache
from .spent_real_passage_finetune import build_reviewed_targets
from .spent_real_shared_body_relation_replay import _zones_from_config
from .spent_trace_passage_replay import (
    _load_jsonl,
    _sha256,
    archival_truth_for_session,
    continuity_streams_from_trace_row,
    score_interval_events,
)


DEFAULT_PLAN = Path(
    "pipeline/validation/experiments/passage_research/frozen/"
    "shared_body_residual_adapter_loso_plan_v1.json"
)
DEFAULT_OUTPUT = Path(
    "output/experiments/passage_research/"
    "_shared_body_residual_adapter_loso_v1.json"
)
DEFAULT_ARTIFACT_DIR = Path(
    "output/experiments/passage_research/shared_body_residual_adapter_loso_v1"
)


@dataclass(frozen=True, slots=True)
class AdapterSequence:
    session_id: str
    features: torch.Tensor
    relations: torch.Tensor
    relation_mask: torch.Tensor
    timestamps_ms: np.ndarray
    targets: torch.Tensor
    reviewed: Mapping[str, Any]
    trace_path: Path
    manifest_path: Path
    truth_path: Path
    selected_embeddings: int


class SharedBodyResidualAdapter(nn.Module):
    """Tiny permutation-invariant relation adapter from the frozen plan."""

    def __init__(self) -> None:
        super().__init__()
        relation_width = len(BODY_RELATION_FEATURES)
        if relation_width != 33:
            raise RuntimeError(f"unexpected body relation width: {relation_width}")
        self.row_encoder = nn.Sequential(
            nn.Linear(relation_width, 16),
            nn.SiLU(),
            nn.Linear(16, 8),
            nn.SiLU(),
        )
        self.temporal = nn.GRU(input_size=22, hidden_size=16, batch_first=True)
        self.residual_head = nn.Linear(16, len(STATE_NAMES))
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def forward(
        self,
        *,
        base_logits: torch.Tensor,
        relations: torch.Tensor,
        relation_mask: torch.Tensor,
    ) -> torch.Tensor:
        if relations.ndim != 4 or relation_mask.ndim != 3:
            raise ValueError("relation adapter expects [B,T,R,F] values and [B,T,R] mask")
        if relations.shape[:3] != relation_mask.shape:
            raise ValueError("relation values and mask shapes do not match")
        if base_logits.shape[:2] != relations.shape[:2]:
            raise ValueError("base logits and relation sequence shapes do not match")

        mask = relation_mask.to(dtype=relations.dtype).unsqueeze(-1)
        encoded = self.row_encoder(relations)
        count = mask.sum(dim=2).clamp_min(1.0)
        mean_pool = (encoded * mask).sum(dim=2) / count

        present = relation_mask.any(dim=2, keepdim=True)
        max_input = encoded.masked_fill(~relation_mask.unsqueeze(-1), float("-inf"))
        max_pool = max_input.max(dim=2).values
        max_pool = torch.where(present, max_pool, torch.zeros_like(max_pool))

        temporal_input = torch.cat(
            (mean_pool, max_pool, base_logits.detach(), present.to(base_logits.dtype)),
            dim=-1,
        )
        recurrent, _hidden = self.temporal(temporal_input)
        delta = self.residual_head(recurrent)
        return base_logits.detach() + delta * present.to(delta.dtype)


def _read_json(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _verify_sha(path: Path, expected: str, *, label: str) -> None:
    actual = _sha256(path)
    if actual != expected:
        raise RuntimeError(f"{label} SHA changed: expected {expected}, got {actual}: {path}")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def _aggregate_scores(scores: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    expected = sum(int(score["expected_events"]) for score in scores)
    matched = sum(int(score["matched_events"]) for score in scores)
    false_events = sum(len(score.get("false_events") or ()) for score in scores)
    precision = matched / max(1, matched + false_events)
    recall = matched / max(1, expected)
    return {
        "expected_events": expected,
        "matched_events": matched,
        "missed_events": expected - matched,
        "false_events": false_events,
        "precision": precision,
        "recall": recall,
        "f1": 2.0 * precision * recall / max(1e-12, precision + recall),
    }


def _decode(
    logits: torch.Tensor,
    timestamps_ms: np.ndarray,
    *,
    transition_matrix: np.ndarray,
    decision_delay_ms: float,
) -> list[dict[str, Any]]:
    rows = decode_passage_events(
        logits.detach().cpu(),
        timestamps_ms,
        decision_delay_ms=decision_delay_ms,
        transition_matrix=transition_matrix,
    )
    for row in rows:
        row["decision_timestamp_ms"] = float(row["timestamp_ms"]) + decision_delay_ms
    return rows


def _build_sequence(
    *,
    case,
    embedding_cache: Mapping[str, np.ndarray],
    loaded,
    zones,
) -> AdapterSequence:
    continuity = ContinuityOwner(run_id=f"adapter-data:{case.session_id}")
    v32 = V30PassageRuntime(
        zones=dict(zones),
        shadow_only=True,
        run_id=f"adapter-data-v32:{case.session_id}",
    )
    feature_stream = SceneFeatureStream(
        sample_hz=loaded.config.sample_hz,
        history_ms=loaded.config.history_ms,
        config=loaded.config.scene_features,
    )

    features: list[tuple[float, ...]] = []
    relations: list[tuple[tuple[float, ...], ...]] = []
    relation_masks: list[tuple[bool, ...]] = []
    timestamps: list[float] = []
    selected_embeddings = 0
    cache_misses = 0

    for order, row in enumerate(_load_jsonl(case.trace_path)):
        sample_index = int(row.get("sample_index", order))
        decision_ms, streams = continuity_streams_from_trace_row(row)
        update = continuity.observe(streams)

        sample = feature_stream.observe(
            scene_frame_from_continuity(update, timestamp_ms=decision_ms)
        )
        if sample is not None:
            features.append(sample.values)
            relations.append(sample.body_relation_values)
            relation_masks.append(sample.body_relation_mask)
            timestamps.append(sample.timestamp_ms)

        candidates: list[
            tuple[tuple[float, float, str, int], str, Any, Any, Mapping[str, Any]]
        ] = []
        rows_by_slot: dict[str, Mapping[str, Any]] = {}
        for stream in streams:
            payload = ((row.get("tracks") or {}).get(stream.slot_id) or {})
            rows_by_slot[stream.slot_id] = payload
            by_raw = {int(item["track_id"]): item for item in payload.get("tracks") or ()}
            for track in stream.tracks:
                source = by_raw.get(int(track.track_id))
                if source is None:
                    continue
                timestamp_ms = float(source.get("timestamp_ms", stream.timestamp_ms))
                decision = v32.embedding_schedule_decision(
                    stream.slot_id,
                    int(track.track_id),
                    timestamp_ms,
                    camera_role=stream.camera_role,
                    bbox=track.bbox,
                    frame_size=stream.frame_size,
                )
                if decision is not None:
                    candidates.append(
                        (
                            (*decision.priority, stream.slot_id, int(track.track_id)),
                            stream.slot_id,
                            track,
                            decision,
                            source,
                        )
                    )
        candidates.sort(key=lambda item: item[0])
        selected = candidates[: v32.max_embed_batch]
        v32.record_embedding_batch(
            [decision for _priority, _slot, _track, decision, _source in selected],
            eligible_count=len(candidates),
        )

        selected_vectors: dict[tuple[str, int], np.ndarray] = {}
        for _priority, slot_id, track, _decision, source in selected:
            raw_track_id = int(track.track_id)
            slot_payload = rows_by_slot.get(slot_id) or {}
            timestamp_ms = float(
                source.get("timestamp_ms", slot_payload.get("timestamp_ms", 0.0))
            )
            key = _embedding_key(
                case.session_id,
                sample_index,
                slot_id,
                raw_track_id,
                timestamp_ms,
            )
            vector = embedding_cache.get(key)
            if vector is None:
                cache_misses += 1
                continue
            selected_embeddings += 1
            selected_vectors[(slot_id, raw_track_id)] = vector
            continuity_id = continuity.continuity_id_for_raw(slot_id, raw_track_id)
            if continuity_id is None or not continuity.record_body_embedding(
                continuity_id,
                timestamp_ms=timestamp_ms,
                embedding=vector,
            ):
                raise RuntimeError(
                    f"body embedding could not bind to current continuity: "
                    f"{case.session_id} {slot_id}/{raw_track_id}"
                )

        v32_tracks: list[V30Track] = []
        active_keys: set[tuple[str, int]] = set()
        for stream in streams:
            payload = rows_by_slot[stream.slot_id]
            by_raw = {int(item["track_id"]): item for item in payload.get("tracks") or ()}
            for track in stream.tracks:
                raw_track_id = int(track.track_id)
                source = by_raw.get(raw_track_id)
                if source is None:
                    continue
                timestamp_ms = float(source.get("timestamp_ms", stream.timestamp_ms))
                v32_tracks.append(
                    V30Track(
                        slot_id=stream.slot_id,
                        camera_role=stream.camera_role,
                        raw_track_id=raw_track_id,
                        timestamp_ms=timestamp_ms,
                        frame_index=int(source.get("frame_index", stream.frame_index)),
                        bbox=track.bbox,
                        frame_size=stream.frame_size,
                        embedding=selected_vectors.get((stream.slot_id, raw_track_id)),
                    )
                )
                active_keys.add((stream.slot_id, raw_track_id))
        observed_slots = {stream.slot_id for stream in streams}
        v32.observe_cycle(
            v32_tracks,
            timestamp_ms=decision_ms,
            observed_slots=observed_slots,
        )
        v32.retain_identity_links(
            active_keys,
            timestamp_ms=decision_ms,
            observed_slots=observed_slots,
        )

    if cache_misses:
        raise RuntimeError(f"{case.session_id} has {cache_misses} selected cache misses")
    timestamps_array = np.asarray(timestamps, dtype=np.float64)
    reviewed = archival_truth_for_session(case.truth, manifest=case.manifest)
    targets = build_reviewed_targets(
        timestamps_array,
        reviewed,
        decision_delay_ms=loaded.config.decision_delay_ms,
    )
    return AdapterSequence(
        session_id=case.session_id,
        features=torch.tensor(np.asarray(features, dtype=np.float32)),
        relations=torch.tensor(np.asarray(relations, dtype=np.float32)),
        relation_mask=torch.tensor(np.asarray(relation_masks, dtype=np.bool_)),
        timestamps_ms=timestamps_array,
        targets=torch.tensor(targets, dtype=torch.long),
        reviewed=reviewed,
        trace_path=case.trace_path,
        manifest_path=case.manifest_path,
        truth_path=case.truth_path,
        selected_embeddings=selected_embeddings,
    )


@torch.inference_mode()
def _base_logits(loaded, sequence: AdapterSequence) -> torch.Tensor:
    return loaded.model(sequence.features.unsqueeze(0))[0].detach()


def _train_fold(
    *,
    rows: Sequence[AdapterSequence],
    base_logits: Mapping[str, torch.Tensor],
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    gradient_clip_norm: float,
    seed: int,
) -> tuple[SharedBodyResidualAdapter, list[float]]:
    _seed_everything(seed)
    adapter = SharedBodyResidualAdapter()
    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    total_ticks = sum(len(row.targets) for row in rows)
    losses: list[float] = []
    adapter.train()
    for _epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), dtype=torch.float32)
        for row in rows:
            logits = adapter(
                base_logits=base_logits[row.session_id].unsqueeze(0),
                relations=row.relations.unsqueeze(0),
                relation_mask=row.relation_mask.unsqueeze(0),
            )[0]
            total_loss = total_loss + F.cross_entropy(
                logits,
                row.targets,
                reduction="sum",
            )
        loss = total_loss / float(total_ticks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=gradient_clip_norm)
        optimizer.step()
        losses.append(float(loss.detach()))
    adapter.eval()
    return adapter, losses


def _save_adapter(adapter: nn.Module, path: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(adapter.state_dict(), path)
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "bytes": path.stat().st_size,
    }


def run_screen(
    *,
    plan_path: Path,
    output_path: Path,
    artifact_dir: Path,
) -> dict[str, Any]:
    torch.set_num_threads(1)
    plan = _read_json(plan_path)
    base_spec = plan["base_model"]
    boundary = plan["evidence_boundary"]
    training = plan["training"]
    acceptance = plan["evaluation"]["aggregate_acceptance"]

    base_model_path = Path(str(base_spec["path"]))
    base_metadata_path = Path(f"{base_model_path}.json")
    gate_path = Path(str(boundary["body_relation_gate_receipt"]))
    control_path = Path(str(boundary["feature_only_failure_receipt"]))
    config_path = Path(str(boundary["config_path"]))
    _verify_sha(base_model_path, str(base_spec["sha256"]), label="base model")
    _verify_sha(
        base_metadata_path,
        str(base_spec["metadata_sha256"]),
        label="base metadata",
    )
    _verify_sha(
        gate_path,
        str(boundary["body_relation_gate_sha256"]),
        label="body relation gate",
    )
    _verify_sha(
        control_path,
        str(boundary["feature_only_failure_receipt_sha256"]),
        label="feature-only failure receipt",
    )
    _verify_sha(config_path, str(boundary["config_sha256"]), label="runtime config")

    loaded = load_passage_model(base_model_path)
    for parameter in loaded.model.parameters():
        parameter.requires_grad_(False)
    gate = _read_json(gate_path)
    control = _read_json(control_path)
    gate_by_session = {str(row["session_id"]): row for row in gate.get("cases") or ()}
    control_cases = list(control.get("cases") or ())
    if len(control_cases) != 6 or len(gate_by_session) != 6:
        raise RuntimeError("frozen LOSO screen requires exactly six spent sessions")
    zones = _zones_from_config(config_path)
    personvit_model_path = Path(str(gate["personvit_model_path"]))
    _verify_sha(
        personvit_model_path,
        str(gate["personvit_model_sha256"]),
        label="PersonViT model",
    )

    sequences: list[AdapterSequence] = []
    sequence_receipts: list[dict[str, Any]] = []
    for control_case in control_cases:
        case = _reviewed_case(control_case)
        gate_case = gate_by_session[case.session_id]
        cache_meta = gate_case["cache"]["cache"]
        cache_path = Path(str(cache_meta["path"]))
        _verify_sha(cache_path, str(cache_meta["sha256"]), label=f"{case.session_id} cache")
        cache, _metadata = _load_embedding_cache(cache_path, model_path=personvit_model_path)
        sequence = _build_sequence(
            case=case,
            embedding_cache=cache,
            loaded=loaded,
            zones=zones,
        )
        sequences.append(sequence)
        sequence_receipts.append(
            {
                "session_id": sequence.session_id,
                "trace_path": str(sequence.trace_path),
                "trace_sha256": _sha256(sequence.trace_path),
                "manifest_sha256": _sha256(sequence.manifest_path),
                "truth_sha256": _sha256(sequence.truth_path),
                "ticks": len(sequence.timestamps_ms),
                "truth_events": len(sequence.reviewed.get("events") or ()),
                "ticks_with_relations": int(sequence.relation_mask.any(dim=1).sum().item()),
                "selected_embeddings": sequence.selected_embeddings,
                "embedding_cache_sha256": str(cache_meta["sha256"]),
            }
        )

    base_logits = {row.session_id: _base_logits(loaded, row) for row in sequences}
    base_scores: list[dict[str, Any]] = []
    base_rows: list[dict[str, Any]] = []
    for row in sequences:
        events = _decode(
            base_logits[row.session_id],
            row.timestamps_ms,
            transition_matrix=loaded.transition_matrix,
            decision_delay_ms=loaded.config.decision_delay_ms,
        )
        score = score_interval_events(events, row.reviewed, tolerance_ms=1500.0)
        base_scores.append(score)
        base_rows.append({"session_id": row.session_id, "events": events, "score": score})

    probe = SharedBodyResidualAdapter()
    parameter_count = _parameter_count(probe)
    if parameter_count > int(plan["adapter"]["trainable_parameter_limit"]):
        raise RuntimeError(f"adapter has too many trainable parameters: {parameter_count}")

    fold_rows: list[dict[str, Any]] = []
    held_scores: list[dict[str, Any]] = []
    seed = int(training["seed"])
    for held in sequences:
        train_rows = [row for row in sequences if row.session_id != held.session_id]
        adapter, losses = _train_fold(
            rows=train_rows,
            base_logits=base_logits,
            epochs=int(training["epochs"]),
            learning_rate=float(training["learning_rate"]),
            weight_decay=float(training["weight_decay"]),
            gradient_clip_norm=float(training["gradient_clip_norm"]),
            seed=seed,
        )
        artifact = _save_adapter(adapter, artifact_dir / f"held_{held.session_id}.pt")
        with torch.inference_mode():
            adapted_logits = adapter(
                base_logits=base_logits[held.session_id].unsqueeze(0),
                relations=held.relations.unsqueeze(0),
                relation_mask=held.relation_mask.unsqueeze(0),
            )[0]
            no_relation_logits = adapter(
                base_logits=base_logits[held.session_id].unsqueeze(0),
                relations=torch.zeros_like(held.relations).unsqueeze(0),
                relation_mask=torch.zeros_like(held.relation_mask).unsqueeze(0),
            )[0]
        fallback_exact = torch.equal(no_relation_logits, base_logits[held.session_id])
        if not fallback_exact:
            raise RuntimeError("adapter changed frozen-base logits when no relation was present")
        events = _decode(
            adapted_logits,
            held.timestamps_ms,
            transition_matrix=loaded.transition_matrix,
            decision_delay_ms=loaded.config.decision_delay_ms,
        )
        score = score_interval_events(events, held.reviewed, tolerance_ms=1500.0)
        held_scores.append(score)
        fold_rows.append(
            {
                "held_session_id": held.session_id,
                "training_sessions": [row.session_id for row in train_rows],
                "training_loss_first": losses[0],
                "training_loss_last": losses[-1],
                "training_losses": losses,
                "artifact": artifact,
                "no_relation_fallback_exact": fallback_exact,
                "events": events,
                "score": score,
            }
        )

    base_aggregate = _aggregate_scores(base_scores)
    loso_aggregate = _aggregate_scores(held_scores)
    zero_truth_sessions = {
        row.session_id for row in sequences if not (row.reviewed.get("events") or ())
    }
    negative_quiet = all(
        len(fold["events"]) == 0
        for fold in fold_rows
        if fold["held_session_id"] in zero_truth_sessions
    )
    passed = (
        loso_aggregate["matched_events"] >= int(acceptance["minimum_matched_truth_events"])
        and loso_aggregate["false_events"] <= int(acceptance["maximum_false_events"])
        and loso_aggregate["f1"] >= float(acceptance["minimum_f1"])
        and loso_aggregate["f1"] > base_aggregate["f1"]
        and negative_quiet
    )

    result = {
        "schema_version": 1,
        "mode": "shared_body_residual_adapter_loso_screen",
        "qualification_eligible": False,
        "passed_frozen_spent_screen": passed,
        "decision": (
            "freeze_one_spent_only_adapter_then_require_new_evidence"
            if passed
            else "reject_residual_adapter_family_without_rescue"
        ),
        "plan_path": str(plan_path),
        "plan_sha256": _sha256(plan_path),
        "base_model": {
            "path": str(base_model_path),
            "sha256": _sha256(base_model_path),
            "metadata_sha256": _sha256(base_metadata_path),
        },
        "adapter_parameter_count": parameter_count,
        "dataset": sequence_receipts,
        "base_same_trace": {"aggregate": base_aggregate, "cases": base_rows},
        "loso": {
            "aggregate": loso_aggregate,
            "both_zero_truth_sessions_quiet": negative_quiet,
            "folds": fold_rows,
        },
        "acceptance": acceptance,
        "limitations": [
            "All six sessions are already-spent development evidence.",
            "Each held session is excluded from adapter training for its fold, but all model-family decisions were informed by earlier spent-real diagnostics.",
            "No raw PersonViT embedding is an adapter input; the model sees only the shared bounded relation schema.",
            "A passing LOSO screen is not qualification. Relation-bearing fresh evidence and untouched candidate-blind real evidence remain required.",
            "V32 remains the production passage implementation regardless of this result.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    args = parser.parse_args()
    result = run_screen(
        plan_path=args.plan,
        output_path=args.output,
        artifact_dir=args.artifact_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
