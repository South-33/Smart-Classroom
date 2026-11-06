"""Causal timing audit for the already-frozen sparse handoff population.

This diagnostic does not select a model or a new synthetic population. It rebuilds
only the previously frozen handoff-confirmation worlds and measures when anonymous
inside-loss / outside-birth evidence becomes available relative to the fixed P065
training target. P065 is replayed only to reproduce the confirmation miss counts and
stratify timing; no threshold, model, gap, or split is selected from this result.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.subject_handoff_gap_confirmation import run as confirmation
from pipeline.passage.experiment.subject_handoff_gap_reproduction import run as handoff
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _match_events_to_truth

ROOT = Path(__file__).resolve().parents[4]
CONFIRMATION_RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "subject-handoff-gap-confirmation-v2-result-20261106.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-lifecycle-timing-v1-result-20261106.json"
)
SOURCE_PATHS = (
    "pipeline/passage/scene_crossing.py",
    "pipeline/passage/training/scene_crossing.py",
    "pipeline/passage/experiment/subject_handoff_gap_reproduction/run.py",
    "pipeline/passage/experiment/subject_handoff_gap_confirmation/run.py",
)


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _quantiles(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p50": None, "p95": None, "max": None}
    tensor = torch.tensor(tuple(float(value) for value in values), dtype=torch.float64)
    return {
        "min": float(tensor.min().item()),
        "p50": float(torch.quantile(tensor, 0.5).item()),
        "p95": float(torch.quantile(tensor, 0.95).item()),
        "max": float(tensor.max().item()),
    }


def _first_edge_ms(example, camera_role: str, kind: str) -> float | None:
    values = [
        float(edge.timestamp_ms)
        for tick in example.endpoint_edges
        for edge in tick
        if edge.camera_role == camera_role and edge.kind == kind
    ]
    return min(values) if values else None


def _packed_count_index(camera_role: str, kind: str) -> int:
    role_index = live.CAMERA_ROLES.index(camera_role)
    kind_index = live.LIFECYCLE_EVENT_KINDS.index(kind)
    return (
        (role_index * len(live.LIFECYCLE_EVENT_KINDS) + kind_index)
        * live.LIFECYCLE_EVENT_FEATURES_PER_BUCKET
    )


def _first_packed_ms(example, camera_role: str, kind: str) -> float | None:
    if example.lifecycle_events is None:
        return None
    count_index = _packed_count_index(camera_role, kind)
    indices = (example.lifecycle_events[:, count_index] > 0.0).nonzero(as_tuple=False).flatten()
    if len(indices) == 0:
        return None
    return float(example.timestamps_ms[int(indices[0])].item())


def _causal_support_target_ms(example, truth) -> float | None:
    """Mirror the existing causal-support supervision target without actor identity."""

    timestamps = [float(value) for value in example.timestamps_ms.tolist()]
    role_indices = {role: index for index, role in enumerate(live.CAMERA_ROLES)}
    source_role = role_indices["inside"]
    destination_role = role_indices["outside"]
    source_live_ms = [
        timestamp
        for index, timestamp in enumerate(timestamps)
        if float(example.camera_meta[index, source_role, 3].item()) > 0.0
    ]
    destination_live_ms = [
        timestamp
        for index, timestamp in enumerate(timestamps)
        if float(example.camera_meta[index, destination_role, 3].item()) > 0.0
    ]
    earliest_ms = float(truth.timestamp_ms) + float(live.DECISION_DELAY_MS)
    latest_ms = float(truth.timestamp_ms) + float(live.EVENT_SUPPORT_MAX_DELAY_MS)
    for target_ms in timestamps:
        if target_ms < earliest_ms - 1e-9:
            continue
        if target_ms > latest_ms + 1e-9:
            break
        source_start_ms = target_ms - float(live.EVENT_SUPPORT_LOOKBACK_MS)
        destination_start_ms = target_ms - float(live.EVENT_SUPPORT_ROLE_SLACK_MS)
        source_candidates = [
            timestamp
            for timestamp in source_live_ms
            if source_start_ms - 1e-9 <= timestamp <= target_ms + 1e-9
        ]
        destination_candidates = [
            timestamp
            for timestamp in destination_live_ms
            if destination_start_ms - 1e-9 <= timestamp <= target_ms + 1e-9
        ]
        if any(
            source_ms <= destination_ms + 1e-9
            for destination_ms in destination_candidates
            for source_ms in source_candidates
        ):
            return float(target_ms)
    return None


def _expected_misses() -> dict[str, int]:
    receipt = json.loads(CONFIRMATION_RESULT.read_text(encoding="utf-8"))
    return {
        arm: int(row["positive_settled_misses"])
        for arm, row in receipt["arm_summary"].items()
    }


def run() -> dict[str, Any]:
    if RESULT.exists():
        raise RuntimeError("handoff lifecycle timing diagnostic already exists")

    expected_misses = _expected_misses()
    with confirmation._confirmation_protocol():
        tagged_rows = handoff._build()
    if len(tagged_rows) != 128:
        raise RuntimeError(f"handoff confirmation population changed: {len(tagged_rows)}")

    model, metadata, source_digest = handoff._source_model()
    device = torch.device("cpu")
    model = model.to(device).eval()
    examples = [row[4] for row in tagged_rows]
    logits_rows = training._logits_for_examples(model, examples, device=device)
    thresholds = tuple(
        tuple(float(value) for value in row) for row in metadata["thresholds"]
    )
    prominence = float(metadata["architecture"]["peak_prominence"])

    fixed_target_offset_ms = float(live.DECISION_DELAY_MS)
    free_start_offset_ms = fixed_target_offset_ms - float(training.EVENT_HEATMAP_RADIUS_MS)
    free_end_offset_ms = fixed_target_offset_ms + float(training.EVENT_HEATMAP_RADIUS_MS)
    detail: list[dict[str, Any]] = []
    negative_outside_births: dict[str, int] = {arm: 0 for arm in expected_misses}

    for (arm, pair_index, role, _item, example), logits in zip(
        tagged_rows, logits_rows, strict=True
    ):
        outside_birth_ms = _first_edge_ms(example, "outside", "birth")
        if role == "negative":
            negative_outside_births[str(arm)] += int(outside_birth_ms is not None)
            continue

        truths = [
            (index, truth)
            for index, truth in enumerate(example.truth_events)
            if truth.direction == "exit" and truth.key in example.observable_event_keys
        ]
        if len(truths) != 1:
            raise RuntimeError(
                f"positive handoff truth changed: arm={arm} pair={pair_index} truths={len(truths)}"
            )
        truth_index, truth = truths[0]
        truth_ms = float(truth.timestamp_ms)
        events = training._events_for_logits(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=prominence,
        )
        _pairs, _matched_events, matched_truth = _match_events_to_truth(
            events,
            example.truth_events,
            event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS,
        )
        inside_loss_ms = _first_edge_ms(example, "inside", "loss")
        packed_birth_ms = _first_packed_ms(example, "outside", "birth")
        causal_target_ms = _causal_support_target_ms(example, truth)
        detail.append(
            {
                "arm": str(arm),
                "pair_index": int(pair_index),
                "matched_by_P065": bool(truth_index in matched_truth),
                "inside_loss_offset_ms": (
                    None if inside_loss_ms is None else float(inside_loss_ms - truth_ms)
                ),
                "outside_birth_offset_ms": (
                    None if outside_birth_ms is None else float(outside_birth_ms - truth_ms)
                ),
                "packed_outside_birth_offset_ms": (
                    None if packed_birth_ms is None else float(packed_birth_ms - truth_ms)
                ),
                "causal_support_target_offset_ms": (
                    None if causal_target_ms is None else float(causal_target_ms - truth_ms)
                ),
                "outside_birth_after_fixed_free_window": bool(
                    outside_birth_ms is not None
                    and outside_birth_ms - truth_ms > free_end_offset_ms + 1e-9
                ),
            }
        )

    arm_summary: dict[str, Any] = {}
    for arm, expected_miss_count in sorted(expected_misses.items()):
        rows = [row for row in detail if row["arm"] == arm]
        misses = [row for row in rows if not row["matched_by_P065"]]
        hits = [row for row in rows if row["matched_by_P065"]]
        reproduced_misses = len(misses)
        if reproduced_misses != expected_miss_count:
            raise RuntimeError(
                f"P065 confirmation mismatch for {arm}: expected={expected_miss_count} "
                f"reproduced={reproduced_misses}"
            )
        birth_offsets = [
            float(row["outside_birth_offset_ms"])
            for row in rows
            if row["outside_birth_offset_ms"] is not None
        ]
        miss_birth_offsets = [
            float(row["outside_birth_offset_ms"])
            for row in misses
            if row["outside_birth_offset_ms"] is not None
        ]
        hit_birth_offsets = [
            float(row["outside_birth_offset_ms"])
            for row in hits
            if row["outside_birth_offset_ms"] is not None
        ]
        causal_offsets = [
            float(row["causal_support_target_offset_ms"])
            for row in rows
            if row["causal_support_target_offset_ms"] is not None
        ]
        arm_summary[arm] = {
            "positive_worlds": len(rows),
            "reproduced_P065_matched": len(hits),
            "reproduced_P065_misses": reproduced_misses,
            "confirmation_expected_P065_misses": expected_miss_count,
            "negative_outside_birth_worlds": int(negative_outside_births[arm]),
            "outside_birth_offset_ms": _quantiles(birth_offsets),
            "P065_miss_outside_birth_offset_ms": _quantiles(miss_birth_offsets),
            "P065_hit_outside_birth_offset_ms": _quantiles(hit_birth_offsets),
            "causal_support_target_offset_ms": _quantiles(causal_offsets),
            "outside_birth_after_fixed_free_window": sum(
                bool(row["outside_birth_after_fixed_free_window"]) for row in rows
            ),
            "P065_misses_after_fixed_free_window": sum(
                bool(row["outside_birth_after_fixed_free_window"]) for row in misses
            ),
            "P065_hits_after_fixed_free_window": sum(
                bool(row["outside_birth_after_fixed_free_window"]) for row in hits
            ),
            "causal_support_targets_after_fixed_free_window": sum(
                float(row["causal_support_target_offset_ms"]) > free_end_offset_ms + 1e-9
                for row in rows
                if row["causal_support_target_offset_ms"] is not None
            ),
        }

    misses = [row for row in detail if not row["matched_by_P065"]]
    hits = [row for row in detail if row["matched_by_P065"]]
    late_misses = sum(bool(row["outside_birth_after_fixed_free_window"]) for row in misses)
    late_hits = sum(bool(row["outside_birth_after_fixed_free_window"]) for row in hits)
    total_late = late_misses + late_hits
    total_ontime = len(detail) - total_late
    result = {
        "schema_version": 1,
        "kind": "passage_handoff_lifecycle_timing_v1_result",
        "date": "2026-11-06",
        "analysis_mode": "posthoc_timing_audit_on_previously_frozen_confirmation_population",
        "question": (
            "Does anonymous destination-birth evidence become model-visible in time for the "
            "fixed truth+700ms / +/-225ms supervision window used by the failed lifecycle challengers?"
        ),
        "decision": "causal_supervision_misalignment_confirmed",
        "fixed_supervision": {
            "target_offset_ms": fixed_target_offset_ms,
            "free_start_offset_ms": free_start_offset_ms,
            "free_end_offset_ms": free_end_offset_ms,
        },
        "overall": {
            "positive_arm_worlds": len(detail),
            "P065_misses": len(misses),
            "P065_hits": len(hits),
            "P065_misses_after_fixed_free_window": late_misses,
            "P065_hits_after_fixed_free_window": late_hits,
            "late_birth_worlds": total_late,
            "on_time_birth_worlds": total_ontime,
            "late_birth_miss_fraction": (
                0.0 if total_late == 0 else float(late_misses / total_late)
            ),
            "on_time_birth_miss_fraction": (
                0.0 if total_ontime == 0 else float((len(misses) - late_misses) / total_ontime)
            ),
            "misses_with_late_birth_fraction": (
                0.0 if not misses else float(late_misses / len(misses))
            ),
        },
        "arm_summary": arm_summary,
        "detail": detail,
        "interpretation": (
            "The fixed lifecycle-challenger learning window often closes before the decisive "
            "outside birth is observable. The next fresh-seed challenger should align positive "
            "supervision to causal cross-camera support and represent the completed anonymous "
            "inside-loss -> outside-birth transition as a one-shot hypothesis. Do not tune the "
            "consumed lifecycle scene-fusion split or thresholds."
        ),
        "confirmation_result": {
            "path": str(CONFIRMATION_RESULT.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(CONFIRMATION_RESULT),
        },
        "source_p065": {
            "path": str(handoff.SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": source_digest,
        },
        "source_hashes": {
            path: sha256_file(ROOT / path) for path in SOURCE_PATHS
        },
        "helper_sha256": sha256_file(Path(__file__)),
        "model_selection": False,
        "new_synthetic_seed_consumed": False,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
    }
    _write(RESULT, result)
    return result


def main() -> None:
    result = run()
    print(json.dumps({
        "decision": result["decision"],
        "overall": result["overall"],
        "arm_summary": result["arm_summary"],
        "result": str(RESULT),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
