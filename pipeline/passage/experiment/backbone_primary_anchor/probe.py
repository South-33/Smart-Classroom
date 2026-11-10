"""Consumed-family gate for a bounded primary-anchored backbone complement.

The gate asks whether a single clock-corrected YOLO-backbone transition feature,
settled 1.5 s after an already-known primary crossing, can distinguish a second
same-direction crossing from a retreat.  It never receives the second event
timestamp.  Thresholds are derived only from other consumed source families.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from ultralytics import YOLO

from pipeline.passage.experiment.backbone_transition_information import probe_v2, probe_v3
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
WEIGHTS = probe_v2.WEIGHTS
SOURCE_RECEIPTS = probe_v2.SOURCE_RECEIPTS
FRESH_RESULT = ROOT / "pipeline/passage/benchmark/receipts/backbone-transition-fresh-holdout-v2-result-20261111.json"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/backbone-primary-anchor-v1-freeze-20261111.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/backbone-primary-anchor-v1-result-20261111.json"


def _event_key(event: dict) -> tuple[str | None, str, float]:
    return (
        event.get("actor_id"),
        str(event["direction"]),
        round(float(event["timestamp_ms"]), 3),
    )


def _unit(vector: torch.Tensor) -> torch.Tensor:
    return vector / vector.norm().clamp_min(1e-12)


def _load_pairs(model: torch.nn.Module) -> list[dict]:
    pairs: list[dict] = []
    for source_path in SOURCE_RECEIPTS:
        source = json.loads(source_path.read_text(encoding="utf-8"))
        for group in source.get("groups", []):
            positive = group["arms"]["positive"]
            control = group["arms"]["control"]
            positive_events = list(positive.get("truth_events") or ())
            control_events = list(control.get("truth_events") or ())
            control_keys = {_event_key(event) for event in control_events}
            extra = [event for event in positive_events if _event_key(event) not in control_keys]
            if len(positive_events) != len(control_events) + 1 or len(extra) != 1:
                continue
            event = extra[0]
            anchors = [
                candidate
                for candidate in control_events
                if str(candidate["direction"]) == str(event["direction"])
            ]
            if not anchors:
                continue
            anchor = min(
                anchors,
                key=lambda candidate: abs(
                    float(candidate["timestamp_ms"]) - float(event["timestamp_ms"])
                ),
            )
            if float(anchor["timestamp_ms"]) > float(event["timestamp_ms"]):
                continue

            positive_event_feature = probe_v3._scene_feature_local(
                model,
                str(positive["scene"]),
                event_ms=float(event["timestamp_ms"]),
                direction=str(event["direction"]),
            )
            control_event_feature = probe_v3._scene_feature_local(
                model,
                str(control["scene"]),
                event_ms=float(event["timestamp_ms"]),
                direction=str(event["direction"]),
            )
            positive_anchor_feature = probe_v3._scene_feature_local(
                model,
                str(positive["scene"]),
                event_ms=float(anchor["timestamp_ms"]),
                direction=str(event["direction"]),
            )
            control_anchor_feature = probe_v3._scene_feature_local(
                model,
                str(control["scene"]),
                event_ms=float(anchor["timestamp_ms"]),
                direction=str(event["direction"]),
            )
            pairs.append(
                {
                    "name": str(group["name"]),
                    "source_receipt": source_path.name,
                    "direction": str(event["direction"]),
                    "gap_ms": float(event["timestamp_ms"]) - float(anchor["timestamp_ms"]),
                    "event_difference": _unit(
                        positive_event_feature - control_event_feature
                    ),
                    "positive_anchor": positive_anchor_feature,
                    "control_anchor": control_anchor_feature,
                }
            )
    return pairs


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def main() -> None:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    if freeze["helper_sha256"] != sha256_file(Path(__file__)):
        raise RuntimeError("helper changed after freeze")
    if freeze["detector_sha256"] != sha256_file(WEIGHTS):
        raise RuntimeError("detector changed after freeze")
    fresh = json.loads(FRESH_RESULT.read_text(encoding="utf-8"))
    if fresh.get("decision") != "fresh_backbone_transition_pass":
        raise RuntimeError("fresh-v2 event-centered gate did not pass; primary-anchor gate is not authorized")
    if freeze["fresh_result_sha256"] != sha256_file(FRESH_RESULT):
        raise RuntimeError("fresh-v2 result changed after primary-anchor freeze")

    model = YOLO(str(WEIGHTS), task="detect").model.eval()
    pairs = _load_pairs(model)
    sources = sorted({str(pair["source_receipt"]) for pair in pairs})
    scored: list[dict] = []
    for held_source in sources:
        training_pairs = [
            pair for pair in pairs if pair["source_receipt"] != held_source
        ]
        direction = _unit(
            torch.stack([pair["event_difference"] for pair in training_pairs]).mean(dim=0)
        )
        training_positive = [
            float(torch.dot(pair["positive_anchor"], direction))
            for pair in training_pairs
        ]
        training_control = [
            float(torch.dot(pair["control_anchor"], direction))
            for pair in training_pairs
        ]
        threshold = 0.5 * (
            _median(training_positive) + _median(training_control)
        )
        for pair in pairs:
            if pair["source_receipt"] != held_source:
                continue
            positive_score = float(torch.dot(pair["positive_anchor"], direction))
            control_score = float(torch.dot(pair["control_anchor"], direction))
            scored.append(
                {
                    "name": pair["name"],
                    "source_receipt": held_source,
                    "direction": pair["direction"],
                    "gap_ms": pair["gap_ms"],
                    "positive_score": positive_score,
                    "control_score": control_score,
                    "threshold": threshold,
                    "pair_ordered": positive_score > control_score,
                    "strict_pair_correct": (
                        positive_score > threshold and control_score <= threshold
                    ),
                }
            )

    strict_wins = sum(int(row["strict_pair_correct"]) for row in scored)
    ordered_wins = sum(int(row["pair_ordered"]) for row in scored)
    by_source = {}
    for source in sources:
        rows = [row for row in scored if row["source_receipt"] == source]
        if rows:
            by_source[source] = {
                "pairs": len(rows),
                "strict_wins": sum(int(row["strict_pair_correct"]) for row in rows),
                "ordered_wins": sum(int(row["pair_ordered"]) for row in rows),
            }
    family_all_loss = any(
        value["pairs"] and value["strict_wins"] == 0
        for value in by_source.values()
    )
    criterion = freeze["criterion"]
    passed = (
        len(scored) == int(criterion["pairs_required"])
        and strict_wins >= int(criterion["strict_wins_min"])
        and ordered_wins >= int(criterion["ordered_wins_min"])
        and not family_all_loss
    )
    result = {
        "schema_version": 1,
        "kind": "passage_backbone_primary_anchor_v1_result",
        "date": "2026-11-11",
        "decision": (
            "primary_anchor_information_pass"
            if passed
            else "close_primary_anchor_scalar"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "detector_sha256": sha256_file(WEIGHTS),
        "fresh_result_sha256": sha256_file(FRESH_RESULT),
        "criterion": criterion,
        "summary": {
            "pairs": len(scored),
            "strict_wins": strict_wins,
            "ordered_wins": ordered_wins,
            "source_family_all_loss": family_all_loss,
            "by_source": by_source,
        },
        "comparisons": scored,
        "feature": freeze["feature"],
        "policy": (
            "Consumed synthetic families only. Primary truth time is used as a "
            "proxy anchor for the already-counted event; the second crossing time "
            "is never provided to the anchored feature. Family-held-out median "
            "threshold only; no reviewed-real selection or production change."
        ),
        "production_action": "none_P065_retained",
    }
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {"decision": result["decision"], "summary": result["summary"]},
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
