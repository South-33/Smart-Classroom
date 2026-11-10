"""Clock-corrected frozen-YOLO backbone transition information gate.

Source receipt truth timestamps are already on the sliced render-manifest local
clock.  V1/V2 subtracted the slice's world-clock start a second time.  This
probe keeps the V2 detector, feature construction, 800/1500 ms causal window,
source families, leave-family-out direction, and acceptance criterion fixed;
only the clock conversion is corrected.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from ultralytics import YOLO

from pipeline.passage.experiment.backbone_transition_information import probe_v2
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
WEIGHTS = probe_v2.WEIGHTS
SOURCE_RECEIPTS = probe_v2.SOURCE_RECEIPTS
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/backbone-transition-information-v3-freeze-20261111.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/backbone-transition-information-v3-result-20261111.json"


def _scene_feature_local(
    model: torch.nn.Module,
    scene: str,
    *,
    event_ms: float,
    direction: str,
) -> torch.Tensor:
    """Use source-receipt event time directly on the manifest-local clock."""

    scene_dir = probe_v2.RENDER_ROOT / scene
    manifest = json.loads((scene_dir / "render-manifest.json").read_text(encoding="utf-8"))
    source_role, destination_role = (
        ("outside", "inside") if direction == "entry" else ("inside", "outside")
    )
    rows_by_role = {
        role: [row for row in manifest["images"] if str(row["role"]) == role]
        for role in (source_role, destination_role)
    }
    source = probe_v2._role_transition(
        model,
        scene_dir,
        rows_by_role[source_role],
        local_event_ms=float(event_ms),
    )
    destination = probe_v2._role_transition(
        model,
        scene_dir,
        rows_by_role[destination_role],
        local_event_ms=float(event_ms),
    )
    return torch.cat((source, destination), dim=0)


def _event_key(event: dict) -> tuple[str | None, str, float]:
    return (
        event.get("actor_id"),
        str(event["direction"]),
        round(float(event["timestamp_ms"]), 3),
    )


def main() -> None:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    if freeze["helper_sha256"] != sha256_file(Path(__file__)):
        raise RuntimeError("helper changed after freeze")
    if freeze["detector_sha256"] != sha256_file(WEIGHTS):
        raise RuntimeError("detector changed after freeze")

    model = YOLO(str(WEIGHTS), task="detect").model.eval()
    pairs = []
    source_bindings = []
    for source_path in SOURCE_RECEIPTS:
        source_bindings.append(
            {"path": str(source_path.relative_to(ROOT)), "sha256": sha256_file(source_path)}
        )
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
            positive_feature = _scene_feature_local(
                model,
                str(positive["scene"]),
                event_ms=float(event["timestamp_ms"]),
                direction=str(event["direction"]),
            )
            control_feature = _scene_feature_local(
                model,
                str(control["scene"]),
                event_ms=float(event["timestamp_ms"]),
                direction=str(event["direction"]),
            )
            pairs.append(
                {
                    "name": group["name"],
                    "source_receipt": source_path.name,
                    "control_type": group.get("control_type"),
                    "same_direction": bool(
                        control_events
                        and str(event["direction"]) == str(control_events[0]["direction"])
                    ),
                    "difference": probe_v2._unit(positive_feature - control_feature),
                }
            )
            print(json.dumps({"phase": "backbone_pair_v3", "name": group["name"], "source": source_path.name}), flush=True)

    sources = sorted({str(pair["source_receipt"]) for pair in pairs})
    scored = []
    for held_source in sources:
        training_pairs = [pair for pair in pairs if pair["source_receipt"] != held_source]
        direction = probe_v2._unit(
            torch.stack([pair["difference"] for pair in training_pairs]).mean(dim=0)
        )
        for pair in pairs:
            if pair["source_receipt"] != held_source:
                continue
            score = float(torch.dot(pair["difference"], direction))
            scored.append(
                {
                    "name": pair["name"],
                    "source_receipt": held_source,
                    "control_type": pair["control_type"],
                    "same_direction": pair["same_direction"],
                    "cosine_to_training_direction": score,
                    "positive_ordered": score > 0.0,
                }
            )

    same = [row for row in scored if row["same_direction"]]
    by_source = {}
    for source in sources:
        rows = [row for row in same if row["source_receipt"] == source]
        if rows:
            by_source[source] = {
                "pairs": len(rows),
                "wins": sum(int(row["positive_ordered"]) for row in rows),
            }
    wins = sum(int(row["positive_ordered"]) for row in same)
    family_all_loss = any(value["pairs"] and value["wins"] == 0 for value in by_source.values())
    criterion = freeze["criterion"]
    passed = (
        len(same) == int(criterion["same_direction_pairs_required"])
        and wins >= int(criterion["same_direction_wins_min"])
        and not family_all_loss
    )
    result = {
        "schema_version": 1,
        "kind": "passage_backbone_transition_information_v3_result",
        "date": "2026-11-11",
        "decision": "backbone_transition_information_pass" if passed else "close_backbone_transition_information",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "detector_sha256": sha256_file(WEIGHTS),
        "source_receipts": source_bindings,
        "feature": freeze["feature"],
        "criterion": criterion,
        "summary": {
            "eligible_pairs": len(scored),
            "same_direction_pairs": len(same),
            "same_direction_wins": wins,
            "source_family_all_loss": family_all_loss,
            "by_source": by_source,
        },
        "comparisons": scored,
        "clock_contract": "source-receipt truth timestamps are sliced render-manifest local; no world_clock_start subtraction",
        "invalidated_predecessor": "pipeline/passage/benchmark/receipts/backbone-transition-information-v2-clock-invalidation-20261111.json",
        "policy": "Consumed rendered clock-correction gate only. Same detector/features/windows/sources/leave-family-out criterion as v2; no threshold search, runtime event emission, reviewed-real replay, or production change.",
        "production_action": "none_P065_retained"
    }
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "summary": result["summary"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
