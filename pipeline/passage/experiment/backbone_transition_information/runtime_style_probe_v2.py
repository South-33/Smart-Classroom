"""Clock-corrected arm-independent frozen-YOLO transition information gate.

This is the runtime-style v1 protocol with one scientific correction only:
source-receipt truth timestamps are already on each sliced render manifest's
local clock, so feature extraction uses probe_v3._scene_feature_local and does
not subtract diagnostic_window.world_clock_start_ms again.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from ultralytics import YOLO

from pipeline.passage.experiment.backbone_transition_information import probe_v2, probe_v3
from pipeline.passage.experiment.backbone_transition_information.runtime_style_probe import (
    _event_key,
    _transition_only,
    _unit,
)
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/backbone-transition-runtime-style-v2-freeze-20261111.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/backbone-transition-runtime-style-v2-result-20261111.json"


def main() -> None:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    if freeze["helper_sha256"] != sha256_file(Path(__file__)):
        raise RuntimeError("helper changed after freeze")
    if freeze["v3_helper_sha256"] != sha256_file(Path(probe_v3.__file__)):
        raise RuntimeError("bound v3 feature helper changed")
    if freeze["detector_sha256"] != sha256_file(probe_v2.WEIGHTS):
        raise RuntimeError("detector changed after freeze")

    model = YOLO(str(probe_v2.WEIGHTS), task="detect").model.eval()
    rows = []
    source_bindings = []
    for source_path in probe_v2.SOURCE_RECEIPTS:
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
            same_direction = bool(
                control_events
                and str(event["direction"]) == str(control_events[0]["direction"])
            )
            for label, arm in ((1, positive), (0, control)):
                full = probe_v3._scene_feature_local(
                    model,
                    str(arm["scene"]),
                    event_ms=float(event["timestamp_ms"]),
                    direction=str(event["direction"]),
                )
                rows.append(
                    {
                        "name": group["name"],
                        "source_receipt": source_path.name,
                        "control_type": group.get("control_type"),
                        "same_direction": same_direction,
                        "label": label,
                        "feature": _transition_only(full),
                    }
                )
            print(
                json.dumps(
                    {"phase": "runtime_style_pair_v2", "name": group["name"], "source": source_path.name}
                ),
                flush=True,
            )

    sources = sorted({str(row["source_receipt"]) for row in rows})
    scored = []
    for held_source in sources:
        train = [row for row in rows if row["source_receipt"] != held_source]
        positive_centroid = _unit(
            torch.stack([row["feature"] for row in train if row["label"] == 1]).mean(dim=0)
        )
        control_centroid = _unit(
            torch.stack([row["feature"] for row in train if row["label"] == 0]).mean(dim=0)
        )
        for row in rows:
            if row["source_receipt"] != held_source:
                continue
            feature = row["feature"]
            score = float(torch.dot(feature, positive_centroid) - torch.dot(feature, control_centroid))
            prediction = int(score > 0.0)
            scored.append(
                {
                    "name": row["name"],
                    "source_receipt": held_source,
                    "control_type": row["control_type"],
                    "same_direction": row["same_direction"],
                    "label": row["label"],
                    "score": score,
                    "prediction": prediction,
                    "correct": prediction == row["label"],
                }
            )

    controls = [row for row in scored if row["label"] == 0]
    positives = [row for row in scored if row["label"] == 1]
    same_positive = [row for row in positives if row["same_direction"]]
    false_positives = sum(row["prediction"] == 1 for row in controls)
    same_tp = sum(row["prediction"] == 1 for row in same_positive)
    by_source = {}
    for source in sources:
        source_controls = [row for row in controls if row["source_receipt"] == source]
        source_same = [row for row in same_positive if row["source_receipt"] == source]
        by_source[source] = {
            "controls": len(source_controls),
            "control_fp": sum(row["prediction"] == 1 for row in source_controls),
            "same_direction_positive": len(source_same),
            "same_direction_tp": sum(row["prediction"] == 1 for row in source_same),
        }
    source_all_loss = any(
        value["same_direction_positive"] > 0 and value["same_direction_tp"] == 0
        for value in by_source.values()
    )
    criterion = freeze["criterion"]
    passed = (
        len(same_positive) == int(criterion["same_direction_positive_required"])
        and same_tp >= int(criterion["same_direction_tp_min"])
        and false_positives <= int(criterion["control_fp_max"])
        and not source_all_loss
    )
    result = {
        "schema_version": 1,
        "kind": "passage_backbone_transition_runtime_style_v2_result",
        "date": "2026-11-11",
        "decision": "runtime_style_backbone_information_pass" if passed else "close_runtime_style_backbone_information",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "detector_sha256": sha256_file(probe_v2.WEIGHTS),
        "source_receipts": source_bindings,
        "feature": freeze["feature"],
        "criterion": criterion,
        "summary": {
            "arms": len(scored),
            "positive_arms": len(positives),
            "control_arms": len(controls),
            "control_fp": false_positives,
            "same_direction_positive": len(same_positive),
            "same_direction_tp": same_tp,
            "source_family_all_same_direction_loss": source_all_loss,
            "by_source": by_source,
        },
        "comparisons": scored,
        "clock_contract": "source-receipt truth timestamps are sliced render-manifest local; no world_clock_start subtraction",
        "invalidated_predecessor": "pipeline/passage/benchmark/receipts/backbone-transition-runtime-style-v1-result-20261111.json",
        "policy": "Consumed rendered information gate only. Each arm is classified alone from its clock-corrected frozen-YOLO pre/post transition. Complete source families are held out. No threshold search, optimizer, runtime event emission, reviewed-real replay, or production change.",
        "production_action": "none_P065_retained",
    }
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "summary": result["summary"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
