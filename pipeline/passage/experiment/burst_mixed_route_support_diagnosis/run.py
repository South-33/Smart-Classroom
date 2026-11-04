"""Diagnose whether uncovered close exits survive inside mixed source routes.

This replays only the already-consumed explained-route census population. It
does not select a model or runtime setting. Synthetic actor identity is used
after runtime routing only to measure whether an uncovered truth appears in a
mixed camera-local route. Numeric tracker IDs never enter a learned feature.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.burst_event_explained_route_census import run as owner
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
OWNER_FREEZE = ROOT / "pipeline/passage/benchmark/receipts/burst-event-explained-route-census-v1-freeze-20261105.json"
ATTRIBUTION = ROOT / "pipeline/passage/benchmark/receipts/burst-event-explained-route-failure-diagnosis-20261105.json"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/burst-mixed-route-support-diagnosis-v1-freeze-20261105.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/burst-mixed-route-support-diagnosis-v1-result-20261105.json"

GATE = {
    "uncovered_truths_expected": 7,
    "mixed_route_support_min": 5,
    "multi_uncovered_truths_expected": 6,
    "multi_mixed_route_support_min": 4,
}


def _targets() -> dict[str, dict[int, set[str]]]:
    diagnosis = json.loads(ATTRIBUTION.read_text(encoding="utf-8"))
    targets: dict[str, dict[int, set[str]]] = {}
    for row in diagnosis["rows"]:
        actors = {
            str(route["actor_id"])
            for route in row["corrected_residual_routes"]
            if not bool(route["covered_by_unclaimed_source_route"])
        }
        if actors:
            targets.setdefault(str(row["world_id"]), {})[int(row["burst_index"])] = actors
    return targets


@torch.inference_mode()
def _diagnose_world(
    base: live.SceneCrossingDirectionalModel,
    world: owner.RoutedWorld,
    burst_targets: dict[int, set[str]],
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> list[dict[str, Any]]:
    example = owner._example(world)
    logits = training._logits_for_examples(base, [example], device=torch.device("cpu"))[0]
    bursts = owner._bursts(
        owner._decoded_exit_peaks(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
        )
    )
    rows: list[dict[str, Any]] = []
    for burst_index, actor_ids in sorted(burst_targets.items()):
        if burst_index >= len(bursts):
            raise RuntimeError(f"burst index changed for {world.world_id}: {burst_index} >= {len(bursts)}")
        burst = bursts[burst_index]
        start = float(burst["left_ms"])
        end = float(burst["right_ms"])
        inside_routes = owner._routes_in_interval(world, role="inside", start=start, end=end)
        for actor_id in sorted(actor_ids):
            containing: list[dict[str, Any]] = []
            for route in sorted(inside_routes):
                members = world.route_actor_ids.get(("inside", int(route)), frozenset())
                if actor_id not in members:
                    continue
                containing.append(
                    {
                        "route": int(route),
                        "actor_ids": sorted(members),
                        "mixed": len(members) > 1,
                    }
                )
            rows.append(
                {
                    "world_id": world.world_id,
                    "family": world.family,
                    "pattern": world.pattern,
                    "burst_index": int(burst_index),
                    "actor_id": actor_id,
                    "containing_routes": containing,
                    "has_any_route_support": bool(containing),
                    "has_mixed_route_support": any(bool(route["mixed"]) for route in containing),
                    "has_clean_route_support": any(not bool(route["mixed"]) for route in containing),
                }
            )
    return rows


def _freeze_payload() -> dict[str, Any]:
    owner_freeze = json.loads(OWNER_FREEZE.read_text(encoding="utf-8"))
    owner_sha = sha256_file(Path(owner.__file__))
    if owner_freeze.get("helper_sha256") != owner_sha:
        raise RuntimeError("restored explained-route owner does not match its frozen helper")
    targets = _targets()
    uncovered = sum(len(actors) for bursts in targets.values() for actors in bursts.values())
    if uncovered != int(GATE["uncovered_truths_expected"]):
        raise RuntimeError(f"attribution target population changed: {uncovered}")
    return {
        "schema_version": 1,
        "kind": "passage_burst_mixed_route_support_diagnosis_v1_freeze",
        "date": "2026-11-05",
        "status": "frozen_before_consumed_population_diagnosis",
        "diagnosis_only": True,
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": "Do corrected residual truths that lack a clean source route still survive inside mixed camera-local routes often enough to justify a fresh runtime-visible route-segmentation census?",
        "gate": GATE,
        "consumed_scientific_seed": owner.SCIENTIFIC_SEED,
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_helper_sha256": owner_sha,
        "owner_freeze_sha256": sha256_file(OWNER_FREEZE),
        "attribution_sha256": sha256_file(ATTRIBUTION),
        "source_p065_sha256": sha256_file(SOURCE),
        "identity_policy": "Synthetic actor identity measures route membership only after runtime route construction. Local tracker IDs are camera-local routing keys only; numeric values are not learned features.",
        "interpretation": {
            "pass": "Authorize one separately frozen fresh structural census of runtime-visible kinematic route segmentation. Do not train a model, emit events, inspect holdout, or use reviewed real from this diagnosis.",
            "fail": "Close route segmentation/purity repair as the next close-event representation path and pivot to a base event-set/counting-process objective. Do not tune the mixed-route gate on this consumed population.",
        },
    }


def _run() -> dict[str, Any]:
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    if freeze.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("mixed-route diagnosis helper changed after freeze")
    if freeze.get("owner_helper_sha256") != sha256_file(Path(owner.__file__)):
        raise RuntimeError("mixed-route diagnosis owner helper changed after freeze")
    if freeze.get("attribution_sha256") != sha256_file(ATTRIBUTION):
        raise RuntimeError("mixed-route diagnosis attribution changed after freeze")

    targets = _targets()
    items, _patterns = owner._selected_items(owner.SCIENTIFIC_SEED, owner.SOURCE_COUNTS)
    selected = {str(item.world.world_id): item for item in items if str(item.world.world_id) in targets}
    missing = sorted(set(targets) - set(selected))
    if missing:
        raise RuntimeError(f"mixed-route target worlds missing from regenerated curriculum: {missing}")

    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    thresholds, peak_prominence = training._decoder_settings_from_checkpoint(SOURCE)
    rows: list[dict[str, Any]] = []
    with exclusive_heavy_job(ROOT, action="burst-mixed-route-support-diagnosis-v1"):
        for world_id in sorted(selected):
            world = owner._routed_world_for_item(selected[world_id])
            rows.extend(
                _diagnose_world(
                    base,
                    world,
                    targets[world_id],
                    thresholds=thresholds,
                    peak_prominence=peak_prominence,
                )
            )

    if len(rows) != int(GATE["uncovered_truths_expected"]):
        raise RuntimeError(f"mixed-route diagnosis row count changed: {len(rows)}")
    family_counts = Counter(str(row["family"]) for row in rows)
    mixed = sum(bool(row["has_mixed_route_support"]) for row in rows)
    multi_rows = [row for row in rows if str(row["family"]) == "multi_crossing"]
    multi_mixed = sum(bool(row["has_mixed_route_support"]) for row in multi_rows)
    passed = (
        mixed >= int(GATE["mixed_route_support_min"])
        and len(multi_rows) == int(GATE["multi_uncovered_truths_expected"])
        and multi_mixed >= int(GATE["multi_mixed_route_support_min"])
    )
    result = {
        "schema_version": 1,
        "kind": "passage_burst_mixed_route_support_diagnosis_v1_result",
        "date": "2026-11-05",
        "decision": "authorize_fresh_route_segmentation_census" if passed else "close_route_segmentation_direction",
        "diagnosis_only": True,
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "consumed_scientific_seed": owner.SCIENTIFIC_SEED,
        "gate": GATE,
        "summary": {
            "uncovered_truths": len(rows),
            "mixed_route_support": int(mixed),
            "any_route_support": int(sum(bool(row["has_any_route_support"]) for row in rows)),
            "clean_route_support": int(sum(bool(row["has_clean_route_support"]) for row in rows)),
            "multi_uncovered_truths": len(multi_rows),
            "multi_mixed_route_support": int(multi_mixed),
            "by_family": dict(sorted(family_counts.items())),
        },
        "rows": rows,
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_helper_sha256": sha256_file(Path(owner.__file__)),
        "attribution_sha256": sha256_file(ATTRIBUTION),
        "source_p065_sha256": source_sha,
        "policy": "Consumed-seed structural diagnosis only. No route segmentation rule, threshold, model, event emission, holdout, or reviewed-real setting is selected.",
    }
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-payload", action="store_true")
    args = parser.parse_args()
    lower_current_process_priority()
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True))
        return
    result = _run()
    print(json.dumps({"decision": result["decision"], "summary": result["summary"], "result": str(RESULT)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
