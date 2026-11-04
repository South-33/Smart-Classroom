"""Diagnose why the frozen explained-route census failed.

This regenerates only failed worlds from the already-consumed scientific seed.
It does not select parameters or change any gate. Synthetic actor identity is
used only after runtime routing to distinguish absent source support from a
source route already claimed by a neighboring P065 event.
"""
from __future__ import annotations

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
from pipeline.passage.training.train import DEFAULT_EVENT_ASSOCIATION_MS, _match_events_to_truth


ROOT = Path(__file__).resolve().parents[4]
RESULT = ROOT / "pipeline/passage/benchmark/receipts/burst-event-explained-route-census-v1-20261105.json"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/burst-event-explained-route-census-v1-freeze-20261105.json"
DIAGNOSIS = ROOT / "pipeline/passage/benchmark/receipts/burst-event-explained-route-failure-diagnosis-20261105.json"


def _failed_targets() -> dict[str, set[int]]:
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    output: dict[str, set[int]] = {}
    for row in result["rows"]:
        if (
            int(row["residual_count"]) > 0
            and bool(row["owner_source_complete"])
            and not bool(row["residual_complete_unclaimed_source"])
        ):
            output.setdefault(str(row["world_id"]), set()).add(int(row["burst_index"]))
    return output


@torch.inference_mode()
def _diagnose_world(
    base: live.SceneCrossingDirectionalModel,
    world: owner.RoutedWorld,
    burst_indices: set[int],
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> list[dict[str, Any]]:
    example = owner._example(world)
    logits = training._logits_for_examples(base, [example], device=torch.device("cpu"))[0]
    events, emissions = owner._settlement_replay(
        example,
        logits,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
    )
    exit_truths = [truth for truth in example.truth_events if truth.direction == "exit"]
    exit_events = [event for event in events if event.direction == "exit"]
    exit_emissions = [row for row in emissions if row["direction"] == "exit"]
    if len(exit_events) != len(exit_emissions):
        raise RuntimeError(
            f"exit event/emission count diverged for {world.world_id}: "
            f"{len(exit_events)} != {len(exit_emissions)}"
        )
    selected_pairs, _matched_events, matched_truth = _match_events_to_truth(
        exit_events,
        exit_truths,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    event_truth = {
        int(event_index): exit_truths[int(truth_index)]
        for event_index, truth_index in selected_pairs
    }
    matched_keys = frozenset(exit_truths[index].key for index in matched_truth)
    physical = sorted(
        (
            float(truth.timestamp_ms),
            truth.key in example.observable_event_keys,
            truth.key not in matched_keys,
            str(truth.actor_id),
        )
        for truth in exit_truths
    )
    bursts = owner._bursts(
        owner._decoded_exit_peaks(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
        )
    )
    output: list[dict[str, Any]] = []
    for burst_index in sorted(burst_indices):
        burst = bursts[burst_index]
        start = float(burst["left_ms"])
        end = float(burst["right_ms"])
        residual = [
            item
            for item in physical
            if start < item[0] <= end + 1e-9 and item[1] and item[2]
        ]
        residual_actors = [str(item[3]) for item in residual]
        owner_event_indices = [
            index
            for index, emission in enumerate(exit_emissions)
            if start < float(emission["evidence_ms"]) <= end + 1e-9
        ]
        owner_source_routes: set[int] = set()
        owner_event_rows: list[dict[str, Any]] = []
        canonical_matched_actors: set[str] = set()
        support_explained_actors: set[str] = set()
        for event_index in owner_event_indices:
            emission = exit_emissions[event_index]
            source_key = emission["source_key"]
            source_route = None if source_key is None else world.route_labels.get(source_key)
            source_actors = (
                frozenset()
                if source_route is None
                else world.route_actor_ids.get(("inside", int(source_route)), frozenset())
            )
            if source_route is not None:
                owner_source_routes.add(int(source_route))
            assigned = event_truth.get(event_index)
            if assigned is not None:
                canonical_matched_actors.add(str(assigned.actor_id))
            clean_support_actor = None
            if len(source_actors) == 1:
                clean_support_actor = next(iter(source_actors))
                support_explained_actors.add(str(clean_support_actor))
            owner_event_rows.append(
                {
                    "event_index": event_index,
                    "source_route": None if source_route is None else int(source_route),
                    "source_route_actor_ids": sorted(source_actors),
                    "assigned_truth_actor_id": None if assigned is None else str(assigned.actor_id),
                    "assigned_truth_ms": None if assigned is None else float(assigned.timestamp_ms),
                    "source_route_matches_assigned_truth": (
                        assigned is not None and source_actors == frozenset((str(assigned.actor_id),))
                    ),
                    "support_explained_actor_id": clean_support_actor,
                    "source_route_contains_residual_actor": any(
                        actor in source_actors for actor in residual_actors
                    ),
                }
            )

        inside_routes = owner._routes_in_interval(
            world,
            role="inside",
            start=start,
            end=end,
        )
        actor_rows: list[dict[str, Any]] = []
        for actor_id in residual_actors:
            clean_routes = [
                int(route)
                for route in sorted(inside_routes)
                if world.route_actor_ids.get(("inside", int(route)), frozenset())
                == frozenset((actor_id,))
            ]
            claimed_routes = [route for route in clean_routes if route in owner_source_routes]
            unclaimed_routes = [route for route in clean_routes if route not in owner_source_routes]
            if unclaimed_routes:
                disposition = "clean_unclaimed_route_present"
            elif claimed_routes:
                disposition = "clean_route_claimed_by_owner_event"
            else:
                disposition = "no_clean_source_route_in_burst"
            actor_rows.append(
                {
                    "actor_id": actor_id,
                    "clean_source_routes": clean_routes,
                    "claimed_clean_routes": claimed_routes,
                    "unclaimed_clean_routes": unclaimed_routes,
                    "disposition": disposition,
                }
            )

        # Canonical timestamp matching can call an actor "residual" even when
        # the actual settlement support route belongs to that actor. Reframe
        # the same runtime evidence by letting a clean support route define the
        # truth actor already explained by the P065 event. This is scorer-only
        # diagnosis; actor identity never enters runtime features or decisions.
        truth_actor_ids = sorted(set(residual_actors) | canonical_matched_actors)
        support_explained_actors.intersection_update(truth_actor_ids)
        corrected_residual_actors = [
            actor for actor in truth_actor_ids if actor not in support_explained_actors
        ]
        corrected_rows: list[dict[str, Any]] = []
        for actor_id in corrected_residual_actors:
            clean_routes = [
                int(route)
                for route in sorted(inside_routes)
                if world.route_actor_ids.get(("inside", int(route)), frozenset())
                == frozenset((actor_id,))
            ]
            claimed_routes = [route for route in clean_routes if route in owner_source_routes]
            unclaimed_routes = [route for route in clean_routes if route not in owner_source_routes]
            corrected_rows.append(
                {
                    "actor_id": actor_id,
                    "clean_source_routes": clean_routes,
                    "claimed_clean_routes": claimed_routes,
                    "unclaimed_clean_routes": unclaimed_routes,
                    "covered_by_unclaimed_source_route": bool(unclaimed_routes),
                }
            )
        output.append(
            {
                "world_id": world.world_id,
                "family": world.family,
                "pattern": world.pattern,
                "burst_index": burst_index,
                "residual_actors": residual_actors,
                "owner_source_routes": sorted(owner_source_routes),
                "owner_events": owner_event_rows,
                "residual_routes": actor_rows,
                "truth_actor_ids": truth_actor_ids,
                "support_explained_actor_ids": sorted(support_explained_actors),
                "corrected_residual_routes": corrected_rows,
                "corrected_residual_complete_unclaimed_source": bool(corrected_rows)
                and all(bool(row["covered_by_unclaimed_source_route"]) for row in corrected_rows),
            }
        )
    return output


def main() -> None:
    lower_current_process_priority()
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    owner_sha = sha256_file(Path(owner.__file__))
    if freeze.get("helper_sha256") != owner_sha:
        raise RuntimeError("explained-route diagnosis owner helper does not match frozen census")
    targets = _failed_targets()
    items, _patterns = owner._selected_items(owner.SCIENTIFIC_SEED, owner.SOURCE_COUNTS)
    selected = {
        str(item.world.world_id): item
        for item in items
        if str(item.world.world_id) in targets
    }
    missing = sorted(set(targets) - set(selected))
    if missing:
        raise RuntimeError(f"failed census worlds missing from regenerated curriculum: {missing}")
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(owner.SOURCE)
    thresholds, peak_prominence = training._decoder_settings_from_checkpoint(owner.SOURCE)
    rows: list[dict[str, Any]] = []
    with exclusive_heavy_job(ROOT, action="burst-event-explained-route-failure-diagnosis"):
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

    disposition = Counter(
        route["disposition"]
        for row in rows
        for route in row["residual_routes"]
    )
    owner_events = [event for row in rows for event in row["owner_events"]]
    corrected_routes = [route for row in rows for route in row["corrected_residual_routes"]]
    corrected_covered = sum(
        bool(route["covered_by_unclaimed_source_route"]) for route in corrected_routes
    )
    corrected_by_family: dict[str, Any] = {}
    for family in sorted({str(row["family"]) for row in rows}):
        family_rows = [row for row in rows if str(row["family"]) == family]
        family_routes = [
            route for row in family_rows for route in row["corrected_residual_routes"]
        ]
        family_covered = sum(
            bool(route["covered_by_unclaimed_source_route"]) for route in family_routes
        )
        corrected_by_family[family] = {
            "failed_bursts": len(family_rows),
            "corrected_residual_truths": len(family_routes),
            "corrected_residual_unclaimed_source_covered": int(family_covered),
            "corrected_residual_unclaimed_source_coverage": (
                None if not family_routes else family_covered / len(family_routes)
            ),
            "corrected_complete_failed_bursts": sum(
                bool(row["corrected_residual_complete_unclaimed_source"])
                for row in family_rows
            ),
        }
    summary = {
        "failed_bursts": len(rows),
        "residual_truths": sum(len(row["residual_routes"]) for row in rows),
        "residual_route_disposition": dict(sorted(disposition.items())),
        "owner_events": len(owner_events),
        "owner_events_with_source_route": sum(event["source_route"] is not None for event in owner_events),
        "owner_source_route_matches_assigned_truth": sum(
            bool(event["source_route_matches_assigned_truth"]) for event in owner_events
        ),
        "owner_source_route_contains_residual_actor": sum(
            bool(event["source_route_contains_residual_actor"]) for event in owner_events
        ),
        "support_owner_clean_single_actor_events": sum(
            event["support_explained_actor_id"] is not None for event in owner_events
        ),
        "corrected_residual_truths": len(corrected_routes),
        "corrected_residual_unclaimed_source_covered": int(corrected_covered),
        "corrected_residual_unclaimed_source_coverage": (
            None if not corrected_routes else corrected_covered / len(corrected_routes)
        ),
        "corrected_complete_failed_bursts": sum(
            bool(row["corrected_residual_complete_unclaimed_source"]) for row in rows
        ),
        "corrected_by_family": corrected_by_family,
    }
    result = {
        "schema_version": 1,
        "kind": "passage_burst_event_explained_route_failure_diagnosis",
        "date": "2026-11-05",
        "diagnosis_only": True,
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "consumed_scientific_seed": owner.SCIENTIFIC_SEED,
        "source_result_sha256": sha256_file(RESULT),
        "source_p065_sha256": source_sha,
        "owner_helper_sha256": owner_sha,
        "helper_sha256": sha256_file(Path(__file__)),
        "summary": summary,
        "rows": rows,
        "policy": "Diagnosis-only regeneration of failed consumed-seed worlds. No gate, parameter, representation, threshold, family count, settlement rule, or model setting is selected or changed.",
    }
    DIAGNOSIS.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"summary": summary, "result": str(DIAGNOSIS)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
