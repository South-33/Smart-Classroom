"""Fresh synthetic transfer evaluator for frozen hybrid-resurrection V8."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .candidate_transfer_eval import _direction_slice
from .candidate_v2_transfer_eval import (
    _load_identity_slice,
    _policy_from_candidate,
    _sha256,
    _transition_from_candidate,
)
from .crowded_harness import (
    _tracker_args,
    _wilson_upper,
    generate_crowded_detection_stream,
    generate_crowded_worlds,
    geometry_calibration,
    installed_research_cameras,
    passage_policy,
    run_crowded_world,
    score_crowded_results,
)
from .physical_harness import Scene, calibrated_observation_stress_v2


def _load_appearance_sources(plan: dict[str, Any]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    arrays: list[np.ndarray] = []
    provenance: list[dict[str, Any]] = []
    for source in plan["appearance_sources"]:
        start, stop = [int(value) for value in source["identity_indices"]]
        selected, metadata = _load_identity_slice(
            Path(source["path"]),
            start=start,
            stop_inclusive=stop,
        )
        if len(selected) != int(source["identity_count"]):
            raise RuntimeError("appearance source identity count mismatch")
        arrays.append(selected)
        provenance.append({**metadata, "development_overlap_with_v8": int(source["development_overlap_with_v8"])})
    combined = np.concatenate(arrays, axis=0)
    expected = int(plan["appearance_identity_count"])
    if len(combined) != expected:
        raise RuntimeError(f"combined appearance identity count {len(combined)} != {expected}")
    return combined, provenance


def evaluate(*, candidate_path: Path, transfer_plan_path: Path, config_path: Path) -> dict[str, Any]:
    candidate = json.loads(candidate_path.read_text(encoding="utf-8-sig"))
    plan = json.loads(transfer_plan_path.read_text(encoding="utf-8-sig"))
    if not candidate.get("do_not_tune_on_transfer"):
        raise RuntimeError("candidate is not frozen for transfer")
    if str(plan["candidate"]["candidate_id"]) != str(candidate["candidate_id"]):
        raise RuntimeError("transfer plan candidate mismatch")

    appearance, appearance_provenance = _load_appearance_sources(plan)
    crowded_plan = plan["crowded"]
    count = int(crowded_plan["count"])
    split = str(crowded_plan["split"])
    if len(appearance) < count * 2:
        raise RuntimeError("fresh transfer requires two distinct appearance identities per world")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    cameras = installed_research_cameras()
    scene = Scene()
    calibration = geometry_calibration(cameras, scene)
    policy = _policy_from_candidate(passage_policy(config), candidate)
    tracker_args = _tracker_args(Path("pipeline/src/smartcampus/person/sfsort.yaml"))
    worlds = generate_crowded_worlds(count, split=split)
    stress = calibrated_observation_stress_v2()
    local = candidate["local_appearance"]
    pairing = candidate["passage_pairing"]
    appearance_cfg = candidate["appearance_gallery"]
    turnover = candidate["local_turnover_suppression"]
    source_continuity = candidate.get("source_continuity", {})
    raw_shadow_enabled = bool(source_continuity.get("enabled"))
    raw_shadow_emit_approach = bool(source_continuity.get("emit_approach", True))
    raw_shadow_emit_emergence = bool(source_continuity.get("emit_emergence"))
    raw_shadow_emergence_use_stable_id = bool(
        source_continuity.get("emergence_use_stable_id")
    )
    raw_timing_require_same_lineage_turnover_at_release = bool(
        source_continuity.get("timing_require_same_lineage_turnover_at_release")
    )
    raw_timing_drop_if_stable_same_endpoint = bool(
        source_continuity.get("timing_drop_if_stable_same_endpoint")
    )
    raw_source_require_single_active_lifetime = bool(
        source_continuity.get("require_single_active_source_lifetime")
    )
    raw_source_isolation_history_ms = float(
        source_continuity.get("source_isolation_history_ms", 0.0)
    )
    raw_source_proxy_stable_fragments = bool(
        source_continuity.get("proxy_source_to_stable_fragments")
    )
    raw_source_proxy_first_fragment_only = bool(
        source_continuity.get("proxy_first_stable_fragment_only")
    )
    raw_source_fragment_history_ms = float(
        source_continuity.get(
            "source_fragment_history_ms", appearance_cfg.get("source_history_ms", 0.0)
        )
    )
    raw_source_suppress_stable_while_active = bool(
        source_continuity.get("suppress_stable_source_while_raw_active", True)
    )
    raw_source_suppress_stable_while_active_even_if_contested = bool(
        source_continuity.get(
            "suppress_stable_source_while_raw_active_even_if_contested",
            False,
        )
    )

    results: list[dict[str, Any]] = []
    stream_manifest: dict[str, Any] = {}
    for world_index, world in enumerate(worlds):
        bank = {
            actor.actor_id: {
                "outside": appearance[world_index * 2 + actor_index, 0],
                "inside": appearance[world_index * 2 + actor_index, 1],
            }
            for actor_index, actor in enumerate(world.actors)
        }
        stream = generate_crowded_detection_stream(
            world,
            cameras=cameras,
            scene=scene,
            stress_profile=stress,
        )
        stream_manifest[world.world_id] = {
            "digest_sha256": stream["digest_sha256"],
            "max_simultaneous_detections": stream["max_simultaneous_detections"],
            "occlusion_drops": stream["occlusion_drops"],
        }
        results.append(
            run_crowded_world(
                world,
                cameras=cameras,
                zones=calibration.zones,
                doorway_lines=None,
                policy=policy,
                tracker_args=tracker_args,
                detection_stream=stream,
                synthetic_appearance_bank=bank,
                stabilize_local_appearance=True,
                appearance_match_threshold=float(local["match_threshold"]),
                appearance_continuation_threshold=float(local["continuation_threshold"]),
                appearance_minimum_margin=float(local["minimum_margin"]),
                appearance_stitch_window_ms=float(local["stitch_window_ms"]),
                appearance_raw_trust_gap_ms=float(local["raw_trust_gap_ms"]),
                appearance_gallery_size=int(local["gallery_size"]),
                appearance_gallery_top_k=int(local["gallery_top_k"]),
                appearance_gallery_novelty_similarity=float(local["gallery_novelty_similarity"]),
                transition_detector=_transition_from_candidate(candidate, fallback_zones=calibration.zones),
                raw_source_transition_detector=(
                    _transition_from_candidate(candidate, fallback_zones=calibration.zones)
                    if raw_shadow_enabled
                    else None
                ),
                raw_shadow_emit_approach=raw_shadow_emit_approach,
                raw_shadow_emit_emergence=raw_shadow_emit_emergence,
                raw_shadow_emergence_use_stable_id=raw_shadow_emergence_use_stable_id,
                raw_timing_require_same_lineage_turnover_at_release=raw_timing_require_same_lineage_turnover_at_release,
                raw_timing_drop_if_stable_same_endpoint=raw_timing_drop_if_stable_same_endpoint,
                raw_source_require_single_active_lifetime=raw_source_require_single_active_lifetime,
                raw_source_isolation_history_ms=raw_source_isolation_history_ms,
                raw_source_proxy_stable_fragments=raw_source_proxy_stable_fragments,
                raw_source_proxy_first_fragment_only=raw_source_proxy_first_fragment_only,
                raw_source_fragment_history_ms=raw_source_fragment_history_ms,
                raw_source_suppress_stable_while_active=raw_source_suppress_stable_while_active,
                raw_source_suppress_stable_while_active_even_if_contested=raw_source_suppress_stable_while_active_even_if_contested,
                passage_appearance_match_threshold=float(pairing["personvit_match_threshold"]),
                passage_appearance_top_k=int(pairing["personvit_top_k"]),
                passage_appearance_weight=float(pairing["appearance_weight"]),
                passage_appearance_gallery_size=1000,
                passage_appearance_novelty_similarity=float(appearance_cfg["novelty_similarity"]),
                passage_decision_delay_ms=float(pairing["decision_delay_ms"]),
                passage_reject_active_source=bool(pairing["reject_active_source"]),
                passage_defer_better_active_arrival=bool(pairing["defer_better_active_arrival"]),
                passage_ignore_same_lineage_active_arrival=bool(
                    pairing.get("ignore_same_raw_lineage_active_arrival", False)
                ),
                passage_reject_preexisting_arrival_lineage=bool(
                    pairing.get("reject_preexisting_arrival_lineage", False)
                ),
                passage_minimum_exit_transition_ms=float(
                    pairing.get("minimum_exit_transition_ms", 0.0)
                ),
                passage_suppress_recent_local_turnover=bool(turnover["enabled"]),
                passage_turnover_requires_resurrection=bool(turnover["resurrected_local_id_required"]),
            )
        )

    score = score_crowded_results(results)
    predictions = score["matched_events"] + score["false_events"]
    false_upper = None if predictions == 0 else _wilson_upper(score["false_events"], predictions)
    compact_score = {key: value for key, value in score.items() if key != "world_scores"}
    compact_score["false_event_wilson_upper95"] = false_upper
    checks = {
        "recall": compact_score["recall"] >= float(crowded_plan["required_recall"]),
        "precision": compact_score["precision"] >= float(crowded_plan["required_precision"]),
        "wrong_actor_pairs": compact_score["wrong_actor_pair_events"] == int(crowded_plan["required_wrong_actor_pairs"]),
        "false_event_wilson_upper95": false_upper is not None and false_upper <= float(crowded_plan["required_false_event_wilson_upper95"]),
        "negative_worlds_clean": compact_score["negative_worlds_with_false_event"] == int(crowded_plan["required_negative_worlds_with_false_event"]),
    }
    suppressions = [
        {"world_id": result["world"]["world_id"], **item}
        for result in results
        for item in result.get("suppressed_local_turnover", [])
    ]
    return {
        "schema_version": 1,
        "purpose": str(plan.get("purpose") or "synthetic crowded transfer evaluation"),
        "candidate": {
            "path": str(candidate_path),
            "sha256": _sha256(candidate_path),
            "candidate_id": candidate["candidate_id"],
            "parameters": candidate,
        },
        "transfer_plan": {
            "path": str(transfer_plan_path),
            "sha256": _sha256(transfer_plan_path),
        },
        "appearance_sources": appearance_provenance,
        "split": {"name": split, "count": count, "base_seed": 20260906},
        "observation_stress": "calibrated_v2",
        "score": compact_score,
        "by_direction": {
            "entry": _direction_slice(score, "entry"),
            "exit": _direction_slice(score, "exit"),
        },
        "acceptance_checks": checks,
        "pass": all(checks.values()),
        "suppressed_local_turnover": suppressions,
        "streams": stream_manifest,
        "world_scores": score["world_scores"],
        "fidelity_limits": [
            "This is synthetic falsification, not installed-camera acceptance evidence.",
            "PersonViT appearance sequences are measured transfer data from iLIDS/Market, not the installed cameras.",
            "The calibrated observation profile approximates real detector/tracker behavior but does not reproduce every real failure mode.",
            "Synthetic worlds are shorter than the ten-second source-history bound."
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, default=Path("output/experiments/passage_research/candidate_hybrid_resurrection_v8.json"))
    parser.add_argument("--plan", type=Path, default=Path("output/experiments/passage_research/candidate_v8_fresh_transfer_plan.json"))
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output", type=Path, default=Path("output/experiments/passage_research/candidate_v8_fresh_transfer_result.json"))
    args = parser.parse_args()
    report = evaluate(candidate_path=args.candidate, transfer_plan_path=args.plan, config_path=args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"score": report["score"], "by_direction": report["by_direction"], "acceptance_checks": report["acceptance_checks"], "pass": report["pass"]}, indent=2))


if __name__ == "__main__":
    main()
