"""Development probe for resurrection-only local-turnover suppression."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .candidate_v2_transfer_eval import (
    _load_identity_slice,
    _policy_from_candidate,
    _transition_from_candidate,
)
from .crowded_harness import (
    _tracker_args,
    generate_crowded_detection_stream,
    generate_crowded_worlds,
    geometry_calibration,
    installed_research_cameras,
    passage_policy,
    run_crowded_world,
    score_crowded_results,
)
from .physical_harness import Scene, calibrated_observation_stress_v2


ROOT = Path("output/experiments/passage_research")


def evaluate() -> dict[str, Any]:
    plan = json.loads((ROOT / "v8_resurrection_turnover_dev_plan.json").read_text(encoding="utf-8"))
    v2 = json.loads((ROOT / "candidate_rawtrack_envelope_history_v2.json").read_text(encoding="utf-8"))
    v1 = json.loads((ROOT / "finalist_candidate_v1.json").read_text(encoding="utf-8-sig"))
    config = json.loads(Path("config.json").read_text(encoding="utf-8"))
    appearance, provenance = _load_identity_slice(
        ROOT / "personvit_ilids_5frame_embeddings.npz",
        start=108,
        stop_inclusive=299,
    )
    count = int(plan["development_input"]["count"])
    split = str(plan["development_input"]["world_split"])
    cameras = installed_research_cameras()
    scene = Scene()
    calibration = geometry_calibration(cameras, scene)
    policy = _policy_from_candidate(passage_policy(config), v2)
    tracker_args = _tracker_args(Path("pipeline/src/smartcampus/person/sfsort.yaml"))
    worlds = generate_crowded_worlds(count, split=split)
    stress = calibrated_observation_stress_v2()
    local = v1["local_appearance"]
    pairing = v2["passage_pairing"]
    appearance_cfg = v2["appearance_gallery"]

    results: list[dict[str, Any]] = []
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
                appearance_gallery_size=5,
                appearance_gallery_top_k=int(local["gallery_top_k"]),
                appearance_gallery_novelty_similarity=0.9995,
                transition_detector=_transition_from_candidate(v2, fallback_zones=calibration.zones),
                passage_appearance_match_threshold=float(pairing["personvit_match_threshold"]),
                passage_appearance_top_k=int(pairing["personvit_top_k"]),
                passage_appearance_weight=float(pairing["appearance_weight"]),
                passage_appearance_gallery_size=1000,
                passage_appearance_novelty_similarity=float(appearance_cfg["novelty_similarity"]),
                passage_decision_delay_ms=float(pairing["decision_delay_ms"]),
                passage_reject_active_source=bool(pairing["reject_active_source"]),
                passage_defer_better_active_arrival=True,
                passage_suppress_recent_local_turnover=True,
                passage_turnover_requires_resurrection=True,
            )
        )

    score = score_crowded_results(results)
    compact = {key: value for key, value in score.items() if key != "world_scores"}
    false_events = [event for item in score["world_scores"] for event in item["false_events"]]
    suppressions = [
        {"world_id": result["world"]["world_id"], **item}
        for result in results
        for item in result.get("suppressed_local_turnover", [])
    ]
    return {
        "schema_version": 1,
        "experiment_id": plan["experiment_id"],
        "plan": plan,
        "appearance_cache": provenance,
        "score": compact,
        "diagnostics": {
            "false_events_wrong_actor": sum(bool(item.get("scorer_wrong_actor_pair")) for item in false_events),
            "false_events_contaminated_endpoint": sum(bool(item.get("scorer_contaminated_endpoint")) for item in false_events),
            "suppressed_local_turnover_count": len(suppressions),
        },
        "suppressed_local_turnover": suppressions,
        "world_scores": score["world_scores"],
    }


def main() -> None:
    report = evaluate()
    output = ROOT / "v8_resurrection_turnover_dev_result.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"score": report["score"], "diagnostics": report["diagnostics"]}, indent=2))


if __name__ == "__main__":
    main()
