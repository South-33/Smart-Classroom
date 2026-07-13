from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from smartcampus.doorway_sim import SimConfig, generate_paired_episodes, load_scene  # noqa: E402
from smartcampus.entry_classifier import (  # noqa: E402
    evaluate_inside_entry_confirmation,
    features_from_sample,
    hybrid_policy_predictions,
    policy_from_payload,
    predict_entry_probability,
)
from smartcampus.entry_reconciler import (  # noqa: E402
    CONFIRMED,
    DoorEntryReconciler,
    EntryHypothesis,
    PresenceObservation,
    ReconcilerConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark one shared doorway route across the outside and inside cameras.")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=12_701)
    parser.add_argument("--candidate-threshold", type=float, default=0.25)
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "output" / "entry_classifier" / "paired_episode_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene = load_scene(args.scene)
    model = joblib.load(args.model)
    policy = policy_from_payload(model)
    episodes = generate_paired_episodes(scene, SimConfig(count=args.count, seed=args.seed))
    rows = []
    for episode in episodes:
        outside = episode.outside_sample
        outside_payload = _sample_payload(outside)
        inside_payload = _sample_payload(episode.inside_sample)
        probability = predict_entry_probability(model, outside_payload)
        inside_probability = predict_entry_probability(model, inside_payload)
        inside_features = features_from_sample(inside_payload)
        inside_prediction = int(hybrid_policy_predictions(inside_features, [inside_probability], **policy)[0])
        confirmation = evaluate_inside_entry_confirmation(inside_probability, inside_features)
        stable_inside_commit = confirmation.stable_geometry_commit
        model_with_persistent_presence = confirmation.model_with_persistent_presence
        inside_confirmation = confirmation.confirmed
        # Every coherent outside track opens a pending episode. The model score
        # ranks evidence but cannot veto a true entry or directly create a count.
        reconciler = DoorEntryReconciler(
            ReconcilerConfig(provisional_settlement_ms=1.0, anonymous_confirm_window_ms=30_000.0)
        )
        last_outside = outside.frames[-1]
        event = reconciler.add_entry_hypothesis(
            EntryHypothesis(
                camera_id="room:outside_cam",
                track_id=last_outside.track_id,
                timestamp_ms=last_outside.timestamp_ms,
                frame_index=last_outside.frame_index,
                confidence=max(0.45, probability),
                identity_key=None,
                evidence=f"bbox candidate probability={probability:.5f}",
            )
        )
        if inside_confirmation:
            inside_visible = [frame for frame in episode.inside_sample.frames if frame.bbox_xyxy is not None]
            if inside_visible:
                first_inside = inside_visible[0]
                reconciler.observe_presence(
                    PresenceObservation(
                        camera_id="room:inside_cam",
                        camera_role="inside_cam",
                        timestamp_ms=last_outside.timestamp_ms + 500.0,
                        frame_index=first_inside.frame_index,
                        confidence=0.95,
                        identity_key=f"episode:{episode.episode_id}",
                        track_id=first_inside.track_id,
                        evidence="new inside doorway arrival",
                        doorway_arrival=True,
                    )
                )
                reconciler.finalize_provisional(last_outside.timestamp_ms + 502.0)
        else:
            reconciler.expire_stale(last_outside.timestamp_ms + 2 * 60 * 60 * 1000.0 + 1.0)
        confirmed = event is not None and event.status == CONFIRMED
        rows.append(
            {
                "episode_id": episode.episode_id,
                "label": episode.label,
                "path_type": episode.path_type,
                "outside_probability": round(probability, 6),
                "inside_probability": round(inside_probability, 6),
                "inside_prediction": "entry" if inside_prediction == 1 else "not_entry" if inside_prediction == 0 else "unknown",
                "model_with_persistent_presence": bool(model_with_persistent_presence),
                "stable_inside_commit": bool(stable_inside_commit),
                "floor_last_commit_margin": round(confirmation.floor_last_commit_margin, 6),
                "visible_tail_ratio": round(confirmation.visible_tail_ratio, 6),
                "inside_confirmation": bool(inside_confirmation),
                "classifier_candidate": probability >= args.candidate_threshold,
                "confirmed_entry": confirmed,
                "final_status": None if event is None else event.status,
            }
        )

    false_entries = sum(row["confirmed_entry"] and row["label"] != "entry" for row in rows)
    missed_entries = sum(not row["confirmed_entry"] and row["label"] == "entry" for row in rows)
    entry_rows = [row for row in rows if row["label"] == "entry"]
    negative_rows = [row for row in rows if row["label"] == "not_entry"]
    report = {
        "contract": "outside track opens pending; only a new inside doorway arrival confirms",
        "count": len(rows),
        "entry_count": len(entry_rows),
        "not_entry_count": len(negative_rows),
        "false_entries": false_entries,
        "missed_entries": missed_entries,
        "confirmed_accuracy": round(1.0 - ((false_entries + missed_entries) / max(1, len(rows))), 6),
        "classifier_candidate_threshold": args.candidate_threshold,
        "classifier_entry_candidate_recall": round(
            sum(row["classifier_candidate"] for row in entry_rows) / max(1, len(entry_rows)), 6
        ),
        "classifier_negative_candidate_rate": round(
            sum(row["classifier_candidate"] for row in negative_rows) / max(1, len(negative_rows)), 6
        ),
        "path_counts": dict(Counter(row["path_type"] for row in rows)),
        "status_counts": dict(Counter(str(row["final_status"]) for row in rows)),
        "production_ready_for_scoped_episode_contract": false_entries == 0 and missed_entries == 0,
        "rows": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"paired episodes={len(rows)} false_entries={false_entries} missed_entries={missed_entries} "
        f"candidate_recall={report['classifier_entry_candidate_recall']} "
        f"negative_candidate_rate={report['classifier_negative_candidate_rate']}"
    )


def _sample_payload(sample) -> dict:
    return {
        "label": sample.label,
        "params": sample.params,
        "frames": [
            {
                "frame_index": frame.frame_index,
                "timestamp_ms": frame.timestamp_ms,
                "track_id": frame.track_id,
                "bbox_xyxy": frame.bbox_xyxy,
                "visible_fraction": frame.visible_fraction,
            }
            for frame in sample.frames
        ],
    }


if __name__ == "__main__":
    main()
