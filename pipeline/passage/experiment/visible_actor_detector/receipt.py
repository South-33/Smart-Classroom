"""Bind detector event failures and perfect-localization controls to sources."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.rendered_observation import rendered_frame_set_sha256


ROOT = Path(__file__).resolve().parents[4]
PASSAGE = ROOT / "pipeline/passage"
OUTPUT = Path(__file__).with_name("output")
RECEIPTS = PASSAGE / "benchmark/receipts"


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build(output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    source_path = RECEIPTS / "doorway-causal-entry-five-new-sources-freeze-20261109.json"
    dataset_path = OUTPUT / "dataset-v2/dataset-manifest.json"
    checkpoint = OUTPUT / "train-v1/weights/best.pt"
    census_path = OUTPUT / "validation-detector-census-v1.json"
    gate_path = RECEIPTS / "visible-actor-detector-p065-synthetic-gate-freeze-20261109.json"
    oracle_gate = RECEIPTS / "visible-person-oracle-frozen-replay-plan-20261109.json"
    second_oracle_gate = RECEIPTS / "visible-person-oracle-second-pair-plan-20261109.json"
    raw_replays = [
        OUTPUT / "replay-heldout-entry-2129-v1.json",
        OUTPUT / "replay-heldout-entry-remaining-v1.json",
    ]
    oracle_paths = [OUTPUT / "oracle-p065-bound-2129.json",
                    OUTPUT / "oracle-p065-bound-2153.json"]
    census, gate = _json(census_path), _json(gate_path)
    assert gate["rendered_dataset_manifest_sha256"] == _sha(dataset_path)
    assert census["dataset_manifest_sha256"] == _sha(dataset_path)
    assert census["results"]["challenger"]["weights_sha256"] == _sha(checkpoint)
    assert _json(oracle_gate)["runner_sha256"] == _sha(PASSAGE / "experiment/visible_actor_detector/oracle.py")
    assert _json(second_oracle_gate)["oracle_runner_sha256"] == _sha(PASSAGE / "experiment/visible_actor_detector/oracle.py")
    assert all(_json(path)["source_freeze_sha256"] == _sha(source_path)
               for path in (oracle_gate, second_oracle_gate))

    replays = [_json(path) for path in raw_replays]
    rows = [row for replay in replays for row in replay["rows"]]
    assert len(rows) == 6
    assert {row["family"] for row in rows} == set(gate["holdout_families"])
    assert all(replay["source_freeze_sha256"] == _sha(source_path) for replay in replays)
    counts = {}
    for model in ("original", "challenger"):
        values = Counter()
        for row in rows:
            for metric in ("tp", "fp", "fn"):
                values[metric] += row[model]["actor_credit"][metric]
        counts[model] = {metric: values[metric] for metric in ("tp", "fp", "fn")}
    assert counts == {"original": {"tp": 0, "fp": 4, "fn": 3},
                      "challenger": {"tp": 0, "fp": 6, "fn": 3}}

    oracles = [_json(path) for path in oracle_paths]
    assert all(result["source_freeze_sha256"] == _sha(source_path) for result in oracles)
    assert {result["family"] for result in oracles} == {
        _json(path)["family"] for path in (oracle_gate, second_oracle_gate)
    }
    oracle_counts = {}
    for name in ("original", "oracle_visible_person"):
        oracle_counts[name] = {
            metric: sum(result["counts"][name][metric] for result in oracles)
            for metric in ("tp", "fp", "fn")
        }
    assert oracle_counts == {
        "original": {"tp": 0, "fp": 1, "fn": 2},
        "oracle_visible_person": {"tp": 0, "fp": 1, "fn": 2},
    }
    oracle_masks = {}
    frozen = _json(source_path)
    mask_source_names = {
        "p034-new-2026112129": "visible-person-oracle-2129",
        "p034-new-2026112153": "visible-person-oracle-2153",
    }
    for result in oracles:
        family = next(row for row in frozen["groups"] if row["name"] == result["family"])
        oracle_masks[result["family"]] = {}
        for arm in ("positive", "control"):
            folder = PASSAGE / (f"training/output/rendered-observation/"
                                f"{mask_source_names[result['family']]}/{arm}")
            manifest_path = folder / "render-manifest.json"
            manifest = _json(manifest_path)
            validity = validate_visible_actor_masks(folder, manifest)
            assert rendered_frame_set_sha256(folder, manifest) == family["arms"][arm]["frames_sha256"]
            oracle_masks[result["family"]][arm] = {
                "render_manifest_sha256": _sha(manifest_path),
                "visible_mask_sha256": validity["decoded_visible_mask_sha256"],
                "visible_person_instances": validity["visible_actor_camera_frames"],
                "source_rgb_identical": True,
            }

    report = {
        "schema_version": 1,
        "kind": "synthetic_visible_actor_detector_and_localization_upper_bound",
        "date": "2026-11-09",
        "decision": "reject_detector_only_challenger_preserve_mask_renderer",
        "question": "Is better camera-local visible-person perception sufficient to improve physical crossing precision/recall through unchanged TrackTrack and P065?",
        "sources": {
            "physical_holdout_freeze_sha256": _sha(source_path),
            "detector_training_source_freeze_sha256": _sha(RECEIPTS / "visible-actor-detector-synthetic-train-val-freeze-20261109.json"),
            "dataset_manifest_sha256": _sha(dataset_path),
            "selected_checkpoint_sha256": _sha(checkpoint),
            "training_recipe_sha256": _sha(PASSAGE / "experiment/visible_actor_detector/train.py"),
            "dataset_builder_sha256": _sha(PASSAGE / "experiment/visible_actor_detector/dataset.py"),
            "perception_census_sha256": _sha(census_path),
            "event_replay_sha256": [_sha(path) for path in raw_replays],
            "perfect_person_oracle_replay_sha256": [_sha(path) for path in oracle_paths],
            "detector_replay_predeclared_gate_sha256": _sha(gate_path),
            "oracle_predeclared_gate_sha256": [_sha(oracle_gate), _sha(second_oracle_gate)],
            "oracle_mask_sources": oracle_masks,
        },
        "training": {
            "synthetic_train_frames": 936,
            "family_disjoint_validation_frames": 192,
            "mask_derived_person_boxes_total": 1866,
            "epochs": 22,
            "best_validation_mAP50": 0.93,
            "best_validation_box_recall": 0.879,
            "checkpoint_selection_used_validation_family": True,
            "real_school_training_data": False,
        },
        "detector_perception_box_credit_at_confidence_0_1_iou_0_5": {
            model: {
                "classes": census["results"][model]["classes_in_model"],
                "tp": census["results"][model]["counts"]["tp"],
                "fp": census["results"][model]["counts"]["fp"],
                "fn": census["results"][model]["counts"]["fn"],
            } for model in ("original", "challenger")
        },
        "physical_actor_event_credit_on_three_geometry_heldout_families": counts,
        "physical_event_match_window_ms": 250,
        "event_by_scene": [
            {"family": row["family"], "arm": row["arm"],
             "truth_ms": [t["timestamp_ms"] for t in row["original"]["actor_truth"]],
             "original_events": row["original"]["events"],
             "challenger_events": row["challenger"]["events"],
             "original_inside_track_rows": row["original"]["inside_source_track_rows"],
             "challenger_inside_track_rows": row["challenger"]["inside_source_track_rows"]}
            for row in rows
        ],
        "perfect_camera_local_visible_person_box_upper_bound": {
            "families": [result["family"] for result in oracles],
            "oracle_uses_anonymous_boxes_only": True,
            "source_camera_actor_identity_link": False,
            "original_auxiliary_detections_preserved": True,
            "counts": oracle_counts,
            "by_family_and_arm": [
                {"family": result["family"], "arm": row["arm"],
                 "original_event_ms": [e["timestamp_ms"] for e in row["original"]["events"]],
                 "oracle_event_ms": [e["timestamp_ms"] for e in row["oracle_visible_person"]["events"]],
                 "physical_truth_ms": [t["timestamp_ms"] for t in row["original"]["actor_truth"]]}
                for result in oracles for row in result["rows"]
            ],
        },
        "interpretation": "Box recall rose from 152/232 to 206/232, but unmatched low-confidence person proposals rose from 7 to 54 on synthetic validation. More source tracks did not recover any correctly timed crossing and added two false events net. Even perfect per-camera visible-body boxes on two consumed positive/control pairs recovered zero correctly timed physical crossings; one control produced a false event. Detector-only replacement is insufficient for these failure mechanisms.",
        "additional_regression": "Person-only fine-tune retained 1 class versus the original COCO detector's 80 classes, so it loses auxiliary object information needed by the full installed service.",
        "limitations": "Synthetic-only, with the validation family used for checkpoint choice. Perfect-localization upper bound covers two previously consumed physical families, not proof all real errors are downstream. No loaded Jetson throughput or independent new school accuracy measured; frozen November 10-13 cohort unopened.",
        "production_action": "none_keep_P065",
        "next": "Stop detector-only fine-tuning on consumed scenes. Test physical transfer interpretation using anonymous, camera-local occupancy and motion that generalizes across body scale and independent same-side crowds. Freeze new synthetic families before fitting and credit all false, early, duplicated events. Keep auxiliary classes if any detector successor advances.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    return report


if __name__ == "__main__":
    target = RECEIPTS / "visible-actor-detector-and-oracle-rejection-20261109.json"
    result = build(target)
    print(target, result["physical_actor_event_credit_on_three_geometry_heldout_families"])
