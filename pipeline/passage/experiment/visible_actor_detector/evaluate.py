"""Replay synthetic visible-mask fine-tuned detector with unchanged P065.

The new model changes only the source per-camera detector weights. TrackTrack,
top-down pose enrichment, feature packing, decoder and settlement stay fixed.
No production process, real review source or cross-camera identity is touched.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from pipeline.passage.experiment.detector_scale import run as baseline
from pipeline.passage.training import rendered_observation as ro
from pipeline.runtime.backends import create_person_tracker


def _trained_factory(weights: Path):
    def create(config, *, frame_rates):
        copied = deepcopy(config)
        copied.model.yolo_model = str(weights.resolve())
        copied.model.yolo_engine_path = None
        return create_person_tracker(copied, frame_rates=frame_rates)
    return create


def evaluate(source_freeze: Path, weights: Path, result_path: Path,
             *, families: tuple[str, ...] = ()) -> dict:
    if result_path.exists():
        raise FileExistsError(result_path)
    frozen_bytes = source_freeze.read_bytes()
    source = json.loads(frozen_bytes)
    if source.get("kind") != "synthetic_doorway_flow_source_freeze_v1":
        raise ValueError("expected source-hash-verified synthetic physical scenes")
    if not weights.is_file():
        raise FileNotFoundError(weights)
    production, detector, pose, passage, _ = ro._model_paths()
    rows = []
    for group in source["groups"]:
        if families and group["name"] not in families:
            continue
        for arm, spec in group["arms"].items():
            folder = baseline.RENDERS / spec["scene"]
            manifest_bytes = (folder / "render-manifest.json").read_bytes()
            if sha256(manifest_bytes).hexdigest() != spec["manifest_sha256"]:
                raise AssertionError("source manifest changed")
            manifest = json.loads(manifest_bytes)
            if ro.rendered_frame_set_sha256(folder, manifest) != spec["frames_sha256"]:
                raise AssertionError("RGB changed")
            truth = [] if spec["truth"] is None else [spec["truth"]]
            row_source = {
                "folder": folder, "manifest": manifest,
                "pixels_sha256": spec["frames_sha256"],
                "manifest_sha256": spec["manifest_sha256"],
                "truth": truth,
            }
            original = baseline._replay_one(
                production, passage, pose,
                case=group["name"], arm=arm,
                variant="p065_original_detector", weights=detector,
                sources=row_source,
            )
            with patch.object(ro, "create_person_tracker", _trained_factory(weights)):
                challenger = baseline._replay_one(
                    production, passage, pose,
                    case=group["name"], arm=arm,
                    variant="synthetic_visible_mask_person_detector", weights=weights,
                    sources=row_source,
                )
            for key in ("source_manifest_sha256", "source_rgb_sha256", "actor_truth"):
                if original[key] != challenger[key]:
                    raise AssertionError(f"model comparison source changed: {key}")
            rows.append({"family": group["name"], "arm": arm,
                         "original": original, "challenger": challenger})
    if not rows:
        raise ValueError("no scenes selected")
    counts = {}
    for name in ("original", "challenger"):
        counts[name] = {
            metric: sum(row[name]["actor_credit"][metric] for row in rows)
            for metric in ("tp", "fp", "fn")
        }
    result = {
        "kind": "synthetic_visible_mask_fine_tuned_detector_production_TrackTrack_P065_replay",
        "source_freeze_sha256": sha256(frozen_bytes).hexdigest(),
        "detector_baseline_sha256": sha256(detector.read_bytes()).hexdigest(),
        "detector_challenger_sha256": sha256(weights.read_bytes()).hexdigest(),
        "p065_checkpoint_sha256": sha256(passage.read_bytes()).hexdigest(),
        "selected_families": list(families),
        "counts": counts,
        "rows": rows,
        "production_action": "none_keep_P065",
        "limitations": "Synthetic actor-time truth, not independently reviewed school accuracy. Same model architecture, but Jetson loaded FPS not measured. No cross-camera identity matching.",
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-freeze", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", action="append", default=[])
    args = parser.parse_args()
    result = evaluate(args.source_freeze, args.weights, args.output,
                      families=tuple(args.family))
    print(json.dumps({"output": str(args.output), "counts": result["counts"]}), flush=True)


if __name__ == "__main__":
    main()
