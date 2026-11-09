"""Replay unchanged P065 on the same frozen synthetic RGB motion-probe sources."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from pipeline.passage.experiment.detector_scale.run import _replay_one
from pipeline.passage.experiment.doorway_flow.run import RENDERS, _read_source
from pipeline.passage.training import rendered_observation as ro


def replay(freeze_path: Path, output_path: Path) -> dict:
    if output_path.exists():
        raise FileExistsError(output_path)
    source = freeze_path.read_bytes()
    freeze = json.loads(source)
    if freeze.get("kind") != "synthetic_doorway_flow_source_freeze_v1":
        raise ValueError("must replay a source-verified synthetic RGB freeze")
    production, detector, pose, passage, _tracker = ro._model_paths()
    results = []
    for group in freeze["groups"]:
        for arm in ("positive", "control"):
            spec = group["arms"][arm]
            manifest, manifest_hash, frame_hash = _read_source(spec["scene"])
            if manifest_hash != spec["manifest_sha256"] or frame_hash != spec["frames_sha256"]:
                raise AssertionError(f"frozen RGB source changed: {spec['scene']}")
            truth = [] if spec["truth"] is None else [spec["truth"]]
            result = _replay_one(
                production, passage, pose,
                case=group["name"], arm=arm,
                variant="p065_original_detector",
                weights=detector,
                sources={
                    "folder": RENDERS / spec["scene"],
                    "manifest": manifest,
                    "manifest_sha256": manifest_hash,
                    "pixels_sha256": frame_hash,
                    "truth": truth,
                },
            )
            results.append(result)
    counts = Counter()
    for row in results:
        for key in ("tp", "fp", "fn"):
            counts[key] += row["actor_credit"][key]
    report = {
        "kind": "frozen_synthetic_doorway_flow_original_P065_RGB_replay",
        "source_freeze_sha256": sha256(source).hexdigest(),
        "base": "unchanged production detector, TrackTrack, topdown pose and P065",
        "event_actor_credit_tolerance_ms": 250,
        "results": results,
        "counts": {key: counts[key] for key in ("tp", "fp", "fn")},
        "production_action": "none_P065_retained",
        "limitations": (
            "Synthetic sources with physically predeclared actor-specific truth, "
            "not independent real-world accuracy. Original detector is run "
            "offline on the laptop, not a loaded Jetson throughput test."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.source_freeze, args.output)
    print(json.dumps({"output": str(args.output), "counts": result["counts"]}),
          flush=True)


if __name__ == "__main__":
    main()
