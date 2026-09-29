"""Machine-readable handoff for the active Passage model-development loop."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence


def build_status() -> dict[str, object]:
    from .curriculum import DEFAULT_COUNTS
    from .motion import MOTION_STRESS_STYLES, NORMAL_MOTION_STYLES
    from .synthetic import (
        SyntheticCadenceProfile,
        SyntheticDetectorArtifactProfile,
        SyntheticPoseProfile,
    )

    root = Path(__file__).resolve().parents[5]
    configured = json.loads((root / "config.json").read_text(encoding="utf-8-sig"))["passage"]
    return {
        "schema_version": 1,
        "mode": "passage-model-development-status",
        "goal": {
            "inputs": [
                "existing YOLO person boxes/confidence",
                "existing full-frame YOLO pose keypoints/confidence/missingness",
                "camera-local SFSORT observations and lifecycle",
                "existing camera role and source timing",
                "both installed cameras",
            ],
            "core_output": "anonymous crossing events with entry/exit direction and confidence",
            "deployment": "Jetson",
            "training_data": "synthetic_only, including fine-tuning and learned calibration; real observations never enter fitting",
            "current_model": "see docs/passage.md#current-state for candidate evidence; architecture and capacity remain mutable",
            "latency": "roughly 1-3 seconds target; report deadline recall and eventual recall separately",
            "quality_target": "drive reviewed synthetic and real suites toward zero FN and zero FP; report exact denominators",
            "confidence_target": "high confidence on reliable cases, low confidence on uncertain/novel cases; measure calibration",
        },
        "configured_runtime": {
            key: configured.get(key)
            for key in ("enabled", "mode", "shadow", "candidate_id", "model_path")
        },
        "loop": [
            "generate broad deterministic synthetic bbox+pose worlds",
            "train one Passage model on generated synthetic observations only",
            "regress through the actual runtime on independent synthetic worlds and continuous streams",
            "inspect absolute FP/FN and endpoint failures; matching a weak baseline is not readiness",
            "replay reviewed real recordings and collect exact failures",
            "reconstruct each real failure as a parameterized synthetic family",
            "expand that family across plausible height/speed/gait/crowding/perception variation",
            "retrain and repeat until the failure disappears without regressions",
        ],
        "synthetic": {
            "default_world_counts": asdict(DEFAULT_COUNTS),
            "ordinary_motion_styles": [style.name for style in NORMAL_MOTION_STYLES],
            "stress_motion_styles": [style.name for style in MOTION_STRESS_STYLES],
            "pose_profile": asdict(SyntheticPoseProfile()),
            "cadence_profile": asdict(SyntheticCadenceProfile()),
            "detector_artifact_profile": asdict(SyntheticDetectorArtifactProfile()),
            "already_supported": [
                "one articulated 3D body drives both detector boxes and pose",
                "production SFSORT in synthetic replay",
                "production pose-to-track matching",
                "height/proportion variation",
                "crowds and close simultaneous traffic",
                "entry/exit, pass-by, retreat, linger, out-and-back, near-jamb and edge families",
                "inside approach/return trajectories with both no-cross and later-exit continuations",
                "continuous mean travel speed in reconstructed families",
                "sideways/backward/turning motion",
                "wave, T-pose, crouch, jump, skip, pause and procedural run stresses",
                "detector drop/duplicate/merge stress",
                "pose dropout/confidence/semantic corruption stress",
                "camera cadence/skew and temporal-phase variation",
            ],
        },
        # Keep changing experiment conclusions in the owning document, not a
        # second handoff here that can send agents back to abandoned experiments.
        "current_priorities": "docs/passage.md#next-development-priorities",
        "working_surface": {
            "read_first": "docs/passage.md",
            "active_code": "pipeline/src/smartcampus/passage/training/",
            "synthetic_api": "pipeline/src/smartcampus/passage/training/synthetic.py",
            "world_api": "pipeline/src/smartcampus/passage/training/worlds.py",
            "curriculum": "pipeline/src/smartcampus/passage/training/curriculum.py",
            "curriculum_manifest": "dev.ps1 validate passage curriculum --help",
            "motion": "pipeline/src/smartcampus/passage/training/motion.py",
            "track_trainer": "dev.ps1 validate passage train --help",
            "scene_trainer": "dev.ps1 validate passage train-scene-crossing --help",
            "synthetic_evaluation": "dev.ps1 validate passage evaluate-synthetic --help",
            "runtime_evaluation": "dev.ps1 validate passage evaluate-runtime-matrix --help",
            "current_evidence": "docs/passage.md#current-state",
            "attendance_integration": "docs/engineering.md#attendance-and-passage",
            "real_replay": "dev.ps1 validate passage replay-installed --help",
            "real_evaluation": "dev.ps1 validate passage evaluate-installed --help",
            "real_video_inspection": "dev.ps1 validate video inspect --help",
            "failure_reconstruction": "dev.ps1 validate passage reconstruct --help",
            "tests": "dev.ps1 test pipeline/src/smartcampus/passage/tests -q",
        },
        "historical_constraints": {
            "current_pilot_checkpoint": "passage_current.pt includes installed-data supervision; do not initialize a synthetic-only candidate from it",
            "pilot_passage": "historical prospective qualification/evidence compatibility only; not the active model-development objective",
            "rule": "historical artifacts may stay immutable for reproducibility; active model, architecture, synthetic data and harness are mutable",
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    argparse.ArgumentParser(
        prog="dev.ps1 validate passage status",
        description="Show the configured runtime, synthetic coverage and active development loop.",
    ).parse_args(argv)
    print(json.dumps(build_status(), indent=2, sort_keys=False))


if __name__ == "__main__":
    main()
