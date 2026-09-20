"""Machine-readable handoff for the active Passage model-development loop."""

from __future__ import annotations

from dataclasses import asdict
import json
from typing import Sequence

from .curriculum import DEFAULT_COUNTS
from .motion import MOTION_STRESS_STYLES, NORMAL_MOTION_STYLES
from .synthetic import (
    SyntheticCadenceProfile,
    SyntheticDetectorArtifactProfile,
    SyntheticPoseProfile,
)


def build_status() -> dict[str, object]:
    return {
        "schema_version": 1,
        "mode": "passage-model-development-status",
        "goal": {
            "inputs": [
                "existing YOLO person boxes/confidence",
                "existing YOLO/RTMPose keypoints/confidence/missingness",
                "existing camera role and source timing",
                "both installed cameras",
            ],
            "core_output": "crossing probability / no-crossing probability",
            "direction": "derive from camera-side / boundary semantics outside the binary classifier when possible",
            "deployment": "Jetson",
            "training_data": "synthetic_only, including fine-tuning and learned calibration; real observations never enter fitting",
            "current_model": "shared local GRU reference plus experimental robustness/context variants; none qualified",
            "latency": "real-time preferred; small bounded delay is acceptable",
            "quality_target": "drive reviewed synthetic and real suites toward zero FN and zero FP; report exact denominators",
            "confidence_target": "high confidence on reliable cases, low confidence on uncertain/novel cases; measure calibration",
        },
        "loop": [
            "generate broad deterministic synthetic bbox+pose worlds",
            "train one Passage model on generated synthetic observations only",
            "regress on independent synthetic worlds",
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
        "known_gaps": [
            {
                "priority": 1,
                "gap": "some source-end trajectories are locally ambiguous: the same inside approach/return shape can be a no-cross endpoint or continue into a later exit; reviewed destination-start misses remain",
                "next": "test one shared bounded destination-camera/context or explicit bounded-delay design; do not add another endpoint specialist or tune family weights around the ambiguity",
            },
            {
                "priority": 2,
                "gap": "reviewed transfer endpoints occupy a lower-confidence, more image-clipped pose domain than the old positive synthetic transfer family",
                "next": "vary pose quality across positive and negative mechanisms without making confidence a label cue; retain the low-FP shared checkpoint as the reference",
            },
            {
                "priority": 3,
                "gap": "bounded anonymous context already carries peer bbox/lifecycle summaries but no peer keypoint geometry; a start-only residual improves synthetic errors yet still misses both reviewed Sep-17 exit endpoints",
                "next": "do not scale the same context model; add richer bounded existing-camera evidence only if peer pose geometry plausibly explains the paired miss, and keep Session-4 context unqualified until A/B timing is validated",
            },
            {
                "priority": 4,
                "gap": "procedural motion and effective camera geometry still need real failure comparisons",
                "next": "compare reconstructed bbox/pose/timing to reviewed failures; extend only the missing mechanism",
            },
            {
                "priority": 5,
                "gap": "parameter selection from real evidence remains manual; executable family generation is available",
                "next": "import video inspect review.json with reconstruct --review/--finding; map generator parameters, then use curriculum/train --family-spec",
            },
            {
                "priority": 6,
                "gap": "Brier/ECE/reliability reports exist and active world/timing APIs still have legacy delegates",
                "next": "use high-confidence errors as reconstruction targets; fit calibration on synthetic only, and migrate legacy primitives only when changing them",
            },
        ],
        "working_surface": {
            "read_first": "docs/passage.md",
            "active_code": "pipeline/src/smartcampus/passage/training/",
            "synthetic_api": "pipeline/src/smartcampus/passage/training/synthetic.py",
            "world_api": "pipeline/src/smartcampus/passage/training/worlds.py",
            "curriculum": "pipeline/src/smartcampus/passage/training/curriculum.py",
            "curriculum_manifest": "dev.ps1 validate passage curriculum --help",
            "motion": "pipeline/src/smartcampus/passage/training/motion.py",
            "trainer": "pipeline/src/smartcampus/passage/training/train.py",
            "synthetic_evaluation": "dev.ps1 validate passage evaluate-synthetic --help",
            "current_evidence": "docs/passage.md#current-evidence-and-next-experiment",
            "real_replay": "dev.ps1 validate passage replay-installed --help",
            "real_evaluation": "dev.ps1 validate passage evaluate-installed --help",
            "real_video_inspection": "dev.ps1 validate video inspect --help",
            "failure_reconstruction": "dev.ps1 validate passage reconstruct --help",
            "tests": "dev.ps1 test pipeline/src/smartcampus/passage/tests -q",
        },
        "legacy": {
            "current_pilot_checkpoint": "passage_current.pt includes installed-data supervision; do not initialize a synthetic-only candidate from it",
            "pilot_passage": "historical prospective qualification/evidence compatibility only; not the active model-development objective",
            "passage_research": "historical experiments plus temporary backing implementations for worlds/timing; do not create new active work there",
            "rule": "historical artifacts may stay immutable for reproducibility; active model, architecture, synthetic data and harness are mutable",
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    if argv:
        raise SystemExit(f"passage status takes no arguments: {' '.join(argv)}")
    print(json.dumps(build_status(), indent=2, sort_keys=False))


if __name__ == "__main__":
    main()
