from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from smartcampus.doorway_sim import SimConfig, generate_samples, load_scene, write_dataset  # noqa: E402
from smartcampus.entry_classifier import load_samples_jsonl, train_entry_classifier  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an entry/not-entry classifier from doorway bbox sequences.")
    parser.add_argument("--samples", type=Path, help="Existing samples.jsonl. If omitted, generate synthetic samples first.")
    parser.add_argument("--scene", type=Path, help="Scene JSON for synthetic generation.")
    parser.add_argument("--generated-dir", type=Path, default=PROJECT_ROOT / "output" / "entry_classifier_dataset")
    parser.add_argument("--model-path", type=Path, default=PROJECT_ROOT / "output" / "entry_classifier" / "entry_classifier.joblib")
    parser.add_argument("--report-path", type=Path, default=PROJECT_ROOT / "output" / "entry_classifier" / "report.json")
    parser.add_argument("--model-family", choices=("voting", "hgb_fast"), default="voting")
    parser.add_argument("--fit-all-for-artifact", action="store_true")
    parser.add_argument("--count", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--entry-fraction", type=float, default=0.48)
    parser.add_argument("--min-frames", type=int, default=14)
    parser.add_argument("--max-frames", type=int, default=96)
    parser.add_argument("--max-approach-angle-deg", type=float, default=26.0)
    parser.add_argument("--missing-frame-rate", type=float, default=0.015)
    parser.add_argument("--fragmentation-rate", type=float, default=0.0)
    parser.add_argument("--min-body-height", type=float, default=1.45)
    parser.add_argument("--max-body-height", type=float, default=1.95)
    parser.add_argument("--min-body-width", type=float, default=0.36)
    parser.add_argument("--max-body-width", type=float, default=0.70)
    parser.add_argument("--camera-profile", action="append", dest="camera_profiles", help="Camera profile id to sample. Repeatable.")
    parser.add_argument("--camera-slot", action="append", dest="camera_slots", help="Camera slot to sample, e.g. A or B. Repeatable.")
    parser.add_argument("--camera-role", action="append", dest="camera_roles", choices=("hall_facing", "inside_facing"), help="Authored camera role to sample. Repeatable.")
    parser.add_argument("--observation-fps", action="append", type=float, dest="observation_fps", help="Effective tracker FPS to sample. Repeatable; defaults are weighted toward the Jetson's 5-15 FPS range.")
    parser.add_argument("--min-route-seconds", type=float, default=1.2)
    parser.add_argument("--max-route-seconds", type=float, default=6.0)
    parser.add_argument("--camera-yaw-jitter-deg", type=float, default=5.0)
    parser.add_argument("--camera-pitch-jitter-deg", type=float, default=3.0)
    parser.add_argument("--camera-height-jitter-m", type=float, default=0.08)
    parser.add_argument("--min-observable-commit-ms", type=float, default=100.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.samples is None:
        scene = load_scene(args.scene)
        samples = generate_samples(
            scene,
            SimConfig(
                count=args.count,
                seed=args.seed,
                min_frames=args.min_frames,
                max_frames=args.max_frames,
                entry_fraction=args.entry_fraction,
                max_approach_angle_deg=args.max_approach_angle_deg,
                missing_frame_rate=args.missing_frame_rate,
                fragmentation_rate=args.fragmentation_rate,
                min_body_height=args.min_body_height,
                max_body_height=args.max_body_height,
                min_body_width=args.min_body_width,
                max_body_width=args.max_body_width,
                camera_profiles=tuple(args.camera_profiles or ("arducam_b0497_1080p60", "elp_16mp_1080p30")),
                camera_slots=tuple(args.camera_slots or ("A", "B")),
                camera_roles=tuple(args.camera_roles or ("hall_facing", "inside_facing")),
                observation_fps=tuple(args.observation_fps or (5, 7.5, 10, 12.5, 15, 20, 25, 30)),
                min_route_seconds=args.min_route_seconds,
                max_route_seconds=args.max_route_seconds,
                camera_yaw_jitter_deg=args.camera_yaw_jitter_deg,
                camera_pitch_jitter_deg=args.camera_pitch_jitter_deg,
                camera_height_jitter_m=args.camera_height_jitter_m,
                min_observable_commit_ms=args.min_observable_commit_ms,
            ),
        )
        dataset_report = write_dataset(scene, samples, args.generated_dir)
        print(
            f"generated {args.generated_dir} | samples={dataset_report['sample_count']} "
            f"counter_accuracy={dataset_report['accuracy']}"
        )
    else:
        samples = load_samples_jsonl(args.samples)

    result = train_entry_classifier(
        samples,
        model_path=args.model_path,
        report_path=args.report_path,
        seed=args.seed,
        model_family=args.model_family,
        fit_all_for_artifact=args.fit_all_for_artifact,
    )
    print(
        f"trained {args.model_path} | accuracy={result.accuracy:.4f} "
        f"confusion={result.confusion} report={result.report_path}"
    )
    print("top_features=" + ", ".join(item["feature"] for item in result.feature_importance[:6]))


if __name__ == "__main__":
    main()
