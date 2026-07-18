from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from smartcampus.doorway_sim import SimConfig, generate_samples, load_scene, scene_to_dict, write_dataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate entry vs not-entry doorway bounding-box datasets from a saved 3D scene.")
    parser.add_argument("--scene", type=Path, help="Scene JSON exported from the doorway simulator. Defaults to the built-in near-door scene.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "doorway_sim")
    parser.add_argument("--count", type=int, default=160)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--entry-fraction", type=float, default=0.45)
    parser.add_argument("--min-frames", type=int, default=18)
    parser.add_argument("--max-frames", type=int, default=96)
    parser.add_argument("--jitter-px", type=float, default=3.0)
    parser.add_argument("--missing-frame-rate", type=float, default=0.015)
    parser.add_argument("--fragmentation-rate", type=float, default=0.0)
    parser.add_argument("--min-body-height", type=float, default=1.45)
    parser.add_argument("--max-body-height", type=float, default=1.95)
    parser.add_argument("--min-body-width", type=float, default=0.36)
    parser.add_argument("--max-body-width", type=float, default=0.70)
    parser.add_argument("--max-approach-angle-deg", type=float, default=26.0)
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
    parser.add_argument("--print-scene", action="store_true", help="Print the resolved scene JSON before generating.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene = load_scene(args.scene)
    if args.print_scene:
        print(json.dumps(scene_to_dict(scene), indent=2))
    samples = generate_samples(
        scene,
        SimConfig(
            count=args.count,
            seed=args.seed,
            min_frames=args.min_frames,
            max_frames=args.max_frames,
            entry_fraction=args.entry_fraction,
            jitter_px=args.jitter_px,
            missing_frame_rate=args.missing_frame_rate,
            fragmentation_rate=args.fragmentation_rate,
            min_body_height=args.min_body_height,
            max_body_height=args.max_body_height,
            min_body_width=args.min_body_width,
            max_body_width=args.max_body_width,
            max_approach_angle_deg=args.max_approach_angle_deg,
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
    report = write_dataset(scene, samples, args.output_dir)
    print(
        f"wrote {args.output_dir} | samples={report['sample_count']} "
        f"entry={report['entry_count']} not_entry={report['not_entry_count']} "
        f"counter_accuracy={report['accuracy']}"
    )


if __name__ == "__main__":
    main()
