from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from smartcampus.doorway_motion import (  # noqa: E402
    calibrate_paired_thresholds,
    evaluate_paired_thresholds,
    train_motion_classifier,
)
from smartcampus.doorway_sim import (  # noqa: E402
    SimConfig,
    generate_paired_episodes,
    generate_samples,
    load_scene,
    sample_to_dict,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate honest two-camera bbox motion data and train role-specific classifiers."
    )
    parser.add_argument("--scene", type=Path, default=PROJECT_ROOT / "configs" / "doorway_scene.json")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "doorway_motion")
    parser.add_argument("--train-count", type=int, default=12000, help="Samples per camera role.")
    parser.add_argument("--validation-count", type=int, default=5000, help="Independent samples per role.")
    parser.add_argument(
        "--paired-validation-count",
        type=int,
        default=0,
        help="Independent physical episodes; defaults to max(1000, validation-count).",
    )
    parser.add_argument(
        "--paired-test-count",
        type=int,
        default=0,
        help="Held-out physical episodes; defaults to paired-validation-count.",
    )
    parser.add_argument("--seed", type=int, default=731)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene = load_scene(args.scene)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "scene": str(args.scene.resolve()),
        "train_count_per_role": args.train_count,
        "validation_count_per_role": args.validation_count,
        "roles": {},
    }
    model_paths: dict[str, Path] = {}
    for role_index, role in enumerate(("hall_facing", "inside_facing")):
        train = generate_samples(
            scene,
            _config(args.train_count, args.seed + role_index * 1000, role=role, validation=False),
        )
        validation = generate_samples(
            scene,
            _config(args.validation_count, args.seed + 100 + role_index * 1000, role=role, validation=True),
        )
        role_dir = args.output_dir / role
        role_dir.mkdir(parents=True, exist_ok=True)
        _write_jsonl(role_dir / "train.jsonl", train)
        _write_jsonl(role_dir / "validation.jsonl", validation)
        result = train_motion_classifier(
            [sample_to_dict(sample) for sample in train],
            [sample_to_dict(sample) for sample in validation],
            role=role,
            model_path=role_dir / "model.joblib",
            report_path=role_dir / "report.json",
            seed=args.seed + role_index,
        )
        summary["roles"][role] = asdict(result)
        summary["roles"][role]["model_path"] = str(result.model_path.resolve())
        summary["roles"][role]["report_path"] = str(result.report_path.resolve())
        model_paths[role] = result.model_path
        print(
            f"{role}: accuracy={result.accuracy:.4f} action_precision={result.action_precision:.4f} "
            f"action_recall={result.action_recall:.4f} threshold={result.decision_threshold:.6f}"
        )

    paired_count = args.paired_validation_count or max(1000, args.validation_count)
    paired_episodes = generate_paired_episodes(
        scene,
        _paired_config(paired_count, args.seed + 10_000),
    )
    payloads = {role: joblib.load(path) for role, path in model_paths.items()}
    paired_report = calibrate_paired_thresholds(
        payloads["hall_facing"],
        payloads["inside_facing"],
        paired_episodes,
    )
    paired_test_count = args.paired_test_count or paired_count
    paired_test_episodes = generate_paired_episodes(
        scene,
        _paired_config(paired_test_count, args.seed + 20_000),
    )
    paired_test_report = evaluate_paired_thresholds(
        payloads["hall_facing"],
        payloads["inside_facing"],
        paired_test_episodes,
        outside_threshold=float(paired_report["outside_threshold"]),
        inside_threshold=float(paired_report["inside_threshold"]),
    )
    calibrated_thresholds = {
        "hall_facing": float(paired_report["outside_threshold"]),
        "inside_facing": float(paired_report["inside_threshold"]),
    }
    for role, threshold in calibrated_thresholds.items():
        payloads[role]["decision_threshold"] = threshold
        payloads[role]["threshold_calibration"] = "paired_zero_final_false_positives"
        joblib.dump(payloads[role], model_paths[role])
        report_path = Path(summary["roles"][role]["report_path"])
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["individual_strict_action_threshold"] = report["decision_threshold"]
        report["decision_threshold"] = threshold
        report["paired_calibration"] = paired_report
        report["paired_held_out_test"] = paired_test_report
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        summary["roles"][role]["decision_threshold"] = threshold
    summary["paired_validation"] = paired_report
    summary["paired_validation_count"] = paired_count
    summary["paired_held_out_test"] = paired_test_report
    summary["paired_test_count"] = paired_test_count
    (args.output_dir / "paired_report.json").write_text(
        json.dumps(paired_report, indent=2), encoding="utf-8"
    )
    (args.output_dir / "paired_test_report.json").write_text(
        json.dumps(paired_test_report, indent=2), encoding="utf-8"
    )
    print(
        "paired: "
        f"precision={paired_report['precision']:.4f} "
        f"physical_recall={paired_report['physical_recall']:.4f} "
        f"observable_recall={paired_report['observable_recall']:.4f} "
        f"false_positives={paired_report['false_positives']} "
        f"thresholds={paired_report['outside_threshold']:.6f}/{paired_report['inside_threshold']:.6f}"
    )
    print(
        "paired held-out: "
        f"precision={paired_test_report['precision']:.4f} "
        f"physical_recall={paired_test_report['physical_recall']:.4f} "
        f"observable_recall={paired_test_report['observable_recall']:.4f} "
        f"false_positives={paired_test_report['false_positives']}"
    )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _config(count: int, seed: int, *, role: str, validation: bool) -> SimConfig:
    return SimConfig(
        count=count,
        seed=seed,
        entry_fraction=0.48 if role == "hall_facing" else 0.38,
        camera_roles=(role,),
        observation_fps=(5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0),
        observation_fps_weights=(0.18, 0.18, 0.24, 0.16, 0.14, 0.04, 0.03, 0.03),
        missing_frame_rate=0.025 if validation else 0.015,
        fragmentation_rate=0.012 if validation else 0.006,
        forced_tail_dropout_rate=0.34 if validation else 0.24,
        forced_tail_dropout_min_fraction=0.18 if validation else 0.25,
        forced_tail_dropout_max_fraction=0.96,
        jitter_px=4.5 if validation else 3.0,
        camera_yaw_jitter_deg=6.0 if validation else 5.0,
        camera_pitch_jitter_deg=4.0 if validation else 3.0,
        camera_height_jitter_m=0.10 if validation else 0.08,
        terminal_x_jitter_m=0.10 if validation else 0.08,
    )


def _paired_config(count: int, seed: int) -> SimConfig:
    return SimConfig(
        count=count,
        seed=seed,
        entry_fraction=0.45,
        observation_fps=(5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0),
        observation_fps_weights=(0.18, 0.18, 0.24, 0.16, 0.14, 0.04, 0.03, 0.03),
        forced_tail_dropout_rate=0.34,
        forced_tail_dropout_min_fraction=0.18,
        forced_tail_dropout_max_fraction=0.96,
        camera_yaw_jitter_deg=6.0,
        camera_pitch_jitter_deg=4.0,
        camera_height_jitter_m=0.10,
        terminal_x_jitter_m=0.10,
    )


def _write_jsonl(path: Path, samples: list) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample_to_dict(sample), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
