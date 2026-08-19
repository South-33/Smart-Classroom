"""Normalize SmartCampus human-stack experiment outputs into JSON/CSV/Markdown.

The report deliberately distinguishes *ground-truth* quality metrics from
observation-only SmartCampus replay metrics.  A model cannot win production
selection merely by producing more tracks or more confident landmarks.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from pipeline.evaluation.human_stack_metrics import (
    summarize_replay_tracks,
    summarize_tegrastats,
)


REPLAY_COLUMNS = (
    "name",
    "result_type",
    "architecture",
    "model",
    "detector",
    "pose_model",
    "tracker",
    "provider",
    "precision",
    "detector_input",
    "pose_input",
    "batch_size",
    "timed_frames_or_pairs",
    "fps",
    "latency_p50_ms",
    "latency_p95_ms",
    "detector_tracker_p50_ms",
    "detector_tracker_p95_ms",
    "process_rss_max_mib",
    "gpu_temp_max_c",
    "board_power_mean_w",
    "board_power_p95_w",
    "oc3_increase",
    "person_recall",
    "small_person_recall",
    "partial_person_recall",
    "usable_pose_pct",
    "eyes_nose_recall",
    "occluded_pose_recall",
    "wrong_person_landmark_rate",
    "id_switches",
    "track_fragmentation",
    "track_observations",
    "eyes_nose_usable_ratio_observed",
    "ground_truth_quality",
    "source",
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build normalized human-stack experiment tables.")
    parser.add_argument("inputs", nargs="+", type=Path, help="Run JSON files or directories containing them.")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def _nested(payload: object, *keys: str) -> object:
    value = payload
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _number(payload: object, *keys: str) -> float | None:
    value = _nested(payload, *keys)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _summary_metric(payload: dict[str, Any], key: str, percentile: str) -> float | None:
    section = payload.get(key)
    if not isinstance(section, dict):
        return None
    candidate_keys = (f"{percentile}_ms", percentile)
    for candidate in candidate_keys:
        value = section.get(candidate)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def _pair_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and record.get("record_type") == "pair":
                records.append(record)
    return records


def _precision_from_path(path: object) -> str | None:
    if not isinstance(path, str):
        return None
    lower = path.lower()
    if "int8" in lower:
        return "int8"
    if "fp16" in lower or lower.endswith(".engine"):
        return "fp16"
    if lower.endswith(".onnx"):
        return "fp32/ep-dependent"
    if lower.endswith(".pt") or lower.endswith(".pth"):
        return "framework-dependent"
    return None


def _input_text(value: object) -> str | None:
    if isinstance(value, (list, tuple)):
        return "x".join(str(item) for item in value)
    if isinstance(value, (int, float, str)):
        return str(value)
    return None


def _quality_fields(payload: dict[str, Any]) -> dict[str, object]:
    quality = payload.get("quality")
    if not isinstance(quality, dict):
        return {key: None for key in (
            "person_recall",
            "small_person_recall",
            "partial_person_recall",
            "usable_pose_pct",
            "eyes_nose_recall",
            "occluded_pose_recall",
            "wrong_person_landmark_rate",
            "id_switches",
            "track_fragmentation",
        )} | {"ground_truth_quality": False}
    return {
        "person_recall": quality.get("person_recall"),
        "small_person_recall": quality.get("small_person_recall"),
        "partial_person_recall": quality.get("partial_person_recall"),
        "usable_pose_pct": quality.get("usable_pose_pct"),
        "eyes_nose_recall": quality.get("eyes_nose_recall"),
        "occluded_pose_recall": quality.get("occluded_pose_recall"),
        "wrong_person_landmark_rate": quality.get("wrong_person_landmark_rate"),
        "id_switches": quality.get("id_switches"),
        "track_fragmentation": quality.get("track_fragmentation"),
        "ground_truth_quality": bool(quality.get("ground_truth", False)),
    }


def _normalize_replay(path: Path, payload: dict[str, Any]) -> dict[str, object]:
    pair_path_value = _nested(payload, "profile", "pair_trace", "path")
    pair_path = Path(str(pair_path_value)) if pair_path_value else path.with_suffix(".pairs.jsonl")
    if not pair_path.is_absolute():
        # Replay records its path relative to the repository working directory.
        repo_candidate = Path.cwd() / pair_path
        local_candidate = path.parent / pair_path.name
        pair_path = repo_candidate if repo_candidate.is_file() else local_candidate
    observation = summarize_replay_tracks(_pair_records(pair_path))
    tegrastats = _nested(payload, "profile", "tegrastats", "lines")
    power = summarize_tegrastats(tegrastats if isinstance(tegrastats, list) else [])

    model = payload.get("detector_model") or payload.get("model") or _nested(payload, "model", "path")
    tracker = payload.get("tracker_config") or _nested(payload, "model", "tracker")
    cycle_p50 = _summary_metric(payload, "cycle_ms", "p50")
    cycle_p95 = _summary_metric(payload, "cycle_ms", "p95")
    oc3_start = _number(payload, "profile", "telemetry_summary", "oc3_start")
    oc3_end = _number(payload, "profile", "telemetry_summary", "oc3_end")
    oc3_increase = None if oc3_start is None or oc3_end is None else int(oc3_end - oc3_start)
    row: dict[str, object] = {
        "name": path.stem,
        "result_type": "canonical_replay",
        "architecture": "one-stage-pose+tracker",
        "model": model,
        "detector": model,
        "pose_model": model,
        "tracker": tracker,
        "provider": "TensorRT" if isinstance(model, str) and model.endswith(".engine") else None,
        "precision": _precision_from_path(model),
        "detector_input": _nested(payload, "detector_max_side"),
        "pose_input": _nested(payload, "detector_max_side"),
        "batch_size": 2,
        "timed_frames_or_pairs": payload.get("timed_pairs"),
        "fps": payload.get("pipeline_pairs_per_second"),
        "latency_p50_ms": cycle_p50,
        "latency_p95_ms": cycle_p95,
        "detector_tracker_p50_ms": _summary_metric(payload, "tracker_call_ms", "p50"),
        "detector_tracker_p95_ms": _summary_metric(payload, "tracker_call_ms", "p95"),
        "process_rss_max_mib": _number(payload, "profile", "telemetry_summary", "process_rss_mib", "max"),
        "gpu_temp_max_c": _number(payload, "profile", "telemetry_summary", "gpu_temp_c", "max"),
        "board_power_mean_w": _number(power, "board_input_power_w", "mean"),
        "board_power_p95_w": _number(power, "board_input_power_w", "p95"),
        "oc3_increase": oc3_increase,
        "track_observations": observation.get("track_observations"),
        "eyes_nose_usable_ratio_observed": observation.get("eyes_nose_usable_ratio"),
        "source": str(path),
    }
    row.update(_quality_fields(payload))
    row["observation_detail"] = observation
    return row


def _normalize_rtmlib(path: Path, payload: dict[str, Any]) -> dict[str, object]:
    models = payload.get("models") if isinstance(payload.get("models"), dict) else {}
    latency = payload.get("latency_ms") if isinstance(payload.get("latency_ms"), dict) else {}
    total = latency.get("total") if isinstance(latency.get("total"), dict) else {}
    observations = payload.get("observations") if isinstance(payload.get("observations"), dict) else {}
    pose_model = models.get("pose")
    detector = models.get("detector")
    row: dict[str, object] = {
        "name": path.stem,
        "result_type": "viability_probe",
        "architecture": "one-stage" if payload.get("kind") == "rtmo" else "top-down",
        "model": pose_model if detector is None else f"{detector} -> {pose_model}",
        "detector": detector,
        "pose_model": pose_model,
        "tracker": None,
        "provider": payload.get("provider"),
        "precision": "fp16" if payload.get("provider") == "tensorrt" else "fp32/cuda",
        "detector_input": _input_text(models.get("detector_input")),
        "pose_input": _input_text(models.get("pose_input")),
        "batch_size": 1,
        "timed_frames_or_pairs": payload.get("timed_frames"),
        "fps": None if not isinstance(total.get("mean"), (int, float)) or total.get("mean") == 0 else round(1000.0 / float(total["mean"]), 3),
        "latency_p50_ms": total.get("p50"),
        "latency_p95_ms": total.get("p95"),
        "detector_tracker_p50_ms": _nested(latency, "detector", "p50"),
        "detector_tracker_p95_ms": _nested(latency, "detector", "p95"),
        "process_rss_max_mib": None,
        "gpu_temp_max_c": None,
        "board_power_mean_w": None,
        "board_power_p95_w": None,
        "oc3_increase": None,
        "track_observations": observations.get("pose_instances"),
        "eyes_nose_usable_ratio_observed": observations.get("eyes_nose_usable_ratio"),
        "source": str(path),
    }
    row.update(_quality_fields(payload))
    row["observation_detail"] = observations
    return row


def normalize(path: Path) -> dict[str, object] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("benchmark") == "rtmlib_candidate_viability_probe":
        return _normalize_rtmlib(path, payload)
    if "pipeline_pairs_per_second" in payload and "tracker_call_ms" in payload:
        return _normalize_replay(path, payload)
    return None


def _discover(inputs: list[Path]) -> list[Path]:
    found: set[Path] = set()
    for value in inputs:
        path = value.expanduser()
        if path.is_file() and path.suffix.lower() == ".json":
            found.add(path.resolve())
        elif path.is_dir():
            for candidate in path.rglob("*.json"):
                if candidate.name.endswith(".engine.json"):
                    continue
                found.add(candidate.resolve())
    return sorted(found)


def _markdown(rows: list[dict[str, object]]) -> str:
    lines = [
        "# SmartCampus Human Stack Benchmark",
        "",
        "Ground-truth quality metrics are intentionally blank until an annotated dataset run supplies them. SmartCampus replay observation ratios are shown separately and must not be interpreted as recall.",
        "",
        "| Experiment | Architecture | FPS | p95 ms | Det/track p95 | RSS MiB | Power W | Eyes+nose observed | GT quality |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda item: str(item.get("name"))):
        def text(key: str, digits: int = 2) -> str:
            value = row.get(key)
            if isinstance(value, float):
                return f"{value:.{digits}f}"
            return "" if value is None else str(value)
        lines.append(
            "| {name} | {architecture} | {fps} | {p95} | {detp95} | {rss} | {power} | {face} | {gt} |".format(
                name=text("name"),
                architecture=text("architecture"),
                fps=text("fps"),
                p95=text("latency_p95_ms"),
                detp95=text("detector_tracker_p95_ms"),
                rss=text("process_rss_max_mib"),
                power=text("board_power_mean_w"),
                face=text("eyes_nose_usable_ratio_observed", 3),
                gt="yes" if row.get("ground_truth_quality") else "no",
            )
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = _arguments()
    rows = [row for path in _discover(args.inputs) if (row := normalize(path)) is not None]
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps({"schema_version": 1, "experiments": rows}, indent=2) + "\n", encoding="utf-8")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPLAY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.write_text(_markdown(rows), encoding="utf-8")
    print(f"normalized {len(rows)} experiments")
    print(args.output_json)
    print(args.output_csv)
    print(args.output_markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
