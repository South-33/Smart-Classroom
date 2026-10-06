"""Measure Passage video review quality through the Antigravity CLI.

The evaluated agent sees only ``review.mp4`` in an isolated temporary
workspace.  Ground truth and timing data remain outside that workspace and are
used only after the Antigravity turn completes.  This prevents accidental
answer leakage while exposing stream-json tool trajectories, latency and token
costs for harness tuning.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any, Mapping

try:
    from pipeline.validation.video_review_harness import (
        map_refinement_time,
        map_review_decisions,
        map_video_time,
    )
except ImportError:  # Direct script execution.
    from video_review_harness import map_refinement_time, map_review_decisions, map_video_time


DEFAULT_MODEL = "gemini-3.8-flash-medium"
DEFAULT_EFFORT = "medium"


REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["crossings", "hard_negatives", "notes", "tooling_feedback"],
    "properties": {
        "crossings": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["direction", "start_seconds", "end_seconds", "description"],
                "properties": {
                    "direction": {"type": "string", "enum": ["entry", "exit", "unknown"]},
                    "start_seconds": {"type": "number", "minimum": 0},
                    "end_seconds": {"type": "number", "minimum": 0},
                    "description": {"type": "string"},
                },
            },
        },
        "hard_negatives": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["start_seconds", "end_seconds", "description"],
                "properties": {
                    "start_seconds": {"type": "number", "minimum": 0},
                    "end_seconds": {"type": "number", "minimum": 0},
                    "description": {"type": "string"},
                },
            },
        },
        "notes": {"type": "string"},
        "tooling_feedback": {"type": "string"},
    },
}


def review_prompt(*, refinement: bool = False) -> str:
    """Short prompt that steers tool choice without hand-holding reasoning."""
    if refinement:
        return (
            "Use your native file/media viewer to watch `review.mp4`. This is a slowed temporal "
            "refinement of one short suspicious doorway interval. Do NOT run code, ffmpeg, "
            "OpenCV, screenshots, or frame extraction; use the normal file viewer on the MP4 "
            "itself. LEFT=outside, RIGHT=inside. Decide whether a real person crossing occurs. "
            "A crossing requires coherent source-to-destination threshold traversal supported by both views. "
            "The camera fields can overlap and saved frames can be slightly skewed, so brief simultaneous "
            "visibility in both views is allowed. One-sided appearance/disappearance, doorway approach, "
            "or visual resemblance without motion continuity is not enough. "
            "Report entry (outside->inside), exit (inside->outside), or unknown with times in "
            "THIS SLOWED VIDEO'S PLAYER seconds. Start/end must tightly bound the doorway "
            "transfer itself, not the person's approach before it or walking after it. "
            "Ambiguous=UNKNOWN. Return ONLY one JSON object "
            "with keys crossings, hard_negatives, notes, and tooling_feedback; no markdown. "
            "Keep tooling_feedback to one short concrete review-tool issue, or `none`."
        )
    return (
        "Use your native file/media viewer to watch `review.mp4`. Do NOT run code, ffmpeg, "
        "OpenCV, screenshots, or frame extraction to inspect it; use the normal file viewer "
        "on the MP4 itself. LEFT=outside, RIGHT=inside. Find every real person crossing and "
        "report entry (outside->inside) or exit (inside->outside) with VIDEO PLAYER seconds. "
        "A crossing requires coherent source-to-destination threshold traversal supported by both views. "
        "The camera fields can overlap and saved frames can be slightly skewed, so brief simultaneous "
        "visibility in both views is allowed. One-sided appearance/disappearance, doorway approach, "
        "or visual resemblance without motion continuity is not enough. "
        "Report clear tempting no-crossing intervals too. Ambiguous=UNKNOWN. Return ONLY one "
        "JSON object with keys crossings, hard_negatives, notes, and tooling_feedback; no markdown. "
        "Each crossing must include direction, start_seconds, end_seconds, description. Each "
        "hard_negative must include start_seconds, end_seconds, description. Keep tooling_feedback "
        "to one short concrete review-tool issue, or `none`."
    )


def _agy() -> str:
    value = shutil.which("agy")
    if not value:
        raise RuntimeError("Antigravity CLI (`agy`) is not available on PATH")
    return value


def _strip_code_fence(value: str) -> str:
    text = value.strip()
    if text.startswith("```"):
        first_newline = text.find("\n")
        if first_newline >= 0:
            text = text[first_newline + 1 :]
        if text.endswith("```"):
            text = text[:-3]
    return text.strip()


def _parse_review_text(value: str) -> dict[str, Any] | None:
    """Accept clean JSON or a fenced/prose-wrapped JSON object."""
    text = _strip_code_fence(value)
    candidates = [text]
    first = text.find("{")
    last = text.rfind("}")
    if first >= 0 and last > first:
        candidates.append(text[first : last + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _parse_events(raw: str) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    events: list[dict[str, Any]] = []
    result: dict[str, Any] | None = None
    for line in raw.splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            event = json.loads(text)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        events.append(event)
        if event.get("event") == "result" and isinstance(event.get("result"), dict):
            result = event["result"]
    return events, result


def _trajectory(events: list[dict[str, Any]]) -> dict[str, Any]:
    tools: list[dict[str, Any]] = []
    agent_steps: list[dict[str, Any]] = []
    for event in events:
        if event.get("event") != "step_update":
            continue
        step = event.get("step_update")
        if not isinstance(step, dict) or step.get("state") != "DONE":
            continue
        if step.get("step_type") == "tool":
            info = step.get("tool_info") if isinstance(step.get("tool_info"), dict) else {}
            tools.append(
                {
                    "step_index": step.get("step_index"),
                    "name": step.get("tool_name") or info.get("name"),
                    "duration_seconds": step.get("duration_seconds"),
                    "parameters": info.get("parameters"),
                }
            )
        elif step.get("step_type") == "agent_response":
            agent_steps.append(
                {
                    "step_index": step.get("step_index"),
                    "duration_seconds": step.get("duration_seconds"),
                    "usage": step.get("usage"),
                }
            )
    forbidden_tools = []
    for tool in tools:
        name = str(tool.get("name") or "")
        parameters = tool.get("parameters") if isinstance(tool.get("parameters"), Mapping) else {}
        viewed = str(parameters.get("AbsolutePath") or "")
        if name == "view_file" and Path(viewed).name.lower() == "review.mp4":
            continue
        forbidden_tools.append(tool)
    return {
        "tool_calls": tools,
        "tool_call_count": len(tools),
        "video_view_calls": sum(
            1
            for tool in tools
            if tool.get("name") == "view_file"
            and str((tool.get("parameters") or {}).get("AbsolutePath") or "").lower().endswith(".mp4")
        ),
        "forbidden_tool_calls": forbidden_tools,
        "agent_steps": agent_steps,
    }


def _mapped_crossings(
    review: Mapping[str, Any],
    package: Path | None,
    refinement: Path | None = None,
    media: str | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for crossing in review.get("crossings") or []:
        if not isinstance(crossing, Mapping):
            continue
        start_raw = crossing.get("start_seconds")
        if start_raw is None:
            start_raw = crossing.get("start_time")
        if start_raw is None:
            start_raw = crossing.get("start")
        end_raw = crossing.get("end_seconds")
        if end_raw is None:
            end_raw = crossing.get("end_time")
        if end_raw is None:
            end_raw = crossing.get("end")
        start_video = float(start_raw or 0.0)
        end_video = float(end_raw if end_raw is not None else start_video)
        if package is not None and media is not None:
            mapped = map_review_decisions(package, {"media": media, "decisions": [{
                "truth": _normalize_direction(crossing.get("direction") or crossing.get("type")),
                "start_seconds": start_video, "end_seconds": end_video,
            }]})["decisions"][0]
            start_session, end_session = mapped["start_seconds"], mapped["end_seconds"]
            timing_quality = "paired_media_time"
        elif refinement is not None:
            start_map = map_refinement_time(refinement, start_video)
            end_map = map_refinement_time(refinement, end_video)
            start_session = float(start_map["session_seconds"])
            end_session = float(end_map["session_seconds"])
            timing_quality = start_map.get("timing_quality")
        elif package is None:
            start_session = start_video
            end_session = end_video
            timing_quality = "unmapped_video_time"
        else:
            start_map = map_video_time(package, start_video)
            end_map = map_video_time(package, end_video)
            start_session = float(start_map["session_seconds"])
            end_session = float(end_map["session_seconds"])
            timing_quality = start_map.get("timing_quality")
        rows.append(
            {
                **dict(crossing),
                "video_start_seconds": start_video,
                "video_end_seconds": end_video,
                "session_start_seconds": round(start_session, 6),
                "session_end_seconds": round(end_session, 6),
                "timing_quality": timing_quality,
                "review_clock": "refinement" if refinement is not None else "overview",
            }
        )
    return rows


def _normalize_direction(value: Any) -> str:
    text = str(value or "").strip().lower().replace(" ", "")
    if text in {"entry", "outside->inside", "outside→inside", "outside-to-inside"}:
        return "entry"
    if text in {"exit", "inside->outside", "inside→outside", "inside-to-outside"}:
        return "exit"
    return text


def _score_certified_truth(
    review: Mapping[str, Any],
    ground_truth: Path,
    package: Path | None,
    refinement: Path | None = None,
    *,
    match_margin_seconds: float = 2.0,
    media: str | None = None,
) -> dict[str, Any]:
    truth = json.loads(ground_truth.read_text(encoding="utf-8-sig"))
    predictions = _mapped_crossings(review, package, refinement, media)
    events = [row for row in (truth.get("events") or []) if isinstance(row, Mapping)]
    negatives = [row for row in (truth.get("hard_negative_intervals") or []) if isinstance(row, Mapping)]
    scoring_window: dict[str, float] | None = None
    scoring_intervals = None
    if package is not None and media is not None:
        package_meta = json.loads(package.read_text(encoding="utf-8-sig"))
        clips = package_meta.get("clips") or [package_meta["video"]]
        clip = next((row for row in clips if row["path"] == media), None)
        if clip is not None:
            duration = float(clip["duration_seconds"])
        else:
            descriptor = (package.parent / media).with_suffix(".json")
            duration = float(json.loads(descriptor.read_text())["refined_duration_seconds"])
        scoring_intervals = map_review_decisions(package, {"media": media, "decisions": [{
            "truth": "no_crossing", "start_seconds": 0, "end_seconds": duration,
        }]})["decisions"]
        def fully_visible(row: Mapping[str, Any]) -> bool:
            return any(span["start_seconds"] <= float(row["start_seconds"])
                       and float(row.get("end_seconds", row["start_seconds"])) <= span["end_seconds"]
                       for span in scoring_intervals)
        events = [row for row in events if fully_visible(row)]
        negatives = [row for row in negatives if fully_visible(row)]
    elif refinement is not None:
        refinement_meta_path = refinement.resolve()
        if refinement_meta_path.suffix.lower() == ".mp4":
            refinement_meta_path = refinement_meta_path.with_suffix(".json")
        refinement_meta = json.loads(refinement_meta_path.read_text(encoding="utf-8-sig"))
        mapping = refinement_meta.get("mapping") if isinstance(refinement_meta.get("mapping"), Mapping) else {}
        window_start = float(mapping.get("canonical_session_start_seconds") or 0.0)
        window_end = float(mapping.get("canonical_session_end_seconds") or window_start)
        scoring_window = {"start_seconds": window_start, "end_seconds": window_end}
        events = [
            row
            for row in events
            if max(float(row.get("start_seconds") or 0.0), window_start)
            < min(float(row.get("end_seconds") or row.get("start_seconds") or 0.0), window_end)
        ]
        negatives = [
            row
            for row in negatives
            if max(float(row.get("start_seconds") or 0.0), window_start)
            < min(float(row.get("end_seconds") or row.get("start_seconds") or 0.0), window_end)
        ]
    matched_prediction_indexes: set[int] = set()
    event_rows: list[dict[str, Any]] = []
    for event in events:
        direction = _normalize_direction(event.get("direction"))
        start = float(event.get("start_seconds") or 0.0)
        end = float(event.get("end_seconds") or start)
        best_index: int | None = None
        best_error: float | None = None
        truth_mid = (start + end) / 2.0
        for index, prediction in enumerate(predictions):
            if index in matched_prediction_indexes:
                continue
            if _normalize_direction(
                prediction.get("direction") if prediction.get("direction") is not None else prediction.get("type")
            ) != direction:
                continue
            pred_start = float(prediction["session_start_seconds"])
            pred_end = float(prediction["session_end_seconds"])
            if pred_end < start - match_margin_seconds or pred_start > end + match_margin_seconds:
                continue
            pred_mid = (pred_start + pred_end) / 2.0
            error = abs(pred_mid - truth_mid)
            if best_error is None or error < best_error:
                best_error = error
                best_index = index
        if best_index is not None:
            matched_prediction_indexes.add(best_index)
        event_rows.append(
            {
                "event_id": event.get("event_id"),
                "direction": direction,
                "truth_start_seconds": start,
                "truth_end_seconds": end,
                "matched": best_index is not None,
                "prediction_index": best_index,
                "midpoint_error_seconds": None if best_error is None else round(best_error, 6),
            }
        )

    negative_violations: list[dict[str, Any]] = []
    for index, prediction in enumerate(predictions):
        pred_start = float(prediction["session_start_seconds"])
        pred_end = float(prediction["session_end_seconds"])
        pred_mid = (pred_start + pred_end) / 2.0
        for negative_index, negative in enumerate(negatives):
            neg_start = float(negative.get("start_seconds") or 0.0)
            neg_end = float(negative.get("end_seconds") or neg_start)
            if neg_start <= pred_mid <= neg_end:
                negative_violations.append(
                    {
                        "prediction_index": index,
                        "negative_index": negative_index,
                        "prediction_midpoint_seconds": round(pred_mid, 6),
                        "negative_start_seconds": neg_start,
                        "negative_end_seconds": neg_end,
                    }
                )
    return {
        "certified_event_count": len(events),
        "matched_certified_event_count": sum(bool(row["matched"]) for row in event_rows),
        "certified_event_recall": (
            1.0 if not events else sum(bool(row["matched"]) for row in event_rows) / len(events)
        ),
        "certified_hard_negative_count": len(negatives),
        "hard_negative_crossing_violation_count": len(negative_violations),
        "event_matches": event_rows,
        "hard_negative_crossing_violations": negative_violations,
        "unverified_extra_crossing_count": max(0, len(predictions) - len(matched_prediction_indexes)),
        "mapped_crossings": predictions,
        "scoring_window": scoring_window,
        "scoring_intervals": scoring_intervals,
        "note": "Extra crossings outside certified intervals are unverified, not automatically false positives.",
    }


def run_eval(
    video: Path,
    output_dir: Path,
    *,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    timeout_seconds: float = 120.0,
    package: Path | None = None,
    refinement: Path | None = None,
    ground_truth: Path | None = None,
    structured_output: bool = False,
    sandbox: bool = False,
) -> dict[str, Any]:
    video = video.resolve()
    output_dir = output_dir.resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    output_dir.mkdir(parents=True, exist_ok=True)
    schema_path = output_dir / "review_schema.json"
    if structured_output:
        schema_path.write_text(json.dumps(REVIEW_SCHEMA, indent=2) + "\n", encoding="utf-8")
    events_path = output_dir / "events.ndjson"
    stderr_path = output_dir / "stderr.log"
    log_path = output_dir / "agy.log"

    with tempfile.TemporaryDirectory(prefix="passage-video-eval-") as temp:
        workspace = Path(temp)
        review_path = workspace / "review.mp4"
        try:
            review_path.hardlink_to(video)
        except OSError:
            shutil.copy2(video, review_path)
        command = [
            _agy(),
            "-p",
            review_prompt(refinement=refinement is not None),
            "--model",
            model,
            "--effort",
            effort,
            "--dangerously-skip-permissions",
            "--output-format",
            "stream-json",
            "--print-timeout",
            f"{max(1, int(timeout_seconds))}s",
            "--log-file",
            str(log_path),
        ]
        if sandbox:
            command.append("--sandbox")
        if structured_output:
            command.extend(["--json-schema", str(schema_path)])
        started = time.perf_counter()
        completed = subprocess.run(
            command,
            cwd=workspace,
            check=False,
            capture_output=True,
            text=True,
        )
        wall_seconds = time.perf_counter() - started

    events_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    events, result_event = _parse_events(completed.stdout)
    structured = (result_event or {}).get("structured_output")
    review: dict[str, Any] | None = dict(structured) if isinstance(structured, Mapping) else None
    response_text = str((result_event or {}).get("response") or "")
    if review is None and response_text:
        review = _parse_review_text(response_text)
    trajectory = _trajectory(events)
    valid_eval = bool(
        review is not None
        and trajectory.get("video_view_calls")
        and not trajectory.get("forbidden_tool_calls")
    )
    payload: dict[str, Any] = {
        "schema_version": 1,
        "video": str(video),
        "model": model,
        "effort": effort,
        "structured_output": structured_output,
        "wall_seconds": round(wall_seconds, 6),
        "return_code": completed.returncode,
        "status": (result_event or {}).get("status"),
        "conversation_id": (result_event or {}).get("conversation_id"),
        "usage": (result_event or {}).get("usage"),
        "review": review,
        "trajectory": trajectory,
        "valid_eval": valid_eval,
        "events_path": str(events_path),
        "stderr_path": str(stderr_path),
        "log_path": str(log_path),
    }
    if review is not None and ground_truth is not None:
        media = str(video.relative_to(package.resolve().parent)).replace("\\", "/") if package is not None else None
        payload["certified_truth_score"] = _score_certified_truth(
            review,
            ground_truth.resolve(),
            package.resolve() if package is not None else None,
            refinement.resolve() if refinement is not None else None,
            media=media,
        )
    _write = output_dir / "summary.json"
    _write.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _compact(result: Mapping[str, Any]) -> dict[str, Any]:
    trajectory = result.get("trajectory") if isinstance(result.get("trajectory"), Mapping) else {}
    return {
        "status": result.get("status"),
        "return_code": result.get("return_code"),
        "wall_seconds": result.get("wall_seconds"),
        "usage": result.get("usage"),
        "tool_calls": trajectory.get("tool_calls"),
        "video_view_calls": trajectory.get("video_view_calls"),
        "forbidden_tool_calls": trajectory.get("forbidden_tool_calls"),
        "review": result.get("review"),
        "valid_eval": result.get("valid_eval"),
        "certified_truth_score": result.get("certified_truth_score"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Antigravity video review behavior and cost.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--package", type=Path)
    parser.add_argument("--refinement", type=Path)
    parser.add_argument("--ground-truth", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--effort", default=DEFAULT_EFFORT)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--structured",
        action="store_true",
        help="enforce Antigravity JSON schema output (off by default; media/tool turns can be less reliable with it)",
    )
    parser.add_argument(
        "--sandbox",
        action="store_true",
        help="restrict terminal access to the temporary workspace; can be slower for media turns",
    )
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    result = run_eval(
        args.video,
        args.output_dir,
        model=args.model,
        effort=args.effort,
        timeout_seconds=args.timeout,
        package=args.package,
        refinement=args.refinement,
        ground_truth=args.ground_truth,
        structured_output=args.structured,
        sandbox=args.sandbox,
    )
    print(json.dumps(result if args.full else _compact(result), indent=2))


if __name__ == "__main__":
    main()
