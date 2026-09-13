"""Development replay probe for V30-family profiles on spent real recordings.

This is deliberately not an acceptance scorer. It exists to answer small
mechanism questions on already-spent recordings while reusing the same saved-
track ingestion loop as controlled V30 replay. In particular it can compare
the historical baseline PersonViT scheduler with the current endpoint-demand
scheduler without changing detector/profile semantics.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from smartcampus.passage.v30_profile import V30_CANDIDATE_ID, V30_PROFILE
from smartcampus.passage.v30_runtime import V30PassageRuntime

from .controlled_v30_replay import (
    _doorway_relevant,
    _replay_unit_with_runtime,
    production_v30_runtime_config,
)
from .real_recording_candidate_replay import ReplayUnit, _load_sessions, _sha256
from .real_recording_v8_replay import (
    _embedding_key,
    _load_embedding_cache,
    build_embedding_cache_for_units,
)
from .research_candidate_profile import load_research_candidate


DEFAULT_MEDIA_ROOT = Path("output/automatic_recordings")
DEFAULT_MODEL = Path("output/soma_personvit/personvit_vits16_ain_unified_aug_n.onnx")
DEFAULT_OUTPUT_ROOT = Path("output/experiments/passage_research/profile_probe")


def _parse_window(value: str) -> tuple[str, float, float]:
    try:
        name, start, end = value.split(":", 2)
        start_s = float(start)
        end_s = float(end)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("window must be NAME:START_SECONDS:END_SECONDS") from exc
    if not name.strip() or start_s < 0.0 or end_s <= start_s:
        raise argparse.ArgumentTypeError("window requires a name and 0 <= start < end")
    return name.strip(), start_s, end_s


def _make_units(session: Any, windows: list[tuple[str, float, float]]) -> list[ReplayUnit]:
    return [
        ReplayUnit(
            unit_id=name,
            group_id=session.group_id,
            window_start=session.started_at + timedelta(seconds=start_s),
            window_end=session.started_at + timedelta(seconds=end_s),
            positive_truth_ids=(),
            negative_session_ids=(),
        )
        for name, start_s, end_s in windows
    ]


def _historical_baseline_selector(
    runtime: V30PassageRuntime,
    cycle: Any,
) -> tuple[list[tuple[str, Mapping[str, Any], str]], int]:
    """Reconstruct the pre-endpoint-demand 100 ms PersonViT scheduler."""

    candidates: list[
        tuple[tuple[float, float, str, int], str, Mapping[str, Any], str]
    ] = []
    due_count = 0
    for slot, role in (("A", "inside"), ("B", "outside")):
        payload = ((cycle.row.get("tracks") or {}).get(slot) or {})
        if not bool(payload.get("matched")):
            continue
        source_size = payload.get("frame_size") or [1920, 1080]
        frame_size = (int(source_size[0]), int(source_size[1]))
        for track in payload.get("tracks") or []:
            raw_track_id = int(track["track_id"])
            timestamp_ms = float(track["timestamp_ms"])
            if not runtime.embedding_due(slot, raw_track_id, timestamp_ms):
                continue
            due_count += 1
            stable_id = runtime.stable_id_for_raw(slot, raw_track_id)
            doorway = _doorway_relevant(role, track, frame_size)
            tier = 0.0 if stable_id is None else (1.0 if doorway else 2.0)
            age_ms = runtime.embedding_age_ms(slot, raw_track_id, timestamp_ms)
            key = _embedding_key(
                cycle.session_id,
                cycle.sample_index,
                slot,
                raw_track_id,
                timestamp_ms,
            )
            candidates.append(
                ((tier, -age_ms, slot, raw_track_id), slot, track, key)
            )
    candidates.sort(key=lambda item: item[0])
    return (
        [
            (slot, track, key)
            for _priority, slot, track, key in candidates[: runtime.max_embed_batch]
        ],
        due_count,
    )


def _event_lineages(runtime: V30PassageRuntime, report: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for event in report["confirmed_events"]:
        arrival = event.get("arrival")
        if not isinstance(arrival, Mapping):
            continue
        source = event["source"]
        source_key = (str(source["slot_id"]), int(source["track_id"]))
        arrival_key = (str(arrival["slot_id"]), int(arrival["track_id"]))
        rows.append(
            {
                "event_id": event["event_id"],
                "direction": event["direction"],
                "source_track_id": int(source["track_id"]),
                "source_raw_lineage": runtime.reconciler.track_lineages.get(source_key),
                "source_timestamp_ms": float(source["timestamp_ms"]),
                "arrival_track_id": int(arrival["track_id"]),
                "arrival_raw_lineage": runtime.reconciler.track_lineages.get(arrival_key),
                "arrival_timestamp_ms": float(arrival["timestamp_ms"]),
            }
        )
    return rows


def _profile(candidate_path: Path | None) -> tuple[Mapping[str, Any], str, dict[str, Any]]:
    if candidate_path is None:
        return V30_PROFILE, V30_CANDIDATE_ID, {
            "kind": "production_v30_profile",
            "candidate_id": V30_CANDIDATE_ID,
        }
    candidate, provenance = load_research_candidate(candidate_path)
    return candidate, str(candidate["candidate_id"]), provenance


def _cache_key(session_id: str, windows: list[tuple[str, float, float]], model_path: Path) -> str:
    payload = json.dumps(
        {
            "session_id": session_id,
            "windows": windows,
            "model_sha256": _sha256(model_path),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def evaluate(
    *,
    session_id: str,
    windows: list[tuple[str, float, float]],
    candidate_path: Path | None,
    schedules: list[str],
    media_root: Path,
    model_path: Path,
    config_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    sessions = _load_sessions(media_root)
    if session_id not in sessions:
        raise KeyError(f"unknown recording session {session_id}")
    session = sessions[session_id]
    units = _make_units(session, windows)
    profile, candidate_id, provenance = _profile(candidate_path)
    runtime_config = production_v30_runtime_config(config_path)

    cache_id = _cache_key(session_id, windows, model_path)
    session_root = output_root / session_id
    cache_path = session_root / f"personvit_{cache_id}.npz"
    cache_build = None
    if not cache_path.is_file():
        cache_build = build_embedding_cache_for_units(
            media_root=media_root,
            units=units,
            model_path=model_path,
            cache_path=cache_path,
            batch_size=64,
        )
    embeddings, cache_meta = _load_embedding_cache(cache_path, model_path=model_path)

    variants: list[dict[str, Any]] = []
    for schedule in schedules:
        selector = None if schedule == "current" else _historical_baseline_selector
        for unit in units:
            runtime = V30PassageRuntime(
                zones=dict(runtime_config["zones"]),
                shadow_only=bool(runtime_config["shadow_only"]),
                run_id=f"profile-probe-{schedule}-{unit.unit_id}",
                research_profile=profile,
                research_candidate_id=candidate_id,
            )
            runtime.reconciler.capture_pair_diagnostics = True
            kwargs: dict[str, Any] = {}
            if selector is not None:
                kwargs["embedding_selector"] = selector
            report = _replay_unit_with_runtime(
                unit,
                group_sessions=[session],
                replay_plan={
                    "replay_scoring": {"maximum_allowed_clock_offset_span_ms": 250.0}
                },
                runtime=runtime,
                embedding_cache=embeddings,
                replay_implementation=f"profile_probe_{schedule}_scheduler",
                **kwargs,
            )
            report["schedule"] = schedule
            report["pair_diagnostics"] = list(runtime.reconciler.pair_diagnostics)
            report["confirmed_event_lineages"] = _event_lineages(runtime, report)
            variants.append(report)

    return {
        "schema_version": 1,
        "purpose": "spent-real-recording mechanism probe; not acceptance evidence",
        "session_id": session_id,
        "windows": [
            {"name": name, "start_seconds": start, "end_seconds": end}
            for name, start, end in windows
        ],
        "candidate": provenance,
        "schedules": schedules,
        "cache": cache_meta,
        "cache_build": cache_build,
        "variants": variants,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--window", action="append", type=_parse_window, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument(
        "--schedule",
        choices=("current", "baseline", "both"),
        default="both",
    )
    parser.add_argument("--media-root", type=Path, default=DEFAULT_MEDIA_ROOT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    schedules = ["baseline", "current"] if args.schedule == "both" else [args.schedule]
    report = evaluate(
        session_id=args.session_id,
        windows=list(args.window),
        candidate_path=args.candidate,
        schedules=schedules,
        media_root=args.media_root,
        model_path=args.model,
        config_path=args.config,
        output_root=args.output_root,
    )
    output = args.output
    if output is None:
        candidate_name = report["candidate"]["candidate_id"].replace("/", "_")
        output = (
            args.output_root
            / args.session_id
            / f"{candidate_name}_{args.schedule}_profile_probe.json"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = [
        {
            "schedule": item["schedule"],
            "unit": item["unit"]["unit_id"],
            "confirmed": len(item["confirmed_events"]),
            "all_events": len(item["all_events"]),
            "pair_diagnostics": len(item["pair_diagnostics"]),
            "lineages": item["confirmed_event_lineages"],
        }
        for item in report["variants"]
    ]
    print(json.dumps({"output": str(output), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
