"""Current-tracker shared-body evidence gate on already-spent real sessions.

This diagnostic binds the exact tracker traces used by the final feature-v2
spent-real control to fresh PersonViT caches built from the same archived
videos. It then replays the production V32 sparse embedding schedule through
``ContinuityOwner`` and records bounded relation vectors around reviewed truth
crossings and the feature-GRU's false decisions. Raw embeddings are never
written to the report.

The output is development evidence only. It does not qualify a successor and
must not be run on untouched prospective recordings.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[4]
PIPELINE_SRC = ROOT / "pipeline" / "src"
if str(PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(PIPELINE_SRC))

from .real_recording_v8_replay import (
    _load_embedding_cache,
    build_embedding_cache_for_trace,
)
from .spent_real_passage_suite import ReviewedSource, discover_reviewed_cases
from .spent_real_shared_body_relation_replay import (
    OCCURRENCE_TOLERANCE_SECONDS,
    _relation_summary,
    _zones_from_config,
    replay_case,
)
from .spent_trace_passage_replay import _sha256


DEFAULT_CONTROL_RECEIPT = Path(
    "output/experiments/passage_research/_current_tracker_near_jamb_featurev2_spent_v1.json"
)
DEFAULT_MODEL = Path("output/soma_personvit/personvit_vits16_ain_unified_aug_n.onnx")
DEFAULT_CACHE_DIR = Path(
    "output/experiments/passage_research/current_tracker_personvit_cache_v1"
)
DEFAULT_OUTPUT = Path(
    "output/experiments/passage_research/_current_tracker_shared_body_relation_gate_v1.json"
)

TRUTH_BY_MEDIA_ROOT = {
    "archival_batch2_v20_media": Path(
        "output/experiments/passage_research/archival_real_corpus/"
        "archival_batch2_v21_postreplay_dev_truth_v2.json"
    ),
    "archival_8f8_v20_media": Path(
        "output/experiments/passage_research/archival_real_corpus/archival_8f8_v20_truth_v1.json"
    ),
    "archival_7f_v20_media": Path(
        "output/experiments/passage_research/archival_real_corpus/archival_7f_v20_truth_v1.json"
    ),
}


def _read_json(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _control_case_paths(control_case: Mapping[str, Any]) -> tuple[Path, Path, Path]:
    session_id = str(control_case.get("session_id") or "")
    trace = Path(str((control_case.get("trace") or {}).get("path") or ""))
    manifest = Path(str((control_case.get("manifest") or {}).get("path") or ""))
    if not session_id or not trace.is_file() or not manifest.is_file():
        raise ValueError(f"invalid current-tracker control case: {session_id or '<missing>'}")
    media_root = manifest.parent.parent
    truth = TRUTH_BY_MEDIA_ROOT.get(media_root.name)
    if truth is None or not truth.is_file():
        raise ValueError(f"no frozen spent truth mapping for media root: {media_root}")
    return trace, manifest, truth


def _reviewed_case(control_case: Mapping[str, Any]):
    session_id = str(control_case["session_id"])
    trace_path, manifest_path, truth_path = _control_case_paths(control_case)
    media_root = manifest_path.parent.parent
    matches = [
        case
        for case in discover_reviewed_cases(ReviewedSource(truth_path, media_root))
        if case.session_id == session_id
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one reviewed case for {session_id}, got {len(matches)}")
    case = matches[0]
    expected_trace_sha = str((control_case.get("trace") or {}).get("sha256") or "")
    expected_manifest_sha = str((control_case.get("manifest") or {}).get("sha256") or "")
    if expected_trace_sha and _sha256(trace_path) != expected_trace_sha:
        raise RuntimeError(f"current tracker trace SHA changed for {session_id}")
    if expected_manifest_sha and _sha256(manifest_path) != expected_manifest_sha:
        raise RuntimeError(f"spent manifest SHA changed for {session_id}")
    return replace(case, trace_path=trace_path, manifest_path=manifest_path)


def _cache_receipt_path(cache_path: Path) -> Path:
    return cache_path.with_suffix(cache_path.suffix + ".json")


def _cache_matches(
    *, cache_path: Path, trace_path: Path, model_path: Path, session_id: str
) -> bool:
    receipt_path = _cache_receipt_path(cache_path)
    if not cache_path.is_file() or not receipt_path.is_file():
        return False
    try:
        receipt = _read_json(receipt_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return (
        str(receipt.get("session_id") or "") == session_id
        and str(receipt.get("trace_sha256") or "") == _sha256(trace_path)
        and str(receipt.get("model_sha256") or "") == _sha256(model_path)
    )


def _build_or_load_cache(
    *,
    case,
    model_path: Path,
    cache_dir: Path,
    batch_size: int,
    rebuild: bool,
) -> tuple[dict[str, Any], Mapping[str, Any]]:
    cache_path = cache_dir / f"{case.session_id}.npz"
    if rebuild or not _cache_matches(
        cache_path=cache_path,
        trace_path=case.trace_path,
        model_path=model_path,
        session_id=case.session_id,
    ):
        build = build_embedding_cache_for_trace(
            trace_path=case.trace_path,
            session_path=case.manifest_path.parent,
            session_id=case.session_id,
            model_path=model_path,
            cache_path=cache_path,
            batch_size=batch_size,
        )
        receipt_path = _cache_receipt_path(cache_path)
        receipt_path.write_text(
            json.dumps(build, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    else:
        build = dict(_read_json(_cache_receipt_path(cache_path)))
    embeddings, metadata = _load_embedding_cache(cache_path, model_path=model_path)
    return embeddings, {"build": build, "cache": metadata}


def _full_relation_window(
    samples: Sequence[Mapping[str, Any]],
    *,
    start_seconds: float,
    end_seconds: float,
) -> dict[str, Any]:
    selected = [
        sample
        for sample in samples
        if float(start_seconds) <= float(sample["review_seconds"]) <= float(end_seconds)
    ]
    with_relations = [dict(sample) for sample in selected if sample.get("relations")]
    return {
        "window_seconds": [float(start_seconds), float(end_seconds)],
        "summary": _relation_summary(selected),
        "samples_with_relations": with_relations,
    }


def _truth_windows(replay: Mapping[str, Any]) -> list[dict[str, Any]]:
    samples = list(replay.get("relation_samples") or ())
    rows: list[dict[str, Any]] = []
    for event in replay.get("truth_event_relation_windows") or ():
        reviewed = list(event["reviewed_interval_seconds"])
        full = _full_relation_window(
            samples,
            start_seconds=float(reviewed[0]) - OCCURRENCE_TOLERANCE_SECONDS,
            end_seconds=float(reviewed[1]) + OCCURRENCE_TOLERANCE_SECONDS,
        )
        rows.append(
            {
                "event_id": event.get("event_id"),
                "direction": event.get("direction"),
                "reviewed_interval_seconds": reviewed,
                "occurrence_tolerance_seconds": OCCURRENCE_TOLERANCE_SECONDS,
                **full,
            }
        )
    return rows


def _false_decision_windows(
    replay: Mapping[str, Any], control_case: Mapping[str, Any]
) -> list[dict[str, Any]]:
    samples = list(replay.get("relation_samples") or ())
    rows: list[dict[str, Any]] = []
    for index, event in enumerate((control_case.get("score") or {}).get("false_events") or ()):
        decision_seconds = float(event["decision_timestamp_ms"]) / 1000.0
        full = _full_relation_window(
            samples,
            start_seconds=decision_seconds - OCCURRENCE_TOLERANCE_SECONDS,
            end_seconds=decision_seconds + OCCURRENCE_TOLERANCE_SECONDS,
        )
        rows.append(
            {
                "false_event_index": index,
                "direction": event.get("direction"),
                "transfer": event.get("transfer"),
                "model_event_timestamp_ms": float(event["timestamp_ms"]),
                "decision_timestamp_ms": float(event["decision_timestamp_ms"]),
                "occurrence_tolerance_seconds": OCCURRENCE_TOLERANCE_SECONDS,
                **full,
            }
        )
    return rows


def run_gate(
    *,
    control_receipt_path: Path,
    model_path: Path,
    config_path: Path,
    cache_dir: Path,
    batch_size: int = 64,
    rebuild_cache: bool = False,
) -> dict[str, Any]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    control = _read_json(control_receipt_path)
    control_cases = list(control.get("cases") or ())
    if not control_cases:
        raise ValueError("control receipt contains no cases")
    zones = _zones_from_config(config_path)

    rows: list[dict[str, Any]] = []
    for control_case in control_cases:
        if not isinstance(control_case, Mapping):
            raise ValueError("control case must be an object")
        case = _reviewed_case(control_case)
        embeddings, cache = _build_or_load_cache(
            case=case,
            model_path=model_path,
            cache_dir=cache_dir,
            batch_size=batch_size,
            rebuild=rebuild_cache,
        )
        replay = replay_case(
            case,
            embedding_cache=embeddings,
            zones=zones,
            include_relation_samples=True,
        )
        truth = _truth_windows(replay)
        false = _false_decision_windows(replay, control_case)
        replay = dict(replay)
        replay.pop("relation_samples", None)
        rows.append(
            {
                "session_id": case.session_id,
                "truth_path": str(case.truth_path),
                "truth_sha256": _sha256(case.truth_path),
                "manifest_path": str(case.manifest_path),
                "manifest_sha256": _sha256(case.manifest_path),
                "trace_path": str(case.trace_path),
                "trace_sha256": _sha256(case.trace_path),
                "cache": cache,
                "replay": replay,
                "truth_relation_vectors": truth,
                "false_decision_relation_vectors": false,
            }
        )

    truth_windows = [window for row in rows for window in row["truth_relation_vectors"]]
    false_windows = [
        window for row in rows for window in row["false_decision_relation_vectors"]
    ]
    v32_expected = sum(int(row["replay"]["v32_score"]["expected_events"]) for row in rows)
    v32_matched = sum(int(row["replay"]["v32_score"]["matched_events"]) for row in rows)
    v32_false = sum(
        len(row["replay"]["v32_score"]["false_events"])
        for row in rows
    )
    v32_precision = v32_matched / max(1, v32_matched + v32_false)
    v32_recall = v32_matched / max(1, v32_expected)
    negative_rows = [row for row in rows if int(row["replay"]["truth_events"]) == 0]
    return {
        "schema_version": 1,
        "mode": "current_tracker_shared_body_relation_gate",
        "qualification_eligible": False,
        "control_receipt_path": str(control_receipt_path),
        "control_receipt_sha256": _sha256(control_receipt_path),
        "personvit_model_path": str(model_path),
        "personvit_model_sha256": _sha256(model_path),
        "config_path": str(config_path),
        "config_sha256": _sha256(config_path),
        "occurrence_tolerance_seconds": OCCURRENCE_TOLERANCE_SECONDS,
        "aggregate": {
            "cases": len(rows),
            "truth_windows": len(truth_windows),
            "truth_windows_with_relation_evidence": sum(
                int(window["summary"]["relation_count"]) > 0 for window in truth_windows
            ),
            "false_decision_windows": len(false_windows),
            "false_decision_windows_with_relation_evidence": sum(
                int(window["summary"]["relation_count"]) > 0 for window in false_windows
            ),
            "cases_with_complete_selected_cache": sum(
                bool(row["replay"]["cache_complete_for_selected_schedule"]) for row in rows
            ),
            "selected_embedding_cache_misses": sum(
                int(row["replay"]["missing_selected_cache_key_count"]) for row in rows
            ),
            "v32_expected_events": v32_expected,
            "v32_matched_events": v32_matched,
            "v32_false_events": v32_false,
            "v32_precision": v32_precision,
            "v32_recall": v32_recall,
            "v32_f1": 2.0 * v32_precision * v32_recall / max(
                1e-12, v32_precision + v32_recall
            ),
            "v32_negative_cases": len(negative_rows),
            "v32_negative_cases_with_zero_events": sum(
                not row["replay"]["v32_score"]["false_events"] for row in negative_rows
            ),
        },
        "cases": rows,
        "limitations": [
            "All recordings and truth labels are already-spent development evidence.",
            "The tracker traces are the exact current-tracker traces used by the frozen feature-v2 spent-real control receipt.",
            "PersonViT caches are rebuilt from those trace observation identities and the corresponding already-spent archived videos.",
            "Only the frozen V32 sparse scheduling path chooses which cached embeddings enter ContinuityOwner.",
            "Reported body relations are soft anonymous evidence. No same-person threshold is defined or tuned here.",
            "Prospective candidate-blind real evidence remains sealed and is still required before promotion.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-receipt", type=Path, default=DEFAULT_CONTROL_RECEIPT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    result = run_gate(
        control_receipt_path=args.control_receipt,
        model_path=args.model,
        config_path=args.config,
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
        rebuild_cache=args.rebuild_cache,
    )
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
