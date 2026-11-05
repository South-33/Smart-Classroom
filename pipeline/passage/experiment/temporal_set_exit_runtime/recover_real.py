"""Chunked execution recovery for the frozen V57 reviewed-real comparison.

The original one-shot helper was terminated by the execution host during the
P065 baseline pass, before candidate scoring began.  This helper changes only
execution partitioning.  Candidate bytes, manifest, scoring code, and the
pre-frozen real acceptance rule remain exact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

from pipeline.passage.experiment.temporal_set_exit_runtime import evaluate_real as original
from pipeline.passage.training.installed_benchmark import (
    _event_summary_from_counts,
    benchmark_installed_scene_crossing_suite,
)
from pipeline.passage.training.source_binding import sha256_file, source_bindings


ROOT = Path(__file__).resolve().parents[4]
ORIGINAL_PROTOCOL = original.REAL_PROTOCOL
RUNTIME_FREEZE = original.RUNTIME_FREEZE
ABORT = ROOT / "pipeline/passage/benchmark/receipts/temporal-set-exit-decoder-v2-real-execution-abort-20261106.json"
RECOVERY_FREEZE = ROOT / "pipeline/passage/benchmark/receipts/temporal-set-exit-decoder-v2-real-recovery-freeze-20261106.json"
RESULT = original.RESULT
PARTIAL_DIR = ROOT / "pipeline/passage/output/tmp/temporal-set-exit-decoder-v2-real-chunks-20261106"
CHUNK_SIZE = 30
COUNT_KEYS = (
    "tp",
    "fp",
    "fn",
    "duplicates",
    "wrong_direction",
    "truth_events",
    "emitted_events",
    "unlabelled_emitted_events",
    "ambiguous_emitted_events",
)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[str]]:
    if not ORIGINAL_PROTOCOL.is_file() or not RUNTIME_FREEZE.is_file() or not ABORT.is_file():
        raise FileNotFoundError("original real protocol/runtime freeze/abort receipt is required")
    protocol = json.loads(ORIGINAL_PROTOCOL.read_text(encoding="utf-8"))
    runtime = json.loads(RUNTIME_FREEZE.read_text(encoding="utf-8"))
    abort = json.loads(ABORT.read_text(encoding="utf-8-sig"))
    if abort.get("candidate_scoring_started") is not False:
        raise RuntimeError("recovery is only valid because candidate scoring never started")
    if protocol.get("real_acceptance") != original.REAL_ACCEPTANCE:
        raise RuntimeError("original real gate changed")
    if protocol.get("runtime_freeze", {}).get("sha256") != sha256_file(RUNTIME_FREEZE):
        raise RuntimeError("runtime freeze changed")
    if runtime.get("owner_sources") != source_bindings(scored_runtime_only=True):
        raise RuntimeError("scored runtime owners changed after runtime freeze")
    candidate = ROOT / runtime["candidate"]["path"]
    source = ROOT / runtime["source_p065"]["path"]
    manifest = ROOT / runtime["reviewed_real_manifest"]["path"]
    for path, expected in (
        (candidate, runtime["candidate"]["sha256"]),
        (source, runtime["source_p065"]["sha256"]),
        (manifest, runtime["reviewed_real_manifest"]["sha256"]),
    ):
        if sha256_file(path) != expected:
            raise RuntimeError(f"frozen real input changed: {path}")
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    session_ids = [str(row["session_id"]) for row in raw.get("sessions", [])]
    if not session_ids or len(session_ids) != len(set(session_ids)):
        raise RuntimeError("reviewed-real manifest session IDs are invalid")
    return protocol, runtime, abort, session_ids


def freeze_recovery() -> dict[str, Any]:
    if RECOVERY_FREEZE.exists() or RESULT.exists() or PARTIAL_DIR.exists():
        raise FileExistsError("recovery freeze/result/partials already exist")
    protocol, runtime, abort, session_ids = _inputs()
    ids_sha = hashlib.sha256("\n".join(session_ids).encode("utf-8")).hexdigest()
    payload = {
        "schema_version": 1,
        "kind": "passage_temporal_set_exit_decoder_v2_real_recovery_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_any_candidate_reviewed_real_scoring",
        "reason": (
            "Original helper was terminated by the execution host during P065 baseline "
            "after 40/267 sessions. Candidate scoring never started. Recovery changes only "
            "fixed-size execution chunking."
        ),
        "original_protocol": {
            "path": str(ORIGINAL_PROTOCOL.relative_to(ROOT)),
            "sha256": sha256_file(ORIGINAL_PROTOCOL),
            "real_acceptance": protocol["real_acceptance"],
        },
        "runtime_freeze": {
            "path": str(RUNTIME_FREEZE.relative_to(ROOT)),
            "sha256": sha256_file(RUNTIME_FREEZE),
        },
        "execution_abort": {
            "path": str(ABORT.relative_to(ROOT)),
            "sha256": sha256_file(ABORT),
            "candidate_scoring_started": abort["candidate_scoring_started"],
        },
        "candidate": runtime["candidate"],
        "source_p065": runtime["source_p065"],
        "reviewed_real_manifest": runtime["reviewed_real_manifest"],
        "session_count": len(session_ids),
        "session_ids_sha256": ids_sha,
        "chunk_size": CHUNK_SIZE,
        "chunk_count": int(math.ceil(len(session_ids) / CHUNK_SIZE)),
        "execution_order": "complete_all_baseline_chunks_then_all_candidate_chunks_then_finalize",
        "scoring_semantics": "benchmark_installed_scene_crossing_suite unchanged; session filter only partitions the frozen manifest",
        "reviewed_real_candidate_used_before_freeze": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
    }
    _write_json(RECOVERY_FREEZE, payload)
    return payload


def _require_recovery() -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    protocol, runtime, _abort, session_ids = _inputs()
    if not RECOVERY_FREEZE.is_file():
        raise FileNotFoundError("freeze chunked recovery before scoring")
    frozen = json.loads(RECOVERY_FREEZE.read_text(encoding="utf-8"))
    if frozen.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("recovery helper changed after freeze")
    if frozen.get("original_protocol", {}).get("sha256") != sha256_file(ORIGINAL_PROTOCOL):
        raise RuntimeError("original real protocol changed after recovery freeze")
    if frozen.get("session_count") != len(session_ids):
        raise RuntimeError("manifest session count changed after recovery freeze")
    return protocol, runtime, session_ids


def _chunk_path(side: str, index: int) -> Path:
    return PARTIAL_DIR / f"{side}-chunk-{index:02d}.json"


def score_chunk(side: str, index: int) -> dict[str, Any]:
    if side not in {"baseline", "candidate"}:
        raise ValueError("side must be baseline or candidate")
    _protocol, runtime, session_ids = _require_recovery()
    chunk_count = int(math.ceil(len(session_ids) / CHUNK_SIZE))
    if index < 0 or index >= chunk_count:
        raise ValueError(f"chunk index must be 0..{chunk_count - 1}")
    path = _chunk_path(side, index)
    if path.exists():
        raise FileExistsError(f"chunk already scored: {path}")
    if side == "candidate":
        missing_baseline = [i for i in range(chunk_count) if not _chunk_path("baseline", i).is_file()]
        if missing_baseline:
            raise RuntimeError(f"all baseline chunks must finish before candidate: {missing_baseline}")
    selected = session_ids[index * CHUNK_SIZE : (index + 1) * CHUNK_SIZE]
    model = ROOT / runtime["source_p065" if side == "baseline" else "candidate"]["path"]
    manifest = ROOT / runtime["reviewed_real_manifest"]["path"]
    report = benchmark_installed_scene_crossing_suite(
        manifest_path=manifest,
        model_path=model,
        max_sessions=4096,
        session_ids=selected,
    )
    payload = {
        "schema_version": 1,
        "kind": "passage_temporal_set_exit_decoder_v2_real_chunk",
        "date": "2026-11-06",
        "side": side,
        "chunk_index": index,
        "session_ids": selected,
        "recovery_freeze_sha256": sha256_file(RECOVERY_FREEZE),
        "report": report,
    }
    _write_json(path, payload)
    return {
        "side": side,
        "chunk_index": index,
        "sessions": len(selected),
        "overall": report["overall"],
        "path": str(path.relative_to(ROOT)),
    }


def _combine(side: str, runtime: Mapping[str, Any], session_ids: list[str]) -> dict[str, Any]:
    chunk_count = int(math.ceil(len(session_ids) / CHUNK_SIZE))
    chunks = []
    for index in range(chunk_count):
        path = _chunk_path(side, index)
        if not path.is_file():
            raise FileNotFoundError(f"missing {side} chunk {index}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("recovery_freeze_sha256") != sha256_file(RECOVERY_FREEZE):
            raise RuntimeError(f"{side} chunk {index} belongs to another recovery freeze")
        chunks.append(payload["report"])
    sessions = [row for chunk in chunks for row in chunk["sessions"]]
    if [row["session_id"] for row in sessions] != session_ids:
        raise RuntimeError(f"{side} chunk session order/coverage does not equal frozen manifest")
    totals = defaultdict(int)
    split_totals: dict[str, defaultdict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in sessions:
        if not bool(row["aggregate_metrics"]):
            continue
        for key in COUNT_KEYS:
            value = int(row["metrics"].get(key, 0))
            totals[key] += value
            split_totals[str(row["split"])][key] += value
    expected_model = runtime["source_p065" if side == "baseline" else "candidate"]
    manifest = runtime["reviewed_real_manifest"]
    return {
        "manifest": manifest,
        "model": expected_model,
        "session_count": len(sessions),
        "aggregate_session_count": sum(bool(row["aggregate_metrics"]) for row in sessions),
        "overall": _event_summary_from_counts(**{key: totals[key] for key in COUNT_KEYS}),
        "by_split": {
            split: _event_summary_from_counts(**{key: values[key] for key in COUNT_KEYS})
            for split, values in sorted(split_totals.items())
        },
        "sessions": sessions,
    }


def finalize() -> dict[str, Any]:
    protocol, runtime, session_ids = _require_recovery()
    if RESULT.exists():
        raise FileExistsError("reviewed-real result already exists")
    baseline = _combine("baseline", runtime, session_ids)
    candidate = _combine("candidate", runtime, session_ids)
    gate = original._acceptance(baseline, candidate)
    if protocol["real_acceptance"] != original.REAL_ACCEPTANCE:
        raise RuntimeError("final gate differs from original frozen real protocol")
    decision = (
        "keep_for_fresh_review_confirmation"
        if gate["pass"]
        else "reject_after_one_shot_reviewed_real"
    )
    payload = {
        "schema_version": 1,
        "kind": "passage_temporal_set_exit_decoder_v2_real_result",
        "date": "2026-11-06",
        "decision": decision,
        "real_protocol": {
            "path": str(ORIGINAL_PROTOCOL.relative_to(ROOT)),
            "sha256": sha256_file(ORIGINAL_PROTOCOL),
        },
        "recovery_freeze": {
            "path": str(RECOVERY_FREEZE.relative_to(ROOT)),
            "sha256": sha256_file(RECOVERY_FREEZE),
        },
        "runtime_freeze": protocol["runtime_freeze"],
        "candidate": runtime["candidate"],
        "source_p065": runtime["source_p065"],
        "reviewed_real_baseline": original._compact(baseline),
        "reviewed_real_candidate": original._compact(candidate),
        "changed_sessions": original._session_deltas(baseline, candidate),
        "real_acceptance": gate,
        "reviewed_real_used_once_after_freeze": True,
        "execution_recovery": {
            "original_candidate_scoring_started": False,
            "chunk_size": CHUNK_SIZE,
            "chunk_count": int(math.ceil(len(session_ids) / CHUNK_SIZE)),
            "scoring_semantics_changed": False,
        },
        "production_action": (
            "none_P065_retained_pending_fresh_review"
            if gate["pass"]
            else "none_P065_retained"
        ),
        "no_real_retuning": True,
        "helper_sha256": sha256_file(Path(__file__)),
    }
    _write_json(RESULT, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--side", choices=("baseline", "candidate"))
    parser.add_argument("--chunk", type=int)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        print(json.dumps(freeze_recovery(), indent=2, sort_keys=True))
        return
    if args.finalize:
        result = finalize()
        print(json.dumps({
            "decision": result["decision"],
            "baseline": result["reviewed_real_baseline"]["overall"],
            "candidate": result["reviewed_real_candidate"]["overall"],
            "real_acceptance": result["real_acceptance"],
        }, indent=2, sort_keys=True))
        return
    if args.side is None or args.chunk is None:
        parser.error("score mode requires --side and --chunk")
    print(json.dumps(score_chunk(args.side, args.chunk), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
