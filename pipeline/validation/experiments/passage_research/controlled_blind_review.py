from __future__ import annotations

"""Prepare candidate-blind review materials for a controlled real capture.

This helper is intentionally pre-truth safe. It reads only the frozen
acceptance plan, the blind-safe controlled capture manifest, and the three
review inputs named by that protocol. It never needs recorder samples, track
metadata, identities, or production passage output.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Mapping

import cv2

from .archive_blind_review import (
    TRUTH_MEDIA_NAMES,
    build_inside_motion_audit_sheets,
    build_motion_screen,
    build_triage_sheets,
    verify_truth_media,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _review_files(session: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    files = session.get("files")
    if not isinstance(files, Mapping):
        raise RuntimeError("capture session is missing frozen file hashes")
    selected: dict[str, dict[str, Any]] = {}
    for name in TRUTH_MEDIA_NAMES:
        row = files.get(name)
        if not isinstance(row, Mapping):
            raise RuntimeError(f"capture session is missing review input {name}")
        if not bool(row.get("present")):
            raise RuntimeError(f"capture review input is missing: {name}")
        byte_count = row.get("bytes")
        sha256 = str(row.get("sha256") or "").strip().lower()
        if not isinstance(byte_count, int) or byte_count < 0 or len(sha256) != 64:
            raise RuntimeError(f"capture review input is not hash-bound: {name}")
        selected[name] = {
            "bytes": byte_count,
            "sha256": sha256,
        }
    return selected


def build_controlled_review_selection(
    *,
    acceptance_plan_path: Path,
    capture_manifest_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    plan = _read_json(acceptance_plan_path)
    capture = _read_json(capture_manifest_path)
    plan_sha = _sha256(acceptance_plan_path)
    if bool((plan.get("truth_protocol") or {}).get("capture_plan_binding_required")):
        capture_plan_id = str(capture.get("acceptance_plan_id") or "").strip()
        plan_id = str(plan.get("plan_id") or "").strip()
        if capture_plan_id != plan_id:
            raise RuntimeError("controlled capture is bound to a different acceptance plan")
        capture_plan_sha = str(capture.get("acceptance_plan_sha256") or "").strip().lower()
        if capture_plan_sha != plan_sha:
            raise RuntimeError("controlled capture does not match the acceptance-plan bytes")
    protocol = plan.get("truth_protocol") or {}
    if bool(protocol.get("capture_deployment_binding_required")):
        deployed = capture.get("deployed_dependencies")
        if not isinstance(deployed, Mapping):
            raise RuntimeError("controlled capture is missing deployed runtime dependency hashes")
        for dependency_name in protocol.get("capture_deployment_dependency_names") or []:
            dependency_name = str(dependency_name)
            expected = (plan.get("frozen_dependencies") or {}).get(dependency_name)
            actual = deployed.get(dependency_name)
            if not isinstance(expected, Mapping) or not isinstance(actual, Mapping):
                raise RuntimeError(
                    f"controlled capture is missing deployed dependency binding: {dependency_name}"
                )
            if str(actual.get("sha256") or "").lower() != str(expected.get("sha256") or "").lower():
                raise RuntimeError(
                    f"controlled capture deployed dependency SHA256 mismatch: {dependency_name}"
                )
    allowed = tuple(str(value) for value in capture.get("review_inputs_only") or ())
    if set(allowed) != set(TRUTH_MEDIA_NAMES):
        raise RuntimeError("capture manifest does not preserve the frozen blind-review boundary")
    if not bool(capture.get("capture_valid_for_review")):
        raise RuntimeError("controlled capture is not valid for blind review")

    sessions = list(capture.get("sessions") or [])
    if not sessions:
        raise RuntimeError("controlled capture contains no review sessions")

    capture_start = str(capture.get("capture_started_at_utc") or "").strip()
    capture_stop = str(capture.get("capture_stopped_at_utc") or "").strip()
    if not capture_start or not capture_stop:
        raise RuntimeError("controlled capture is missing its frozen time interval")

    chronological_sessions: list[dict[str, Any]] = []
    selected_media: list[dict[str, Any]] = []
    seen: set[str] = set()
    for session in sessions:
        session_id = str(session.get("session_id") or "").strip()
        started_at = str(session.get("started_at") or "").strip()
        finished_at = str(session.get("finished_at") or "").strip()
        target_fps = float(session.get("target_fps") or 0.0)
        if not session_id or session_id in seen:
            raise RuntimeError("controlled capture has missing or duplicate session ids")
        if not started_at or not finished_at or target_fps <= 0.0:
            raise RuntimeError(f"controlled capture session is incomplete: {session_id}")
        seen.add(session_id)
        chronological_sessions.append(
            {
                "session_id": session_id,
                "started_at": started_at,
                "finished_at": finished_at,
                "target_fps": target_fps,
            }
        )
        selected_media.append(
            {
                "session_id": session_id,
                "files": _review_files(session),
            }
        )

    payload = {
        "schema_version": 1,
        "purpose": "candidate-blind exhaustive review of the fresh controlled V30 acceptance capture",
        "acceptance_plan": {
            "plan_id": str(plan.get("plan_id") or ""),
            "sha256": plan_sha,
        },
        "controlled_capture": {
            "capture_id": str(capture.get("capture_id") or ""),
            "capture_manifest_sha256": _sha256(capture_manifest_path),
            "started_at": capture_start,
            "finished_at": capture_stop,
        },
        "input_contract": (
            "paired saved video plus timing index only; no model-derived metadata or production output"
        ),
        "selected_media": selected_media,
        "shards": {
            "chronological_coverage": {
                "windows": [
                    {
                        "window_id": "controlled_capture_full_review",
                        "started_at": capture_start,
                        "finished_at": capture_stop,
                        "sessions": chronological_sessions,
                    }
                ]
            },
            "high_cadence_enrichment": {"sessions": []},
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def build_truth_template(selection_path: Path, output_path: Path) -> dict[str, Any]:
    selection = _read_json(selection_path)
    plan = selection["acceptance_plan"]
    capture = selection["controlled_capture"]
    payload = {
        "schema_version": 1,
        "acceptance_plan_id": plan["plan_id"],
        "acceptance_plan_sha256": plan["sha256"],
        "capture_id": capture["capture_id"],
        "capture_manifest_sha256": capture["capture_manifest_sha256"],
        "frozen_before_candidate_replay": False,
        "candidate_blind_review": False,
        "review_passes_completed": 0,
        "exhaustive_within_scored_units": False,
        "exhaustive_capture_review": False,
        "completed_bouts": [],
        "completed_repetitions_by_bout": {},
        "crossings": [],
        "noncrossing_targets": [],
        "review_notes": (
            "Working template only. Complete two exhaustive video-only review passes, "
            "resolve disagreements, record actual completed repetitions from the footage "
            "rather than copying planned counts, then set the freeze/review fields truthfully before scoring."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def materialize_blind_media(
    selection: Mapping[str, Any],
    *,
    media_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    """Copy only protocol-approved review inputs into an isolated directory."""

    if output_root.exists() and any(output_root.iterdir()):
        raise RuntimeError(f"blind review media directory is not empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    for session in selection.get("selected_media") or []:
        session_id = str(session["session_id"])
        target = output_root / session_id
        target.mkdir()
        for name in TRUTH_MEDIA_NAMES:
            source = media_root / session_id / name
            shutil.copy2(source, target / name)

    verification = verify_truth_media(dict(selection), output_root)
    if not verification["passed"]:
        raise RuntimeError(
            f"materialized blind-review media failed verification: {verification['mismatches'][:5]}"
        )
    return verification


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acceptance-plan", type=Path, required=True)
    parser.add_argument("--capture-manifest", type=Path, required=True)
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--sample-interval-seconds", type=float, default=0.25)
    args = parser.parse_args()

    cv2.setNumThreads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selection_path = args.output_dir / "blind_review_selection.json"
    build_controlled_review_selection(
        acceptance_plan_path=args.acceptance_plan,
        capture_manifest_path=args.capture_manifest,
        output_path=selection_path,
    )
    selection = _read_json(selection_path)
    verification = verify_truth_media(selection, args.media)
    if not verification["passed"]:
        raise RuntimeError(f"blind-review media verification failed: {verification['mismatches'][:5]}")
    if args.verify_only:
        print(json.dumps(verification, indent=2))
        return

    blind_media = args.output_dir / "review_media"
    materialize_blind_media(selection, media_root=args.media, output_root=blind_media)
    motion_path = args.output_dir / "motion_screen.json"
    motion = build_motion_screen(
        selection_path,
        blind_media,
        motion_path,
        sample_interval_seconds=args.sample_interval_seconds,
    )
    triage = build_triage_sheets(motion, blind_media, args.output_dir / "triage")
    inside_audit = build_inside_motion_audit_sheets(
        motion,
        blind_media,
        args.output_dir / "inside_motion_audit",
    )
    truth_path = args.output_dir / "truth_working_template.json"
    build_truth_template(selection_path, truth_path)
    print(
        json.dumps(
            {
                "capture_id": selection["controlled_capture"]["capture_id"],
                "verified_review_files": verification["verified_file_count"],
                "isolated_review_media": str(blind_media),
                "triage_sheets": len(triage["units"]),
                "inside_motion_episodes": inside_audit["episode_count"],
                "truth_template": str(truth_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
