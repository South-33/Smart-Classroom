"""Rebuild the active AdaFace registry from verified Convex/R2 enrollment media.

This is a one-way, fail-closed checkpoint migration.  IR101 checkpoints have
the same vector shape, but their embeddings must never share a matcher store.
The tool first proves that every active source identity has readable,
hash-verified source frames.  Only then does ``--apply`` publish a separate
WebFace12M store and switch the production config atomically while the engine
is stopped.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.face.backend_ids import (  # noqa: E402
    ADAFACE_MS1MV2_BACKEND_ID,
    ADAFACE_WEBFACE12M_BACKEND_ID,
    LEGACY_ADAFACE_MS1MV2_BACKEND_ID,
    LEGACY_ADAFACE_WEBFACE12M_BACKEND_ID,
)
from smartcampus.face.adaface_embedder import AdaFaceEmbedder  # noqa: E402
from smartcampus.config import load_config  # noqa: E402
from smartcampus.face.enrollment_video import (  # noqa: E402
    MIN_QUALITY_SCORE,
    VideoEnrollmentSample,
    _build_curated_samples,
    _is_duplicate,
    _quality_score,
)
from smartcampus.face.face_quality import FaceQualityGate  # noqa: E402
from smartcampus.face.hosted_enrollment import (  # noqa: E402
    ConvexHttpClient,
    _hosted_enrollment_env,
    _identity_payload,
    download_frame,
)
from smartcampus.face.identity import (  # noqa: E402
    EnrollmentRegistry,
    EnrollmentStore,
    build_embedding_model_manifest,
)
from smartcampus.pipeline_contract import CANONICAL_ADAFACE_MODEL_SOURCE  # noqa: E402


DEFAULT_CONFIG = ROOT_DIR / "config.json"
DEFAULT_REGISTRY = ROOT_DIR / "data" / "runtime" / "enrollment_registry.json"
DEFAULT_MODEL = ROOT_DIR / CANONICAL_ADAFACE_MODEL_SOURCE
SOURCE_BACKENDS = (
    ADAFACE_MS1MV2_BACKEND_ID,
    LEGACY_ADAFACE_MS1MV2_BACKEND_ID,
    LEGACY_ADAFACE_WEBFACE12M_BACKEND_ID,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _completed_sessions_by_label(
    client: ConvexHttpClient,
    token: str,
    labels: set[str],
) -> dict[str, list[dict[str, Any]]]:
    sessions = client.query(
        "enrollment:listCompletedSessionsForWorker",
        {"workerToken": token, "limit": 100},
    )
    selected: dict[str, list[dict[str, Any]]] = {}
    for session in sessions:
        label = str(session.get("studentId") or "").strip()
        if label not in labels:
            continue
        selected.setdefault(label, []).append(session)
    for candidates in selected.values():
        candidates.sort(key=lambda session: int(session.get("updatedAt") or 0), reverse=True)
    return selected


def _download_session_frames(
    client: ConvexHttpClient,
    token: str,
    session: dict[str, Any],
    destination: Path,
) -> list[tuple[Path, dict[str, Any]]]:
    destination.mkdir(parents=True, exist_ok=True)
    detail = client.query(
        "enrollment:getSessionForWorker",
        {"sessionId": session["_id"], "workerToken": token},
    )
    frames = [frame for frame in (detail or {}).get("frames", []) if frame.get("uploaded")]
    if not frames:
        return []
    response = client.action(
        "r2:createFrameDownloadUrls",
        {
            "sessionId": session["_id"],
            "objectKeys": [frame["objectKey"] for frame in frames],
            "workerToken": token,
        },
    )
    downloads = response.get("downloads", [])
    if len(downloads) != len(frames):
        raise RuntimeError(f"Enrollment session {session['_id']} returned an incomplete download plan")
    output: list[tuple[Path, dict[str, Any]]] = []
    for index, (frame, download) in enumerate(zip(frames, downloads, strict=True)):
        target = destination / f"{index:03d}.jpg"
        digest = download_frame(str(download["url"]), target)
        expected_sha256 = str(frame.get("sha256") or "").strip().lower()
        expected_size = frame.get("verifiedSizeBytes") or frame.get("sizeBytes")
        if not expected_sha256 or expected_size is None:
            raise RuntimeError(f"Enrollment source frame {frame['objectKey']} has no verified byte manifest")
        if digest["sha256"] != expected_sha256 or digest["size_bytes"] != int(expected_size):
            raise RuntimeError(f"Enrollment source frame {frame['objectKey']} changed during download")
        source = dict(frame)
        source["sourceSessionId"] = str(session["_id"])
        source["sourceMediaManifestHash"] = session.get("sourceMediaManifestHash")
        output.append((target, source))
    return output


def _audit_source_session(
    client: ConvexHttpClient,
    token: str,
    session: dict[str, Any],
) -> dict[str, Any]:
    """Persist and return the server-side R2 read-back audit for one session."""
    result = client.action(
        "r2:auditSourceMediaForWorker",
        {"sessionId": session["_id"], "workerToken": token},
    )
    return {
        "session_id": session["_id"],
        "source_media_state": result.get("sourceMediaState"),
        "expected_count": result.get("expectedCount", 0),
        "verified_count": result.get("verifiedCount", 0),
        "missing_count": result.get("missingCount", 0),
        "corrupt_count": result.get("corruptCount", 0),
        "source_media_manifest_hash": result.get("sourceMediaManifestHash"),
    }


def _rebuild_identity(
    *,
    label: str,
    frames: list[tuple[Path, dict[str, Any]]],
    config: Any,
    embedder: AdaFaceEmbedder,
) -> tuple[list[Any], dict[str, Any]]:
    gate = FaceQualityGate(config.face_quality)
    candidates: dict[str, list[VideoEnrollmentSample]] = {"migration": []}
    rejected: dict[str, int] = {}

    def reject(reason: str) -> None:
        rejected[reason] = rejected.get(reason, 0) + 1

    for index, (path, source) in enumerate(frames):
        image = cv2.imread(str(path))
        if image is None or image.size == 0:
            reject("unable_to_decode")
            continue
        detection, reason = embedder.detect_best(image)
        if detection is None:
            reject(reason or "no_usable_face")
            continue
        quality = gate.evaluate(
            frame=image,
            face_bbox=detection.bbox,
            face_crop=detection.crop,
            landmarks=getattr(detection, "landmarks", None),
        )
        if not quality.usable_for_face_id:
            reject("quality:" + ",".join(quality.reasons or ["rejected"]))
            continue
        observation = embedder.embed_detection(detection)
        score, face_size = _quality_score(config, observation)
        if score < MIN_QUALITY_SCORE:
            reject("quality_score_below_floor")
            continue
        pose = observation.pose
        sample = VideoEnrollmentSample(
            embedding=np.asarray(observation.embedding, dtype=np.float32),
            bucket="migration",
            quality_score=score,
            face_confidence=float(observation.confidence),
            blur_score=float(observation.blur_score),
            brightness_score=float(observation.brightness_score),
            face_size=face_size,
            frame_index=index,
            timestamp_ms=float(source.get("timestampMs") or index * 1000),
            embedding_norm=observation.embedding_norm,
            pose_bucket=None if pose is None else pose.bucket,
            pose_yaw_deg=None if pose is None else pose.yaw_deg,
            pose_pitch_deg=None if pose is None else pose.pitch_deg,
            pose_roll_deg=None if pose is None else pose.roll_deg,
            source_session_id=str(source.get("sourceSessionId") or "") or None,
            source_object_key=str(source.get("objectKey") or "") or None,
            source_sha256=str(source.get("sha256") or "") or None,
            source_media_manifest_hash=str(source.get("sourceMediaManifestHash") or "") or None,
        )
        if _is_duplicate(sample, candidates):
            reject("near_duplicate")
            continue
        candidates["migration"].append(sample)

    curated, template_count = _build_curated_samples(candidates["migration"])
    report = {
        "label": label,
        "source_frames": len(frames),
        "accepted_frames": len(candidates["migration"]),
        "saved_embeddings": len(curated),
        "template_embeddings": template_count,
        "rejections": rejected,
    }
    return curated, report


def _source_store(registry: EnrollmentRegistry):
    """Find a recoverable pre-switch store, including the old BGR namespaces."""
    candidates = [
        (backend, store)
        for backend in SOURCE_BACKENDS
        if (store := registry.stores.get(backend)) is not None and store.labels()
    ]
    if len(candidates) > 1:
        raise RuntimeError(
            "Ambiguous source stores; refusing to choose between: "
            + ", ".join(backend for backend, _store in candidates)
            + ". Keep one source namespace populated before migrating."
        )
    return candidates[0] if candidates else (None, None)


def _engine_is_running() -> bool:
    """Fail closed if the Jetson service state cannot be checked."""
    try:
        result = subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", "smartcampus-engine.service"],
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Cannot verify smartcampus-engine.service state; systemctl is unavailable") from exc
    return result.returncode == 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report", type=Path, default=ROOT_DIR / "output" / "migration" / "adaface_webface12m.json")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Omit identities without verified source frames instead of refusing the checkpoint migration.",
    )
    parser.add_argument(
        "--audit-sources",
        action="store_true",
        help="Verify Convex/R2 source media without loading a model or changing identities.",
    )
    parser.add_argument("--apply", action="store_true", help="Publish the rebuilt WebFace12M store and switch config.")
    parser.add_argument(
        "--replace-target",
        action="store_true",
        help="Clear an existing target namespace after rebuilding it; required for a deliberate migration rerun.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.audit_sources and args.apply:
        raise SystemExit("--audit-sources cannot be combined with --apply")
    if args.replace_target and not args.apply:
        raise SystemExit("--replace-target requires --apply")
    if args.apply and _engine_is_running():
        raise RuntimeError("Refusing migration while smartcampus-engine.service is active; stop the engine first")
    registry = EnrollmentRegistry.load(args.registry)
    source_backend, source = _source_store(registry)
    labels = set() if source is None else set(source.labels())
    source_enabled = (
        {}
        if source is None
        else {record.label: bool(getattr(record, "enabled", True)) for record in source.records}
    )
    if not labels:
        raise RuntimeError(
            "No active identities in any supported source store: "
            + ", ".join(SOURCE_BACKENDS)
        )
    if not args.audit_sources and not args.model.is_file():
        raise RuntimeError(f"WebFace12M checkpoint is missing: {args.model}")

    env = _hosted_enrollment_env([ROOT_DIR / ".codex" / "jetson.env", ROOT_DIR / ".env.local", ROOT_DIR / "backend" / ".env.local", ROOT_DIR / "ui" / "enrollment" / ".env.local"])
    url = env.get("CONVEX_URL") or env.get("VITE_CONVEX_URL")
    token = env.get("MODEL_WORKER_TOKEN")
    if not url or not token:
        raise RuntimeError("Convex URL and MODEL_WORKER_TOKEN are required to recover enrollment source frames")
    client = ConvexHttpClient(url)
    sessions = _completed_sessions_by_label(client, token, labels)
    missing = sorted(labels - set(sessions))
    source_audits: dict[str, list[dict[str, Any]]] = {}
    verified_sessions: dict[str, list[dict[str, Any]]] = {}
    for label, candidates in sessions.items():
        for candidate in candidates:
            try:
                audit = _audit_source_session(client, token, candidate)
            except Exception as exc:
                audit = {
                    "session_id": candidate["_id"],
                    "source_media_state": "audit_failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            source_audits.setdefault(label, []).append(audit)
            candidate["sourceMediaManifestHash"] = audit.get("source_media_manifest_hash")
            if audit.get("source_media_state") == "verified":
                verified_sessions.setdefault(label, []).append(candidate)
    missing = sorted(set(missing) | (labels - set(verified_sessions)))
    target_existing_labels: set[str] = set()
    if args.apply:
        local_target = registry.stores.get(ADAFACE_WEBFACE12M_BACKEND_ID)
        if local_target is not None:
            target_existing_labels.update(local_target.labels())
        cloud_target = client.query(
            "identitySync:listForWorker",
            {"embeddingBackend": ADAFACE_WEBFACE12M_BACKEND_ID, "workerToken": token},
        )
        target_existing_labels.update(
            str(record.get("label") or "").strip()
            for record in cloud_target
            if str(record.get("label") or "").strip()
        )
    report: dict[str, Any] = {
        "source_backend": source_backend,
        "target_backend": ADAFACE_WEBFACE12M_BACKEND_ID,
        "active_labels": sorted(labels),
        "sessions_found": {label: len(candidates) for label, candidates in sorted(sessions.items())},
        "missing_source_sessions": missing,
        "source_media_audits": source_audits,
        "omitted_identities": missing if args.allow_missing else [],
        "target_existing_labels": sorted(target_existing_labels),
        "target_replacement_requested": args.replace_target,
        "target_replaced": False,
        "identities": [],
        "applied": False,
    }
    if args.apply and target_existing_labels and not args.replace_target:
        _write_json(args.report, report)
        print(json.dumps(report, indent=2))
        raise RuntimeError(
            "Refusing migration because the target namespace already contains identities; "
            "re-run with --replace-target only after reviewing the rebuilt report."
        )
    if missing and not args.allow_missing and not args.audit_sources:
        _write_json(args.report, report)
        print(json.dumps(report, indent=2))
        print("Refusing migration: re-enroll each missing identity before switching checkpoints.", file=sys.stderr)
        return 2

    if args.audit_sources:
        with tempfile.TemporaryDirectory(prefix="smartcampus-enrollment-source-audit-") as temporary:
            root = Path(temporary)
            for label in sorted(labels - set(missing)):
                download_errors: list[str] = []
                frame_count = 0
                for candidate in sessions[label]:
                    try:
                        frames = _download_session_frames(client, token, candidate, root / label.replace("/", "_"))
                    except Exception as exc:
                        download_errors.append(f"{candidate['_id']}: {exc}")
                        continue
                    frame_count = len(frames)
                    if frame_count:
                        break
                if not frame_count:
                    missing.append(label)
                report["identities"].append({
                    "label": label,
                    "source_frames_available": frame_count,
                    "source_download_errors": download_errors,
                })
        missing = sorted(set(missing))
        report["missing_source_sessions"] = missing
        report["source_media_healthy"] = not missing
        _write_json(args.report, report)
        print(json.dumps(report, indent=2))
        return 0 if not missing else 2

    config = load_config(args.config)
    config.model = replace(config.model, adaface_model_path=str(args.model.resolve()))
    embedder = AdaFaceEmbedder(
        det_size=config.model.face_det_size,
        providers=config.model.face_providers,
        model_path=config.model.adaface_model_path,
        face_config=config.face,
    )
    try:
        if embedder.backend_id != ADAFACE_WEBFACE12M_BACKEND_ID:
            raise RuntimeError(f"Unexpected target backend {embedder.backend_id}")
        staged = EnrollmentStore([], embedding_backend=embedder.backend_id)
        with tempfile.TemporaryDirectory(prefix="smartcampus-webface-migration-") as temporary:
            root = Path(temporary)
            recovered_labels: set[str] = set()
            for label in sorted(labels - set(missing)):
                frames: list[tuple[Path, dict[str, Any]]] = []
                download_errors: list[str] = []
                for candidate in sessions[label]:
                    try:
                        frames = _download_session_frames(client, token, candidate, root / label.replace("/", "_"))
                    except Exception as exc:
                        download_errors.append(f"{candidate['_id']}: {exc}")
                        continue
                    if frames:
                        break
                if not frames:
                    report["identities"].append({
                        "label": label,
                        "usable_embeddings": 0,
                        "source_download_errors": download_errors,
                    })
                    missing.append(label)
                    continue
                curated, identity_report = _rebuild_identity(
                    label=label,
                    frames=frames,
                    config=config,
                    embedder=embedder,
                )
                identity_report["source_download_errors"] = download_errors
                report["identities"].append(identity_report)
                if len(curated) < 4:
                    _write_json(args.report, report)
                    print(json.dumps(report, indent=2))
                    print(f"Refusing migration: {label!r} produced fewer than four usable WebFace embeddings.", file=sys.stderr)
                    return 3
                staged.model_manifest = build_embedding_model_manifest(
                    backend_namespace=embedder.backend_id,
                    model_path=args.model,
                    embedding_dimension=int(np.asarray(curated[0].embedding).size),
                )
                staged.upsert_samples(label, curated, embedder.backend_id)
                staged.set_enabled(label, source_enabled.get(label, True))
                source_manifest_hash = staged.source_media_manifest_hash()
                if source_manifest_hash and staged.model_manifest is not None:
                    staged.model_manifest["sourceMediaManifestHash"] = source_manifest_hash
                recovered_labels.add(label)

            missing = sorted(set(missing))
            report["missing_source_sessions"] = missing
            report["omitted_identities"] = missing if args.allow_missing else []
            if missing and not args.allow_missing:
                _write_json(args.report, report)
                print(json.dumps(report, indent=2))
                print("Refusing migration: re-enroll each missing identity before switching checkpoints.", file=sys.stderr)
                return 2
            if not recovered_labels:
                _write_json(args.report, report)
                print(json.dumps(report, indent=2))
                print("Refusing migration: no identities had recoverable source frames.", file=sys.stderr)
                return 3

        if args.apply:
            try:
                if args.replace_target:
                    clear_result = client.mutation(
                        "identitySync:clearBackendForWorker",
                        {
                            "embeddingBackend": embedder.backend_id,
                            "labels": sorted(target_existing_labels),
                            "workerToken": token,
                        },
                    )
                    report["target_replaced"] = True
                    report["target_clear_result"] = clear_result
                for record in staged.records:
                    # A previous clear or delete creates a tombstone.  Remove it
                    # before merge; mergeForWorker deliberately refuses tombstoned
                    # labels and would otherwise make a successful rebuild invisible.
                    client.mutation(
                        "identitySync:reviveForWorker",
                        {"embeddingBackend": embedder.backend_id, "label": record.label, "workerToken": token},
                    )
                    client.mutation(
                        "identitySync:mergeForWorker",
                        {
                            "embeddingBackend": embedder.backend_id,
                            **_identity_payload(
                                record.label,
                                list(record.embeddings),
                                model_manifest=staged.model_manifest,
                                samples=record.samples,
                            ),
                            "workerToken": token,
                        },
                    )
                    if not record.enabled:
                        client.mutation(
                            "identitySync:setEnabledForWorker",
                            {
                                "embeddingBackend": embedder.backend_id,
                                "label": record.label,
                                "enabled": False,
                                "workerToken": token,
                            },
                        )
                registry.save_with_store(args.registry, staged)
                payload = json.loads(args.config.read_text(encoding="utf-8"))
                payload["model"]["adaface_model_path"] = str(args.model.resolve())
                _write_json(args.config, payload)
                report["applied"] = True
            except Exception as exc:
                report["publish_error"] = f"{type(exc).__name__}: {exc}"
                _write_json(args.report, report)
                raise
        _write_json(args.report, report)
        print(json.dumps(report, indent=2))
        return 0
    finally:
        embedder.close()


if __name__ == "__main__":
    raise SystemExit(main())
