from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import time
from typing import Any
import uuid
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from ..config import load_config
from .research_enrollment import RESEARCH_REPORT_VERSION, analyze_research_frame_files


_MAX_FRAME_BYTES = 16 * 1024 * 1024
_MAX_PARALLEL_DOWNLOADS = 3


class ResearchSessionAlreadyClaimed(RuntimeError):
    pass


class ResearchTransportError(RuntimeError):
    """A network/storage failure that should return the session to uploaded."""


def _worker_args(token: str | None) -> dict[str, str]:
    if not token:
        raise RuntimeError("MODEL_WORKER_TOKEN is required for Convex research-worker calls")
    return {"workerToken": token}


def _active_config(runtime: Any):
    config = getattr(runtime, "config", None)
    if config is not None:
        return config
    config_path = getattr(runtime, "config_path", None)
    if config_path is None or not Path(config_path).exists():
        raise RuntimeError("Research enrollment requires the active production configuration")
    return load_config(config_path)


def _download_frame(url: str, target: Path) -> dict[str, int | str]:
    digest = hashlib.sha256()
    written = 0
    try:
        with urlopen(url, timeout=30) as response:
            content_length = response.headers.get("Content-Length")
            if content_length is not None and int(content_length) > _MAX_FRAME_BYTES:
                raise ValueError("Research frame exceeds the 16 MiB download limit")
            with target.open("wb") as output:
                while chunk := response.read(256 * 1024):
                    written += len(chunk)
                    if written > _MAX_FRAME_BYTES:
                        raise ValueError("Research frame exceeds the 16 MiB download limit")
                    digest.update(chunk)
                    output.write(chunk)
    except (HTTPError, URLError, TimeoutError) as exc:
        raise ResearchTransportError(f"Unable to download research frame: {exc}") from exc
    return {"sha256": digest.hexdigest(), "size_bytes": written}


def _download_verified(
    *,
    frame: dict[str, Any],
    download: dict[str, Any],
    expected: dict[str, Any],
    target: Path,
) -> Path:
    digest = _download_frame(str(download["url"]), target)
    if expected.get("status") != "verified":
        raise RuntimeError("Research source verification changed during download")
    if digest["sha256"] != expected.get("sha256") or digest["size_bytes"] != expected.get("sizeBytes"):
        raise RuntimeError("Research source bytes changed after verification")
    return target


def process_research_session(
    client: Any,
    runtime: Any,
    session_id: str,
    token: str | None,
    *,
    shared_embedder: Any,
    claim_id: str | None = None,
) -> dict[str, Any]:
    if shared_embedder is None:
        raise RuntimeError("Research enrollment requires the persistent live face embedder")
    claim_id = claim_id or uuid.uuid4().hex
    started = time.perf_counter()
    session = client.query(
        "researchEnrollment:getSessionForWorker",
        {"sessionId": session_id, **_worker_args(token)},
    )
    if session is None:
        raise RuntimeError(f"Research session {session_id} was not found")
    frames = [frame for frame in session.get("frames", []) if frame.get("uploaded")]
    if not frames:
        raise RuntimeError("Uploaded research session has no uploaded frame records")

    claim = client.mutation(
        "researchEnrollment:claimUploadedSessionForWorker",
        {"sessionId": session_id, "claimId": claim_id, **_worker_args(token)},
    )
    if not claim or not claim.get("claimed"):
        status = "unknown" if not claim else str(claim.get("status") or "unknown")
        raise ResearchSessionAlreadyClaimed(f"Research session {session_id} is already {status}")

    verification = client.action(
        "researchR2:verifySourceMediaForWorker",
        {"sessionId": session_id, **_worker_args(token)},
    )
    if verification.get("sourceMediaState") != "verified":
        raise RuntimeError(
            "Research source media failed integrity verification: "
            f"state={verification.get('sourceMediaState')}, "
            f"missing={verification.get('missingCount', 0)}, "
            f"corrupt={verification.get('corruptCount', 0)}"
        )
    verification_by_key = {
        str(result["objectKey"]): result
        for result in verification.get("results", [])
    }
    downloads = client.action(
        "researchR2:createFrameDownloadUrls",
        {
            "sessionId": session_id,
            "objectKeys": [frame["objectKey"] for frame in frames],
            **_worker_args(token),
        },
    )
    downloads_by_key = {
        str(download["objectKey"]): download
        for download in downloads.get("downloads", [])
    }

    with tempfile.TemporaryDirectory(prefix=f"smartcampus-research-{session_id}-") as temp_dir:
        temp_path = Path(temp_dir)
        plans = []
        for index, frame in enumerate(frames):
            object_key = str(frame["objectKey"])
            download = downloads_by_key.get(object_key)
            expected = verification_by_key.get(object_key)
            if download is None or expected is None:
                raise RuntimeError("Research source download plan is incomplete")
            plans.append({
                "frame": frame,
                "download": download,
                "expected": expected,
                "target": temp_path / f"frame_{index:03d}.jpg",
            })
        with ThreadPoolExecutor(
            max_workers=min(_MAX_PARALLEL_DOWNLOADS, len(plans)),
            thread_name_prefix="ResearchEnrollmentDownload",
        ) as executor:
            frame_paths = [future.result() for future in [
                executor.submit(_download_verified, **plan)
                for plan in plans
            ]]
        report = analyze_research_frame_files(
            frame_paths=frame_paths,
            frame_records=frames,
            participant_label=str(session["participantLabel"]),
            session_id=session_id,
            source_manifest_hash=verification.get("sourceMediaManifestHash"),
            config=_active_config(runtime),
            shared_embedder=shared_embedder,
        )

    renewed = client.mutation(
        "researchEnrollment:renewProcessingClaimForWorker",
        {"sessionId": session_id, "claimId": claim_id, **_worker_args(token)},
    )
    if not renewed or not renewed.get("renewed"):
        status = "unknown" if not renewed else str(renewed.get("status") or "unknown")
        raise ResearchSessionAlreadyClaimed(
            f"Research session {session_id} lost its processing claim (status={status})"
        )

    processing_ms = float(report["processingCost"]["totalMs"])
    client.mutation(
        "researchEnrollment:saveBenchmarkForWorker",
        {
            "sessionId": session_id,
            "claimId": claim_id,
            "reportVersion": RESEARCH_REPORT_VERSION,
            "embeddingBackend": str(report["embeddingBackend"]),
            "reportJson": json.dumps(report, separators=(",", ":"), sort_keys=True),
            "frameCount": int(report["session"]["acceptedFrameCount"]),
            "strategyCount": len(report["strategies"]),
            "processingMs": processing_ms,
            **_worker_args(token),
        },
    )
    client.mutation(
        "researchEnrollment:updateProcessingStatus",
        {
            "sessionId": session_id,
            "status": "completed",
            "processingClaimId": claim_id,
            "acceptedCount": int(report["session"]["acceptedFrameCount"]),
            "qualityScore": report["quality"]["mean"],
            "reportVersion": RESEARCH_REPORT_VERSION,
            "reportStrategyCount": len(report["strategies"]),
            "embeddingBackend": str(report["embeddingBackend"]),
            **_worker_args(token),
        },
    )
    report["workerElapsedMs"] = round((time.perf_counter() - started) * 1000.0, 3)
    return report


def poll_research_sessions(
    client: Any,
    runtime: Any,
    token: str | None,
    limit: int,
    *,
    shared_embedder: Any,
) -> int:
    sessions = client.query(
        "researchEnrollment:listUploadedSessionsForWorker",
        {"limit": limit, "now": int(time.time() * 1000), **_worker_args(token)},
    )
    processed = 0
    for session in sessions:
        session_id = str(session["_id"])
        claim_id = uuid.uuid4().hex
        try:
            report = process_research_session(
                client,
                runtime,
                session_id,
                token,
                shared_embedder=shared_embedder,
                claim_id=claim_id,
            )
            print(
                f"[convex-enrollment] research {session_id} completed "
                f"frames={report['session']['acceptedFrameCount']} "
                f"strategies={len(report['strategies'])}"
            )
            processed += 1
        except ResearchSessionAlreadyClaimed as exc:
            print(f"[convex-enrollment] research {session_id} skipped: {exc}")
        except Exception as exc:
            if isinstance(exc, ResearchTransportError) or type(exc).__name__ == "HostedEnrollmentTransportError":
                try:
                    client.mutation(
                        "researchEnrollment:retrySessionForWorker",
                        {
                            "sessionId": session_id,
                            "claimId": claim_id,
                            **_worker_args(token),
                        },
                    )
                except Exception as defer_exc:
                    print(f"[convex-enrollment] research {session_id} deferral check: {defer_exc}")
                raise
            client.mutation(
                "researchEnrollment:updateProcessingStatus",
                {
                    "sessionId": session_id,
                    "status": "failed",
                    "processingClaimId": claim_id,
                    "latestRejectionReason": str(exc),
                    "error": str(exc),
                    **_worker_args(token),
                },
            )
            print(f"[convex-enrollment] research {session_id} failed: {exc}")
            processed += 1
    return processed
