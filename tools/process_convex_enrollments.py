from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request
from urllib.request import urlopen

from smartcampus.config import default_config_payload
from smartcampus.enrollment_video import enroll_from_frame_files, video_enrollment_result_payload
from smartcampus.runtime import SmartCampusRuntime


class ConvexHttpClient:
    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/")

    def query(self, path: str, args: dict[str, Any]) -> Any:
        return self._call("query", path, args)

    def mutation(self, path: str, args: dict[str, Any]) -> Any:
        return self._call("mutation", path, args)

    def action(self, path: str, args: dict[str, Any]) -> Any:
        return self._call("action", path, args)

    def _call(self, function_type: str, path: str, args: dict[str, Any]) -> Any:
        body = json.dumps({"path": path, "args": args, "format": "json"}).encode("utf-8")
        request = Request(
            f"{self.url}/api/{function_type}",
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError) as exc:
            raise RuntimeError(f"Convex {function_type} {path} failed: {exc}") from exc
        if payload.get("status") != "success":
            raise RuntimeError(str(payload.get("errorMessage") or f"Convex {function_type} {path} failed"))
        return payload.get("value")


def _default_enrollment_config(runtime: SmartCampusRuntime):
    preset_payload = runtime.preset_payload_for_id("yolo26s-bytetrack-adaface-efficient")
    config_payload = preset_payload["config"] if preset_payload is not None else default_config_payload()
    return runtime.app_config_from_payload(config_payload)


def _worker_args(token: str | None) -> dict[str, str]:
    return {} if not token else {"workerToken": token}


def _download(url: str, target: Path) -> None:
    try:
        with urlopen(url, timeout=30) as response:
            target.write_bytes(response.read())
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(f"Unable to download enrollment frame: {exc}") from exc


def _timeline_from_frames(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    timeline: list[dict[str, Any]] = []
    sorted_frames = sorted(frames, key=lambda frame: float(frame.get("timestampMs") or 0.0))
    for index, frame in enumerate(sorted_frames):
        timestamp_ms = float(frame.get("timestampMs") or 0.0)
        next_timestamp_ms = (
            float(sorted_frames[index + 1].get("timestampMs") or timestamp_ms + 700.0)
            if index < len(sorted_frames) - 1
            else timestamp_ms + 700.0
        )
        bucket = str(frame.get("poseBucket") or "").strip()
        if not bucket:
            continue
        timeline.append(
            {
                "bucket": bucket,
                "start_ms": max(0.0, timestamp_ms - 350.0),
                "end_ms": max(timestamp_ms + 350.0, next_timestamp_ms),
            }
        )
    return timeline


def _update_status(
    client: ConvexHttpClient,
    *,
    session_id: str,
    token: str | None,
    status: str,
    accepted_count: int | None = None,
    saved_embedding_count: int | None = None,
    template_embedding_count: int | None = None,
    quality_score: float | None = None,
    latest_rejection_reason: str | None = None,
    error: str | None = None,
) -> None:
    payload: dict[str, Any] = {
        "sessionId": session_id,
        "status": status,
        **_worker_args(token),
    }
    if accepted_count is not None:
        payload["acceptedCount"] = accepted_count
    if saved_embedding_count is not None:
        payload["savedEmbeddingCount"] = saved_embedding_count
    if template_embedding_count is not None:
        payload["templateEmbeddingCount"] = template_embedding_count
    if quality_score is not None:
        payload["qualityScore"] = quality_score
    if latest_rejection_reason is not None:
        payload["latestRejectionReason"] = latest_rejection_reason
    if error is not None:
        payload["error"] = error
    client.mutation("enrollment:updateProcessingStatus", payload)


def process_session(client: ConvexHttpClient, runtime: SmartCampusRuntime, session_id: str, token: str | None) -> dict[str, Any]:
    session = client.query(
        "enrollment:getSessionForWorker",
        {"sessionId": session_id, **_worker_args(token)},
    )
    if session is None:
        raise RuntimeError(f"Convex session {session_id} was not found")
    frames = [frame for frame in session.get("frames", []) if frame.get("uploaded")]
    if not frames:
        raise RuntimeError("Uploaded session has no uploaded frame records")

    _update_status(client, session_id=session_id, token=token, status="processing")
    downloads = client.action(
        "r2:createFrameDownloadUrls",
        {
            "sessionId": session_id,
            "objectKeys": [frame["objectKey"] for frame in frames],
            **_worker_args(token),
        },
    )

    with tempfile.TemporaryDirectory(prefix=f"smartcampus-enroll-{session_id}-") as temp_dir:
        temp_path = Path(temp_dir)
        frame_paths: list[Path] = []
        for index, download in enumerate(downloads["downloads"]):
            frame_path = temp_path / f"frame_{index:03d}.jpg"
            _download(download["url"], frame_path)
            frame_paths.append(frame_path)

        config = _default_enrollment_config(runtime)
        store = runtime.store_for_config(config)
        result = enroll_from_frame_files(
            frame_paths=frame_paths,
            label=str(session["studentId"]),
            config=config,
            store=store,
            challenge_timeline=_timeline_from_frames(frames),
        )
        if result.status == "completed":
            with runtime.enrollment_lock:
                runtime.enrollment_registry.save(runtime.enrollment_registry_path)
        payload = video_enrollment_result_payload(result, store)

    _update_status(
        client,
        session_id=session_id,
        token=token,
        status=result.status,
        accepted_count=result.accepted_count,
        saved_embedding_count=result.saved_embedding_count,
        template_embedding_count=result.template_embedding_count,
        quality_score=payload.get("quality_score"),
        latest_rejection_reason=result.latest_rejection_reason,
        error=None if result.status == "completed" else result.latest_rejection_reason,
    )
    return payload


def poll_once(client: ConvexHttpClient, runtime: SmartCampusRuntime, token: str | None, limit: int) -> int:
    sessions = client.query(
        "enrollment:listUploadedSessionsForWorker",
        {"limit": limit, **_worker_args(token)},
    )
    processed = 0
    for session in sessions:
        session_id = session["_id"]
        try:
            payload = process_session(client, runtime, session_id, token)
            print(
                f"[convex-enrollment] {session_id} {payload['status']} "
                f"label={payload['registered_label']} saved={payload['saved_embedding_count']}"
            )
        except Exception as exc:
            _update_status(
                client,
                session_id=session_id,
                token=token,
                status="failed",
                latest_rejection_reason=str(exc),
                error=str(exc),
            )
            print(f"[convex-enrollment] {session_id} failed: {exc}")
        processed += 1
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description="Process hosted Convex/R2 student enrollment sessions into the local SmartCampus registry.")
    parser.add_argument("--convex-url", default=os.getenv("CONVEX_URL") or os.getenv("VITE_CONVEX_URL"), help="Convex deployment URL, e.g. https://name.convex.cloud")
    parser.add_argument("--worker-token", default=os.getenv("MODEL_WORKER_TOKEN"), help="Token matching Convex MODEL_WORKER_TOKEN")
    parser.add_argument("--poll-seconds", type=float, default=2.0, help="Polling interval for uploaded sessions")
    parser.add_argument("--limit", type=int, default=3, help="Maximum uploaded sessions to process per poll")
    parser.add_argument("--once", action="store_true", help="Process currently uploaded sessions and exit")
    args = parser.parse_args()

    if not args.convex_url:
        raise SystemExit("Set CONVEX_URL or VITE_CONVEX_URL to your Convex deployment URL.")

    client = ConvexHttpClient(args.convex_url)
    runtime = SmartCampusRuntime()
    print(f"[convex-enrollment] connected to {args.convex_url}")
    while True:
        processed = poll_once(client, runtime, args.worker_token, args.limit)
        if args.once:
            return
        if processed == 0:
            time.sleep(max(0.5, args.poll_seconds))


if __name__ == "__main__":
    main()
