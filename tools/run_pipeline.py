"""Run the camera/GPU pipeline independently from every display client."""
from __future__ import annotations

import argparse
import json
import logging
import os
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.80,max_split_size_mb:128")
from pathlib import Path
import signal
import sys
import time
from typing import Any

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.camera_selection import default_camera_indices  # noqa: E402
from smartcampus.hosted_enrollment import hosted_enrollment_puller_from_env  # noqa: E402
from smartcampus.jetson_performance import JetsonPerformanceLease  # noqa: E402
from smartcampus.logging_config import configure_application_logging, preload_onnxruntime  # noqa: E402
from smartcampus.preview_ipc import (  # noqa: E402
    PreviewStreamWriter,
    default_ipc_dir,
    remove_ipc_files,
    write_status,
)
from smartcampus.runtime import SmartCampusRuntime  # noqa: E402


logger = logging.getLogger("smartcampus.pipeline_engine")
TERMINAL_STATUSES = {"completed", "failed", "stopped"}
STATUS_INTERVAL_SECONDS = 0.5
HEALTH_LOG_INTERVAL_SECONDS = 15.0
JOB_STOP_TIMEOUT_SECONDS = 8.0
PREVIEW_MAX_WIDTH = 960
PREVIEW_MAX_HEIGHT = 540


def _resize_to_fit(frame: np.ndarray, *, max_width: int, max_height: int) -> tuple[np.ndarray, float]:
    height, width = frame.shape[:2]
    scale = min(1.0, max_width / max(1, width), max_height / max(1, height))
    if scale >= 1.0:
        return np.ascontiguousarray(frame), 1.0
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA), scale


def _annotate_preview(frame: np.ndarray, tracks: list[dict[str, Any]], scale: float) -> np.ndarray:
    """Draw only the operator-useful overlay on the already-small preview."""
    if not tracks:
        return frame
    rendered = frame.copy()
    for track in tracks:
        bbox = track.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (int(round(float(value) * scale)) for value in bbox)
        known = bool(track.get("is_known")) or str(track.get("decision_status")) == "accepted"
        color = (70, 220, 120) if known else (0, 190, 255)
        cv2.rectangle(rendered, (x1, y1), (x2, y2), color, 2)
        label = str(track.get("decision_label") or track.get("label") or "Unknown")
        track_id = track.get("track_id")
        text = f"{label} #{track_id}" if track_id is not None else label
        text_y = max(18, y1 - 6)
        cv2.putText(
            rendered,
            text,
            (max(0, x1), text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )
    return rendered


def _metric_subset(metrics: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "current_processed_fps",
        "processed_fps",
        "current_processing_ms",
        "average_processing_ms",
        "current_capture_unique_fps",
        "capture_unique_fps",
        "current_ai_input_unique_fps",
        "ai_input_unique_fps",
        "source_width",
        "source_height",
        "source_backend",
        "source_fourcc",
        "detect_ms",
        "current_detect_ms",
        "average_detect_ms",
        "face_ms",
        "current_face_ms",
        "average_face_ms",
        "render_ms",
        "current_render_ms",
        "average_render_ms",
        "other_ms",
        "current_other_ms",
        "average_other_ms",
    )
    result: dict[str, Any] = {}
    for key in keys:
        value = metrics.get(key)
        if isinstance(value, (str, int, float, bool)) or value is None:
            result[key] = value
    return result


def _track_subset(tracks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = (
        "track_id",
        "bbox",
        "label",
        "is_known",
        "decision_status",
        "decision_label",
        "decision_score",
        "face_match_status",
        "face_bbox",
        "candidate_score",
        "decision_reason",
        "face_rejection_reason",
        "sample_state",
        "face_hits",
        "face_checks",
        "enrollment_session",
    )
    return [{key: track.get(key) for key in keys if key in track} for track in tracks]


def _engine_state(
    payloads: dict[str, dict[str, Any]],
    preview_frame_indices: dict[str, int],
) -> str:
    """Report running only after both pipelines have published a real frame."""
    ready = bool(payloads) and all(
        payload.get("status") == "running"
        and int((payload.get("metrics") or {}).get("processed_frames") or 0) > 0
        and int(preview_frame_indices.get(slot_id, -1)) >= 0
        for slot_id, payload in payloads.items()
    )
    return "running" if ready else "starting"


class PipelineEngine:
    def __init__(
        self,
        *,
        config_path: Path,
        ipc_dir: Path,
        camera_a: int | None,
        camera_b: int | None,
        preview_fps: float,
    ) -> None:
        self.config_path = config_path
        self.ipc_dir = ipc_dir
        self.camera_overrides = {"A": camera_a, "B": camera_b}
        self.preview_interval = 1.0 / max(1.0, min(30.0, float(preview_fps)))
        self.keep_running = True
        self.runtime: SmartCampusRuntime | None = None
        self.performance_lease = JetsonPerformanceLease()
        self.hosted_enrollment_puller = None
        self.job_ids: dict[str, str] = {}
        self.preview_writers: dict[str, PreviewStreamWriter] = {}
        self.last_preview_frame_index = {"A": -1, "B": -1}
        self.last_tracks = {"A": [], "B": []}

    def request_stop(self, signum: int, _frame: object) -> None:
        logger.info("Received signal %s; stopping the pipeline engine", signum)
        self.keep_running = False

    def _resolve_cameras(self) -> tuple[dict[str, int], dict[str, dict[str, Any]]]:
        assert self.runtime is not None
        cameras = self.runtime.runtime_cameras(max_index=8)["cameras"]
        by_index = {int(camera["index"]): camera for camera in cameras}
        selected = default_camera_indices(cameras)
        for slot_id, override in self.camera_overrides.items():
            if override is not None:
                selected[slot_id] = int(override)
        if selected.get("A") is None or selected.get("B") is None:
            discovered = ", ".join(f"{index}:{camera['name']}" for index, camera in by_index.items()) or "none"
            raise RuntimeError(f"Two cameras are required; discovered {discovered}")
        indices = {slot_id: int(selected[slot_id]) for slot_id in ("A", "B")}
        if len(set(indices.values())) != 2:
            raise RuntimeError(f"Camera A and B resolve to the same device: {indices}")
        missing = [index for index in indices.values() if index not in by_index]
        if missing:
            raise RuntimeError(f"Requested camera device(s) were not discovered: {missing}")
        return indices, {slot_id: by_index[index] for slot_id, index in indices.items()}

    def _job_payloads(self) -> dict[str, dict[str, Any]]:
        assert self.runtime is not None
        return {
            slot_id: self.runtime.get_live_job_snapshot(job_id)
            for slot_id, job_id in self.job_ids.items()
        }

    def _publish_status(
        self,
        *,
        state: str,
        cameras: dict[str, dict[str, Any]],
        payloads: dict[str, dict[str, Any]] | None = None,
        error: str | None = None,
    ) -> None:
        jobs: dict[str, Any] = {}
        for slot_id, job_id in self.job_ids.items():
            payload = None if payloads is None else payloads.get(slot_id)
            jobs[slot_id] = {
                "job_id": job_id,
                "camera": cameras.get(slot_id),
                "status": None if payload is None else payload.get("status"),
                "error": None if payload is None else payload.get("error"),
                "metrics": {} if payload is None else _metric_subset(payload.get("metrics") or {}),
                "tracks": [] if payload is None else _track_subset(payload.get("tracks") or []),
                "confirmed_inside_labels": []
                if payload is None
                else list(payload.get("confirmed_inside_labels") or []),
                "reconciled_entry_events": []
                if payload is None
                else list(payload.get("reconciled_entry_events") or [])[-20:],
                "passage_decision": None if payload is None else payload.get("passage_decision"),
                "entry_shadow_confirmation": None
                if payload is None
                else payload.get("entry_shadow_confirmation"),
                "preview_frame_index": self.last_preview_frame_index.get(slot_id, -1),
            }
        write_status(
            {
                "state": state,
                "pid": os.getpid(),
                "config_path": str(self.config_path),
                "jobs": jobs,
                "error": error,
            },
            ipc_dir=self.ipc_dir,
        )

    def _publish_previews(self, payloads: dict[str, dict[str, Any]]) -> None:
        assert self.runtime is not None
        for slot_id, job_id in self.job_ids.items():
            try:
                stage = self.runtime.get_latest_stage_frame(job_id)
            except KeyError:
                continue
            if not stage or stage.get("frame") is None:
                continue
            frame_index = int(stage.get("frame_index", -1))
            if frame_index < 0 or frame_index == self.last_preview_frame_index[slot_id]:
                continue
            self.performance_lease.notify_person_activity(True)
            frame = stage.get("frame")
            if not isinstance(frame, np.ndarray) or frame.size == 0:
                continue
            preview, scale = _resize_to_fit(
                frame,
                max_width=PREVIEW_MAX_WIDTH,
                max_height=PREVIEW_MAX_HEIGHT,
            )
            raw_tracks = payloads[slot_id].get("tracks")
            tracks = raw_tracks if raw_tracks is not None else self.last_tracks[slot_id]
            self.last_tracks[slot_id] = tracks
            preview = _annotate_preview(preview, tracks, scale)
            self.preview_writers[slot_id].publish(preview, frame_index=frame_index)
            self.last_preview_frame_index[slot_id] = frame_index

    def run(self) -> None:
        if not self.config_path.is_file():
            raise FileNotFoundError(f"SmartCampus config does not exist: {self.config_path}")
        config_payload = json.loads(self.config_path.read_text(encoding="utf-8"))
        remove_ipc_files(ipc_dir=self.ipc_dir)
        cameras: dict[str, dict[str, Any]] = {}
        self.performance_lease.acquire()
        try:
            preload_onnxruntime()
            self.runtime = SmartCampusRuntime(
                config_path=self.config_path,
                performance_activity_callback=self.performance_lease.notify_person_activity,
            )
            camera_indices, cameras = self._resolve_cameras()
            logger.info(
                "Starting engine with Camera A=%s (%s), Camera B=%s (%s)",
                camera_indices["A"],
                cameras["A"]["name"],
                camera_indices["B"],
                cameras["B"]["name"],
            )
            for slot_id in ("A", "B"):
                self.preview_writers[slot_id] = PreviewStreamWriter(
                    slot_id,
                    ipc_dir=self.ipc_dir,
                    max_width=PREVIEW_MAX_WIDTH,
                    max_height=PREVIEW_MAX_HEIGHT,
                )
            pair = self.runtime.create_camera_job_pair(
                camera_indices,
                config_payload,
                render_overlays=False,
            )
            self.job_ids = {
                slot_id: str(payload["job_id"])
                for slot_id, payload in (pair.get("jobs") or {}).items()
            }
            if set(self.job_ids) != {"A", "B"}:
                raise RuntimeError(f"Dual-camera engine returned incomplete jobs: {self.job_ids}")
            self._publish_status(state="starting", cameras=cameras)
            self.hosted_enrollment_puller = hosted_enrollment_puller_from_env(self.runtime, limit=1)
            if self.hosted_enrollment_puller is not None:
                self.hosted_enrollment_puller.start()

            last_status_at = 0.0
            last_health_log_at = 0.0
            last_state: str | None = None
            last_preview_at = 0.0
            payloads: dict[str, dict[str, Any]] = {}
            while self.keep_running:
                now = time.monotonic()
                if not payloads or now - last_preview_at >= self.preview_interval:
                    payloads = self._job_payloads()
                failed = {
                    slot_id: payload
                    for slot_id, payload in payloads.items()
                    if payload.get("status") in TERMINAL_STATUSES
                }
                if failed:
                    details = "; ".join(
                        f"Camera {slot_id}: {payload.get('status')} ({payload.get('error') or 'no error detail'})"
                        for slot_id, payload in failed.items()
                    )
                    self._publish_status(state="failed", cameras=cameras, payloads=payloads, error=details)
                    raise RuntimeError(details)
                if now - last_preview_at >= self.preview_interval:
                    self._publish_previews(payloads)
                    last_preview_at = now
                if now - last_status_at >= STATUS_INTERVAL_SECONDS:
                    if self.runtime.reload_enrollment_registry_if_changed():
                        logger.info("Reloaded enrollment registry changed by an external client")
                    state = _engine_state(payloads, self.last_preview_frame_index)
                    self._publish_status(state=state, cameras=cameras, payloads=payloads)
                    combined_fps = sum(
                        float(
                            (payload.get("metrics") or {}).get("current_processed_fps")
                            or (payload.get("metrics") or {}).get("processed_fps")
                            or 0.0
                        )
                        for payload in payloads.values()
                    )
                    if state != last_state or now - last_health_log_at >= HEALTH_LOG_INTERVAL_SECONDS:
                        logger.info("Engine %s; combined AI %.2f FPS", state, combined_fps)
                        last_health_log_at = now
                        last_state = state
                    last_status_at = now
                time.sleep(0.01)
        finally:
            self.keep_running = False
            if self.hosted_enrollment_puller is not None:
                self.hosted_enrollment_puller.stop()
            if self.runtime is not None:
                for job_id in self.job_ids.values():
                    try:
                        self.runtime.stop_job(job_id)
                    except KeyError:
                        pass
                deadline = time.monotonic() + JOB_STOP_TIMEOUT_SECONDS
                while time.monotonic() < deadline and self.job_ids:
                    if all(
                        self.runtime.get_job(job_id).get("status") in TERMINAL_STATUSES
                        for job_id in self.job_ids.values()
                    ):
                        break
                    time.sleep(0.05)
                self.runtime.shutdown()
            for writer in self.preview_writers.values():
                writer.close()
            self.preview_writers.clear()
            self.performance_lease.release()
            if cameras:
                try:
                    self._publish_status(state="stopped", cameras=cameras)
                except OSError:
                    logger.exception("Could not publish final stopped status")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the standalone SmartCampus camera/GPU engine")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT_DIR / ".codex" / "jetson_runtime_config.json",
    )
    parser.add_argument("--ipc-dir", type=Path, default=default_ipc_dir())
    parser.add_argument("--camera-a", type=int, help="Override the default inside camera index")
    parser.add_argument("--camera-b", type=int, help="Override the default outside/Arducam index")
    parser.add_argument(
        "--preview-fps",
        type=float,
        default=12.0,
        help="Maximum IPC preview publication rate; AI input remains uncapped",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_application_logging()
    engine = PipelineEngine(
        config_path=args.config.expanduser().resolve(),
        ipc_dir=args.ipc_dir.expanduser().resolve(),
        camera_a=args.camera_a,
        camera_b=args.camera_b,
        preview_fps=args.preview_fps,
    )
    signal.signal(signal.SIGINT, engine.request_stop)
    signal.signal(signal.SIGTERM, engine.request_stop)
    try:
        engine.run()
    except Exception as exc:
        logger.critical("FATAL ENGINE CRASH: %s", exc, exc_info=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
