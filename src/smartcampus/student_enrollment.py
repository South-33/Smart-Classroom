from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, Thread
from typing import Any, Callable
from uuid import uuid4

from .config import AppConfig
from .enrollment_video import (
    TARGET_SAMPLE_COUNT,
    VideoEnrollmentResult,
    enroll_from_frame_files,
    enroll_from_video,
    video_enrollment_result_payload,
)
from .identity import EnrollmentStore


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class StudentEnrollmentSession:
    session_id: str
    label: str
    status: str
    created_at: str
    updated_at: str
    source_name: str | None = None
    device_label: str | None = None
    video_path: str | None = None
    video_bytes: int = 0
    processing_started_at: str | None = None
    processing_finished_at: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    latest_rejection_reason: str | None = None
    accepted_count: int = 0
    target_count: int = TARGET_SAMPLE_COUNT
    saved_embedding_count: int = 0
    template_embedding_count: int = 0
    quality_score: float | None = None
    coverage: list[dict[str, Any]] = field(default_factory=list)

    def payload(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "label": self.label,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "source_name": self.source_name,
            "device_label": self.device_label,
            "video_path": self.video_path,
            "video_bytes": self.video_bytes,
            "processing_started_at": self.processing_started_at,
            "processing_finished_at": self.processing_finished_at,
            "error": self.error,
            "latest_rejection_reason": self.latest_rejection_reason,
            "accepted_count": self.accepted_count,
            "target_count": self.target_count,
            "saved_embedding_count": self.saved_embedding_count,
            "template_embedding_count": self.template_embedding_count,
            "quality_score": self.quality_score,
            "coverage": self.coverage,
            "result": self.result,
        }


class StudentEnrollmentManager:
    def __init__(
        self,
        *,
        root_dir: str | Path,
        config_factory: Callable[[], AppConfig],
        store_factory: Callable[[AppConfig], EnrollmentStore],
        save_registry: Callable[[], None],
        retain_raw_video: bool = False,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.config_factory = config_factory
        self.store_factory = store_factory
        self.save_registry = save_registry
        self.retain_raw_video = retain_raw_video
        self._lock = Lock()
        self._sessions: dict[str, StudentEnrollmentSession] = {}

    def create_session(self, *, label: str, source_name: str | None = None, device_label: str | None = None) -> dict[str, Any]:
        cleaned_label = label.strip()
        if not cleaned_label:
            raise ValueError("Enrollment label cannot be empty")
        now = utc_now_iso()
        session = StudentEnrollmentSession(
            session_id=uuid4().hex[:12],
            label=cleaned_label,
            status="waiting_for_video",
            created_at=now,
            updated_at=now,
            source_name=source_name,
            device_label=device_label,
        )
        with self._lock:
            self._sessions[session.session_id] = session
        return session.payload()

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            sessions = list(self._sessions.values())
        return [session.payload() for session in sorted(sessions, key=lambda item: item.created_at, reverse=True)]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            session = self._sessions.get(session_id)
            return None if session is None else session.payload()

    def receive_video(
        self,
        *,
        session_id: str,
        video_path: str | Path,
        video_bytes: int,
        challenge_timeline: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError("Student enrollment session not found")
            if session.status in {"processing", "completed"}:
                raise ValueError("Session already has a video queued or processed")
            session.video_path = str(video_path)
            session.video_bytes = int(video_bytes)
            session.status = "processing"
            session.processing_started_at = utc_now_iso()
            session.updated_at = session.processing_started_at
            payload = session.payload()

        worker = Thread(
            target=self._process_video,
            kwargs={"session_id": session_id, "video_path": Path(video_path), "challenge_timeline": challenge_timeline},
            daemon=True,
        )
        worker.start()
        return payload

    def receive_frames(
        self,
        *,
        session_id: str,
        frame_paths: list[str | Path],
        total_bytes: int,
        challenge_timeline: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError("Student enrollment session not found")
            if session.status in {"processing", "completed"}:
                raise ValueError("Session already has frames queued or processed")
            session.video_path = str(Path(frame_paths[0]).parent) if frame_paths else None
            session.video_bytes = int(total_bytes)
            session.status = "processing"
            session.processing_started_at = utc_now_iso()
            session.updated_at = session.processing_started_at
            payload = session.payload()

        worker = Thread(
            target=self._process_frames,
            kwargs={
                "session_id": session_id,
                "frame_paths": [Path(path) for path in frame_paths],
                "challenge_timeline": challenge_timeline,
            },
            daemon=True,
        )
        worker.start()
        return payload

    def _process_video(
        self,
        *,
        session_id: str,
        video_path: Path,
        challenge_timeline: list[dict[str, Any]] | None,
    ) -> None:
        try:
            config = self.config_factory()
            store = self.store_factory(config)
            result = enroll_from_video(
                video_path=video_path,
                label=self._label_for(session_id),
                config=config,
                store=store,
                challenge_timeline=challenge_timeline,
            )
            if result.status == "completed":
                self.save_registry()
            payload = video_enrollment_result_payload(result, store)
            self._complete_session(session_id, result, payload)
        except Exception as exc:  # pragma: no cover - model/runtime surface
            self._fail_session(session_id, str(exc))
        finally:
            if not self.retain_raw_video:
                video_path.unlink(missing_ok=True)

    def _process_frames(
        self,
        *,
        session_id: str,
        frame_paths: list[Path],
        challenge_timeline: list[dict[str, Any]] | None,
    ) -> None:
        try:
            config = self.config_factory()
            store = self.store_factory(config)
            result = enroll_from_frame_files(
                frame_paths=frame_paths,
                label=self._label_for(session_id),
                config=config,
                store=store,
                challenge_timeline=challenge_timeline,
            )
            if result.status == "completed":
                self.save_registry()
            payload = video_enrollment_result_payload(result, store)
            self._complete_session(session_id, result, payload)
        except Exception as exc:  # pragma: no cover - model/runtime surface
            self._fail_session(session_id, str(exc))
        finally:
            if not self.retain_raw_video:
                for frame_path in frame_paths:
                    frame_path.unlink(missing_ok=True)

    def _label_for(self, session_id: str) -> str:
        with self._lock:
            session = self._sessions[session_id]
            return session.label

    def _complete_session(self, session_id: str, result: VideoEnrollmentResult, payload: dict[str, Any]) -> None:
        now = utc_now_iso()
        with self._lock:
            session = self._sessions[session_id]
            session.status = result.status
            session.processing_finished_at = now
            session.updated_at = now
            session.result = payload
            session.latest_rejection_reason = result.latest_rejection_reason
            session.accepted_count = result.accepted_count
            session.target_count = int(payload.get("target_count") or session.target_count)
            session.saved_embedding_count = result.saved_embedding_count
            session.template_embedding_count = result.template_embedding_count
            session.quality_score = payload.get("quality_score")
            session.coverage = result.coverage
            session.error = None if result.status == "completed" else result.latest_rejection_reason

    def _fail_session(self, session_id: str, error: str) -> None:
        now = utc_now_iso()
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return
            session.status = "failed"
            session.processing_finished_at = now
            session.updated_at = now
            session.error = error
            session.latest_rejection_reason = error
