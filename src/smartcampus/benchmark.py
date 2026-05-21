from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
import threading
import time
from typing import Callable
import uuid

import cv2
import numpy as np

from .config import AppConfig
from .identity import EnrollmentStore
from .jobs import JobManager


@dataclass(frozen=True, slots=True)
class StressPreset:
    id: str
    label: str
    description: str


STRESS_PRESETS: tuple[StressPreset, ...] = (
    StressPreset("low-light", "Low light", "Darken the scene and reduce contrast to mimic weaker lighting."),
    StressPreset("low-light-noise", "Low light + noise", "Darken the scene and add sensor-style noise."),
    StressPreset("desaturated", "Desaturated", "Reduce color information to stress appearance changes."),
    StressPreset("compression", "Compression", "Downscale and recompress the video to mimic weaker capture quality."),
    StressPreset("motion-blur", "Motion blur", "Apply directional blur to stress fast motion."),
    StressPreset("camera-shake", "Camera shake", "Add deterministic frame jitter and reframing."),
    StressPreset("crop-loss", "Crop loss", "Tighten the framing and resize back to simulate partial framing loss.")
)


@dataclass(slots=True)
class BenchmarkViewRecord:
    id: str
    event_id: str
    label: str
    camera_role: str
    expected_direction: str
    relative_path: str
    source_kind: str = "real"
    source_view_id: str | None = None
    stress_preset_id: str | None = None
    created_at: float = field(default_factory=time.time)


@dataclass(slots=True)
class BenchmarkEventRecord:
    id: str
    title: str
    notes: str = ""
    created_at: float = field(default_factory=time.time)
    view_ids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class BenchmarkReview:
    identity_correct: bool | None = None
    direction_correct: bool | None = None
    usable_for_prod: bool | None = None
    notes: str = ""


@dataclass(slots=True)
class BenchmarkCaseRecord:
    id: str
    event_id: str
    view_id: str
    preset_id: str
    preset_label: str
    status: str = "queued"
    job_id: str | None = None
    error: str | None = None
    result: dict | None = None
    review: BenchmarkReview = field(default_factory=BenchmarkReview)
    started_at: float | None = None
    completed_at: float | None = None


@dataclass(slots=True)
class BenchmarkSuiteRecord:
    id: str
    name: str
    event_ids: list[str]
    preset_ids: list[str]
    stress_preset_ids: list[str]
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    completed_at: float | None = None
    case_ids: list[str] = field(default_factory=list)


def stress_preset_map() -> dict[str, StressPreset]:
    return {preset.id: preset for preset in STRESS_PRESETS}


class BenchmarkManager:
    def __init__(self, root_dir: Path, job_manager: JobManager) -> None:
        self.root_dir = root_dir
        self.assets_dir = self.root_dir / "assets"
        self.registry_path = self.root_dir / "registry.json"
        self.job_manager = job_manager
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._suite_threads: dict[str, threading.Thread] = {}
        self.events: dict[str, BenchmarkEventRecord] = {}
        self.views: dict[str, BenchmarkViewRecord] = {}
        self.suites: dict[str, BenchmarkSuiteRecord] = {}
        self.cases: dict[str, BenchmarkCaseRecord] = {}
        self._load()

    def list_stress_presets(self) -> list[dict]:
        return [
            {"id": preset.id, "label": preset.label, "description": preset.description}
            for preset in STRESS_PRESETS
        ]

    def list_events(self) -> list[dict]:
        with self._lock:
            return [self._serialize_event_locked(event) for event in self._sorted_events_locked()]

    def get_event(self, event_id: str) -> dict | None:
        with self._lock:
            event = self.events.get(event_id)
            return None if event is None else self._serialize_event_locked(event)

    def create_event(self, title: str, notes: str = "") -> dict:
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Benchmark event title cannot be empty")

        event = BenchmarkEventRecord(
            id=uuid.uuid4().hex[:10],
            title=clean_title,
            notes=notes.strip()
        )
        with self._lock:
            self.events[event.id] = event
            self._save_locked()
            return self._serialize_event_locked(event)

    def add_view(
        self,
        event_id: str,
        source_path: Path,
        original_name: str,
        label: str,
        camera_role: str,
        expected_direction: str
    ) -> dict:
        clean_label = label.strip()
        clean_role = camera_role.strip()
        clean_direction = expected_direction.strip()
        if not clean_label:
            raise ValueError("Benchmark view label cannot be empty")
        if not clean_role:
            raise ValueError("Camera role cannot be empty")
        if not clean_direction:
            raise ValueError("Expected direction cannot be empty")

        with self._lock:
            event = self.events.get(event_id)
            if event is None:
                raise KeyError("Benchmark event not found")

            view_id = uuid.uuid4().hex[:10]
            safe_name = Path(original_name).name or f"{view_id}.mp4"
            target_dir = self.assets_dir / "events" / event_id / "real"
            target_dir.mkdir(parents=True, exist_ok=True)
            target_path = target_dir / f"{view_id}-{safe_name}"
            shutil.copy2(source_path, target_path)

            view = BenchmarkViewRecord(
                id=view_id,
                event_id=event_id,
                label=clean_label,
                camera_role=clean_role,
                expected_direction=clean_direction,
                relative_path=str(target_path.relative_to(self.root_dir))
            )
            self.views[view.id] = view
            event.view_ids.append(view.id)
            self._save_locked()
            return self._serialize_view_locked(view)

    def ensure_stress_variants(self, event_ids: list[str], stress_preset_ids: list[str]) -> list[dict]:
        created: list[dict] = []
        if not stress_preset_ids:
            return created

        with self._lock:
            real_views = [
                self.views[view_id]
                for event_id in event_ids
                for view_id in self.events[event_id].view_ids
                if self.views[view_id].source_kind == "real"
            ]

        for view in real_views:
            for stress_preset_id in stress_preset_ids:
                existing = self._find_variant(view.id, stress_preset_id)
                if existing is not None:
                    continue
                created.append(self._create_variant(view.id, stress_preset_id))
        return created

    def create_variants_for_view(self, view_id: str, stress_preset_ids: list[str]) -> list[dict]:
        created: list[dict] = []
        for stress_preset_id in stress_preset_ids:
            existing = self._find_variant(view_id, stress_preset_id)
            if existing is not None:
                created.append(self._serialize_view_locked(existing))
            else:
                created.append(self._create_variant(view_id, stress_preset_id))
        return created

    def list_suites(self) -> list[dict]:
        with self._lock:
            suites = sorted(self.suites.values(), key=lambda suite: suite.created_at, reverse=True)
            return [self._serialize_suite_locked(suite) for suite in suites]

    def get_suite(self, suite_id: str) -> dict | None:
        with self._lock:
            suite = self.suites.get(suite_id)
            return None if suite is None else self._serialize_suite_locked(suite)

    def create_suite(
        self,
        name: str,
        event_ids: list[str],
        preset_ids: list[str],
        stress_preset_ids: list[str],
        preset_lookup: Callable[[str], dict | None],
        config_loader: Callable[[dict], AppConfig],
        store_for_config: Callable[[AppConfig], EnrollmentStore]
    ) -> dict:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Benchmark suite name cannot be empty")
        if not event_ids:
            raise ValueError("Benchmark suite must include at least one event")
        if not preset_ids:
            raise ValueError("Benchmark suite must include at least one preset")

        with self._lock:
            missing_events = [event_id for event_id in event_ids if event_id not in self.events]
            if missing_events:
                raise KeyError(f"Unknown event ids: {', '.join(missing_events)}")

        preset_payloads: list[tuple[str, dict]] = []
        for preset_id in preset_ids:
            preset_payload = preset_lookup(preset_id)
            if preset_payload is None:
                raise KeyError(f"Unknown preset id: {preset_id}")
            preset_payloads.append((preset_id, preset_payload))

        variant_payloads = self.ensure_stress_variants(event_ids, stress_preset_ids)
        suite = BenchmarkSuiteRecord(
            id=uuid.uuid4().hex[:10],
            name=clean_name,
            event_ids=list(event_ids),
            preset_ids=list(preset_ids),
            stress_preset_ids=list(stress_preset_ids)
        )

        with self._lock:
            self.suites[suite.id] = suite
            selected_views = self._select_views_for_suite_locked(event_ids, stress_preset_ids)
            for preset_id, preset_payload in preset_payloads:
                for view in selected_views:
                    case = BenchmarkCaseRecord(
                        id=uuid.uuid4().hex[:12],
                        event_id=view.event_id,
                        view_id=view.id,
                        preset_id=preset_id,
                        preset_label=preset_payload["label"]
                    )
                    self.cases[case.id] = case
                    suite.case_ids.append(case.id)
            self._save_locked()
            serialized = self._serialize_suite_locked(suite)

        thread = threading.Thread(
            target=self._run_suite_worker,
            args=(suite.id, preset_lookup, config_loader, store_for_config),
            daemon=True
        )
        with self._lock:
            self._suite_threads[suite.id] = thread
        thread.start()

        if variant_payloads:
            serialized["generated_variants"] = variant_payloads
        return serialized

    def update_case_review(
        self,
        case_id: str,
        identity_correct: bool | None,
        direction_correct: bool | None,
        usable_for_prod: bool | None,
        notes: str
    ) -> dict:
        with self._lock:
            case = self.cases.get(case_id)
            if case is None:
                raise KeyError("Benchmark case not found")
            case.review = BenchmarkReview(
                identity_correct=identity_correct,
                direction_correct=direction_correct,
                usable_for_prod=usable_for_prod,
                notes=notes.strip()
            )
            self._save_locked()
            return self._serialize_case_locked(case)

    def _run_suite_worker(
        self,
        suite_id: str,
        preset_lookup: Callable[[str], dict | None],
        config_loader: Callable[[dict], AppConfig],
        store_for_config: Callable[[AppConfig], EnrollmentStore]
    ) -> None:
        with self._lock:
            suite = self.suites.get(suite_id)
            if suite is None:
                return
            suite.status = "running"
            suite.started_at = time.time()
            self._save_locked()
            case_ids = list(suite.case_ids)

        for case_id in case_ids:
            with self._lock:
                case = self.cases.get(case_id)
                if case is None or case.status == "completed":
                    continue
                view = self.views[case.view_id]
                case.status = "running"
                case.started_at = time.time()
                self._save_locked()

            preset_payload = preset_lookup(case.preset_id)
            if preset_payload is None:
                self._mark_case_failed(case_id, f"Unknown preset id: {case.preset_id}")
                continue

            config_payload = preset_payload["config"]
            config = config_loader(config_payload)
            enrollment_store = store_for_config(config)
            video_path = self.root_dir / view.relative_path

            try:
                record = self.job_manager.create_video_job(video_path, config, config_payload, enrollment_store)
            except Exception as exc:  # pragma: no cover - runtime-only surface
                self._mark_case_failed(case_id, str(exc))
                continue

            with self._lock:
                case = self.cases[case_id]
                case.job_id = record.job_id
                self._save_locked()

            while True:
                current_record = self.job_manager.get(record.job_id)
                if current_record is None:
                    self._mark_case_failed(case_id, "Benchmark job disappeared")
                    break
                if current_record.status in {"completed", "failed"}:
                    if current_record.status == "completed":
                        self._complete_case(case_id, current_record)
                    else:
                        self._mark_case_failed(case_id, current_record.error or "Benchmark job failed")
                    break
                time.sleep(0.35)

        with self._lock:
            suite = self.suites.get(suite_id)
            if suite is None:
                return
            case_statuses = [self.cases[case_id].status for case_id in suite.case_ids if case_id in self.cases]
            suite.status = "failed" if any(status == "failed" for status in case_statuses) else "completed"
            suite.completed_at = time.time()
            self._save_locked()

    def _complete_case(self, case_id: str, record) -> None:
        analysis = self.job_manager.get_analysis(record)
        events = self.job_manager.read_events(record)
        with self._lock:
            case = self.cases[case_id]
            case.status = "completed"
            case.completed_at = time.time()
            case.result = {
                "job_id": record.job_id,
                "job_status": record.status,
                "output_video_url": None if record.output_video_name is None else f"/api/jobs/{record.job_id}/video",
                "analysis": analysis,
                "event_count": len(events),
                "event_directions": [event.get("direction") for event in events if event.get("direction")],
                "input_video_name": record.input_source_name
            }
            self._save_locked()

    def _mark_case_failed(self, case_id: str, error: str) -> None:
        with self._lock:
            case = self.cases[case_id]
            case.status = "failed"
            case.error = error
            case.completed_at = time.time()
            self._save_locked()

    def _create_variant(self, source_view_id: str, stress_preset_id: str) -> dict:
        preset = stress_preset_map().get(stress_preset_id)
        if preset is None:
            raise KeyError(f"Unknown stress preset: {stress_preset_id}")

        with self._lock:
            source_view = self.views.get(source_view_id)
            if source_view is None:
                raise KeyError("Benchmark view not found")
            if source_view.source_kind != "real":
                raise ValueError("Synthetic variants can only be created from real views")
            event = self.events[source_view.event_id]

        view_id = uuid.uuid4().hex[:10]
        target_dir = self.assets_dir / "events" / source_view.event_id / "synthetic"
        target_dir.mkdir(parents=True, exist_ok=True)
        source_path = self.root_dir / source_view.relative_path
        source_name = Path(source_view.relative_path).stem
        target_path = target_dir / f"{view_id}-{source_name}-{stress_preset_id}.mp4"

        self._render_variant_video(source_path, target_path, stress_preset_id)

        synthetic_view = BenchmarkViewRecord(
            id=view_id,
            event_id=source_view.event_id,
            label=f"{source_view.label} [{preset.label}]",
            camera_role=source_view.camera_role,
            expected_direction=source_view.expected_direction,
            relative_path=str(target_path.relative_to(self.root_dir)),
            source_kind="synthetic",
            source_view_id=source_view.id,
            stress_preset_id=stress_preset_id
        )
        with self._lock:
            self.views[synthetic_view.id] = synthetic_view
            event.view_ids.append(synthetic_view.id)
            self._save_locked()
            return self._serialize_view_locked(synthetic_view)

    def _find_variant(self, source_view_id: str, stress_preset_id: str) -> BenchmarkViewRecord | None:
        with self._lock:
            for view in self.views.values():
                if (
                    view.source_kind == "synthetic"
                    and view.source_view_id == source_view_id
                    and view.stress_preset_id == stress_preset_id
                ):
                    return view
        return None

    def _select_views_for_suite_locked(self, event_ids: list[str], stress_preset_ids: list[str]) -> list[BenchmarkViewRecord]:
        selected: list[BenchmarkViewRecord] = []
        allowed_stress = set(stress_preset_ids)
        for event_id in event_ids:
            for view_id in self.events[event_id].view_ids:
                view = self.views[view_id]
                if view.source_kind == "real":
                    selected.append(view)
                elif view.stress_preset_id in allowed_stress:
                    selected.append(view)
        return selected

    def _serialize_event_locked(self, event: BenchmarkEventRecord) -> dict:
        return {
            "id": event.id,
            "title": event.title,
            "notes": event.notes,
            "created_at": event.created_at,
            "views": [self._serialize_view_locked(self.views[view_id]) for view_id in event.view_ids if view_id in self.views]
        }

    def _serialize_view_locked(self, view: BenchmarkViewRecord) -> dict:
        return {
            "id": view.id,
            "event_id": view.event_id,
            "label": view.label,
            "camera_role": view.camera_role,
            "expected_direction": view.expected_direction,
            "source_kind": view.source_kind,
            "source_view_id": view.source_view_id,
            "stress_preset_id": view.stress_preset_id,
            "created_at": view.created_at,
            "video_url": f"/api/benchmark/views/{view.id}/video"
        }

    def _serialize_suite_locked(self, suite: BenchmarkSuiteRecord) -> dict:
        cases = [self._serialize_case_locked(self.cases[case_id]) for case_id in suite.case_ids if case_id in self.cases]
        completed_cases = sum(1 for case in cases if case["status"] == "completed")
        failed_cases = sum(1 for case in cases if case["status"] == "failed")
        return {
            "id": suite.id,
            "name": suite.name,
            "event_ids": suite.event_ids,
            "preset_ids": suite.preset_ids,
            "stress_preset_ids": suite.stress_preset_ids,
            "status": suite.status,
            "created_at": suite.created_at,
            "started_at": suite.started_at,
            "completed_at": suite.completed_at,
            "progress": {
                "total_cases": len(cases),
                "completed_cases": completed_cases,
                "failed_cases": failed_cases
            },
            "cases": cases
        }

    def _serialize_case_locked(self, case: BenchmarkCaseRecord) -> dict:
        view = self.views[case.view_id]
        event = self.events[case.event_id]
        return {
            "id": case.id,
            "event_id": case.event_id,
            "event_title": event.title,
            "view_id": case.view_id,
            "view_label": view.label,
            "camera_role": view.camera_role,
            "expected_direction": view.expected_direction,
            "source_kind": view.source_kind,
            "stress_preset_id": view.stress_preset_id,
            "preset_id": case.preset_id,
            "preset_label": case.preset_label,
            "status": case.status,
            "job_id": case.job_id,
            "error": case.error,
            "result": case.result,
            "review": {
                "identity_correct": case.review.identity_correct,
                "direction_correct": case.review.direction_correct,
                "usable_for_prod": case.review.usable_for_prod,
                "notes": case.review.notes
            },
            "started_at": case.started_at,
            "completed_at": case.completed_at
        }

    def get_view_path(self, view_id: str) -> Path | None:
        with self._lock:
            view = self.views.get(view_id)
            if view is None:
                return None
            return self.root_dir / view.relative_path

    def _save_locked(self) -> None:
        payload = {
            "events": [
                {
                    "id": event.id,
                    "title": event.title,
                    "notes": event.notes,
                    "created_at": event.created_at,
                    "view_ids": event.view_ids
                }
                for event in self.events.values()
            ],
            "views": [
                {
                    "id": view.id,
                    "event_id": view.event_id,
                    "label": view.label,
                    "camera_role": view.camera_role,
                    "expected_direction": view.expected_direction,
                    "relative_path": view.relative_path,
                    "source_kind": view.source_kind,
                    "source_view_id": view.source_view_id,
                    "stress_preset_id": view.stress_preset_id,
                    "created_at": view.created_at
                }
                for view in self.views.values()
            ],
            "suites": [
                {
                    "id": suite.id,
                    "name": suite.name,
                    "event_ids": suite.event_ids,
                    "preset_ids": suite.preset_ids,
                    "stress_preset_ids": suite.stress_preset_ids,
                    "status": suite.status,
                    "created_at": suite.created_at,
                    "started_at": suite.started_at,
                    "completed_at": suite.completed_at,
                    "case_ids": suite.case_ids
                }
                for suite in self.suites.values()
            ],
            "cases": [
                {
                    "id": case.id,
                    "event_id": case.event_id,
                    "view_id": case.view_id,
                    "preset_id": case.preset_id,
                    "preset_label": case.preset_label,
                    "status": case.status,
                    "job_id": case.job_id,
                    "error": case.error,
                    "result": case.result,
                    "review": {
                        "identity_correct": case.review.identity_correct,
                        "direction_correct": case.review.direction_correct,
                        "usable_for_prod": case.review.usable_for_prod,
                        "notes": case.review.notes
                    },
                    "started_at": case.started_at,
                    "completed_at": case.completed_at
                }
                for case in self.cases.values()
            ]
        }
        self.registry_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load(self) -> None:
        if not self.registry_path.exists():
            return
        payload = json.loads(self.registry_path.read_text(encoding="utf-8"))
        self.events = {
            item["id"]: BenchmarkEventRecord(
                id=item["id"],
                title=item["title"],
                notes=item.get("notes", ""),
                created_at=item.get("created_at", time.time()),
                view_ids=list(item.get("view_ids", []))
            )
            for item in payload.get("events", [])
        }
        self.views = {
            item["id"]: BenchmarkViewRecord(
                id=item["id"],
                event_id=item["event_id"],
                label=item["label"],
                camera_role=item["camera_role"],
                expected_direction=item["expected_direction"],
                relative_path=item["relative_path"],
                source_kind=item.get("source_kind", "real"),
                source_view_id=item.get("source_view_id"),
                stress_preset_id=item.get("stress_preset_id"),
                created_at=item.get("created_at", time.time())
            )
            for item in payload.get("views", [])
        }
        self.suites = {
            item["id"]: BenchmarkSuiteRecord(
                id=item["id"],
                name=item["name"],
                event_ids=list(item.get("event_ids", [])),
                preset_ids=list(item.get("preset_ids", [])),
                stress_preset_ids=list(item.get("stress_preset_ids", [])),
                status=item.get("status", "queued"),
                created_at=item.get("created_at", time.time()),
                started_at=item.get("started_at"),
                completed_at=item.get("completed_at"),
                case_ids=list(item.get("case_ids", []))
            )
            for item in payload.get("suites", [])
        }
        self.cases = {
            item["id"]: BenchmarkCaseRecord(
                id=item["id"],
                event_id=item["event_id"],
                view_id=item["view_id"],
                preset_id=item["preset_id"],
                preset_label=item["preset_label"],
                status=item.get("status", "queued"),
                job_id=item.get("job_id"),
                error=item.get("error"),
                result=item.get("result"),
                review=BenchmarkReview(**item.get("review", {})),
                started_at=item.get("started_at"),
                completed_at=item.get("completed_at")
            )
            for item in payload.get("cases", [])
        }

    def _sorted_events_locked(self) -> list[BenchmarkEventRecord]:
        return sorted(self.events.values(), key=lambda event: event.created_at, reverse=True)

    def _render_variant_video(self, source_path: Path, target_path: Path, stress_preset_id: str) -> None:
        capture = cv2.VideoCapture(str(source_path))
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open source video for stress generation: {source_path.name}")

        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        writer = cv2.VideoWriter(str(target_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        frame_index = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                transformed = self._apply_stress_preset(frame, frame_index, stress_preset_id)
                writer.write(transformed)
                frame_index += 1
        finally:
            capture.release()
            writer.release()

    def _apply_stress_preset(self, frame: np.ndarray, frame_index: int, stress_preset_id: str) -> np.ndarray:
        result = frame.astype(np.float32)

        if stress_preset_id == "low-light":
            result = result * 0.52 + 8.0
        elif stress_preset_id == "low-light-noise":
            rng = np.random.default_rng(frame_index + 1337)
            result = result * 0.45 + rng.normal(0.0, 12.0, frame.shape)
        elif stress_preset_id == "desaturated":
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            result = np.stack([gray, gray, gray], axis=-1) * 0.92
        elif stress_preset_id == "compression":
            height, width = frame.shape[:2]
            reduced = cv2.resize(frame, (max(64, width // 2), max(64, height // 2)), interpolation=cv2.INTER_AREA)
            restored = cv2.resize(reduced, (width, height), interpolation=cv2.INTER_LINEAR)
            ok, encoded = cv2.imencode(".jpg", restored, [int(cv2.IMWRITE_JPEG_QUALITY), 28])
            if ok:
                decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                result = decoded.astype(np.float32)
        elif stress_preset_id == "motion-blur":
            kernel = np.zeros((9, 9), dtype=np.float32)
            kernel[4, :] = 1.0 / 9.0
            result = cv2.filter2D(result, -1, kernel)
        elif stress_preset_id == "camera-shake":
            height, width = frame.shape[:2]
            offset_x = int(np.sin(frame_index / 3.0) * 7)
            offset_y = int(np.cos(frame_index / 4.0) * 5)
            matrix = np.float32([[1, 0, offset_x], [0, 1, offset_y]])
            result = cv2.warpAffine(result, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)
        elif stress_preset_id == "crop-loss":
            height, width = frame.shape[:2]
            crop_x = int(width * 0.07)
            crop_y = int(height * 0.07)
            cropped = frame[crop_y:height - crop_y, crop_x:width - crop_x]
            result = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        else:
            raise KeyError(f"Unknown stress preset: {stress_preset_id}")

        return np.clip(result, 0, 255).astype(np.uint8)
