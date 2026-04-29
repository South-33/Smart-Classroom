from __future__ import annotations

import json
from pathlib import Path
import shutil
import socket
import tempfile

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.responses import Response
import numpy as np

from .backends import backend_id_for_name
from .backends.factory import create_face_embedder
from .config import AppConfig, default_config_payload
from .enrollment_video import enroll_from_video, enrollment_frame_preflight, video_enrollment_result_payload
from .identity import EnrollmentStore
from .runtime import SmartCampusRuntime
from .student_enrollment import StudentEnrollmentManager


ROOT_DIR = Path(__file__).resolve().parents[2]
runtime = SmartCampusRuntime()
job_manager = runtime.job_manager
benchmark_manager = runtime.benchmark_manager
_student_preflight_embedder = None
_student_preflight_backend = None


def default_student_enrollment_config() -> AppConfig:
    preset_payload = runtime.preset_payload_for_id("yolo26s-bytetrack-adaface-efficient")
    config_payload = preset_payload["config"] if preset_payload is not None else default_config_payload()
    return app_config_from_payload(config_payload)


student_enrollment_manager = StudentEnrollmentManager(
    root_dir=ROOT_DIR / "data" / "student_enrollment_sessions",
    config_factory=default_student_enrollment_config,
    store_factory=lambda config: runtime.store_for_config(config),
    save_registry=lambda: runtime.enrollment_registry.save(runtime.enrollment_registry_path),
    retain_raw_video=False,
)

app = FastAPI(title="SmartCampus Doorway API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[0-1])\.\d+\.\d+):5173",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


def app_config_from_payload(payload: dict) -> AppConfig:
    return runtime.app_config_from_payload(payload)


def backend_store_for_id(embedding_backend: str) -> EnrollmentStore:
    return runtime.backend_store_for_id(embedding_backend)


def enrollment_response(store: EnrollmentStore) -> dict:
    return runtime.enrollment_response(store)


def ensure_enrollment_backend_compatible(config: AppConfig, store: EnrollmentStore | None) -> None:
    try:
        runtime.ensure_enrollment_backend_compatible(config, store)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def store_for_config(config: AppConfig) -> EnrollmentStore:
    return runtime.store_for_config(config)


def preset_payload_for_id(preset_id: str) -> dict | None:
    return runtime.preset_payload_for_id(preset_id)


async def load_upload_store(
    enrollment: UploadFile | None,
    fallback_backend: str | None = None
) -> EnrollmentStore | None:
    if enrollment is None or not enrollment.filename:
        return None

    payload = await enrollment.read()
    return runtime.load_upload_store(payload, filename=enrollment.filename, fallback_backend=fallback_backend)


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.get("/api/student-enrollment/client-config")
def student_enrollment_client_config() -> dict:
    addresses: list[str] = []
    try:
        hostname = socket.gethostname()
        for address in socket.gethostbyname_ex(hostname)[2]:
            if address and not address.startswith("127.") and address not in addresses:
                addresses.append(address)
    except OSError:
        pass
    api_bases = [f"http://{address}:8000" for address in addresses]
    return {
        "api_bases": api_bases,
        "recommended_api_base": api_bases[0] if api_bases else "http://YOUR_LAPTOP_IP:8000",
    }


@app.get("/api/enrollment")
def get_active_enrollment(embedding_backend: str) -> dict:
    return enrollment_response(backend_store_for_id(embedding_backend))


@app.post("/api/student-enrollment/video")
async def enroll_student_from_video(
    video: UploadFile = File(...),
    label: str = Form(...),
    challenge_timeline_json: str = Form(default=""),
    config_json: str = Form(default="")
) -> dict:
    try:
        if config_json:
            config_payload = json.loads(config_json)
        else:
            preset_payload = runtime.preset_payload_for_id("yolo26s-bytetrack-adaface-efficient")
            config_payload = preset_payload["config"] if preset_payload is not None else default_config_payload()
        config = app_config_from_payload(config_payload)
        store = store_for_config(config)
        challenge_timeline = json.loads(challenge_timeline_json) if challenge_timeline_json else None
        if challenge_timeline is not None and not isinstance(challenge_timeline, list):
            raise ValueError("challenge_timeline_json must decode to a list")
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    suffix = Path(video.filename or "student-enrollment.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile("wb", suffix=suffix, delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)
        tmp_file.write(await video.read())

    try:
        result = enroll_from_video(
            video_path=tmp_path,
            label=label,
            config=config,
            store=store,
            challenge_timeline=challenge_timeline,
        )
        if result.status == "completed":
            with runtime.enrollment_lock:
                runtime.enrollment_registry.save(runtime.enrollment_registry_path)
        return video_enrollment_result_payload(result, store)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - model/runtime surface
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/student-enrollment/sessions")
async def create_student_enrollment_session(
    label: str = Form(...),
    source_name: str = Form(default="Expo Go student app"),
    device_label: str = Form(default="")
) -> dict:
    try:
        session = student_enrollment_manager.create_session(
            label=label,
            source_name=source_name or None,
            device_label=device_label or None,
        )
        return {"session": session}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/student-enrollment/sessions")
def list_student_enrollment_sessions() -> dict:
    return {"sessions": student_enrollment_manager.list_sessions()}


@app.get("/api/student-enrollment/sessions/{session_id}")
def get_student_enrollment_session(session_id: str) -> dict:
    session = student_enrollment_manager.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Student enrollment session not found")
    return {"session": session}


@app.post("/api/student-enrollment/sessions/{session_id}/video")
async def upload_student_enrollment_session_video(
    session_id: str,
    video: UploadFile = File(...),
    challenge_timeline_json: str = Form(default="")
) -> dict:
    try:
        challenge_timeline = json.loads(challenge_timeline_json) if challenge_timeline_json else None
        if challenge_timeline is not None and not isinstance(challenge_timeline, list):
            raise ValueError("challenge_timeline_json must decode to a list")
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    session_dir = ROOT_DIR / "data" / "student_enrollment_sessions" / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(video.filename or "student-enrollment.mp4").suffix or ".mp4"
    video_path = session_dir / f"upload{suffix}"
    with video_path.open("wb") as out_file:
        shutil.copyfileobj(video.file, out_file)
    video_bytes = video_path.stat().st_size

    try:
        session = student_enrollment_manager.receive_video(
            session_id=session_id,
            video_path=video_path,
            video_bytes=video_bytes,
            challenge_timeline=challenge_timeline,
        )
        return {"session": session}
    except KeyError as exc:
        video_path.unlink(missing_ok=True)
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        video_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/student-enrollment/sessions/{session_id}/frames")
async def upload_student_enrollment_session_frames(
    session_id: str,
    frames: list[UploadFile] = File(...),
    challenge_timeline_json: str = Form(default="")
) -> dict:
    try:
        challenge_timeline = json.loads(challenge_timeline_json) if challenge_timeline_json else None
        if challenge_timeline is not None and not isinstance(challenge_timeline, list):
            raise ValueError("challenge_timeline_json must decode to a list")
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not frames:
        raise HTTPException(status_code=400, detail="No enrollment frames uploaded")

    session_dir = ROOT_DIR / "data" / "student_enrollment_sessions" / session_id / "frames"
    session_dir.mkdir(parents=True, exist_ok=True)
    frame_paths: list[Path] = []
    total_bytes = 0
    try:
        for index, frame in enumerate(frames):
            frame_path = session_dir / f"frame_{index:03d}.jpg"
            with frame_path.open("wb") as out_file:
                shutil.copyfileobj(frame.file, out_file)
            total_bytes += frame_path.stat().st_size
            frame_paths.append(frame_path)
        session = student_enrollment_manager.receive_frames(
            session_id=session_id,
            frame_paths=frame_paths,
            total_bytes=total_bytes,
            challenge_timeline=challenge_timeline,
        )
        return {"session": session}
    except KeyError as exc:
        for frame_path in frame_paths:
            frame_path.unlink(missing_ok=True)
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        for frame_path in frame_paths:
            frame_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/student-enrollment/preflight-frame")
async def student_enrollment_preflight_frame(
    frame: UploadFile = File(...),
    target_bucket: str = Form(default="frontal"),
    config_json: str = Form(default="")
) -> dict:
    global _student_preflight_embedder, _student_preflight_backend
    try:
        if config_json:
            config_payload = json.loads(config_json)
        else:
            preset_payload = runtime.preset_payload_for_id("yolo26s-bytetrack-adaface-efficient")
            config_payload = preset_payload["config"] if preset_payload is not None else default_config_payload()
        config = app_config_from_payload(config_payload)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    payload = np.frombuffer(await frame.read(), dtype=np.uint8)
    image = cv2.imdecode(payload, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise HTTPException(status_code=400, detail="Unable to decode preflight frame")

    backend_id = backend_id_for_name(config.model.face_backend)
    if _student_preflight_embedder is None or _student_preflight_backend != backend_id:
        _student_preflight_embedder = create_face_embedder(config)
        _student_preflight_backend = backend_id

    try:
        return enrollment_frame_preflight(
            frame=image,
            config=config,
            embedder=_student_preflight_embedder,
            target_bucket=target_bucket,
        )
    except Exception as exc:  # pragma: no cover - model/runtime surface
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/enrollment")
async def set_active_enrollment(
    enrollment: UploadFile = File(...),
    embedding_backend: str | None = Form(default=None)
) -> dict:
    payload = await enrollment.read()
    with tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False) as tmp_file:
        tmp_file.write(payload)
        tmp_file_path = Path(tmp_file.name)

    try:
        new_store = EnrollmentStore.load(tmp_file_path)
        resolved_backend = new_store.embedding_backend or embedding_backend
        if resolved_backend is None:
            raise HTTPException(status_code=400, detail="Enrollment file is missing embedding backend metadata")
        store = runtime.set_active_enrollment_store(new_store, fallback_backend=resolved_backend)
        return store
    finally:
        tmp_file_path.unlink(missing_ok=True)


@app.post("/api/enrollment/clear")
def clear_active_enrollment(embedding_backend: str = Form(...)) -> dict:
    return runtime.clear_active_enrollment(embedding_backend)


@app.post("/api/enrollment/rename")
async def rename_active_enrollment(
    old_label: str = Form(...),
    new_label: str = Form(...),
    embedding_backend: str = Form(...)
) -> dict:
    try:
        return runtime.rename_active_enrollment(old_label, new_label, embedding_backend)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/enrollment/delete")
async def delete_active_enrollment(label: str = Form(...), embedding_backend: str = Form(...)) -> dict:
    try:
        return runtime.delete_active_enrollment(label, embedding_backend)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/model-presets")
def get_model_presets() -> dict:
    return runtime.get_model_presets()


@app.get("/api/benchmark/stress-presets")
def get_benchmark_stress_presets() -> dict:
    return {"stress_presets": benchmark_manager.list_stress_presets()}


@app.get("/api/benchmark/events")
def get_benchmark_events() -> dict:
    return {"events": benchmark_manager.list_events()}


@app.post("/api/benchmark/events")
def create_benchmark_event(title: str = Form(...), notes: str = Form(default="")) -> dict:
    try:
        event = benchmark_manager.create_event(title, notes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"event": event}


@app.get("/api/benchmark/events/{event_id}")
def get_benchmark_event(event_id: str) -> dict:
    event = benchmark_manager.get_event(event_id)
    if event is None:
        raise HTTPException(status_code=404, detail="Benchmark event not found")
    return {"event": event}


@app.post("/api/benchmark/events/{event_id}/views")
async def add_benchmark_view(
    event_id: str,
    video: UploadFile = File(...),
    label: str = Form(...),
    camera_role: str = Form(...),
    expected_direction: str = Form(...)
) -> dict:
    payload = await video.read()
    with tempfile.NamedTemporaryFile("wb", suffix=Path(video.filename or "clip.mp4").suffix or ".mp4", delete=False) as tmp_file:
        tmp_file_path = Path(tmp_file.name)
        tmp_file.write(payload)

    try:
        view = benchmark_manager.add_view(
            event_id=event_id,
            source_path=tmp_file_path,
            original_name=video.filename or "clip.mp4",
            label=label,
            camera_role=camera_role,
            expected_direction=expected_direction
        )
        event = benchmark_manager.get_event(event_id)
        return {"view": view, "event": event}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        tmp_file_path.unlink(missing_ok=True)


@app.get("/api/benchmark/views/{view_id}/video")
def get_benchmark_view_video(view_id: str) -> FileResponse:
    view_path = benchmark_manager.get_view_path(view_id)
    if view_path is None or not view_path.exists():
        raise HTTPException(status_code=404, detail="Benchmark view not found")
    return FileResponse(view_path, media_type="video/mp4", filename=view_path.name)


@app.post("/api/benchmark/views/{view_id}/variants")
def create_benchmark_variants(view_id: str, stress_presets_json: str = Form(...)) -> dict:
    stress_preset_ids = json.loads(stress_presets_json)
    if not isinstance(stress_preset_ids, list):
        raise HTTPException(status_code=400, detail="stress_presets_json must decode to a list")

    try:
        variants = benchmark_manager.create_variants_for_view(view_id, stress_preset_ids)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    source_event_id = variants[0]["event_id"] if variants else None
    event = None if source_event_id is None else benchmark_manager.get_event(source_event_id)
    return {"variants": variants, "event": event}


@app.get("/api/benchmark/suites")
def get_benchmark_suites() -> dict:
    return {"suites": benchmark_manager.list_suites()}


@app.post("/api/benchmark/suites")
def create_benchmark_suite(
    name: str = Form(...),
    event_ids_json: str = Form(...),
    preset_ids_json: str = Form(...),
    stress_presets_json: str = Form(default="[]")
) -> dict:
    event_ids = json.loads(event_ids_json)
    preset_ids = json.loads(preset_ids_json)
    stress_preset_ids = json.loads(stress_presets_json)
    if not isinstance(event_ids, list) or not isinstance(preset_ids, list) or not isinstance(stress_preset_ids, list):
        raise HTTPException(status_code=400, detail="Benchmark suite inputs must decode to lists")

    try:
        suite = benchmark_manager.create_suite(
            name=name,
            event_ids=event_ids,
            preset_ids=preset_ids,
            stress_preset_ids=stress_preset_ids,
            preset_lookup=preset_payload_for_id,
            config_loader=app_config_from_payload,
            store_for_config=store_for_config
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"suite": suite}


@app.get("/api/benchmark/suites/{suite_id}")
def get_benchmark_suite(suite_id: str) -> dict:
    suite = benchmark_manager.get_suite(suite_id)
    if suite is None:
        raise HTTPException(status_code=404, detail="Benchmark suite not found")
    return {"suite": suite}


@app.post("/api/benchmark/cases/{case_id}/review")
def update_benchmark_case_review(
    case_id: str,
    identity_correct: str | None = Form(default=None),
    direction_correct: str | None = Form(default=None),
    usable_for_prod: str | None = Form(default=None),
    notes: str = Form(default="")
) -> dict:
    def parse_optional_bool(value: str | None) -> bool | None:
        if value is None or value == "":
            return None
        lowered = value.lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
        raise ValueError("Review flags must be true, false, or empty")

    try:
        case = benchmark_manager.update_case_review(
            case_id=case_id,
            identity_correct=parse_optional_bool(identity_correct),
            direction_correct=parse_optional_bool(direction_correct),
            usable_for_prod=parse_optional_bool(usable_for_prod),
            notes=notes
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"case": case}


@app.post("/api/run")
async def run_pipeline(
    video: UploadFile = File(...),
    config_json: str = Form(...),
    enrollment: UploadFile | None = File(default=None)
) -> dict:
    config_payload = json.loads(config_json)
    config = app_config_from_payload(config_payload)
    active_store = store_for_config(config)
    upload_store = await load_upload_store(enrollment)
    ensure_enrollment_backend_compatible(config, upload_store or active_store)

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        video_path = tmp_dir / video.filename
        video_path.write_bytes(await video.read())

        record = job_manager.create_video_job(
            video_path=video_path,
            config=config,
            config_payload=config_payload,
            enrollment_store=upload_store or active_store
        )

    return {"job_id": record.job_id, "status": record.status}


@app.post("/api/run-live")
async def run_live_pipeline(
    camera_index: int = Form(...),
    config_json: str = Form(...),
    enrollment: UploadFile | None = File(default=None)
) -> dict:
    config_payload = json.loads(config_json)
    config = app_config_from_payload(config_payload)
    active_store = store_for_config(config)
    upload_store = await load_upload_store(enrollment)
    ensure_enrollment_backend_compatible(config, upload_store or active_store)

    record = job_manager.create_camera_job(
        camera_index=camera_index,
        config=config,
        config_payload=config_payload,
        enrollment_store=upload_store or active_store
    )

    return {"job_id": record.job_id, "status": record.status}


@app.post("/api/run-live-preview")
async def run_live_preview_pipeline(
    config_json: str = Form(...),
    source_name: str = Form(default="browser preview"),
    enrollment: UploadFile | None = File(default=None)
) -> dict:
    config_payload = json.loads(config_json)
    config = app_config_from_payload(config_payload)
    active_store = store_for_config(config)
    upload_store = await load_upload_store(enrollment)
    ensure_enrollment_backend_compatible(config, upload_store or active_store)

    record = job_manager.create_preview_stream_job(
        source_name=source_name,
        config=config,
        config_payload=config_payload,
        enrollment_store=upload_store or active_store
    )

    return {"job_id": record.job_id, "status": record.status}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    try:
        return runtime.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}/tracks")
def get_job_tracks(job_id: str) -> dict:
    try:
        return runtime.get_job_tracks(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/preview-frame")
async def upload_job_preview_frame(
    job_id: str,
    frame: UploadFile = File(...),
    timestamp_ms: float = Form(...)
) -> dict:
    payload = np.frombuffer(await frame.read(), dtype=np.uint8)
    image = cv2.imdecode(payload, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise HTTPException(status_code=400, detail="Unable to decode preview frame")
    try:
        return runtime.push_preview_frame(job_id, image, float(timestamp_ms))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}/tracks/{track_id}/enrollment")
def get_track_enrollment_session(job_id: str, track_id: int) -> dict:
    record = job_manager.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")

    session = job_manager.get_enrollment_session(record, track_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Enrollment session not found")
    return {"session": session}


@app.post("/api/jobs/{job_id}/tracks/{track_id}/enrollment/start")
async def start_track_enrollment_session(job_id: str, track_id: int, label: str = Form(...)) -> dict:
    record = job_manager.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")

    snapshot = job_manager.get_track_snapshot(record, track_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="Track not found")
    configured_backend = backend_id_for_name(record.config.get("model", {}).get("face_backend", "insightface"))
    embedding_backend = snapshot.embedding_backend or configured_backend

    try:
        session = job_manager.start_enrollment_session(
            record,
            track_id=track_id,
            label=label,
            embedding_backend=embedding_backend
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"ok": True, "session": session}


@app.post("/api/jobs/{job_id}/tracks/{track_id}/enrollment/cancel")
def cancel_track_enrollment_session(job_id: str, track_id: int) -> dict:
    record = job_manager.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")

    try:
        session = job_manager.cancel_enrollment_session(record, track_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return {"ok": True, "session": session}


@app.post("/api/jobs/{job_id}/tracks/{track_id}/enrollment/commit")
def commit_track_enrollment_session(job_id: str, track_id: int) -> dict:
    try:
        return runtime.commit_track_enrollment_session(job_id, track_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/tracks/{track_id}/register")
async def register_track_identity(job_id: str, track_id: int, label: str = Form(...)) -> dict:
    try:
        return runtime.register_track_identity(job_id, track_id, label)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/runtime")
def runtime_info() -> dict:
    return runtime.runtime_info()


@app.get("/api/runtime/cameras")
def runtime_cameras(max_index: int = 8) -> dict:
    return runtime.runtime_cameras(max_index=max_index)


@app.post("/api/jobs/{job_id}/stop")
def stop_job(job_id: str) -> dict:
    record = job_manager.stop(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job_id": record.job_id, "status": "stopping"}


@app.get("/api/jobs/{job_id}/video")
def get_job_video(job_id: str) -> FileResponse:
    record = job_manager.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if record.output_video_name is None:
        raise HTTPException(status_code=404, detail="Output video not ready")

    video_path = record.job_dir / "output" / record.output_video_name
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Output video missing")
    return FileResponse(video_path, media_type="video/mp4", filename=record.output_video_name)


@app.get("/api/jobs/{job_id}/frame")
def get_job_frame(job_id: str) -> Response:
    record = job_manager.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")
    payload = job_manager.get_latest_frame(record)
    if payload is None:
        raise HTTPException(status_code=404, detail="Frame not ready")

    return Response(
        content=payload,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0"
        }
    )


@app.get("/api/jobs/{job_id}/frames")
def get_job_frames(job_id: str, start: int = 0, limit: int = 1000) -> dict:
    if start < 0:
        raise HTTPException(status_code=400, detail="start must be >= 0")
    if limit < 1:
        raise HTTPException(status_code=400, detail="limit must be >= 1")
    try:
        return runtime.get_frame_history(job_id, start=start, limit=limit)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}/frames/{frame_index}/image")
def get_job_frame_image(job_id: str, frame_index: int) -> Response:
    record = job_manager.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if frame_index < 0:
        raise HTTPException(status_code=400, detail="frame_index must be >= 0")
    if record.output_video_name is None:
        raise HTTPException(status_code=404, detail="Output video not ready")

    video_path = record.job_dir / "output" / record.output_video_name
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Output video missing")

    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise HTTPException(status_code=500, detail="Unable to open output video")
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok or frame is None or frame.size == 0:
            raise HTTPException(status_code=404, detail="Frame not found in output video")
        encoded_ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not encoded_ok:
            raise HTTPException(status_code=500, detail="Unable to encode output frame")
        return Response(
            content=encoded.tobytes(),
            media_type="image/jpeg",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0"
            }
        )
    finally:
        capture.release()
