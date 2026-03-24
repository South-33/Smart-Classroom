from __future__ import annotations

import json
from pathlib import Path
import threading
import tempfile

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.responses import Response
import numpy as np

from .backends import backend_id_for_name
from .benchmark import BenchmarkManager
from .config import AppConfig, load_config_payload
from .identity import EnrollmentRegistry, EnrollmentStore
from .jobs import JobManager
from .pipeline import open_video_capture
from .presets import get_model_preset, list_model_presets


ROOT_DIR = Path(__file__).resolve().parents[2]
JOBS_DIR = ROOT_DIR / "data" / "jobs"
BENCHMARKS_DIR = ROOT_DIR / "data" / "benchmarks"
RUNTIME_DIR = ROOT_DIR / "data" / "runtime"
LEGACY_ACTIVE_ENROLLMENT_PATH = RUNTIME_DIR / "active_enrollment.json"
ENROLLMENT_REGISTRY_PATH = RUNTIME_DIR / "enrollment_registry.json"
ENROLLMENT_LOCK = threading.RLock()
ENROLLMENT_REGISTRY = EnrollmentRegistry.load(ENROLLMENT_REGISTRY_PATH, legacy_path=LEGACY_ACTIVE_ENROLLMENT_PATH)
job_manager = JobManager(JOBS_DIR)
benchmark_manager = BenchmarkManager(BENCHMARKS_DIR, job_manager)
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="SmartCampus Doorway API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


def app_config_from_payload(payload: dict) -> AppConfig:
    return load_config_payload(payload)


def backend_store_for_id(embedding_backend: str) -> EnrollmentStore:
    with ENROLLMENT_LOCK:
        return ENROLLMENT_REGISTRY.get_store(embedding_backend)


def enrollment_response(store: EnrollmentStore) -> dict:
    summaries = store.summaries()
    return {
        "loaded": True,
        "identities": summaries,
        "count": len(summaries),
        "embedding_backend": store.embedding_backend
    }


def ensure_enrollment_backend_compatible(config: AppConfig, store: EnrollmentStore | None) -> None:
    if store is None:
        return
    selected_backend = backend_id_for_name(config.model.face_backend)
    if store.embedding_backend is None or store.is_compatible_with(selected_backend):
        return
    raise HTTPException(
        status_code=400,
        detail=(
            f"Enrollment embeddings use backend '{store.embedding_backend}', "
            f"but the selected preset uses '{selected_backend}'."
        )
    )


def store_for_config(config: AppConfig) -> EnrollmentStore:
    return backend_store_for_id(backend_id_for_name(config.model.face_backend))


def preset_payload_for_id(preset_id: str) -> dict | None:
    preset = get_model_preset(preset_id)
    if preset is None:
        return None
    return {
        "id": preset.id,
        "label": preset.label,
        "description": preset.description,
        "config": preset.config
    }


async def load_upload_store(
    enrollment: UploadFile | None,
    fallback_backend: str | None = None
) -> EnrollmentStore | None:
    if enrollment is None or not enrollment.filename:
        return None

    payload = await enrollment.read()
    with tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False) as tmp_file:
        tmp_file_path = Path(tmp_file.name)
        tmp_file.write(payload)

    try:
        store = EnrollmentStore.load(tmp_file_path)
    finally:
        tmp_file_path.unlink(missing_ok=True)

    if fallback_backend is not None:
        store.ensure_backend(fallback_backend)
    return store


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.get("/api/enrollment")
def get_active_enrollment(embedding_backend: str) -> dict:
    return enrollment_response(backend_store_for_id(embedding_backend))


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
        with ENROLLMENT_LOCK:
            store = ENROLLMENT_REGISTRY.replace_store(new_store, fallback_backend=resolved_backend)
            ENROLLMENT_REGISTRY.save(ENROLLMENT_REGISTRY_PATH)
        return enrollment_response(store)
    finally:
        tmp_file_path.unlink(missing_ok=True)


@app.post("/api/enrollment/clear")
def clear_active_enrollment(embedding_backend: str = Form(...)) -> dict:
    with ENROLLMENT_LOCK:
        store = ENROLLMENT_REGISTRY.clear_store(embedding_backend)
        ENROLLMENT_REGISTRY.save(ENROLLMENT_REGISTRY_PATH)
    return enrollment_response(store)


@app.post("/api/enrollment/rename")
async def rename_active_enrollment(
    old_label: str = Form(...),
    new_label: str = Form(...),
    embedding_backend: str = Form(...)
) -> dict:
    with ENROLLMENT_LOCK:
        store = ENROLLMENT_REGISTRY.get_store(embedding_backend)
        if not store.rename(old_label, new_label):
            raise HTTPException(status_code=404, detail="Identity not found")
        ENROLLMENT_REGISTRY.save(ENROLLMENT_REGISTRY_PATH)
    return enrollment_response(store)


@app.post("/api/enrollment/delete")
async def delete_active_enrollment(label: str = Form(...), embedding_backend: str = Form(...)) -> dict:
    with ENROLLMENT_LOCK:
        store = ENROLLMENT_REGISTRY.get_store(embedding_backend)
        if not store.delete(label):
            raise HTTPException(status_code=404, detail="Identity not found")
        ENROLLMENT_REGISTRY.save(ENROLLMENT_REGISTRY_PATH)
    return enrollment_response(store)


@app.get("/api/model-presets")
def get_model_presets() -> dict:
    return {"presets": list_model_presets()}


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
    record = job_manager.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")

    return {
        "job_id": record.job_id,
        "status": record.status,
        "error": record.error,
        "input_video_name": record.input_source_name,
        "frame_count": record.frame_count,
        "events": job_manager.read_events(record),
        "analysis": job_manager.get_analysis(record),
        "output_video_url": f"/api/jobs/{job_id}/video" if record.output_video_name else None,
        "frame_url": f"/api/jobs/{job_id}/frame" if job_manager.has_latest_frame(record) else None,
        "frame_history_url": f"/api/jobs/{job_id}/frames",
        "tracks": job_manager.get_tracks(record),
        "config": record.config,
        "source_kind": record.source_kind
    }


@app.get("/api/jobs/{job_id}/tracks")
def get_job_tracks(job_id: str) -> dict:
    record = job_manager.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"tracks": job_manager.get_tracks(record)}


@app.post("/api/jobs/{job_id}/preview-frame")
async def upload_job_preview_frame(
    job_id: str,
    frame: UploadFile = File(...),
    timestamp_ms: float = Form(...)
) -> dict:
    record = job_manager.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if record.preview_frame_queue is None:
        raise HTTPException(status_code=400, detail="Job is not accepting preview-stream frames")

    payload = np.frombuffer(await frame.read(), dtype=np.uint8)
    image = cv2.imdecode(payload, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise HTTPException(status_code=400, detail="Unable to decode preview frame")

    job_manager.push_preview_frame(record, image, float(timestamp_ms))
    return {"ok": True}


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
    record = job_manager.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")

    session = job_manager.get_enrollment_session(record, track_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Enrollment session not found")

    store = backend_store_for_id(session["embedding_backend"])
    with ENROLLMENT_LOCK:
        try:
            committed_session = job_manager.commit_enrollment_session(record, track_id, store)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        ENROLLMENT_REGISTRY.save(ENROLLMENT_REGISTRY_PATH)
        summaries = store.summaries()

    return {
        "ok": True,
        "session": committed_session,
        "identities": summaries,
        "count": len(summaries),
        "registered_label": committed_session["label"],
        "saved_embeddings": committed_session["saved_embedding_count"],
        "embedding_backend": store.embedding_backend
    }


@app.post("/api/jobs/{job_id}/tracks/{track_id}/register")
async def register_track_identity(job_id: str, track_id: int, label: str = Form(...)) -> dict:
    record = job_manager.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")

    snapshot = job_manager.get_track_snapshot(record, track_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="Track not found")
    if snapshot.embedding is None:
        raise HTTPException(status_code=400, detail="Track has no face embedding to register")
    if snapshot.embedding_backend is None:
        raise HTTPException(status_code=400, detail="Track has no face backend metadata")

    config = app_config_from_payload(record.config)
    store = store_for_config(config)
    with ENROLLMENT_LOCK:
        try:
            store.upsert_embedding(label, snapshot.embedding, snapshot.embedding_backend)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        ENROLLMENT_REGISTRY.save(ENROLLMENT_REGISTRY_PATH)
        summaries = store.summaries()
        embedding_backend = store.embedding_backend

    return {
        "ok": True,
        "identities": summaries,
        "count": len(summaries),
        "registered_label": label,
        "embedding_backend": embedding_backend
    }


@app.get("/api/runtime")
def runtime_info() -> dict:
    info = {
        "torch_cuda_available": False,
        "torch_cuda_device": None,
        "torch_version_cuda": None
    }
    try:
        import torch

        info["torch_cuda_available"] = bool(torch.cuda.is_available())
        info["torch_version_cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["torch_cuda_device"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # pragma: no cover - runtime only
        info["error"] = str(exc)
    return info


@app.get("/api/runtime/cameras")
def runtime_cameras(max_index: int = 8) -> dict:
    limit = max(1, min(16, int(max_index)))
    cameras: list[dict] = []
    for index in range(limit):
        capture = open_video_capture(index)
        if not capture.isOpened():
            capture.release()
            continue

        ok, frame = capture.read()
        width = int(capture.get(3) or 0)
        height = int(capture.get(4) or 0)
        fps = float(capture.get(5) or 0.0)
        capture.release()

        if not ok or frame is None or frame.size == 0:
            continue

        cameras.append(
            {
                "index": index,
                "width": width,
                "height": height,
                "fps": round(fps, 2) if fps > 0 else None
            }
        )

    return {"cameras": cameras}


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
    record = job_manager.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if start < 0:
        raise HTTPException(status_code=400, detail="start must be >= 0")
    if limit < 1:
        raise HTTPException(status_code=400, detail="limit must be >= 1")

    frames = job_manager.get_frame_history(record, start=start, limit=limit)
    return {
        "frames": frames,
        "start": start,
        "limit": limit,
        "frame_count": record.frame_count,
        "has_more": len(frames) >= limit
    }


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
