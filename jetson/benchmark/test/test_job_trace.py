"""The observer must record crop generations, not treat track IDs as jobs."""
from types import SimpleNamespace
import threading

from jetson.benchmark.job_trace import install_enrollment_jobs, install_face_jobs
from jetson.benchmark.trace_report import (
    _enrollment_job_summary,
    _enrollment_request_summary,
    _face_job_summary,
    _output_lineage,
)
from pipeline.production.gpu_queue import LowPriorityGpuQueue


def _pending(track, frame, score):
    return SimpleNamespace(track=SimpleNamespace(track_id=track), frame_index=frame,
                           score=score, anti_spoof_crop=object())


class FakeRecognition:
    def __init__(self, pad=True):
        self.anti_spoof_policy = SimpleNamespace(enabled=pad)
        self._pending_faces = {}
        self._approved_faces = {}
        self.states = {7: object(), 8: object()}

    def _store_pending_face(self, track, pending):
        if track not in self._pending_faces or self._pending_faces[track].score < pending.score:
            self._pending_faces[track] = pending

    def pop_pending_anti_spoof_candidate(self):
        if not self._pending_faces:
            return None
        pending = self._pending_faces.pop(next(iter(self._pending_faces)))
        return SimpleNamespace(track=pending.track, pending=pending, crop=pending.anti_spoof_crop)

    def resolve_anti_spoof(self, candidate, result):
        if result == "live":
            self._approved_faces[candidate.track.track_id] = candidate.pending
        return result

    def pop_pending_candidate(self):
        queue = self._approved_faces if self.anti_spoof_policy.enabled else self._pending_faces
        if not queue:
            return None
        pending = queue.pop(next(iter(queue)))
        return SimpleNamespace(track=pending.track, frame_index=pending.frame_index,
                               detection=pending.anti_spoof_crop,
                               evidence=SimpleNamespace(decision_status="accepted"))

    def resolve_candidate(self, candidate, observation):
        return None

    def _retire_missing_tracks(self, tracks, **kwargs):
        self.states = {track.track_id: self.states[track.track_id] for track in tracks}


def test_replacements_pad_identity_and_late_retirement_keep_distinct_jobs():
    pipeline = FakeRecognition()
    events = []
    trace = SimpleNamespace(put=events.append)
    scene = SimpleNamespace(phase=lambda: {"name": "busy"}, active_enrollment_request_id="r:request:1")
    links = install_face_jobs(pipeline, trace, scene, run_id="run", slot="A")
    old, new, rejected, late = (_pending(7, 11, 1), _pending(7, 12, 2),
                                _pending(7, 13, 0), _pending(8, 4, 1))
    pipeline._store_pending_face(7, old)
    pipeline._store_pending_face(7, new)
    pipeline._store_pending_face(7, rejected)
    assert [(e["action"], e["job_id"]) for e in events[:4]] == [
        ("queued", "run:A:face:1"), ("replaced", "run:A:face:1"),
        ("queued", "run:A:face:2"), ("not_admitted", None)]
    pipeline._store_pending_face(8, late)
    pipeline._retire_missing_tracks([SimpleNamespace(track_id=7)])
    assert any(e["action"] == "track_retired" and e["job_id"] == "run:A:face:3" for e in events)
    assert any(e["action"] == "track_retired" and e["job_id"] == "run:A:face:3" and e["lane"] == "pad" for e in events)
    pad = pipeline.pop_pending_anti_spoof_candidate()
    assert links["pad"][id(pad.crop)] == "run:A:face:2"
    pipeline.resolve_anti_spoof(pad, "live")
    assert id(pad.crop) not in links["pad"]
    face = pipeline.pop_pending_candidate()
    assert links["identity"][id(face.detection)] == "run:A:face:2"
    pipeline.resolve_candidate(face, object())
    assert id(face.detection) not in links["identity"]
    assert [(e["action"], e["lane"]) for e in events if e["job_id"] == "run:A:face:2"] == [
        ("queued", "pad"), ("submitted", "pad"), ("resolved", "pad"),
        ("queued", "identity"), ("submitted", "identity"), ("finished", "identity")]
    assert events[-1]["outcome"] == "accepted"
    assert all(e["source_frame_id"] in {None, "run:A:11", "run:A:12", "run:A:13", "run:A:4"} for e in events)


def test_spoof_is_terminal_and_unresolved_crop_is_not_reported_as_completed():
    pipeline = FakeRecognition()
    events = []
    install_face_jobs(pipeline, SimpleNamespace(put=events.append),
                      SimpleNamespace(phase=lambda: {"name": "normal"}), run_id="r", slot="B")
    pipeline._store_pending_face(7, _pending(7, 1, 2))
    pipeline._store_pending_face(8, _pending(8, 2, 2))
    pipeline.resolve_anti_spoof(pipeline.pop_pending_anti_spoof_candidate(), "spoof")
    rows = [{"ts": e["start"]["wall_ns"], **e} for e in events]
    summary = _face_job_summary(rows, 0, 10**30)["rows"][0]
    assert summary["queued_crops"] == 2
    assert summary["finished"] == 1
    assert summary["unresolved_at_capture_end"] == 1
    assert summary["pad_submissions"] == 1


def test_output_lineage_requires_exact_capture_and_dispatch_and_keeps_placeholders():
    dispatches = {("B", "42", 1234): {"frame_id": "run:B:42", "dispatch_id": "run:9"}}
    def event(kind, captured, **kw):
        return {"stage": kind, "phase": "busy", "perfetto_ts": 10,
                "start": {"wall_ns": 10}, "end": {"wall_ns": 11},
                "source_captured_monotonic_ns": captured, **kw}
    rows = [event("preview_delivery", 1234, slot="B", frame_index=42),
            event("preview_delivery", 9999, slot="B", frame_index=42),
            event("recording_ipc", 1234, source_frame_id="run:B:42", dispatch_id="run:9", recording_available=False),
            event("recording_ipc", 1234, source_frame_id="run:B:42", dispatch_id="other"),
            event("preview_ipc", None, source_frame_id="run:B:42")]
    result = _output_lineage(dispatches, rows, 0, 100)
    assert [item["verified"] for item in result["events"]] == [True, False, True, False, False]
    assert result["rows"][0]["recording_placeholders_observed"] == 1
    assert result["rows"][0]["preview_delivery_unlinked"] == 1


def test_enrollment_queue_records_real_admission_partial_batches_and_terminal():
    queue = LowPriorityGpuQueue()
    events = []
    queued = threading.Event()
    def save(event):
        events.append(event)
        if event["action"] == "queued":
            queued.set()
    scene = SimpleNamespace(phase=lambda: {"name": "busy"}, active_enrollment_request_id="r:request:1")
    install_enrollment_jobs(queue, SimpleNamespace(put=save), scene, run_id="r")
    completed = []
    worker = threading.Thread(target=lambda: completed.append(queue.call("pose", [1, 2, 3], timeout=3)))
    worker.start()
    assert queued.wait(1)
    request, items = queue.claim_batch("pose", 2)
    assert scene.active_enrollment_gpu_job_id == "r:enrollment:1"
    assert items == [1, 2]
    queue.finish_batch(request, [10, 20])
    assert scene.active_enrollment_gpu_job_id is None
    request, items = queue.claim_batch("pose", 2)
    assert items == [3]
    queue.finish_batch(request, [30])
    worker.join(timeout=2)
    assert not worker.is_alive()
    assert completed == [[10, 20, 30]]
    assert [e["action"] for e in events] == [
        "queued", "claimed", "batch_finished", "claimed", "batch_finished", "finished"]
    assert {e["job_id"] for e in events} == {"r:enrollment:1"}
    assert {e["owner_request_id"] for e in events} == {"r:request:1"}
    summary = _enrollment_job_summary([{"ts": e["start"]["wall_ns"], **e} for e in events], 0, 10**30)["rows"][0]
    assert summary["queued_requests"] == 1
    assert summary["claimed_batches"] == 2
    assert summary["finished_requests"] == 1
    assert summary["open_at_capture_end"] == 0
    assert summary["owned_requests"] == 1
    assert summary["unowned_requests"] == 0


def test_enrollment_request_summary_keeps_start_phase_and_terminal_persistence():
    events = [
        {"a": 10_000_000, "b": 18_000_000, "phase": "enrollment", "finished_phase": "busy",
         "request_id": "r:req:1", "requested": 8, "completed_embeddings": 8,
         "timed_out": False, "interrupted": False, "count": 8},
        {"a": 30_000_000, "b": 34_000_000, "phase": "enrollment", "finished_phase": "enrollment",
         "request_id": "r:req:2", "requested": 8, "completed_embeddings": 3,
         "timed_out": False, "interrupted": True, "count": 0},
    ]
    row = _enrollment_request_summary(events, 0, 100_000_000)["rows"][0]
    assert row == {
        "phase": "enrollment",
        "requests": 2,
        "requested_images": 16,
        "completed_requests": 1,
        "produced_embeddings": 11,
        "committed_embeddings": 8,
        "timed_out": 0,
        "interrupted": 1,
        "cross_phase_completions": 1,
        "identified_requests": 2,
        "wall_p95_ms": 8.0,
    }
