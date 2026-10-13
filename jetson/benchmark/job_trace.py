"""Benchmark-only deferred face job lineage. Production queues stay unchanged.

One crop is one job, even when it replaces an earlier crop for the same track.
Events use the existing benchmark clock and stage writer; no second collector.
"""
from __future__ import annotations

import functools
from typing import Any


def install_face_jobs(pipeline: Any, trace: Any, scene: Any, *, run_id: str, slot: str):
    """Observe queue transitions on a benchmark-owned recognition instance."""
    # Imported here to keep this observer out of production imports.
    from .run import stage_marker

    sequence = 0
    jobs: dict[int, str] = {}
    in_flight: dict[tuple[int, int], Any] = {}
    pad_in_flight: dict[int, Any] = {}
    model_inputs: dict[str, dict[int, str]] = {"pad": {}, "identity": {}}

    def emit(action: str, pending: Any = None, *, job_id: str | None = None,
             lane: str = "pad", outcome: str | None = None,
             marker: dict | None = None) -> None:
        marker = marker if marker is not None else stage_marker()
        trace.put({"stage": "deferred_face_job", "phase": scene.phase()["name"],
                   "action": action, "lane": lane,
                   "job_id": job_id if job_id is not None else jobs.get(id(pending)),
                   "slot": slot,
                   "track_id": None if pending is None else int(pending.track.track_id),
                   "source_frame_id": None if pending is None else f"{run_id}:{slot}:{pending.frame_index}",
                   "outcome": outcome, "start": marker, "end": marker, "count": 1})

    def register(pending: Any, lane: str) -> None:
        nonlocal sequence
        sequence += 1
        jobs[id(pending)] = f"{run_id}:{slot}:face:{sequence}"
        emit("queued", pending, lane=lane)

    def finish(pending: Any, action: str, lane: str, outcome: str | None = None) -> None:
        emit(action, pending, lane=lane, outcome=outcome)
        jobs.pop(id(pending), None)

    original_store = pipeline._store_pending_face

    @functools.wraps(original_store)
    def store(track_id, pending):
        prior = pipeline._pending_faces.get(track_id)
        result = original_store(track_id, pending)
        accepted = pipeline._pending_faces.get(track_id)
        if accepted is pending:
            if prior is not None and prior is not pending:
                finish(prior, "replaced", "pad")
            register(pending, "pad" if pipeline.anti_spoof_policy.enabled else "identity")
        elif prior is not pending:
            # No slot was allocated. Preserve the attempt without treating it as queued work.
            reason = ("existing_crop_retained" if prior is not None else
                      "pad_crop_unavailable" if pipeline.anti_spoof_policy.enabled and pending.anti_spoof_crop is None else
                      "queue_capacity")
            emit("not_admitted", pending,
                 lane="pad" if pipeline.anti_spoof_policy.enabled else "identity",
                 outcome=reason)
        return result

    pipeline._store_pending_face = store

    original_pad_pop = pipeline.pop_pending_anti_spoof_candidate

    @functools.wraps(original_pad_pop)
    def pop_pad():
        before = dict(pipeline._pending_faces)
        candidate = original_pad_pop()
        for track_id, pending in before.items():
            if pipeline._pending_faces.get(track_id) is pending:
                continue
            if candidate is not None and candidate.pending is pending:
                emit("submitted", pending, lane="pad")
                pad_in_flight[id(pending)] = pending
                if jobs.get(id(pending)) is not None:
                    model_inputs["pad"][id(candidate.crop)] = jobs[id(pending)]
            else:
                finish(pending, "discarded", "pad", "no_pad_crop")
        return candidate

    pipeline.pop_pending_anti_spoof_candidate = pop_pad

    original_pad_resolve = pipeline.resolve_anti_spoof

    @functools.wraps(original_pad_resolve)
    def resolve_pad(candidate, result):
        pending = candidate.pending
        pad_in_flight.pop(id(pending), None)
        model_inputs["pad"].pop(id(candidate.crop), None)
        replaced = pipeline._approved_faces.get(candidate.track.track_id)
        try:
            status = original_pad_resolve(candidate, result)
        except BaseException as exc:
            finish(pending, "failed", "pad", type(exc).__name__)
            raise
        emit("resolved", pending, lane="pad", outcome=status)
        if pipeline._approved_faces.get(candidate.track.track_id) is pending:
            if replaced is not None and replaced is not pending:
                finish(replaced, "replaced", "identity")
            # A PAD result re-enters the identity queue; its earlier PAD wait is not ID wait.
            emit("queued", pending, lane="identity")
        else:
            finish(pending, "finished", "pad",
                   status if status == "spoof" else "identity_queue_not_admitted")
        return status

    pipeline.resolve_anti_spoof = resolve_pad

    original_id_pop = pipeline.pop_pending_candidate

    @functools.wraps(original_id_pop)
    def pop_identity():
        queue = pipeline._approved_faces if pipeline.anti_spoof_policy.enabled else pipeline._pending_faces
        before = dict(queue)
        claimed_at = stage_marker() if before else None
        candidate = original_id_pop()
        for track_id, pending in before.items():
            if queue.get(track_id) is pending:
                continue
            if candidate is not None and (candidate.track.track_id, candidate.frame_index) == (track_id, pending.frame_index):
                in_flight[(track_id, candidate.frame_index)] = pending
                emit("submitted", pending, lane="identity", marker=claimed_at)
                if jobs.get(id(pending)) is not None:
                    model_inputs["identity"][id(candidate.detection)] = jobs[id(pending)]
            else:
                finish(pending, "discarded", "identity", "materialization_unavailable")
        return candidate

    pipeline.pop_pending_candidate = pop_identity

    original_id_resolve = pipeline.resolve_candidate

    @functools.wraps(original_id_resolve)
    def resolve_identity(candidate, observation):
        key = candidate.track.track_id, candidate.frame_index
        pending = in_flight.pop(key, None)
        model_inputs["identity"].pop(id(candidate.detection), None)
        try:
            result = original_id_resolve(candidate, observation)
        except BaseException as exc:
            if pending is not None:
                finish(pending, "failed", "identity", type(exc).__name__)
            raise
        if pending is not None:
            finish(pending, "finished", "identity", candidate.evidence.decision_status)
        return result

    pipeline.resolve_candidate = resolve_identity

    original_retire = pipeline._retire_missing_tracks

    @functools.wraps(original_retire)
    def retire(tracks, **kwargs):
        prior = set(pipeline.states)
        result = original_retire(tracks, **kwargs)
        for track_id in prior - set(pipeline.states):
            # Retirement does not cancel deferred work: late completion is valid.
            owned = [
                *((pending, "pad" if pipeline.anti_spoof_policy.enabled else "identity")
                  for pending in pipeline._pending_faces.values()),
                *((pending, "identity") for pending in pipeline._approved_faces.values()),
                *((pending, "pad") for pending in pad_in_flight.values()),
                *((pending, "identity") for pending in in_flight.values()),
            ]
            seen = set()
            for pending, lane in owned:
                if pending.track.track_id == track_id and id(pending) not in seen:
                    seen.add(id(pending))
                    emit("track_retired", pending, lane=lane)
        return result

    pipeline._retire_missing_tracks = retire
    return model_inputs


def install_enrollment_jobs(gpu_queue: Any, trace: Any, scene: Any, *, run_id: str) -> None:
    """Observe actual enrollment GPU queue admission, claims and terminal events."""
    from .run import stage_marker

    sequence = 0
    identities: dict[int, str] = {}
    owners: dict[int, str | None] = {}

    def observe(action: str, request: Any, items: int) -> None:
        nonlocal sequence
        if action == "queued":
            sequence += 1
            identities[id(request)] = f"{run_id}:enrollment:{sequence}"
            owners[id(request)] = getattr(scene, "active_enrollment_request_id", None)
        job_id = identities.get(id(request))
        if action == "claimed":
            scene.active_enrollment_gpu_job_id = job_id
        elif action in {"batch_finished", "timed_out", "closed"}:
            scene.active_enrollment_gpu_job_id = None
        marker = stage_marker()
        trace.put({"stage": "enrollment_gpu_job", "phase": scene.phase()["name"],
                   "action": action, "job_id": job_id, "method": request.method,
                   "owner_request_id": owners.get(id(request)),
                   "batch_items": items, "finished_items": request.batch_offset,
                   "total_items": len(request.args[0]),
                   "outcome": type(request.error).__name__ if request.error is not None else None,
                   "start": marker, "end": marker, "count": 1})
        if action in {"finished", "timed_out", "closed"}:
            identities.pop(id(request), None)
            owners.pop(id(request), None)

    gpu_queue.observer = observe
