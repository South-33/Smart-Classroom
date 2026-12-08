"""Read measurements once; report and comparison share this reader."""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import html
import json
from pathlib import Path

import numpy as np

RECORDING_COMPLETE_MARKER = "recording.complete"


def counter_delta(rows, slot: str, key: str) -> int | None:
    """Monotone counter increase within a phase; never conceal resets or gaps."""
    values = [
        row.get("streams", {}).get(slot, {}).get("capture_health", {}).get(key)
        for row in rows
    ]
    if len(values) < 2 or any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not np.isfinite(value)
        for value in values
    ):
        return None
    if any(later < earlier for earlier, later in zip(values, values[1:])):
        return None
    return int(values[-1] - values[0])


def stats(values) -> dict:
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    return {"samples":len(finite),"mean":float(np.mean(finite)),
            "p50":float(np.percentile(finite,50)),"p95":float(np.percentile(finite,95)),
            "max":max(finite)} if finite else {"samples":0,"mean":None,"p50":None,"p95":None,"max":None}


def stage_interval_stats_by_slot(events: list[dict]) -> dict[str, dict]:
    """Split already-recorded stage timing by camera slot without new probes."""
    grouped: dict[str, list[dict]] = {}
    for event in events:
        slot = event.get("slot_id")
        if slot is None:
            continue
        grouped.setdefault(str(slot), []).append(event)
    return {
        slot: {
            "interval_samples": len(rows),
            "wall_ms": stats(
                (row["end"]["wall_ns"] - row["start"]["wall_ns"]) / 1e6
                for row in rows
            ),
            "thread_cpu_ms": stats(
                (row["end"]["thread_cpu_ns"] - row["start"]["thread_cpu_ns"]) / 1e6
                for row in rows
            ),
            "off_cpu_ms": stats(
                (
                    (row["end"]["wall_ns"] - row["start"]["wall_ns"])
                    - (row["end"]["thread_cpu_ns"] - row["start"]["thread_cpu_ns"])
                ) / 1e6
                for row in rows
            ),
        }
        for slot, rows in sorted(grouped.items())
    }


def stage_interval_stats_by_exposure_metering_source(
    events: list[dict],
) -> dict[str, dict[str, dict]]:
    """Split exposure timing by slot and the metering branch that actually ran."""
    grouped: dict[str, dict[str, list[dict]]] = {}
    for event in events:
        slot = event.get("slot_id")
        source = event.get("exposure_metering_source")
        if slot is None or source is None:
            continue
        grouped.setdefault(str(slot), {}).setdefault(str(source), []).append(event)

    def summarize(rows: list[dict]) -> dict:
        return {
            "interval_samples": len(rows),
            "wall_ms": stats(
                (row["end"]["wall_ns"] - row["start"]["wall_ns"]) / 1e6
                for row in rows
            ),
            "thread_cpu_ms": stats(
                (row["end"]["thread_cpu_ns"] - row["start"]["thread_cpu_ns"]) / 1e6
                for row in rows
            ),
            "off_cpu_ms": stats(
                (
                    (row["end"]["wall_ns"] - row["start"]["wall_ns"])
                    - (row["end"]["thread_cpu_ns"] - row["start"]["thread_cpu_ns"])
                ) / 1e6
                for row in rows
            ),
            "roi_count": stats(row.get("exposure_roi_count") for row in rows),
            "close_face_count": stats(
                row.get("exposure_close_face_count") for row in rows
            ),
            "control_sources": dict(sorted(Counter(
                str(row.get("exposure_control_source"))
                for row in rows
                if row.get("exposure_control_source") is not None
            ).items())),
        }

    return {
        slot: {
            source: summarize(rows)
            for source, rows in sorted(sources.items())
        }
        for slot, sources in sorted(grouped.items())
    }


def enrollment_work_summary(events: list[dict], phase_name: str) -> dict:
    """Expose enrollment throughput already present in request trace events.

    The benchmark permits only one enrollment request at a time. A slower
    appliance can therefore start fewer requests in a fixed-duration phase even
    when every request that does start succeeds. Keep that amount of work
    explicit instead of letting the coarse completeness flag conceal it.
    """

    rows = [row for row in events if isinstance(row, dict)]
    successful = [
        row
        for row in rows
        if int(row.get("count") or 0) > 0
        and int(row.get("count") or 0) == int(row.get("requested") or 0)
        and not bool(row.get("timed_out"))
        and not bool(row.get("interrupted"))
    ]
    return {
        "requests_started": len(rows),
        "requested_images": sum(max(0, int(row.get("requested") or 0)) for row in rows),
        "requests_succeeded": len(successful),
        "successful_images": sum(int(row.get("count") or 0) for row in successful),
        "requests_succeeded_in_phase": sum(
            row.get("finished_phase", phase_name) == phase_name for row in successful
        ),
        "completed_embeddings": sum(
            max(0, int(row.get("completed_embeddings") or 0)) for row in rows
        ),
        "timed_out_requests": sum(bool(row.get("timed_out")) for row in rows),
        "interrupted_requests": sum(bool(row.get("interrupted")) for row in rows),
    }


def process_cpu_summary(rows: list[dict]) -> list[dict]:
    """Aggregate the existing once-per-second top-process samples by identity.

    Retain PID/start-time identity when available. Legacy rows without a PID
    still group matching names. Missing identities are not treated as zero:
    the sampler intentionally retains only its top 20 CPU users, so an omitted
    process is unknown rather than idle.
    """

    cpu_by_identity = defaultdict(list)
    instances_by_identity = defaultdict(list)
    for row in rows:
        raw = row.get("process_cpu")
        if not isinstance(raw, list):
            continue
        sample_cpu = defaultdict(float)
        sample_instances = defaultdict(int)
        for process in raw:
            if not isinstance(process, dict):
                continue
            name = process.get("process")
            value = process.get("cpu_percent_one_core")
            if not isinstance(name, str) or not name or isinstance(value, bool):
                continue
            try:
                cpu = float(value)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(cpu):
                continue
            parent = process.get("parent_process")
            role = process.get("role")
            key = (
                role if isinstance(role, str) and role else None,
                name,
                parent if isinstance(parent, str) and parent else None,
                process.get("pid"),
                process.get("start_ticks"),
            )
            sample_cpu[key] += cpu
            sample_instances[key] += 1
        for key, cpu in sample_cpu.items():
            cpu_by_identity[key].append(cpu)
            instances_by_identity[key].append(sample_instances[key])

    result = [
        {
            "role": key[0],
            "process": key[1],
            "parent_process": key[2],
            "pid": key[3],
            "start_ticks": key[4],
            "cpu_percent_one_core": stats(values),
            "instance_count": stats(instances_by_identity[key]),
        }
        for key, values in cpu_by_identity.items()
    ]
    return sorted(
        result,
        key=lambda row: row["cpu_percent_one_core"]["mean"] or 0.0,
        reverse=True,
    )


def service_cgroup_summary(rows: list[dict]) -> list[dict]:
    """Aggregate complete service cgroup CPU and memory samples by owner."""

    cpu_by_service = defaultdict(list)
    memory_by_service = defaultdict(list)
    pressure_by_service: dict[str, list[dict]] = defaultdict(list)
    unit_by_service: dict[str, str] = {}
    for row in rows:
        raw = row.get("service_cgroups")
        if not isinstance(raw, list):
            continue
        for service in raw:
            if not isinstance(service, dict):
                continue
            label = service.get("service")
            unit = service.get("unit")
            cpu = service.get("cpu_percent_one_core")
            memory = service.get("memory_mib")
            if not isinstance(label, str) or not label:
                continue
            if isinstance(unit, str) and unit:
                unit_by_service[label] = unit
            if isinstance(cpu, (int, float)) and not isinstance(cpu, bool) and np.isfinite(cpu):
                cpu_by_service[label].append(float(cpu))
            if isinstance(memory, (int, float)) and not isinstance(memory, bool) and np.isfinite(memory):
                memory_by_service[label].append(float(memory))
            pressure = service.get("pressure")
            if isinstance(pressure, dict) and pressure:
                pressure_by_service[label].append(pressure)
    result = []
    for label in sorted(set(cpu_by_service) | set(memory_by_service)):
        entry: dict[str, object] = {
            "service": label,
            "unit": unit_by_service.get(label),
            "cpu_percent_one_core": stats(cpu_by_service[label]),
            "memory_mib": stats(memory_by_service[label]),
        }
        snaps = pressure_by_service.get(label) or []
        if len(snaps) >= 2:
            first, last = snaps[0], snaps[-1]
            deltas: dict[str, float | int] = {}
            for src_key, out_key in (
                ("memory_high", "memory_high_events"),
                ("memory_max", "memory_max_events"),
                ("memory_oom", "oom_events"),
                ("memory_oom_kill", "oom_kill_events"),
                ("cpu_nr_throttled", "cpu_throttled_periods"),
            ):
                if src_key in first and src_key in last:
                    deltas[out_key] = max(0, int(last[src_key]) - int(first[src_key]))
            if "cpu_throttled_usec" in first and "cpu_throttled_usec" in last:
                deltas["cpu_throttled_ms"] = round(
                    max(0, int(last["cpu_throttled_usec"]) - int(first["cpu_throttled_usec"])) / 1000.0,
                    2,
                )
            if deltas:
                entry["pressure_deltas"] = deltas
        result.append(entry)
    return sorted(
        result,
        key=lambda row: row["cpu_percent_one_core"]["mean"] or 0.0,
        reverse=True,
    )


def remote_transport_summary(events: list[dict]) -> dict[str, object]:
    """Summarize benchmark-only remote worker CPU attribution samples."""

    slots: dict[str, dict[str, dict]] = {}
    combined_camera_cpu = []
    lcd_source_sizes: set[tuple[int, int]] = set()
    for slot in ("A", "B", "TERMINAL"):
        encode_cpu = []
        work_cpu = []
        output_fps = []
        estimated_cpu = []
        for event in events:
            remote = event.get("remote_transport") or {}
            metrics = remote.get("metrics") or {}
            rates = remote.get("output_fps") or {}
            encode = (metrics.get(f"encode_{slot}_cpu_ms") or {}).get("current_2s")
            work = (metrics.get(f"work_{slot}_cpu_ms") or {}).get("current_2s")
            fps = (rates.get(slot) or {}).get("current_2s")
            if isinstance(encode, (int, float)) and not isinstance(encode, bool):
                encode_cpu.append(float(encode))
            if isinstance(work, (int, float)) and not isinstance(work, bool):
                work_cpu.append(float(work))
            if isinstance(fps, (int, float)) and not isinstance(fps, bool):
                output_fps.append(float(fps))
            if (
                isinstance(work, (int, float)) and not isinstance(work, bool)
                and isinstance(fps, (int, float)) and not isinstance(fps, bool)
            ):
                estimated_cpu.append(float(work) * float(fps) / 10.0)
        slots[slot] = {
            "encode_thread_cpu_ms_per_frame": stats(encode_cpu),
            "work_thread_cpu_ms_per_frame": stats(work_cpu),
            "output_fps": stats(output_fps),
            "estimated_work_cpu_percent_one_core": stats(estimated_cpu),
        }

    for event in events:
        remote = event.get("remote_transport") or {}
        source_size = (remote.get("terminal") or {}).get("source_size")
        if (isinstance(source_size, (list, tuple)) and len(source_size) == 2
                and all(type(value) is int and value > 0 for value in source_size)):
            lcd_source_sizes.add(tuple(source_size))
        metrics = remote.get("metrics") or {}
        rates = remote.get("output_fps") or {}
        total = 0.0
        valid = True
        for slot in ("A", "B"):
            work = (metrics.get(f"work_{slot}_cpu_ms") or {}).get("current_2s")
            fps = (rates.get(slot) or {}).get("current_2s")
            if not (
                isinstance(work, (int, float)) and not isinstance(work, bool)
                and isinstance(fps, (int, float)) and not isinstance(fps, bool)
            ):
                valid = False
                break
            total += float(work) * float(fps) / 10.0
        if valid:
            combined_camera_cpu.append(total)
    return {
        "samples": len(events),
        "slots": slots,
        "lcd_source_sizes": sorted(lcd_source_sizes),
        "camera_work_cpu_percent_one_core": stats(combined_camera_cpu),
        "limits": (
            "Benchmark-only thread CPU timing covers preview IPC read, JPEG encode and "
            "encoder-thread bookkeeping. Service cgroup CPU also includes HTTP/ASGI delivery, "
            "status handling and other remote-process work."
        ),
    }


def rows(path: Path):
    if path.is_file():
        handle = path.open(encoding="utf-8")
    else:
        handle = gzip.open(path.with_suffix(path.suffix + ".gz"), "rt", encoding="utf-8")
    with handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def resource_rows(root: Path) -> tuple[list[dict], list[dict]]:
    """Join precise device readings with slower engine status offline.

    Older runs already contain a full status in every resource record and
    remain readable without alteration. New runs write status separately to
    avoid parsing and copying the same live metrics every 100 ms.
    """
    resources = list(rows(root / "resources.jsonl"))
    status_path = root / "status.jsonl"
    if not status_path.is_file() and not status_path.with_suffix(".jsonl.gz").is_file():
        return resources, []
    status = list(rows(status_path))
    index = 0
    latest: dict = {}
    fields = (
        "clocks", "thermal", "power", "process_cpu", "slow_resources_at_ns",
        "status_published_at_ns", "status_run_id", "streams", "global_stages",
        "passage", "recorder", "counters", "performance",
    )
    for row in resources:
        while index < len(status) and status[index]["wall_ns"] <= row["wall_ns"]:
            latest = status[index]
            index += 1
        for field in fields:
            if field in latest:
                row[field] = latest[field]
    return resources, status


def _recording_policy(root: Path) -> dict | None:
    """Return the effective live recorder policy saved before the run."""
    path = root / "recording-preflight.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    settings = payload.get("settings")
    return dict(settings) if isinstance(settings, dict) else None


def recording_mode_coverage(
    samples: list[dict],
    expected_mode: str,
    *,
    phase_start_ns: int | None = None,
    transition_grace_seconds: float = 2.0,
) -> dict[str, object]:
    """Require the declared recorder workload after a bounded real transition.

    Recorder mode follows engine state asynchronously and the normal status
    sampler is only ~1 Hz. Prefer the recorder's session-start monotonic time.
    Older runs estimate it from session age and saved status age; expose the
    timing basis so an estimate is not presented as an exact transition.
    """
    if expected_mode not in {"background", "event"} or not samples:
        return {
            "covered": False,
            "transition_samples": None,
            "transition_seconds": None,
            "transition_basis": None,
        }
    rate_key = f"{expected_mode}_fps"

    def matches(row: dict) -> bool:
        recorder = row.get("recorder") or {}
        settings = recorder.get("settings") or {}
        expected_fps = settings.get(rate_key)
        effective_fps = recorder.get("effective_fps")
        return not (
            recorder.get("mode") != expected_mode
            or isinstance(expected_fps, bool)
            or not isinstance(expected_fps, (int, float))
            or isinstance(effective_fps, bool)
            or not isinstance(effective_fps, (int, float))
            or effective_fps + 1e-6 < expected_fps
        )

    first_match = next((index for index, row in enumerate(samples) if matches(row)), None)
    transition_seconds = None
    transition_basis = "legacy_sample_count"
    transition_ok = first_match is not None and first_match <= 1
    if first_match is not None and isinstance(phase_start_ns, int):
        matched = samples[first_match]
        first_match_at = matched.get("wall_ns")
        if isinstance(first_match_at, int):
            mode_started_at = first_match_at
            recorder = matched.get("recorder") or {}
            session_started = recorder.get("session_started_at_monotonic_ns")
            session_age = recorder.get("session_age_seconds")
            transition_basis = "observation_time"
            if (
                isinstance(session_started, int) and not isinstance(session_started, bool)
                and 0 <= session_started <= first_match_at
            ):
                mode_started_at = session_started
                transition_basis = "session_start_monotonic"
            elif (
                isinstance(session_age, (int, float))
                and not isinstance(session_age, bool)
                and np.isfinite(session_age)
                and session_age >= 0
            ):
                mode_started_at -= int(float(session_age) * 1e9)
                transition_basis = "session_age_at_observation"
                status_age = recorder.get("age_seconds")
                if (isinstance(status_age, (int, float)) and not isinstance(status_age, bool)
                        and np.isfinite(status_age) and status_age >= 0):
                    mode_started_at -= int(float(status_age) * 1e9)
                    transition_basis = "session_age_and_status_age_estimate"
            transition_seconds = max(0.0, (mode_started_at - phase_start_ns) / 1e9)
            transition_ok = transition_seconds <= max(0.0, transition_grace_seconds)
    covered = (
        first_match is not None
        and transition_ok
        and all(matches(row) for row in samples[first_match:])
    )
    return {
        "covered": covered,
        "transition_samples": first_match,
        "transition_seconds": transition_seconds,
        "transition_basis": transition_basis,
    }


def counted_throughput(samples: list[dict], slot: str, start: int, end: int, run_id: str) -> dict:
    """Use completed-frame counters between published snapshots inside one phase."""
    points = {}
    for row in samples:
        at = row.get("status_published_at_ns")
        count = (row.get("streams", {}).get(slot, {}).get("processed") or {}).get("lifetime_count")
        if (isinstance(at, int) and isinstance(count, int) and not isinstance(count, bool)
                and start <= at < end and row.get("status_run_id") == run_id):
            points[at] = count
    ordered = sorted(points.items())
    if len(ordered) < 2 or any(b[1] < a[1] for a, b in zip(ordered, ordered[1:])):
        return {"fps": None, "frames": None, "observed_seconds": None, "status_samples": len(ordered)}
    first, last = ordered[0], ordered[-1]
    seconds = (last[0] - first[0]) / 1e9
    frames = last[1] - first[1]
    return {"fps": frames / seconds, "frames": frames, "observed_seconds": seconds,
            "status_samples": len(ordered), "start_gap_seconds": (first[0] - start) / 1e9,
            "end_gap_seconds": (end - last[0]) / 1e9}


def summarize(root: Path) -> tuple[dict,list,list]:
    from pipeline.recording.timing import load_timing_rows

    if (root / "discarded.json").exists():
        return json.loads((root / "summary.json").read_text(encoding="utf-8")), [], []

    result = json.loads((root/"result.json").read_text())
    scenario = json.loads((root/"scenario.json").read_text())
    client_names = ("preview", "status", "attendance") + (
        ("display",) if any(phase.get("lcd_viewers", 0) for phase in scenario["phases"]) else ()
    )
    resources, status_samples = resource_rows(root)
    by_phase = defaultdict(list)
    stages = defaultdict(lambda: defaultdict(list))
    for row in resources:
        by_phase[row["phase"]].append(row)
    events = list(rows(root/"stages.jsonl"))
    for event in events:
        stages[event["phase"]][event["stage"]].append(event)
    phases = {}
    missing = []
    capacity_limits = []
    written_at = []
    recorded_frame_keys = set()
    recorded_dispatches = set()
    completed_recorded_frame_keys = set()
    completed_recorded_dispatches = set()
    recording_complete_sessions = 0
    recording_unsealed_sessions = 0
    preview_frame_keys = {
        f"{result.get('run_id')}:{event['slot']}:{event['frame_index']}"
        for event in events if event['stage'] == 'preview_delivery'
        and event.get('slot') in ('A', 'B') and event.get('frame_index') is not None
    }
    dropped_pairs = 0
    recording_failures = []
    recording_queue_sessions = []
    recording_queue_unknown_sessions = 0
    for path in (root/"recordings").glob("*/manifest.json"):
        manifest = json.loads(path.read_text())
        queue_pressure = manifest.get("writer_queue_pressure")
        if isinstance(queue_pressure, dict):
            try:
                capacity = int(queue_pressure["capacity"])
                high_watermark = int(queue_pressure["high_watermark"])
                full_events = int(queue_pressure["full_events"])
            except (KeyError, TypeError, ValueError):
                recording_queue_unknown_sessions += 1
            else:
                recording_queue_sessions.append({
                    "session": path.parent.name,
                    "capacity": capacity,
                    "high_watermark": high_watermark,
                    "full_events": full_events,
                })
        else:
            recording_queue_unknown_sessions += 1
        state = manifest.get("state")
        if manifest.get("error") or state not in (None, "complete"):
            error = manifest.get("error") or f"Session is {state}"
            recording_failures.append({"session":path.parent.name,"error":error})
            missing.append(f"Recording: {path.parent.name}: {error}")
        media_complete = all((path.parent/f"camera_{slot}.mp4").is_file() and
                             (path.parent/f"camera_{slot}.mp4").stat().st_size for slot in ("a","b"))
        if not media_complete:
            continue
        sealed = state == "complete" and not manifest.get("error") and (path.parent/RECORDING_COMPLETE_MARKER).is_file()
        if sealed:
            recording_complete_sessions += 1
        else:
            recording_unsealed_sessions += 1
        anchor = manifest.get("timing",{}).get("anchor",{}).get("monotonic_ns")
        if anchor is None:
            continue
        for row in load_timing_rows(path.parent,manifest):
            if row.get("engine_run_id") == result.get("run_id") and row.get("recorded_monotonic_offset_ms") is not None:
                written_at.append(int(anchor)+int(row["recorded_monotonic_offset_ms"]*1e6))
                recorded_dispatches.add(row.get("dispatch_id"))
                recorded_frame_keys.update(camera.get("frame_key") for camera in row.get("cameras", {}).values())
                if sealed:
                    completed_recorded_dispatches.add(row.get("dispatch_id"))
                    completed_recorded_frame_keys.update(camera.get("frame_key") for camera in row.get("cameras", {}).values())
        dropped_pairs += manifest.get("dropped_pairs",0)
    written_at.sort()
    retirement_phase: dict[tuple[str, int, int | None, float | None], str] = {}
    for status_row in status_samples:
        for slot, stream in status_row.get("streams", {}).items():
            progress = stream.get("recognition_progress") or {}
            for retired in progress.get("recent_retirements") or ():
                track_id = retired.get("track_id")
                if not isinstance(track_id, int):
                    continue
                key = (
                    slot,
                    track_id,
                    retired.get("first_seen_frame_index"),
                    retired.get("retired_at_ms"),
                )
                retirement_phase.setdefault(key, status_row["phase"])
    for index, definition in enumerate(scenario["phases"]):
        name = definition["name"]
        phase = by_phase[name]
        ablations = set(result.get("ablations") or ())
        batch_events = stages[name].get("model_batch", [])
        frame_keys = {key for event in batch_events for key in event.get("frame_ids", [])}
        clock_samples = [row for row in (status_samples or resources) if row["phase"] == name]
        gpu_steps = sorted({row.get("clocks", {}).get("gpu_clock_hz") for row in clock_samples
                            if row.get("clocks", {}).get("gpu_clock_hz") is not None})
        oc3 = [row["oc3_count"] for row in phase if row.get("oc3_count") is not None]
        if not oc3:
            oc3 = [row["thermal"]["oc3_count"] for row in clock_samples
                   if row.get("thermal", {}).get("oc3_count") is not None]
        duration = scenario.get("phase_seconds",0)
        started = result.get("measurement_start_wall_ns")
        if started is not None and duration > 0:
            phase_start = started+int(index*duration*1e9)
            phase_end = phase_start+int(duration*1e9)
        else:
            phase_start = phase[0]["wall_ns"] if phase else 0
            phase_end = phase[-1]["wall_ns"] if phase else 0
            duration = (phase_end-phase_start)/1e9
        pairs = [at for at in written_at if phase_start <= at < phase_end]
        timing = {}
        measurement_method = result.get("measurement_method") or {}
        fully_traced = set(measurement_method.get("fully_traced_stages") or ())
        sampled_trace = measurement_method.get("stage_trace") == "sampled"
        for stage, stage_events in stages[name].items():
            if stage == "python_gc":
                stage_events = [event for event in stage_events
                                if phase_start <= event["start"]["wall_ns"] < phase_end]
                if not stage_events:
                    continue
            if stage in ("preview_delivery", "client_failure", "remote_transport_sample", "display_power_sample"):
                continue  # Delivery points measure rate and gaps, not CPU cost.
            sampled = any(event.get("intervals_sampled", sampled_trace and stage not in fully_traced
                                    and stage not in {"enrollment_request", "python_gc"}) for event in stage_events)
            timing[stage] = {"calls":None if sampled else len(stage_events),
                "items":None if sampled else sum(event["count"] for event in stage_events),
                "interval_samples":len(stage_events), "sampled_items":sum(event["count"] for event in stage_events),
                "intervals_sampled": sampled,
                "gpu_execution_ms": stats(event.get("gpu_execution_ms") for event in stage_events),
                "gpu_input_wait_ms": stats(event.get("gpu_input_wait_ms") for event in stage_events),
                "wall_ms":stats((event["end"]["wall_ns"]-event["start"]["wall_ns"])/1e6 for event in stage_events),
                "thread_cpu_ms":stats((event["end"]["thread_cpu_ns"]-event["start"]["thread_cpu_ns"])/1e6 for event in stage_events),
                "off_cpu_ms":stats(
                    ((event["end"]["wall_ns"]-event["start"]["wall_ns"])
                     -(event["end"]["thread_cpu_ns"]-event["start"]["thread_cpu_ns"]))/1e6
                    for event in stage_events
                )}
            if stage == "python_gc":
                timing[stage]["collections"] = [
                    {
                        "start_wall_ns": event["start"]["wall_ns"],
                        "wall_ms": (event["end"]["wall_ns"] - event["start"]["wall_ns"]) / 1e6,
                        **{key: event.get(key) for key in (
                            "work_id", "thread_name", "generation", "collected",
                            "uncollectable", "trigger_stack",
                        )},
                    }
                    for event in stage_events
                ]
            by_slot = stage_interval_stats_by_slot(stage_events)
            if by_slot:
                timing[stage]["by_slot"] = by_slot
            if stage == "exposure_decision":
                by_source = stage_interval_stats_by_exposure_metering_source(stage_events)
                if by_source:
                    timing[stage]["by_exposure_metering_source"] = by_source
            if stage in {"detector", "pose"}:
                gpu_events = [event for event in stage_events if "gpu_execution_ms" in event]
                timing[stage].update({
                    "gpu_sample_interval_samples": len(gpu_events),
                    "gpu_sample_wall_ms": stats(
                        (event["end"]["wall_ns"] - event["start"]["wall_ns"]) / 1e6
                        for event in gpu_events
                    ),
                    "gpu_sample_thread_cpu_ms": stats(
                        (event["end"]["thread_cpu_ns"] - event["start"]["thread_cpu_ns"]) / 1e6
                        for event in gpu_events
                    ),
                    "gpu_sample_process_cpu_ms": stats(
                        (event["end"]["process_cpu_ns"] - event["start"]["process_cpu_ns"]) / 1e6
                        for event in gpu_events
                    ),
                    "gpu_sample_other_thread_cpu_ms": stats(
                        (
                            (event["end"]["process_cpu_ns"] - event["start"]["process_cpu_ns"])
                            - (event["end"]["thread_cpu_ns"] - event["start"]["thread_cpu_ns"])
                        ) / 1e6
                        for event in gpu_events
                    ),
                    "gpu_completion_wait_wall_ms": stats(
                        (event.get("gpu_completion_wait") or {}).get("wall_ms")
                        for event in stage_events
                    ),
                    "gpu_completion_wait_thread_cpu_ms": stats(
                        (event.get("gpu_completion_wait") or {}).get("thread_cpu_ms")
                        for event in stage_events
                    ),
                    "gpu_completion_wait_off_cpu_ms": stats(
                        (event.get("gpu_completion_wait") or {}).get("off_cpu_ms")
                        for event in stage_events
                    ),
                    "gpu_completion_wait_runqueue_wait_ms": stats(
                        (event.get("gpu_completion_wait") or {}).get("runqueue_wait_ms")
                        for event in stage_events
                    ),
                    "gpu_completion_wait_voluntary_switches": stats(
                        (event.get("gpu_completion_wait") or {}).get(
                            "voluntary_context_switches"
                        )
                        for event in stage_events
                    ),
                    "gpu_completion_wait_involuntary_switches": stats(
                        (event.get("gpu_completion_wait") or {}).get(
                            "involuntary_context_switches"
                        )
                        for event in stage_events
                    ),
                    f"{stage}_voluntary_switches": stats(
                        event["end"].get("voluntary_context_switches", 0)
                        - event["start"].get("voluntary_context_switches", 0)
                        for event in stage_events
                        if "voluntary_context_switches" in event["start"]
                        and "voluntary_context_switches" in event["end"]
                    ),
                    f"{stage}_involuntary_switches": stats(
                        event["end"].get("involuntary_context_switches", 0)
                        - event["start"].get("involuntary_context_switches", 0)
                        for event in stage_events
                        if "involuntary_context_switches" in event["start"]
                        and "involuntary_context_switches" in event["end"]
                    ),
                    f"{stage}_off_cpu_ms": stats(
                        (
                            (event["end"]["wall_ns"] - event["start"]["wall_ns"])
                            - (
                                event["end"]["thread_cpu_ns"]
                                - event["start"]["thread_cpu_ns"]
                            )
                        ) / 1_000_000.0
                        for event in gpu_events
                    ),
                    f"{stage}_runqueue_wait_ms": stats(
                        (
                            event["end"]["sched_runqueue_wait_ns"]
                            - event["start"]["sched_runqueue_wait_ns"]
                        ) / 1_000_000.0
                        for event in gpu_events
                        if "sched_runqueue_wait_ns" in event["start"]
                        and "sched_runqueue_wait_ns" in event["end"]
                    ),
                })
                if stage == "detector":
                    for component in (
                        "preprocess", "inference", "postprocess", "output_copy", "rows_decode"
                    ):
                        timing[stage][f"detector_{component}_ms"] = stats(
                            (event.get("detector_breakdown_ms") or {}).get(component)
                            for event in stage_events
                        )
                        for metric in (
                            "thread_cpu_ms",
                            "off_cpu_ms",
                            "runqueue_wait_ms",
                            "voluntary_context_switches",
                            "involuntary_context_switches",
                        ):
                            timing[stage][f"detector_{component}_{metric}"] = stats(
                                (
                                    (event.get("detector_host_intervals") or {})
                                    .get(component, {})
                                    .get(metric)
                                )
                                for event in stage_events
                            )
                elif stage == "pose":
                    for component in ("preprocess", "inference", "postprocess"):
                        timing[stage][f"pose_{component}_ms"] = stats(
                            (event.get("pose_breakdown_ms") or {}).get(component)
                            for event in stage_events
                        )
        client_failures = ({client:sum(event.get("client") == client for event in stages[name]["client_failure"]
                           if phase_start <= event["end"]["wall_ns"] < phase_end)
                           for client in client_names}
                           if result.get("client_failure_trace") else None)
        display_samples = [event["display_power"] for event in stages[name]["display_power_sample"]
                           if phase_start <= event["end"]["wall_ns"] < phase_end]
        checks = {"detector":bool(timing.get("detector",{}).get("items"))}
        inference_usable = {}
        capture_paths = {}
        signal_rows = [row for row in status_samples if row["phase"] == name] if status_samples else phase
        for slot in ("A", "B"):
            signals = [(row.get("streams", {}).get(slot, {}).get("detector_signal") or {}).get("usable")
                       for row in signal_rows]
            known = [value for value in signals if isinstance(value, bool)]
            inference_usable[slot] = {
                "known": bool(known), "usable_samples": sum(known),
                "disabled_samples": len(known) - sum(known),
            }
            if known:
                checks[f"inference_enabled_{slot}"] = all(known)

            path_rows = []
            for row in signal_rows:
                info = (
                    row.get("streams", {})
                    .get(slot, {})
                    .get("capture_health", {})
                    .get("capture_info")
                    or {}
                )
                requested = info.get("native_yuyv_requested")
                active = info.get("native_yuyv_active")
                if isinstance(requested, bool):
                    path_rows.append((requested, active if isinstance(active, bool) else None))
            requested_rows = [active for requested, active in path_rows if requested]
            capture_paths[slot] = {
                "known": bool(path_rows),
                "native_yuyv_requested_samples": len(requested_rows),
                "native_yuyv_active_samples": sum(active is True for active in requested_rows),
                "native_yuyv_fallback_samples": sum(active is False for active in requested_rows),
                "native_yuyv_unknown_samples": sum(active is None for active in requested_rows),
            }
            if requested_rows:
                checks[f"native_yuyv_{slot}"] = all(active is True for active in requested_rows)
        passage = [row.get("passage") or {} for row in phase]
        inferences = [row["inference_total"] for row in passage if row.get("inference_total") is not None]
        inference_count = max(inferences)-min(inferences) if inferences else None
        if "passage" not in ablations:
            checks["passage"] = inference_count is not None and inference_count > 0
        deliveries = defaultdict(list)
        for event in stages[name]["preview_delivery"]:
            if phase_start <= event["end"]["wall_ns"] < phase_end:
                deliveries[event["slot"],event["viewer"]].append(event)
        preview = {}
        for slot, count in (() if "preview" in ablations else (
                            ("A", definition.get("viewers", 0)),
                            ("B", definition.get("viewers", 0)),
                            ("TERMINAL", definition.get("lcd_viewers", 0)))):
            for viewer in range(count):
                packets = sorted(deliveries[slot,viewer],key=lambda event:event["end"]["wall_ns"])
                times = [phase_start]+[event["end"]["wall_ns"] for event in packets]+[phase_end]
                amount = sum(event["bytes"] for event in packets)
                frame_count = sum(max(1, int(event.get("count") or 1)) for event in packets)
                key = f"{slot}_{viewer}"
                known = bool(result.get("viewer_delivery_trace"))
                preview[key] = {"known":known,"frames":frame_count if known else None,
                    "packets":len(packets) if known else None,
                    "fps":frame_count/duration if known and duration > 0 else None,
                    "bytes":amount if known else None,
                    "mbps":amount*8/duration/1e6 if known and duration > 0 else None,
                    "gap_ms":stats((b-a)/1e6 for a,b in zip(times,times[1:])) if known else stats([]),
                    "source_age_ms":stats(event.get("source_age_ms") for event in packets)}
                if known:
                    checks[f"preview_{key}"] = bool(packets)
        for slot in ("A","B"):
            checks[f"camera_{slot}"] = bool(phase) and all(
                row.get("streams",{}).get(slot,{}).get("processed",{}).get("current_2s",0) > 0 for row in phase)
        checks["engine_owner"] = bool(phase) and all(
            row.get("status_run_id") == result.get("run_id") and result.get("run_id") for row in phase)
        if "recording" not in ablations:
            checks["recording"] = bool(phase) and all(
                (row.get("recorder") or {}).get("health_allowed") and
                (row.get("recorder") or {}).get("effective_fps",0) > 0 for row in phase)
            checks["recording"] = checks["recording"] and bool(pairs)
        expected_recording_mode = definition.get("recording_mode")
        recording_workload = None
        if expected_recording_mode is not None and "recording" not in ablations:
            recording_samples = (
                [row for row in status_samples if row.get("phase") == name]
                if status_samples else phase
            )
            recording_workload = recording_mode_coverage(
                recording_samples,
                str(expected_recording_mode),
                phase_start_ns=phase_start,
            )
            checks["recording_workload"] = bool(recording_workload["covered"])
        if definition.get("people",0):
            checks["pose"] = bool(timing.get("pose",{}).get("items"))
        if definition["faces"]:
            checks.update({stage:bool(timing.get(stage,{}).get("items")) for stage in ("face_id","pad")})
        crop_events = stages[name].get("face_crop", [])
        crop_intervals_sampled = bool(
            sampled_trace and "face_crop" not in fully_traced
        )
        known_crop_results = bool(crop_events) and all("usable_crop" in row for row in crop_events)
        usable_crops = (
            sum(int(row["usable_crop"]) for row in crop_events)
            if known_crop_results else None
        )
        crop_attempts = sum(int(row.get("count", 1)) for row in crop_events)
        pad_items = timing.get("pad", {}).get("items", 0)
        identity_items = timing.get("face_id", {}).get("items", 0)
        recognition_tracks: dict[tuple[str, int, int | None], dict] = {}
        retired_tracks: dict[tuple[str, int, int | None], dict] = {}
        queue_ages: list[float] = []
        unadmitted_ages: list[float] = []
        for status_row in status_samples:
            if status_row["phase"] != name:
                continue
            for slot, stream in status_row.get("streams", {}).items():
                progress = stream.get("recognition_progress") or {}
                age = progress.get("oldest_queue_age_ms")
                if isinstance(age, (int, float)):
                    queue_ages.append(float(age))
                age = progress.get("oldest_unadmitted_age_ms")
                if isinstance(age, (int, float)):
                    unadmitted_ages.append(float(age))
                for track in progress.get("tracks") or ():
                    track_id = track.get("track_id")
                    if not isinstance(track_id, int):
                        continue
                    key = (slot, track_id, track.get("first_seen_frame_index"))
                    saved = recognition_tracks.setdefault(key, {})
                    for field in (
                        "first_seen_frame_index", "first_eligible_frame_index",
                        "first_admitted_frame_index", "pad_frame_index",
                        "match_frame_index",
                    ):
                        if saved.get(field) is None and track.get(field) is not None:
                            saved[field] = track[field]
                    saved["is_known"] = bool(saved.get("is_known") or track.get("is_known"))
                    saved["admission_rejections"] = max(
                        int(saved.get("admission_rejections") or 0),
                        int(track.get("admission_rejections") or 0),
                    )
                    saved["queue_evictions"] = max(
                        int(saved.get("queue_evictions") or 0),
                        int(track.get("queue_evictions") or 0),
                    )
                    work_age = track.get("face_work_age_ms")
                    if isinstance(work_age, (int, float)):
                        saved["max_face_work_age_ms"] = max(
                            float(saved.get("max_face_work_age_ms") or 0.0),
                            float(work_age),
                        )
                for retired in progress.get("recent_retirements") or ():
                    track_id = retired.get("track_id")
                    if not isinstance(track_id, int):
                        continue
                    retirement_key = (
                        slot,
                        track_id,
                        retired.get("first_seen_frame_index"),
                        retired.get("retired_at_ms"),
                    )
                    if retirement_phase.get(retirement_key) == name:
                        retired_tracks[
                            (slot, track_id, retired.get("first_seen_frame_index"))
                        ] = retired
        for key, retired in retired_tracks.items():
            saved = recognition_tracks.setdefault(key, {})
            for field in (
                "first_seen_frame_index", "first_eligible_frame_index",
                "first_admitted_frame_index", "pad_frame_index", "match_frame_index",
            ):
                if saved.get(field) is None and retired.get(field) is not None:
                    saved[field] = retired[field]
            saved["is_known"] = bool(saved.get("is_known") or retired.get("confirmed"))
            saved["admission_rejections"] = max(
                int(saved.get("admission_rejections") or 0),
                int(retired.get("admission_rejections") or 0),
            )
            saved["queue_evictions"] = max(
                int(saved.get("queue_evictions") or 0),
                int(retired.get("queue_evictions") or 0),
            )
        eligible = [track for track in recognition_tracks.values()
                    if track.get("first_eligible_frame_index") is not None]
        admitted = [track for track in recognition_tracks.values()
                    if track.get("first_admitted_frame_index") is not None]
        recognition_progress = {
            "tracks_observed": len(recognition_tracks),
            "eligible_tracks": len(eligible),
            "admitted_tracks": len(admitted),
            "eligible_without_admission": sum(
                track.get("first_admitted_frame_index") is None for track in eligible
            ),
            "pad_completed_tracks": sum(
                track.get("pad_frame_index") is not None for track in recognition_tracks.values()
            ),
            "identity_completed_tracks": sum(
                track.get("match_frame_index") is not None for track in recognition_tracks.values()
            ),
            "confirmed_tracks": sum(
                bool(track.get("is_known")) for track in recognition_tracks.values()
            ),
            "tracks_with_admission_rejection": sum(
                int(track.get("admission_rejections") or 0) > 0
                for track in recognition_tracks.values()
            ),
            "tracks_evicted_from_queue": sum(
                int(track.get("queue_evictions") or 0) > 0
                for track in recognition_tracks.values()
            ),
            "oldest_queue_age_ms": stats(queue_ages),
            "oldest_unadmitted_age_ms": stats(unadmitted_ages),
            "max_track_work_age_ms": stats(
                track.get("max_face_work_age_ms")
                for track in recognition_tracks.values()
            ),
            "recent_retirements_observed": len(retired_tracks),
            "retirements_with_pending_work": sum(
                bool(track.get("pending_pad") or track.get("pending_id"))
                for track in retired_tracks.values()
            ),
            "limits": (
                "This measures queue lifecycle and service, not identity accuracy. "
                "Milestone frame indexes are track-lifetime values for tracks observed "
                "during this phase. Confirmed tracks correctly stop requesting new face embeddings."
            ),
        }
        enrollment_work = enrollment_work_summary(
            stages[name].get("enrollment_request", []),
            name,
        )
        expected_enrollment = (
            ((result.get("expected_enrollment_work") or {}).get("by_phase") or {})
            .get(name)
        )
        if expected_enrollment is not None:
            enrollment_work["expected_requests"] = int(
                expected_enrollment.get("requests") or 0
            )
            enrollment_work["expected_images"] = int(
                expected_enrollment.get("images") or 0
            )
        if definition["enrollment_images"]:
            if expected_enrollment is None:
                checks["enrollment"] = bool(
                    enrollment_work["requests_succeeded_in_phase"]
                )
            else:
                checks["enrollment"] = (
                    enrollment_work["requests_started"]
                    == enrollment_work["expected_requests"]
                    and enrollment_work["requests_succeeded"]
                    == enrollment_work["expected_requests"]
                    and enrollment_work["successful_images"]
                    == enrollment_work["expected_images"]
                )
        for key, value in checks.items():
            if not value:
                missing.append(f"{name}: {key} did not complete")
        status_fps = {slot:stats(row.get("streams",{}).get(slot,{}).get("processed",{}).get("current_2s")
                                for row in phase) for slot in ("A", "B")}
        throughput = {}
        for slot in ("A", "B"):
            measured = counted_throughput(status_samples or resources, slot, phase_start, phase_end, result.get("run_id"))
            measured["basis"] = "completed_counter_delta" if measured["fps"] is not None else "published_rolling_rate"
            if measured["fps"] is None:
                measured["fps"] = status_fps[slot]["mean"]
            throughput[slot] = measured
        for slot in ("A", "B"):
            missing_before = counter_delta(phase, slot, "capture_sequence_missing_total")
            replaced = counter_delta(phase, slot, "replacements")
            ring_full = counter_delta(phase, slot, "ring_no_free_slots")
            if ring_full is None:
                missing.append(f"{name}: camera {slot} unpublished ring-frame loss unverified")
            elif ring_full > 0:
                capacity_limits.append(f"{name}: camera {slot} discarded {ring_full} frames with no free ring slot")
            if missing_before is None:
                missing.append(f"{name}: camera {slot} capture sequence loss unverified")
            elif missing_before > 0:
                capacity_limits.append(f"{name}: camera {slot} missed {missing_before} child frames")
            if replaced is None:
                missing.append(f"{name}: camera {slot} scheduler replacement loss unverified")
            elif replaced > 0:
                capacity_limits.append(f"{name}: camera {slot} replaced {replaced} scheduler frames")
        from .diagnostics import anomaly_snapshots, frame_budget_summary, vmstat_stall_delta
        emc_stats = stats(row.get("emc_percent") for row in clock_samples)
        vmstat_delta = vmstat_stall_delta(clock_samples)
        oc3_delta = (oc3[-1] - oc3[0]) if len(oc3) >= 2 else 0
        origin_ns = int(resources[0]["wall_ns"]) if resources else 0
        phase_stage_events = [ev for ev_list in stages[name].values() for ev in ev_list]
        budget = frame_budget_summary(
            timing,
            batch_events,
            vmstat_delta=vmstat_delta,
            oc3_delta=oc3_delta,
            emc_p95=emc_stats.get("p95"),
        )
        anomalies = anomaly_snapshots(
            name,
            phase_stage_events,
            resources,
            status_samples,
            origin_ns=origin_ns,
            limit=3,
        )
        phases[name] = {"requested":definition,"coverage":checks, "throughput":throughput,
            "capture_paths": capture_paths,
            "recording_workload": recording_workload,
            "enrollment_work": enrollment_work,
            "face_work": {
                "usable_crop_attempts":None if crop_intervals_sampled else usable_crops,
                "total_crop_attempts":None if crop_intervals_sampled else crop_attempts,
                "crop_interval_samples":len(crop_events) if crop_intervals_sampled else None,
                "usable_crop_samples":usable_crops if crop_intervals_sampled else None,
                "pad_items":pad_items,
                "face_id_items":identity_items,
                "models_active":bool(not definition["faces"] or (pad_items and identity_items)),
                "limits":"PAD/face-ID apply to unknown tracks until lock, not every face crop. Sampled crop intervals are diagnostics, not total crop counts. Aggregate model counts alone do not prove per-track acquisition progress or identity retention.",
            },
            "recognition_progress": recognition_progress,
            "frame_links": {
                "batch_calls": len(batch_events) if batch_events else None,
                "dispatched_frame_keys": len(frame_keys) if batch_events else None,
                "preview_received_frame_keys": len(frame_keys & preview_frame_keys) if batch_events and preview_frame_keys else None,
                "recorded_frame_keys": len(frame_keys & recorded_frame_keys) if batch_events and recorded_frame_keys else None,
                "recorded_dispatches": len({event.get('dispatch_id') for event in batch_events} & recorded_dispatches) if batch_events and recorded_dispatches else None,
                "completed_recorded_frame_keys": len(frame_keys & completed_recorded_frame_keys) if batch_events and completed_recorded_frame_keys else None,
                "completed_recorded_dispatches": len({event.get('dispatch_id') for event in batch_events} & completed_recorded_dispatches) if batch_events and completed_recorded_dispatches else None,
                "limits": "Engine-facing frame IDs, not every physical exposure. Unique output IDs can arrive in later phases. recorded_* means a recorder timing row plus non-empty paired media. completed_recorded_* additionally requires a complete manifest and recording.complete sentinel written after the writer drained and media handles closed. This proves completed-session membership, not a per-frame fsync timestamp. Recording deliberately selects a lower cadence; absence is not automatically loss.",
            },
            "preview":preview,
            "display_power": {
                "samples": len(display_samples),
                "on_samples": sum(sample.get("on") is True for sample in display_samples),
                "off_samples": sum(sample.get("on") is False for sample in display_samples),
                "unknown_samples": sum(type(sample.get("on")) is not bool for sample in display_samples),
                "modes": dict(Counter(sample.get("mode", "unknown") for sample in display_samples)),
            },
            "client_failures":client_failures,
            "sampler_cpu_ms":stats((row.get("sampler_cost_previous") or {}).get("thread_cpu_ms") for row in phase),
            "sampler_wall_ms":stats((row.get("sampler_cost_previous") or {}).get("wall_ms") for row in phase),
            "status_sampler_cpu_ms":stats((row.get("status_sampler_cost_previous") or {}).get("thread_cpu_ms") for row in status_samples if row["phase"] == name),
            "status_sampler_wall_ms":stats((row.get("status_sampler_cost_previous") or {}).get("wall_ms") for row in status_samples if row["phase"] == name),
            "process_cpu_percent_one_core":process_cpu_summary(
                clock_samples
            ),
            "service_cgroup_resources":service_cgroup_summary(clock_samples),
            "remote_transport":remote_transport_summary(
                stages[name].get("remote_transport_sample", [])
            ),
            "recording_prepare_current_2s_ms":stats(
                row.get("global_stages",{}).get("recording_prepare_ms",{}).get("current_2s")
                for row in clock_samples
            ),
            "recording_publish_current_2s_ms":stats(
                row.get("global_stages",{}).get("recording_publish_ms",{}).get("current_2s")
                for row in clock_samples
            ),
            "passage_inferences":inference_count,
            "passage_worker_lag_ms":stats(row.get("worker",{}).get("lag_ms",{}).get("current_2s") for row in passage),
            "cpu_percent":stats(row["cpu_percent"] for row in phase),
            "gpu_percent":stats(row["gpu_percent"] for row in phase),
            "emc_percent":emc_stats,
            "vmstat_stalls":vmstat_delta,
            "frame_budget":budget,
            "anomalies":anomalies,
            "cpu_clock_khz":stats(row.get("clocks", {}).get("cpu_clock_khz") for row in clock_samples),
            "cpu_max_steps_khz":sorted({row["clocks"]["cpu_max_khz"] for row in clock_samples
                                       if row.get("clocks", {}).get("cpu_max_khz") is not None}),
            "gpu_clock_steps_hz":gpu_steps,
            "emc_clock_steps_hz":sorted({row["clocks"]["emc_clock_hz"] for row in clock_samples
                                         if row.get("clocks", {}).get("emc_clock_hz") is not None}),
            "cpu_temp_c":stats(row.get("thermal", {}).get("cpu_temp_c") for row in clock_samples),
            "gpu_temp_c":stats(row.get("thermal", {}).get("gpu_temp_c") for row in clock_samples),
            "oc3_counter": {"first":oc3[0], "last":oc3[-1]} if oc3 else None,
            "board_power_w":stats(row.get("power",{}).get("board_power_w") for row in phase),
            "memory_used_mib":stats(row["memory"]["memory_used_bytes"]/1024**2 for row in phase),
            "processed_fps":status_fps,
            "inference_usable":inference_usable,
            "capture_fps":{slot:stats(row.get("streams",{}).get(slot,{}).get("capture_health",{}).get("capture_freshness",{}).get("current_delivered_fps") for row in phase) for slot in ("A","B")},
            "unique_frame_fps":{slot:stats(row.get("streams",{}).get(slot,{}).get("capture_health",{}).get("capture_freshness",{}).get("current_unique_fps") for row in phase) for slot in ("A","B")},
            "prepared_fps":{slot:stats(row.get("streams",{}).get(slot,{}).get("capture_health",{}).get("capture",{}).get("current_2s") for row in phase) for slot in ("A","B")},
            "capture_ring_full_frames":{slot:counter_delta(phase, slot, "ring_no_free_slots") for slot in ("A","B")},
            "capture_missing_sequences":{slot:counter_delta(phase, slot, "capture_sequence_missing_total") for slot in ("A","B")},
            "scheduler_replaced_frames":{slot:counter_delta(phase, slot, "replacements") for slot in ("A","B")},
            "detector_prepare_ms":{slot:stats(row.get("streams",{}).get(slot,{}).get("capture_health",{}).get("capture_stages",{}).get("detector_prepare_ms",{}).get("current_2s") for row in phase) for slot in ("A","B")},
            "capture_process_cpu_ms_per_frame":{slot:stats(row.get("streams",{}).get(slot,{}).get("capture_health",{}).get("capture_cpu",{}).get("all_threads_ms") for row in phase) for slot in ("A","B")},
            "capture_read_wall_ms":{slot:stats(row.get("streams",{}).get(slot,{}).get("capture_health",{}).get("capture_stages",{}).get("read_ms",{}).get("current_2s") for row in phase) for slot in ("A","B")},
            "frame_age_ms":{slot:stats(row.get("streams",{}).get(slot,{}).get("capture_health",{}).get("latest_frame_age_ms") for row in phase) for slot in ("A","B")},
            "recording_target_fps":stats((row.get("recorder") or {}).get("effective_fps") for row in phase),
            "recording_written_pairs":len(pairs),
            "recording_written_fps":len(pairs)/duration if duration > 0 else None,
            "recording_pair_gap_ms":stats((b-a)/1e6 for a,b in zip(pairs,pairs[1:])),
            "recording_stop_reasons":sorted({reason for row in phase for reason in (row.get("recorder") or {}).get("health_reasons",[])}),
            "stages":timing}
    counts = result["counts"]
    expected_enrollment_work = result.get("expected_enrollment_work")
    if isinstance(expected_enrollment_work, dict):
        expected_images = int(expected_enrollment_work.get("images") or 0)
        requested_images = int(counts.get("enrollment_requested") or 0)
        completed_images = int(counts.get("enrollment_completed") or 0)
        if requested_images != expected_images:
            missing.append(
                "Enrollment: issued "
                f"{requested_images}/{expected_images} scheduled image requests"
            )
        if completed_images != expected_images:
            missing.append(
                "Enrollment: completed "
                f"{completed_images}/{expected_images} scheduled images"
            )
    required = ["passage_submit","http_status","http_attendance"]
    if any(p["faces"] for p in scenario["phases"]):required.append("attendance_events")
    if any(p.get("viewers",0) for p in scenario["phases"]):required.extend(("preview_frames_A","preview_frames_B"))
    if any(p.get("lcd_viewers",0) for p in scenario["phases"]):required.append("preview_frames_TERMINAL")
    for stage in required:
        if not counts.get(stage):
            missing.append(f"{stage}: no executed work")
    recorder = result.get("recorder") or {}
    if dropped_pairs:
        missing.append(f"Recording: {dropped_pairs} dropped pair(s)")
    if not any((video.parent/"camera_b.mp4").is_file() and video.stat().st_size and
               (video.parent/"camera_b.mp4").stat().st_size for video in (root/"recordings").glob("*/camera_a.mp4")):
        missing.append("Recording: no saved camera pair")
    if result.get("error"):
        missing.append(result["error"])
    if not counts.get("completed_runs"):
        missing.append("Benchmark did not finish")
    if counts.get("trace_drops"):
        missing.append("Stage trace dropped events")
    restored = json.loads((root/"services.json").read_text()).get("restored")
    if not restored:
        missing.append("Pilot service restoration is unconfirmed")
    loaded_fps_met = all(
        phase_name in phases and all(
            (phases[phase_name]["throughput"][slot]["fps"] or 0) >= 30.0
            for slot in ("A", "B")
        )
        for phase_name in ("normal", "busy", "overload")
    )
    strict_missing = missing + capacity_limits
    client_failures_outside_measured_phases = None
    if result.get("client_failure_trace"):
        measured_start = result.get("measurement_start_wall_ns")
        phase_seconds = float(scenario.get("phase_seconds") or 0.0)
        measured_end = (
            None
            if measured_start is None or phase_seconds <= 0.0
            else int(measured_start + len(scenario["phases"]) * phase_seconds * 1e9)
        )
        outside = [
            event for event in events
            if event.get("stage") == "client_failure"
            and (
                measured_start is None
                or measured_end is None
                or not (measured_start <= event["end"]["wall_ns"] < measured_end)
            )
        ]
        client_failures_outside_measured_phases = {
            "total": len(outside),
            "by_client": {
                client: sum(event.get("client") == client for event in outside)
                for client in client_names
            },
            "by_error": dict(sorted(Counter(str(event.get("error") or "unknown") for event in outside).items())),
            "by_phase_label": dict(sorted(Counter(str(event.get("phase") or "unknown") for event in outside).items())),
            "scope": "Client failures outside scored phase windows (normally startup/warmup or teardown). They are kept separate from per-phase client_failures and do not imply measured-phase instability.",
        }
    summary = {"run":str(root.resolve()),"purpose":"compute","scope":result["scope"],"scenario_sha256":result["scenario_sha256"],
        "scenario_timing": {
            "warmup_seconds": scenario.get("warmup_seconds"),
            "phase_seconds": scenario.get("phase_seconds"),
            "phase_names": [phase["name"] for phase in scenario["phases"]],
        },
        "sampling_schema_version":result.get("sampling_schema_version",2 if status_samples else 1),
        "coverage_complete":not strict_missing,
        "workload_complete":not missing,
        "missing_work":strict_missing,
        "capacity_limits":capacity_limits,
        "error":result.get("error"),
        "services_restored":restored,
        "loaded_30fps_met":loaded_fps_met,
        "compute_target_met":not strict_missing and loaded_fps_met,
        "semantic_replacements":result["semantic_replacements"],"omitted":result["omitted"],
        "added_costs":result["added_costs"], "measurement_method":result.get("measurement_method"),
        "ablations":result.get("ablations") or [],
        "probes":result.get("probes") or [],
        "expected_enrollment_work":expected_enrollment_work,
        "counts":counts,"recorder_error":recorder.get("last_error"),
        "recorder_io_probe":result.get("recorder_io_probe"),
        "settings":result.get("settings"),"recording_policy":_recording_policy(root),
        "resolved_settings":result.get("resolved_settings"),
        "viewer_delivery_trace":bool(result.get("viewer_delivery_trace")),
        "client_failure_trace":bool(result.get("client_failure_trace")),
        "client_failures_outside_measured_phases":client_failures_outside_measured_phases,
        "recorder_io_timing_requested":bool(result.get("recorder_io_timing_requested")),
        "allow_oc3_fallback":result.get("allow_oc3_fallback"),
        "service_settings":result.get("service_settings"),
        "software":result.get("software"),"provenance":result.get("provenance"),
        "sampling_gap_ms":stats((b["wall_ns"]-a["wall_ns"])/1e6 for a,b in zip(resources,resources[1:])),
        "sampler_cpu_ms":stats((row.get("sampler_cost_previous") or {}).get("thread_cpu_ms") for row in resources),
        "sampler_wall_ms":stats((row.get("sampler_cost_previous") or {}).get("wall_ms") for row in resources),
        "status_sampler_cpu_ms":stats((row.get("status_sampler_cost_previous") or {}).get("thread_cpu_ms") for row in status_samples),
        "status_sampler_wall_ms":stats((row.get("status_sampler_cost_previous") or {}).get("wall_ms") for row in status_samples),
        "status_sample_count":len(status_samples),
        "recording_written_pairs":len(written_at),"recording_dropped_pairs":dropped_pairs,
        "recording_queue_pressure":{
            "sessions": recording_queue_sessions,
            "unknown_sessions": recording_queue_unknown_sessions,
            "max_fill_ratio": (
                max(
                    row["high_watermark"] / row["capacity"]
                    for row in recording_queue_sessions
                    if row["capacity"] > 0
                )
                if any(row["capacity"] > 0 for row in recording_queue_sessions)
                else None
            ),
            "full_events": sum(row["full_events"] for row in recording_queue_sessions),
        },
        "recording_complete_sessions":recording_complete_sessions,
        "recording_unsealed_sessions":recording_unsealed_sessions,
        "recording_failures":recording_failures,
        "phases":phases}
    return summary, resources, events


def benchmark_overview(summary: dict) -> str:
    """Give the saved measurement a readable front page, not another estimate."""
    target_met = summary.get("compute_target_met")
    if summary.get("error"):
        status, kind, explanation = (
            "Run stopped", "fail", str(summary["error"])
        )
    elif target_met is True:
        status, kind, explanation = (
            "Capacity target met", "pass",
            "The workload, frame coverage and loaded processing target all passed."
        )
    elif target_met is False:
        status, kind, explanation = (
            "Capacity target not met", "fail",
            "Check processing speed and frame losses below. Finished work alone is not a capacity pass."
        )
    else:
        status, kind, explanation = (
            "Capacity result unknown", "unknown",
            "The saved measurements do not establish a pass or fail."
        )

    def state(value: object, yes: str, no: str) -> str:
        return yes if value is True else no if value is False else "Unknown"

    def metric(label: str, value: object, explanation: str) -> str:
        return (
            '<div class="metric">'
            f'<span>{html.escape(label)}</span><strong>{html.escape(str(value))}</strong>'
            f'<small>{html.escape(explanation)}</small></div>'
        )

    completed = (summary.get("counts") or {}).get("enrollment_completed")
    expected = (summary.get("expected_enrollment_work") or {}).get("images")
    metrics = [
        metric("Requested work", state(summary.get("workload_complete"), "Complete", "Incomplete"),
               "Did the requested test work finish?"),
        metric("Camera frame coverage", state(summary.get("coverage_complete"), "Complete", "Loss observed"),
               "Missing or replaced camera frames"),
        metric("Enrollment images", f'{completed if completed is not None else "?"} / {expected if expected is not None else "?"}',
               "Processed / requested"),
        metric("Recording drops", summary.get("recording_dropped_pairs") if summary.get("recording_dropped_pairs") is not None else "Unknown",
               "Recorder losses; camera frame losses are separate"),
        metric("Pilot services", state(summary.get("services_restored"), "Restored", "Not restored"),
               "Service state after the test"),
    ]
    phase_rows = []
    phases = summary.get("phases") or {}
    for name, phase in phases.items():
        requested = phase.get("requested") or {}
        people, faces = requested.get("people", "?"), requested.get("faces", "?")
        viewers = requested.get("viewers", "?")
        demand = f'{people} people and {faces} faces per camera; {viewers} viewers'
        requests = requested.get("enrollment_requests", 0)
        if requests:
            demand += f'; {requests} enrollment requests of {requested.get("enrollment_images", "?")} images'
        bar_rows = []
        for slot in ("A", "B"):
            fps = (phase.get("throughput") or {}).get(slot, {}).get("fps")
            if not isinstance(fps, (int, float)):
                bar_rows.append(f'<div class="rate-line"><span>Camera {slot}</span><span>Not measured</span></div>')
                continue
            percentage = max(0.0, min(100.0, fps / 35 * 100))
            tone = "low" if fps < 27 else "near" if fps < 30 else "good"
            bar_rows.append(
                f'<div class="rate-line"><span>Camera {slot}</span>'
                f'<div class="rate-track" role="img" aria-label="Camera {slot}: {fps:.2f} FPS, target 30">'
                f'<div class="rate-fill {tone}" style="width:{percentage:.2f}%"></div>'
                '<div class="rate-target"></div></div>'
                f'<strong>{fps:.2f} FPS</strong></div>'
            )
        phase_rows.append(
            f'<div class="phase-row"><div class="phase-head"><strong>{html.escape(name.replace("_", " ").title())}</strong>'
            f'<small>{html.escape(demand)}</small></div>{"".join(bar_rows)}</div>'
        )

    extra = ""
    if len(phases) == 1:
        phase = next(iter(phases.values()))
        model = (phase.get("stages") or {}).get("model_batch", {})
        model_ms = (model.get("wall_ms") or {}).get("mean")
        if model_ms is not None:
            extra += metric("Model batch call", f"{model_ms:.1f} ms", "Average elapsed time per model batch; not GPU-only time")
        services = phase.get("service_cgroup_resources") or []
        for service in services:
            if service.get("service") == "recorder" or service.get("role") == "recorder":
                cpu = (service.get("cpu_percent_one_core") or {}).get("mean")
                if cpu is not None:
                    extra += metric("Recorder CPU", f"{cpu:.0f}%", "100% means one CPU core; not total system usage")
                break
        if extra:
            extra = '<h2>Where time and CPU are spent</h2><div class="metrics">' + extra + '</div>'
        misses = summary.get("missing_work") or []
        if misses:
            extra += (
                '<h2>Why frame coverage failed</h2><p>These are camera processing losses, '
                'not necessarily dropped video recordings:</p><ul>'
                + ''.join(f'<li>{html.escape(str(item))}</li>' for item in misses)
                + '</ul>'
            )

    return (
        f'<div class="result {kind}"><span class="eyebrow">RUN RESULT</span>'
        f'<h2>{html.escape(status)}</h2><p>{html.escape(explanation)}</p></div>'
        '<div class="metrics">' + ''.join(metrics) + '</div>'
        '<h2>Processing speed</h2>'
        '<p>Longer bars mean more processed frames per second. The white line is the <b>30 FPS target</b>.'
        ' Both cameras have their own measurements.</p>'
        + ''.join(phase_rows)
        + '<p class="guide">These results use synthetic people and faces. FPS includes benchmark overhead; '
        'this is not an accuracy test or a prediction for every real classroom.</p>'
        + extra
    )


def brief_run(summary: dict) -> dict:
    """Bounded decision evidence for agents; no raw trace or media required."""
    phases = {}
    for name, phase in (summary.get("phases") or {}).items():
        requested = phase.get("requested") or {}
        throughput = phase.get("throughput") or {}
        stages = phase.get("stages") or {}
        model = stages.get("model_batch") or {}
        services = phase.get("service_cgroup_resources") or []
        recorder = next((service for service in services if service.get("service") == "recorder"), {})
        stage_costs = [
            {
                "stage": stage,
                "caller_cpu_ms": (values.get("thread_cpu_ms") or {}).get("mean"),
                "wall_ms": (values.get("wall_ms") or {}).get("mean"),
                "calls": values.get("calls"),
                "interval_samples": values.get("interval_samples"),
            }
            for stage, values in stages.items()
            if stage not in {"model_batch", "enrollment_request", "python_gc"}
        ]
        def top_stages(metric: str) -> list[dict]:
            measured = [row for row in stage_costs if isinstance(row[metric], (int, float))]
            return sorted(measured, key=lambda row: row[metric], reverse=True)[:3]

        fully_traced_cpu = [
            {
                "stage": stage,
                "caller_cpu_ms_in_phase": values["thread_cpu_ms"]["mean"] * values["calls"],
                "calls": values["calls"],
            }
            for stage, values in stages.items()
            if isinstance(values.get("calls"), int)
            and values["calls"] > 0
            and values.get("interval_samples") == values["calls"]
            and (values.get("thread_cpu_ms") or {}).get("samples") == values["calls"]
            and isinstance((values.get("thread_cpu_ms") or {}).get("mean"), (int, float))
        ]

        service_costs = [
            {"service": row.get("service"), "cpu_percent_one_core": (row.get("cpu_percent_one_core") or {}).get("mean")}
            for row in services
            if isinstance((row.get("cpu_percent_one_core") or {}).get("mean"), (int, float))
        ]
        process_costs = [
            {
                "role": row.get("role") or row.get("process"),
                "cpu_percent_one_core": (row.get("cpu_percent_one_core") or {}).get("mean"),
                "samples": (row.get("cpu_percent_one_core") or {}).get("samples"),
            }
            for row in (phase.get("process_cpu_percent_one_core") or [])
            if isinstance((row.get("cpu_percent_one_core") or {}).get("mean"), (int, float))
        ]
        previews = phase.get("preview") or {}
        viewer_fps = [stream.get("fps") for stream in previews.values()
                      if isinstance(stream, dict) and isinstance(stream.get("fps"), (int, float))]
        client_failures = phase.get("client_failures") or {}
        raw_budget = phase.get("frame_budget")
        compact_budget = None
        if isinstance(raw_budget, dict):
            compact_budget = {
                key: raw_budget.get(key)
                for key in (
                    "budget_ms", "model_batch_p50_ms", "model_batch_p95_ms",
                    "over_budget_pct", "headroom_p95_ms", "bottleneck_hint",
                )
            }
            if name in {"busy", "overload"} or (raw_budget.get("over_budget_pct") or 0) > 0:
                compact_budget["stage_p50_p95_ms"] = {
                    lane["stage"]: [lane.get("wall_p50_ms"), lane.get("wall_p95_ms")]
                    for lane in (raw_budget.get("stage_lanes") or [])
                    if isinstance(lane, dict) and lane.get("stage")
                }
        compact_anomalies = [
            {
                "kind": item.get("kind"),
                "t_rel_s": item.get("t_rel_s"),
                "wall_ms": item.get("wall_ms"),
                "top_stage": (item.get("concurrent_stages") or [{}])[0].get("stage"),
                "emc_percent": (item.get("device") or {}).get("emc_percent"),
            }
            for item in (phase.get("anomalies") or [])
        ]
        phases[name] = {
            "people_per_camera": requested.get("people"),
            "faces_per_camera": requested.get("faces"),
            "viewers": requested.get("viewers"),
            "fps": {slot: (throughput.get(slot) or {}).get("fps") for slot in ("A", "B")},
            "model_batch_mean_wall_ms": (model.get("wall_ms") or {}).get("mean"),
            "model_batch_p95_wall_ms": (model.get("wall_ms") or {}).get("p95"),
            "recorder_cpu_percent_one_core": (recorder.get("cpu_percent_one_core") or {}).get("mean"),
            "top_stage_caller_cpu_per_call": top_stages("caller_cpu_ms"),
            "top_stage_wall_per_call": top_stages("wall_ms"),
            "top_fully_traced_stage_caller_cpu_in_phase": sorted(
                fully_traced_cpu,
                key=lambda row: row["caller_cpu_ms_in_phase"], reverse=True,
            )[:5],
            "top_services_cpu_percent_one_core": sorted(
                service_costs, key=lambda row: row["cpu_percent_one_core"], reverse=True
            )[:3],
            "top_processes_cpu_percent_one_core": sorted(
                process_costs, key=lambda row: row["cpu_percent_one_core"], reverse=True
            )[:5],
            "camera_missing_sequences": phase.get("capture_missing_sequences"),
            "scheduler_replaced_frames": phase.get("scheduler_replaced_frames"),
            "device_conditions": {
                "system_cpu_percent_mean": (phase.get("cpu_percent") or {}).get("mean"),
                "gpu_percent_mean": (phase.get("gpu_percent") or {}).get("mean"),
                "emc_percent_mean": (phase.get("emc_percent") or {}).get("mean"),
                "emc_percent_p95": (phase.get("emc_percent") or {}).get("p95"),
                "cpu_ceiling_steps_khz": phase.get("cpu_max_steps_khz"),
                "gpu_clock_steps_hz": phase.get("gpu_clock_steps_hz"),
                "oc3_counter": phase.get("oc3_counter"),
            },
            "memory_stalls": phase.get("vmstat_stalls") or {},
            "cgroup_pressure": {
                row["service"]: row["pressure_deltas"]
                for row in services
                if isinstance(row.get("pressure_deltas"), dict)
                and any(v for v in row["pressure_deltas"].values())
            },
            "frame_budget": compact_budget,
            "anomalies": compact_anomalies,
            "recording_target_fps": phase.get("recording_target_fps"),
            "recording_written_fps": phase.get("recording_written_fps"),
            "viewer_min_fps": min(viewer_fps) if viewer_fps else None,
            "measured_client_failures": sum(value for value in client_failures.values()
                                            if isinstance(value, (int, float)) and not isinstance(value, bool)),
        }
    losses = summary.get("capacity_limits") or []
    missing_evidence = [item for item in (summary.get("missing_work") or []) if item not in losses]
    failures = summary.get("client_failures_outside_measured_phases") or {}
    queue_pressure = summary.get("recording_queue_pressure") or {}
    notes = []
    if summary.get("error"):
        notes.append("The runner stopped with an error. Check full error details before comparing results.")
    if summary.get("coverage_complete") is False:
        notes.append("Strict camera/frame coverage failed; camera losses are different from recorder drops.")
    if summary.get("loaded_30fps_met") is False:
        notes.append("At least one loaded camera did not meet the 30 FPS target.")
    if missing_evidence:
        notes.append("Some requested evidence is missing; do not treat unknown measurements as zero.")
    if (summary.get("recording_unsealed_sessions") or 0) > 0 or summary.get("recording_failures"):
        notes.append("Recorder output is incomplete or has errors; verify session manifests.")
    if failures.get("total"):
        notes.append("Viewer/client failures outside measured windows are recorded separately from scored-phase failures.")
    if not notes:
        notes.append("No immediate failure signal in the saved decision checks; consult phase measurements before claiming capacity.")
    return {
        "schema_version": 1,
        "scope": summary.get("scope"),
        "scenario_sha256": summary.get("scenario_sha256"),
        "source_sha256": ((summary.get("provenance") or {}).get("source") or {}).get("digest_sha256"),
        "result": {
            "error": summary.get("error"),
            "workload_complete": summary.get("workload_complete"),
            "coverage_complete": summary.get("coverage_complete"),
            "loaded_30fps_met": summary.get("loaded_30fps_met"),
            "compute_target_met": summary.get("compute_target_met"),
            "services_restored": summary.get("services_restored"),
        },
        "scenario_timing": summary.get("scenario_timing"),
        "cost_scope": "Stage times are per-call wall/caller CPU (sampled unless calls is known), nested and concurrent: do not sum. Phase-wide stage CPU is only reported for fully traced calls and is still nested, not a total CPU budget. Service CPU includes children. Process CPU excludes children; each process mean is conditional on being sampled in the top census, not a complete budget. The benchmark engine also does synthetic work. One CPU core is 100%; never add service and process totals. Device clocks and utilization are sampled, not continuous. Camera losses are separate from recorder drops.",
        "phases": phases,
        "enrollment": {
            "completed_images": (summary.get("counts") or {}).get("enrollment_completed"),
            "expected_images": (summary.get("expected_enrollment_work") or {}).get("images"),
        },
        "recording": {
            "written_pairs": summary.get("recording_written_pairs"),
            "dropped_pairs": summary.get("recording_dropped_pairs"),
            "complete_sessions": summary.get("recording_complete_sessions"),
            "unsealed_sessions": summary.get("recording_unsealed_sessions"),
            "failure_count": len(summary.get("recording_failures") or []),
            "queue_peak_fill_ratio": queue_pressure.get("max_fill_ratio"),
            "queue_full_events": queue_pressure.get("full_events"),
            "queue_unknown_sessions": queue_pressure.get("unknown_sessions"),
        },
        "capacity_limits": {"count": len(losses), "first": losses[:5]},
        "missing_evidence": {"count": len(missing_evidence), "first": missing_evidence[:3]},
        "ablations": summary.get("ablations") or [],
        "probes": summary.get("probes") or [],
        "client_failures_outside_measured_phases": failures.get("total"),
        "interpretation": notes,
        "detail": "See report.html first. Drill into spikes with 'dev.ps1 benchmark query <run> --anomalies' or '--window <sec>'; generate detail.html with 'dev.ps1 benchmark report <run> --detail'.",
    }


def compact_report(summary: dict) -> str:
    """Small standalone human view; never embeds recorded call arrays."""
    brief = brief_run(summary)
    notes = ''.join(f'<li>{html.escape(note)}</li>' for note in brief["interpretation"])
    phase_details = ''.join(
        f'<tr><td>{html.escape(name.replace("_", " ").title())}</td>'
        f'<td>{_readable_number(phase["recording_written_fps"])} / {_readable_number(phase["recording_target_fps"])} FPS</td>'
        f'<td>{_readable_number(phase["viewer_min_fps"])} FPS</td>'
        f'<td>{phase["measured_client_failures"]}</td></tr>'
        for name, phase in brief["phases"].items()
    )
    return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SmartCampus benchmark</title>
<style>
body{font:15px/1.55 system-ui;margin:24px auto;padding:0 18px;max-width:1150px;background:#111820;color:#e4eaf0}
h1{font-size:24px}h2{margin-top:28px}p{color:#bacbda}.intro{color:#b8cee0}
.result{background:#202d39;border:1px solid #63768a;border-left:5px solid #efb466;border-radius:9px;padding:16px 20px}
.result.pass{border-left-color:#68cfac}.result.unknown{border-left-color:#8aa1bc}.result h2{margin:0}.result p{margin:4px 0}
.eyebrow{font-size:12px;letter-spacing:.09em;color:#a8bdd0;font-weight:bold}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:14px 0 25px}
.metric,.phase-row{background:#1b2733;border:1px solid #37495a;border-radius:9px;padding:14px}
.metric{display:flex;flex-direction:column;gap:4px}.metric strong{font-size:22px}.metric small,.phase-head small,.guide{color:#adc1d1}
.phase-head{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}
.rate-line{display:grid;grid-template-columns:80px minmax(120px,1fr) 106px;align-items:center;gap:12px;margin:12px 0}
.rate-track{height:17px;background:#344457;border-radius:5px;position:relative;overflow:hidden}
.rate-fill{height:100%;background:#76bbf3}.rate-fill.low{background:#e9a66d}
.rate-target{position:absolute;left:85.714%;top:0;bottom:0;width:2px;background:#fff}
.rate-line strong{text-align:right;font-variant-numeric:tabular-nums}
.guide{font-size:13px}.footnote{border-top:1px solid #37495a;margin-top:30px;padding-top:12px}
code{overflow-wrap:anywhere}ul{padding-left:22px}
table{width:100%;border-collapse:collapse}th,td{padding:10px;border-bottom:1px solid #37495a;text-align:left}
.scroll{overflow-x:auto}
</style><body><h1>SmartCampus benchmark</h1>
<p class="intro">One-page result. The test uses synthetic scenes to measure real processing and recording work, not recognition accuracy.</p>
OVERVIEW
<h2>What the result means</h2><ul>NOTES</ul>
<h2>Other workloads</h2><p>Recording FPS is intentionally lower than camera processing FPS. Viewer FPS is the lowest measured viewer delivery rate; missing data stays unknown. Client failures here occur inside the scored test phase.</p>
<div class="scroll"><table><thead><tr><th>Phase</th><th>Recording: written / requested</th><th>Lowest viewer</th><th>Client failures</th></tr></thead><tbody>PHASE_DETAILS</tbody></table></div>
<p class="footnote">Need deeper evidence? <code>summary.json</code> has detailed statistics. Raw samples and recordings belong to the saved run, not this report. To generate the optional interactive timeline, run <code>.\\dev.ps1 benchmark report &lt;run&gt; --detail</code> from the repository root and open <code>detail.html</code>.</p>
</body></html>""".replace("OVERVIEW", benchmark_overview(summary)).replace("NOTES", notes).replace("PHASE_DETAILS", phase_details)


def _readable_number(value: object) -> str:
    return f"{value:.1f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "unknown"


def report_run(root: Path, *, detail: bool = False) -> dict:
    from .diagnostics import has_raw_telemetry
    root = root.resolve()
    if (root / "discarded.json").exists():
        if not detail:
            return json.loads((root / "summary.json").read_text(encoding="utf-8"))
        if not has_raw_telemetry(root):
            raise ValueError("Synthetic bulk was discarded; only the saved summary is available")
    summary, resources, events = summarize(root)
    (root/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (root/"brief.json").write_text(json.dumps(brief_run(summary),indent=2)+"\n",encoding="utf-8")
    (root/"report.html").write_text(compact_report(summary),encoding="utf-8")
    if not detail:
        return summary
    origin = resources[0]["wall_ns"] if resources else 0
    data = [{"t":(row["wall_ns"]-origin)/1e9,"phase":row["phase"],
             "cpu":row["cpu_percent"],"gpu":row["gpu_percent"],
             "memory":100*row["memory"]["memory_used_bytes"]/row["memory"]["memory_total_bytes"]} for row in resources]
    spans = [{"stage":event["stage"],"phase":event["phase"],
              "start":(event["start"]["wall_ns"]-origin)/1e9,"end":(event["end"]["wall_ns"]-origin)/1e9,
              "thread_cpu_ms":round((event["end"]["thread_cpu_ns"]-event["start"]["thread_cpu_ns"])/1e6,3),
              "count":event.get("count",1)}
             for event in events]
    phase_rows = []
    cost_tables = []
    def mean(values: dict) -> str:
        value = values.get("mean")
        return "unknown" if value is None else f"{value:.2f}"

    scenario_timing = summary["scenario_timing"]
    timing_note = (
        f'{len(scenario_timing["phase_names"])} phases; '
        f'{scenario_timing["phase_seconds"]} seconds per phase; '
        f'{scenario_timing["warmup_seconds"]} seconds warmup'
    )

    for name, phase in summary["phases"].items():
        signals = phase["inference_usable"]
        disabled = " / ".join(
            str(signals[slot]["disabled_samples"]) if signals[slot]["known"] else "unknown"
            for slot in ("A", "B")
        )
        fps = " / ".join(
            f'{phase["throughput"][slot]["fps"]:.2f}'
            if phase["throughput"][slot]["fps"] is not None else "unknown"
            for slot in ("A", "B")
        )
        basis = " / ".join(phase["throughput"][slot]["basis"] for slot in ("A", "B"))
        demand = phase["requested"]
        phase_rows.append(
            f'<tr><td>{html.escape(name)}</td><td>{demand["people"]} / {demand["faces"]}</td>'
            f'<td>{demand["enrollment_images"]}</td><td>{demand["viewers"]} / {demand.get("lcd_viewers", 0)}</td>'
            f'<td title="{html.escape(basis)}">{fps}</td><td>{disabled}</td>'
            f'<td>{"Complete" if all(phase["coverage"].values()) else "Incomplete"}</td></tr>'
        )
        stage_rows = []
        for stage, values in sorted(phase["stages"].items()):
            stage_rows.append(
                f'<tr><td>{html.escape(stage)}</td>'
                f'<td>{mean(values["wall_ms"])}</td>'
                f'<td>{mean(values["thread_cpu_ms"])}</td>'
                f'<td>{mean(values["off_cpu_ms"])}</td>'
                f'<td>{values["interval_samples"]}</td>'
                f'<td>{"sampled" if values["intervals_sampled"] else "all calls"}</td></tr>'
            )
        process_rows = []
        for process in phase["process_cpu_percent_one_core"]:
            cpu = process["cpu_percent_one_core"]
            process_rows.append(
                f'<tr><td>{html.escape(process.get("role") or "unknown")}</td>'
                f'<td>{html.escape(process["process"])}</td>'
                f'<td>{process["pid"] if process["pid"] is not None else "unknown"}</td>'
                f'<td>{html.escape(process["parent_process"] or "unknown")}</td>'
                f'<td>{mean(cpu)}</td><td>{cpu["samples"]}</td></tr>'
            )
        service_rows = []
        for service in phase["service_cgroup_resources"]:
            cpu = service["cpu_percent_one_core"]
            memory = service["memory_mib"]
            service_rows.append(
                f'<tr><td>{html.escape(service["service"])}</td>'
                f'<td>{html.escape(service["unit"] or "unknown")}</td>'
                f'<td>{mean(cpu)}</td><td>{mean(memory)}</td><td>{cpu["samples"]}</td></tr>'
            )
        preview_rows = []
        for key, delivery in phase["preview"].items():
            preview_rows.append(
                f'<tr><td>{html.escape(key)}</td><td>{delivery["frames"]}</td>'
                f'<td>{delivery["fps"]}</td><td>{delivery["gap_ms"]["max"]}</td>'
                f'<td>{delivery["source_age_ms"]["p95"]}</td></tr>'
            )
        wait_tables = []
        for stage, title in (("detector", "Detector"), ("pose", "Pose")):
            stage_timing = phase["stages"].get(stage, {})
            waits = []
            for label, key in (
                (f"Sampled {stage} call", "gpu_sample_wall_ms"),
                ("Calling-thread CPU", "gpu_sample_thread_cpu_ms"),
                ("Off CPU", f"{stage}_off_cpu_ms"),
                ("Runnable delay", f"{stage}_runqueue_wait_ms"),
                ("CUDA input interval", "gpu_input_wait_ms"),
                ("CUDA execution interval", "gpu_execution_ms"),
                ("Completion wait", "gpu_completion_wait_wall_ms"),
            ):
                values = stage_timing.get(key, {})
                if values.get("samples", 0):
                    waits.append(f'<tr><td>{label}</td><td>{mean(values)}</td>'
                                 f'<td>{values["samples"]}</td></tr>')
            if waits:
                wait_tables.append(
                    f'<h3>{title} wait diagnostic</h3><table><thead><tr><th>Interval</th>'
                    '<th>Mean ms</th><th>Samples</th></tr></thead><tbody>'
                    + ''.join(waits) + '</tbody></table>'
                )
        cost_tables.append(
            f'<details><summary>{html.escape(name)}: measured costs</summary>'
            '<h3>Stage calls</h3><table><thead><tr><th>Stage</th>'
            '<th>Mean wall ms/call</th><th>Mean caller CPU ms/call</th>'
            '<th>Mean off-CPU ms/call</th><th>Intervals</th><th>Trace</th>'
            '</tr></thead><tbody>' + ''.join(stage_rows) + '</tbody></table>'
            '<h3>Process CPU</h3><table><thead><tr><th>Role</th><th>Process</th><th>PID</th><th>Parent</th>'
            '<th>Mean % of one core when observed</th><th>Samples</th>'
            '</tr></thead><tbody>' + ''.join(process_rows) + '</tbody></table>'
            + ('<p>No process CPU samples.</p>' if not process_rows else '')
            + '<h3>Service cgroups</h3><table><thead><tr><th>Service</th><th>Unit</th>'
            '<th>Mean % of one core</th><th>Mean memory MiB</th><th>Samples</th>'
            '</tr></thead><tbody>' + ''.join(service_rows) + '</tbody></table>'
            + ('<p>No service cgroup samples.</p>' if not service_rows else '')
            + '<h3>Viewer delivery</h3><table><thead><tr><th>Stream / viewer</th>'
            '<th>Frames</th><th>FPS</th><th>Max gap ms</th><th>Source age p95 ms</th>'
            '</tr></thead><tbody>' + ''.join(preview_rows) + '</tbody></table>'
            + '<h3>Frame outputs</h3><p>'
            + ' / '.join(f'{html.escape(label)}: {phase["frame_links"][key] if phase["frame_links"][key] is not None else "unknown"}'
                         for label, key in (("Dispatched", "dispatched_frame_keys"),
                                            ("Preview received", "preview_received_frame_keys"),
                                            ("Recorded", "recorded_frame_keys")))
            + '</p><p>' + html.escape(phase["frame_links"]["limits"]) + '</p>'
            + ''.join(wait_tables)
            + '</details>'
        )
    body = r"""<!doctype html><meta charset="utf-8"><title>Compute benchmark</title>
<style>
body{font:15px system-ui;margin:24px auto;padding:0 20px;background:#111820;color:#e4eaf0;max-width:1250px;line-height:1.5}
canvas{display:block;width:100%;background:#1b2733}#load{height:180px}#stages{min-height:60px}
.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:end;margin:15px 0}label{display:flex;flex-direction:column;gap:4px}
input,select{font:inherit;background:#1b2733;color:#e4eaf0;border:1px solid #66829c;padding:6px}
input[type=range]{width:min(46vw,420px)}input[type=number]{width:115px}h1{font-size:24px}
pre{white-space:pre-wrap;overflow-wrap:anywhere}#point{min-height:3em;white-space:pre-wrap}
table{border-collapse:collapse}th,td{text-align:left;padding:8px 14px;border-bottom:1px solid #66829c}
.intro{color:#aabed1}.result{border:1px solid #63768a;border-left:5px solid #efb466;padding:17px 20px;border-radius:9px;background:#202d39;margin:18px 0}
.result.pass{border-left-color:#68cfac}.result.fail{border-left-color:#efb466}.result.unknown{border-left-color:#8aa1bc}
.result h2{margin:2px 0 3px;font-size:21px}.result p{margin:0;color:#c3d1de}.eyebrow{font-size:12px;font-weight:700;letter-spacing:0.09em;color:#a8bdd0}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;margin:14px 0 28px}
.metric{background:#1b2733;border:1px solid #37495a;border-radius:8px;padding:13px 15px;display:flex;flex-direction:column;gap:3px}
.metric strong{font-size:23px}.metric small{color:#9ab1c5}.metric span{color:#bbcddd}
.phase-row{border:1px solid #37495a;background:#1b2733;border-radius:9px;padding:16px;margin:10px 0 16px}
.phase-head{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}.phase-head small{color:#9ab1c5}
.rate-line{display:grid;grid-template-columns:80px minmax(120px,1fr) 106px;align-items:center;gap:12px;margin-top:12px}
.rate-track{height:17px;position:relative;background:#344457;border-radius:5px;overflow:hidden}
.rate-fill{height:100%;background:#76bbf3}.rate-fill.low{background:#e9a66d}.rate-target{position:absolute;left:85.714%;top:0;bottom:0;width:2px;background:#fff}
.rate-line strong{text-align:right;font-variant-numeric:tabular-nums}.guide{font-size:13px;color:#abc0d1}
details{border:1px solid #37495a;border-radius:8px;padding:12px 16px;margin:12px 0;background:#17232e}
details>summary{cursor:pointer;font-weight:650;padding:4px 0}details>summary:hover{color:#90c8ff}
.advanced{overflow-x:auto}h2{margin-top:30px}h3{margin-top:22px}
</style>
<h1>Compute benchmark</h1>
<p class="intro">Synthetic demand measures how much work SmartCampus can process on the Jetson. It does not test detection, tracking or identity accuracy.</p>
OVERVIEW
<details><summary>Detailed phase table and measurement notes</summary>
<p>Saved scenario: SCENARIO_TIMING. Missing durations are shown as None; they are not inferred from current defaults.</p>
<table><thead><tr><th>Phase</th><th>People / eligible faces per camera</th><th>Enrollment images per request</th><th>Camera / LCD viewers</th><th>Processed FPS A / B</th><th>Inference disabled samples A / B</th><th>Phase work</th></tr></thead><tbody>PHASE_ROWS</tbody></table>
<p>FPS uses completed-frame counter changes between saved status snapshots inside each phase. The summary records frame counts, observed seconds and excluded edges. Older runs without valid counters fall back to published two-second rates; hover over FPS for its basis. Rolling rates remain in the summary as diagnostics. Zero disabled samples means none were observed in the one-second status samples, not proof that every frame ran inference. Complete phase work does not establish the whole-run target.</p>
<p>The synthetic registry starts empty. Eligible faces generally remain unknown and keep requesting recognition work; live confirmed names stop that work. Enrollment and extra viewers add demand too. A normal phase is not a claim about an ordinary room.</p>
</details>
<details><summary>Advanced: per-stage timings, CPU usage and viewer delivery</summary>
<p>Stage values describe individual calls, not total device load. Off CPU is each call's wall time minus its calling-thread CPU time: it includes blocking and scheduling delay, and does not identify the cause. Native worker CPU can run while the caller waits. Nested stages overlap; do not add them. Sampled intervals do not establish total calls or work per second.</p>
<p>Process CPU includes all threads and can exceed 100% when several cores work. PID and recorded start time keep instances separate; older rows without IDs group matching names. Only the top 20 CPU users are saved per status sample; omitted processes are unknown, not idle. These conditional means are not a complete CPU budget and must not be added to stage CPU.</p>
<p>Extra detector timing appears only when requested. Runnable delay is part of off-CPU time; completion wait can overlap CUDA intervals. The rows have their own sample counts and must not be added or subtracted to infer a cause or corrected FPS.</p>
COST_TABLES
</details>
<details id="diagnostics"><summary>Advanced: inspect exact calls and device samples (timeline)</summary>
<p>Zoom into the <b>recorded event times</b> to see overlapping stages and possible idle gaps. This view does not resample CPU or GPU utilization.</p>
<div class="controls">
<label>Window <select id="window"><option value="0.001">1 ms</option><option value="0.01">10 ms</option><option value="0.05">50 ms</option><option value="0.1">100 ms</option><option value="0.5">500 ms</option><option value="1">1 s</option><option value="5" selected>5 s</option><option value="30">30 s</option><option value="0">Full run</option></select></label>
<label>Phase <select id="phase"><option value="">Any phase</option></select></label>
<label>Start (seconds, 1 ms steps) <input id="exact" type="number" min="0" step="0.001" value="0"></label>
<label>Move through run <input id="start" type="range" min="0" step="0.001" value="0"></label>
</div>
<p id="rangeLabel"></p><h2>Device samples</h2><canvas id="load"></canvas>
<p>Blue: total CPU utilization. Orange: device GPU utilization. Green: memory used. <b>Dots are actual readings</b>, not per-stage ownership. At 1 ms zoom, there may be no resource reading in view; this is expected.</p>
<h2>Stage calls</h2><canvas id="stages"></canvas><p id="point"></p>
<p>Each bar is a measured call wall interval. The saved measurement method states which stages were fully traced or sampled. Missing intervals do not prove idle time. Orange bars are calls to GPU models; they can include CPU work and GPU waits. Blue bars are other calls. Nested bars and concurrent calls overlap; never sum them to get total CPU/GPU use. Hover to see the call's elapsed time and CPU time on its calling thread. The timeline does not measure CUDA kernels or identify which core/GPU engine ran a stage.</p>
<p><b>Reported FPS includes benchmark cost.</b> Image generation, controlled outputs, tracing, sampling and on-device viewer clients share compute with production. The moving random texture also changes encoding load. These stress results are not a direct prediction for a real room. Scene counts are per camera. See scene_input, synthetic_* and sampler timings below; they do not capture every measurement cost. Do not subtract their CPU time from frame time to calculate a claimed live FPS.</p>
</details>
<details><summary>Phase results, sampler cost and executed work</summary><pre>SUMMARY</pre></details>
<script>
const data=DATA,spans=SPANS,canvas=document.querySelector('#load'),ctx=canvas.getContext('2d');
const stagesCanvas=document.querySelector('#stages'),sctx=stagesCanvas.getContext('2d');
const slider=document.querySelector('#start'),exact=document.querySelector('#exact'),zoom=document.querySelector('#window');
const phaseSelect=document.querySelector('#phase'),point=document.querySelector('#point'),rangeLabel=document.querySelector('#rangeLabel');
const end=Math.max(data.at(-1)?.t||0,spans.reduce((last,v)=>Math.max(last,v.end),0));
const lanes=[...new Set(spans.map(v=>v.stage))].sort((a,b)=>a.localeCompare(b));
const laneIndex=new Map(lanes.map((name,i)=>[name,i]));
const gpuCalls=new Set(['detector','pose','pad','face_id','enrollment_pose','enrollment_adaface']);
const ordered=spans.slice().sort((a,b)=>a.start-b.start),maxSpan=spans.reduce((longest,v)=>Math.max(longest,v.end-v.start),0);
const phases=[...new Set(data.map(v=>v.phase))];
for(const name of phases){const option=document.createElement('option');option.value=name;option.textContent=name;phaseSelect.append(option)}
slider.max=end;exact.max=end;
function lowerBound(items,t,field){let lo=0,hi=items.length;while(lo<hi){const mid=(lo+hi)>>>1;if(items[mid][field]<t)lo=mid+1;else hi=mid}return lo}
function visibleSpans(a,b){const first=lowerBound(ordered,a-maxSpan,'start'),last=lowerBound(ordered,b,'start');return ordered.slice(first,last).filter(v=>v.end>=a)}
function windowRange(){const n=+zoom.value||Math.max(end,.001);return [Math.max(0,Math.min(+exact.value||0,Math.max(0,end-n))),n]}
function setStart(seconds){const n=+zoom.value||end,t=Math.max(0,Math.min(seconds,Math.max(0,end-n)));exact.value=t.toFixed(3);slider.value=exact.value;draw()}
function setupCanvas(element,height){const ratio=window.devicePixelRatio||1;element.style.height=height+'px';element.width=Math.max(1,Math.floor(element.clientWidth*ratio));element.height=Math.max(1,Math.floor(height*ratio));const context=element.getContext('2d');context.setTransform(ratio,0,0,ratio,0,0);return [context,element.clientWidth,height]}
function draw(){const [a,n]=windowRange(),b=a+n,visible=visibleSpans(a,b);rangeLabel.textContent=`Showing ${a.toFixed(3)}–${b.toFixed(3)} s (${(n*1000).toFixed(0)} ms); ${visible.length} recorded calls`;
const [x,w,h]=setupCanvas(canvas,180);x.clearRect(0,0,w,h);
const first=Math.max(0,lowerBound(data,a,'t')-1),last=Math.min(data.length,lowerBound(data,b,'t')+1);
for(const [key,color]of [['cpu','#78baff'],['gpu','#ffb465'],['memory','#66d6a0']]){
  x.fillStyle=color;
  for(let i=first;i<last;i++){const sample=data[i];if(sample.t<a||sample.t>b||sample[key]==null)continue;
    const px=(sample.t-a)/n*w,py=h-(sample[key]/100)*h;
    x.fillRect(px-2,py-2,4,4)
  }
}
const height=Math.max(60,lanes.length*23),[z,sw,sh]=setupCanvas(stagesCanvas,height),left=180,width=Math.max(1,sw-left);
z.clearRect(0,0,sw,sh);z.font='12px system-ui';for(const [i,name]of lanes.entries()){z.fillStyle='#e4eaf0';z.fillText(name,4,i*23+16)}
z.save();z.beginPath();z.rect(left,0,width,sh);z.clip();for(const v of visible){const px=left+(v.start-a)/n*width,py=laneIndex.get(v.stage)*23;
  z.fillStyle=gpuCalls.has(v.stage)?'#ffb465':'#78baff';z.fillRect(Math.max(left,px),py+4,Math.max(1,Math.min(sw,px+Math.max(0,(v.end-v.start)/n*width))-Math.max(left,px)),15)
}z.restore();drawReadout(a+n/2,visible)
}
function drawReadout(t,visible){const idx=lowerBound(data,t,'t'),before=data[idx-1],after=data[idx];
const nearest=(!before)?after:(!after)?before:Math.abs(before.t-t)<=Math.abs(after.t-t)?before:after;
const active=visible.filter(v=>v.start<=t&&v.end>=t).sort((a,b)=>(a.end-a.start)-(b.end-b.start));
const sample=nearest?`Nearest device reading: ${nearest.t.toFixed(3)} s (${(Math.abs(nearest.t-t)*1000).toFixed(1)} ms away): CPU ${nearest.cpu?.toFixed(1)??'unknown'}%, GPU ${nearest.gpu?.toFixed(1)??'unknown'}%, memory ${nearest.memory?.toFixed(1)??'unknown'}%`:'No device reading';
const calls=active.slice(0,12).map(v=>`${v.stage}: ${((v.end-v.start)*1000).toFixed(3)} ms wall, ${v.thread_cpu_ms.toFixed(3)} ms caller CPU, ${v.count} item(s)`).join('\n');
point.textContent=`At ${t.toFixed(3)} s: ${sample}\nActive calls (${active.length}):\n${calls||'None recorded'}${active.length>12?'\n…more overlapping calls':''}`
}
function hover(event,element,stagesView){const [a,n]=windowRange(),left=stagesView?180:0;
const t=a+Math.max(0,Math.min(1,(event.offsetX-left)/Math.max(1,element.clientWidth-left)))*n;
drawReadout(t,visibleSpans(a,a+n))
}
canvas.onpointermove=e=>hover(e,canvas,false);stagesCanvas.onpointermove=e=>hover(e,stagesCanvas,true);
slider.oninput=()=>setStart(+slider.value);exact.onchange=()=>setStart(+exact.value);
zoom.onchange=()=>setStart(+exact.value);phaseSelect.onchange=()=>setStart(data.find(v=>v.phase===phaseSelect.value)?.t||0);
document.querySelector('#diagnostics').addEventListener('toggle',e=>{if(e.target.open)draw()});
window.onresize=()=>{if(document.querySelector('#diagnostics').open)draw()};setStart(0)
</script>"""
    body = body.replace("OVERVIEW", benchmark_overview(summary)).replace("SCENARIO_TIMING", html.escape(timing_note)).replace("PHASE_ROWS", "".join(phase_rows)).replace("COST_TABLES", "".join(cost_tables)).replace("SUMMARY",html.escape(json.dumps(summary,indent=2))).replace("SPANS",json.dumps(spans).replace("<","\\u003c")).replace("DATA",json.dumps(data).replace("<","\\u003c"))
    (root/"detail.html").write_text(body,encoding="utf-8")
    return summary


def compare_runs(reference: Path, candidate: Path) -> dict:
    left,_,_ = summarize(reference)
    right,_,_ = summarize(candidate)
    same = left["scenario_sha256"] == right["scenario_sha256"]
    reasons = [] if same else ["The workloads differ"]
    if not left.get("workload_complete", left["coverage_complete"]) or not right.get(
        "workload_complete", right["coverage_complete"]
    ):
        reasons.append("At least one run has incomplete workload coverage")
    changes = {}
    if left.get("sampling_schema_version", 1) != right.get("sampling_schema_version", 1):
        changes["sampling_schema_version"] = {
            "reference":left.get("sampling_schema_version", 1),
            "candidate":right.get("sampling_schema_version", 1),
        }
        reasons.append("Resource sampling methods differ; do not attribute throughput changes to production code")
    settings_field = "resolved_settings" if left.get("resolved_settings") and right.get("resolved_settings") else "settings"
    for field in (settings_field,"recording_policy","service_settings","software","semantic_replacements","omitted","added_costs","measurement_method","viewer_delivery_trace"):
        if left.get(field) != right.get(field):
            changes[field] = {"reference":left.get(field),"candidate":right.get(field)}
    for label, summary in (("Reference",left),("Candidate",right)):
        if not (summary.get("provenance") or {}).get("complete"):
            reasons.append(f"{label} source or model records are missing")
    for section in ("source","artifacts"):
        first = (left.get("provenance") or {}).get(section,{})
        second = (right.get("provenance") or {}).get(section,{})
        if first.get("digest_sha256") != second.get("digest_sha256"):
            changes[section] = {"reference_digest":first.get("digest_sha256"),"candidate_digest":second.get("digest_sha256")}
            if "files" in first and "files" in second:
                before = {item["path"]:item.get("sha256") for item in first["files"]}
                after = {item["path"]:item.get("sha256") for item in second["files"]}
                changes[section]["files"] = [
                    {"path":path,"reference_sha256":before.get(path),"candidate_sha256":after.get(path)}
                    for path in sorted(before.keys() | after.keys())
                    if path not in before or path not in after or before[path] != after[path]
                ]
    if left["scope"] != right["scope"] or any(field in changes for field in ("semantic_replacements","omitted","added_costs","measurement_method")):
        reasons.append("Measurement scope differs")
    differences = {}
    for name in left["phases"].keys() & right["phases"].keys():
        first_basis = {slot:left["phases"][name]["throughput"][slot]["basis"] for slot in ("A", "B")}
        second_basis = {slot:right["phases"][name]["throughput"][slot]["basis"] for slot in ("A", "B")}
        if first_basis != second_basis:
            changes.setdefault("fps_basis", {})[name] = {"reference":first_basis,"candidate":second_basis}
            if "Throughput methods differ" not in reasons:
                reasons.append("Throughput methods differ")
        for field, label in (("gpu_clock_steps_hz", "observed_gpu_clocks"),
                             ("cpu_max_steps_khz", "observed_cpu_ceilings"),
                             ("emc_clock_steps_hz", "observed_emc_clocks")):
            before, after = left["phases"][name].get(field, []), right["phases"][name].get(field, [])
            if before != after:
                changes.setdefault(label, {})[name] = {"reference":before, "candidate":after}
        differences[name] = {}
        for field in ("cpu_percent","gpu_percent","emc_percent","memory_used_mib","board_power_w",
                      "cpu_clock_khz","cpu_temp_c","gpu_temp_c",
                      "sampler_cpu_ms","status_sampler_cpu_ms"):
            a,b = left["phases"][name].get(field,{}).get("mean"),right["phases"][name].get(field,{}).get("mean")
            differences[name][field] = None if a is None or b is None else b-a
        first_face = left["phases"][name].get("face_work") or {}
        second_face = right["phases"][name].get("face_work") or {}
        differences[name]["face_work"] = {
            field: (
                None
                if first_face.get(field) is None or second_face.get(field) is None
                else second_face.get(field) - first_face.get(field)
            )
            for field in ("pad_items", "face_id_items")
        }
        first_oc3 = left["phases"][name].get("oc3_counter") or {}
        second_oc3 = right["phases"][name].get("oc3_counter") or {}
        if first_oc3.get("first") is not None and first_oc3.get("last") is not None and second_oc3.get("first") is not None and second_oc3.get("last") is not None:
            differences[name]["oc3_increase_delta"] = (
                (second_oc3["last"] - second_oc3["first"])
                - (first_oc3["last"] - first_oc3["first"])
            )
        else:
            differences[name]["oc3_increase_delta"] = None
        first_stalls = left["phases"][name].get("vmstat_stalls") or {}
        second_stalls = right["phases"][name].get("vmstat_stalls") or {}
        differences[name]["memory_stalls"] = {
            key: second_stalls[key] - first_stalls[key]
            for key in ("allocstall", "pgscan_direct", "pgmajfault", "compact_stall")
            if key in first_stalls and key in second_stalls
        }
        differences[name]["processed_fps"] = {}
        for slot in ("A","B"):
            a,b = left["phases"][name]["throughput"][slot]["fps"],right["phases"][name]["throughput"][slot]["fps"]
            differences[name]["processed_fps"][slot] = None if a is None or b is None else b-a
        differences[name]["enrollment_work"] = {}
        first_enrollment = left["phases"][name].get("enrollment_work") or {}
        second_enrollment = right["phases"][name].get("enrollment_work") or {}
        for field in (
            "requests_started",
            "requested_images",
            "requests_succeeded",
            "successful_images",
            "requests_succeeded_in_phase",
            "completed_embeddings",
            "timed_out_requests",
            "interrupted_requests",
        ):
            a = first_enrollment.get(field)
            b = second_enrollment.get(field)
            differences[name]["enrollment_work"][field] = (
                None if a is None or b is None else b - a
            )
        for field in (
            "capture_ring_full_frames",
            "capture_missing_sequences",
            "scheduler_replaced_frames",
        ):
            differences[name][field] = {}
            for slot in ("A", "B"):
                a = left["phases"][name].get(field, {}).get(slot)
                b = right["phases"][name].get(field, {}).get(slot)
                differences[name][field][slot] = None if a is None or b is None else b-a
        first_services = {
            row["service"]: row
            for row in left["phases"][name].get("service_cgroup_resources", [])
            if isinstance(row, dict) and isinstance(row.get("service"), str)
        }
        second_services = {
            row["service"]: row
            for row in right["phases"][name].get("service_cgroup_resources", [])
            if isinstance(row, dict) and isinstance(row.get("service"), str)
        }
        differences[name]["service_cgroups"] = {}
        for service in sorted(first_services.keys() | second_services.keys()):
            service_delta = {}
            for metric in ("cpu_percent_one_core", "memory_mib"):
                a = first_services.get(service, {}).get(metric, {}).get("mean")
                b = second_services.get(service, {}).get(metric, {}).get("mean")
                service_delta[metric] = None if a is None or b is None else b-a
            differences[name]["service_cgroups"][service] = service_delta
        first_remote = left["phases"][name].get("remote_transport") or {}
        second_remote = right["phases"][name].get("remote_transport") or {}
        remote_delta: dict[str, object] = {}
        a = (first_remote.get("camera_work_cpu_percent_one_core") or {}).get("mean")
        b = (second_remote.get("camera_work_cpu_percent_one_core") or {}).get("mean")
        remote_delta["camera_work_cpu_percent_one_core"] = (
            None if a is None or b is None else b - a
        )
        remote_delta["slots"] = {}
        for slot in ("A", "B", "TERMINAL"):
            first_slot = (first_remote.get("slots") or {}).get(slot) or {}
            second_slot = (second_remote.get("slots") or {}).get(slot) or {}
            slot_delta = {}
            for metric in (
                "encode_thread_cpu_ms_per_frame",
                "work_thread_cpu_ms_per_frame",
                "estimated_work_cpu_percent_one_core",
                "output_fps",
            ):
                a = (first_slot.get(metric) or {}).get("mean")
                b = (second_slot.get(metric) or {}).get("mean")
                slot_delta[metric] = None if a is None or b is None else b - a
            remote_delta["slots"][slot] = slot_delta
        differences[name]["remote_transport"] = remote_delta
    verdict = {}
    for name, diff in differences.items():
        verdict[name] = {
            "fps_delta": diff.get("processed_fps"),
            "capture_misses_delta": diff.get("capture_missing_sequences"),
            "scheduler_replacements_delta": diff.get("scheduler_replaced_frames"),
            "face_work_delta": diff.get("face_work"),
            "emc_percent_delta": diff.get("emc_percent"),
            "oc3_increase_delta": diff.get("oc3_increase_delta"),
            "memory_stalls_delta": diff.get("memory_stalls"),
        }
    return {"comparable":not reasons,"reasons":reasons,"reference":left["run"],"candidate":right["run"],
            "verdict":verdict,
            "capacity_note":"Observed frame loss is retained as a saturation result and does not by itself invalidate a matched comparison"
                if left.get("capacity_limits") or right.get("capacity_limits") else None,
            "measurement_note":"Benchmark source changed; throughput changes can include measurement overhead"
                if any(item["path"].startswith("jetson/benchmark/") or item["path"] == "jetson/deploy/soak.py"
                       for item in changes.get("source", {}).get("files", [])) else None,
            "clock_note":"Observed clock steps differ; do not assign the FPS difference solely to code changes"
                if any(field in changes for field in ("observed_gpu_clocks", "observed_cpu_ceilings", "observed_emc_clocks")) else None,
            "changed_inputs":changes,"candidate_minus_reference":differences}
