"""Offline system diagnosis: compact findings, time rows and one exact zoom.

No collector or production hooks live here. Perfetto remains the raw source.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import shlex

from .collect import save
from .system_trace import _event_window, _read, inspect


def _bins(rows, origin, end, width):
    """Sum clipped interval time by owner/bin; CPU threads may run in parallel."""
    values = defaultdict(lambda: defaultdict(int))
    for owner, start, duration in rows:
        a, b = max(origin, start), min(end, start + duration)
        if duration < 0 or b <= a:
            continue
        for index in range((a-origin)//width, (b-1-origin)//width + 1):
            values[index][owner] += min(b, origin+(index+1)*width) - max(a, origin+index*width)
    return values


def _union(rows, begin, end):
    """Elapsed covered time, never the sum of concurrent CUDA streams."""
    merged = []
    for start, duration in sorted(rows, key=lambda row: row[0]):
        a, b = max(begin, start), min(end, start+duration)
        if duration < 0 or b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def _scheduler_summaries(db, windows):
    """Share exact clipped scheduler totals across core/thread/process views."""
    windows = list(dict.fromkeys(windows))
    threads = {row["utid"]: dict(row) for row in db.execute("select utid,tid,name,upid from thread")}
    processes = {row["upid"]: dict(row) for row in db.execute("select upid,pid,name,cmdline from process")}
    cpus = [row[0] for row in db.execute("select distinct cpu from sched order by cpu")]
    summaries = [{"cpu_cores": {}, "top_cpu_threads": [], "top_cpu_processes": []} for _ in windows]
    values = ",".join("(?,?,?)" for _ in windows)
    params = [value for index, (begin, end) in enumerate(windows) for value in (index, begin, end)]
    # Keep sched outermost. Each interval is read once, then clipped against
    # the small window list. SQLite retains its existing integer sums/rounding.
    query = f"""
        with windows(window_id,begin,end) as (values {values}),
        durations as materialized (
            select w.window_id,w.end-w.begin as span,s.cpu,t.utid,t.upid,t.is_idle,
                   sum(min(s.ts+s.dur,w.end)-max(s.ts,w.begin)) as ns
            from sched s cross join thread t cross join windows w
            where t.utid=s.utid and s.dur>=0 and s.ts<w.end and s.ts+s.dur>w.begin
            group by w.window_id,s.cpu,t.utid
        )
        select window_id,'core' as kind,cpu as item_id,
               round(100.0*sum(case when is_idle=0 then ns else 0 end)/span,3) as running,
               round(100.0*sum(ns)/span,3) as observed
        from durations group by window_id,cpu
        union all
        select window_id,'thread',utid,round(100.0*sum(ns)/span,2),null
        from durations where is_idle=0 group by window_id,utid
        union all
        select window_id,'process',p.upid,round(100.0*sum(ns)/span,2),null
        from durations left join process p using(upid)
        where is_idle=0 group by window_id,p.upid
    """
    for row in db.execute(query, params):
        summary, item = summaries[row["window_id"]], row["item_id"]
        if row["kind"] == "core":
            summary["cpu_cores"][item] = {
                "cpu": item, "running_percent": row["running"], "observed_percent": row["observed"],
            }
        elif row["kind"] == "thread":
            thread = threads[item]
            process = processes.get(thread["upid"], {})
            summary["top_cpu_threads"].append({
                "utid": item, "tid": thread["tid"], "name": thread["name"],
                "upid": process.get("upid"), "pid": process.get("pid"),
                "cpu_percent_one_core": row["running"],
            })
        else:
            process = processes.get(item, {})
            summary["top_cpu_processes"].append({
                "upid": item, "pid": process.get("pid"), "name": process.get("name"),
                "cmdline": process.get("cmdline"), "cpu_percent_one_core": row["running"],
            })
    for summary in summaries:
        summary["cpu_cores"] = [summary["cpu_cores"].get(cpu, {
            "cpu": cpu, "running_percent": None, "observed_percent": 0,
        }) for cpu in cpus]
        summary["top_cpu_threads"].sort(key=lambda row: (-row["cpu_percent_one_core"], row["utid"]))
        summary["top_cpu_threads"] = summary["top_cpu_threads"][:5]
        summary["top_cpu_processes"].sort(key=lambda row: (
            -row["cpu_percent_one_core"], -1 if row["upid"] is None else row["upid"],
        ))
        summary["top_cpu_processes"] = summary["top_cpu_processes"][:8]
    return dict(zip(windows, summaries, strict=True))


def _label(process):
    """Use recorded executable/module names, with raw command lines retained."""
    try:
        parts = shlex.split(process.get("cmdline") or "")
    except ValueError:
        parts = []
    if "-m" in parts and parts.index("-m")+1 < len(parts):
        index = parts.index("-m")+1
        count = 3 if parts[index:index+2] == ["jetson.benchmark", "_worker"] else 2 if parts[index] == "jetson.benchmark" else 1
        return " ".join(parts[index:index+count])
    return Path(process.get("name") or "unattributed").name


def _cpu_focus(cpu, processes, origin, end, width, markers, target_pid=None):
    """Pick a recorded CPU interval when there is no camera-call evidence."""
    times = {row["name"]: origin + round(row["at"] * 1e9) for row in markers}
    begin, stop = times.get("command start", origin), times.get("command end", end)
    bins = [(index, owners) for index, owners in cpu.items()
            if origin + index * width >= begin and origin + (index + 1) * width <= stop]
    if not bins:
        return max(0, (begin - origin) / 1e9), "Command/trace start; no complete CPU bins in the observed interval", target_pid
    totals = Counter()
    for _, owners in bins:
        totals.update(owners)
    if target_pid is not None:
        targets = {row["upid"] for row in processes if row.get("pid") == target_pid}
        totals = Counter({owner: cost for owner, cost in totals.items() if owner in targets})
    if not totals or max(totals.values()) <= 0:
        return max(0, (begin - origin) / 1e9), "Command/trace start; no recorded running CPU work for the selected scope", target_pid
    owner = max(totals, key=lambda item: (totals[item], -(item or 0)))
    active = sorted((owners[owner], index) for index, owners in bins if owners.get(owner, 0) > 0)
    _, index = active[math.ceil(.95 * len(active)) - 1]
    process = next((row for row in processes if row["upid"] == owner), {})
    scope = "command interval" if "command start" in times and "command end" in times else "whole capture"
    owner_reason = "requested stack target" if target_pid is not None else "largest recorded process CPU cost"
    return index * width / 1e9, (
        f"Nearest-rank p95 CPU bin for {_label(process)} (upid {owner}) from {len(active)} active bins; "
        f"{owner_reason} in {scope}, not a proved delay cause"
    ), process.get("pid")


def _face_job_summary(events, begin, end):
    """Summarize crop cohorts by their first queue phase, including phase crossover."""
    jobs = {}
    no_job = defaultdict(Counter)
    waits = defaultdict(list)
    for event in sorted(events, key=lambda row: row["ts"]):
        if not begin <= event["ts"] < end:
            continue
        phase, action, lane = event["phase"], event["action"], event["lane"]
        if not event.get("job_id"):
            no_job[phase][action] += 1
            continue
        job = jobs.setdefault(event["job_id"], {"phase": None, "slot": event["slot"],
                                              "source_frame_id": event["source_frame_id"], "queued": {},
                                              "submissions": Counter(), "terminal": None,
                                              "track_retired": False, "cross_phase_terminal": False})
        if action == "queued":
            if job["phase"] is None:
                job["phase"] = phase
            job["queued"][lane] = event["ts"]
        elif action == "submitted":
            owner_phase = job["phase"] or phase
            queued = job["queued"].pop(lane, None)
            if queued is not None and event["ts"] >= queued:
                waits[(owner_phase, lane)].append((event["ts"] - queued) / 1e6)
            job["submissions"][lane] += 1
        elif action in {"finished", "replaced", "discarded", "failed"}:
            job["terminal"] = action
            job["outcome"] = event.get("outcome")
            job["cross_phase_terminal"] = bool(job["phase"] and phase != job["phase"])
        elif action == "track_retired":
            job["track_retired"] = True
    output = []
    phases = dict.fromkeys([*(job["phase"] for job in jobs.values() if job["phase"] is not None), *no_job.keys()])
    for phase in phases:
        phase_jobs = [job for job in jobs.values() if job["phase"] == phase]
        terminal = Counter(job["terminal"] for job in phase_jobs if job["terminal"])
        outcomes = Counter(str(job.get("outcome")) for job in phase_jobs if job.get("outcome") is not None)
        row = {"phase": phase, "queued_crops": sum(1 for job in phase_jobs),
               "pad_submissions": sum(job["submissions"]["pad"] for job in phase_jobs),
               "identity_submissions": sum(job["submissions"]["identity"] for job in phase_jobs),
               "finished": terminal["finished"], "replaced": terminal["replaced"],
               "discarded": terminal["discarded"], "failed": terminal["failed"],
               "not_admitted": no_job[phase]["not_admitted"],
               "unresolved_at_capture_end": sum(job["terminal"] is None for job in phase_jobs),
               "track_retired_while_pending": sum(job["track_retired"] for job in phase_jobs),
               "cross_phase_terminals": sum(job["cross_phase_terminal"] for job in phase_jobs),
               "terminal_outcomes": dict(outcomes),
               "pad_queue_p95_ms": None, "identity_queue_p95_ms": None}
        for lane in ("pad", "identity"):
            values = sorted(waits.get((phase, lane), []))
            if values:
                row[f"{lane}_queue_p95_ms"] = round(values[math.ceil(.95 * len(values)) - 1], 3)
        output.append(row)
    return {"rows": output,
            "limits": "Cohorts use each crop job's first queue phase; submissions and terminals stay attributed to that cohort even when they occur in a later phase. Queue p95 covers jobs with recorded enqueue and submission, not unfinished jobs. Unresolved means no terminal event inside this capture, not proven stuck. Track retirement does not cancel queued work. Lost stage rows can break lineage."}


def _output_lineage(dispatches, events, origin, end):
    """Join delivery only on exact source frame index, slot and capture timestamp."""
    counts = defaultdict(Counter)
    linked_events = []
    for event in events:
        start = event.get("start") or {}
        ts = start.get("wall_ns")
        if ts is None or not origin <= event["perfetto_ts"] < end:
            continue
        kind = event["stage"]
        if kind not in {"preview_ipc", "recording_ipc", "preview_delivery"}:
            continue
        phase = event.get("phase") or "unknown"
        counts[phase][f"{kind}_observed"] += 1
        source = event.get("source_frame_id")
        stamp = event.get("source_captured_monotonic_ns")
        if kind == "preview_delivery":
            key = (event.get("slot"), str(event.get("frame_index")), stamp)
        elif source:
            parts = source.rsplit(":", 2)
            key = (parts[-2], parts[-1], stamp) if len(parts) == 3 else None
        else:
            key = None
        dispatch = dispatches.get(key) if key is not None else None
        verified = bool(dispatch and
                        (source is None or source == dispatch["frame_id"]) and
                        (event.get("dispatch_id") is None or event["dispatch_id"] == dispatch["dispatch_id"]))
        counts[phase][f"{kind}_{'linked' if verified else 'unlinked'}"] += 1
        if kind == "recording_ipc":
            if event.get("recording_available") is False:
                counts[phase]["recording_placeholders_observed"] += 1
            if not isinstance(event.get("end"), dict):
                counts[phase]["recording_ipc_unknown_completion"] += 1
        linked_events.append({"ts": event["perfetto_ts"], "stage": kind, "phase": phase,
                              "slot": key[0] if key else None,
                              "frame_id": dispatch["frame_id"] if verified else source,
                              "dispatch_id": dispatch["dispatch_id"] if verified else event.get("dispatch_id"),
                              "verified": verified})
    return {"rows": [{"phase": phase, **dict(row)} for phase, row in counts.items()],
            "events": linked_events,
            "limits": "Verified joins require an exact slot, source frame index and capture timestamp from a recorded model dispatch. No temporal enclosure guesses. Preview delivery means benchmark loopback receipt, not external viewer display; IPC publication is not recorder disk completion. Writer spans are sampled, viewer receipts are not. Unlinked events are unknown, not proved lost."}


def _enrollment_job_summary(events, begin, end):
    """Summarize requests by admission phase; partial batches are only progress."""
    jobs = {}
    waits = defaultdict(list)
    unlinked = defaultdict(Counter)
    for event in sorted(events, key=lambda row: row["ts"]):
        if not begin <= event["ts"] < end:
            continue
        phase, action, key = event.get("phase") or "unknown", event.get("action"), event.get("job_id")
        if not key:
            unlinked[phase][action] += 1
            continue
        job = jobs.setdefault(key, {"phase": None, "queued": None, "claimed": False,
                                    "claimed_batches": 0, "caller_timed_out_in_flight": 0,
                                    "terminal": None, "outcome": None, "cross_phase_terminal": False,
                                    "method": event.get("method"),
                                    "owner_request_id": event.get("owner_request_id")})
        if action == "queued":
            if job["phase"] is None:
                job["phase"] = phase
            if job.get("owner_request_id") is None:
                job["owner_request_id"] = event.get("owner_request_id")
            job["queued"] = event["ts"]
        elif action == "claimed":
            if not job["claimed"] and job["queued"] is not None and event["ts"] >= job["queued"]:
                waits[job["phase"] or phase].append((event["ts"] - job["queued"]) / 1e6)
            job["claimed"] = True
            job["claimed_batches"] += 1
        elif action == "caller_timed_out_in_flight":
            job["caller_timed_out_in_flight"] += 1
        elif action in {"finished", "timed_out", "closed"}:
            job["terminal"] = action
            job["outcome"] = event.get("outcome")
            job["cross_phase_terminal"] = bool(job["phase"] and phase != job["phase"])
    results = []
    phases = dict.fromkeys([*(job["phase"] for job in jobs.values() if job["phase"] is not None), *unlinked.keys()])
    for phase in phases:
        phase_jobs = [job for job in jobs.values() if job["phase"] == phase]
        durations = sorted(waits[phase])
        terminal = Counter(job["terminal"] for job in phase_jobs if job["terminal"])
        methods = Counter(str(job.get("method")) for job in phase_jobs if job.get("method") is not None)
        results.append({"phase": phase, "queued_requests": len(phase_jobs),
                        "claimed_batches": sum(job["claimed_batches"] for job in phase_jobs),
                        "finished_requests": terminal["finished"], "timed_out": terminal["timed_out"],
                        "caller_timed_out_in_flight": sum(job["caller_timed_out_in_flight"] for job in phase_jobs),
                        "closed": terminal["closed"],
                        "open_at_capture_end": sum(job["terminal"] is None for job in phase_jobs),
                        "cross_phase_terminals": sum(job["cross_phase_terminal"] for job in phase_jobs),
                        "owned_requests": sum(job.get("owner_request_id") is not None for job in phase_jobs),
                        "unowned_requests": sum(job.get("owner_request_id") is None for job in phase_jobs),
                        "methods": dict(methods), "unlinked_events": sum(unlinked[phase].values()),
                        "first_claim_wait_p95_ms": round(durations[math.ceil(.95*len(durations))-1], 3) if durations else None})
    return {"rows": results,
            "limits": "Cohorts use request admission phase; later claims and terminals stay attributed to that request. owner_request_id is an exact benchmark enrollment-request link, not a timing inference. One request can use multiple pose or embed batches. Queue time is admission to first claim, not pre-admission contention. Claim and GPU completion are different; caller timeout can precede later GPU completion. Per-image registry persistence and enrollment quality remain separate checks."}


def _enrollment_request_summary(events, begin, end):
    """Summarize bounded enrollment requests whose event is emitted after registry save."""
    grouped = defaultdict(list)
    for event in events:
        if event["b"] <= begin or event["a"] >= end:
            continue
        grouped[event.get("phase") or "unknown"].append(event)
    rows = []
    for phase, items in grouped.items():
        walls = sorted(max(0, item["b"] - item["a"]) / 1e6 for item in items)
        completed = [item for item in items if item.get("count", 0) > 0 and not item.get("timed_out") and not item.get("interrupted")]
        rows.append({
            "phase": phase,
            "requests": len(items),
            "requested_images": sum(int(item.get("requested") or 0) for item in items),
            "completed_requests": len(completed),
            "produced_embeddings": sum(int(item.get("completed_embeddings") or 0) for item in items),
            "committed_embeddings": sum(int(item.get("count") or 0) for item in items),
            "timed_out": sum(bool(item.get("timed_out")) for item in items),
            "interrupted": sum(bool(item.get("interrupted")) for item in items),
            "cross_phase_completions": sum(item.get("finished_phase") not in (None, phase) for item in items),
            "identified_requests": sum(item.get("request_id") is not None for item in items),
            "wall_p95_ms": round(walls[math.ceil(.95 * len(walls)) - 1], 3) if walls else None,
        })
    return {
        "rows": rows,
        "limits": "Recorded benchmark enrollment-request terminal rows. produced_embeddings can include partial work from a timed-out/interrupted request; committed_embeddings uses the event count written only after the local registry delete/add/save path returns successfully. This proves request-level persistence, not per-image identity accuracy or cloud enrollment transport. Cross-phase completion stays attributed to the request start phase. A request that aborts by unexpected exception before its terminal row remains missing and must be interpreted with workload error/loss evidence.",
    }


def report_trace(root: Path, work: Path | None = None,
                 start: float | None = None, seconds: float = .1, *, html: bool = False) -> dict:
    root = root.resolve()
    if not math.isfinite(seconds) or seconds <= 0 or (start is not None and (not math.isfinite(start) or start < 0)):
        raise ValueError("Detail start must be nonnegative and duration positive and finite")
    metadata = json.loads((root / "result.json").read_text())
    if "trace_bounds_ns" not in metadata:
        raise ValueError("Report needs a closed combined Perfetto export; inspect older captures in the native viewer")
    origin, end = metadata["trace_bounds_ns"]
    width = 100_000_000
    work = work or (root / "workload" if (root / "workload/result.json").exists() else None)
    markers, spans, phases = [], [], []
    work_summary, workload_contract = {}, {}
    work_boot_verified = None
    work_trace_drops = None
    job_events = []
    enrollment_events = []
    enrollment_requests = []
    dispatches = {}
    output_events = []
    focus_selection = "Requested time window"
    focus_pid = next((metadata.get("detail", {}).get(name, {}).get("pid")
                      for name in ("python", "stacks") if isinstance(metadata.get("detail", {}).get(name), dict)), None)
    slow_calls = []
    with _read(root / "system.sqlite") as db:
        clock = db.execute("select clock_value-ts from clock_snapshot where clock_name='MONOTONIC' order by ts limit 1").fetchone()
        if clock:
            for label, field in (("command start", "application_start_monotonic_ns"),
                                 ("command end", "application_end_monotonic_ns")):
                if metadata.get(field) is not None:
                    markers.append({"name": label, "at": (metadata[field]-clock[0]-origin)/1e9})
        if work:
            wm = json.loads((work / "result.json").read_text())
            anchors = wm.get("clock_alignment", {}).get("anchors", [])
            wb = wm.get("clock_alignment", {}).get("boot_id")
            if clock is None or not anchors:
                raise ValueError("Timeline needs recorded monotonic clock anchors")
            if wb and metadata.get("boot_id") and wb != metadata["boot_id"]:
                raise ValueError("Trace and workload come from different device boots")
            work_boot_verified = bool(wb and metadata.get("boot_id"))
            work_trace_drops = wm.get("counts", {}).get("trace_drops", 0)
            workload_contract = {key: wm.get(key) for key in ("scope","source","semantic_replacements","omitted","added_costs","measurement_method")}
            offset = anchors[0]["monotonic_ns"]-anchors[0]["perf_counter_ns"]-clock[0]
            scenario = json.loads((work / "scenario.json").read_text())
            measured = wm.get("measurement_start_wall_ns")
            if measured is not None:
                for index, phase in enumerate(scenario["phases"]):
                    phase_begin = measured-clock[0]+round(index*scenario["phase_seconds"]*1e9)
                    phases.append((phase["name"], phase_begin, phase_begin+round(scenario["phase_seconds"]*1e9)))
                    markers.append({"name": phase["name"], "at": (phase_begin-origin)/1e9})
            if (work / "summary.json").exists():
                work_summary = json.loads((work / "summary.json").read_text())
            with (work / "stages.jsonl").open(encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    if row.get("stage") == "model_batch":
                        frame_ids = row.get("frame_ids") or []
                        captured = row.get("captured_monotonic_ns") or []
                        if len(frame_ids) == len(captured):
                            for frame_id, stamp in zip(frame_ids, captured):
                                parts = frame_id.rsplit(":", 2)
                                if len(parts) == 3 and stamp is not None:
                                    key = parts[-2], parts[-1], int(stamp)
                                    value = {"frame_id": frame_id, "dispatch_id": row.get("dispatch_id")}
                                    # Conflicts must not turn into a plausible but false link.
                                    if key not in dispatches:
                                        dispatches[key] = value
                                    elif dispatches[key] != value:
                                        dispatches[key] = None
                    if row.get("stage") in {"preview_ipc", "recording_ipc", "preview_delivery"} and isinstance(row.get("start"), dict):
                        output_events.append({**row, "perfetto_ts": row["start"]["wall_ns"] + offset})
                    if row.get("stage") == "deferred_face_job" and isinstance(row.get("start"), dict):
                        job_events.append({"ts": row["start"]["wall_ns"] + offset,
                                           **{key: row.get(key) for key in ("phase", "action", "lane", "job_id", "slot", "track_id", "source_frame_id", "outcome", "pid", "tid")}})
                    if row.get("stage") == "enrollment_gpu_job" and isinstance(row.get("start"), dict):
                        enrollment_events.append({"ts": row["start"]["wall_ns"] + offset,
                                                  **{key: row.get(key) for key in ("phase", "action", "job_id", "owner_request_id", "method", "batch_items", "finished_items", "total_items", "outcome", "pid", "tid")}})
                    if row.get("stage") == "enrollment_request" and isinstance(row.get("start"), dict) and isinstance(row.get("end"), dict):
                        enrollment_requests.append({
                            "a": row["start"]["wall_ns"] + offset,
                            "b": row["end"]["wall_ns"] + offset,
                            **{key: row.get(key) for key in ("phase", "finished_phase", "request_id", "requested", "completed_embeddings", "timed_out", "interrupted", "count", "pid", "tid")},
                        })
                    if isinstance(row.get("start"), dict) and isinstance(row.get("end"), dict):
                        a, b = row["start"]["wall_ns"]+offset, row["end"]["wall_ns"]+offset
                        if b > origin and a < end:
                            spans.append({"a": a, "b": b, "name": row["stage"], "phase": row.get("phase"),
                                          "pid": row.get("pid"), "tid": row.get("tid"), "id": row.get("work_id"),
                                          "dispatch_id": row.get("dispatch_id"), "frame_ids": row.get("frame_ids"),
                                          "frame_context_scope": row.get("frame_context_scope"),
                                          "job_ids": row.get("job_ids"),
                                          "enrollment_gpu_job_id": row.get("enrollment_gpu_job_id"),
                                          "enrollment_request_id": row.get("enrollment_request_id"),
                                          "request_id": row.get("request_id"),
                                          "finished_phase": row.get("finished_phase"),
                                          "requested": row.get("requested"),
                                          "timed_out": row.get("timed_out"),
                                          "interrupted": row.get("interrupted"),
                                          "completed_embeddings": row.get("completed_embeddings"),
                                          "job_context_scope": row.get("job_context_scope"),
                                          "items": row.get("count")})
        candidates = [s for s in spans if s["name"] == "model_batch" and s["phase"] == "overload"]
        if not candidates:
            candidates = [s for s in spans if s["name"] == "model_batch"]
        candidates.sort(key=lambda s: s["b"]-s["a"])
        slow_calls = [{"phase": s["phase"], "pid": s["pid"], "tid": s["tid"],
                       "start_seconds": (s["a"]-origin)/1e9, "wall_ms": (s["b"]-s["a"])/1e6}
                      for s in candidates[-3:][::-1]]
        focus_candidates = [row for row in candidates if focus_pid is None or row["pid"] == focus_pid]
        if start is None and focus_candidates:
            # Zoom a representative slow call, not the single largest profiler disturbance.
            chosen = focus_candidates[math.ceil(.95*len(focus_candidates))-1]
            focus_selection = f"Nearest-rank p95 {chosen['phase']} camera call from {len(focus_candidates)} recorded intervals"
            start = max(0, (chosen["a"]-origin)/1e9 - .005)
            focus_pid = chosen["pid"]
        processes = [dict(r) for r in db.execute("select upid,pid,name,cmdline,parent_upid,start_ts,end_ts from process")]
        cpu = _bins(db.execute("""select coalesce(t.upid,0),s.ts,s.dur from sched s
            join thread t using(utid) where t.is_idle=0 and s.dur>=0"""), origin, end, width)
        runnable = _bins(db.execute("""select coalesce(t.upid,0),s.ts,s.dur from thread_state s
            join thread t using(utid) where t.is_idle=0 and s.state in ('R','R+') and s.dur>=0"""), origin, end, width)
        memory = [dict(r) for r in db.execute("""select c.ts,c.value,t.name,a.int_value as upid
            from counter c join track t on t.id=c.track_id
            left join args a on a.arg_set_id=t.dimension_arg_set_id and a.key='upid'
            where t.name in ('mem.rss','mem.smaps.pss','MemAvailable') order by c.ts""")]
        cpu_totals, wait_totals = defaultdict(int), defaultdict(int)
        for owners in cpu.values():
            for owner, duration in owners.items():
                cpu_totals[owner] += duration
        for owners in runnable.values():
            for owner, duration in owners.items():
                wait_totals[owner] += duration
        peak_memory = defaultdict(dict)
        for row in memory:
            if row["upid"] is not None:
                prior = peak_memory[row["upid"]].get(row["name"], 0)
                peak_memory[row["upid"]][row["name"]] = max(prior, row["value"])
        for process in processes:
            owner = process["upid"]
            process["label"] = _label(process)
            process.update(cpu_percent_one_core=round(100*cpu_totals[owner]/(end-origin), 2),
                           runnable_thread_ms=round(wait_totals[owner]/1e6, 3),
                           memory_peak_samples_bytes=peak_memory.get(owner, {}))
        processes.sort(key=lambda p: p["cpu_percent_one_core"], reverse=True)
        if start is None:
            start, focus_selection, focus_pid = _cpu_focus(cpu, processes, origin, end, width, markers, focus_pid)
        begin = origin + round(start*1e9)
        stop = min(end, begin+round(seconds*1e9))
        if begin >= stop:
            raise ValueError("Detail window is outside the trace")
        scheduler = _scheduler_summaries(db, [(origin, end), *[
            (max(origin,a), min(end,b)) for _,a,b in phases if min(end,b)>max(origin,a)
        ]])
        whole_core_load = scheduler[origin, end]["cpu_cores"]
        whole_threads = scheduler[origin, end]["top_cpu_threads"]
        phase_costs = {}
        for name, a, b in phases:
            a, b = max(origin,a), min(end,b)
            if b <= a:
                continue
            phase_cpu = scheduler[a, b]["top_cpu_processes"]
            phase_costs[name] = {"window_seconds": [(a-origin)/1e9,(b-origin)/1e9], "top_cpu_processes": phase_cpu}
            phase_costs[name]["cpu_cores"] = scheduler[a, b]["cpu_cores"]
            phase_costs[name]["top_cpu_threads"] = scheduler[a, b]["top_cpu_threads"]
            saved = work_summary.get("phases", {}).get(name, {})
            if saved:
                phase_costs[name].update(processed_fps={slot: value["fps"] for slot,value in saved["throughput"].items()},
                                        recording_fps=saved["recording_written_fps"],
                                        gpu_clock_steps_hz=saved.get("gpu_clock_steps_hz"),
                                        oc3_counter=saved.get("oc3_counter"),
                                        face_work=saved["face_work"],
                                        measured_stage_costs={stage: {"wall_ms": values["wall_ms"],
                                                                     "caller_cpu_ms": values["thread_cpu_ms"]}
                                                              for stage,values in saved["stages"].items()
                                                              if stage in {"model_batch","detector","pose","tracking","tracking_and_pose","face_id","pad","input_prepare","input_prepare_yuyv","face_crop","exposure_decision","recording_resize","recording_ipc","scene_input","synthetic_model_output_copy"}})
                phase_costs[name]["delivery"] = {key: saved.get(key) for key in (
                    "capture_missing_sequences", "scheduler_replaced_frames", "frame_age_ms", "recognition_progress")}
        window = _event_window(db, begin, stop, metadata.get("gpu_mode") == "deep")
        cpu_detail, state_detail = window["cpu"], window["states"]
        gpu_detail, api_detail, flows, merged, gpu_bins = [], [], [], [], {}
        if metadata.get("gpu_mode") == "deep":
            gpu_rows = db.execute("""select s.ts,s.dur from slice s join track t on t.id=s.track_id
                where t.type='gpu_render_stage' and s.dur>=0 order by s.ts""").fetchall()
            merged = _union(gpu_rows, origin, end)
            gpu_bins = _bins(((0,a,b-a) for a,b in merged), origin, end, width)
            gpu_detail, api_detail, flows = window["gpu"], window["cuda_api"], window["flows"]
            for name, a, b in phases:
                if name in phase_costs:
                    a, b = max(origin,a), min(end,b)
                    covered = _union(((x,y-x) for x,y in merged), a, b)
                    phase_costs[name]["recorded_cuda_span_percent"] = round(100*sum(y-x for x,y in covered)/(b-a),3)
    hardware = []
    if clock and (root / "hardware.jsonl").exists():
        with (root / "hardware.jsonl").open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                if "monotonic_ns" in row:
                    hardware.append({"at": (row["monotonic_ns"]-clock[0]-origin)/1e9,
                                     "gpu_load_percent": row.get("gpu_load_raw")/10 if row.get("gpu_load_raw") is not None else None,
                                     "read_end": (row["read_end_monotonic_ns"]-clock[0]-origin)/1e9 if row.get("read_end_monotonic_ns") is not None else None,
                                     **row.get("gpu_control", {}), **row.get("oc_events", {}),
                                     **row.get("clocks", {}), **row.get("thermal", {}), **row.get("power", {})})
    timeline = root / "timeline.jsonl"
    limits = {
        "cpu": "Running percent is one-core CPU time from scheduling events. Runnable time sums waiting threads, not a serial critical path. Open boundary intervals are excluded.",
        "gpu": "Recorded CUDA span union covers injected processes only. Graph envelopes can include internal gaps or host work; span coverage is not SM utilization. Missing spans do not prove device idle. Deep tracing changes throughput and process privilege.",
        "memory": "Original 1-second samples, not per-frame memory peaks. Shared RSS overlaps; PSS only when requested.",
        "detail": "CPU scheduling and CUDA events retain their original nanosecond timestamps. Sampled application spans are incomplete; overlap alone is not a causal link.",
        "cost": "All report queries and graph construction run offline. Trace observer cost remains in measurements; no corrected FPS.",
    }
    schema = {"type": "schema", "origin_perfetto_ns": origin, "bin_ms": width/1e6,
              "process_identity": "upid distinguishes PID reuse; owner 0 is unattributed",
              "cpu_unit": "percent of one core", "runnable_unit": "sum of thread milliseconds",
              "memory_unit": "bytes", "limits": limits}
    with timeline.open("w", encoding="utf-8") as out:
        out.write(json.dumps(schema, separators=(",", ":"))+"\n")
        for index in range(math.ceil((end-origin)/width)):
            duration = min(width, end-origin-index*width)
            row = {"type": "time", "at": index*width/1e9, "seconds": duration/1e9,
                   "cpu": {str(k): round(100*v/duration, 3) for k,v in cpu[index].items()},
                   "runnable_ms": {str(k): round(v/1e6, 3) for k,v in runnable[index].items()}}
            if metadata.get("gpu_mode") == "deep":
                row["recorded_cuda_span_percent"] = round(100*gpu_bins.get(index, {}).get(0, 0)/duration, 3)
            out.write(json.dumps(row, separators=(",", ":"))+"\n")
        for row in memory:
            out.write(json.dumps({"type": "memory", "at": (row["ts"]-origin)/1e9,
                                  "upid": row["upid"], "name": row["name"], "bytes": row["value"]}, separators=(",", ":"))+"\n")
        for row in hardware:
            out.write(json.dumps({"type": "hardware", **row}, separators=(",", ":"))+"\n")
    detail = {"window_seconds": [(begin-origin)/1e9, (stop-origin)/1e9],
              "cpu": cpu_detail[:30000], "states": state_detail[:30000],
              "syscalls": window["syscalls"][:30000], "gpu": gpu_detail[:30000],
              "cuda_api": api_detail[:30000], "flows": flows[:30000],
              "work": [s for s in spans if s["a"] < stop and s["b"] > begin],
              "truncated": bool(window["truncated_kinds"]), "truncated_kinds": window["truncated_kinds"]}
    job_events.sort(key=lambda event: event["ts"])
    enrollment_events.sort(key=lambda event: event["ts"])
    enrollment_requests.sort(key=lambda event: event["a"])
    output_events.sort(key=lambda event: event["perfetto_ts"])
    selected_jobs = [dict(event, start_seconds=(event["ts"]-origin)/1e9)
                     for event in job_events if begin <= event["ts"] < stop]
    detail["job_events"] = selected_jobs[:40]
    detail["job_events_truncated"] = len(selected_jobs) > 40
    selected_enrollment = [dict(event, start_seconds=(event["ts"]-origin)/1e9)
                           for event in enrollment_events if begin <= event["ts"] < stop]
    detail["enrollment_events"] = selected_enrollment[:20]
    detail["enrollment_events_truncated"] = len(selected_enrollment) > 20
    selected_requests = [dict(event, start_seconds=(event["a"]-origin)/1e9,
                              end_seconds=(event["b"]-origin)/1e9)
                         for event in enrollment_requests if event["a"] < stop and event["b"] > begin]
    detail["enrollment_requests"] = selected_requests[:12]
    detail["enrollment_requests_truncated"] = len(selected_requests) > 12
    outputs = _output_lineage(dispatches, output_events, origin, end)
    selected_outputs = [dict(row, start_seconds=(row["ts"]-origin)/1e9)
                        for row in outputs["events"] if begin <= row["ts"] < stop]
    detail["output_events"] = selected_outputs[:20]
    detail["output_events_truncated"] = len(selected_outputs) > 20
    save(root / "detail.json", detail)
    findings = inspect(root, limit=8, work=work)
    from .python_profile import summarize as python_summary
    python_functions = python_summary(root) if metadata.get("python_profile") else None
    if python_functions is not None:
        python_functions["collector_cpu_percent_one_core"] = [
            [row["pid"], row["cpu_percent_one_core"]] for row in processes
            if Path(row.get("name") or "").name == "py-spy"
        ]
        python_functions["collector_cost_scope"] = "Observed collector-process CPU over whole capture, not target pause time or an FPS correction factor"
    # Normal daemon sleeps dominate a whole-device syscall-duration ranking.
    # Follow the selected worker; the raw system view stays available in inspect.
    # Only syscall/stack detail below needs a second worker-scoped read. A
    # normal capture has neither: reuse its findings instead of rescanning all
    # scheduling, memory, CUDA and workload rows for fields that are absent.
    focused = (
        inspect(root, pid=focus_pid, limit=8, work=work)
        if focus_pid is not None and {"io", "stacks"}.intersection(metadata.get("detail", {}))
        else findings
    )
    stack_callchains = [{"pid": row.get("pid"), "source": row.get("source"), "samples": row.get("samples"),
                         "partial_unwinds": row.get("partial_unwinds"),
                         "frames": [{"name": frame.get("name"), "mapping": frame.get("mapping")}
                                    for frame in row.get("frames", [])[:6]],
                         "frames_truncated": bool(row.get("frames_truncated") or len(row.get("frames", [])) > 6)}
                        for row in focused.get("stack_callchains", [])[:4]]
    wait_followup = {"observed": "Runnable R/R+ intervals measure scheduled CPU delay across threads. Sleep and wakeups are separate evidence; neither alone proves an I/O, lock, driver or application cause.",
                     "pid": focus_pid,
                     "scope": ("Selected worker PID over the whole capture; system-wide rows remain in inspect without --pid and native SQL"
                               if focus_pid is not None else "Whole capture; no default worker PID was selected"),
                     "syscalls": focused.get("syscalls"),
                     "syscall_limits": focused.get("io_limits"),
                     "stack_samples": focused.get("stack_samples"),
                     "stack_callchains": stack_callchains or None,
                     "stack_callchains_truncated": len(focused.get("stack_callchains", [])) > 4,
                     "stack_limits": focused.get("stack_limits"),
                     "native_followup": "On a new run, use --detail io for syscall intervals, --detail stacks --pid <currently running PID> for native samples, or --detail python --pid <currently running Python PID> when Python functions remain unknown. Python uses external py-spy and adds sampled evidence/cost. Then zoom with inspect --events --pid <PID>. Do not use an old captured PID as a live target."}
    summary = {"purpose": "system_diagnosis", "capture_complete": metadata.get("complete"), "gpu_mode": metadata.get("gpu_mode", "none"),
               "cuda_execution_detail": findings.get("cuda_execution_detail"),
               "capture_health": findings["capture_health"], "duration_seconds": (end-origin)/1e9,
               "markers": sorted(markers, key=lambda m: m["at"]), "processes": processes,
               "command": ({"exit": metadata.get("application_exit"),
                            "duration_seconds": (metadata["application_end_monotonic_ns"]-metadata["application_start_monotonic_ns"])/1e9,
                            "limits": "Launched command runtime, including its startup; not an internal request's exact latency",
                            "log": str(root/"application.log")}
                           if metadata.get("application_start_monotonic_ns") is not None and metadata.get("application_end_monotonic_ns") is not None else None),
               "phases": phase_costs, "cpu_cores": whole_core_load, "top_cpu_threads": whole_threads,
               "python_functions": python_functions,
               "python_profile": metadata.get("python_profile"),
               "work_clock_boot_verified": work_boot_verified, "workload_contract": workload_contract,
               "workload_complete": work_summary.get("workload_complete"),
               "workload_missing_work": work_summary.get("missing_work"),
               "deferred_jobs": _face_job_summary(job_events, origin, end),
               "enrollment_gpu_jobs": _enrollment_job_summary(enrollment_events, origin, end),
               "enrollment_requests": _enrollment_request_summary(enrollment_requests, origin, end),
               "detail_enrollment_events": detail["enrollment_events"],
               "detail_enrollment_events_truncated": detail["enrollment_events_truncated"],
               "detail_enrollment_requests": detail["enrollment_requests"],
               "detail_enrollment_requests_truncated": detail["enrollment_requests_truncated"],
               "output_lineage": {"rows": outputs["rows"], "limits": outputs["limits"]},
               "detail_output_events": detail["output_events"],
               "detail_output_events_truncated": detail["output_events_truncated"],
               "detail_job_events": detail["job_events"],
               "detail_job_events_truncated": detail["job_events_truncated"],
               "work_trace_drops": work_trace_drops,
               "cpu_unattributed_percent_one_core": round(100*cpu_totals[0]/(end-origin),2),
               "runnable_threads": findings["thread_states"], "gpu_work": findings.get("gpu_work"),
               "wait_followup": wait_followup,
               "gpu_flows": findings.get("gpu_flows"), "work_intervals": findings.get("work_intervals"),
               "hardware_samples": findings["hardware_samples"], "detail_window_seconds": detail["window_seconds"],
               "detail_truncated": detail["truncated"], "detail_selection": focus_selection, "detail_focus_pid": focus_pid,
               "slowest_camera_calls": slow_calls, "limits": limits,
               "power_transitions": _power_transitions(hardware),
               "files": {"timeline": str(timeline), "detail": str(root/"detail.json"), "raw": str(root/"system.pftrace"),
                         **({"python_profile": str(root/"python.speedscope.json"),
                             "python_collector_log": str(root/"python-collector.log")} if python_functions is not None else {}),
                         "workload_summary": str(work/"summary.json") if work_summary else None}}
    window_merged = _union(((r["ts"],r["dur"]) for r in gpu_detail), begin, stop)
    summary["detail_findings"] = {
        "recorded_cuda_span_ms": sum(b-a for a,b in window_merged)/1e6 if metadata.get("gpu_mode") == "deep" else None,
        "recorded_flow_count": len(flows),
        "longest_cuda_host_calls": [{"name":r["name"],"pid":r["pid"],"tid":r["tid"],
                                     "start_seconds":(r["ts"]-origin)/1e9,"wall_ms":r["dur"]/1e6}
                                    for r in sorted(api_detail,key=lambda r:r["dur"],reverse=True)[:5]],
        "application_calls": [{"stage": s["name"], "phase": s["phase"], "pid": s["pid"], "tid": s["tid"],
                               "start_seconds": (s["a"]-origin)/1e9, "wall_ms": (s["b"]-s["a"])/1e6,
                               "job_ids": s.get("job_ids"), "enrollment_gpu_job_id": s.get("enrollment_gpu_job_id"),
                               "enrollment_request_id": s.get("enrollment_request_id"), "request_id": s.get("request_id")}
                              for s in detail["work"] if s["name"] in {"model_batch","detector","pose","tracking_and_pose","face_id","pad","input_prepare","input_prepare_yuyv"}],
        "enrollment_requests": [{"request_id": s.get("request_id"), "phase": s.get("phase"),
                                  "finished_phase": s.get("finished_phase"), "requested": s.get("requested"),
                                  "prepared_embeddings": s.get("completed_embeddings"),
                                  "committed_embeddings": s.get("items") or 0,
                                  "timed_out": bool(s.get("timed_out")), "interrupted": bool(s.get("interrupted")),
                                  "wall_ms": (s["b"]-s["a"])/1e6}
                                 for s in detail["work"] if s["name"] == "enrollment_request"],
    }
    wanted = {(s["pid"],s["tid"]) for s in summary["detail_findings"]["application_calls"]}
    caller_states = defaultdict(lambda: defaultdict(int))
    for row in cpu_detail + state_detail:
        key = row["pid"],row["tid"]
        if key in wanted:
            duration = max(0,min(stop,row["ts"]+row["dur"])-max(begin,row["ts"]))
            caller_states[key][row.get("state", "Running")] += duration
    summary["detail_findings"]["caller_states_ms"] = [
        {"pid":pid,"tid":tid,"states":{state:round(duration/1e6,6) for state,duration in states.items()}}
        for (pid,tid),states in caller_states.items()]
    if merged:
        # Only internal gaps: launch/shutdown buffer time is not a pipeline stall.
        gaps = sorted(((a2-b1,b1,a2) for (_,b1),(a2,_) in zip(merged,merged[1:])
                       if not phases or (b1>=phases[0][1] and a2<=phases[-1][2])), reverse=True)[:8]
        summary["recorded_cuda_gaps"] = [{"start_seconds": (a-origin)/1e9, "duration_ms": d/1e6} for d,a,b in gaps]
    save(root / "diagnosis.json", summary)
    if html:
        _render(root, summary, detail)
    brief = _brief(root, summary, work_summary, start, seconds, html)
    save(root / "brief.json", brief)
    return brief


def _power_transitions(samples):
    """Report latched counter/clock changes with bounds, never invented spike peaks."""
    prior, events = {}, []
    for row in samples:
        for field in ("oc1_count", "oc2_count", "oc3_count", "gpu_selected_min_hz", "gpu_selected_max_hz", "gpu_observed_hz"):
            value = row.get(field)
            if value is None:
                continue
            if field in prior and value != prior[field]["value"]:
                before = prior[field]
                events.append({"field": field, "before": before["value"], "after": value,
                               "observed_between_seconds": [before["at"], row.get("read_end")],
                               "latest_sample_start_seconds": row["at"],
                               "counter_reset": field.startswith("oc") and value < before["value"]})
            prior[field] = {"value": value, "at": row["at"]}
    return events


def _brief(root, summary, work_summary, start, seconds, html):
    """Evidence first: delivered work, scoped costs, typical calls, then one zoom."""
    def number(value):
        return round(value, 3) if isinstance(value, (int, float)) else value

    def stat(row, field, quantile="mean"):
        return number((row.get(field) or {}).get(quantile))

    phases, cpu, calls, delivery, output_delivery = [], [], [], [], []
    owners = {p["upid"]: p for p in summary["processes"]}
    attention = []
    if (summary.get("python_functions") or {}).get("read_errors"):
        attention.append("Python sampling reported failed reads; missing stacks are not evidence of no work. Raw collector log retains the count.")
    if summary["gpu_mode"] == "deep":
        attention.append("Deep CUDA tracing is observer-heavy and uses a privileged diagnostic child on Tegra. These FPS are not capacity results.")
        if summary.get("cuda_execution_detail") == "graph_envelopes":
            attention.append("CUDA graphs are timed execution envelopes. Their internal nodes/gaps are not recorded; span coverage is not GPU utilization. Use --gpu-nodes to look inside graphs.")
    if not summary["capture_complete"]:
        attention.append("Capture is incomplete; inspect loss/exit evidence before drawing conclusions.")
    if summary["workload_complete"] is False:
        attention.append("Workload is incomplete; missing work is listed below. This is not acceptance evidence.")
    if summary.get("work_trace_drops"):
        attention.append(f"Benchmark stage writer dropped {summary['work_trace_drops']} rows. Deferred-job and output lineage may be incomplete; no missing event proves completion or absence.")
    oc_values, clock_values = set(), set()
    for name, cost in summary["phases"].items():
        saved = work_summary.get("phases", {}).get(name, {})
        phases.append([name, *cost["window_seconds"],
                       {slot: number(fps) for slot, fps in cost.get("processed_fps", {}).items()},
                       number(cost.get("recording_fps")), cost.get("recorded_cuda_span_percent"),
                       cost.get("gpu_clock_steps_hz"), cost.get("oc3_counter")])
        oc = cost.get("oc3_counter") or {}
        oc_values.update(value for value in (oc.get("first"), oc.get("last")) if value is not None)
        clock_values.update(cost.get("gpu_clock_steps_hz") or [])
        for row in cost["top_cpu_processes"][:5]:
            cpu.append([name, row["upid"], row["cpu_percent_one_core"]])
        # All phases remain in the delivery table; expensive call rows focus on loaded work.
        progress = saved.get("recognition_progress") or {}
        ages = saved.get("frame_age_ms") or {}
        delivery.append([name, saved.get("capture_missing_sequences"), saved.get("scheduler_replaced_frames"),
                         {slot: number(value.get("p95")) for slot, value in ages.items()},
                         progress.get("eligible_without_admission"), progress.get("identity_completed_tracks"),
                         stat(progress, "oldest_queue_age_ms", "p95")])
        links = saved.get("frame_links") or {}
        output_delivery.append([name, links.get("dispatched_frame_keys"), links.get("preview_received_frame_keys"),
                                links.get("recorded_frame_keys"), links.get("recorded_dispatches"),
                                links.get("completed_recorded_frame_keys"), links.get("completed_recorded_dispatches"),
                                saved.get("recording_written_pairs")])
        if name not in {"normal", "busy", "overload"}:
            continue
        stages = saved.get("stages", {})
        for stage, row in sorted(stages.items(), key=lambda item: item[1].get("thread_cpu_ms", {}).get("mean") or 0, reverse=True):
            if stage not in cost.get("measured_stage_costs", {}):
                continue
            calls.append([name, stage, row.get("interval_samples"), row.get("intervals_sampled"),
                          stat(row, "wall_ms"), stat(row, "wall_ms", "p50"), stat(row, "wall_ms", "p95"), stat(row, "thread_cpu_ms"),
                          (row.get("gpu_execution_ms") or {}).get("samples"),
                          stat(row, "gpu_execution_ms"), stat(row, "gpu_completion_wait_wall_ms")])
    window = summary["detail_window_seconds"]
    if len(oc_values)>1:
        attention.append("OC3 changed across measured phases; sample edges can miss the exact event. Compare clocks before attributing FPS differences to tracing.")
    if len(clock_values)>1:
        attention.append(f"GPU clocks varied across measured phases: {sorted(clock_values)} Hz. Compare the relevant phase, not the whole run.")
    selected = summary["detail_findings"]
    callers = selected["longest_cuda_host_calls"] or selected["application_calls"]
    selected_pid = callers[0].get("pid") if callers else summary.get("detail_focus_pid")
    pid_option = f" --pid {selected_pid}" if selected_pid is not None else ""
    quoted = "'" + str(root).replace("'", "''") + "'"
    files = {"brief": str(root/"brief.json"), "diagnosis": str(root/"diagnosis.json"), **summary["files"]}
    if html:
        files["human_view"] = str(root/"report.html")
    if not phases:
        cpu = [["whole_capture", row["upid"], row["cpu_percent_one_core"]] for row in summary["processes"][:8]]
    used = {row[1] for row in cpu}
    return {
        "purpose": "system_diagnosis", "capture_complete": summary["capture_complete"], "gpu_mode": summary["gpu_mode"],
        "cuda_execution_detail": summary.get("cuda_execution_detail"),
        "workload_complete": summary["workload_complete"], "capture_health": summary["capture_health"],
        "attention": attention,
        "missing_work": {"other": [reason for reason in summary["workload_missing_work"] or []
                                   if "child frames" not in reason and "scheduler frames" not in reason],
                         "frame_loss": "All per-camera counts are in delivery below; original reasons remain in workload_summary."},
        "processes": {"columns": ["upid", "pid", "process", "rss_peak_sample_bytes", "pss_peak_sample_bytes"],
                      "scope": "Memory sample peaks over whole capture; shared RSS overlaps; PSS may be absent",
                      "rows": [[upid, owners.get(upid, {}).get("pid"), owners.get(upid, {}).get("label"),
                                owners.get(upid, {}).get("memory_peak_samples_bytes", {}).get("mem.rss"),
                                owners.get(upid, {}).get("memory_peak_samples_bytes", {}).get("mem.smaps.pss")]
                               for upid in sorted(used, key=lambda value: value or 0)]},
        "phases": {"columns": ["phase", "start_s", "end_s", "processed_fps_by_camera", "recorded_pairs_fps",
                                "recorded_cuda_span_union_pct", "gpu_clocks_hz", "oc3"], "rows": phases},
        "cpu": {"unit": "percent of one core; phase-scoped, all process threads",
                "columns": ["phase", "upid", "cpu_pct"], "rows": cpu,
                "scope": "Top five CPU processes per phase (eight without phases); percent of one core is demand, not physical core placement. All recorded owners remain in diagnosis.json and sched."},
        "cpu_cores": {"columns": ["phase", "core", "running_pct", "observed_sched_pct"],
                      "rows": [[phase, row["cpu"], row["running_percent"], row["observed_percent"]]
                               for phase, rows in ([(name, cost["cpu_cores"]) for name, cost in summary["phases"].items()]
                                                   or [("whole_capture", summary["cpu_cores"])]) for row in rows],
                      "limits": "Every CPU seen in sched, not an inventory of offline cores. Closed scheduler intervals only; missing coverage is not idle time. Raw events retain core, process and thread IDs."},
        "cpu_threads": {"columns": ["phase", "utid", "upid", "tid", "thread", "cpu_pct_one_core"],
                        "rows": [[phase, row["utid"], row["upid"], row["tid"], row["name"], row["cpu_percent_one_core"]]
                                 for phase, rows in ([(name, cost["top_cpu_threads"]) for name, cost in summary["phases"].items()]
                                                     or [("whole_capture", summary["top_cpu_threads"])]) for row in rows],
                        "scope": "Top five CPU threads per measured phase, or whole capture without phases; all threads and precise core placements remain queryable in sched. Upid/utid distinguish PID/TID reuse."},
        "deferred_jobs": {"scope": "Whole recorded workload; crop jobs, not track IDs. No lifecycle evidence in older captures.",
                          **summary["deferred_jobs"], "trace_drops": summary["work_trace_drops"]},
        "enrollment_gpu_jobs": {"scope": "Whole recorded workload; one request can have multiple accelerator claims. No lifecycle evidence in older captures.",
                                **summary["enrollment_gpu_jobs"], "trace_drops": summary["work_trace_drops"]},
        "enrollment_requests": {"scope": "Whole recorded benchmark enrollment requests; terminal rows follow local registry save. Older rows can lack request IDs.",
                                **summary["enrollment_requests"], "trace_drops": summary["work_trace_drops"]},
        "output_lineage": summary["output_lineage"],
        "runnable_threads": {"scope": "Top five runnable-delay groups from a bounded eight-row whole-capture ranking; not a full census. Use zoom for the selected call.", "rows": summary["runnable_threads"][:5]},
        "gpu_work": (
            None
            if summary.get("gpu_work") is None
            else {
                "scope": "Top recorded CUDA graph/kernel owners by summed interval; graph envelopes are not utilization and overlapping rows must not be added.",
                "rows": summary["gpu_work"][:8],
                "truncated": len(summary["gpu_work"]) > 8,
            }
        ),
        "gpu_flows": (
            None
            if summary.get("gpu_flows") is None
            else {
                "scope": "Top recorded CUDA API-to-execution causal-flow groups; negative API-end deltas are possible when async execution starts before the host API returns.",
                "rows": summary["gpu_flows"][:8],
                "truncated": len(summary["gpu_flows"]) > 8,
            }
        ),
        "wait_followup": summary["wait_followup"],
        "command": summary.get("command"),
        "python_functions": summary.get("python_functions"),
        "calls": {"unit": "ms per call; overlapping stages must not be added; null means not measured",
                  "columns": ["phase", "stage", "interval_samples", "sampled", "wall_mean", "wall_p50", "wall_p95", "caller_cpu_mean",
                              "gpu_event_samples", "gpu_execution_mean", "gpu_completion_wait_mean"], "rows": calls},
        "delivery": {"columns": ["phase", "capture_missing_by_camera", "scheduler_replaced_by_camera", "frame_age_p95_ms_by_camera",
                                 "eligible_not_admitted_tracks", "identity_completed_tracks", "queue_age_p95_ms"], "rows": delivery},
        "output_delivery": {"columns": ["phase", "dispatched_frame_keys", "preview_received_frame_keys",
                                        "recorded_frame_keys", "recorded_dispatches", "completed_recorded_frame_keys",
                                        "completed_recorded_dispatches", "recording_written_pairs"],
                            "rows": output_delivery,
                            "limits": "Engine frame-key joins, not every physical exposure. Preview receipt is benchmark loopback delivery. recorded_* uses recorder timing rows with paired media present. completed_recorded_* additionally requires the recorder's completion sentinel, written after queue drain and media close. Recording cadence is intentionally lower. Run/recording failures stay in missing_work. Completion proves session membership, not a per-frame fsync time."},
        "zoom": {"window_seconds": window,
                 "selection": summary["detail_selection"],
                 "truncated": summary["detail_truncated"],
                 "recorded_cuda_span_ms": selected["recorded_cuda_span_ms"], "recorded_flow_count": selected["recorded_flow_count"],
                 "longest_cuda_host_calls": selected["longest_cuda_host_calls"],
                 "caller_states_ms": selected["caller_states_ms"],
                 "deferred_job_events": summary["detail_job_events"],
                 "deferred_job_events_truncated": summary["detail_job_events_truncated"],
                 "enrollment_gpu_events": summary["detail_enrollment_events"],
                 "enrollment_gpu_events_truncated": summary["detail_enrollment_events_truncated"],
                 "enrollment_requests": summary["detail_enrollment_requests"],
                 "enrollment_requests_truncated": summary["detail_enrollment_requests_truncated"],
                 "output_events": summary["detail_output_events"],
                 "output_events_truncated": summary["detail_output_events_truncated"],
                 "command": f".\\dev.ps1 benchmark trace inspect {quoted} --events --start {start:.9f} --seconds {seconds}{pid_option} --limit 40"},
        "slowest_camera_calls": summary["slowest_camera_calls"],
        "power_transitions": {"rows": summary.get("power_transitions", [])[:12],
                              "truncated": len(summary.get("power_transitions", []))>12,
                              "limits": "Observed counter/clock transitions, not exact electrical spike times. Full list in diagnosis.json. Hardware throttle and software clock selection are different."},
        "limits": ["This is a diagnostic run, not unprofiled capacity. No corrected FPS.",
                   "CPU scheduling and CUDA events are event-driven, not 100 ms samples. CUDA covers injected processes only.",
                   "Text zoom preserves integer ns, original intervals and recorded links. Timing overlap does not prove a cause.",
                   "New GPU load/clock controls/OC counters are 10 Hz; CPU/EMC clocks, memory and power are 1 Hz. Older captures keep their recorded cadence. Samples do not resolve electrical spikes or exact memory peaks.",
                   "Synthetic compute controls workload; identity/crossing accuracy needs real-video truth."],
        "work_clock_boot_verified": summary["work_clock_boot_verified"],
        "workload": summary["workload_contract"],
        "files": files,
    }


def _render(root, summary, detail):
    template = Path(__file__).with_name("trace_report.html").read_text(encoding="utf-8")
    times = [json.loads(line) for line in (root/"timeline.jsonl").read_text().splitlines()]
    payload = json.dumps({"summary": summary, "detail": detail, "timeline": times}, separators=(",", ":")).replace("<", "\\u003c")
    (root/"report.html").write_text(template.replace("/*EVIDENCE*/null", payload), encoding="utf-8")
