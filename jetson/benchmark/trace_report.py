"""Offline system diagnosis: compact findings, time rows and one exact zoom.

No collector or production hooks live here. Perfetto remains the raw source.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import shlex

from .collect import save
from .system_trace import _read, inspect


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


def report_trace(root: Path, work: Path | None = None,
                 start: float | None = None, seconds: float = .1) -> dict:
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
                    if isinstance(row.get("start"), dict) and isinstance(row.get("end"), dict):
                        a, b = row["start"]["wall_ns"]+offset, row["end"]["wall_ns"]+offset
                        if b > origin and a < end:
                            spans.append({"a": a, "b": b, "name": row["stage"], "phase": row.get("phase"),
                                          "pid": row.get("pid"), "tid": row.get("tid"), "id": row.get("work_id"),
                                          "dispatch_id": row.get("dispatch_id"), "frame_ids": row.get("frame_ids"),
                                          "items": row.get("count")})
        if start is None:
            candidates = [s for s in spans if s["name"] == "model_batch" and s["phase"] == "overload"]
            if not candidates:
                candidates = [s for s in spans if s["name"] == "model_batch"]
            # A slow completed batch is a useful starting point, not a causal conclusion.
            chosen = max(candidates, key=lambda s: s["b"]-s["a"], default=None)
            start = max(0, (chosen["a"]-origin)/1e9 - .005) if chosen else 0
        begin = origin + round(start*1e9)
        stop = min(end, begin+round(seconds*1e9))
        if begin >= stop:
            raise ValueError("Detail window is outside the trace")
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
        phase_costs = {}
        for name, a, b in phases:
            a, b = max(origin,a), min(end,b)
            if b <= a:
                continue
            phase_cpu = [dict(row) for row in db.execute("""select p.upid,p.pid,p.name,p.cmdline,
                round(100.0*sum(min(s.ts+s.dur,?)-max(s.ts,?))/(? - ?),2) as cpu_percent_one_core
                from sched s join thread t using(utid) left join process p using(upid)
                where t.is_idle=0 and s.dur>=0 and s.ts<? and s.ts+s.dur>?
                group by p.upid order by cpu_percent_one_core desc limit 8""", (b,a,b,a,b,a))]
            phase_costs[name] = {"window_seconds": [(a-origin)/1e9,(b-origin)/1e9], "top_cpu_processes": phase_cpu}
            phase_costs[name]["top_cpu_threads"] = [dict(row) for row in db.execute("""select t.utid,t.tid,t.name,p.upid,p.pid,
                round(100.0*sum(min(s.ts+s.dur,?)-max(s.ts,?))/(? - ?),2) as cpu_percent_one_core
                from sched s join thread t using(utid) left join process p using(upid)
                where t.is_idle=0 and s.dur>=0 and s.ts<? and s.ts+s.dur>?
                group by t.utid order by cpu_percent_one_core desc limit 5""", (b,a,b,a,b,a))]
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
                                                              if stage in {"model_batch","detector","pose","tracking","tracking_and_pose","face_id","pad","input_prepare","face_crop","exposure_decision","recording_resize","recording_ipc","scene_input","synthetic_model_output_copy"}})
        cpu_detail = [dict(r) for r in db.execute("""select s.ts,s.dur,s.cpu,t.utid,t.tid,t.name,p.pid,p.upid
            from sched s join thread t using(utid) left join process p using(upid)
            where t.is_idle=0 and s.dur>=0 and s.ts<? and s.ts+s.dur>? order by s.ts limit 30001""", (stop, begin))]
        state_detail = [dict(r) for r in db.execute("""select s.ts,s.dur,s.state,t.utid,t.tid,t.name,p.pid,p.upid,
            w.tid as waker_tid,w.name as waker_name
            from thread_state s join thread t using(utid) left join process p using(upid)
            left join thread w on w.utid=s.waker_utid
            where t.is_idle=0 and s.state!='Running' and s.dur>=0 and s.ts<? and s.ts+s.dur>?
            order by s.ts limit 30001""", (stop, begin))]
        gpu_detail, api_detail, flows, merged, gpu_bins = [], [], [], [], {}
        if metadata.get("gpu_mode") == "deep":
            gpu_rows = db.execute("""select s.ts,s.dur from slice s join track t on t.id=s.track_id
                where t.type='gpu_render_stage' and s.dur>=0 order by s.ts""").fetchall()
            merged = _union(gpu_rows, origin, end)
            gpu_bins = _bins(((0,a,b-a) for a,b in merged), origin, end, width)
            gpu_detail = [dict(r) for r in db.execute("""select s.id,s.ts,s.dur,s.name,t.name as track,
                stream.int_value as stream,context.int_value as context,owner.int_value as upid
                from slice s join track t on t.id=s.track_id
                left join args stream on stream.arg_set_id=s.arg_set_id and stream.key='stream'
                left join args context on context.arg_set_id=s.arg_set_id and context.key='context_id'
                left join args owner on owner.arg_set_id=s.arg_set_id and owner.key='upid'
                where t.type='gpu_render_stage' and s.dur>=0 and s.ts<? and s.ts+s.dur>?
                order by s.ts limit 30001""", (stop, begin))]
            api_detail = [dict(r) for r in db.execute("""select s.id,s.ts,s.dur,s.name,th.tid,p.pid
                from slice s join track t on t.id=s.track_id
                join args api on api.arg_set_id=s.arg_set_id and api.key='gpu_api'
                left join args owner on owner.arg_set_id=t.dimension_arg_set_id and owner.key='utid'
                left join thread th on th.utid=owner.int_value left join process p on p.upid=th.upid
                where coalesce(api.string_value,api.display_value)='GPU_API_CUDA' and s.dur>=0
                and s.ts<? and s.ts+s.dur>? order by s.ts limit 30001""", (stop, begin))]
            flows = [dict(r) for r in db.execute("""select src.id as source_id,src.ts as source_ts,
                src.name as source,dst.id as destination_id,dst.ts as destination_ts,dst.name as destination
                from flow f join slice src on src.id=f.slice_out join slice dst on dst.id=f.slice_in
                join track t on t.id=dst.track_id where t.type='gpu_render_stage'
                and dst.ts<? and dst.ts+max(dst.dur,0)>? order by dst.ts limit 30001""", (stop, begin))]
            for name, a, b in phases:
                if name in phase_costs:
                    a, b = max(origin,a), min(end,b)
                    covered = _union(((x,y-x) for x,y in merged), a, b)
                    phase_costs[name]["recorded_cuda_busy_percent"] = round(100*sum(y-x for x,y in covered)/(b-a),3)
    hardware = []
    if clock and (root / "hardware.jsonl").exists():
        with (root / "hardware.jsonl").open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                if "monotonic_ns" in row:
                    hardware.append({"at": (row["monotonic_ns"]-clock[0]-origin)/1e9,
                                     "gpu_load_percent": row.get("gpu_load_raw")/10 if row.get("gpu_load_raw") is not None else None,
                                     **row.get("clocks", {}), **row.get("thermal", {}), **row.get("power", {})})
    timeline = root / "timeline.jsonl"
    limits = {
        "cpu": "Running percent is one-core CPU time from scheduling events. Runnable time sums waiting threads, not a serial critical path. Open boundary intervals are excluded.",
        "gpu": "Recorded CUDA union covers injected processes only, not all device/graphics work. A gap is absent recorded work, not proof of device idle or its cause. Deep tracing changes throughput and process privilege.",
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
                row["recorded_cuda_busy_percent"] = round(100*gpu_bins.get(index, {}).get(0, 0)/duration, 3)
            out.write(json.dumps(row, separators=(",", ":"))+"\n")
        for row in memory:
            out.write(json.dumps({"type": "memory", "at": (row["ts"]-origin)/1e9,
                                  "upid": row["upid"], "name": row["name"], "bytes": row["value"]}, separators=(",", ":"))+"\n")
        for row in hardware:
            out.write(json.dumps({"type": "hardware", **row}, separators=(",", ":"))+"\n")
    detail = {"window_seconds": [(begin-origin)/1e9, (stop-origin)/1e9],
              "cpu": cpu_detail[:30000], "states": state_detail[:30000], "gpu": gpu_detail[:30000],
              "cuda_api": api_detail[:30000], "flows": flows[:30000],
              "work": [s for s in spans if s["a"] < stop and s["b"] > begin],
              "truncated": any(len(rows)>30000 for rows in (cpu_detail,state_detail,gpu_detail,api_detail,flows))}
    save(root / "detail.json", detail)
    findings = inspect(root, limit=8, work=work)
    summary = {"purpose": "system_diagnosis", "capture_complete": metadata.get("complete"),
               "capture_health": findings["capture_health"], "duration_seconds": (end-origin)/1e9,
               "markers": sorted(markers, key=lambda m: m["at"]), "processes": processes,
               "phases": phase_costs,
               "work_clock_boot_verified": work_boot_verified, "workload_contract": workload_contract,
               "workload_complete": work_summary.get("workload_complete"),
               "workload_missing_work": work_summary.get("missing_work"),
               "cpu_unattributed_percent_one_core": round(100*cpu_totals[0]/(end-origin),2),
               "runnable_threads": findings["thread_states"], "gpu_work": findings.get("gpu_work"),
               "gpu_flows": findings.get("gpu_flows"), "work_intervals": findings.get("work_intervals"),
               "hardware_samples": findings["hardware_samples"], "detail_window_seconds": detail["window_seconds"],
               "detail_truncated": detail["truncated"], "limits": limits,
               "files": {"timeline": str(timeline), "detail": str(root/"detail.json"), "raw": str(root/"system.pftrace"),
                         "workload_summary": str(work/"summary.json") if work_summary else None}}
    window_merged = _union(((r["ts"],r["dur"]) for r in gpu_detail), begin, stop)
    summary["detail_findings"] = {
        "recorded_cuda_ms": sum(b-a for a,b in window_merged)/1e6 if metadata.get("gpu_mode") == "deep" else None,
        "recorded_flow_count": len(flows),
        "longest_cuda_host_calls": [{"name":r["name"],"pid":r["pid"],"tid":r["tid"],
                                     "start_seconds":(r["ts"]-origin)/1e9,"wall_ms":r["dur"]/1e6}
                                    for r in sorted(api_detail,key=lambda r:r["dur"],reverse=True)[:5]],
        "application_calls": [{"stage": s["name"], "phase": s["phase"], "pid": s["pid"], "tid": s["tid"],
                               "start_seconds": (s["a"]-origin)/1e9, "wall_ms": (s["b"]-s["a"])/1e6}
                              for s in detail["work"] if s["name"] in {"model_batch","detector","pose","tracking_and_pose","face_id","pad","input_prepare"}],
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
    _render(root, summary, detail)
    return {"diagnosis": str(root/"diagnosis.json"), "timeline": str(timeline),
            "detail": str(root/"detail.json"), "report": str(root/"report.html"),
            "capture_complete": summary["capture_complete"],
            "workload_complete": summary["workload_complete"], "capture_health": summary["capture_health"],
            "top_cpu_processes": [{key:p[key] for key in ("upid","pid","label","cpu_percent_one_core","runnable_thread_ms","memory_peak_samples_bytes")} for p in processes[:8]],
            "runnable_threads": summary["runnable_threads"][:5],
            "detail_window_seconds": detail["window_seconds"], "detail_findings": summary["detail_findings"],
            "phase_results": {name: {key: cost.get(key) for key in ("processed_fps","recording_fps","recorded_cuda_busy_percent","gpu_clock_steps_hz","oc3_counter")}
                              for name,cost in phase_costs.items()}, "limits": limits}


def _render(root, summary, detail):
    template = Path(__file__).with_name("trace_report.html").read_text(encoding="utf-8")
    times = [json.loads(line) for line in (root/"timeline.jsonl").read_text().splitlines()]
    payload = json.dumps({"summary": summary, "detail": detail, "timeline": times}, separators=(",", ":")).replace("<", "\\u003c")
    (root/"report.html").write_text(template.replace("/*EVIDENCE*/null", payload), encoding="utf-8")
