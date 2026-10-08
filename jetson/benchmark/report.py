"""Read measurements once; report and comparison share this reader."""
from __future__ import annotations

from collections import defaultdict
import gzip
import html
import json
from pathlib import Path

import numpy as np


def stats(values) -> dict:
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    return {"samples":len(finite),"mean":float(np.mean(finite)),
            "p50":float(np.percentile(finite,50)),"p95":float(np.percentile(finite,95)),
            "max":max(finite)} if finite else {"samples":0,"mean":None,"p50":None,"p95":None,"max":None}


def rows(path: Path):
    if path.is_file():
        handle = path.open(encoding="utf-8")
    else:
        handle = gzip.open(path.with_suffix(path.suffix + ".gz"), "rt", encoding="utf-8")
    with handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _recording_policy(root: Path) -> dict | None:
    """Return the effective live recorder policy saved before the run."""
    path = root / "recording-preflight.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    settings = payload.get("settings")
    return dict(settings) if isinstance(settings, dict) else None


def summarize(root: Path) -> tuple[dict,list,list]:
    from pipeline.production.recording.timing import load_timing_rows

    result = json.loads((root/"result.json").read_text())
    scenario = json.loads((root/"scenario.json").read_text())
    resources = list(rows(root/"resources.jsonl"))
    by_phase = defaultdict(list)
    stages = defaultdict(lambda: defaultdict(list))
    for row in resources:
        by_phase[row["phase"]].append(row)
    events = list(rows(root/"stages.jsonl"))
    for event in events:
        stages[event["phase"]][event["stage"]].append(event)
    phases = {}
    missing = []
    written_at = []
    dropped_pairs = 0
    recording_failures = []
    for path in (root/"recordings").glob("*/manifest.json"):
        manifest = json.loads(path.read_text())
        state = manifest.get("state")
        if manifest.get("error") or state not in (None, "complete"):
            error = manifest.get("error") or f"Session is {state}"
            recording_failures.append({"session":path.parent.name,"error":error})
            missing.append(f"Recording: {path.parent.name}: {error}")
        if not all((path.parent/f"camera_{slot}.mp4").is_file() and
                   (path.parent/f"camera_{slot}.mp4").stat().st_size for slot in ("a","b")):
            continue
        anchor = manifest.get("timing",{}).get("anchor",{}).get("monotonic_ns")
        if anchor is None:
            continue
        for row in load_timing_rows(path.parent,manifest):
            if row.get("engine_run_id") == result.get("run_id") and row.get("recorded_monotonic_offset_ms") is not None:
                written_at.append(int(anchor)+int(row["recorded_monotonic_offset_ms"]*1e6))
        dropped_pairs += manifest.get("dropped_pairs",0)
    written_at.sort()
    for index, definition in enumerate(scenario["phases"]):
        name = definition["name"]
        phase = by_phase[name]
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
        for stage, stage_events in stages[name].items():
            if stage in ("preview_delivery", "client_failure"):
                continue  # Delivery points measure rate and gaps, not CPU cost.
            timing[stage] = {"calls":len(stage_events),"items":sum(event["count"] for event in stage_events),
                "wall_ms":stats((event["end"]["wall_ns"]-event["start"]["wall_ns"])/1e6 for event in stage_events),
                "thread_cpu_ms":stats((event["end"]["thread_cpu_ns"]-event["start"]["thread_cpu_ns"])/1e6 for event in stage_events)}
        client_failures = ({client:sum(event.get("client") == client for event in stages[name]["client_failure"]
                           if phase_start <= event["end"]["wall_ns"] < phase_end)
                           for client in ("preview", "status", "attendance")}
                           if result.get("client_failure_trace") else None)
        checks = {"detector":bool(timing.get("detector",{}).get("items"))}
        passage = [row.get("passage") or {} for row in phase]
        inferences = [row["inference_total"] for row in passage if row.get("inference_total") is not None]
        inference_count = max(inferences)-min(inferences) if inferences else None
        # Submission alone does not prove that the worker ran its model.
        checks["passage"] = inference_count is not None and inference_count > 0
        deliveries = defaultdict(list)
        for event in stages[name]["preview_delivery"]:
            if phase_start <= event["end"]["wall_ns"] < phase_end:
                deliveries[event["slot"],event["viewer"]].append(event)
        preview = {}
        for slot in ("A","B"):
            for viewer in range(definition.get("viewers",0)):
                frames = sorted(deliveries[slot,viewer],key=lambda event:event["end"]["wall_ns"])
                times = [phase_start]+[event["end"]["wall_ns"] for event in frames]+[phase_end]
                amount = sum(event["bytes"] for event in frames)
                key = f"{slot}_{viewer}"
                known = bool(result.get("viewer_delivery_trace"))
                preview[key] = {"known":known,"frames":len(frames) if known else None,
                    "fps":len(frames)/duration if known and duration > 0 else None,
                    "bytes":amount if known else None,
                    "mbps":amount*8/duration/1e6 if known and duration > 0 else None,
                    "gap_ms":stats((b-a)/1e6 for a,b in zip(times,times[1:])) if known else stats([]),
                    "source_age_ms":stats(event.get("source_age_ms") for event in frames)}
                if known:
                    checks[f"preview_{key}"] = bool(frames)
        for slot in ("A","B"):
            # A few frames at phase start must not hide a later camera failure.
            checks[f"camera_{slot}"] = bool(phase) and all(
                row.get("streams",{}).get(slot,{}).get("processed",{}).get("current_2s",0) > 0 for row in phase)
        checks["engine_owner"] = bool(phase) and all(
            row.get("status_run_id") == result.get("run_id") and result.get("run_id") for row in phase)
        checks["recording"] = bool(phase) and all(
            (row.get("recorder") or {}).get("health_allowed") and
            (row.get("recorder") or {}).get("effective_fps",0) > 0 for row in phase)
        checks["recording"] = checks["recording"] and bool(pairs)
        if definition.get("people",0):
            checks["pose"] = bool(timing.get("pose",{}).get("items"))
        if definition["faces"]:
            checks.update({stage:bool(timing.get(stage,{}).get("items")) for stage in ("face_id","pad")})
        if definition["enrollment_images"]:
            checks["enrollment"] = any(
                event["count"] == event.get("requested",definition["enrollment_images"])
                and event["count"] > 0 and event.get("finished_phase",name) == name
                for event in stages[name]["enrollment_request"])
        for key, value in checks.items():
            if not value:
                missing.append(f"{name}: {key} did not complete")
        phases[name] = {"requested":definition,"coverage":checks,
            "preview":preview,
            "client_failures":client_failures,
            "passage_inferences":inference_count,
            "passage_worker_lag_ms":stats(row.get("worker",{}).get("lag_ms",{}).get("current_2s") for row in passage),
            "cpu_percent":stats(row["cpu_percent"] for row in phase),
            "gpu_percent":stats(row["gpu_percent"] for row in phase),
            "board_power_w":stats(row.get("power",{}).get("board_power_w") for row in phase),
            "memory_used_mib":stats(row["memory"]["memory_used_bytes"]/1024**2 for row in phase),
            "processed_fps":{slot:stats(row.get("streams",{}).get(slot,{}).get("processed",{}).get("current_2s") for row in phase) for slot in ("A","B")},
            "capture_fps":{slot:stats(row.get("streams",{}).get(slot,{}).get("capture_health",{}).get("capture_freshness",{}).get("current_delivered_fps") for row in phase) for slot in ("A","B")},
            "unique_frame_fps":{slot:stats(row.get("streams",{}).get(slot,{}).get("capture_health",{}).get("capture_freshness",{}).get("current_unique_fps") for row in phase) for slot in ("A","B")},
            "prepared_fps":{slot:stats(row.get("streams",{}).get(slot,{}).get("capture_health",{}).get("capture",{}).get("current_2s") for row in phase) for slot in ("A","B")},
            "frame_age_ms":{slot:stats(row.get("streams",{}).get(slot,{}).get("capture_health",{}).get("latest_frame_age_ms") for row in phase) for slot in ("A","B")},
            "recording_target_fps":stats((row.get("recorder") or {}).get("effective_fps") for row in phase),
            "recording_written_pairs":len(pairs),
            "recording_written_fps":len(pairs)/duration if duration > 0 else None,
            "recording_pair_gap_ms":stats((b-a)/1e6 for a,b in zip(pairs,pairs[1:])),
            "recording_stop_reasons":sorted({reason for row in phase for reason in (row.get("recorder") or {}).get("health_reasons",[])}),
            "stages":timing}
    counts = result["counts"]
    required = ["passage_submit","http_status","http_attendance"]
    if any(p["faces"] for p in scenario["phases"]):required.append("attendance_events")
    if any(p.get("viewers",0) for p in scenario["phases"]):required.extend(("preview_frames_A","preview_frames_B"))
    for stage in required:
        if not counts.get(stage):
            missing.append(f"{stage}: no executed work")
    recorder = result.get("recorder") or {}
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
    summary = {"run":str(root.resolve()),"scope":result["scope"],"scenario_sha256":result["scenario_sha256"],
        "coverage_complete":not missing,"missing_work":missing,"services_restored":restored,
        "semantic_replacements":result["semantic_replacements"],"omitted":result["omitted"],
        "added_costs":result["added_costs"], "counts":counts,"recorder_error":recorder.get("last_error"),
        "settings":result.get("settings"),"recording_policy":_recording_policy(root),
        "resolved_settings":result.get("resolved_settings"),
        "viewer_delivery_trace":bool(result.get("viewer_delivery_trace")),
        "client_failure_trace":bool(result.get("client_failure_trace")),
        "service_settings":result.get("service_settings"),
        "software":result.get("software"),"provenance":result.get("provenance"),
        "sampling_gap_ms":stats((b["wall_ns"]-a["wall_ns"])/1e6 for a,b in zip(resources,resources[1:])),
        "recording_written_pairs":len(written_at),"recording_dropped_pairs":dropped_pairs,
        "recording_failures":recording_failures,
        "phases":phases}
    return summary, resources, events


def report_run(root: Path) -> dict:
    root = root.resolve()
    summary, resources, events = summarize(root)
    (root/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    # A self-contained viewer; no dependency, remote scripts or server required.
    # Trace CPU/wall timings and device load are separate measurements.
    data = [{"t":(row["wall_ns"]-resources[0]["wall_ns"])/1e9,"phase":row["phase"],
             "cpu":row["cpu_percent"],"gpu":row["gpu_percent"],
             "memory":100*row["memory"]["memory_used_bytes"]/row["memory"]["memory_total_bytes"]} for row in resources]
    origin = resources[0]["wall_ns"] if resources else 0
    spans = [{"stage":event["stage"],"phase":event["phase"],
              "start":(event["start"]["wall_ns"]-origin)/1e9,"end":(event["end"]["wall_ns"]-origin)/1e9}
             for event in events]
    body = """<!doctype html><meta charset="utf-8"><title>Jetson benchmark</title>
<style>body{font:16px system-ui;margin:32px;background:#111820;color:#e4eaf0}canvas{width:100%;height:360px;background:#1b2733}pre{white-space:pre-wrap}button{margin:12px;padding:8px}h1{font-size:24px}</style>
<h1>Jetson benchmark</h1><p>Device load over time. CPU: blue. GPU: orange. Memory: green. Move the pointer to inspect a sample.</p>
<label>Time window <select id="window"><option value="1">1 second</option><option value="5">5 seconds</option><option value="30">30 seconds</option><option value="0" selected>Full run</option></select></label>
<label>Start time <input id="start" type="range" min="0" step="0.1" value="0"></label>
<canvas id="load"></canvas><p id="point"></p><h2>Stage work over time</h2><canvas id="stages"></canvas>
<p>Each bar shows a call from start to finish. Bars can overlap. Stage elapsed time includes waiting. Thread CPU time measures work on that thread. Device GPU load does not give exact stage GPU ownership. Runtime status refreshes more slowly than resource samples.</p>
<details><summary>Phase results and executed work</summary><pre>SUMMARY</pre></details>
<script>const data=DATA,spans=SPANS,c=document.querySelector('#load'),x=c.getContext('2d'),p=document.getElementById('point'),s=document.querySelector('#stages'),z=s.getContext('2d'),start=document.querySelector('#start'),windowSize=document.querySelector('#window');
const lanes=[...new Set(spans.map(v=>v.stage))];start.max=data.at(-1)?.t||0;
function range(){const a=+start.value,n=+windowSize.value;return [a,n||Math.max(1,(data.at(-1)?.t||0)-a)]}
function draw(){const [a,n]=range();c.width=c.clientWidth*devicePixelRatio;c.height=360*devicePixelRatio;const w=c.width,h=c.height;x.clearRect(0,0,w,h);if(!data.length)return;
for(const [key,color]of [['cpu','#78baff'],['gpu','#ffb465'],['memory','#66d6a0']]){x.strokeStyle=color;x.beginPath();let active=false;for(const d of data){if(d.t<a||d.t>a+n||d[key]==null){active=false;continue}const px=(d.t-a)/n*w,py=h-d[key]/100*h;if(active)x.lineTo(px,py);else x.moveTo(px,py);active=true}x.stroke()}
s.style.height=`${Math.max(60,lanes.length*24)}px`;s.width=s.clientWidth*devicePixelRatio;s.height=s.clientHeight*devicePixelRatio;z.scale(devicePixelRatio,devicePixelRatio);z.font='12px system-ui';
const left=170,width=s.clientWidth-left;lanes.forEach((lane,i)=>{z.fillStyle='#e4eaf0';z.fillText(lane,4,i*24+17)});z.save();z.beginPath();z.rect(left,0,width,s.clientHeight);z.clip();
for(const v of spans){if(v.end<a||v.start>a+n)continue;const px=left+(v.start-a)/n*width,py=lanes.indexOf(v.stage)*24;z.fillStyle='#78baff';z.fillRect(px,py+5,Math.max(1,(v.end-v.start)/n*width),14)}z.restore()}
c.onpointermove=e=>{if(!data.length)return;const [a,n]=range(),t=a+(e.offsetX/c.clientWidth)*n,d=data.reduce((a,b)=>Math.abs(a.t-t)<Math.abs(b.t-t)?a:b);const active=[...new Set(spans.filter(v=>v.start<=t&&v.end>=t).map(v=>v.stage))];p.textContent=`${t.toFixed(3)} s | ${d.phase} | CPU ${d.cpu?.toFixed(1)??'unknown'}% | GPU ${d.gpu?.toFixed(1)??'unknown'}% | Memory ${d.memory.toFixed(1)}% | Active: ${active.join(', ')||'no traced call'}`};start.oninput=draw;windowSize.onchange=draw;window.onresize=draw;draw();</script>"""
    body = body.replace("SUMMARY",html.escape(json.dumps(summary,indent=2))).replace("SPANS",json.dumps(spans).replace("<","\\u003c")).replace("DATA",json.dumps(data).replace("<","\\u003c"))
    (root/"report.html").write_text(body,encoding="utf-8")
    return summary


def compare_runs(reference: Path, candidate: Path) -> dict:
    left,_,_ = summarize(reference)
    right,_,_ = summarize(candidate)
    same = left["scenario_sha256"] == right["scenario_sha256"]
    reasons = [] if same else ["The workloads differ"]
    if not left["coverage_complete"] or not right["coverage_complete"]:
        reasons.append("At least one run has incomplete coverage")
    changes = {}
    settings_field = "resolved_settings" if left.get("resolved_settings") and right.get("resolved_settings") else "settings"
    for field in (settings_field,"recording_policy","service_settings","software","semantic_replacements","omitted","added_costs","viewer_delivery_trace"):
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
            # The saved manifest already contains the exact changed inputs.
            # Show them so a worker does not have to compare opaque digests.
            if "files" in first and "files" in second:
                before = {item["path"]:item.get("sha256") for item in first["files"]}
                after = {item["path"]:item.get("sha256") for item in second["files"]}
                changes[section]["files"] = [
                    {"path":path,"reference_sha256":before.get(path),"candidate_sha256":after.get(path)}
                    for path in sorted(before.keys() | after.keys())
                    if path not in before or path not in after or before[path] != after[path]
                ]
    if left["scope"] != right["scope"] or any(field in changes for field in ("semantic_replacements","omitted","added_costs")):
        reasons.append("Measurement scope differs")
    differences = {}
    for name in left["phases"].keys() & right["phases"].keys():
        differences[name] = {}
        for field in ("cpu_percent","gpu_percent","memory_used_mib","board_power_w"):
            a,b = left["phases"][name][field]["mean"],right["phases"][name][field]["mean"]
            differences[name][field] = None if a is None or b is None else b-a
        differences[name]["processed_fps"] = {}
        for slot in ("A","B"):
            a,b = left["phases"][name]["processed_fps"][slot]["mean"],right["phases"][name]["processed_fps"][slot]["mean"]
            differences[name]["processed_fps"][slot] = None if a is None or b is None else b-a
    return {"comparable":not reasons,"reasons":reasons,"reference":left["run"],"candidate":right["run"],
            "changed_inputs":changes,"candidate_minus_reference":differences}
