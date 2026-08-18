"""Create a dependency-free synchronized HTML viewer for a replay run."""

from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
from typing import Any


_EVENT_IDENTITY_WINDOW_MS = 3_000.0


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _event_list(report: dict[str, Any]) -> list[dict[str, Any]]:
    events = report.get("confirmed_events")
    if isinstance(events, list) and events:
        return events
    results = report.get("results")
    if isinstance(results, dict) and isinstance(results.get("confirmed_events"), list):
        return results["confirmed_events"]
    candidate = report.get("transition_candidate")
    if isinstance(candidate, dict) and isinstance(candidate.get("confirmed_events"), list):
        return candidate["confirmed_events"]
    return []


def _state_payload(entry: dict[str, Any] | None) -> dict[str, Any]:
    if entry is None:
        return {"label": "track only", "kind": "track", "score": None, "reason": None}
    if entry.get("decision_status") == "accepted" and entry.get("decision_label"):
        return {
            "label": str(entry["decision_label"]),
            "kind": "known",
            "score": entry.get("decision_score"),
            "reason": None,
        }
    if entry.get("candidate_label"):
        return {
            "label": f"candidate: {entry['candidate_label']}",
            "kind": "candidate",
            "score": entry.get("candidate_score"),
            "reason": entry.get("face_rejection_reason"),
        }
    return {
        "label": "unknown",
        "kind": "unknown",
        "score": None,
        "reason": entry.get("face_rejection_reason"),
    }


def _event_stream(endpoint: dict[str, Any]) -> int | None:
    slot_id = str(endpoint.get("slot_id") or "").upper()
    if slot_id == "A":
        return 0
    if slot_id == "B":
        return 1
    role = endpoint.get("camera_role")
    if role == "inside":
        return 0
    if role == "outside":
        return 1
    return None


def _resolve_event_identities(
    events: list[dict[str, Any]],
    timeline: list[dict[str, Any]],
    pair_time_by_index: dict[int, float],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    accepted: list[dict[str, Any]] = []
    for item in timeline:
        if item.get("decision_status") != "accepted" or not item.get("decision_label"):
            continue
        pair_index = int(item["pair_index"])
        accepted.append(
            {
                "stream": int(item["stream"]),
                "track_id": int(item["track_id"]),
                "label": str(item["decision_label"]),
                "score": item.get("decision_score"),
                "time_ms": pair_time_by_index.get(
                    pair_index,
                    (pair_index - 1) * 1_000.0 / 30.0,
                ),
            }
        )

    resolved: list[dict[str, Any]] = []
    attached = 0
    for raw_event in events:
        event = dict(raw_event)
        existing_label = event.get("identity_label")
        if existing_label:
            event["identity_resolution"] = {
                "status": "attached",
                "method": "passage_event",
                "label": existing_label,
                "evidence": [],
            }
            attached += 1
            resolved.append(event)
            continue

        nearby: list[dict[str, Any]] = []
        for endpoint_name in ("source", "arrival"):
            endpoint = event.get(endpoint_name)
            if not isinstance(endpoint, dict):
                continue
            stream = _event_stream(endpoint)
            if stream is None:
                continue
            endpoint_ms = float(
                endpoint.get("timestamp_ms") or event.get("timestamp_ms") or 0.0
            )
            for identity in accepted:
                delta_ms = abs(float(identity["time_ms"]) - endpoint_ms)
                if (
                    identity["stream"] == stream
                    and delta_ms <= _EVENT_IDENTITY_WINDOW_MS
                ):
                    nearby.append(
                        {
                            **identity,
                            "endpoint": endpoint_name,
                            "delta_ms": delta_ms,
                        }
                    )

        labels = sorted({str(item["label"]) for item in nearby})
        evidence_by_track: dict[tuple[int, int, str], dict[str, Any]] = {}
        for item in nearby:
            key = (int(item["stream"]), int(item["track_id"]), str(item["label"]))
            evidence = evidence_by_track.setdefault(
                key,
                {
                    "stream": key[0],
                    "track_id": key[1],
                    "label": key[2],
                    "accepted_frames": 0,
                    "nearest_delta_ms": float(item["delta_ms"]),
                    "best_score": None,
                },
            )
            evidence["accepted_frames"] += 1
            evidence["nearest_delta_ms"] = min(
                float(evidence["nearest_delta_ms"]),
                float(item["delta_ms"]),
            )
            score = item.get("score")
            if isinstance(score, (int, float)):
                previous = evidence["best_score"]
                evidence["best_score"] = (
                    score if previous is None else max(previous, score)
                )

        evidence_rows = sorted(
            evidence_by_track.values(),
            key=lambda item: (item["stream"], item["nearest_delta_ms"], item["track_id"]),
        )
        if len(labels) == 1:
            event["identity_label"] = labels[0]
            event["identity_resolution"] = {
                "status": "attached",
                "method": "unique_nearby_accepted_face",
                "label": labels[0],
                "window_ms": _EVENT_IDENTITY_WINDOW_MS,
                "evidence": evidence_rows,
            }
            attached += 1
        else:
            reason = "no accepted face identity near either endpoint"
            if len(labels) > 1:
                reason = "multiple accepted identities near the passage endpoints"
            event["identity_resolution"] = {
                "status": "unresolved",
                "method": "unique_nearby_accepted_face",
                "reason": reason,
                "candidate_labels": labels,
                "window_ms": _EVENT_IDENTITY_WINDOW_MS,
                "evidence": evidence_rows,
            }
        resolved.append(event)

    return resolved, {
        "method": "unique_nearby_accepted_face",
        "window_ms": _EVENT_IDENTITY_WINDOW_MS,
        "attached_events": attached,
        "unresolved_events": len(resolved) - attached,
    }


def _build_payload(
    *,
    full_report: dict[str, Any],
    pair_rows: list[dict[str, Any]],
    passage_report: dict[str, Any],
) -> dict[str, Any]:
    timeline = full_report.get("identity_outcomes", {}).get("identity_timeline", [])
    identity_by_key = {
        (int(item["stream"]), int(item["pair_index"]), int(item["track_id"])): item
        for item in timeline
    }
    current_states: dict[tuple[int, int], dict[str, Any]] = {}
    pairs: list[dict[str, Any]] = []
    pair_time_by_index: dict[int, float] = {}
    spans: dict[tuple[int, int], dict[str, Any]] = {}
    for row in pair_rows:
        if row.get("record_type") != "pair":
            continue
        pair_index = int(row["pair_index"])
        positions = row.get("capture_positions") or []
        time_ms = float(
            (positions[0] if positions else {}).get("time_ms")
            or (pair_index - 1) * 1000 / 30
        )
        pair_time_by_index[pair_index] = time_ms
        streams: list[dict[str, Any]] = []
        for stream in row.get("streams") or []:
            stream_index = int(stream["stream"])
            position = positions[stream_index] if stream_index < len(positions) else {}
            tracks: list[dict[str, Any]] = []
            for track in stream.get("tracks") or []:
                track_id = int(track["track_id"])
                key = (stream_index, track_id)
                identity = identity_by_key.get((stream_index, pair_index, track_id))
                if identity is not None:
                    current_states[key] = _state_payload(identity)
                state = current_states.get(key, _state_payload(None))
                track_item = {**track, "state": state}
                tracks.append(track_item)
                span = spans.setdefault(
                    key,
                    {
                        "stream": stream_index,
                        "track_id": track_id,
                        "first_ms": time_ms,
                        "last_ms": time_ms,
                        "frames": 0,
                        "accepted_frames": 0,
                        "candidate_frames": 0,
                        "best_score": None,
                        "label": "unknown",
                    },
                )
                span["last_ms"] = time_ms
                span["frames"] += 1
                if state["kind"] == "known":
                    span["accepted_frames"] += 1
                    span["label"] = state["label"]
                elif state["kind"] == "candidate":
                    span["candidate_frames"] += 1
                    if span["label"] == "unknown":
                        span["label"] = state["label"]
                if isinstance(state.get("score"), (int, float)):
                    old = span["best_score"]
                    span["best_score"] = state["score"] if old is None else max(old, state["score"])
            streams.append(
                {
                    "stream": stream_index,
                    "frame_index": position.get("frame"),
                    "time_ms": position.get("time_ms"),
                    "track_count": int(stream.get("track_count") or 0),
                    "tracks": tracks,
                }
            )
        pairs.append({"pair_index": pair_index, "time_ms": time_ms, "streams": streams})

    events, identity_fusion = _resolve_event_identities(
        _event_list(passage_report),
        timeline,
        pair_time_by_index,
    )
    input_videos = full_report.get("input_videos") or []
    durations = [float(item.get("duration_seconds") or 0.0) for item in input_videos]
    return {
        "schema_version": 1,
        "duration_seconds": max(durations or [0.0]),
        "master_duration_seconds": durations[0] if durations else 0.0,
        "videos": input_videos,
        "pairs": pairs,
        "spans": sorted(spans.values(), key=lambda item: (item["first_ms"], item["stream"], item["track_id"])),
        "events": events,
        "identity_fusion": identity_fusion,
        "passage_alignment": passage_report.get("alignment"),
        "full_run": {
            "face_path": full_report.get("face_path"),
            "detector_model": full_report.get("detector_model")
            or full_report.get("run_metadata", {}).get("adaface_model_path"),
            "detector_task": full_report.get("detector_task"),
            "embedding_backend": full_report.get("embedding_backend"),
            "enrollment_labels": full_report.get("enrollment_labels"),
            "frame_accounting": full_report.get("frame_accounting"),
            "identity_outcomes": full_report.get("identity_outcomes"),
            "pipeline_pairs_per_second": full_report.get("pipeline_pairs_per_second"),
            "replay_pairs_per_second_including_read": full_report.get("replay_pairs_per_second_including_read"),
        },
    }


def _relative_media_path(media: Path, output: Path) -> str:
    return os.path.relpath(media.resolve(), output.parent.resolve()).replace("\\", "/")


def _html(payload: dict[str, Any], *, video_a: str, video_b: str) -> str:
    data = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).replace("</", "<\\/")
    title = "SmartCampus replay inspection"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
:root {{ color-scheme: dark; font: 14px system-ui, sans-serif; background:#0e1117; color:#e6edf3; }}
body {{ margin:0; padding:20px; }} h1 {{ margin:0 0 6px; font-size:22px; }}
.muted {{ color:#8b949e; }} .notice {{ padding:10px 12px; border:1px solid #30363d; background:#161b22; border-radius:8px; margin:12px 0; }}
.controls {{ display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin:12px 0; }}
button {{ background:#21262d; color:#e6edf3; border:1px solid #484f58; border-radius:6px; padding:7px 10px; cursor:pointer; }}
button:hover {{ border-color:#58a6ff; }} input[type=range] {{ flex:1; min-width:280px; }}
.videos {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }}
.pane {{ position:relative; background:#000; border:1px solid #30363d; border-radius:8px; overflow:hidden; }}
.pane video {{ display:block; width:100%; height:auto; }} .pane canvas {{ position:absolute; top:0; left:0; width:100%; height:auto; pointer-events:none; }}
.label {{ padding:7px 10px; background:#161b22; }} .grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; margin-top:14px; }}
.card {{ border:1px solid #30363d; border-radius:8px; overflow:hidden; background:#161b22; }} .card h2 {{ font-size:15px; margin:0; padding:10px; border-bottom:1px solid #30363d; }}
.card-body {{ padding:10px; }} table {{ width:100%; border-collapse:collapse; }} th,td {{ text-align:left; padding:5px 6px; border-bottom:1px solid #30363d; vertical-align:top; }}
.known {{ color:#7ee787; }} .candidate {{ color:#d29922; }} .unknown {{ color:#ff7b72; }} .track {{ color:#8b949e; }}
.event {{ display:flex; justify-content:space-between; align-items:center; gap:10px; padding:8px 0; border-bottom:1px solid #30363d; }}
.event-main {{ min-width:0; }} .event-meta {{ color:#8b949e; font-size:12px; margin-top:3px; }}
.badge {{ display:inline-block; margin-left:6px; padding:1px 5px; border:1px solid #2f6f45; border-radius:999px; color:#7ee787; font-size:11px; }}
.legend {{ display:flex; gap:14px; align-items:center; margin-top:8px; color:#8b949e; font-size:12px; }}
.legend-key {{ display:inline-flex; align-items:center; gap:5px; }} .legend-swatch {{ width:12px; height:12px; border-radius:3px; }}
@media (max-width:850px) {{ .videos,.grid {{ grid-template-columns:1fr; }} body {{ padding:10px; }} }}
</style></head><body>
<h1>SmartCampus replay inspection</h1>
<div class="muted">Synchronized dual-camera scrubber · ByteTrack + SCRFD/AdaFace face ID · replay-only inspection</div>
<div class="notice">This legacy capture has separate face and passage replays. The inspector attaches a name only when accepted face evidence within ±3 seconds of the passage endpoints resolves to one unique person; ambiguous events stay unresolved. Video alignment is normalized by duration because this capture predates capture-timestamp <code>sync.json</code>.</div>
<div class="controls"><button id="play">Play</button><button id="sync">Sync</button><input id="seek" type="range" min="0" max="{payload['master_duration_seconds']:.3f}" step="0.01" value="0"><span id="clock">0.00s</span></div>
<div class="videos">
  <div class="pane"><video id="a" src="{html.escape(video_a)}" preload="auto"></video><canvas id="ca"></canvas><div class="label">Camera A / inside</div></div>
  <div class="pane"><video id="b" src="{html.escape(video_b)}" preload="auto"></video><canvas id="cb"></canvas><div class="label">Camera B / outside</div></div>
</div>
<div class="legend"><span class="legend-key"><span class="legend-swatch" style="background:#35d04f"></span>Known ID</span><span class="legend-key"><span class="legend-swatch" style="background:#ff3b30"></span>Unknown / candidate</span></div>
<div class="grid"><section class="card"><h2>Current tracks</h2><div class="card-body"><div id="current" class="muted">Move the scrubber.</div></div></section>
<section class="card"><h2>Passage events</h2><div class="card-body" id="events"></div></section>
<section class="card"><h2>Track spans</h2><div class="card-body"><table><thead><tr><th>Cam</th><th>Track</th><th>Span</th><th>ID result</th><th>Accepted</th></tr></thead><tbody id="spans"></tbody></table></div></section>
<section class="card"><h2>Run summary</h2><div class="card-body" id="summary"></div></section></div>
<script>
const DATA = {data};
const A=document.getElementById('a'), B=document.getElementById('b'), seek=document.getElementById('seek'), clock=document.getElementById('clock');
const ca=document.getElementById('ca'), cb=document.getElementById('cb');
const POSE_EDGES=[[0,1],[0,2],[1,3],[2,4],[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
let currentTrackMarkup='';
const fmt=(n)=>Number.isFinite(n)?Number(n).toFixed(2):'—';
const esc=(s)=>String(s??'').replace(/[&<>"']/g,c=>({{ '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;' }}[c]));
const klass=(k)=>k==='known'?'known':k==='candidate'?'candidate':k==='unknown'?'unknown':'track';
function pairAt(t){{ let lo=0,hi=DATA.pairs.length-1,best=DATA.pairs[0]; while(lo<=hi){{let m=(lo+hi)>>1,p=DATA.pairs[m]; if(!best||Math.abs(p.time_ms/1000-t)<Math.abs(best.time_ms/1000-t))best=p; if(p.time_ms/1000<t)lo=m+1;else hi=m-1;}} return best; }}
function color(s,t){{ const n=(s+1)*1009+t*9176; return `hsl(${{Math.abs(n)%360}} 85% 65%)`; }}
function draw(video,canvas,stream,p){{const ctx=canvas.getContext('2d'),sw=video.videoWidth||1920,sh=video.videoHeight||1080,displayWidth=video.clientWidth||sw,dpr=Math.min(window.devicePixelRatio||1,1.5),w=Math.max(1,Math.min(sw,Math.round(displayWidth*dpr))),h=Math.max(1,Math.round(w*sh/sw));if(canvas.width!==w)canvas.width=w;if(canvas.height!==h)canvas.height=h;ctx.setTransform(w/sw,0,0,h/sh,0,0);ctx.clearRect(0,0,sw,sh);const s=(p?.streams||[]).find(x=>x.stream===stream);for(const tr of (s?.tracks||[])){{const [x1,y1,x2,y2]=tr.bbox,st=tr.state||{{label:'track only',kind:'track'}},known=st.kind==='known',accent=known?'#35d04f':'#ff3b30';ctx.strokeStyle=accent;ctx.lineWidth=Math.max(6,sw/220);ctx.strokeRect(x1,y1,x2-x1,y2-y1);const pose=tr.pose_keypoints;if(Array.isArray(pose)&&pose.length>=17){{ctx.strokeStyle='rgba(255,214,10,.9)';ctx.lineWidth=Math.max(2,sw/900);for(const [i,j] of POSE_EDGES){{const a=pose[i],b=pose[j];if(a&&b&&(a[2]??1)>0.25&&(b[2]??1)>0.25){{ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();}}}}for(const pt of pose){{if(pt&&(pt[2]??1)>0.25){{ctx.fillStyle='#ffd60a';ctx.beginPath();ctx.arc(pt[0],pt[1],Math.max(4,sw/300),0,Math.PI*2);ctx.fill();}}}}}}const label=`${{known?'ID: '+st.label:'UNKNOWN'}} · ${{stream?'B':'A'}} T${{tr.track_id}}${{st.score!=null?' · '+Number(st.score).toFixed(2):''}}${{tr.pose_direction?' · '+tr.pose_direction:''}}`;const fontSize=Math.max(28,sw/52),pad=Math.max(8,sw/160);ctx.font=`700 ${{fontSize}}px system-ui`;const tw=ctx.measureText(label).width,labelHeight=fontSize+pad*2,labelX=Math.min(Math.max(0,x1),Math.max(0,sw-tw-pad*2)),labelY=Math.max(labelHeight,y1);ctx.fillStyle=known?'rgba(18,93,44,.94)':'rgba(123,20,20,.94)';ctx.fillRect(labelX,labelY-labelHeight,tw+pad*2,labelHeight);ctx.fillStyle='#fff';ctx.fillText(label,labelX+pad,labelY-pad);}}}}
function render(t){{t=Math.max(0,Math.min(Number(seek.max),Number(t)||0));const p=pairAt(t),rows=[];seek.value=t;clock.textContent=fmt(t)+'s';draw(A,ca,0,p);draw(B,cb,1,p);for(const s of (p?.streams||[]))for(const tr of s.tracks||[]){{const st=tr.state||{{label:'track only',kind:'track'}};rows.push(`<div><b>${{s.stream?'B':'A'}} / T${{tr.track_id}}</b> <span class="${{klass(st.kind)}}">${{esc(st.label)}}</span>${{tr.pose_direction?' <span class="muted">pose '+esc(tr.pose_direction)+'</span>':''}}${{st.score!=null?' <span class="muted">score '+fmt(st.score)+'</span>':''}}${{st.reason?'<div class="muted">'+esc(st.reason)+'</div>':''}}</div>`);}}const markup=rows.join('')||'<span class="muted">No tracked person in this pair.</span>';if(markup!==currentTrackMarkup){{currentTrackMarkup=markup;document.getElementById('current').innerHTML=markup;}}}}
const SCRUB_SEEK_INTERVAL_MS=90;
const PLAYBACK_RATE_LIMIT=0.01,PLAYBACK_HARD_SEEK_DRIFT=0.35;
let scrubTarget=0,scrubRenderFrame=0,scrubSeekTimer=0,lastPlaybackPair=-1,resizeFrame=0;
function mappedTimes(t){{const p=pairAt(t),ap=(p?.streams||[]).find(s=>s.stream===0),bp=(p?.streams||[]).find(s=>s.stream===1);return{{a:ap?.time_ms!=null?ap.time_ms/1000:t,b:bp?.time_ms!=null?bp.time_ms/1000:t}};}}
function setVideoTime(video,time,precise){{if(!Number.isFinite(time)||Math.abs(video.currentTime-time)<0.015)return;if(!precise&&typeof video.fastSeek==='function')video.fastSeek(time);else video.currentTime=time;}}
function applyScrubSeek(precise=false){{scrubSeekTimer=0;const times=mappedTimes(scrubTarget);setVideoTime(A,times.a,precise);setVideoTime(B,times.b,precise);}}
function paintScrubTarget(){{scrubRenderFrame=0;render(scrubTarget);}}
function scheduleScrub(){{scrubTarget=Number(seek.value);A.pause();B.pause();B.playbackRate=1;document.getElementById('play').textContent='Play';if(!scrubRenderFrame)scrubRenderFrame=requestAnimationFrame(paintScrubTarget);if(!scrubSeekTimer)scrubSeekTimer=setTimeout(applyScrubSeek,SCRUB_SEEK_INTERVAL_MS);}}
function finishScrub(){{scrubTarget=Number(seek.value);if(scrubSeekTimer)clearTimeout(scrubSeekTimer);scrubSeekTimer=0;if(scrubRenderFrame)cancelAnimationFrame(scrubRenderFrame);scrubRenderFrame=0;render(scrubTarget);applyScrubSeek(true);}}
seek.addEventListener('input',scheduleScrub);seek.addEventListener('change',finishScrub);document.getElementById('sync').onclick=finishScrub;
window.addEventListener('resize',()=>{{if(!resizeFrame)resizeFrame=requestAnimationFrame(()=>{{resizeFrame=0;render(Number(seek.value));}});}});
function paintLoop(){{if(!A.paused){{const p=pairAt(A.currentTime),bp=(p?.streams||[]).find(s=>s.stream===1),targetB=bp?.time_ms!=null?bp.time_ms/1000:A.currentTime,drift=targetB-B.currentTime;if(Math.abs(drift)>PLAYBACK_HARD_SEEK_DRIFT){{B.currentTime=targetB;B.playbackRate=1;}}else if(Math.abs(drift)>0.04)B.playbackRate=Math.max(1-PLAYBACK_RATE_LIMIT,Math.min(1+PLAYBACK_RATE_LIMIT,1+drift*.08));else B.playbackRate=1;if(p?.pair_index!==lastPlaybackPair){{lastPlaybackPair=p?.pair_index??-1;render(A.currentTime);}}else{{seek.value=A.currentTime;clock.textContent=fmt(A.currentTime)+'s';}}}}window.requestAnimationFrame(paintLoop);}}
window.requestAnimationFrame(paintLoop);
document.getElementById('play').onclick=()=>{{if(A.paused){{const times=mappedTimes(A.currentTime);setVideoTime(B,times.b,true);B.playbackRate=1;A.play();B.play();document.getElementById('play').textContent='Pause';}}else{{A.pause();B.pause();B.playbackRate=1;document.getElementById('play').textContent='Play';}}}};
for(const e of DATA.events){{const t=Number(e.timestamp_ms||0)/1000,res=e.identity_resolution||{{}},source=e.source||{{}},arrival=e.arrival||{{}};const endpoints=[source,arrival].filter(x=>x&&x.slot_id).map(x=>`${{esc(x.slot_id)}} T${{esc(x.track_id)}}`).join(' → ');const attached=res.status==='attached';const detail=attached?(res.method==='passage_event'?'identity carried by passage event':'face-linked from accepted replay evidence'):(res.reason||'identity unresolved');const row=document.createElement('div');row.className='event';row.innerHTML=`<div class="event-main"><div><b class="${{e.direction==='entry'?'known':'candidate'}}">${{esc(e.direction||'passage')}}</b> · ${{fmt(t)}}s · <b class="${{attached?'known':'unknown'}}">${{esc(e.identity_label||'identity unresolved')}}</b>${{attached?'<span class="badge">verified ID</span>':''}}</div><div class="event-meta">${{endpoints?endpoints+' · ':''}}${{esc(detail)}}</div></div><button>Jump</button>`;row.querySelector('button').onclick=()=>{{seek.value=t;finishScrub();}};document.getElementById('events').appendChild(row);}} if(!DATA.events.length)document.getElementById('events').innerHTML='<span class="muted">No passage events in saved report.</span>';
for(const s of DATA.spans){{const tr=document.createElement('tr');tr.innerHTML=`<td>${{s.stream?'B':'A'}}</td><td>T${{s.track_id}}</td><td>${{fmt(s.first_ms/1000)}}–${{fmt(s.last_ms/1000)}}s</td><td class="${{klass(s.accepted_frames?'known':s.candidate_frames?'candidate':'unknown')}}">${{esc(s.label)}}${{s.best_score!=null?' ('+fmt(s.best_score)+')':''}}</td><td>${{s.accepted_frames}} / ${{s.frames}}</td>`;document.getElementById('spans').appendChild(tr);}}
const io=DATA.full_run.identity_outcomes||{{}},fa=DATA.full_run.frame_accounting||{{}},fusion=DATA.identity_fusion||{{}};document.getElementById('summary').innerHTML=`<div><b>Frames:</b> ${{fa.processed_pairs??'—'}} pairs at native rate</div><div><b>Detector:</b> ${{esc(DATA.full_run.detector_model||'unknown')}} · task=${{esc(DATA.full_run.detector_task||'unknown')}}</div><div><b>ByteTrack IDs:</b> ${{(DATA.spans.filter(s=>s.stream===0).length)}} A / ${{(DATA.spans.filter(s=>s.stream===1).length)}} B</div><div><b>Named passages:</b> <span class="known">${{fusion.attached_events??0}}</span> / ${{DATA.events.length}} <span class="muted">(${{fusion.unresolved_events??0}} unresolved)</span></div><div><b>Face candidate frames:</b> ${{JSON.stringify(io.candidate_label_frame_counts||{{}})}}</div><div><b>Accepted ID frames:</b> ${{JSON.stringify(io.accepted_label_frame_counts||{{}})}}</div><div><b>Pipeline:</b> ${{fmt(DATA.full_run.pipeline_pairs_per_second)}} pairs/s</div><div class="muted" style="margin-top:8px">Enrollment: ${{esc((DATA.full_run.enrollment_labels||[]).join(', ')||'none')}} · ${{esc(DATA.full_run.embedding_backend||'')}}</div>`;
render(0);
</script></body></html>"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-a", type=Path, required=True)
    parser.add_argument("--video-b", type=Path, required=True)
    parser.add_argument("--full-report", type=Path, required=True)
    parser.add_argument("--pair-log", type=Path, required=True)
    parser.add_argument("--passage-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = _build_payload(
        full_report=json.loads(args.full_report.read_text(encoding="utf-8")),
        pair_rows=_read_jsonl(args.pair_log),
        passage_report=json.loads(args.passage_report.read_text(encoding="utf-8")),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        _html(
            payload,
            video_a=_relative_media_path(args.video_a, args.output),
            video_b=_relative_media_path(args.video_b, args.output),
        ),
        encoding="utf-8",
    )
    print(f"wrote {args.output} ({len(payload['pairs'])} pairs, {len(payload['spans'])} track spans)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
