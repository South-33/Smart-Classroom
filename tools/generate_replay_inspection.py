"""Create a dependency-free synchronized HTML viewer for a replay run."""

from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
from typing import Any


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
    spans: dict[tuple[int, int], dict[str, Any]] = {}
    for row in pair_rows:
        if row.get("record_type") != "pair":
            continue
        pair_index = int(row["pair_index"])
        positions = row.get("capture_positions") or []
        time_ms = float((positions[0] if positions else {}).get("time_ms") or (pair_index - 1) * 1000 / 30)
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

    input_videos = full_report.get("input_videos") or []
    durations = [float(item.get("duration_seconds") or 0.0) for item in input_videos]
    return {
        "schema_version": 1,
        "duration_seconds": max(durations or [0.0]),
        "master_duration_seconds": durations[0] if durations else 0.0,
        "videos": input_videos,
        "pairs": pairs,
        "spans": sorted(spans.values(), key=lambda item: (item["first_ms"], item["stream"], item["track_id"])),
        "events": _event_list(passage_report),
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
.videos {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; }}
.pane {{ position:relative; background:#000; border:1px solid #30363d; border-radius:8px; overflow:hidden; }}
.pane video {{ display:block; width:100%; height:auto; }} .pane canvas {{ position:absolute; inset:0; width:100%; height:100%; pointer-events:none; }}
.label {{ padding:7px 10px; background:#161b22; }} .grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; margin-top:14px; }}
.card {{ border:1px solid #30363d; border-radius:8px; overflow:hidden; background:#161b22; }} .card h2 {{ font-size:15px; margin:0; padding:10px; border-bottom:1px solid #30363d; }}
.card-body {{ padding:10px; }} table {{ width:100%; border-collapse:collapse; }} th,td {{ text-align:left; padding:5px 6px; border-bottom:1px solid #30363d; vertical-align:top; }}
.known {{ color:#7ee787; }} .candidate {{ color:#d29922; }} .unknown {{ color:#ff7b72; }} .track {{ color:#8b949e; }}
.event {{ display:flex; justify-content:space-between; gap:10px; padding:6px 0; border-bottom:1px solid #30363d; }}
@media (max-width:850px) {{ .videos,.grid {{ grid-template-columns:1fr; }} body {{ padding:10px; }} }}
</style></head><body>
<h1>SmartCampus replay inspection</h1>
<div class="muted">Synchronized dual-camera scrubber · ByteTrack + SCRFD/AdaFace face ID · replay-only inspection</div>
<div class="notice">The face run is the current full replay. Passage events come from the saved session passage replay because the benchmark intentionally omits live passage reconciliation/status publication. The capture is legacy-aligned by normalized duration; it has no capture-timestamp <code>sync.json</code>.</div>
<div class="controls"><button id="play">Play</button><button id="sync">Sync</button><input id="seek" type="range" min="0" max="{payload['master_duration_seconds']:.3f}" step="0.01" value="0"><span id="clock">0.00s</span></div>
<div class="videos">
  <div class="pane"><video id="a" src="{html.escape(video_a)}" preload="metadata"></video><canvas id="ca"></canvas><div class="label">Camera A / inside</div></div>
  <div class="pane"><video id="b" src="{html.escape(video_b)}" preload="metadata"></video><canvas id="cb"></canvas><div class="label">Camera B / outside</div></div>
</div>
<div class="grid"><section class="card"><h2>Current tracks</h2><div class="card-body"><div id="current" class="muted">Move the scrubber.</div></div></section>
<section class="card"><h2>Passage events</h2><div class="card-body" id="events"></div></section>
<section class="card"><h2>Track spans</h2><div class="card-body"><table><thead><tr><th>Cam</th><th>Track</th><th>Span</th><th>ID result</th><th>Accepted</th></tr></thead><tbody id="spans"></tbody></table></div></section>
<section class="card"><h2>Run summary</h2><div class="card-body" id="summary"></div></section></div>
<script>
const DATA = {data};
const A=document.getElementById('a'), B=document.getElementById('b'), seek=document.getElementById('seek'), clock=document.getElementById('clock');
const ca=document.getElementById('ca'), cb=document.getElementById('cb');
const fmt=(n)=>Number.isFinite(n)?Number(n).toFixed(2):'—';
const esc=(s)=>String(s??'').replace(/[&<>"']/g,c=>({{ '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;' }}[c]));
const klass=(k)=>k==='known'?'known':k==='candidate'?'candidate':k==='unknown'?'unknown':'track';
function pairAt(t){{ let lo=0,hi=DATA.pairs.length-1,best=DATA.pairs[0]; while(lo<=hi){{let m=(lo+hi)>>1,p=DATA.pairs[m]; if(!best||Math.abs(p.time_ms/1000-t)<Math.abs(best.time_ms/1000-t))best=p; if(p.time_ms/1000<t)lo=m+1;else hi=m-1;}} return best; }}
function color(s,t){{ const n=(s+1)*1009+t*9176; return `hsl(${{Math.abs(n)%360}} 85% 65%)`; }}
function draw(video,canvas,stream,t){{ const ctx=canvas.getContext('2d'), p=pairAt(t), w=video.videoWidth||1920,h=video.videoHeight||1080; canvas.width=w;canvas.height=h;ctx.clearRect(0,0,w,h); const s=(p?.streams||[]).find(x=>x.stream===stream); const edges=[[0,1],[0,2],[1,3],[2,4],[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]]; for(const tr of (s?.tracks||[])){{ const [x1,y1,x2,y2]=tr.bbox, st=tr.state||{{label:'track only',kind:'track'}}; ctx.strokeStyle=color(stream,tr.track_id);ctx.lineWidth=Math.max(3,w/600);ctx.strokeRect(x1,y1,x2-x1,y2-y1); const pose=tr.pose_keypoints; if(Array.isArray(pose)&&pose.length>=17){{ctx.strokeStyle='rgba(255,214,10,.9)';ctx.lineWidth=Math.max(2,w/900);for(const [i,j] of edges){{const a=pose[i],b=pose[j];if(a&&b&&(a[2]??1)>0.25&&(b[2]??1)>0.25){{ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();}}}}for(const pt of pose){{if(pt&&(pt[2]??1)>0.25){{ctx.fillStyle='#ffd60a';ctx.beginPath();ctx.arc(pt[0],pt[1],Math.max(4,w/300),0,Math.PI*2);ctx.fill();}}}}}} const label=`${{stream?'B':'A'}} T${{tr.track_id}} · ${{st.label}}${{st.score!=null?' · '+Number(st.score).toFixed(2):''}}${{tr.pose_direction?' · '+tr.pose_direction:''}}`;ctx.font=`${{Math.max(18,w/75)}}px system-ui`;const tw=ctx.measureText(label).width;ctx.fillStyle='rgba(0,0,0,.72)';ctx.fillRect(x1,y1-Math.max(25,w/55),tw+12,Math.max(25,w/55));ctx.fillStyle=st.kind==='known'?'#7ee787':st.kind==='candidate'?'#d29922':'#fff';ctx.fillText(label,x1+6,y1-7); }} }}
function render(t){{ t=Math.max(0,Math.min(Number(seek.max),Number(t)||0)); seek.value=t; clock.textContent=fmt(t)+'s'; draw(A,ca,0,t);draw(B,cb,1,t); const p=pairAt(t), rows=[]; for(const s of (p?.streams||[])) for(const tr of s.tracks||[]){{const st=tr.state||{{label:'track only',kind:'track'}}; rows.push(`<div><b>${{s.stream?'B':'A'}} / T${{tr.track_id}}</b> <span class="${{klass(st.kind)}}">${{esc(st.label)}}</span>${{tr.pose_direction?' <span class="muted">pose '+esc(tr.pose_direction)+'</span>':''}}${{st.score!=null?' <span class="muted">score '+fmt(st.score)+'</span>':''}}${{st.reason?'<div class="muted">'+esc(st.reason)+'</div>':''}}</div>`);}} document.getElementById('current').innerHTML=rows.join('')||'<span class="muted">No tracked person in this pair.</span>'; }}
let scrubTarget=0, scrubBusy=false;
function seekVideo(video,time){{ return new Promise(resolve=>{{ if(Math.abs(video.currentTime-time)<0.01){{ resolve(); return; }} let finished=false; const done=()=>{{ if(finished)return; finished=true; clearTimeout(timer); video.removeEventListener('seeked',done); video.removeEventListener('error',done); resolve(); }}; const timer=setTimeout(done,500); video.addEventListener('seeked',done,{{once:true}}); video.addEventListener('error',done,{{once:true}}); video.currentTime=time; }}); }}
async function flushScrub(){{ if(scrubBusy)return; scrubBusy=true; A.pause(); B.pause(); while(true){{ const t=scrubTarget, p=pairAt(t), ap=(p?.streams||[]).find(s=>s.stream===0), bp=(p?.streams||[]).find(s=>s.stream===1); const at=ap?.time_ms!=null?ap.time_ms/1000:t, bt=bp?.time_ms!=null?bp.time_ms/1000:t; render(t); await Promise.all([seekVideo(A,at),seekVideo(B,bt)]); render(t); if(Math.abs(scrubTarget-t)<0.005)break; }} scrubBusy=false; }}
function syncVideos(){{ scrubTarget=Number(seek.value); flushScrub(); }}
seek.addEventListener('input',syncVideos); document.getElementById('sync').onclick=syncVideos;
function paintLoop(){{ if(!A.paused){{ const p=pairAt(A.currentTime), bp=(p?.streams||[]).find(s=>s.stream===1); if(bp?.time_ms!=null && Math.abs(B.currentTime-bp.time_ms/1000)>0.05) B.currentTime=bp.time_ms/1000; seek.value=A.currentTime; render(A.currentTime); }} window.requestAnimationFrame(paintLoop); }}
window.requestAnimationFrame(paintLoop);
document.getElementById('play').onclick=()=>{{if(A.paused){{A.play();B.play();document.getElementById('play').textContent='Pause';}}else{{A.pause();B.pause();document.getElementById('play').textContent='Play';}}}};
for(const e of DATA.events){{const t=Number(e.timestamp_ms||0)/1000;const row=document.createElement('div');row.className='event';row.innerHTML=`<span><b class="${{e.direction==='entry'?'known':'candidate'}}">${{esc(e.direction||'passage')}}</b> · ${{fmt(t)}}s · ${{esc(e.identity_label||'identity not attached')}}</span><button>Jump</button>`;row.querySelector('button').onclick=()=>{{seek.value=t;syncVideos();}};document.getElementById('events').appendChild(row);}} if(!DATA.events.length)document.getElementById('events').innerHTML='<span class="muted">No passage events in saved report.</span>';
for(const s of DATA.spans){{const tr=document.createElement('tr');tr.innerHTML=`<td>${{s.stream?'B':'A'}}</td><td>T${{s.track_id}}</td><td>${{fmt(s.first_ms/1000)}}–${{fmt(s.last_ms/1000)}}s</td><td class="${{klass(s.accepted_frames?'known':s.candidate_frames?'candidate':'unknown')}}">${{esc(s.label)}}${{s.best_score!=null?' ('+fmt(s.best_score)+')':''}}</td><td>${{s.accepted_frames}} / ${{s.frames}}</td>`;document.getElementById('spans').appendChild(tr);}}
const io=DATA.full_run.identity_outcomes||{{}},fa=DATA.full_run.frame_accounting||{{}};document.getElementById('summary').innerHTML=`<div><b>Frames:</b> ${{fa.processed_pairs??'—'}} pairs at native rate</div><div><b>Detector:</b> ${{esc(DATA.full_run.detector_model||'unknown')}} · task=${{esc(DATA.full_run.detector_task||'unknown')}}</div><div><b>ByteTrack IDs:</b> ${{(DATA.spans.filter(s=>s.stream===0).length)}} A / ${{(DATA.spans.filter(s=>s.stream===1).length)}} B</div><div><b>Face candidate frames:</b> ${{JSON.stringify(io.candidate_label_frame_counts||{{}})}}</div><div><b>Accepted ID frames:</b> ${{JSON.stringify(io.accepted_label_frame_counts||{{}})}}</div><div><b>Pipeline:</b> ${{fmt(DATA.full_run.pipeline_pairs_per_second)}} pairs/s</div><div class="muted" style="margin-top:8px">Enrollment: ${{esc((DATA.full_run.enrollment_labels||[]).join(', ')||'none')}} · ${{esc(DATA.full_run.embedding_backend||'')}}</div>`;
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
