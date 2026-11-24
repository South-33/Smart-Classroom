"""Check direct physical event target coverage on frozen paired observations."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from pipeline.passage.benchmark.endpoint_fragment_inputs import read_bound_json,frozen_observations
from pipeline.passage.training.source_binding import sha256_file

P=Path("pipeline/passage")
B=P/"benchmark/receipts"
OUT=P/"experiment/joint_physical_target_bound/output/v1.json"
FREEZE=B/"joint-physical-target-bound-v1-freeze-20261125.json"


def main():
    freeze=json.loads(FREEZE.read_text())
    receipts={}
    for key,name in (("target","dense-endpoint-target-bound-v1-result-20261125.json"),
                     ("endpoint","mask-endpoint-ownership-bound-v1-result-20261125.json"),
                     ("observation","broad-single-mask-state-bound-v1-result-20261125.json")):
        path=B/name
        assert sha256_file(path)==freeze["bindings"][key+"_receipt_sha256"]
        receipts[key]=json.loads(path.read_text())
    d,e,o=(receipts[k] for k in ("target","endpoint","observation"))
    raw=subprocess.check_output(["git","show","801a7fd658f71c420e17399bb584884c918ad4b6:pipeline/passage/benchmark/receipts/temporal-peer-curriculum-v3-source-20261111.json"])
    assert hashlib.sha256(raw).hexdigest()==d["source_sha256"]==o["curriculum_source_sha256"]
    physical={a["scene"]:a["truth_events"] for g in json.loads(raw)["groups"] for a in g["arms"].values()}
    dense=read_bound_json(Path(d["result_path"]),d["result_sha256"])
    endpoint=read_bound_json(Path(e["result_path"]),e["result_sha256"])
    by={s["scene"]:s for s in endpoint["rows"]}
    cache={sha256_file(f):f for f in (P/"benchmark/output/mask-observations").glob("*.npz")}
    rows=[]
    totals=Counter()
    for s in dense["rows"]:
        name=s["scene"]
        prior=by[name]
        h=o["cache_sha256"][name]
        ph=e["partition_sha256"][name]
        assert ph==prior["partition_sha256"]
        data,_=frozen_observations(cache[h],h,Path(prior["partition_path"]),ph)
        roles={}
        for role in ("inside","outside"):
            idx=[i for i,r in enumerate(data["rows"]) if r["role"]==role]
            clocks=np.array([data["rows"][i]["timestamp_ms"] for i in idx],dtype=np.float64)
            counts=np.array([data["offsets"][i+1]-data["offsets"][i] for i in idx])
            assert len(clocks)==89 and np.all(np.diff(clocks)==125)
            roles[role]=(clocks,counts)
        times,inside=roles["inside"]
        outside_times,outside=roles["outside"]
        assert np.array_equal(times,outside_times)
        y=np.zeros((len(times),2),dtype=np.int64)
        events=[]
        for event in physical[name]:
            t=float(event["timestamp_ms"])
            assert times[0]<=t<=times[-1]
            # Nearest native frame, ties earlier, preserve multiplicity.
            i=int(np.argmin(np.abs(times-t)))
            k=("entry","exit").index(event["direction"])
            y[i,k]+=1
            events.append(dict(direction=event["direction"],truth_ms=t,frame_index=i,
                               frame_ms=float(times[i]),error_ms=float(times[i]-t),
                               inside_masks=int(inside[i]),outside_masks=int(outside[i])))
        assert dict(zip(("entry","exit"),y.sum(0).tolist()))==s["truth"]
        stats=dict(scenes=1,paired_frames=len(times),observations=int(inside.sum()+outside.sum()),
                   events=len(events),both_empty_frames=int(((inside+outside)==0).sum()),
                   events_both_empty=sum(v["inside_masks"]+v["outside_masks"]==0 for v in events),
                   events_one_camera_empty=sum((v["inside_masks"]==0) != (v["outside_masks"]==0) for v in events),
                   same_channel_collision_units=int(np.maximum(y-1,0).sum()))
        totals.update(stats)
        rows.append(dict(scene=name,family=s["family"],truth=s["truth"],times_ms=times.tolist(),
                         targets=y.tolist(),events=events,stats=stats))
    assert len(rows)==len({r["scene"] for r in rows})==96
    assert totals["events"]==160 and totals["observations"]==20781
    errors=[abs(v["error_ms"]) for s in rows for v in s["events"]]
    report=dict(scope="Consumed synthetic target and observation coverage only; no learned predictions",
                freeze_sha256=sha256_file(FREEZE),source_sha256=hashlib.sha256(raw).hexdigest(),
                summary=dict(totals),max_clock_skew_ms=0,max_quantization_error_ms=max(errors),
                mean_quantization_error_ms=float(np.mean(errors)),rows=rows)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"},indent=2),flush=True)


if __name__=="__main__":
    main()
