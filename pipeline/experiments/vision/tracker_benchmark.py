"""Fixed-detection SmartCampus tracker benchmark."""
from __future__ import annotations
import argparse, hashlib, json, statistics, sys, time
from pathlib import Path
from typing import Any
import cv2, numpy as np, torch

ROOT=Path(__file__).resolve().parents[3]
SRC=ROOT/"pipeline"/"src"
if str(SRC) not in sys.path: sys.path.insert(0,str(SRC))
from smartcampus.person.sfsort_adapter import SFSORTTracker

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def summary(xs):
    if not xs:return {"count":0,"mean":None,"p50":None,"p95":None}
    ys=sorted(xs)
    q=lambda p:ys[min(len(ys)-1,int(round((len(ys)-1)*p)))]
    return {"count":len(xs),"mean":round(statistics.fmean(xs),4),"p50":round(q(.5),4),"p95":round(q(.95),4)}

def load_cfg(path):
    from ultralytics.trackers.track import YAML,check_yaml
    from ultralytics.utils import IterableSimpleNamespace
    cfg=IterableSimpleNamespace(**YAML.load(check_yaml(str(path))))
    cfg.device=torch.device("cpu")
    return cfg

def new_tracker(path,fps):
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.oc_sort import OCSORT
    from ultralytics.trackers.track_tracker import TRACKTRACK
    cfg=load_cfg(path); kind=str(cfg.tracker_type).lower()
    cls={"sfsort":SFSORTTracker,"bytetrack":BYTETracker,"ocsort":OCSORT,"tracktrack":TRACKTRACK}[kind]
    try: obj=cls(args=cfg)
    except TypeError: obj=cls(args=cfg,frame_rate=max(1,round(fps)))
    return kind,obj,cfg

def settings(cfg):
    names=("track_high_thresh","track_low_thresh","new_track_thresh","track_buffer","match_thresh","fuse_score",
           "delta_t","inertia","use_byte","lost_match_thr","iou_weight","reid_weight","conf_weight","angle_weight",
           "penalty_p","penalty_q","reduce_step","tai_thr","min_track_len","gmc_method","with_reid","model",
           "match_th_first","match_th_second","track_first_margin","dynamic_tuning","marginal_timeout","central_timeout")
    return {n:getattr(cfg,n) for n in names if hasattr(cfg,n)}

def cache_detections(args):
    from smartcampus.person.ultralytics_batched import BatchedPersonTracker
    manifest=json.loads(args.manifest.read_text())
    det=manifest["detector"]; model=ROOT/det["model"]; sf=ROOT/"pipeline/src/smartcampus/person/sfsort.yaml"
    backend=BatchedPersonTracker(model_name=str(model),tracker_name=str(sf),confidence=float(det["confidence_floor"]),
        detector_max_side=int(det["max_side"]),detector_iou=float(det["person_iou"]),stream_count=1,frame_rate=15)
    backend.set_forensic_trace(True)
    out={"schema_version":1,"manifest":{"path":str(args.manifest),"sha256":sha(args.manifest)},
         "model":{"path":str(model),"sha256":sha(model)},"detector":det,"clips":{}}
    for ni,clip in enumerate(manifest["clips"],1):
        video=args.source_root/f"{clip['session']}_camera_{clip['camera']}.mp4"
        if not video.is_file(): raise FileNotFoundError(video)
        cap=cv2.VideoCapture(str(video)); fps=float(cap.get(cv2.CAP_PROP_FPS) or 15)
        start=max(0,round(float(clip["start_s"])*fps)); end=max(start+1,round(float(clip["end_s"])*fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES,start); frames={}; times=[]; idx=start
        while idx<end:
            ok,frame=cap.read()
            if not ok:break
            backend.track_frames([frame],stream_indices=[0]); times.append(float(backend.last_predict_ms))
            recs=backend.last_detection_records[0] if backend.last_detection_records else []
            frames[str(idx)]=[[round(float(v),6) for v in r[:6]] for r in recs]; idx+=1
        cap.release(); backend.reset()
        out["clips"][clip["name"]]={**clip,"video":{"path":str(video),"sha256":sha(video)},"fps":fps,
            "start_frame":start,"end_frame_exclusive":idx,"frames":frames,"detector_ms":summary(times)}
        print(json.dumps({"phase":"cache","clip":clip["name"],"index":ni,"total":len(manifest["clips"]),
            "frames":len(frames),"detections":sum(map(len,frames.values()))}),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,separators=(",",":"))+"\n")
    return 0

def boxes(records,shape):
    from ultralytics.engine.results import Boxes
    arr=torch.as_tensor(records,dtype=torch.float32).reshape(-1,6)
    return Boxes(arr,orig_shape=shape).cpu().numpy()

def replay(args):
    import ultralytics
    cache=json.loads(args.cache.read_text()); variants=[]
    for config in args.tracker:
        config=config.resolve(); variant={"config":str(config),"config_sha256":sha(config),"clips":{}}; all_ms=[]; nd=no=0
        for name,clip in cache["clips"].items():
            kind,tr,cfg=new_tracker(config,float(clip["fps"])); cap=cv2.VideoCapture(clip["video"]["path"])
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(clip["start_frame"])); times=[]; ids=set(); rows=[]; detn=outn=0
            for key,dets in clip["frames"].items():
                ok,frame=cap.read()
                if not ok:break
                detn+=len(dets); b=boxes(dets,frame.shape[:2]); st=time.perf_counter(); tracked=tr.update(b,img=None)
                ms=(time.perf_counter()-st)*1000; times.append(ms); arr=np.asarray(tracked,dtype=np.float32)
                arr=np.empty((0,8),np.float32) if arr.size==0 else arr.reshape(-1,arr.shape[-1]); tt=[]
                for row in arr:
                    if len(row)<7:continue
                    tid=int(round(float(row[4]))); ids.add(tid)
                    tt.append({"id":tid,"bbox":[round(float(v),2) for v in row[:4]],"confidence":round(float(row[5]),5),
                               "detection_index":int(round(float(row[7]))) if len(row)>=8 else None})
                outn+=len(tt); rows.append({"frame":int(key),"detections":len(dets),"tracks":tt})
            cap.release()
            if hasattr(tr,"reset"):tr.reset()
            peak=max((x["detections"] for x in rows),default=0)
            variant["clips"][name]={"tracker_type":kind,"settings":settings(cfg),"frames":len(rows),"detections":detn,
                "outputs":outn,"coverage":round(outn/detn,6) if detn else None,"unique_ids":len(ids),
                "peak_detections":peak,"excess_unique_ids":max(0,len(ids)-peak),"tracker_ms":summary(times),"records":rows}
            all_ms+=times;nd+=detn;no+=outn
        variant["summary"]={"tracker_type":next(iter(variant["clips"].values()))["tracker_type"] if variant["clips"] else None,
            "detections":nd,"outputs":no,"coverage":round(no/nd,6) if nd else None,"tracker_ms":summary(all_ms),
            "sum_excess_unique_ids":sum(v["excess_unique_ids"] for v in variant["clips"].values())}
        variants.append(variant); print(json.dumps({"phase":"replay","config":config.name,**variant["summary"]}),flush=True)
    payload={"schema_version":1,"benchmark":"smartcampus_fixed_detection_tracker_replay",
        "cache":{"path":str(args.cache),"sha256":sha(args.cache)},"ultralytics_version":ultralytics.__version__,"variants":variants,
        "metric_warning":"Coverage and ID churn are screening metrics, not physical-person identity truth. Final ID-switch decisions require visual/manual continuity review."}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(payload,indent=2)+"\n");return 0

def main():
    p=argparse.ArgumentParser(); sp=p.add_subparsers(dest="command",required=True)
    c=sp.add_parser("cache");c.add_argument("--manifest",type=Path,default=Path(__file__).with_name("tracker_benchmark_manifest.json"))
    c.add_argument("--source-root",type=Path,required=True);c.add_argument("--output",type=Path,required=True);c.set_defaults(func=cache_detections)
    r=sp.add_parser("replay");r.add_argument("--cache",type=Path,required=True);r.add_argument("--tracker",type=Path,action="append",required=True)
    r.add_argument("--output",type=Path,required=True);r.set_defaults(func=replay)
    a=p.parse_args();return a.func(a)
if __name__=="__main__": raise SystemExit(main())
