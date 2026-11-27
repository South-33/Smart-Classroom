"""Prepare exact native material geometry for a renderer, without inference.

The renderer consumes metres in native Y-up coordinates. No rig import,
retargeting, interpolation or per-frame camera tracking is necessary.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from pipeline.passage.experiment.contact_stepping.motionbricks_probe import decode, fk
from pipeline.passage.experiment.contact_stepping.motionbricks_endpoint import endpoint_blend, guides, localize, evaluate
from pipeline.passage.experiment.contact_stepping.motionbricks_chain import generate, join, qualify
from pipeline.passage.experiment.contact_stepping.motionbricks_context import anchor, encode, transform
from pipeline.passage.experiment.contact_stepping.native_skinning import NativeSkinning, foot_masks
from pipeline.passage.experiment.contact_stepping.style_material_contact import write_new
from pipeline.passage.training.source_binding import sha256_file


def read_bound(path, expected):
    if sha256_file(path)!=expected:
        raise ValueError("source changed: "+str(path))
    return json.loads(path.read_bytes())


def parents(receipt):
    r=json.loads(receipt.read_bytes())
    f=read_bound(Path(r["freeze_path"]),r["freeze_sha256"])
    result=read_bound(Path(r["result_path"]),r["result_sha256"])
    if result["freeze_sha256"]!=r["freeze_sha256"] or result["bindings"]!=f["bindings"]:
        raise ValueError("parent provenance differs")
    for name,digest in f["bindings"]["files"].items():
        if sha256_file(Path(name))!=digest:
            raise ValueError("parent input changed: "+name)
    return f,result


def export_geometry(path, worlds, skinning):
    """Write renderer-ready coordinates once; verify float32 precision loss."""
    if path.exists():
        raise FileExistsError(path)
    out=np.lib.format.open_memmap(path,mode="w+",dtype=np.float32,
                                 shape=(len(worlds),skinning.vertex_count,3))
    maximum=0.
    for i,w in enumerate(worlds):
        native=skinning.frame(w)
        out[i]=native
        maximum=max(maximum,float(np.linalg.norm(native-out[i],axis=1).max()))
    out.flush()
    del out
    if maximum>1e-6:
        raise ValueError("renderer coordinates exceed one micrometre error")
    return maximum


def run(base,folder):
    folder.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    receipt=lambda key:base/("transfer-motionbricks-"+key+"-v1-result-20261127.json")
    rawf,raw=parents(receipt("raw-probe"))
    _,ep=parents(receipt("endpoint"))
    cf,cr=parents(receipt("chain"))
    mf,mr=parents(receipt("context"))
    with np.load(rawf["rig"],allow_pickle=False) as a:rig=dict(a)
    names=json.loads(Path(rawf["model_spec"]).read_bytes())["joint_names"]
    skinning=NativeSkinning(rig);masks=foot_masks(rig)
    s=raw["cases"][0];spec=rawf["cases"][0]
    if sha256_file(Path(s["cache"]))!=s["sha256"]:raise ValueError("straight cache differs")
    with np.load(s["cache"],allow_pickle=False) as a:
        straight=endpoint_blend(localize(decode(a["output"][0,3:61].astype(float),rig,names),rig["parents"]),guides(rig,spec))
    if evaluate(straight,rig,spec)!=ep["cases"][0]["full"]:raise ValueError("straight replay differs")
    case=next(c for c in cf["cases"] if c["key"]=="occupied-control")
    refs={s["key"]:s for s in cr["segments"]};segments={s["key"]:s for s in cf["segments"]}
    parts=[]
    for key in case["segments"]:
        ref=refs[key];cache=Path(ref["cache"])
        if sha256_file(cache)!=ref["sha256"]:raise ValueError("occupied cache differs")
        pose,replayed=generate(None,rig,names,segments[key],cache.parent,cr["freeze_sha256"])
        if replayed!=ref:raise ValueError("occupied segment differs")
        parts.append(pose)
    occupied,seams=join(parts)
    expected=next(c for c in cr["cases"] if c["key"]==case["key"])
    if qualify(occupied,seams,rig,skinning,masks,case)!={k:v for k,v in expected.items() if k not in ("key","segments")}:
        raise ValueError("occupied replay differs")
    seg=next(s for s in mf["segments"] if s["key"]=="retreat")
    a,b=(mf["anchors"][seg[k]] for k in ("start","end"))
    poses=np.concatenate((anchor(straight,a["index"],a["goal"],rig)[a["index"]-3:a["index"]+1],
                          anchor(straight,b["index"],b["goal"],rig)[b["index"]:b["index"]+4]))
    inputs,guide,angle,origin=encode(poses,rig,names,seg["tokens"])
    ref=next(s for s in mr["segments"] if s["key"]=="moving-retreat")
    if sha256_file(Path(ref["cache"]))!=ref["sha256"]:raise ValueError("retreat cache differs")
    with np.load(ref["cache"],allow_pickle=False) as z:
        if z["freeze_sha256"].item()!=mr["freeze_sha256"] or any(not np.array_equal(z[k],v) for k,v in inputs.items()):
            raise ValueError("retreat inputs differ")
        retreat=transform(endpoint_blend(localize(decode(z["output"][0,3:61].astype(float),rig,names),rig["parents"]),guide),angle,origin)
    case=next(c for c in mf["cases"] if c["key"]=="retreat")
    expected=next(c for c in mr["arms"]["moving"] if c["key"]=="retreat")
    if qualify(retreat,[],rig,skinning,masks,case)!={k:v for k,v in expected.items() if k!="key"}:
        raise ValueError("retreat replay differs")
    rows=[]
    for key,local in (("straight",straight),("retreat",retreat),("occupied",occupied)):
        path=folder/(key+".npy")
        error=export_geometry(path,fk(local,rig["parents"]),skinning)
        rows.append(dict(key=key,path=path.as_posix(),sha256=sha256_file(path),frames=len(local),
                         max_float32_error_m=error))
    write_new(folder/"geometry.json",dict(kind="native_preview_geometry",fps=30,
              usd=rawf["usd"],usd_sha256=sha256_file(Path(rawf["usd"])),
              rig=rawf["rig"],rig_sha256=sha256_file(Path(rawf["rig"])),
              cases=rows,parents={receipt(k).as_posix():sha256_file(receipt(k)) for k in ("raw-probe","endpoint","chain","context")},
              preparation_seconds=time.perf_counter()-started))


def package_preview(manifest, *, review_output=None, case_key=None):
    """Compose bound paired views once, optionally directly for gait review."""
    import cv2

    started=time.perf_counter()
    spec=json.loads(manifest.read_bytes())
    ffmpeg=shutil.which("ffmpeg")
    if not ffmpeg:raise ValueError("ffmpeg not found")
    cases=[c for c in spec["cases"] if case_key is None or c["key"]==case_key]
    if not cases:raise ValueError("unknown preview case")
    if case_key is not None and review_output is None:raise ValueError("case selection requires a review output")
    playback=spec["fps"]/4 if review_output is not None else spec["fps"]
    hold=max(1,round(playback)) if review_output is not None else 0
    if review_output is not None:review_output.mkdir(parents=True,exist_ok=False)
    results=[]
    for case in cases:
        folder=manifest.parent/case["key"]
        render_path=folder/"render.json"
        render=json.loads(render_path.read_bytes())
        if (render["geometry_sha256"]!=sha256_file(manifest) or render["case"]!=case["key"]
                or len(render["frames"])!=case["frames"] or render["native_fps"]!=spec["fps"]):
            raise ValueError("render manifest differs")
        if sha256_file(Path(case["path"]))!=case["sha256"]:
            raise ValueError("posed geometry differs")
        geometry=np.load(case["path"],mmap_mode="r",allow_pickle=False)
        target=folder/"paired.mp4" if review_output is None else review_output/(case["key"]+".mp4")
        command=[ffmpeg,"-hide_banner","-loglevel","error","-n","-f","rawvideo",
                 "-pixel_format","bgr24","-video_size","1280x504","-framerate",str(playback),
                 "-i","-","-an","-c:v","libx264rgb","-crf","0","-preset","medium",
                 "-threads","4","-pix_fmt","bgr24",str(target)]
        digests=[]
        if target.exists():raise FileExistsError(target)
        with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
            try:
                for tick,row in enumerate(render["frames"]):
                    if row["tick"]!=tick or hashlib.sha256(geometry[tick].tobytes()).hexdigest()!=row["geometry_sha256"]:
                        raise ValueError("render tick binding differs")
                    images=[]
                    for label in ("full","feet"):
                        p=folder/f"{label}-{tick:04d}.png"
                        if sha256_file(p)!=row[label+"_sha256"]:raise ValueError("render pixels changed")
                        image=cv2.imread(str(p),cv2.IMREAD_COLOR)
                        if image is None or image.shape!=(480,640,3):raise ValueError("render extent differs")
                        images.append(image)
                    frame=np.zeros((504,1280,3),np.uint8)
                    frame[24:,:640]=images[0];frame[24:,640:]=images[1]
                    cv2.putText(frame,f"F{tick:04d} | {spec['fps']:g} Hz native | full body",(8,17),
                                cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
                    cv2.putText(frame,"Floor side",(648,17),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
                    if hold and tick==0:
                        held=endpoint_hold(frame,tick,spec["fps"])
                        data=held.tobytes();h=hashlib.sha256(data).hexdigest()
                        for _ in range(hold):encoder.stdin.write(data);digests.append(h)
                    data=frame.tobytes();digests.append(hashlib.sha256(data).hexdigest())
                    encoder.stdin.write(data)
                    if hold and tick==case["frames"]-1:
                        held=endpoint_hold(frame,tick,spec["fps"])
                        data=held.tobytes();h=hashlib.sha256(data).hexdigest()
                        for _ in range(hold):encoder.stdin.write(data);digests.append(h)
                encoder.stdin.close()
                if encoder.wait():raise ValueError("preview encoding failed")
            except BaseException:
                encoder.kill();encoder.wait();raise
        cap=cv2.VideoCapture(str(target))
        try:
            if abs(cap.get(cv2.CAP_PROP_FPS)-playback)>1e-6:raise ValueError("preview clock differs")
            for h in digests:
                ok,frame=cap.read()
                if not ok or hashlib.sha256(frame.tobytes()).hexdigest()!=h:
                    raise ValueError("preview pixel parity failed")
            if cap.grab():raise ValueError("unexpected extra preview tick")
        finally:
            cap.release()
        results.append(dict(key=case["key"],path=target.as_posix(),sha256=sha256_file(target),
                            bytes=target.stat().st_size,frames=len(digests),frame_sha256=digests,
                            render_path=render_path.as_posix(),render_sha256=sha256_file(render_path),
                            native_fps=spec["fps"],pixel_parity=True,
                            **(dict(playback_fps=playback,source_frames=case["frames"],endpoint_hold_frames_each=hold) if review_output is not None else {})))
    write_new((manifest.parent if review_output is None else review_output)/"media.json",
              dict(kind="native_preview_media" if review_output is None else "native_preview_review_media",geometry_sha256=sha256_file(manifest),
                   cases=results,packaging_seconds=time.perf_counter()-started))


def endpoint_hold(frame,tick,fps):
    """Mark repeated boundary pixels; do not modify source motion frames."""
    import cv2
    held=frame.copy();held[:24,:640]=0
    cv2.putText(held,f"F{tick:04d} | {fps:g} Hz native | ENDPOINT HOLD",(8,17),
                cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
    return held


if __name__=="__main__":
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output",type=Path)
    mode.add_argument("--package",type=Path)
    p.add_argument("--receipts",type=Path,default=Path("pipeline/passage/benchmark/receipts"))
    p.add_argument("--review-output",type=Path,help="Package directly at quarter speed with labeled endpoint holds.")
    p.add_argument("--case",help="Select one case for review packaging.")
    a=p.parse_args()
    if a.package:package_preview(a.package,review_output=a.review_output,case_key=a.case)
    else:run(a.receipts,a.output)
