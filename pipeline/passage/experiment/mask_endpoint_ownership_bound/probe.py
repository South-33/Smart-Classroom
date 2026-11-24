"""Audit endpoint ownership on frozen synthetic runtime predictions; no fitting."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import torch
from importlib.metadata import version

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.benchmark.mask_sidecar_observations import observe_sidecar
from pipeline.passage.benchmark.mask_state_rows import observation_rows, audit_credits, runtime_tracks
from pipeline.passage.benchmark.mask_partitions import partition
from pipeline.passage.training.source_binding import sha256_file

p=Path("pipeline/passage")
out=p/"experiment/mask_endpoint_ownership_bound/output"
out.mkdir(parents=True,exist_ok=True)
reference=p/"benchmark/receipts/broad-single-mask-state-bound-v1-result-20261125.json"
prior=json.loads(reference.read_text())
raw=subprocess.check_output(["git","show","801a7fd658f71c420e17399bb584884c918ad4b6:pipeline/passage/benchmark/receipts/temporal-peer-curriculum-v3-source-20261111.json"])
assert hashlib.sha256(raw).hexdigest()==prior["curriculum_source_sha256"]
expected={r["scene"]:r for g in json.loads(raw)["groups"] for r in g["arms"].values()}
assert len(expected)==96
model=p/"experiment/synthetic_instance_finetune/output/train-v1/best.pt"
model_hash="c6b5492bee5ea57f3a387ca76799702e3a3e3440fa822e114268a1742abef8b1"
renders=p/"training/output/rendered-observation"
sidecars=p/"experiment/track_local_rgb_endpoint/output/mask-sidecars-v1"
torch.set_num_threads(2)
cv2.setNumThreads(1)

def iou_box(a,b):
    wh=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
    inter=float(np.prod(wh));return inter/max(1,float(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))
def cost(track,i,j,boxes,masks,times):
    k,a=track[-1];last=boxes[k][a];c=(last[:2]+last[2:])/2
    pred=c.copy()
    if len(track)>1:
        h,b=track[-2];prev=boxes[h][b]
        pred+=(c-(prev[:2]+prev[2:])/2)*(times[i]-times[k])/(times[k]-times[h])
    size=last[2:]-last[:2];pb=np.r_[pred-size/2,pred+size/2]
    db=boxes[i][j];dc=(db[:2]+db[2:])/2
    center=float(np.linalg.norm(dc-pred))/max(1,size[1],db[3]-db[1])
    area=max(1,float(np.prod(size)));other=max(1,float(np.prod(db[2:]-db[:2])))
    ratio=max(area,other)/min(area,other)
    if center>.75 or ratio>2.5:return 1000.
    dx,dy=pred-c;mask=masks[k][a];h,w=mask.shape
    shifted=cv2.warpAffine(mask.astype(np.uint8),np.array([[1,0,dx],[0,1,dy]],np.float32),(w,h),flags=cv2.INTER_NEAREST).astype(bool)
    target=masks[i][j];iou=np.count_nonzero(shifted&target)/max(1,np.count_nonzero(shifted|target))
    return .55*(1-iou)+.25*(1-iou_box(pb,db))+.15*min(center/.75,1)+.05*min(np.log(ratio)/np.log(2.5),1)

def associate(masks,boxes,times):
    from ultralytics.trackers.utils.matching import linear_assignment
    tracks=[]
    for i,ms in enumerate(masks):
        active=[t for t in tracks if times[i]-times[t[-1][0]]<=300.00001]
        used=set()
        if active and ms:
            mat=np.array([[cost(t,i,j,boxes,masks,times) for j in range(len(ms))] for t in active],np.float32)
            pairs,_,_=linear_assignment(mat,thresh=.85,use_lap=True)
            for a,j in np.asarray(pairs,dtype=int).reshape(-1,2):
                active[a].append((i,j));used.add(j)
        for j in range(len(ms)):
            if j not in used:tracks.append([(i,j)])
    return tracks

def match(src,dst):
    owner={}
    def assign(i,seen):
        for j in sorted(range(len(dst)),key=lambda j:(abs(dst[j]-src[i]),dst[j])):
            if j in seen or not -300<=dst[j]-src[i]<=3000:continue
            seen.add(j)
            if j not in owner or assign(owner[j],seen):
                owner[j]=i;return True
        return False
    for i in range(len(src)):assign(i,set())
    return len(owner)
def count(ts,pred):
    ends=defaultdict(list)
    for t,l in zip(ts,pred,strict=True):
        if l in (1,2):
            ends[(t['role'],l)].append(float(t['timestamps_ms'][-1 if l==1 else 0]))
    return {d:match(ends[(src,1)],ends[(dst,2)]) for d,src,dst in [('entry','outside','inside'),('exit','inside','outside')]}


def motion_groups(data):
    """Use the previously tested causal mask/box motion association unchanged."""
    groups=[]
    for role in ("inside","outside"):
        frames=[i for i,r in enumerate(data["rows"]) if r["role"]==role]
        ids=[list(range(*data["offsets"][i:i+2])) for i in frames]
        masks=[[unpack(data["masks"][j],tuple(data["shape"])) for j in js] for js in ids]
        boxes=[[data["boxes"][j] for j in js] for js in ids]
        times=[float(data["rows"][i]["timestamp_ms"]) for i in frames]
        groups.extend([[ids[i][j] for i,j in group] for group in associate(masks,boxes,times)])
    return groups

def audit_groups(rows,groups,credits):
    """Split mixed tracks by credit only for diagnosis; never for runtime."""
    split=[]
    stats=Counter()
    actor_total=Counter()
    best=Counter()
    for row,(a,share) in zip(rows,credits,strict=True):
        if a is not None and share>=.5:
            actor_total[(row["role"],a)]+=1
    for group in groups:
        by=defaultdict(list)
        for i in group:
            a,share=credits[i]
            key=a if a is not None and share>=.5 else None
            by[key].append(i)
        known={a:len(ids) for a,ids in by.items() if a is not None}
        stats["runtime_groups"]+=1
        stats["mixed_groups"]+=len(known)>1
        stats["unknown_rows"]+=len(by.get(None,[]))
        stats["known_rows"]+=sum(known.values())
        stats["dominant_rows"]+=max(known.values(),default=0)
        for a,n in known.items():
            key=(rows[group[0]]["role"],a)
            best[key]=max(best[key],n)
        split.extend(by.values())
    stats["best_actor_rows"]=sum(best.values())
    stats["actor_roles"]=len(actor_total)
    stats["complete_actor_roles"]=sum(best[a]==n for a,n in actor_total.items())
    stats["split_groups"]=len(split)
    return split,dict(stats)


runtime_receipt=p/"benchmark/receipts/mask-runtime-group-bound-v1-result-20261125.json"
rr=json.loads(runtime_receipt.read_text())
raw_path=Path(rr["result_path"])
assert sha256_file(raw_path)==rr["result_sha256"]
previous=json.loads(raw_path.read_text())
qualification=json.loads((p/"benchmark/receipts/mask-partition-workflow-result-20261125.json").read_text())
algorithm=dict(helper_sha256=qualification["algorithm"]["helper_sha256"],entrypoint="motion_groups",opencv=cv2.__version__,numpy=np.__version__,ultralytics=version("ultralytics"),lap=version("lap"),torch=str(torch.__version__),opencv_threads=1)
assert algorithm==qualification["algorithm"]
old={mode:{r["scene"]:r for r in previous["results"]["shape_"+mode]["rows"]} for mode in ("runtime","oracle_split")}
def count_endpoints(ends):
    return {d:match([e["time"] for e in ends if e["role"]==src and e["label"]==1],
                    [e["time"] for e in ends if e["role"]==dst and e["label"]==2])
            for d,src,dst in (("entry","outside","inside"),("exit","inside","outside"))}

def endpoint_audit(rows,groups,credits,targets,pred):
    # Select original oracle observation indices with the frozen share/confidence rank.
    best={}
    for i,(r,(actor,share)) in enumerate(zip(rows,credits,strict=True)):
        if actor is None or share<.5:continue
        key=(r["role"],actor,r["timestamp_ms"])
        rank=(share,r["confidence"])
        if key not in best or rank>best[key][0]:best[key]=(rank,i)
    by=defaultdict(list)
    for (role,actor,_),(_,i) in best.items():by[(role,actor)].append(i)
    labels={(t["role"],t["actor_id"]):t["label"] for t in targets}
    boundaries={}
    for key,indices in by.items():
        if key in labels and labels[key] in (1,2):
            label=labels[key]
            boundaries[key]=(label,(max if label==1 else min)(indices,key=lambda i:rows[i]["timestamp_ms"]))
    ends=[]
    for n,(group,label) in enumerate(zip(groups,pred,strict=True)):
        if label not in (1,2):continue
        i=group[-1 if label==1 else 0]
        actor,share=credits[i]
        ends.append(dict(group=n,index=i,role=rows[i]["role"],label=label,time=rows[i]["timestamp_ms"],actor=actor if share>=.5 else None))
    # Deduplication does not use the true state or true crossing direction.
    # Unknown endpoints remain independent, so this arm does not silently discard them.
    dedup={}
    for e in ends:
        key=(e["role"],e["actor"],e["label"]) if e["actor"] is not None else ("unknown",e["group"])
        incumbent=dedup.get(key)
        if incumbent is None or (e["time"]>incumbent["time"] if e["label"]==1 else e["time"]<incumbent["time"]):
            dedup[key]=e
    # Oracle selects only the fragment containing the actual visible endpoint row;
    # retain its original predicted state in this arm.
    owners={i:n for n,g in enumerate(groups) for i in g}
    owner_targets=defaultdict(list)
    for key,(label,i) in boundaries.items():
        owner_targets[owners[i]].append((key,label,i))
    selected=[]
    relabeled=[]
    collisions=0
    for n,items in owner_targets.items():
        if len(items)!=1:
            collisions+=len(items)
            continue
        key,label,i=items[0]
        if pred[n] in (1,2):
            j=groups[n][-1 if pred[n]==1 else 0]
            selected.append(dict(role=key[0],label=pred[n],time=rows[j]["timestamp_ms"]))
        j=groups[n][-1 if label==1 else 0]
        relabeled.append(dict(role=key[0],label=label,time=rows[j]["timestamp_ms"]))
    result={"naive":count_endpoints(ends),"actor_label_dedup":count_endpoints(list(dedup.values())),
            "oracle_owner_predicted_state":count_endpoints(selected),"oracle_owner_true_state":count_endpoints(relabeled)}
    stats=dict(predicted_endpoints=len(ends),deduplicated_endpoints=len(dedup),unknown_endpoints=sum(e["actor"] is None for e in ends),
               noncrossing_state_endpoints=sum(labels.get((e["role"],e["actor"])) not in (1,2) for e in ends),
               wrong_direction_endpoints=sum(labels.get((e["role"],e["actor"])) in (1,2) and labels[(e["role"],e["actor"])]!=e["label"] for e in ends),
               owner_targets=len(boundaries),owner_collisions=collisions,owner_correct_states=sum(len(items)==1 and pred[n]==items[0][1] for n,items in owner_targets.items()))
    return result,stats,ends,{str(n):items for n,items in owner_targets.items()}

files=sorted((p/"experiment/track_local_return_state/output/v1/scenes").glob("scene-*.pt"))
assert len(files)==96
digest=hashlib.sha256()
for f in files:
    digest.update(f.name.encode("ascii"));digest.update(sha256_file(f).encode("ascii"))
assert digest.hexdigest()==prior["state_cache_digest"]
results=[]
for f in files:
    s=torch.load(f,map_location="cpu",weights_only=True)
    scene=s["scene"]
    e=expected[scene]
    data,masks,hit,path=observe_sidecar(renders/scene,sidecars/scene,model,e["manifest_sha256"],e["frames_sha256"],model_hash)
    assert hit and sha256_file(path)==prior["cache_sha256"][scene]
    groups,hit,stored=partition(data,path,prior["cache_sha256"][scene],algorithm,motion_groups)
    rows=observation_rows(data)
    credits=audit_credits(data,masks,sidecars/scene)
    split,stats=audit_groups(rows,groups,credits)
    assert stats==previous["scene_group_stats"][scene]
    arms={}
    for mode,gs in (("runtime",groups),("oracle_split",split)):
        ts=runtime_tracks(rows,gs)
        ref=old[mode][scene]
        assert [(t["role"],len(t["features"]),float(t["timestamps_ms"][0]),float(t["timestamps_ms"][-1])) for t in ts]==[(t["role"],t["observations"],t["first_ms"],t["last_ms"]) for t in ref["tracks"]]
        pred=[t["pred"] for t in ref["tracks"]]
        assert count(ts,pred)==ref["counts"]
        counts,stats,ends,owners=endpoint_audit(rows,gs,credits,s["tracks"],pred)
        assert counts["naive"]==ref["counts"]
        arms[mode]=dict(counts=counts,stats=stats,endpoints=ends,owner_targets=owners,groups=gs,pred=pred)
    record=dict(scene=scene,family=s["family"],truth=s["truth_counts"],partition_sha256=sha256_file(stored),partition_path=stored.relative_to(Path.cwd()).as_posix(),partition_hit=hit,credits=credits,arms=arms)
    results.append(record)
    print(len(results),scene,{m:a["counts"] for m,a in arms.items()},flush=True)
assert len(results)==96
summary={}
for mode in ("runtime","oracle_split"):
    summary[mode]={}
    for arm in results[0]["arms"][mode]["counts"]:
        c=Counter()
        for r in results:
            y=r["arms"][mode]["counts"][arm];truth=r["truth"]
            c["exact"]+=y==truth
            c["fp"]+=sum(max(0,y[d]-truth[d]) for d in ("entry","exit"))
            c["fn"]+=sum(max(0,truth[d]-y[d]) for d in ("entry","exit"))
        summary[mode][arm]=dict(c)
print(json.dumps(summary,indent=2),flush=True)
(out/"v1.json").write_text(json.dumps(dict(scope="96 consumed synthetic scenes; retained shape predictions mapped to replayed runtime groups by ordered span and group-statistic parity; oracle ownership only",reference_sha256=sha256_file(runtime_receipt),state_cache_digest=digest.hexdigest(),summary=summary,rows=results),indent=2)+"\n",encoding="utf-8")
