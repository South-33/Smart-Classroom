from pathlib import Path
import json, math, re
from collections import defaultdict
import numpy as np

root = Path(r'data/evaluation/reid/market1501')
cache_path = root / 'yolo26n_pose_grid16_full.npz'
out_path = Path(r'output/pose_ratio_market_samecam_scalefree.json')
with np.load(cache_path, allow_pickle=False) as d:
    names = d['names'].astype(str)
    pids = d['pids'].astype(int)
    cams = d['cams'].astype(int)
    keypoints = d['keypoints'].astype(float)

# COCO17 anatomical measurements. This is deliberately small/interpretable and
# excludes arbitrary joint-to-joint diagonals that change strongly with articulation.
N,LE,RE,LEAR,REAR,LS,RS,LEL,REL,LW,RW,LH,RH,LK,RK,LA,RA = range(17)
MEASURES = [
 ('eye_span',LE,RE),('ear_span',LEAR,REAR),('left_eye_ear',LE,LEAR),('right_eye_ear',RE,REAR),
 ('nose_left_eye',N,LE),('nose_right_eye',N,RE),('shoulder_width',LS,RS),('hip_width',LH,RH),
 ('left_upper_arm',LS,LEL),('right_upper_arm',RS,REL),('left_forearm',LEL,LW),('right_forearm',REL,RW),
 ('left_torso',LS,LH),('right_torso',RS,RH),('left_thigh',LH,LK),('right_thigh',RH,RK),
 ('left_shin',LK,LA),('right_shin',RK,RA),
]
PAT = re.compile(r'^-?\d+_c(?P<cam>\d+)s(?P<seq>\d+)_(?P<frame>\d+)_(?P<bbox>\d+)')

def time_key(name):
    m=PAT.match(name)
    if not m: return (0,0,0)
    return (int(m.group('seq')), int(m.group('frame')), int(m.group('bbox')))

def vec(points, thr):
    out=np.full(len(MEASURES), np.nan, dtype=float)
    for i,(_,a,b) in enumerate(MEASURES):
        if points[a,2] >= thr and points[b,2] >= thr and np.isfinite(points[[a,b],:2]).all():
            d=float(np.linalg.norm(points[a,:2]-points[b,:2]))
            if d>1e-6: out[i]=math.log(d)
    return out

def distance(a,b,min_common=4):
    m=np.isfinite(a)&np.isfinite(b); n=int(m.sum())
    if n<min_common: return math.inf, n
    delta=a[m]-b[m]
    shift=float(np.median(delta))
    residual=np.abs(delta-shift)
    # Median is robust, mean retains information from every available measurement.
    score=float(np.mean(residual))
    # Mild evidence penalty: 4 shared lengths should not beat 16 equally-good shared lengths.
    score *= math.sqrt(len(MEASURES)/n)
    return score,n

def template(rows,min_common=4):
    rows=[r for r in rows if np.isfinite(r).sum()>=min_common]
    if not rows: return None
    seed=max(rows,key=lambda x:int(np.isfinite(x).sum())).copy()
    seed -= np.nanmedian(seed)
    t=seed
    for _ in range(4):
        aligned=[]
        for r in rows:
            m=np.isfinite(r)&np.isfinite(t)
            if int(m.sum())>=min_common: shift=float(np.median(r[m]-t[m]))
            else: shift=float(np.nanmedian(r))
            aligned.append(r-shift)
        with np.errstate(all='ignore'):
            t=np.nanmedian(np.stack(aligned),axis=0)
        if np.isfinite(t).any(): t -= np.nanmedian(t)
    return t

def hypergeom_rank1_prob(gallery_size, closer_impostors, k):
    if k>=gallery_size: return 1.0 if closer_impostors==0 else 0.0
    choose=k-1; total=gallery_size-1
    safe=total-closer_impostors
    if choose>safe: return 0.0
    # Product form avoids giant ints/floats.
    p=1.0
    for i in range(choose): p *= (safe-i)/(total-i)
    return p

def eval_threshold(thr):
    X=np.stack([vec(p,thr) for p in keypoints])
    groups=defaultdict(list)
    for i,(pid,cam) in enumerate(zip(pids,cams)):
        if pid>0: groups[(cam,pid)].append(i)
    by_cam=defaultdict(dict)
    for (cam,pid),idxs in groups.items():
        # dedupe exact timestamp; keep observation with most available measurements
        times=defaultdict(list)
        for i in idxs:
            seq,fr,bb=time_key(names[i]); times[(seq,fr)].append(i)
        ordered=[]
        for t in sorted(times):
            candidates=times[t]
            best=max(candidates,key=lambda i:int(np.isfinite(X[i]).sum()))
            if np.isfinite(X[best]).sum()>=4: ordered.append(best)
        if len(ordered)<2: continue
        split=len(ordered)//2
        early=template([X[i] for i in ordered[:split]])
        late=template([X[i] for i in ordered[split:]])
        if early is None or late is None: continue
        by_cam[cam][pid]=(early,late,len(ordered))

    gallery_sizes=[2,5,10,20,50,100]
    probs={k:[] for k in gallery_sizes}
    full_hits=[]; ranks=[]; genuine=[]; impostor=[]; common_g=[]; groups_count=0
    per_cam={}
    for cam,items in sorted(by_cam.items()):
        ids=sorted(items)
        if len(ids)<2: continue
        gallery=np.stack([items[pid][0] for pid in ids])
        cam_ranks=[]; cam_hits=[]
        for qi,pid in enumerate(ids):
            q=items[pid][1]
            ds=[]; commons=[]
            for g in gallery:
                d,n=distance(q,g); ds.append(d); commons.append(n)
            ds=np.asarray(ds); commons=np.asarray(commons)
            td=float(ds[qi])
            if not np.isfinite(td): continue
            finite=np.isfinite(ds)
            closer=int(np.sum(ds[finite] < td))
            rank=1+closer
            ranks.append(rank); cam_ranks.append(rank); full_hits.append(rank==1); cam_hits.append(rank==1)
            genuine.append(td); common_g.append(int(commons[qi])); groups_count += 1
            imp=ds[finite & (np.arange(len(ids))!=qi)]
            if len(imp): impostor.extend(imp.tolist())
            for k in gallery_sizes:
                if k<=len(ids): probs[k].append(hypergeom_rank1_prob(len(ids),closer,k))
        per_cam[str(cam)]={'identities':len(ids),'queries':len(cam_ranks),'rank1':float(np.mean(np.asarray(cam_ranks)==1)) if cam_ranks else None,'median_rank':float(np.median(cam_ranks)) if cam_ranks else None}
    genuine=np.asarray(genuine,float); impostor=np.asarray(impostor,float); ranks=np.asarray(ranks,int)
    ver={}
    for far in [0.10,0.05,0.01,0.001]:
        if len(impostor):
            cutoff=float(np.quantile(impostor,far,method='higher'))
            tar=float(np.mean(genuine<=cutoff)) if len(genuine) else None
        else: cutoff=tar=None
        ver[f'far_{far:g}']={'threshold_log_residual':cutoff,'threshold_approx_pct':None if cutoff is None else (math.exp(cutoff)-1)*100,'tar':tar}
    return {
      'confidence_threshold':thr,'evaluable_same_camera_identity_groups':groups_count,
      'full_gallery_rank1':float(np.mean(ranks==1)) if len(ranks) else None,
      'full_gallery_rank5':float(np.mean(ranks<=5)) if len(ranks) else None,
      'full_gallery_median_rank':float(np.median(ranks)) if len(ranks) else None,
      'expected_rank1_by_candidate_set':{str(k):float(np.mean(v)) if v else None for k,v in probs.items()},
      'genuine_distance_median':float(np.median(genuine)) if len(genuine) else None,
      'impostor_distance_median':float(np.median(impostor)) if len(impostor) else None,
      'common_measurements_genuine_median':float(np.median(common_g)) if common_g else None,
      'verification':ver,'per_camera':per_cam,
    }

report={'experiment':'same-camera temporal scale-free landmark-length re-identification','method':'robustly remove one global log-scale offset from common anatomical lengths, then compare residual shape; temporal halves form median templates','measurements':[m[0] for m in MEASURES],'results':[eval_threshold(.25),eval_threshold(.45)]}
out_path.parent.mkdir(parents=True,exist_ok=True); out_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
