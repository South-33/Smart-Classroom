#!/usr/bin/env bash
set -euo pipefail
cd ~/SmartCampus2
.venv/bin/python - <<'PY'
import json, math, itertools, collections
from pathlib import Path
import numpy as np

FILES={
 'session2':Path('output/validation/workload_profiles/clock_experiment/hard_session2_sustained__production__turbo__run01.pairs.jsonl'),
 'session4':Path('output/validation/workload_profiles/clock_experiment/hard_session4_entry__production__turbo__run01.pairs.jsonl'),
}
# COCO17
N,LE,RE,LEAR,REAR,LS,RS,LEL,REL,LW,RW,LH,RH,LK,RK,LA,RA=range(17)
BODY=[
 ('shoulder_width',LS,RS),('hip_width',LH,RH),
 ('left_upper_arm',LS,LEL),('right_upper_arm',RS,REL),
 ('left_forearm',LEL,LW),('right_forearm',REL,RW),
 ('left_torso',LS,LH),('right_torso',RS,RH),
 ('left_thigh',LH,LK),('right_thigh',RH,RK),
 ('left_shin',LK,LA),('right_shin',RK,RA),
]
FACE=[
 ('eye_span',LE,RE),('ear_span',LEAR,REAR),
 ('left_eye_ear',LE,LEAR),('right_eye_ear',RE,REAR),
 ('nose_left_eye',N,LE),('nose_right_eye',N,RE),
]

def ratio_names(segments):
 return [f'{segments[i][0]}/{segments[j][0]}' for i in range(len(segments)) for j in range(i+1,len(segments))]

def vector(points, segments, thr):
 pts=np.asarray(points,dtype=float)
 logs=np.full(len(segments),np.nan)
 for i,(_,a,b) in enumerate(segments):
  if pts[a,2]>=thr and pts[b,2]>=thr and np.isfinite(pts[[a,b],:2]).all():
   d=float(np.linalg.norm(pts[a,:2]-pts[b,:2]))
   if d>1e-6: logs[i]=math.log(d)
 out=[]
 for i in range(len(segments)):
  for j in range(i+1,len(segments)):
   out.append(logs[i]-logs[j] if np.isfinite(logs[i]) and np.isfinite(logs[j]) else np.nan)
 return np.asarray(out,dtype=float)

def template(vs):
 if not len(vs): return None
 with np.errstate(all='ignore'):
  return np.nanmedian(np.stack(vs),axis=0)

def dist(a,b,min_common=8):
 mask=np.isfinite(a)&np.isfinite(b); n=int(mask.sum())
 if n<min_common:return math.nan,n
 d=float(np.mean(np.abs(a[mask]-b[mask]))*math.sqrt(len(a)/n))
 return d,n

def pct(d): return None if not np.isfinite(d) else (math.exp(d)-1)*100

def load(path,segments,thr):
 tracks=collections.defaultdict(list); votes=collections.defaultdict(collections.Counter)
 for line in path.open():
  r=json.loads(line)
  if r.get('record_type')!='pair':continue
  pi=int(r['pair_index'])
  for s in r.get('streams',[]):
   stream=int(s['stream']); ts=s.get('tracks') or []; ident=s.get('identity') or {}; labels=ident.get('candidate_labels') or {}
   if len(ts)==1 and labels:
    key=(stream,int(ts[0]['track_id']))
    for lab,c in labels.items():votes[key][lab]+=int(c)
   for t in ts:
    if not t.get('pose_keypoints'):continue
    key=(stream,int(t['track_id']))
    v=vector(t['pose_keypoints'],segments,thr)
    tracks[key].append({'pair':pi,'dir':str(t.get('pose_direction') or 'UNKNOWN'),'v':v})
 return tracks,votes

def summarize(feature_name,segments,thr):
 D=len(segments)*(len(segments)-1)//2; min_common=max(6,int(D*0.12)); min_row=max(6,int(D*0.15))
 sessions={}
 all_confirmed=[]
 for session,path in FILES.items():
  tracks,votes=load(path,segments,thr)
  track_out={}
  confirmed=[]
  for key,obs in sorted(tracks.items()):
   usable=[o for o in obs if np.isfinite(o['v']).sum()>=min_row]
   if len(usable)<6:continue
   vs=[o['v'] for o in usable]; full=template(vs)
   frame_ds=[dist(v,full,min_common)[0] for v in vs]; frame_ds=np.asarray([x for x in frame_ds if np.isfinite(x)])
   cons=[dist(vs[i-1],vs[i],min_common)[0] for i in range(1,len(vs))]; cons=np.asarray([x for x in cons if np.isfinite(x)])
   split=len(vs)//2; early=template(vs[:split]); late=template(vs[split:]); eld,common=dist(early,late,min_common)
   dirs=collections.Counter(o['dir'] for o in usable)
   label=votes.get(key,{}).most_common(1)[0][0] if votes.get(key) else None
   if label: confirmed.append((key,label,usable,full))
   track_out[str(key)]={
    'label_vote':label,'usable_frames':len(vs),'directions':dict(dirs),
    'frame_to_track_median_log':float(np.median(frame_ds)) if len(frame_ds) else None,
    'frame_to_track_p95_log':float(np.quantile(frame_ds,.95)) if len(frame_ds) else None,
    'frame_to_track_p95_pct':pct(float(np.quantile(frame_ds,.95))) if len(frame_ds) else None,
    'consecutive_median_pct':pct(float(np.median(cons))) if len(cons) else None,
    'early_late_log':eld if np.isfinite(eld) else None,'early_late_pct':pct(eld),'early_late_common':common,
   }
  # confirmed same-label cross-track distances
  cross=[]; cross_dir=[]
  for (ka,la,oa,ta),(kb,lb,ob,tb) in itertools.combinations(confirmed,2):
   if la!=lb:continue
   d,c=dist(ta,tb,min_common)
   cross.append({'tracks':[str(ka),str(kb)],'label':la,'log_distance':d if np.isfinite(d) else None,'approx_pct':pct(d),'common':c})
   da=collections.defaultdict(list); db=collections.defaultdict(list)
   for o in oa:da[o['dir']].append(o['v'])
   for o in ob:db[o['dir']].append(o['v'])
   for direction in sorted(set(da)&set(db)):
    if len(da[direction])<5 or len(db[direction])<5:continue
    dd,cc=dist(template(da[direction]),template(db[direction]),min_common)
    cross_dir.append({'tracks':[str(ka),str(kb)],'label':la,'direction':direction,'frames':[len(da[direction]),len(db[direction])],'log_distance':dd if np.isfinite(dd) else None,'approx_pct':pct(dd),'common':cc})
  sessions[session]={'tracks':track_out,'confirmed_same_identity_cross_track':cross,'confirmed_same_identity_same_direction':cross_dir}
  all_confirmed += [(session,)+x for x in confirmed]

 # Feature repeatability: residual to each confirmed track median, pooled.
 names=ratio_names(segments); residuals=[[] for _ in names]
 for session,key,label,obs,t in all_confirmed:
  for o in obs:
   m=np.isfinite(o['v'])&np.isfinite(t)
   for i in np.flatnonzero(m):residuals[i].append(abs(float(o['v'][i]-t[i])))
 stable=[]
 for name,vals in zip(names,residuals):
  if len(vals)<30:continue
  med=float(np.median(vals)); p95=float(np.quantile(vals,.95))
  stable.append((med,p95,len(vals),name))
 stable.sort()
 return {'feature':feature_name,'threshold':thr,'dimensions':D,'min_common':min_common,'sessions':sessions,
         'most_repeatable_ratios':[{'ratio':n,'median_pct':pct(m),'p95_pct':pct(p),'samples':c} for m,p,c,n in stable[:12]]}

report={'source':'existing Jetson production TensorRT replay pair logs; no new inference','results':[]}
for thr in (0.25,0.45):
 report['results'].append(summarize('body_pair_ratios',BODY,thr))
 report['results'].append(summarize('body_plus_face_pair_ratios',BODY+FACE,thr))
print(json.dumps(report,indent=2))
PY
