"""Consumed synthetic diagnostic: fixed geometry classifier with and without aggregated jamb summaries."""
import json,hashlib
from pathlib import Path
from collections import defaultdict
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
p=Path('pipeline/passage')
base=p/'experiment/episode_state_jamb_bound/output'
base.mkdir(exist_ok=True)
reference=p/'benchmark/receipts/episode-first-geometry-bound-result-20261124.json'
prior=json.loads(reference.read_text())
intact=sorted((p/'experiment/jamb_occlusion_transfer/output/v1/scenes').glob('scene-*.pt'))
fragmented=sorted((p/'experiment/jamb_endpoint_dedupe/output/v1/holdout').glob('scene-*.pt'))
assert len(intact)==12 and len(fragmented)==8
def load(f):return torch.load(f,map_location='cpu',weights_only=True)
assert {f.as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in intact+fragmented}==prior['sources']
a=[load(f) for f in intact];b=[load(f) for f in fragmented]
states=('inert','approach_only','departure_only','closed_return')
def feature(t, richer):
    x=t['features'][:,:6].numpy();times=t['timestamps_ms'].numpy()
    assert len(x)>0 and len(x)==len(times)
    q=np.linspace(times[0],times[-1],9)
    seq=np.stack([np.interp(q,times,x[:,i]) for i in range(6)],axis=1)
    # Geometry in image coordinates only. No physical actor labels, camera family or truth time.
    v=np.r_[seq.ravel(),x.min(0),x.max(0),x.mean(0),(times[-1]-times[0])/1000.,float(t['role']=='outside')]
    return np.r_[v,t['jamb'].numpy()] if richer else v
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
def merge_jamb(ts):
    # Count-weighted pathlet mean; extrema of fragment observation time proxy
    # for first/last pathlet time. Overlapping pathlets cannot be deduplicated.
    available=any(float(t['jamb'][-1]) for t in ts)
    valid=[t for t in ts if t['jamb_pathlets']>0 and float(t['jamb'][-1])]
    if not valid:
        result=torch.zeros(25)
        result[-1]=float(available)
        return result
    weight=torch.tensor([t['jamb_pathlets'] for t in valid],dtype=torch.float32)
    mean=(torch.stack([t['jamb'][:6] for t in valid])*weight[:,None]).sum(0)/weight.sum()
    first=min(valid,key=lambda t:float(t['timestamps_ms'][0]))['jamb'][6:12]
    last=max(valid,key=lambda t:float(t['timestamps_ms'][-1]))['jamb'][12:18]
    return torch.cat((mean,first,last,last-first,torch.ones(1)))
def group(scene):
    g=defaultdict(list)
    for i,t in enumerate(scene['tracks']):
        actor=t['actor_id'].split(':')
        key=actor[1] if len(actor)==3 and float(actor[2])>=.98 else f'unknown-{i}'
        g[(t['role'],key)].append(t)
    out=[]
    for (role,_),ts in g.items():
        samples={}
        for t in ts:
            for time,row in zip(t['timestamps_ms'],t['features'],strict=True):
                time=float(time)
                if time not in samples or float(row[5])>float(samples[time][5]):samples[time]=row
        if not samples:continue
        times=sorted(samples)
        out.append({'role':role,'features':torch.stack([samples[t] for t in times]),'timestamps_ms':torch.tensor(times),'jamb':merge_jamb(ts)})
    return out
results={}
for richer in (False,True):
    rows=[]
    for family in sorted({s['family'] for s in b}):
        train=[t for s in a if s['family']!=family for t in s['tracks'] if len(t['features'])]
        assert len({s['family'] for s in a if s['family']!=family})==3
        x=torch.tensor(np.stack([feature(t,richer) for t in train]),dtype=torch.float32)
        y=torch.tensor([t['label'] for t in train])
        mean=x.mean(0);std=x.std(0).clamp(min=.01)
        x=(x-mean)/std
        models=[]
        for seed in (17,29,43):
            torch.manual_seed(seed)
            m=nn.Sequential(nn.Linear(x.shape[1],64),nn.GELU(),nn.Linear(64,4))
            opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
            for _ in range(100):
                opt.zero_grad();loss=F.cross_entropy(m(x),y);loss.backward();opt.step()
            models.append(m.eval())
        @torch.no_grad()
        def predict(ts):
            z=(torch.tensor(np.stack([feature(t,richer) for t in ts]),dtype=torch.float32)-mean)/std
            return torch.stack([m(z) for m in models]).mean(0).argmax(1).tolist()
        for s in [s for s in b if s['family']==family]:
            control=next(t for t in a if t['scene']==s['scene'])
            v={'intact_oracle': [t for t in control['tracks'] if len(t['features'])],
               'runtime_fragments':s['tracks'],
               'oracle_grouped_runtime':group(s)}
            counts={k:count(ts,predict(ts)) for k,ts in v.items()}
            rows.append({'family':family,'scene':s['scene'],'truth':s['truth_counts'],'counts':counts})
    summary={k:{'exact':sum(r['counts'][k]==r['truth'] for r in rows),'fp':sum(max(0,r['counts'][k][d]-r['truth'][d]) for r in rows for d in ('entry','exit')),'fn':sum(max(0,r['truth'][d]-r['counts'][k][d]) for r in rows for d in ('entry','exit'))} for k in ('intact_oracle','runtime_fragments','oracle_grouped_runtime')}
    results['geometry_jamb' if richer else 'geometry']={'summary':summary,'rows':rows}
assert results['geometry']['summary']==prior['summary']
assert results['geometry']['rows']==prior['rows']
out={'scope':'consumed synthetic leave-one-physical-family-out; ideal grouping diagnostic, no settled P065 comparison','reference_sha256':hashlib.sha256(reference.read_bytes()).hexdigest(),'results':results,'sources':prior['sources']}
(base/'v1.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v['summary'] for k,v in results.items()},indent=2))
