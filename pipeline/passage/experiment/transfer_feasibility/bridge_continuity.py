"""Event-conditioned same-camera bridge separability, not track repair.

All features are local geometry, resource intersections and clock differences.
Privileged synthetic credit is used only for the target and capacity audit.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.passage.benchmark.track_audit_snapshot import iou
from pipeline.passage.experiment.transfer_feasibility.interval_path_capacity import allocate
from pipeline.passage.experiment.transfer_feasibility.interval_set_evidence import IntervalEvidence, pure_bridges
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.training.source_binding import sha256_file


def geometry(row):
    x1,y1,x2,y2 = row['bbox']
    return np.asarray([(x1+x2)/640,(y1+y2)/480,(x2-x1)/320,(y2-y1)/240])


def motion(rows):
    """Observed adjacent changes; do not interpolate across missing ticks."""
    if len(rows)<2:
        return [0.]*8
    ticks=np.asarray([r['frame_index'] for r in rows]); g=np.asarray([geometry(r) for r in rows])
    dt=np.diff(ticks); v=np.diff(g,axis=0)/dt[:,None]
    return [*np.median(np.abs(v),axis=0),*np.max(np.abs(v),axis=0)]


def bridge_features(local,q,b):
    source=b.endpoint=='source'
    endpoint=local[q.source if source else q.destination]
    alternative=local[b.path]
    # Orient every bridge from the shared endpoint toward the opposite side.
    sign=1 if source else -1
    shared=sorted(b.shared,key=lambda i:sign*alternative.rows[i]['frame_index'])
    opposite=sorted(b.opposite,key=lambda i:sign*alternative.rows[i]['frame_index'])
    a,z=alternative.rows[shared[-1]],alternative.rows[opposite[0]]
    gap=sign*(z['frame_index']-a['frame_index'])
    between=[r for r in alternative.rows if min(a['frame_index'],z['frame_index'])<=r['frame_index']<=max(a['frame_index'],z['frame_index'])]
    ga,gz=geometry(a),geometry(z)
    sr={alternative.resources[i] for i in shared}; zr={alternative.resources[i] for i in opposite}
    # Independent detector paths supporting either or both subsets; aliases
    # measure observation overlap, not guaranteed person identity.
    overlap=[]
    for p in local:
        if p.role==alternative.role and p.kind=='detector':
            ids=set(p.resources); overlap.append((len(ids&sr)/len(sr),len(ids&zr)/len(zr)))
    joint=max((min(x,y) for x,y in overlap),default=0.)
    out=[float(source),float(alternative.role=='inside'),(q.hi_ms-q.lo_ms)/4000,
         *[float(endpoint.kind==k) for k in ('track','detector','extended_track')],
         *[float(alternative.kind==k) for k in ('track','detector','extended_track')],
         len(shared)/32,len(opposite)/32,len(shared)/len(endpoint.rows),len(opposite)/len(alternative.rows),
         gap/32,len(between)/max(1,gap+1),iou(a['bbox'],z['bbox']),
         *ga,*gz,*np.abs(gz-ga),*motion(between),
         *motion([alternative.rows[i] for i in sorted(shared[-8:])]),
         *motion([alternative.rows[i] for i in sorted(opposite[:8])]),
         max((x for x,y in overlap),default=0.),max((y for x,y in overlap),default=0.),joint,
         max((y for x,y in overlap if x>0),default=0.),max((x for x,y in overlap if y>0),default=0.)]
    return np.asarray(out,dtype=np.float64)


def fit(x,y):
    """Fixed balanced unit-ridge least squares, fold-only standardization."""
    mean=x.mean(0); scale=x.std(0).clip(.05,None)
    a=np.column_stack((np.ones(len(x)),(x-mean)/scale))
    counts=np.bincount(y,minlength=2)
    if not all(counts):
        raise ValueError('fold lacks both bridge labels')
    weights=len(y)/(2*counts[y]); penalty=np.eye(a.shape[1]);penalty[0,0]=0
    coef=np.linalg.solve(a.T@(weights[:,None]*a)+penalty,a.T@(weights*y))
    return mean,scale,coef


def predict(model,x):
    mean,scale,coef=model
    return coef[0]+((x-mean)/scale)@coef[1:]


def run(path):
    f=json.loads(path.read_bytes()); digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:
            raise ValueError('bound file differs: '+p)
    ev=IntervalEvidence(f)
    old=bound_json(f['prior_selection'],f['bindings']['files'][f['prior_selection']])
    prior=bound_json(f['prior_bridge'],f['bindings']['files'][f['prior_bridge']])
    saved={tuple(c['key']):c for c in old['cases']}
    expected={tuple(c['key']):c for c in prior['cases']}
    cases=[]
    for s in ev.scenes:
        observed=ev.read(s); pp=observed.proposals; options=observed.bridges()
        # Extract all anonymous features before reading privileged targets.
        x=[bridge_features(observed.local,q,b) for q,bs in zip(pp,options,strict=True) for b in bs]
        credit=ev.audit(s,observed); control=ev.cohort.control(s)
        truth=control['truth']; edges,_,count=ev.targets(s,observed,credit,truth)
        pure=pure_bridges(pp,options,credit)
        y=[int(b in good) for bs,good in zip(options,pure,strict=True) for b in bs]
        indices=[j for j,bs in enumerate(options) for _ in bs]
        if (count!=expected[s.key]['oracle'] or sum(bool(x) for x in pure)!=expected[s.key]['pure_bridge_proposals']):
            raise ValueError('prior bridge parity differs')
        cases.append(dict(key=s.key,fold=s.fold,close=bool(control['close_witnesses']),truths=len(truth),
                          proposals=pp,edges=edges,oracle=count,x=np.asarray(x),y=np.asarray(y,dtype=int),
                          indices=indices,pure={j for j,bs in enumerate(pure) if bs},
                          selected=saved.get(s.key,{}).get('selected',[])))
    if (len(cases)!=104 or sum(len(c['proposals']) for c in cases)!=2140 or sum(len(c['y']) for c in cases)!=1512
            or sum(c['y'].sum() for c in cases)!=1249 or sum(len(c['pure']) for c in cases)!=646):
        raise ValueError('bridge scope differs')
    results=[]
    for fold in range(4):
        train=[c for c in cases if c['fold']!=fold and len(c['y'])]
        model=fit(np.concatenate([c['x'] for c in train]),np.concatenate([c['y'] for c in train]))
        for c in cases:
            if c['fold']!=fold:continue
            z=predict(model,c['x']) if len(c['y']) else np.empty(0)
            selected=z>=.5
            veto={j for j,b in zip(c['indices'],selected,strict=True) if b}
            y=c['y']; pure=c['pure']; pp=c['proposals']
            remaining=len(allocate({i:[j for j in e if j not in veto] for i,e in c['edges'].items()},pp))
            results.append(dict(key=list(c['key']),fold=fold,close=c['close'],truths=c['truths'],oracle=c['oracle'],
                                retained=remaining,proposals=len(pp),pure=len(pure),veto=len(veto),
                                pure_veto=len(pure&veto),nonpure_veto=len(veto-pure),
                                bridge_counts=dict(tp=int(sum(selected&(y==1))),fp=int(sum(selected&(y==0))),
                                                   tn=int(sum(~selected&(y==0))),fn=int(sum(~selected&(y==1)))),
                                selected_prior=c['selected'],selected_prior_veto=sorted(veto&set(c['selected'])),
                                veto_indices=sorted(veto),bridge_scores=z.tolist(),bridge_labels=y.tolist(),bridge_proposals=c['indices']))
    summary={}
    for scope in ('all','close','positive','retreat','counterflow','negative'):
        rows=[c for c in results if scope=='all' or (scope=='close' and c['close']) or c['key'][1]==scope]
        summary[scope]={k:sum(c[k] for c in rows) for k in ('truths','oracle','retained','proposals','pure','veto','pure_veto','nonpure_veto')}
        summary[scope]['bridge_counts']={k:sum(c['bridge_counts'][k] for c in rows) for k in ('tp','fp','tn','fn')}
    negatives=[c for c in results if c['key'][1]=='negative' and c['selected_prior']]
    if len(negatives)!=2 or sum(len(c['selected_prior']) for c in negatives)!=2:
        raise ValueError('prior false-exit extent differs')
    gate=dict(capacity=summary['all']['retained']>=149,close=summary['close']['retained']>=36,
              pure_recall=summary['all']['pure_veto']>=323,
              prior_negative_nulls=all(c['selected_prior']==c['selected_prior_veto'] for c in negatives))
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gate,cases=results,
                decision='bridge_separability_pass' if all(gate.values()) else 'bridge_separability_reject')
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:
        h.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(summary=summary,gate=gate,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
