"""Exact latent event-set likelihood over resource-exclusive interval proposals.

No cross-camera appearance or actor input. Synthetic actor credit is used
only to define the numerator during fitting and to diagnose oracle coverage.
Whole-clip decoding is a development test, not a streaming implementation.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from pipeline.passage.benchmark.track_audit_snapshot import audit_credit
from pipeline.passage.experiment.transfer_feasibility.detector_evidence import DetectorEvidence
from pipeline.passage.experiment.transfer_feasibility.interval_path_capacity import paths, candidates, allocate
from pipeline.passage.experiment.transfer_feasibility.p065_rendered_control import score, publish
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.experiment.transfer_feasibility.weak_episodes import local_episodes
from pipeline.passage.training.source_binding import sha256_file


LIMIT = 100_000


def feasible_sets(proposals, limit=LIMIT):
    """Enumerate all independent sets once, including empty, with a hard cap."""
    masks = [sum(1 << j for j,q in enumerate(proposals) if not p.capacity.isdisjoint(q.capacity)) | (1 << i)
             for i,p in enumerate(proposals)]
    result = []

    def visit(remaining, chosen):
        if len(result)>=limit:
            raise OverflowError('exact feasible set budget exceeded')
        result.append(chosen)
        while remaining:
            bit=remaining & -remaining
            i=bit.bit_length()-1
            remaining ^= bit
            visit(remaining & ~masks[i], chosen+(i,))

    visit((1<<len(proposals))-1,())
    return result


def eligible(local, proposals, boxes, truth):
    owners=[]
    for path in local:
        counts=Counter(a for a in audit_credit(path.rows,boxes) if a is not None)
        a,n=counts.most_common(1)[0] if counts else (None,0)
        owners.append(a if n>=.8*len(path.rows) else None)
    return {i:[j for j,p in enumerate(proposals) if p.direction==e['direction']
               and owners[p.source]==owners[p.destination]==e['actor_id']
               and p.lo_ms-125<=e['timestamp_ms']<=p.hi_ms+125]
            for i,e in enumerate(truth)}


def positive_sets(edges, proposals):
    """Marginalize distinct maximum-coverage correct sets, not assignments."""
    count=len(allocate(edges,proposals))
    result=set()
    order=sorted(edges,key=lambda i:(len(edges[i]),i))

    def visit(k, used, chosen):
        if len(chosen)==count:
            result.add(tuple(sorted(chosen)))
            return
        if len(chosen)+len(order)-k<count:
            return
        for j in edges[order[k]]:
            cap=proposals[j].capacity
            if cap.isdisjoint(used):
                visit(k+1,used|cap,chosen+(j,))
        visit(k+1,used,chosen)

    visit(0,frozenset(),())
    return result,count


def path_features(path, anchor, size):
    """Anchor-relative geometry and motion, with explicit missing samples."""
    rows={r['frame_index']:r for r in path.rows}
    ticks=sorted(rows)
    scale=np.tile(size,2)
    out=[float(path.kind==k) for k in ('track','detector','extended_track')]
    out.extend([(anchor-ticks[0])/32,(ticks[-1]-anchor)/32,len(rows)/32,
                len(rows)/(ticks[-1]-ticks[0]+1)])
    for offset in (-16,-8,-4,-2,-1,0,1,2,4,8,16):
        r=rows.get(anchor+offset)
        if r is None:
            out.extend([0.]*6)
        else:
            out.extend([1.,* (np.asarray(r['bbox'])/scale),
                        float(r.get('detection_confidence',r.get('confidence',0.)))])
    return out


def features(local, proposals, sizes):
    result=[]
    for p in proposals:
        s,d=local[p.source],local[p.destination]
        lo,hi=int(p.lo_ms/125),int(p.hi_ms/125)
        # Only relative time, local-camera boxes and detector/track metadata.
        result.append([float(p.direction=='entry'),(hi-lo)/32,
                       *path_features(s,lo,sizes[s.role]),*path_features(d,hi,sizes[d.role])])
    return np.asarray(result,dtype=np.float32).reshape(-1,148)


def padded(sets,n):
    width=max(1,max(map(len,sets)))
    array=np.full((len(sets),width),n,dtype=np.int64)
    for i,s in enumerate(sets):
        array[i,:len(s)]=s
    return torch.from_numpy(array)


def set_scores(logits, indices):
    return torch.cat((logits,logits.new_zeros(1)))[indices].sum(dim=1)


def prepare(f):
    readers=[DetectorEvidence(r['freeze_path'],r['freeze_sha256'],r['result_sha256']) for r in f['acquisitions']]
    cohort=readers[0].cohort
    by_key={s.key:r for r in readers for s in r.scenes}
    if len(by_key)!=104 or any(r.cohort.scenes!=cohort.scenes for r in readers):
        raise ValueError('acquisition scope differs')
    prior=bound_json(f['prior_capacity'],f['bindings']['files'][f['prior_capacity']])
    old={tuple(c['key']):c for c in prior['cases']}
    result=[]
    for s in cohort.scenes:
        tape,frames=by_key[s.key].read(s)
        _,local=paths(tape,frames,local_episodes(tape,frames))
        proposals=candidates(local)
        sizes={}
        for r in tape.observations:
            size=tuple(r['frame_size'])
            if sizes.setdefault(r['camera_role'],size)!=size:
                raise ValueError('frame size varies')
        # Frozen rendered source has the same 320x240 raster in both roles.
        if any(v!=(320,240) for v in sizes.values()):
            raise ValueError('unexpected raster')
        sizes=dict(inside=(320,240),outside=(320,240))
        control=cohort.control(s); truth=control['truth']
        # Build all anonymous candidates and features before reading audit credit.
        x=features(local,proposals,sizes)
        sets=feasible_sets(proposals)
        edges=eligible(local,proposals,cohort.audit(s)['boxes'],truth)
        positive,count=positive_sets(edges,proposals)
        mask=torch.tensor([v in positive for v in sets],dtype=torch.bool)
        expected=old[s.key]['arms']['combined']
        if len(proposals)!=expected['proposals'] or count!=expected['matched'] or int(mask.sum())!=len(positive):
            raise ValueError('prior oracle parity differs: '+str(s.key))
        result.append(dict(key=s.key,fold=s.fold,close=bool(control['close_witnesses']),truth=truth,
                           p065=control['scores'],proposals=proposals,sets=sets,indices=padded(sets,len(proposals)),
                           positive=mask,x=torch.from_numpy(x),oracle=count))
    return result


def fit_fold(cases,fold,settings):
    train=[c for c in cases if c['fold']!=fold]; test=[c for c in cases if c['fold']==fold]
    torch.manual_seed(settings['seed']+fold)
    rows=torch.cat([c['x'] for c in train]); mean=rows.mean(0); scale=rows.std(0,unbiased=False).clamp_min(.05)
    model=nn.Sequential(nn.Linear(rows.shape[1],64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,1))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng(settings['seed']+fold)
    losses=[]
    for epoch in range(settings['epochs']):
        total=0.
        for group in np.array_split(rng.permutation(len(train)),10):
            optimizer.zero_grad()
            terms=[]
            for i in group:
                c=train[int(i)]
                z=model((c['x']-mean)/scale).flatten()
                scores=set_scores(z,c['indices'])
                terms.append(torch.logsumexp(scores,0)-torch.logsumexp(scores[c['positive']],0))
            loss=torch.stack(terms).mean()
            loss.backward();optimizer.step();total+=float(loss.detach())*len(group)
        losses.append(total/len(train))
    out=[]
    model.eval()
    with torch.no_grad():
        for c in test:
            z=model((c['x']-mean)/scale).flatten()
            scores=set_scores(z,c['indices']); index=int(scores.argmax())
            chosen=c['sets'][index]
            events=[dict(direction=c['proposals'][j].direction,
                         timestamp_ms=(c['proposals'][j].lo_ms+c['proposals'][j].hi_ms)/2,
                         emitted_at_ms=11000.,settlement='paired') for j in chosen]
            scored=score(dict(events=events),c['truth'],'/'.join(c['key']))
            out.append(dict(key=list(c['key']),fold=fold,close=c['close'],truth=c['truth'],p065=c['p065'],
                            scores=scored,events=events,selected=list(chosen),logits=z.tolist(),
                            selected_positive=bool(c['positive'][index]),oracle=c['oracle']))
    return dict(fold=fold,losses=losses,cases=out)


def summarize(rows):
    result={}
    for scope in ('all','close','positive','retreat','counterflow','negative'):
        selected=[r for r in rows if scope=='all' or (scope=='close' and r['close']) or r['key'][1]==scope]
        result[scope]=dict(scenes=len(selected),truths=sum(len(r['truth']) for r in selected),
                           exact=sum(r['scores']['canonical']['fp']==r['scores']['canonical']['fn']==0 for r in selected),
                           **{arm:{metric:{k:sum(r[arm][metric][k] for r in selected) for k in ('tp','fp','fn')}
                                   for metric in ('canonical','midpoint500')} for arm in ('p065','scores')})
    return result


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:
            raise ValueError('bound input differs: '+p)
    torch.set_num_threads(2)
    start=time.perf_counter()
    try:
        cases=prepare(f)
    except OverflowError as exc:
        result=dict(freeze_sha256=digest,bindings=f['bindings'],decision='exact_enumeration_budget_failed',reason=str(exc))
    else:
        counts=dict(scenes=len(cases),proposals=sum(len(c['proposals']) for c in cases),
                    feasible_sets=sum(len(c['sets']) for c in cases),max_sets=max(len(c['sets']) for c in cases),
                    max_events=max(max(map(len,c['sets'])) for c in cases),
                    positive_sets=sum(int(c['positive'].sum()) for c in cases),
                    oracle=sum(c['oracle'] for c in cases),prepare_seconds=time.perf_counter()-start)
        print(json.dumps(counts),flush=True)
        if counts['oracle']!=154 or counts['proposals']!=2140:
            raise ValueError('capacity parity differs')
        folds=[]; rows=[]
        for fold in range(4):
            cp=Path(f['result_path']).parent/f'fold-{fold}.json'
            if cp.exists():
                saved=json.loads(cp.read_bytes())
                if saved['freeze_sha256']!=digest or saved['fold']!=fold:
                    raise ValueError('fold checkpoint differs')
            else:
                saved=dict(freeze_sha256=digest,**fit_fold(cases,fold,f['settings']))
                publish(cp,saved)
            if {tuple(r['key']) for r in saved['cases']}!={c['key'] for c in cases if c['fold']==fold}:
                raise ValueError('fold extent differs')
            folds.append(dict(path=cp.as_posix(),sha256=sha256_file(cp),fold=fold,losses=saved['losses']))
            rows.extend(saved['cases'])
            summary=summarize(rows); print('fold',fold,json.dumps(summary['all']),flush=True)
            # Complete all folds unless the frozen gate is already impossible.
            total=summary['all']['scores']['canonical']; close=summary['close']['scores']['canonical']
            remaining=160-summary['all']['truths']; remaining_close=40-summary['close']['truths']
            if (total['tp']+remaining<130 or total['fp']>11 or close['tp']+remaining_close<32
                    or summary['negative']['scores']['canonical']['fp']>0):
                break
        passed=(len(folds)==4 and total['tp']>=130 and total['fp']<=11 and close['tp']>=32
                and summary['negative']['scores']['canonical']['fp']==0)
        result=dict(freeze_sha256=digest,bindings=f['bindings'],tractability=counts,summary=summary,
                    folds=folds,cases=rows,decision='structured_interval_pilot_pass' if passed else 'structured_interval_pilot_reject')
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:
        h.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('cases','bindings','folds')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
