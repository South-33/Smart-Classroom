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


class ConflictRecurrence:
    """Compile an exact independent-set partition into a shared decision DAG.

    Each node partitions on one proposal. Exclusion removes that proposal;
    inclusion also removes every conflicting proposal. The empty state has
    weight one. Equivalent remaining masks share a node, never a set weight.
    """
    def __init__(self, proposals, limit=LIMIT):
        self.n=len(proposals)
        masks=[sum(1<<j for j,q in enumerate(proposals) if not p.capacity.isdisjoint(q.capacity)) | (1<<i)
               for i,p in enumerate(proposals)]
        memo={0:0}; nodes=[(-1,0,0)]; depth=[0]; counts=[1]; sizes=[0]

        def visit(mask):
            if mask in memo:
                return memo[mask]
            if len(nodes)>=limit:
                raise OverflowError('exact conflict recurrence state budget exceeded')
            i=max((j for j in range(self.n) if mask & (1<<j)),
                  key=lambda j:(mask & masks[j]).bit_count())
            a=visit(mask & ~(1<<i)); b=visit(mask & ~masks[i])
            if len(nodes)>=limit:
                raise OverflowError('exact conflict recurrence state budget exceeded')
            idx=len(nodes); memo[mask]=idx
            nodes.append((i,a,b)); depth.append(1+max(depth[a],depth[b]))
            counts.append(counts[a]+counts[b]); sizes.append(max(sizes[a],1+sizes[b]))
            return idx

        self.root=visit((1<<self.n)-1)
        self.states=len(nodes)
        self.count=counts[self.root]; self.max_events=sizes[self.root]
        self.nodes=nodes
        levels=np.asarray(depth); data=np.asarray(nodes,dtype=np.int64)
        self.layers=[]
        for d in range(1,max(depth)+1):
            ids=np.flatnonzero(levels==d)
            self.layers.append((ids,*data[ids].T))

    def values(self, logits, maximum=False):
        values=np.zeros(self.states,dtype=np.float64)
        for ids,i,a,b in self.layers:
            left,right=values[a],values[b]+logits[i]
            values[ids]=np.maximum(left,right) if maximum else np.logaddexp(left,right)
        return values

    def map(self, logits):
        values=self.values(logits,maximum=True)
        chosen=[]; node=self.root
        while node:
            i,a,b=self.nodes[node]
            if values[b]+logits[i]>values[a]:
                chosen.append(i); node=b
            else:
                node=a
        return tuple(sorted(chosen))


class LogPartition(torch.autograd.Function):
    """Exact reverse-mode derivative of the compiled CPU log partition."""
    @staticmethod
    def forward(ctx, logits, graph):
        z=logits.detach().numpy().astype(np.float64)
        values=graph.values(z)
        ctx.graph,ctx.z,ctx.values=graph,z,values
        return logits.new_tensor(values[graph.root])

    @staticmethod
    def backward(ctx, upstream):
        graph,z,v=ctx.graph,ctx.z,ctx.values
        adj=np.zeros(graph.states); adj[graph.root]=1.
        grad=np.zeros(graph.n)
        for ids,i,a,b in reversed(graph.layers):
            left=adj[ids]*np.exp(v[a]-v[ids])
            right=adj[ids]*np.exp(v[b]+z[i]-v[ids])
            np.add.at(adj,a,left); np.add.at(adj,b,right); np.add.at(grad,i,right)
        return upstream*upstream.new_tensor(grad),None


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
        graph=ConflictRecurrence(proposals)
        edges=eligible(local,proposals,cohort.audit(s)['boxes'],truth)
        positive,count=positive_sets(edges,proposals)
        expected=old[s.key]['arms']['combined']
        if len(proposals)!=expected['proposals'] or count!=expected['matched']:
            raise ValueError('prior oracle parity differs: '+str(s.key))
        result.append(dict(key=s.key,fold=s.fold,close=bool(control['close_witnesses']),truth=truth,
                           p065=control['scores'],proposals=proposals,graph=graph,
                           positive=positive,indices=padded(sorted(positive),len(proposals)),
                           x=torch.from_numpy(x),oracle=count))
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
                terms.append(LogPartition.apply(z,c['graph'])-torch.logsumexp(set_scores(z,c['indices']),0))
            loss=torch.stack(terms).mean()
            loss.backward();optimizer.step();total+=float(loss.detach())*len(group)
        losses.append(total/len(train))
    out=[]
    model.eval()
    with torch.no_grad():
        for c in test:
            z=model((c['x']-mean)/scale).flatten()
            chosen=c['graph'].map(z.numpy())
            events=[dict(direction=c['proposals'][j].direction,
                         timestamp_ms=(c['proposals'][j].lo_ms+c['proposals'][j].hi_ms)/2,
                         emitted_at_ms=11000.,settlement='paired') for j in chosen]
            scored=score(dict(events=events),c['truth'],'/'.join(c['key']))
            out.append(dict(key=list(c['key']),fold=fold,close=c['close'],truth=c['truth'],p065=c['p065'],
                            scores=scored,events=events,selected=list(chosen),logits=z.tolist(),
                            selected_positive=chosen in c['positive'],oracle=c['oracle']))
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
        result=dict(freeze_sha256=digest,bindings=f['bindings'],decision='exact_recurrence_budget_failed',reason=str(exc))
    else:
        counts=dict(scenes=len(cases),proposals=sum(len(c['proposals']) for c in cases),
                    feasible_sets=sum(c['graph'].count for c in cases),max_sets=max(c['graph'].count for c in cases),
                    states=sum(c['graph'].states for c in cases),max_states=max(c['graph'].states for c in cases),
                    max_events=max(c['graph'].max_events for c in cases),
                    positive_sets=sum(len(c['positive']) for c in cases),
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
