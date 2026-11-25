"""Reusable exact set likelihood and evidence for resource-exclusive intervals.

No cross-camera appearance or actor input. Synthetic actor credit is used
only to define the numerator during fitting and to diagnose oracle coverage.
Whole-clip decoding is a development test, not a streaming implementation.
"""
from collections import Counter

import numpy as np
import torch

from pipeline.passage.benchmark.track_audit_snapshot import audit_credit
from pipeline.passage.experiment.transfer_feasibility.detector_evidence import DetectorEvidence
from pipeline.passage.experiment.transfer_feasibility.interval_path_capacity import paths, candidates, allocate
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.experiment.transfer_feasibility.weak_episodes import local_episodes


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
