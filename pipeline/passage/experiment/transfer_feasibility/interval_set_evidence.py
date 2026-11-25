"""Reusable exact set likelihood and evidence for resource-exclusive intervals.

No cross-camera appearance or actor input. Synthetic actor credit is used
only to define the numerator during fitting and to diagnose oracle coverage.
Whole-clip decoding is a development test, not a streaming implementation.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from pipeline.passage.benchmark.track_audit_snapshot import audit_credit
from pipeline.passage.experiment.transfer_feasibility.detector_evidence import DetectorEvidence
from pipeline.passage.experiment.transfer_feasibility.interval_path_capacity import LocalPath, Candidate, ResourceFrame, paths_with_frames, candidates, allocate
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json, unique_index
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


def majority_owner(credits):
    counts=Counter(a for a in credits if a is not None)
    a,n=counts.most_common(1)[0] if counts else (None,0)
    return a if n>=.8*len(credits) else None


def path_credits(local, boxes):
    """Build the mask-box index once, preserving each alternative's own bbox."""
    credit=iter(audit_credit([r for p in local for r in p.rows],boxes))
    return tuple(tuple(next(credit) for _ in p.rows) for p in local)


def eligible_from_credit(proposals, credits, truth):
    owners=[majority_owner(c) for c in credits]
    return {i:[j for j,p in enumerate(proposals) if p.direction==e['direction']
               and owners[p.source]==owners[p.destination]==e['actor_id']
               and p.lo_ms-125<=e['timestamp_ms']<=p.hi_ms+125]
            for i,e in enumerate(truth)}


def eligible(local, proposals, boxes, truth):
    return eligible_from_credit(proposals,path_credits(local,boxes),truth)


@dataclass(frozen=True)
class Bridge:
    """An observed same-role alternative, not a continuity decision.

    Indices refer to rows in the alternative path. No credit is included.
    """
    endpoint: str
    path: int
    shared: tuple[int, ...]
    opposite: tuple[int, ...]


def bridge_options(local, proposals):
    """Reproduce the fixed post-result bridge definition for both endpoints."""
    by_role={role:[(i,p) for i,p in enumerate(local) if p.role==role]
             for role in ('inside','outside')}
    result=[]
    for q in proposals:
        options=[]
        for source in (True,False):
            a=local[q.source if source else q.destination]
            anchor=int((q.lo_ms if source else q.hi_ms)/125)
            opposite=int((q.hi_ms if source else q.lo_ms)/125)
            sign=1 if source else -1
            before={rid for row,rid in zip(a.rows,a.resources,strict=True)
                    if sign*(row['frame_index']-anchor)<=0}
            for i,b in by_role[a.role]:
                shared=tuple(j for j,rid in enumerate(b.resources) if rid in before)
                if len(shared)<3:
                    continue
                after=tuple(j for j,row in enumerate(b.rows) if sign*(row['frame_index']-opposite)>=0)
                if len(after)>=3:
                    options.append(Bridge('source' if source else 'destination',i,shared,after))
        result.append(tuple(options))
    return tuple(result)


def pure_bridges(proposals, options, credits):
    """Privileged audit only: same majority owner in both bridge subsets."""
    owners=[majority_owner(c) for c in credits]
    result=[]
    for q,bridges in zip(proposals,options,strict=True):
        pure=[]
        for b in bridges:
            target=owners[q.source if b.endpoint=='source' else q.destination]
            c=credits[b.path]
            if target is not None and majority_owner([c[i] for i in b.shared])==majority_owner([c[i] for i in b.opposite])==target:
                pure.append(b)
        result.append(tuple(pure))
    return tuple(result)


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


@dataclass(frozen=True)
class IntervalScene:
    key: tuple[str, str]
    tape_sha256: str
    local: tuple[LocalPath, ...]
    proposals: tuple[Candidate, ...]
    frames: tuple[ResourceFrame, ...]

    def bridges(self):
        return bridge_options(self.local,self.proposals)

    def features(self):
        return features(self.local,self.proposals,dict(inside=(320,240),outside=(320,240)))


@dataclass(frozen=True)
class FrameCredit:
    """Privileged labels in the same row order as a ResourceFrame."""
    raw: tuple[str | None, ...]
    tracked: tuple[str | None, ...]
    visible: tuple[str, ...]


def frame_credits(frames, boxes):
    """One credit join for all rows; aliased geometry keeps separate labels."""
    visible=defaultdict(list)
    for r in boxes:
        if r['bbox'] is not None:
            visible[r['role'],r['source_frame']].append(r['actor_id'])
    credit=iter(audit_credit([r for f in frames for _,r in (*f.raw,*f.tracked)],boxes))
    return tuple(FrameCredit(tuple(next(credit) for _ in f.raw),
                             tuple(next(credit) for _ in f.tracked),
                             tuple(sorted(visible[f.sample.camera_role,f.sample.frame_index])))
                 for f in frames)


class IntervalEvidence:
    """One anonymous path reconstruction; explicit audit and control access.

    Consumers retain the scene only as long as needed. No duplicated on-disk
    dataset or eager conflict-graph compilation for bridge-only diagnostics.
    Bind the parent freeze and result hashes in the caller's receipt.
    """
    def __init__(self,f):
        readers=[DetectorEvidence(r['freeze_path'],r['freeze_sha256'],r['result_sha256']) for r in f['acquisitions']]
        self.cohort=readers[0].cohort
        self.scenes=self.cohort.scenes
        self._by_key={}
        for reader in readers:
            if reader.cohort.scenes!=self.scenes:
                raise ValueError('acquisition cohort differs')
            for s in reader.scenes:
                if s.key in self._by_key:
                    raise ValueError('duplicate acquired scene')
                self._by_key[s.key]=reader
        prior=bound_json(f['prior_capacity'],f['bindings']['files'][f['prior_capacity']])
        self._old=unique_index(prior['cases'],lambda c:tuple(c['key']))
        if not set(self._by_key)==set(self._old)=={s.key for s in self.scenes}:
            raise ValueError('acquisition scope differs')

    def read(self,s):
        tape,frames=self._by_key[s.key].read(s)
        _,local,resource_frames=paths_with_frames(tape,frames,local_episodes(tape,frames))
        if sorted(i for f in resource_frames for i,_ in f.tracked)!=list(range(len(tape.observations))):
            raise ValueError('track resource clock differs')
        proposals=tuple(candidates(local))
        sizes={}
        for r in tape.observations:
            size=tuple(r['frame_size'])
            if sizes.setdefault(r['camera_role'],size)!=size:
                raise ValueError('frame size varies')
        # Frozen rendered source has the same 320x240 raster in both roles.
        if any(v!=(320,240) for v in sizes.values()):
            raise ValueError('unexpected raster')
        if len(proposals)!=self._old[s.key]['arms']['combined']['proposals']:
            raise ValueError('prior proposal parity differs: '+str(s.key))
        return IntervalScene(s.key,s.tape_sha256,local,proposals,resource_frames)

    def audit(self,s,observed):
        if observed.key!=s.key or observed.tape_sha256!=s.tape_sha256:
            raise ValueError('interval scene provenance differs')
        return path_credits(observed.local,self.cohort.audit(s)['boxes'])

    def audit_frames(self,s,observed):
        if observed.key!=s.key or observed.tape_sha256!=s.tape_sha256:
            raise ValueError('interval scene provenance differs')
        return frame_credits(observed.frames,self.cohort.audit(s)['boxes'])

    def targets(self,s,observed,credits,truth):
        if observed.key!=s.key or observed.tape_sha256!=s.tape_sha256:
            raise ValueError('interval scene provenance differs')
        edges=eligible_from_credit(observed.proposals,credits,truth)
        positive,count=positive_sets(edges,observed.proposals)
        if count!=self._old[s.key]['arms']['combined']['matched']:
            raise ValueError('prior oracle parity differs: '+str(s.key))
        return edges,positive,count


def prepare(f):
    evidence=IntervalEvidence(f)
    result=[]
    for s in evidence.scenes:
        observed=evidence.read(s)
        x=observed.features()
        graph=ConflictRecurrence(observed.proposals)
        control=evidence.cohort.control(s); truth=control['truth']
        _,positive,count=evidence.targets(s,observed,evidence.audit(s,observed),truth)
        result.append(dict(key=s.key,fold=s.fold,close=bool(control['close_witnesses']),truth=truth,
                           p065=control['scores'],proposals=list(observed.proposals),graph=graph,
                           positive=positive,indices=padded(sorted(positive),len(observed.proposals)),
                           x=torch.from_numpy(x),oracle=count))
    return result
