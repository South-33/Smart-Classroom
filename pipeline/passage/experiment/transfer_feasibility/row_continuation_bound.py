"""Anchor-conditioned raw row reachability; an explicit null, not a decoder.

The graph retains every admitted detection and all eligible local links. A
reciprocal witness at t consists of a path ending at t from the arrival anchor
and a path starting at t ending at the loss anchor. Since their time interiors
are disjoint, different witness rows guarantee joint resource exclusivity.
Unused rows remain clutter/unexplained; no maximum-cardinality assumption.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from pipeline.passage.benchmark.track_audit_snapshot import iou
from pipeline.passage.experiment.transfer_feasibility.interval_set_evidence import IntervalEvidence
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.training.source_binding import sha256_file


class RowGraph:
    def __init__(self, frames):
        self.rows = {}
        self.forward = defaultdict(list)
        self.backward = defaultdict(list)
        ticks = defaultdict(dict)
        for fr in frames:
            role,t = fr.sample.camera_role,fr.sample.frame_index
            ids=[]
            for rid,row in fr.raw:
                if rid in self.rows:raise ValueError('duplicate raw resource')
                self.rows[rid]=(role,t,row['bbox']);ids.append(rid)
            ticks[role][t]=ids
        for role,frames_by_tick in ticks.items():
            for t,ids in frames_by_tick.items():
                for u in range(t+1,t+4):
                    for a in ids:
                        for b in frames_by_tick.get(u,()):
                            if iou(self.rows[a][2],self.rows[b][2])>=.25:
                                self.forward[a].append(b);self.backward[b].append(a)

    def reachable(self, anchor, backwards=False, owners=None):
        if anchor not in self.rows:return frozenset()
        owner=owners[anchor] if owners is not None else None
        if owners is not None and owner is None:return frozenset()
        edges=self.backward if backwards else self.forward
        seen={anchor};pending=[anchor]
        while pending:
            for j in edges[pending.pop()]:
                if j not in seen and (owners is None or owners[j]==owner):
                    seen.add(j);pending.append(j)
        return frozenset(seen)


def local_null(graph,a,b,reach):
    """Same-side anchors must be connected by one chronological lineage."""
    if a not in graph.rows or b not in graph.rows:return False
    role,t,_=graph.rows[a];other,u,_=graph.rows[b]
    if role!=other:raise ValueError('local anchor roles differ')
    return b in reach(a,False) if t<=u else a in reach(b,False)


def witness(graph,loss,birth,t,reach):
    """Jointly feasible distinct rows at t, with disjoint path interiors."""
    if loss not in graph.rows or birth not in graph.rows:return ()
    role,lo,_=graph.rows[loss];other,hi,_=graph.rows[birth]
    if role!=other:raise ValueError('local anchor roles differ')
    if not hi<=t<=lo:return ()
    a=[i for i in reach(loss,True) if graph.rows[i][1]==t]
    b=[j for j in reach(birth,False) if graph.rows[j][1]==t]
    return tuple(sorted((i,j) for i in a for j in b if i!=j and iou(graph.rows[i][2],graph.rows[j][2])<.25))


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('bound input differs: '+p)
    def load(k):return bound_json(f[k],f['bindings']['files'][f[k]])
    old={tuple(c['key']):c for c in load('prior_witness')['cases']}
    diagnosis=load('prior_loss');focus={tuple(c['key']):c for c in diagnosis['cases']}
    neg={tuple(c['key']):c for c in load('negative_pairs')['cases']}
    ev=IntervalEvidence(f); cases=[]
    for s in ev.scenes:
        obs=ev.read(s);graph=RowGraph(obs.frames);pp=obs.proposals
        anon_cache={};pure_cache={}
        def reach(i,back):
            k=i,back
            if k not in anon_cache:anon_cache[k]=graph.reachable(i,back)
            return anon_cache[k]
        # Anonymous null connectivity is computed before any credit read.
        details=[]
        for d in old[s.key]['details']:
            i,j=d['pair'];a,b=pp[i],pp[j]
            links=[(a.anchors[0],b.anchors[1]),(b.anchors[0],a.anchors[1])]
            details.append(dict(pair=[i,j],null=[local_null(graph,*p,reach) for p in links],anchors=links))
        control=ev.cohort.control(s);truth=control['truth'];_,positive,count=ev.targets(s,obs,ev.audit(s,obs),truth)
        credits=ev.audit_frames(s,obs);owners={rid:c for fr,cr in zip(obs.frames,credits,strict=True) for (rid,_),c in zip(fr.raw,cr.raw,strict=True)}
        def pure(i,back):
            k=i,back
            if k not in pure_cache:pure_cache[k]=graph.reachable(i,back,owners)
            return pure_cache[k]
        correct=[]
        for d,previous in zip(details,old[s.key]['details'],strict=True):
            d['correct']=tuple(d['pair']) in positive
            if d['correct']!=previous['correct']:raise ValueError('correct pair parity differs')
            d['pure_null']=[local_null(graph,*p,pure) for p in d['anchors']]
            if d['correct']:correct.append(d)
        ticks=[]
        for t in focus.get(s.key,{}).get('ticks',[]):
            raw_pairs={frozenset((i,j)) for i,j in t['nonoverlapping']}
            supports=[]
            actor_by_direction={e['direction']:e['actor_id'] for e in truth}
            for d in correct:
                # A whole-path credited pair may still have a wrong anchor.
                # Require the actual raw anchor credits for this oracle.
                if not all(owners.get(rid)==actor_by_direction[pp[j].direction]
                           for j in d['pair'] for rid in pp[j].anchors):continue
                for loss,birth in d['anchors']:
                    if loss not in graph.rows or graph.rows[loss][0]!=t['role']:continue
                    for i,j in witness(graph,loss,birth,t['tick'],pure):
                        if frozenset((i,j)) in raw_pairs:
                            supports.append(dict(pair=d['pair'],loss=loss,birth=birth,rows=[i,j]))
            ticks.append(dict(role=t['role'],tick=t['tick'],old=bool(t['correct_anchored']),supported=bool(supports),witnesses=supports))
        by_pair={tuple(d['pair']):d for d in details};consistent=[]
        for d in neg.get(s.key,{}).get('details',[]):
            if d['category']!='same_owner_on_each_side':continue
            row=by_pair[tuple(d['pair'])];consistent.append(row)
        cases.append(dict(key=list(s.key),oracle=count,close=bool(control['close_witnesses']),raw_rows=len(graph.rows),arcs=sum(map(len,graph.forward.values())),
                          pair_count=len(details),correct_count=len(correct),null_pairs=sum(all(d['null']) for d in details),
                          correct_null_pairs=sum(all(d['null']) for d in correct),pure_null_pairs=sum(all(d['pure_null']) for d in details),
                          correct_pure_null_pairs=sum(all(d['pure_null']) for d in correct),ticks=ticks,negative_consistent=consistent,details=details))
    if len(cases)!=104 or sum(c['oracle'] for c in cases)!=154 or sum(c['pair_count'] for c in cases)!=9089 or sum(c['correct_count'] for c in cases)!=310:raise ValueError('cohort parity differs')
    all_ticks=[t for c in cases for t in c['ticks']];consistent=[d for c in cases for d in c['negative_consistent']]
    if len(all_ticks)!=45 or sum(t['old'] for t in all_ticks)!=24 or len(consistent)!=170:raise ValueError('diagnosis parity differs')
    summary=dict(scenes=len(cases),raw_rows=sum(c['raw_rows'] for c in cases),arcs=sum(c['arcs'] for c in cases),oracle=sum(c['oracle'] for c in cases),close_oracle=sum(c['oracle'] for c in cases if c['close']),
                 old_ticks=24,graph_ticks=sum(t['supported'] for t in all_ticks),recovered_ticks=sum(t['supported'] and not t['old'] for t in all_ticks),lost_old_ticks=sum(t['old'] and not t['supported'] for t in all_ticks),
                 graph_focus_scenes=sum(any(t['supported'] for t in c['ticks']) for c in cases),
                 negative_consistent_pairs=len(consistent),negative_consistent_null=sum(all(d['null']) for d in consistent),negative_consistent_pure_null=sum(all(d['pure_null']) for d in consistent),
                 negative_consistent_null_scenes=sum(any(all(d['null']) for d in c['negative_consistent']) for c in cases),
                 scopes={scope:{k:sum(c[k] for c in cases if c['key'][1]==scope) for k in ('pair_count','correct_count','null_pairs','correct_null_pairs','pure_null_pairs','correct_pure_null_pairs')} for scope in ('counterflow','positive','retreat','negative')})
    gate=dict(recovered=summary['recovered_ticks']>=11 and summary['graph_ticks']>=35,focus=summary['graph_focus_scenes']>=9,
              null=summary['negative_consistent_null']>=85 and summary['negative_consistent_null_scenes']>=6)
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gate,cases=cases,
                decision='row_continuation_bound_pass' if all(gate.values()) else 'row_continuation_bound_reject')
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(summary=summary,gate=gate,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
