"""Capacity of observable local paths and exclusive cross-role intervals.

The paths and interval candidates are anonymous. Only the exact allocation
audit reads synthetic actor credit. An oracle pass is not a fitted decoder.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import argparse
import json
from pathlib import Path
import statistics

from pipeline.passage.benchmark.track_audit_snapshot import audit_credit
from pipeline.passage.experiment.transfer_feasibility.detector_evidence import DetectorEvidence
from pipeline.passage.experiment.transfer_feasibility.observed_transition_intervals import intervals
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.experiment.transfer_feasibility.weak_episodes import local_episodes, pairs, diagnose
from pipeline.passage.training.runtime_tape import CameraSample
from pipeline.passage.training.source_binding import sha256_file


@dataclass(frozen=True)
class LocalPath:
    role: str
    kind: str
    rows: tuple
    resources: tuple[int, ...]


@dataclass(frozen=True)
class ResourceFrame:
    """All observed rows at a camera tick, in the interval resource namespace.

    A raw row and its matched track row share a resource ID but retain their
    own geometry. Unconfirmed raw rows and empty processed ticks are retained.
    """
    sample: CameraSample
    raw: tuple[tuple[int, dict], ...]
    tracked: tuple[tuple[int, dict], ...]


def paths_with_frames(tape, frames, episodes):
    """Keep tracks and persistent raw paths as competing hypotheses.

    Same-tick one-to-one backed detector rows alias the track resource.
    A raw episode backed exclusively by one track may extend its history;
    never join two confirmed tracks. Conflicting weak rows at a missing
    track tick are not added to that track. Raw alternatives remain present.
    """
    by_track, by_tick = defaultdict(list), defaultdict(list)
    for i, r in enumerate(tape.observations):
        by_track[r['slot_id'],r['local_track_id']].append(i)
        by_tick[r['slot_id'],r['frame_index']].append(i)
    alias, raw_track = {}, {}
    resource_frames = []
    next_id = len(tape.observations)
    for f in frames:
        slot, tick = f.sample.slot_id, f.sample.frame_index
        tracked = by_tick[slot,tick]
        backing = {j:tracked[i] for i,j in pairs([tape.observations[k]['bbox'] for k in tracked],
                                               [r['bbox'] for r in f.rows], .5)}
        for j in range(len(f.rows)):
            key = slot,tick,j
            if j in backing:
                idx = backing[j]
                alias[key] = idx
                r = tape.observations[idx]
                raw_track[key] = r['slot_id'],r['local_track_id']
            else:
                alias[key] = next_id
                next_id += 1
        resource_frames.append(ResourceFrame(f.sample,
            tuple((alias[slot,tick,j],row) for j,row in enumerate(f.rows)),
            tuple((i,tape.observations[i]) for i in tracked)))
    result = []
    seen = set()

    def append(role, kind, obs):
        ordered = sorted(obs, key=lambda x:x[0]['frame_index'])
        rows, resources = zip(*ordered)
        if len({r['frame_index'] for r in rows})!=len(rows) or len(set(resources))!=len(resources):
            raise ValueError('ambiguous local path clock')
        if any(r['camera_role']!=role for r in rows):
            raise ValueError('local path changes camera role')
        if resources not in seen:
            seen.add(resources)
            result.append(LocalPath(role,kind,rows,resources))

    for ids in by_track.values():
        append(tape.observations[ids[0]]['camera_role'],'track',[(tape.observations[i],i) for i in ids])
    original = tuple(result)
    extra = defaultdict(lambda:defaultdict(list))
    for e in episodes:
        if e['confirmed_tick'] is None:
            continue
        keys = [tuple(r) for r in e['resources']]
        if [k in raw_track for k in keys]!=e['backed']:
            raise ValueError('raw backing parity differs')
        obs = [(r,alias[k]) for r,k in zip(e['rows'],keys,strict=True)]
        append(e['role'],'detector',obs)
        linked = {raw_track[k] for k in keys if k in raw_track}
        if len(linked)==1:
            track, = linked
            for k,(row,rid) in zip(keys,obs,strict=True):
                if k not in raw_track:
                    extra[track][row['frame_index']].append((row,rid))
    for track,ticks in extra.items():
        obs = [(tape.observations[i],i) for i in by_track[track]]
        occupied = {r['frame_index'] for r,_ in obs}
        obs.extend(rows[0] for tick,rows in ticks.items() if tick not in occupied and len(rows)==1)
        append(obs[0][0]['camera_role'],'extended_track',obs)
    return original,tuple(result),tuple(resource_frames)


def paths(tape, frames, episodes):
    original,combined,_=paths_with_frames(tape,frames,episodes)
    return original,combined


@dataclass(frozen=True)
class Candidate:
    source: int
    destination: int
    direction: str
    lo_ms: float
    hi_ms: float
    anchors: tuple[int,int]
    capacity: frozenset


def candidates(local):
    """Each observed exclusive role change supplies an interval, not a peak.

    The 4s width ceiling rounds up the earlier 3.875s observed oracle max.
    Conflicts are same-use shared path resources and any shared anchor row.
    Distinct arrival/departure anchors may support a genuine return.
    """
    times = [{r['frame_index']:rid for r,rid in zip(p.rows,p.resources,strict=True)} for p in local]
    result = []
    inside = [i for i,p in enumerate(local) if p.role=='inside']
    outside = [i for i,p in enumerate(local) if p.role=='outside']
    for i in inside:
        for j in outside:
            hist = defaultdict(set)
            for k in (i,j):
                for t in times[k]:
                    hist[t].add(local[k].role)
            for p in intervals(hist):
                lo,hi = p['lo_ms'],p['hi_ms']
                if hi-lo>4000:
                    continue
                src,dst = (j,i) if p['direction']=='entry' else (i,j)
                anchors = (times[src][int(lo/125)],times[dst][int(hi/125)])
                capacity = frozenset([('loss',r) for r in local[src].resources]+
                                     [('birth',r) for r in local[dst].resources]+
                                     [('anchor',r) for r in anchors])
                result.append(Candidate(src,dst,p['direction'],lo,hi,anchors,capacity))
    return result


def allocate(edges, proposals):
    """Exact maximum distinct truth/interval assignment under resource conflicts."""
    order = sorted(edges,key=lambda i:(len(edges[i]),i))
    best = {}

    def visit(k, used, selected):
        nonlocal best
        if len(selected)>len(best):
            best = selected.copy()
        if k==len(order) or len(selected)+len(order)-k<=len(best):
            return
        i = order[k]
        for j in edges[i]:
            cap = proposals[j].capacity
            if used.isdisjoint(cap):
                selected[i]=j
                visit(k+1,used|cap,selected)
                del selected[i]
        visit(k+1,used,selected)

    visit(0,frozenset(),{})
    return best


def oracle(local, proposals, boxes, truth):
    owners = []
    for p in local:
        credited = Counter(a for a in audit_credit(p.rows,boxes) if a is not None)
        actor,n = credited.most_common(1)[0] if credited else (None,0)
        owners.append(actor if n>=.8*len(p.rows) else None)
    edges, causes = {}, {}
    for i,e in enumerate(truth):
        owned_roles={p.role for p,a in zip(local,owners,strict=True) if a==e['actor_id']}
        directional=[j for j,p in enumerate(proposals) if p.direction==e['direction']
                     and owners[p.source]==owners[p.destination]==e['actor_id']]
        edges[i]=sorted((j for j in directional
                         if proposals[j].lo_ms-125<=e['timestamp_ms']<=proposals[j].hi_ms+125),
                        key=lambda j:(proposals[j].hi_ms-proposals[j].lo_ms,
                                      abs((proposals[j].lo_ms+proposals[j].hi_ms)/2-e['timestamp_ms']),j))
        if len(owned_roles)!=2:
            causes[i]='missing_credited_local_path'
        elif not directional:
            causes[i]='no_bounded_directional_interval'
        elif not edges[i]:
            causes[i]='interval_misses_truth_time'
        else:
            causes[i]='resource_conflict'
    selected = allocate(edges,proposals)
    widths = [proposals[j].hi_ms-proposals[j].lo_ms for j in selected.values()]
    return dict(paths=len(local),path_kinds=dict(Counter(p.kind for p in local)),
                unassigned_paths=sum(a is None for a in owners),proposals=len(proposals),
                unconstrained_truths=sum(bool(v) for v in edges.values()),matched=len(selected),
                matched_truth=sorted(selected),eligible_counts=[len(edges[i]) for i in range(len(truth))],
                misses=[dict(truth=i,cause=causes[i]) for i in range(len(truth)) if i not in selected],
                matched_widths_ms=widths,midpoint500=sum(abs((proposals[j].lo_ms+proposals[j].hi_ms)/2-
                    truth[i]['timestamp_ms'])<=500 for i,j in selected.items()),
                assignments=[dict(truth=i,source=proposals[j].source,destination=proposals[j].destination,
                                  direction=proposals[j].direction,lo_ms=proposals[j].lo_ms,hi_ms=proposals[j].hi_ms,
                                  anchors=proposals[j].anchors) for i,j in sorted(selected.items())])


def run(path):
    f=json.loads(path.read_bytes()); digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:
            raise ValueError('bound input differs: '+p)
    readers=[DetectorEvidence(r['freeze_path'],r['freeze_sha256'],r['result_sha256']) for r in f['acquisitions']]
    cohort=readers[0].cohort
    by_key={}
    for reader in readers:
        if reader.cohort.scenes!=cohort.scenes:
            raise ValueError('cohort manifest differs')
        for s in reader.scenes:
            if s.key in by_key:
                raise ValueError('duplicate acquired scene')
            by_key[s.key]=reader
    if set(by_key)!={s.key for s in cohort.scenes} or len(by_key)!=104:
        raise ValueError('full cohort acquisition differs')
    prior=bound_json(f['prior_interval_result'],f['bindings']['files'][f['prior_interval_result']])
    old={tuple(c['key']):c for c in prior['cases']}
    weak=bound_json(f['prior_weak_result'],f['bindings']['files'][f['prior_weak_result']])
    old_weak={tuple(c['key']):c for c in weak['cases']}
    outcomes=[]
    for s in cohort.scenes:
        tape,frames=by_key[s.key].read(s)
        audit=cohort.audit(s); control=cohort.control(s); truth=control['truth']
        episodes=local_episodes(tape,frames)
        raw_ids=[tuple(r) for e in episodes for r in e['resources']]
        expected={(fr.sample.slot_id,fr.sample.frame_index,j) for fr in frames for j in range(len(fr.rows))}
        if len(raw_ids)!=len(expected) or set(raw_ids)!=expected:
            raise ValueError('raw resource accounting differs')
        actors,counts,_=diagnose(tape,episodes,audit,truth)
        prior_actors={a['actor']:a for a in old[s.key]['actors']}
        for a in actors:
            if a['arms']['tracked']['score']!=prior_actors[a['actor']]['arms']['credited_role']['one_tick']:
                raise ValueError('original interval parity differs')
        if s.key in old_weak and actors!=old_weak[s.key]['actors']:
            raise ValueError('previous weak episode parity differs')
        tracked,combined=paths(tape,frames,episodes)
        arms={}
        for name,p in [('tracked',tracked),('combined',combined)]:
            arms[name]=oracle(p,candidates(p),audit['boxes'],truth)
        # Both arms use the same original track paths and capacity resources.
        if arms['combined']['matched']<arms['tracked']['matched']:
            raise ValueError('adding paths decreased exact capacity')
        histories={arm:{k:sum(a['arms'][arm]['score'][k] for a in actors) for k in ('tp','fp','fn')}
                   for arm in ('tracked','tracker_plus_weak')}
        outcomes.append(dict(key=list(s.key),fold=s.fold,close=bool(control['close_witnesses']),truth=truth,
                             p065=control['scores']['canonical'],episode_counts=counts,histories=histories,arms=arms))
    summary={}
    for scope in ('all','close','positive','retreat','counterflow','negative'):
        cases=[c for c in outcomes if scope=='all' or (scope=='close' and c['close']) or c['key'][1]==scope]
        stats=dict(scenes=len(cases),truths=sum(len(c['truth']) for c in cases),
                   p065={k:sum(c['p065'][k] for c in cases) for k in ('tp','fp','fn')},
                   histories={arm:{k:sum(c['histories'][arm][k] for c in cases) for k in ('tp','fp','fn')}
                              for arm in ('tracked','tracker_plus_weak')})
        for arm in ('tracked','combined'):
            rows=[c['arms'][arm] for c in cases]
            widths=[w for r in rows for w in r['matched_widths_ms']]
            stats[arm]={k:sum(r[k] for r in rows) for k in ('paths','unassigned_paths','proposals','unconstrained_truths','matched','midpoint500')}
            stats[arm]['median_width_ms']=statistics.median(widths) if widths else None
            stats[arm]['misses']=dict(Counter(m['cause'] for r in rows for m in r['misses']))
        summary[scope]=stats
    s=summary['all']
    if s['truths']!=160 or s['p065']!={'tp':78,'fp':11,'fn':82} or s['histories']['tracked']!={'tp':143,'fp':0,'fn':17} or summary['close']['truths']!=40:
        raise ValueError('original control extent differs')
    passed=s['combined']['matched']>=149 and summary['close']['combined']['matched']>=36
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,cases=outcomes,
                decision='exclusive_interval_path_capacity_pass' if passed else 'exclusive_interval_path_capacity_insufficient')
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:
        h.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(summary=summary,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--freeze',type=Path,required=True)
    run(p.parse_args().freeze)
