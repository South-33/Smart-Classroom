"""Causal local episode capacity on retained pretracker detections.

Episode construction never reads actor labels. Whole-episode actor credit is
an offline capacity diagnostic, not a cross-camera association algorithm.
"""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path

from pipeline.passage.benchmark.track_audit_snapshot import audit_credit, iou
from pipeline.passage.experiment.transfer_feasibility.detector_evidence import DetectorEvidence
from pipeline.passage.experiment.transfer_feasibility.observed_transition_intervals import intervals, compare
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.training.source_binding import sha256_file


def pairs(left, right, minimum):
    """Deterministic greedy overlap, each row consumed at most once."""
    edges = sorted((-iou(a, b), i, j) for i, a in enumerate(left) for j, b in enumerate(right))
    used_l, used_r = set(), set()
    for cost, i, j in edges:
        if -cost < minimum:
            break
        if i not in used_l and j not in used_r:
            used_l.add(i)
            used_r.add(j)
            yield i, j


def local_episodes(tape, frames):
    """Associate only within a slot and only to observations already seen.

    A last-box overlap of .25 tolerates clipping/motion; at most two missing
    ticks; no confidence floor beyond the actual detector seam. Three hits
    in five ticks confirm persistence, with prior evidence retained at the
    confirmation tick. Backing is observed same-tick track overlap >= .5.
    """
    tracked = defaultdict(list)
    for r in tape.observations:
        tracked[r['slot_id'], r['frame_index']].append(r['bbox'])
    episodes = []
    active = defaultdict(list)
    for f in frames:
        slot, tick = f.sample.slot_id, f.sample.frame_index
        active[slot] = [i for i in active[slot] if tick-episodes[i]['rows'][-1]['frame_index'] <= 3]
        ids = active[slot][:]
        rows = f.rows
        boxes = [r['bbox'] for r in rows]
        backed = {j for _, j in pairs(tracked[slot, tick], boxes, .5)}
        links = {j: ids[i] for i,j in pairs([episodes[i]['rows'][-1]['bbox'] for i in ids], boxes, .25)}
        for j, row in enumerate(rows):
            if j not in links:
                links[j] = len(episodes)
                episodes.append(dict(slot=slot, role=f.sample.camera_role, rows=[], resources=[],
                                     backed=[], confirmed_tick=None))
                active[slot].append(links[j])
            e = episodes[links[j]]
            e['rows'].append(row)
            e['resources'].append([slot,tick,j])
            e['backed'].append(j in backed)
            if e['confirmed_tick'] is None and len(e['rows']) >= 3 and tick-e['rows'][-3]['frame_index'] <= 4:
                e['confirmed_tick'] = tick
    return episodes


def diagnose(tape, episodes, audit, truth):
    """Credit a whole episode to at most one actor, including its noisy rows.

    Uncredited rows count against .8 purity. Unassigned episodes are reported
    as distractors, not silently treated as valid tracks or counted as events.
    The union only adds rows not already matched to a confirmed track.
    """
    tracked = defaultdict(lambda: defaultdict(set))
    for row, actor in zip(tape.observations, audit['credits'], strict=True):
        if actor is not None:
            tracked[actor][row['frame_index']].add(row['camera_role'])
    direct = defaultdict(lambda: defaultdict(set))
    added = defaultdict(lambda: defaultdict(set))
    counts = Counter()
    episode_audit = []
    for e in episodes:
        rows = e['rows']
        credit = audit_credit(rows, audit['boxes'])
        owners = Counter(a for a in credit if a is not None)
        actor, n = owners.most_common(1)[0] if owners else (None, 0)
        persistent = e['confirmed_tick'] is not None
        assigned = persistent and n >= .8*len(rows)
        counts['episodes'] += 1
        counts['rows'] += len(rows)
        counts['persistent'] += persistent
        counts['unassigned_persistent'] += persistent and not assigned
        counts['mixed_persistent'] += persistent and len(owners)>1
        counts['persistent_unbacked'] += persistent and not any(e['backed'])
        if assigned:
            for row, backed in zip(rows, e['backed'], strict=True):
                t = row['frame_index']
                direct[actor][t].add(e['role'])
                if not backed:
                    added[actor][t].add(e['role'])
        episode_audit.append(dict(**e, owner=actor if assigned else None, credits=credit))
    actors = []
    for actor in sorted({r['actor_id'] for r in audit['boxes']}):
        target = [r for r in truth if r['actor_id']==actor]
        tr, dr, ad = tracked[actor], direct[actor], added[actor]
        union = {t:tr.get(t,set())|ad.get(t,set()) for t in set(tr)|set(ad)}
        arms = {}
        for name, hist in [('tracked',tr),('detector_episodes',dr),('tracker_plus_weak',union)]:
            pred = intervals(hist)
            arms[name] = dict(intervals=pred,score=compare(target,pred,125))
        actors.append(dict(actor=actor,truth=target,arms=arms))
    return actors, dict(counts), episode_audit


def run(path):
    f = json.loads(path.read_bytes())
    digest = sha256_file(path)
    for p, expected in f['bindings']['files'].items():
        if sha256_file(Path(p)) != expected:
            raise ValueError('bound file differs: '+p)
    if sha256_file(Path(__file__)) != f['bindings']['helper_sha256']:
        raise ValueError('helper differs')
    parent = bound_json(f['parent_receipt'], f['bindings']['files'][f['parent_receipt']])
    old = bound_json(parent['result_path'],parent['result_sha256'])
    cases = {tuple(c['binding']['key']):c for c in old['cases']}
    evidence = DetectorEvidence(parent['freeze_path'],parent['freeze_sha256'],parent['result_sha256'])
    targets = {(tuple(t['key']),t['actor']) for t in old['targets']}
    if len(targets)!=14 or len(evidence.scenes)!=18:
        raise ValueError('scope differs')
    outcomes = []
    counts = Counter()
    recovered = Counter()
    lost = Counter()
    for scene in evidence.scenes:
        tape, frames = evidence.read(scene)
        episodes = local_episodes(tape,frames)
        resources = [tuple(r) for e in episodes for r in e['resources']]
        expected = {(f.sample.slot_id,f.sample.frame_index,j) for f in frames for j in range(len(f.rows))}
        if len(resources)!=len(expected) or set(resources)!=expected:
            raise ValueError('exclusive resource accounting differs')
        actors, stats, detail = diagnose(tape,episodes,evidence.cohort.audit(scene),evidence.cohort.control(scene)['truth'])
        prior = {a['actor']:a for a in cases[scene.key]['actors']}
        for a in actors:
            base = a['arms']['tracked']
            if base != prior[a['actor']]['arms']['tracked']:
                raise ValueError('tracked parity differs')
            orig = {i for i,_ in base['score']['pairs']}
            for arm in ('detector_episodes','tracker_plus_weak'):
                now = {i for i,_ in a['arms'][arm]['score']['pairs']}
                lost[arm] += len(orig-now)
                if (scene.key,a['actor']) in targets:
                    recovered[arm] += len(now-orig)
        counts.update(stats)
        outcomes.append(dict(key=list(scene.key),actors=actors,counts=stats,episodes=detail))
    summary = {}
    for scope in ('all','positive','retreat','counterflow'):
        rows = [a for c in outcomes if scope=='all' or c['key'][1]==scope for a in c['actors']]
        summary[scope] = {arm:{k:sum(a['arms'][arm]['score'][k] for a in rows) for k in ('tp','fp','fn')}
                          for arm in ('tracked','detector_episodes','tracker_plus_weak')}
    base = summary['all']['tracked']
    gates = {}
    for arm in ('detector_episodes','tracker_plus_weak'):
        s = summary['all'][arm]
        gates[arm] = recovered[arm]>=6 and lost[arm]==0 and s['tp']>=base['tp']+6 and s['fp']<=base['fp']+3
    result = dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,counts=dict(counts),
                  recovered=dict(recovered),lost=dict(lost),gates=gates,cases=outcomes,
                  decision='episode_capacity_pass' if any(gates.values()) else 'episode_capacity_insufficient')
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:
        h.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('cases','bindings')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--freeze',type=Path,required=True)
    run(p.parse_args().freeze)
