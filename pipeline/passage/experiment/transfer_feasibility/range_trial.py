"""Privileged sparse range-anchor diagnostic; no runtime range estimator."""
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, read_bound, publish
from pipeline.passage.experiment.transfer_feasibility import probe, tube_bound, count_bound
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor
from pipeline.passage.training.source_binding import sha256_file as h

FREEZE=P/'benchmark/receipts/transfer-range-anchor-v1-freeze-20261125.json'
OUT=P/'experiment/transfer_feasibility/output/range-anchor-v1'
RESULT=OUT/'result.json'


def range_nodes(nodes,ray,distance):
    radial=np.linalg.norm(nodes-np.asarray(ray[1:3]),axis=1)
    return nodes[abs(radial-distance)<=probe.RADIUS+probe.EPS]


def root_range(record,ray,spec):
    role,_,_=record[0]; actor=record[1]
    origin=spec['cameras'][probe.ROLES[role]]['origin'][:2]
    sample=next(a for a in spec['actors'] if a['actor_id']==actor)['trajectory']['samples'][round(ray[0]/.125)]
    if not np.array_equal(origin,ray[1:3]) or sample['timestamp_ms']!=ray[0]*1000 or not sample['actor_present']:
        raise ValueError('anchor source differs')
    return float(np.linalg.norm(np.asarray(sample['position_m'][:2])-origin))


def evaluate(scene,history,events,spec,floor,doorway,grid):
    records=scene['records']; oracle={tuple(e) for e in scene['oracle']}
    rays=[[r[:5] for r in run['predicted']] for run in history]
    nodes=[[tube_bound.tube_nodes(grid,r) for r in run] for run in rays]
    first=[root_range(record,r[0],spec) for record,r in zip(records,rays,strict=True)]
    last=[root_range(record,r[-1],spec) for record,r in zip(records,rays,strict=True)]
    edges=[]
    for i,j in scene['candidates']:
        trace=rays[i]+rays[j]; candidates=nodes[i]+nodes[j]
        candidates[0]=range_nodes(candidates[0],trace[0],first[i])
        candidates[-1]=range_nodes(candidates[-1],trace[-1],last[j])
        w=probe.witnesses(trace,floor,doorway,nodes=candidates,ray_tolerance=probe.RADIUS,include_incomplete=True)
        for path in w.values():
            for k,d in ((0,first[i]),(-1,last[j])):
                if abs(np.linalg.norm(np.asarray(path['points'][k])-trace[k][1:3])-d)>probe.RADIUS+probe.EPS:
                    raise ValueError('witness exceeds anchor range')
        direction='entry' if records[j][0][0]==0 else 'exit'
        edges.append(dict(edge=[i,j],direction=direction,ray_count=len(trace),
                          anchor_ranges_m=[first[i],last[j]],anchor_node_counts=[len(candidates[0]),len(candidates[-1])],
                          desired_witness=direction+'_once' in w,
                          no_cross_witness=bool({'outside_or_band','inside_or_band'}&w.keys()),hypotheses=w))
    return count_bound.evaluate(records,edges,oracle,events)


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes())
    if h(Path(__file__))!=f['bindings']['helper_sha256']: raise ValueError('helper drift')
    for path,digest in f['bindings']['files'].items():
        if h(Path(path))!=digest: raise ValueError(f'input drift: {path}')
    def load(key):
        path=f[key]; return read_bound(Path(path),f['bindings']['files'][path])
    role=load('role_result'); plan=load('plan'); v1=load('bearing_v1'); v2=load('bearing_v2'); old=load('incomplete_result')
    history={tuple(c['binding']['key']):c['history'] for c in v1['cases']+v2['cases']}
    rows={(r['group'],r['arm']):r for r in plan['rows'] if r['split']=='train'}
    roles={(s['group'],s['arm']):s for s in role['scenes']}
    old_cases={tuple(c['binding']['key']):c for c in old['cases']}
    if set(map(tuple,f['cases']))!=set(old_cases) or len(old_cases)!=19: raise ValueError('scope differs')
    scene,_=reference_classroom(); floor=walkable_floor(scene); doorway=(scene.doorway_min_x,scene.doorway_max_x); grid=tube_bound.grid_nodes(floor)
    OUT.mkdir(parents=True,exist_ok=True)
    cases=[]
    for key in map(tuple,f['cases']):
        row=rows[key]; s=roles[key]; out=OUT/('-'.join(key)+'.json'); binding=dict(freeze_sha256=h(FREEZE),key=list(key))
        if out.exists():
            saved=json.loads(out.read_bytes())
            if saved['binding']!=binding: raise ValueError('checkpoint differs')
        else:
            spec=read_bound(Path(row['spec_path']),row['spec_sha256'])
            result=evaluate(s,history[key],row['events'],spec,floor,doorway,grid)
            saved=dict(binding=binding,baseline=old_cases[key]['baseline'],range_anchor=result)
            # Persist exact-ray control on first confuser, separate from candidate scoring.
            if key==('train-00','positive'):
                exact=probe.exact_rays(s['records'],history[key],spec)
                saved['exact_ray_incomplete']=[dict(edge=[i,j],hypotheses=probe.witnesses(exact[i]+exact[j],floor,doorway,include_incomplete=True)) for i,j in s['candidates']]
            publish(out,saved)
        cases.append(saved)
        print(key,saved['range_anchor']['score'],flush=True)
        if sum(c['range_anchor']['score']['fn'] for c in cases)>1 or any(c['range_anchor']['score']['fp'] for c in cases):
            break
    summary={name:sum(c['range_anchor']['score'][name] for c in cases) for name in ('tp','fp','fn','correct_links','wrong_links','count_exact')}
    publish(RESULT,dict(summary=summary,cases=cases,completed=len(cases),planned=len(f['cases']),
                        decision='gate_passed' if len(cases)==len(f['cases']) and summary['tp']>=31 and summary['fp']==0 and summary['fn']<=1 else 'gate_failed',bindings=f['bindings']))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
