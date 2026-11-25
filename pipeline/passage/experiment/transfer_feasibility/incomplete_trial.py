"""Consumed-scene diagnostic of incomplete-state alternatives."""
import json
from pathlib import Path

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, read_bound, publish
from pipeline.passage.experiment.transfer_feasibility import probe, tube_bound, count_bound
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor
from pipeline.passage.training.source_binding import sha256_file as h

FREEZE = P/'benchmark/receipts/transfer-incomplete-v1-freeze-20261125.json'
OUT = P/'experiment/transfer_feasibility/output/incomplete-v1'
RESULT = OUT/'result.json'


def evaluate(scene, history, events, floor, doorway, grid):
    records = scene['records']; oracle = {tuple(e) for e in scene['oracle']}
    rays = [[r[:5] for r in run['predicted']] for run in history]
    nodes = [[tube_bound.tube_nodes(grid,r) for r in run] for run in rays]
    results = {}
    for mode in ('window','context'):
        edges = []
        for i,j in scene['candidates']:
            end=records[i][0][2]*.125; start=records[j][0][1]*.125
            a = list(zip(rays[i],nodes[i],strict=True)); b = list(zip(rays[j],nodes[j],strict=True))
            if mode=='window':
                a=[(r,n) for r,n in a if r[0]>end-probe.WINDOW]
                b=[(r,n) for r,n in b if r[0]<start+probe.WINDOW]
            pairs=a+b
            trace=[r for r,_ in pairs]
            w=probe.witnesses(trace,floor,doorway,nodes=[n for _,n in pairs],
                              ray_tolerance=probe.RADIUS,include_incomplete=True)
            direction='entry' if records[j][0][0]==0 else 'exit'
            edges.append(dict(edge=[i,j],direction=direction,ray_count=len(trace),
                desired_witness=direction+'_once' in w,
                no_cross_witness=bool({'outside_or_band','inside_or_band'}&w.keys()),hypotheses=w))
        results[mode]=count_bound.evaluate(records,edges,oracle,events)
    return results


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes())
    if h(Path(__file__))!=f['bindings']['helper_sha256']: raise ValueError('helper drift')
    for path,digest in f['bindings']['files'].items():
        if h(Path(path))!=digest: raise ValueError(f'input drift: {path}')
    def load(key):
        path=f[key]; return read_bound(Path(path),f['bindings']['files'][path])
    role=load('role_result'); plan=load('plan'); v1=load('bearing_v1'); v2=load('bearing_v2'); old=load('tube_result')
    history={tuple(c['binding']['key']):c['history'] for c in v1['cases']+v2['cases']}
    rows={(r['group'],r['arm']):r for r in plan['rows'] if r['split']=='train'}
    roles={(s['group'],s['arm']):s for s in role['scenes']}
    old_cases={tuple(c['binding']['key']):c for c in old['cases']}
    if set(map(tuple,f['cases']))!=set(old_cases) or len(old_cases)!=19: raise ValueError('scope differs')
    scene,_=reference_classroom(); floor=walkable_floor(scene); doorway=(scene.doorway_min_x,scene.doorway_max_x); grid=tube_bound.grid_nodes(floor)
    OUT.mkdir(parents=True,exist_ok=True)
    cases=[]
    for key in map(tuple,f['cases']):
        row=rows[key]; s=roles[key]; prior=old_cases[key]; out=OUT/('-'.join(key)+'.json'); binding=dict(freeze_sha256=h(FREEZE),key=list(key))
        if out.exists():
            saved=json.loads(out.read_bytes())
            if saved['binding']!=binding: raise ValueError('checkpoint differs')
        else:
            result=evaluate(s,history[key],row['events'],floor,doorway,grid)
            for actual,expected in zip(result['window']['edges'],prior['tube']['edges'],strict=True):
                if actual['edge']!=expected['edge'] or {k:v for k,v in actual['hypotheses'].items() if k in probe.STATES}!=expected['hypotheses']:
                    raise ValueError('strict witness parity failed')
            saved=dict(binding=binding,baseline=prior['tube']['score'],exact=prior['exact'],**result)
            publish(out,saved)
        cases.append(saved)
        print(key,{k:saved[k]['score'] for k in ('window','context')},flush=True)
    summary={k:{n:sum((c[k]['score'] if k in ('window','context') else c[k])[n] for c in cases)
                for n in ('tp','fp','fn','correct_links','wrong_links','count_exact')} for k in ('baseline','exact','window','context')}
    publish(RESULT,dict(summary=summary,cases=cases,bindings=f['bindings']))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
