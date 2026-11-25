"""Fixed physical-width ray regions, rather than exact measured center rays."""
import json
from pathlib import Path

import numpy as np
import shapely

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, read_bound, publish
from pipeline.passage.experiment.transfer_feasibility import probe, count_bound
from pipeline.passage.training.source_binding import sha256_file as h

OUT=P/'experiment/transfer_feasibility/output/tube-v1'
FREEZE=P/'benchmark/receipts/transfer-feasibility-tube-v1-freeze-20261125.json'
RESULT=OUT/'result.json'


def grid_nodes(floor):
    x0,y0,x1,y1=floor.bounds
    x=np.arange(np.ceil(x0/probe.STEP),np.floor(x1/probe.STEP)+1)*probe.STEP
    y=np.arange(np.ceil(y0/probe.STEP),np.floor(y1/probe.STEP)+1)*probe.STEP
    points=np.column_stack([v.reshape(-1) for v in np.meshgrid(x,y)])
    shapes=shapely.points(points)
    keep=shapely.covers(floor,shapes)&(shapely.distance(shapes,floor.boundary)>=probe.RADIUS-probe.EPS)
    return points[keep]


def tube_nodes(grid,ray):
    _,ox,oy,dx,dy=ray
    v=grid-[ox,oy]; perpendicular=np.abs(v[:,0]*dy-v[:,1]*dx); forward=v@[dx,dy]
    distance=np.where(forward>=0,perpendicular,np.linalg.norm(v,axis=1))
    return grid[distance<=probe.RADIUS+probe.EPS]


def evaluate(scene,history,events,floor,doorway,grid):
    records=scene['records']; oracle={tuple(e) for e in scene['oracle']}
    # Compute each supported ray's candidate set once, across competing links.
    rays=[[r[:5] for r in run['predicted']] for run in history]
    nodes=[[tube_nodes(grid,r) for r in run] for run in rays]
    edges=[]
    for i,j in scene['candidates']:
        end=records[i][0][2]*.125; start=records[j][0][1]*.125
        pairs=[(r,n) for r,n in zip(rays[i],nodes[i],strict=True) if r[0]>end-probe.WINDOW]+[(r,n) for r,n in zip(rays[j],nodes[j],strict=True) if r[0]<start+probe.WINDOW]
        trace=[r for r,_ in pairs]; candidates=[n for _,n in pairs]
        w=probe.witnesses(trace,floor,doorway,nodes=candidates,ray_tolerance=probe.RADIUS)
        direction='entry' if records[j][0][0]==0 else 'exit'
        edges.append(dict(edge=[i,j],direction=direction,ray_count=len(trace),
                          desired_witness=direction+'_once' in w,
                          no_cross_witness=bool({'inside_zero','outside_zero'}&w.keys()),hypotheses=w))
    return count_bound.evaluate(records,edges,oracle,events)


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes())
    if h(Path(__file__))!=f['bindings']['helper_sha256']: raise ValueError('helper drift')
    for path,digest in f['bindings']['files'].items():
        if h(Path(path))!=digest: raise ValueError(f'input drift: {path}')
    def load(key):
        path=f[key]; return read_bound(Path(path),f['bindings']['files'][path])
    role=load('role_result'); plan=load('plan'); v1=load('bearing_v1'); v2=load('bearing_v2'); old=load('count_result')
    history={tuple(c['binding']['key']):c['history'] for c in v1['cases']+v2['cases']}
    rows={(r['group'],r['arm']):r for r in plan['rows'] if r['split']=='train'}
    roles={(s['group'],s['arm']):s for s in role['scenes']}
    old_cases={tuple(c['binding']['key']):c for c in old['cases']}
    scene,_=probe.reference_classroom(); floor=probe.walkable_floor(scene); doorway=(scene.doorway_min_x,scene.doorway_max_x); grid=grid_nodes(floor)
    OUT.mkdir(parents=True,exist_ok=True)
    cases=[]
    for key in map(tuple,f['cases']):
        row=rows[key]; s=roles[key]; prior=old_cases[key]; out=OUT/('-'.join(key)+'.json'); binding=dict(freeze_sha256=h(FREEZE),key=list(key))
        if out.exists():
            saved=json.loads(out.read_bytes())
            if saved['binding']!=binding: raise ValueError('checkpoint binding differs')
        else:
            # Preserve the exact event clock and original candidate graph.
            result=evaluate(s,history[key],row['events'],floor,doorway,grid)
            saved=dict(binding=binding,exact=prior['exact']['score'],observed=prior['observed']['score'],tube=result)
            publish(out,saved)
        cases.append(saved)
        print(key,saved['exact'],saved['observed'],saved['tube']['score'],flush=True)
    summary={k:{name:sum((c[k]['score'] if k=='tube' else c[k])[name] for c in cases)
                for name in ('tp','fp','fn','correct_links','wrong_links','count_exact')} for k in ('exact','observed','tube')}
    publish(RESULT,dict(summary=summary,cases=cases,grid_points=len(grid),bindings=f['bindings']))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
