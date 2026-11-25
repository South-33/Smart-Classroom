"""Disjoint consumed-training check of the unchanged sparse range rule."""
import json
from pathlib import Path

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, read_bound, publish
from pipeline.passage.experiment.transfer_feasibility import tube_bound, range_trial
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor
from pipeline.passage.training.source_binding import sha256_file as h

FREEZE=P/'benchmark/receipts/transfer-range-remainder-v1-freeze-20261125.json'
OUT=P/'experiment/transfer_feasibility/output/range-remainder-v1'
RESULT=OUT/'result.json'


def totals(cases):
    return {k:sum(c['range_anchor']['score'][k] for c in cases)
            for k in ('tp','fp','fn','correct_links','wrong_links','count_exact')}


def gate_possible(summary):
    return summary['fp']==0 and summary['fn']<=2


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes())
    if h(Path(__file__))!=f['bindings']['helper_sha256']: raise ValueError('helper drift')
    for path,digest in f['bindings']['files'].items():
        if h(Path(path))!=digest: raise ValueError(f'input drift: {path}')
    def load(key):
        path=f[key]; return read_bound(Path(path),f['bindings']['files'][path])
    role=load('role_result'); plan=load('plan'); v1=load('bearing_v1'); v2=load('bearing_v2'); prior=load('prior_result'); control=load('count_result')
    history={tuple(c['binding']['key']):c['history'] for c in v1['cases']+v2['cases']}
    rows={(r['group'],r['arm']):r for r in plan['rows'] if r['split']=='train'}
    roles={(s['group'],s['arm']):s for s in role['scenes']}
    controls={tuple(c['binding']['key']):c for c in control['cases']}
    excluded={tuple(c['binding']['key']) for c in prior['cases']}; keys=list(map(tuple,f['cases']))
    if len(keys)!=85 or len(set(keys))!=85 or set(keys)&excluded or set(keys)|excluded!=set(rows) or set(roles)!=set(rows) or set(controls)!=set(rows):
        raise ValueError('scope differs')
    scene,_=reference_classroom(); floor=walkable_floor(scene); doorway=(scene.doorway_min_x,scene.doorway_max_x); grid=tube_bound.grid_nodes(floor)
    OUT.mkdir(parents=True,exist_ok=True); cases=[]
    for key in keys:
        row=rows[key]; s=roles[key]; out=OUT/('-'.join(key)+'.json'); binding=dict(freeze_sha256=h(FREEZE),key=list(key))
        if out.exists():
            saved=json.loads(out.read_bytes())
            if saved['binding']!=binding: raise ValueError('checkpoint differs')
        else:
            spec=read_bound(Path(row['spec_path']),row['spec_sha256'])
            result=range_trial.evaluate(s,history[key],row['events'],spec,floor,doorway,grid)
            saved=dict(binding=binding,range_anchor=result,exact=controls[key]['exact']['score'],baseline=controls[key]['baseline'])
            publish(out,saved)
        cases.append(saved); summary=totals(cases)
        print(len(cases),key,saved['range_anchor']['score'],flush=True)
        if not gate_possible(summary): break
    summary=totals(cases); combined={k:summary[k]+prior['summary'][k] for k in summary}
    passed=len(cases)==85 and combined['tp']>=157 and combined['fp']==0 and combined['fn']<=3
    publish(RESULT,dict(summary=summary,combined=combined,cases=cases,completed=len(cases),planned=len(keys),decision='gate_passed' if passed else 'gate_failed',bindings=f['bindings']))
    print(json.dumps(dict(summary=summary,combined=combined,completed=len(cases)),indent=2),flush=True)


if __name__=='__main__': main()
