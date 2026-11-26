"""Anonymous short-gap continuation evidence; owner credit is scoring only.

Canonical admission and exact-height regions remain privileged. No local
association rule is tuned here. Measure all geometrically possible pairs,
including the alternatives which the previous owner runs hid.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    ground_region_capacity as region, joint_episode_association as joint,
    native_continuation_graph as graph, relative_ground_motion as relative,
    region_scaled_motion as scaled, side_free_runs as runs, visible_geometry as v,
)
from pipeline.passage.training.source_binding import sha256_file


def candidates(ids,rows,bounds,dt):
    polys={i:region.region(np.asarray(bounds[i])) for i in ids}
    if any(not len(p) for p in polys.values()):raise ValueError('empty admitted region')
    support={i:(p@region.NORMALS.T).max(0) for i,p in polys.items()}
    temporal=graph.temporal_graph([rows[i] for i in sorted(ids)],dt)
    short={e:t for e,t in temporal.items() if t<=125}
    possible={}
    for (i,j),ms in short.items():
        if len(region.region(support[i]+joint.SPEED*ms/1000+1e-9,initial=polys[j])):
            possible[i,j]=ms
    return short,possible


def measure(scene,data,e,cameras,possible):
    shape=tuple(data['shape']);rows=e['rows']
    cal={r:relative.basis(c,shape) for r,c in cameras.items()}
    ids={i for edge in possible for i in edge}
    masks={i:unpack(data['masks'][i],shape) for i in ids}
    depths={i:sum(scaled.depth_interval(np.asarray(e['bounds'][i]),cal[rows[i]['camera_role']]))/2 for i in ids}
    frames={(r['role'],r['source_frame']):r['path'] for r in data['rows']}
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    def framekey(edge):
        i,j=edge;return rows[i]['camera_role'],rows[i]['frame_index'],rows[j]['frame_index']
    last=None;frame_pairs=0;out=[]
    for i,j in sorted(possible,key=framekey):
        key=framekey((i,j));role,t,u=key
        if key!=last:
            aa,bb=[cv2.imread(str(scene.source.folder/frames[role,k]),cv2.IMREAD_GRAYSCALE) for k in (t,u)]
            if aa is None or bb is None or aa.shape!=shape or bb.shape!=shape:
                raise ValueError('source image differs')
            fw=dis.calc(aa,bb,None);bw=dis.calc(bb,aa,None)
            last=key;frame_pairs+=1
        a,b=masks[i],masks[j]
        f=relative.flow_pairs(a,b,fw,bw);g=relative.flow_pairs(b,a,bw,fw)
        fraction=[len(f[0])/int(a.sum()),len(g[0])/int(b.sum())]
        value=relative.bidirectional(a,b,f,g,cal[role],depths[i],depths[j])
        out.append(dict(edge=[i,j],gap_ms=possible[i,j],fraction=fraction,value=value))
    return out,frame_pairs


def reciprocal(records,mode):
    """Mutual earliest-slot preferences; ambiguous ties stay unlinked."""
    outgoing=defaultdict(list);incoming=defaultdict(list)
    for r in records:
        i,j=r['edge'];outgoing[i].append(r);incoming[j].append(r)
    def choose(values):
        # Do not skip a nearer geometrically possible slot just because flow
        # is absent. Null slots remain legal.
        gap=min(r['gap_ms'] for r in values)
        pool=[r for r in values if r['gap_ms']==gap]
        if mode=='geometry':
            return tuple(pool[0]['edge']) if len(pool)==1 else None
        supported=[r for r in pool if r['value'] is not None]
        if not supported:return None
        # Missing competitors must not be silently excluded.
        if len(supported)!=len(pool):return None
        best=max(min(r['fraction']) for r in supported)
        winners=[r for r in supported if abs(min(r['fraction'])-best)<=1e-12]
        return tuple(winners[0]['edge']) if len(winners)==1 else None
    a={choose(x) for x in outgoing.values()}-{None}
    b={choose(x) for x in incoming.values()}-{None}
    return sorted(a&b)


def audit(e,records,short,possible):
    groups,_=runs.merge(e)
    desired=runs.edges(groups)
    if not desired<=set(short):raise ValueError('true run edge not temporal')
    owners=e['credits']
    def kind(edge):
        i,j=edge
        return 'desired' if edge in desired else 'skip' if owners[i][0]==owners[j][0] else 'wrong_owner'
    for r in records:r['audit_kind']=kind(tuple(r['edge']))
    def counts(edges):
        return {k:sum(kind(x)==k for x in edges) for k in ('desired','skip','wrong_owner')}
    measured={tuple(r['edge']) for r in records if r['value'] is not None}
    modes={}
    for mode in ('geometry','flow'):
        selected=reciprocal(records,mode);selected_set=set(selected)
        paths=graph.chains(sorted(map(int,e['exact'])),selected)
        modes[mode]=dict(links=selected,counts=counts(selected),missed=len(desired-selected_set),
            runs=len(paths),mixed_runs=sum(len({owners[i][0] for i in g})>1 for g in paths))
    # Per desired edge: how often a competing owner is present in the same
    # temporal slot, and whether their reciprocal flow coverage wins.
    by_out=defaultdict(list);by_in=defaultdict(list);lookup={}
    for r in records:
        i,j=r['edge'];lookup[i,j]=r
        by_out[i,r['gap_ms']].append(r);by_in[j,r['gap_ms']].append(r)
    competing=outscored=0
    for i,j in desired&set(lookup):
        r=lookup[i,j];gap=r['gap_ms']
        rivals=[x for x in by_out[i,gap]+by_in[j,gap] if x['audit_kind']=='wrong_owner']
        competing+=bool(rivals)
        outscored+=any(min(x['fraction'])>=min(r['fraction']) and x['value'] is not None for x in rivals)
    return dict(desired=len(desired),temporal=counts(short),possible=counts(possible),
                measured=counts(measured),excluded_desired=sorted(desired-set(possible)),
                competing_desired=competing,outscored_desired=outscored,modes=modes)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    def load(k):return json.loads(Path(f[k]).read_bytes())
    prior=load('runs_raw');acq=load('evidence_raw');material=load('material_raw')
    if not prior['gate']:raise ValueError('side-free control differs')
    co=v.NativeMaskCohort(Path(f['cohort']),files[f['cohort']])
    if any(files.get(k)!=h for k,h in co.data_bindings().items()):raise ValueError('cohort differs')
    scenes={s.key:s for s in co.scenes};specs={tuple(c['key']):c['spec_path'] for c in load('cohort')['rows']}
    evidence={tuple(c['key']):c for c in acq['cases']}
    old={tuple(c['key']):c for c in material['scene_receipts']}
    if len(prior['cases'])!=6 or set(evidence)!=set(old) or set(evidence)!={tuple(c['key']) for c in prior['cases']}:
        raise ValueError('scope differs')
    cv2.setNumThreads(1);out=Path(f['result_path']).parent;cases=[]
    for c in prior['cases']:
        key=tuple(c['key']);a=evidence[key];m=old[key]
        if files[a['evidence_path']]!=a['evidence_sha256'] or files[m['path']]!=m['sha256']:
            raise ValueError('evidence differs')
        e=json.loads(Path(a['evidence_path']).read_bytes());s=scenes[key]
        checkpoint=out/('-'.join(key)+'.json')
        if checkpoint.exists():
            x=json.loads(checkpoint.read_bytes())
            if x['freeze_sha256']!=digest or tuple(x['key'])!=key:raise ValueError('checkpoint differs')
        else:
            data=co.observations(s);credits=co.audit(s,data)['credits']
            if e['rows']!=v.observation_index(data,s.source.fps) or e['credits']!=credits or e['observation_binding']!=data['binding']:
                raise ValueError('observation differs')
            cameras=json.loads(Path(specs[key]).read_bytes())['cameras']
            short,possible=candidates(list(map(int,e['exact'])),e['rows'],e['bounds'],e['dt'])
            records,n=measure(s,data,e,cameras,possible)
            # Compare every previously measured true edge, not only selected
            # ones. The acquisition above did not consult the old grouping.
            old_pairs=json.loads(Path(m['path']).read_bytes())['pairs']+c['new_edges']
            lookup={tuple(r['edge']):r['value'] for r in records}
            for p in old_pairs:
                k=tuple(p['edge'])
                if k in lookup and lookup[k]!=p['values']['flow_region_depth']:
                    raise ValueError('prior flow replay differs')
            report=audit(e,records,short,possible)
            x=dict(freeze_sha256=digest,key=key,records=records,report=report,
                   frame_pairs=n,old_pair_replays=sum(tuple(p['edge']) in lookup for p in old_pairs))
            publish(checkpoint,x)
        cases.append(dict(key=key,report=x['report'],frame_pairs=x['frame_pairs'],
            old_pair_replays=x['old_pair_replays'],source=checkpoint.as_posix(),sha256=sha256_file(checkpoint)))
        r=x['report'];print(key,'desired',r['desired'],'possible',r['possible'],'measured',r['measured'],
                            'local', {k:(v['counts'],v['missed']) for k,v in r['modes'].items()},flush=True)
    summary=dict(desired=sum(c['report']['desired'] for c in cases),
        frame_pairs=sum(c['frame_pairs'] for c in cases),old_pair_replays=sum(c['old_pair_replays'] for c in cases))
    for label in ('temporal','possible','measured'):
        summary[label]={k:sum(c['report'][label][k] for c in cases) for k in ('desired','skip','wrong_owner')}
    for label in ('competing_desired','outscored_desired'):
        summary[label]=sum(c['report'][label] for c in cases)
    summary['modes']={mode:dict(counts={k:sum(c['report']['modes'][mode]['counts'][k] for c in cases)
        for k in ('desired','skip','wrong_owner')},**{k:sum(c['report']['modes'][mode][k] for c in cases)
        for k in ('missed','runs','mixed_runs')}) for mode in ('geometry','flow')}
    gate=all(c['report']['modes']['flow']['missed']==0 and
             c['report']['modes']['flow']['counts']['wrong_owner']==0 and
             c['report']['modes']['flow']['counts']['skip']==0 for c in cases)
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],
        cases=cases,summary=summary,gate=gate,decision='local_flow_runs_qualified' if gate
        else 'local_flow_runs_not_qualified'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
