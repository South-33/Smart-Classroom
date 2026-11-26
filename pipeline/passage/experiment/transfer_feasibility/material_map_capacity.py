"""Compare projection and visibility-qualified material evidence at event level.

Maps are privileged synthetic measurements. Candidate scoring uses only
pixel indices, dispositions and masks, never actor names or row credit.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess

import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import visible_geometry as v
from pipeline.passage.experiment.transfer_feasibility.native_continuation_graph import chains
from pipeline.passage.experiment.transfer_feasibility.short_mask_graph import packed_costs, short_edges
from pipeline.passage.experiment.transfer_feasibility.spatial_continuation import assign
from pipeline.passage.experiment.transfer_feasibility.visible_geometry_matching import capacity
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file


DISPOSITIONS=('miss','common','other_owner_projection','background_projection','self_hidden','out_of_frame','absent')
VARIANTS=('original','visible_exact')
METHODS=('geometry','projection','material')


def read_maps(path,n,pixels):
    with np.load(path,allow_pickle=False) as f:
        keys,offsets,maps=(f[k] for k in ('keys','offsets','maps'))
    expected={(i,j) for i in range(n) for j in range(max(0,i-2),min(n,i+3)) if i!=j}
    if (keys.shape!=(len(expected),2) or {tuple(k) for k in keys.tolist()}!=expected or
            offsets.shape!=(len(keys)+1,) or offsets[0]!=0 or offsets[-1]!=len(maps) or
            np.any(np.diff(offsets)<0) or maps.dtype!=np.int32 or maps.shape!=(len(maps),3)):
        raise ValueError('map extent differs')
    result={}
    for key,a,b in zip(keys.tolist(),offsets[:-1],offsets[1:],strict=True):
        m=maps[a:b]
        if (np.any(m[:,0]<0) or np.any(m[:,0]>=pixels) or np.any(np.diff(m[:,0])<=0) or
                np.any(m[:,2]<0) or np.any(m[:,2]>=len(DISPOSITIONS)) or
                np.any(m[:,1]<-1) or np.any(m[:,1]>=pixels) or
                np.any((m[:,1]>=0)!=np.isin(m[:,2],[1,2,3,4]))):
            raise ValueError('invalid directed map')
        result[tuple(key)]=m
    return result


def masks_by_row(data,rows):
    masks=[unpack(m,tuple(data['shape'])).ravel() for m in data['masks']]
    by=defaultdict(list)
    for r in rows:
        by[r['camera_role'],r['frame_index']].append(r['index'])
    return masks,by


def supports(a,b,forward,backward):
    """Counts retain the original mask area denominator, including nulls."""
    result={}
    for mode in ('projection','material'):
        counts=[]
        for src,dst,m in ((a,b,forward),(b,a,backward)):
            good=m[:,1]>=0 if mode=='projection' else m[:,2]==1
            mm=m[good]
            hits=int(np.count_nonzero(src[mm[:,0]]&dst[mm[:,1]]))
            counts.append((hits,int(src.sum())))
        result[mode]=counts
    return result


def qualified(counts):
    return all(h>=10 and h>=.2*n for h,n in counts)


def graph_costs(data,rows,maps,dt):
    masks,by=masks_by_row(data,rows)
    geometry=packed_costs(data,rows,dt,125)
    graphs={m:{} for m in METHODS}
    graphs['geometry']={e:c for e,(g,c) in geometry.items() if c<.85}
    evidence={}
    for (i,j),gap in short_edges(rows,dt,125).items():
        a,b=rows[i],rows[j];r=a['camera_role'];t,u=a['frame_index'],b['frame_index']
        # Explicitly retain all candidate rows including unknown or competing owners.
        if i not in by[r,t] or j not in by[r,u]:raise ValueError('row index differs')
        e=supports(masks[i],masks[j],maps[r][t,u],maps[r][u,t]);evidence[i,j]=e
        for mode,counts in e.items():
            if qualified(counts):
                graphs[mode][i,j]=1-min(h/n for h,n in counts)
        if gap not in (dt,2*dt):raise ValueError('unexpected native gap')
    return graphs,evidence


def score(data,credit,truth,gap,maps,dt):
    rows=v.observation_index(data,1000/dt)
    graphs,evidence=graph_costs(data,rows,maps,dt)
    exact=v.owner_groups(rows,credit,data)
    temporal=short_edges(rows,dt,125)
    results={}
    for mode,costs in graphs.items():
        links=assign(rows,costs)
        groups=chains(range(len(rows)),links)
        # Same owner chain is a diagnostic control, not selected paths.
        desired=[(i,j) for g in exact for i,j in zip(g,g[1:])]
        privileged=chains([i for g in exact for i in g],[e for e in desired if e in costs])
        cap,w=capacity(groups,rows,credit,truth,dt)
        oracle,ow=capacity(privileged,rows,credit,truth,dt)
        table={e:(g,0. if e in costs else 1000.) for e,g in temporal.items()}
        routes=v.gap_routes(rows,credit,table,gap,dt)['125'] if gap else None
        selected_routes=v.gap_routes(rows,credit,{e:(temporal[e],0.) for e in links},gap,dt)['125'] if gap else None
        labels=Counter()
        for i,j in links:
            a,b=v.owner(credit[i]),v.owner(credit[j])
            labels['unknown' if a is None or b is None else 'same' if a==b else 'different']+=1
        results[mode]=dict(selected=cap,oracle=oracle,selected_witness=w,oracle_witness=ow,
                           links=v.link_census(rows,table,credit,exact)['125'],
                           selected_links=dict(labels),routes=routes,selected_routes=selected_routes,
                           selected_edges=links)
    # A reproducible finite census of accepted/rejected alternatives, no truth inputs.
    return results,dict(edges=len(evidence),accepted={m:len(g) for m,g in graphs.items()})


def source_audit(meta,maps,data,credit,previous=None):
    """Validate every source mask pixel and prior directed gap counts."""
    rows=v.observation_index(data,16)
    masks,by=masks_by_row(data,rows)
    pixels=hits=0;min_instance=1.;max_error=0.;disposition=Counter()
    for role,frames in meta['frames'].items():
        for frame in frames:
            t=frame['tick'];exact={credit[i][0]:masks[i] for i in by[role,t]}
            counts=frame['actors'];union=np.zeros(int(np.prod(data['shape'])),bool)
            for a,c in counts.items():
                mask=exact.get(a,np.zeros_like(union))
                if np.any(union&mask) or c['pixels']!=int(mask.sum()):
                    raise ValueError('source mask coverage differs')
                union|=mask
                pixels+=c['pixels'];hits+=c['ray_hits']
                if c['pixels']>=16:min_instance=min(min_instance,c['ray_hits']/c['pixels'])
                max_error=max(max_error,c['max_reprojection_error_px'])
            for u in range(max(0,t-2),min(len(frames),t+3)):
                if t==u:continue
                m=maps[role][t,u]
                if not np.array_equal(m[:,0],np.flatnonzero(union)):
                    raise ValueError('map source pixels differ')
                target={credit[i][0]:masks[i] for i in by[role,u]}
                for a,c in counts.items():
                    if not c['pixels']:continue
                    mm=m[exact[a][m[:,0]]]
                    n=np.bincount(mm[:,2],minlength=len(DISPOSITIONS))
                    if n[0]!=c['pixels']-c['ray_hits']:raise ValueError('ray miss count differs')
                    for status in (1,2,3,4):
                        p=mm[mm[:,2]==status,1]
                        owned=target.get(a,np.zeros_like(union))[p]
                        any_owned=np.zeros(len(p),bool)
                        for z in target.values():any_owned|=z[p]
                        if ((status in (1,4) and not owned.all()) or
                            (status==2 and (owned.any() or not any_owned.all())) or
                            (status==3 and any_owned.any())):
                            raise ValueError('target disposition differs')
                    disposition.update(dict(zip(DISPOSITIONS,map(int,n),strict=True)))
        if previous and previous['role']==role:
            for p in previous['pairs']:
                for a,e in p['actors'].items():
                    for direction,t,u in [('forward',p['first'],p['last']),('backward',p['last'],p['first'])]:
                        m=maps[role][t,u];mask=next((masks[i] for i in by[role,t] if credit[i][0]==a),None)
                        n=np.zeros(len(DISPOSITIONS),np.int64) if mask is None else np.bincount(m[mask[m[:,0]],2],minlength=len(DISPOSITIONS))
                        counts=e[direction]
                        if sum(n)!=counts['source_pixels'] or sum(n[1:])!=counts['ray_hits'] or any(
                                n[k]!=counts[name] for k,name in enumerate(DISPOSITIONS) if k):
                            raise ValueError('prior gap map parity differs')
    gates=dict(ray_coverage=pixels>0 and hits>=.9*pixels,per_instance=min_instance>=.8,
               reprojection=max_error<=.01,pose_topology=meta['pose_replay'] and bool(meta['topology']))
    return dict(pixels=pixels,hits=hits,min_instance_coverage=min_instance,max_error=max_error,
                dispositions=dict(disposition),gates=gates,prior_gap_parity=previous is not None)


def summarize(cases):
    result={}
    for variant in VARIANTS:
        result[variant]={}
        for mode in METHODS:
            r={}
            for scope in ('all','negative','positive','counterflow'):
                a=[c['arms'][variant][mode] for c in cases if scope=='all' or c['key'][1]==scope]
                r[scope]={kind:{k:sum(x[kind][k] for x in a) for k in ('matched','maximum_all','extra_all','paths','mixed_paths')}
                          for kind in ('selected','oracle')}
                for k in ('links','selected_links'):
                    n=Counter()
                    for x in a:n.update(x[k])
                    r[scope][k]=dict(n)
            r['gaps']=[dict(key=c['key'],routes=c['arms'][variant][mode]['routes'],
                            selected_routes=c['arms'][variant][mode]['selected_routes']) for c in cases if c['arms'][variant][mode]['routes']]
            result[variant][mode]=r
    return result


def gate(summary,cases,prior):
    r=summary['visible_exact']['material'];base=prior['summary']['original']
    b=summary['visible_exact']['geometry']
    return dict(source=all(all(c['source']['gates'].values()) for c in cases),
                both_selected_gap_routes=len(r['gaps'])==2 and all(g['selected_routes']['pure_route'] for g in r['gaps']),
                preserve_truths=all(set(p['arms']['original']['short']['matched_truth'])<=
                      set(c['arms']['visible_exact']['material']['selected']['matched_truth'])
                      for p,c in zip(prior['cases'],cases,strict=True)),
                negative_capacity=r['negative']['selected']['maximum_all']<=base['negative']['geometric_short']['maximum_all']-2,
                overall_excess=r['all']['selected']['extra_all']<=base['all']['geometric_short']['extra_all']-2,
                no_close_regression=all(r[s]['selected']['extra_all']<=base[s]['geometric_short']['extra_all'] for s in ('positive','counterflow')),
                competition=r['all']['links'].get('different',0)<b['all']['links'].get('different',0))


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    cohort=v.NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=val for k,val in cohort.data_bindings().items()):raise ValueError('cohort differs')
    def load(k):return json.loads(Path(f[k]).read_bytes())
    prior=load('geometry_raw');pre=load('preflight_raw')
    gap={tuple(c['key']):c for c in load('gap_raw')['cases']}
    pre_workers={tuple(c['key']):json.loads(Path(c['worker_result']).read_bytes()) for c in pre['cases']}
    specs={tuple(c['key']):c['spec_path'] for c in load('cohort')['rows']}
    scenes=[s for s in cohort.scenes if s.key[0].startswith('continuation-')]
    if [list(s.key) for s in scenes]!=[c['key'] for c in prior['cases']] or len(scenes)!=12 or len(gap)!=2:
        raise ValueError('scope differs')
    blender=discover_blender()
    if str(blender.resolve())!=f['blender_path']:raise ValueError('Blender path differs')
    output=Path(f['result_path']).parent;cases=[]
    for s in scenes:
        folder=output/'scenes'/s.key[0]/s.key[1];checkpoint=folder/'checkpoint.json';worker=folder/'surface'
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_bytes())
            if saved['freeze_sha256']!=digest or saved['source_sha256']!=s.source.source_sha256:
                raise ValueError('checkpoint differs')
            c=saved['case']
            for p,h in c['worker_files'].items():
                if sha256_file(Path(p))!=h:raise ValueError('worker bytes differ')
        else:
            data=cohort.observations(s);credit=cohort.audit(s,data);variants,_=v.variants(s,data,credit)
            folder.mkdir(parents=True,exist_ok=True)
            if worker.exists():raise FileExistsError('incomplete worker output: '+str(worker))
            with (folder/'blender.log').open('w',encoding='utf-8') as log:
                completed=subprocess.run([str(blender),'-b','--factory-startup','--python-exit-code','1',
                    '--python',f['worker'],'--','--renderer',f['renderer'],'--proxy',f['proxy'],'--base',f['base'],
                    '--spec',specs[s.key],'--output',str(worker)],stdout=log,stderr=subprocess.STDOUT,check=False)
            if completed.returncode:raise RuntimeError('material worker failed: '+str(folder/'blender.log'))
            meta=json.loads((worker/'result.json').read_bytes())
            if meta['spec_sha256']!=s.source.spec_sha256 or tuple(meta['shape'])!=tuple(data['shape']):
                raise ValueError('worker source differs')
            maps={r:read_maps(worker/(r+'.npz'),len(meta['frames'][r]),int(np.prod(data['shape']))) for r in ('inside','outside')}
            d,cr=variants['visible_exact']
            source=source_audit(meta,maps,d,cr,pre_workers.get(s.key))
            arms={};census={}
            for a in VARIANTS:
                d,cr=variants[a]
                arms[a],census[a]=score(d,cr,cohort.truth(s),gap.get(s.key),maps,1000/s.source.fps)
            c=dict(key=s.key,frames=len(data['rows']),source=source,arms=arms,census=census,
                   worker_files={p.as_posix():sha256_file(p) for p in (worker/'result.json',worker/'inside.npz',worker/'outside.npz')})
            # The privileged geometry chain reproduces the prior control exactly.
            for a in VARIANTS:
                old=prior['cases'][len(cases)]['arms'][a]['geometric_short']
                if arms[a]['geometry']['oracle']!=old:raise ValueError('geometry baseline parity differs')
            publish(checkpoint,dict(freeze_sha256=digest,source_sha256=s.source.source_sha256,case=c))
        cases.append(c)
        print(s.key,'source',c['source']['gates'],{a:{m:(x['selected']['matched'],x['selected']['maximum_all'],x['selected_links']) for m,x in arm.items()} for a,arm in c['arms'].items()},flush=True)
    if sum(c['frames'] for c in cases)!=2072:raise ValueError('clock extent differs')
    summary=summarize(cases);gates=gate(summary,cases,prior)
    decision='material_capacity_qualified' if all(gates.values()) else 'material_capacity_reject'
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gates,cases=cases,decision=decision))
    print(json.dumps(dict(gate=gates,decision=decision),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
