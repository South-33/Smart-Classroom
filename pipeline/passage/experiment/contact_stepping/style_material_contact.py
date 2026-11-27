"""Gate already-skinned motion on native material support, before RGB."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from pipeline.passage.experiment.contact_stepping.authored_sole_audit import longest_run
from pipeline.passage.experiment.contact_stepping.style_source_screen import channels
from pipeline.passage.training.source_binding import sha256_file


def contact_metrics(feet,clock,*,idle=False):
    dt=np.diff(clock)
    if len(clock)<2 or np.any(dt<=0):raise ValueError('invalid contact clock')
    supports=[];continuities=[];details={}
    for side,points in feet.items():
        if points.ndim!=3 or points.shape[0]!=len(clock) or points.shape[2]!=3 or not points.shape[1] or not np.isfinite(points).all():
            raise ValueError('invalid material positions')
        near=points[:,:,2]<=.02; speed=np.linalg.norm(np.diff(points[:,:,:2],axis=0),axis=2)/dt[:,None]
        supported=near.any(1); continuous=(near[1:]&near[:-1]&(speed<=.2)).any(1)
        supports.append(supported);continuities.append(continuous)
        details[side]=dict(vertices=points.shape[1],support_ticks=int(supported.sum()),
                           continuous_intervals=int(continuous.sum()),min_z_m=float(points[:,:,2].min()),
                           max_lowest_z_m=float(points[:,:,2].min(1).max()))
    combine=np.all if idle else np.any
    support=combine(supports,axis=0); continuity=combine(continuities,axis=0)
    return dict(feet=details,ticks=len(clock),supported_ticks=int(support.sum()),
                continuous_intervals=int(continuity.sum()),longest_unsupported_ticks=longest_run(~support),
                longest_discontinuous_intervals=longest_run(~continuity),
                passed=bool(support.mean()>=.9 and continuity.mean()>=.9 and longest_run(~support)<=6 and longest_run(~continuity)<=6))


def write_new(path,value):
    raw=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
    if path.exists():
        if path.read_bytes()!=raw:raise ValueError('existing checkpoint differs: '+str(path))
    else:
        with path.open('xb') as h:h.write(raw)


def run(path):
    f=json.loads(path.read_bytes());files=f['bindings']['files'];digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('input differs: '+p)
    folder=Path(f['result_path']).parent;folder.mkdir(parents=True,exist_ok=True);cases=[]
    for row in f['crops']:
        asset=row['asset'];clock,arrays=channels(Path(asset),{('root','translation')})
        sl=slice(row['start'],row['end']+1);clock=clock[sl];root=arrays['root','translation'][sl][:,[0,2]]*[1,-1]
        if len(clock)!=row['end']-row['start']+1:raise ValueError('crop extent differs')
        spec=folder/(row['key']+'-spec.json');capture=folder/(row['key']+'.npz')
        write_new(spec,dict(asset=asset,asset_sha256=files[asset],clock_s=clock.tolist()))
        if not capture.exists():
            print('material capture',row['key'],flush=True)
            subprocess.run([str(Path(f['blender']).resolve()),'--background','--factory-startup','--python-exit-code','1','--python',str(Path(f['worker']).resolve()),'--',str(spec.resolve()),str(capture.resolve())],check=True)
        with np.load(capture,allow_pickle=False) as a:
            if a['spec_sha256'].item()!=sha256_file(spec) or not np.array_equal(a['clock_s'],clock):raise ValueError('capture differs')
            if a['roots'].shape!=(len(clock),3) or a['bounds'].shape!=(len(clock),2,3) or len(a['hashes'])!=len(clock):raise ValueError('capture shape differs')
            error=float(np.linalg.norm(a['roots'][:,:2]-root,axis=1).max())
            if error>.002:raise ValueError(f'imported native root differs: {error:.6f}m')
            floor=float(a['bounds'][:,0,2].min())
            metrics=contact_metrics({s:a[s] for s in 'lr'},clock,idle=row['idle'])
        case=dict(key=row['key'],source=row,capture=capture.as_posix(),sha256=sha256_file(capture),
                  root_error_m=error,min_mesh_z_m=floor,contact=metrics,passed=floor>=-.01 and metrics['passed'])
        write_new(folder/(row['key']+'-case.json'),case);cases.append(case)
        print(json.dumps(case,indent=2),flush=True)
        if not case['passed']:break
    passed=len(cases)==len(f['crops']) and all(c['passed'] for c in cases)
    summary=dict(planned=len(f['crops']),completed=len(cases),passed=sum(c['passed'] for c in cases))
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,cases=cases,
                decision='material_support_proxy_pass' if passed else 'material_support_proxy_reject')
    write_new(Path(f['result_path']),result)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
