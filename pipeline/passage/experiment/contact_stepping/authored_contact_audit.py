"""Compare native ASF/AMC and retargeted foot landmarks; not a sole-slip gate."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def xyz_rotation(angles):
    """Column-vector XYZ extrinsic rotation: Rz @ Ry @ Rx."""
    a, b, c = np.cos(np.deg2rad(angles))
    d, e, f = np.sin(np.deg2rad(angles))
    return np.array([[c,-f,0],[f,c,0],[0,0,1]]) @ np.array([[b,0,e],[0,1,0],[-e,0,b]]) @ np.array([[1,0,0],[0,a,-d],[0,d,a]])


def leg_landmarks(bones, pose, side):
    pos = np.array(pose['root'][:3], dtype=float)
    rot = xyz_rotation(pose['root'][3:])
    points = []
    for name in ('hipjoint','femur','tibia','foot','toes'):
        key = side+name
        row = bones[key]
        if row['axis'][3] != 'XYZ':
            raise ValueError('unsupported ASF axis order')
        basis = xyz_rotation(list(map(float,row['axis'][:3])))
        angles = np.zeros(3)
        for channel, value in zip(row.get('dof',[]),pose.get(key,[]),strict=True):
            angles['xyz'.index(channel[-1])] = value
        rot = rot @ basis @ xyz_rotation(angles) @ basis.T
        pos = pos + rot @ np.array(list(map(float,row['direction']))) * float(row['length'][0])
        points.append(pos.copy())
    return np.array(points[2:])


def source_landmarks(asf, amc, frames, scale, offset):
    skeleton = asf.read_text()
    root = skeleton.split(':root')[1].split(':bonedata')[0]
    fields = {l.split()[0]:l.split()[1:] for l in root.splitlines() if l.strip()}
    if fields != {'order':'TX TY TZ RX RY RZ'.split(),'axis':['XYZ'],'position':['0','0','0'],'orientation':['0','0','0']}:
        raise ValueError('unsupported source root contract')
    if not re.search(r'\blength\s+0\.45\b',skeleton.split(':units')[1].split(':documentation')[0]):
        raise ValueError('unexpected ASF units')
    bones = {}
    for part in re.findall(r'\bbegin\s*(.*?)\bend\b',skeleton.split(':bonedata')[1].split(':hierarchy')[0],re.S):
        row = {l.split()[0]:l.split()[1:] for l in part.splitlines() if l.strip()}
        bones[row['name'][0]] = row
    hierarchy = {l.split()[0]:l.split()[1:] for l in skeleton.split(':hierarchy')[1].splitlines() if len(l.split())>1}
    for side in 'lr':
        chain = ['root',*(side+k for k in ('hipjoint','femur','tibia','foot','toes'))]
        if any(b not in hierarchy[a] for a,b in zip(chain[:-1],chain[1:])):
            raise ValueError('unexpected source leg hierarchy')
    motion = []
    for line in amc.read_text().splitlines():
        if line.strip().isdigit():
            if int(line)!=len(motion)+1:
                raise ValueError('nonsequential AMC clock')
            motion.append({})
        elif motion and line.strip():
            key,*values = line.split()
            motion[-1][key] = list(map(float,values))
    return {s:np.array([leg_landmarks(bones,motion[t*2],s)[:,[0,2,1]]*[1,-1,1]*(.0254/.45)*scale+offset for t in frames]) for s in 'lr'}


def measure(points):
    xy = points[:, :2]
    return dict(path_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()), net_m=float(np.linalg.norm(xy[-1]-xy[0])), z_span_m=float(np.ptp(points[:,2])))


def worker(spec_path):
    import bpy

    spec = json.loads(spec_path.read_bytes())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 60
    bpy.ops.import_scene.gltf(filepath=spec['glb'])
    arm, = [o for o in scene.objects if o.type=='ARMATURE']
    arm.location = spec['offset']
    rows = []
    for t in spec['frames']:
        scene.frame_set(t)
        bpy.context.view_layer.update()
        bones = arm.pose.bones
        row = dict(frame=t,root=list(arm.matrix_world@bones['root'].head),feet={})
        for s in 'lr':
            ankle, ball = bones['foot_'+s], bones['ball_'+s]
            toe = bones['ball_leaf_'+s].head
            row['feet'][s] = [list(arm.matrix_world@point) for point in (ankle.head,ball.head,toe)]
        rows.append(row)
    (spec_path.parent/'landmarks.json').write_text(json.dumps(rows),encoding='utf-8')


def main():
    from pipeline.passage.training.rendered_observation import discover_blender

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze',type=Path,required=True)
    p.add_argument('--result',type=Path,required=True)
    args = p.parse_args()
    f = json.loads(args.freeze.read_bytes())
    for path,digest in f['bindings']['files'].items():
        if sha(path)!=digest:
            raise ValueError(f'bound input changed: {path}')
    prior = json.loads(Path(f['prior_result']).read_bytes())
    reference = json.loads(Path(f['prior_frames']).read_bytes())
    frames = [r['frame'] for r in reference]
    offset = prior['arms'][0]['offset_m']
    source = source_landmarks(Path(f['asf']),Path(f['amc']),frames,prior['root_scale'],offset)
    out = Path(f['output'])
    out.mkdir(parents=True,exist_ok=False)
    spec = out/'spec.json'
    spec.write_text(json.dumps(dict(glb=str(Path(f['glb']).resolve()),frames=frames,offset=offset)),encoding='utf-8')
    subprocess.run([str(discover_blender()),'-b','--factory-startup','--python-exit-code','1','--python',str(Path(__file__)),'--','--worker',str(spec)],check=True)
    rows = json.loads((out/'landmarks.json').read_bytes())
    if [r['frame'] for r in rows]!=frames or any(np.linalg.norm(np.array(r['root'])-old['root'])>1e-6 or any(np.linalg.norm(np.array(r['feet'][s][0])-old['feet'][s])>1e-6 for s in 'lr') for r,old in zip(rows,reference,strict=True)):
        raise ValueError('replayed evaluated root or ankle differs')
    target = {s:np.array([r['feet'][s] for r in rows]) for s in 'lr'}
    if not all(np.isfinite(a).all() for a in [*source.values(),*target.values()]):
        raise ValueError('nonfinite landmark')
    windows = []
    quiet = []
    for side in 'lr':
        for index,landmark in enumerate(('ankle','ball','toe')):
            a,b = source[side][:,index],target[side][:,index]
            for lo,hi in f['review_windows']:
                sl = slice(frames.index(lo),frames.index(hi)+1)
                windows.append(dict(side=side,landmark=landmark,frames=[lo,hi],source=measure(a[sl]),target=measure(b[sl])))
            # Candidate low-motion windows are selected only on source landmarks.
            # They are not inferred physical ground contact or sole constraints.
            stable = (np.linalg.norm(np.diff(a,axis=0),axis=1)*60<=.15) & (a[:-1,2]<=np.quantile(a[:,2],.4)) & (a[1:,2]<=np.quantile(a[:,2],.4))
            indices = np.flatnonzero(stable)
            for run in np.split(indices,np.where(np.diff(indices)!=1)[0]+1):
                if len(run)>=6:
                    lo,hi = int(run[0]),int(run[-1])+1
                    quiet.append(dict(side=side,landmark=landmark,frames=[frames[lo],frames[hi]],source=measure(a[lo:hi+1]),target=measure(b[lo:hi+1])))
    payload = dict(kind='passage_authored_contact_landmarks_audit',bindings=dict(helper_sha256=sha(__file__),freeze_sha256=sha(args.freeze)),decision='landmarks_diagnostic_only',frames=len(frames),replayed_root_and_ankles=True,landmark_rows_sha256=sha(out/'landmarks.json'),review_windows=windows,source_low_motion_windows=quiet,limits='Landmarks are joint endpoints, not mesh sole vertices or contact labels. Body proportions differ. Original ASF/AMC reconstruction is limited to the bound XYZ source; no transfer or qualification decision.')
    args.result.write_bytes((json.dumps(payload,indent=2)+'\n').encode())


if __name__=='__main__':
    if '--worker' in sys.argv:
        worker(Path(sys.argv[sys.argv.index('--worker')+1]))
    else:
        main()
