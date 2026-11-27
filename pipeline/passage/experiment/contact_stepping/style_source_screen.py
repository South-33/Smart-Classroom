"""Native-clock coverage screen for already-skinned 100STYLE motion.

This checks whether one source family can supply a matched experiment before
rendering. Centerlines and skeletal headings do not certify body or contact.
"""
import argparse
import json
from pathlib import Path
import struct

import numpy as np
from shapely.geometry import LineString

from pipeline.passage.experiment.contact_stepping.authored_motion import crossings, placements
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor
from pipeline.passage.training.source_binding import sha256_file


def channels(path, requested, *, native_fps=60):
    """Only dense float GLB channels at the original common sample clock."""
    raw = path.read_bytes()
    magic, version, size, n, kind = struct.unpack_from('<4sIIII', raw)
    if (magic, version, size, kind) != (b'glTF', 2, len(raw), 0x4e4f534a):
        raise ValueError('invalid GLB header')
    doc = json.loads(raw[20:20+n])
    length, kind = struct.unpack_from('<II', raw, 20+n)
    data = raw[28+n:]
    if kind != 0x004e4942 or length != len(data):
        raise ValueError('invalid GLB buffer')

    def read(i, kind, width):
        a = doc['accessors'][i]; v = doc['bufferViews'][a['bufferView']]
        offset = a.get('byteOffset', 0); count = a['count'] * width
        start = v.get('byteOffset', 0) + offset
        if (a['type'] != kind or a['componentType'] != 5126 or v['buffer'] != 0
                or 'sparse' in a or 'byteStride' in v or offset+4*count > v['byteLength']
                or start+4*count > len(data)):
            raise ValueError('unsupported animation accessor')
        result = np.frombuffer(data, '<f4', count=count, offset=start).reshape(-1, width).astype(float)
        if not np.isfinite(result).all():
            raise ValueError('nonfinite motion')
        return result

    animation, = doc['animations']; result = {}; clock = None
    for c in animation['channels']:
        target = c['target']; node = doc['nodes'][target['node']]
        key = (node['name'], target['path'])
        if key not in requested:
            continue
        sampler = animation['samplers'][c['sampler']]
        if key in result or sampler.get('interpolation', 'LINEAR') != 'LINEAR':
            raise ValueError('ambiguous animation channel')
        times = read(sampler['input'], 'SCALAR', 1)[:, 0]
        if clock is None:
            clock = times
        if not np.array_equal(clock, times):
            raise ValueError('channel clocks differ')
        width = {'translation': 3, 'rotation': 4}[key[1]]
        value = read(sampler['output'], f'VEC{width}', width)
        if len(value) != len(clock):
            raise ValueError('channel extent differs')
        result[key] = value
    if set(result) != set(requested) or clock is None or len(clock) < 2:
        raise ValueError('missing native channels')
    if clock[0] != 0 or not np.allclose(clock, np.arange(len(clock))/native_fps, rtol=0, atol=.004):
        raise ValueError(f'source is not native {native_fps}Hz')
    return clock, result


def scaled_path(source, engine, scale=None):
    """Check the published constant retarget scale; never modify either path."""
    a = source-source.mean(0); b = engine-engine.mean(0)
    if scale is None:
        if np.sum(a*a) <= 1e-12:
            raise ValueError('cannot measure retarget scale on a stationary path')
        scale = float(np.sum(a*b)/np.sum(a*a))
    offset = engine.mean(0)-source.mean(0)*scale
    error = np.linalg.norm(engine-source*scale-offset, axis=1)
    return dict(scale=scale, offset=offset.tolist(), max_error_m=float(error.max()),
                p95_error_m=float(np.quantile(error, .95)))


def heading(rotation):
    """Horizontal projection of the native hips' local forward (+Z)."""
    if not np.allclose(np.linalg.norm(rotation, axis=1), 1, atol=1e-4):
        raise ValueError('invalid source quaternion')
    x,y,z,w = rotation.T
    vectors = np.column_stack((2*(x*z+w*y), -(1-2*(x*x+y*y))))
    n = np.linalg.norm(vectors, axis=1)
    if np.any(n < .1):
        raise ValueError('unobservable source heading')
    return vectors/n[:,None]


def yaw_matrix(deg):
    a = np.deg2rad(deg); c,s = np.cos(a),np.sin(a)
    return np.array([[c,s],[-s,c]])


def return_candidates(root, heads, scene, fps=60):
    half = round(1.5*fps); rows = []
    for yaw in range(0,360,15):
        xy = root @ yaw_matrix(yaw); y = xy[:,1]
        for i in range(half,len(y)-half):
            if min(y[i-half],y[i+half])-y[i] < .55 or y[i] != y[i-half:i+half+1].min():
                continue
            lo,hi = i-half,i+half; crop = xy[lo:hi+1]
            # Direction change in the native body, not just a curved root.
            turn = float(np.degrees(np.arccos(np.clip(heads[lo]@heads[hi],-1,1))))
            pilot = crop.copy(); pilot[:,1] -= y[i]+.25
            row = dict(start=lo,end=hi,center=i,yaw_deg=yaw,heading_change_deg=turn,passed=False)
            if len(crossings(pilot,fps)) == 2:
                arms = placements(np.c_[crop[:,0],np.zeros(len(crop)),-crop[:,1]],scene,fps)
                row['arms'] = arms
                row['passed'] = bool(turn >= 120 and all(a['contained'] and a['clearance_m'] >= .20 for a in arms)
                                 and [len(a['events']) for a in arms] == [2,2,0]
                                 and arms[0]['return_gap_s'] <= 1.3 and arms[0]['crossing_dx_m'] >= .25)
            rows.append(row)
    return sorted(rows,key=lambda r:(r['center'],r['yaw_deg']))


def clearance(xy, floor):
    line = LineString(xy)
    return float(line.distance(floor.boundary)) if floor.covers(line) else -1.


def pair_distance(a,b):
    """Exact minimum of simultaneous linear interpolations between ticks."""
    r = a-b; d = np.diff(r,axis=0); start = r[:-1]
    frac = np.clip(-np.sum(start*d,axis=1)/np.maximum(1e-15,np.sum(d*d,axis=1)),0,1)
    return float(np.linalg.norm(start+frac[:,None]*d,axis=1).min())


def walk_candidates(root, scene, fps=60):
    """First two disjoint three-second native walking crops with matched arms."""
    floor = walkable_floor(scene); count = 3*fps+1; rows=[]
    for lo in range(0,len(root)-count+1,fps//2):
        crop = root[lo:lo+count]; delta = crop[-1]-crop[0]; speed = np.linalg.norm(delta)/3
        if not .65 <= speed <= 1.2:
            continue
        # Rotate the overall motion toward +Y. No per-frame correction.
        yaw = np.degrees(np.arctan2(delta[0],delta[1])); p = crop@yaw_matrix(yaw)
        if np.ptp(p[:,0]) > .35:
            continue
        arms={}; placements_ok=True
        for lane,x,pivot in ((0,2.04,1.375),(1,2.70,1.625)):
            for mode,sign,t in (('close',1,pivot),('counterflow',1 if lane==0 else -1,1.5)):
                q=p*sign; at=np.array([np.interp(t*fps,np.arange(count),q[:,k]) for k in range(2)])
                world=q-at+[x,0]; events=crossings(world,fps)
                wall=clearance(world,floor)
                if wall < .20 or len(events)!=1 or events[0]['direction']!=('entry' if sign>0 else 'exit'):
                    placements_ok=False
                arms[lane,mode]=dict(path=world,yaw_deg=float(yaw+(180 if sign<0 else 0)),offset=(np.array([x,0])-at).tolist(),events=events,clearance_m=wall)
        if placements_ok:
            rows.append(dict(start=lo,end=lo+count-1,arms=arms))
    for i,a in enumerate(rows):
        for b in rows[i+1:]:
            if b['start']<=a['end']:
                continue
            modes={}
            for m in ('close','counterflow'):
                aa=a['arms'][0,m];bb=b['arms'][1,m];gap=pair_distance(aa['path'],bb['path'])
                modes[m]=dict(pair_clearance_m=gap,actors=[{k:v for k,v in r.items() if k!='path'} for r in (aa,bb)])
            if all(m['pair_clearance_m']>=.4 for m in modes.values()):
                return dict(eligible_crops=len(rows),selected=dict(first=[a['start'],a['end']],second=[b['start'],b['end']],arms=modes))
    return dict(eligible_crops=len(rows),selected=None)


def run(path):
    f=json.loads(path.read_bytes()); files=f['bindings']['files']; digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper differs')
    for name,h in files.items():
        if sha256_file(Path(name))!=h:
            raise ValueError('binding differs: '+name)
    scene,_=reference_classroom(); reports={}; paths={}; heads={}; clocks={}; originals={}
    meta={r['id']:r for r in map(json.loads,Path(f['metadata']).read_text(encoding='utf-8').splitlines())}
    for take, pair in f['takes'].items():
        t,s=channels(Path(pair['skeleton']),{('Hips','translation'),('Hips','rotation')})
        u,e=channels(Path(pair['engine']),{('root','translation')})
        if len(t)!=meta[take]['frames'] or not np.array_equal(t,u):
            raise ValueError('published native clock differs')
        source=s['Hips','translation'][:,[0,2]]*[1,-1]; engine=e['root','translation'][:,[0,2]]*[1,-1]
        originals[take]=source; paths[take]=engine; heads[take]=heading(s['Hips','rotation']);clocks[take]=t
    active=[take for take in paths if take!=f['idle_take']]
    scales=[scaled_path(originals[take],paths[take])['scale'] for take in active]
    common_scale=scales[0]
    for take,t in clocks.items():
        h=scaled_path(originals[take],paths[take],common_scale)
        reports[take]=dict(frames=len(t),duration_s=float(t[-1]),clock_drift_s=float(np.max(np.abs(t-np.arange(len(t))/60))),root=h)
    # The same fixed retarget ratio must explain all three takes. This is a
    # measurement of the delivered asset, not a rescale of the source.
    root_ok=all(.8<=s<=1.2 for s in scales) and np.ptp(scales)<=.01 and all(v['root']['max_error_m']<=.01 for v in reports.values())
    turns=[]; walk=None; idle=None
    if root_ok:
        for take in f['return_takes']:
            candidates=return_candidates(paths[take],heads[take],scene)
            turns.append(dict(take=take,rows=candidates,passing=sum(r['passed'] for r in candidates),selected=next((r for r in candidates if r['passed']),None)))
        walk=walk_candidates(paths[f['walk_take']],scene)
        idle_root=paths[f['idle_take']][:601]
        excursion=float(np.linalg.norm(idle_root-idle_root[0],axis=1).max())
        idle=dict(ticks=len(idle_root),duration_s=float(clocks[f['idle_take']][len(idle_root)-1]),max_excursion_m=excursion,
                  passed=len(idle_root)==601 and excursion<=.20)
    gates=dict(root=bool(root_ok),return_geometry=any(t['passing'] for t in turns),
               paired_geometry=bool(walk and walk['selected']),idle_geometry=bool(idle and idle['passed']))
    result=dict(freeze_sha256=digest,bindings=f['bindings'],takes=reports,independent_scale_estimates=dict(zip(active,scales)),turns=turns,walk=walk,idle=idle,gates=gates,
                decision='source_coverage_candidate_only' if all(gates.values()) else 'source_coverage_not_qualified')
    payload=json.dumps(result,indent=2,allow_nan=False)+'\n'
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as out:
        out.write(payload)
    print(json.dumps(dict(takes=reports,turns=[{k:v for k,v in t.items() if k!='rows'} for t in turns],walk=walk,idle=idle,gates=gates),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
