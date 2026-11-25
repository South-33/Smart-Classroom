"""Optimistic root-region inference from visible silhouette and empty background.

Synthetic diagnostic: calibrated fixture, oracle per-actor masks and broad
upright body envelopes. Neither exact root nor actor credit enters region
construction. Root truth is used only after inference to audit containment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import shapely

from pipeline.passage.benchmark.mask_observations import source_rows
from pipeline.passage.benchmark.mask_scope import ROLES, validate_mask_scope
from pipeline.passage.experiment.transfer_feasibility import probe
from pipeline.passage.training.classroom_scene import CLASSROOM_REFERENCE, reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor


P = Path('pipeline/passage')
PRIOR = P / 'benchmark/receipts/transfer-edge-mesh-confirmation-v1-result-20261125.json'
STEP = probe.STEP
CELL = STEP / np.sqrt(2)
OUTER_RADIUS = .75 + CELL
OUTER_Z = (-.05, 2.2)
CORE_RADIUS = .25 + CELL
CORE_Z = (.50, 1.40)
NEAR = .1


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bound(path, digest):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'input digest differs: {path}')
    return json.loads(raw)


def camera_axes(camera):
    forward = np.array(camera['forward'], dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    return forward, right, np.cross(right, forward)


def rays(camera, width, height, pixels):
    f, r, u = camera_axes(camera)
    focal = width / (2 * np.tan(np.deg2rad(camera['hfov_deg']) / 2))
    return f + (pixels[:, :1]+.5-width/2)/focal*r + (height/2-pixels[:, 1:]-.5)/focal*u


def grid():
    scene, _ = reference_classroom()
    floor = walkable_floor(scene)
    x0, y0, x1, y1 = floor.bounds
    x = np.arange(np.floor(x0/STEP), np.ceil(x1/STEP)+1)*STEP
    y = np.arange(np.floor(y0/STEP), np.ceil(y1/STEP)+1)*STEP
    points = np.column_stack([v.ravel() for v in np.meshgrid(x, y)])
    shapes = shapely.points(points)
    # Keep a superset of all cells that could contain a clearance-qualified
    # root. The cell radius also expands the image constraints below.
    valid = shapely.covers(floor, shapes) & (shapely.distance(shapes, floor.boundary) >= probe.RADIUS-CELL)
    return x, y, points, valid.reshape(len(y), len(x))


def positive_region(mask, camera, points, valid):
    """Necessary support for all hull pixel-center rays in a broad envelope."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return valid.copy()
    hull = cv2.convexHull(np.column_stack((xs, ys)).astype(np.int32)).reshape(-1, 2)
    origin = np.asarray(camera['origin'])
    ds = rays(camera, mask.shape[1], mask.shape[0], hull)
    idx = np.flatnonzero(valid)
    for d in ds:
        if abs(d[2]) < 1e-10:
            if not OUTER_Z[0] <= origin[2] <= OUTER_Z[1]:
                return np.zeros_like(valid)
            lo, hi = 0., 100.
        else:
            lo, hi = sorted((z-origin[2])/d[2] for z in OUTER_Z)
            lo, hi = max(lo, 0.), min(hi, 100.)
        if lo > hi:
            return np.zeros_like(valid)
        xy = d[:2]
        offset = points[idx]-origin[:2]
        scale = np.dot(xy, xy)
        t = np.clip((offset[:, 0]*xy[0]+offset[:, 1]*xy[1])/scale, lo, hi) if scale > 1e-12 else lo
        residual = offset-np.asarray(t)[..., None]*xy
        idx = idx[np.sum(residual**2, axis=1) <= OUTER_RADIUS**2]
        if not len(idx):
            break
    result = np.zeros(valid.size, dtype=bool)
    result[idx] = True
    return result.reshape(valid.shape)


def static_depth(camera, width, height, objects):
    """Conservative opaque-box depth in axial meters (not learned depth)."""
    pixels = np.column_stack([v.ravel() for v in np.meshgrid(np.arange(width), np.arange(height))])
    ds = rays(camera, width, height, pixels)
    origin = np.asarray(camera['origin'])
    nearest = np.full(len(ds), np.inf)
    for lo, hi in objects:
        lo, hi = np.asarray(lo)-origin, np.asarray(hi)-origin
        parallel = abs(ds)<1e-12
        outside = np.any(parallel & ((lo>0)|(hi<0)), axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            a = lo/np.where(parallel, 1., ds)
            b = hi/np.where(parallel, 1., ds)
        entry = np.max(np.where(parallel, -np.inf, np.minimum(a,b)), axis=1)
        exit = np.min(np.where(parallel, np.inf, np.maximum(a,b)), axis=1)
        # Including a solid that spans the near plane only reduces certainty.
        hit = ~outside & (exit >= np.maximum(entry, NEAR))
        nearest[hit] = np.minimum(nearest[hit], np.maximum(entry[hit], NEAR))
    return nearest.reshape(height,width)


def core_boxes(camera, width, height, points, valid, depth):
    """Certify that every possible point of the broad body core is in view.

    If the certified image rectangle has no foreground at all, a standing
    actor with a point inside the core box cannot be at that root cell. Other
    actors are allowed to occlude it; their visible pixels count as foreground.
    """
    f,r,u = camera_axes(camera)
    focal = width/(2*np.tan(np.deg2rad(camera['hfov_deg'])/2))
    indices = np.flatnonzero(valid)
    center = np.column_stack((points[indices], np.zeros(len(indices))))
    corners = np.array([(x,y,z) for x in (-CORE_RADIUS, CORE_RADIUS)
                        for y in (-CORE_RADIUS, CORE_RADIUS) for z in CORE_Z])
    vec = center[:,None,:]+corners-np.asarray(camera['origin'])
    z = vec@f
    with np.errstate(divide='ignore', invalid='ignore'):
        px = width/2+focal*(vec@r)/z
        py = height/2-focal*(vec@u)/z
    inside = ((z>NEAR).all(1) & (px>=2).all(1) & (px<width-2).all(1)
              & (py>=2).all(1) & (py<height-2).all(1))
    boxes = []
    for k in np.flatnonzero(inside):
        # Expand the rectangle by one pixel for pixel-center/coverage error.
        x0 = int(np.floor(px[k].min()))-1
        x1 = int(np.ceil(px[k].max()))+1
        y0 = int(np.floor(py[k].min()))-1
        y1 = int(np.ceil(py[k].max()))+1
        if np.min(depth[y0:y1+1,x0:x1+1])>z[k].max()+.05:
            boxes.append((indices[k],x0,y0,x1+1,y1+1))
    return np.asarray(boxes,dtype=np.int64).reshape(-1,5)


def negative_region(foreground, valid, boxes):
    allowed = valid.copy().ravel()
    integral = cv2.integral(foreground.astype(np.uint8),sdepth=cv2.CV_32S)
    i,x0,y0,x1,y1 = boxes.T
    counts = integral[y1,x1]-integral[y1,x0]-integral[y0,x1]+integral[y0,x0]
    allowed[i[counts==0]] = False
    return allowed.reshape(valid.shape)


def temporal_regions(regions, times):
    """Forward/backward feasible-cell propagation with generous speed bound."""
    result = np.asarray(regions,dtype=bool).copy()
    kernels=[]
    for dt in np.diff(times):
        if dt<=0:
            raise ValueError('nonincreasing source clock')
        radius=(probe.SPEED*dt/1000+2*CELL)/STEP
        n=int(np.ceil(radius))
        y,x=np.mgrid[-n:n+1,-n:n+1]
        kernels.append((x*x+y*y<=radius*radius+1e-8).astype(np.uint8))
    def spread(a,k):
        return cv2.dilate(a.astype(np.uint8),k).astype(bool)
    for i,k in enumerate(kernels):
        result[i+1]&=spread(result[i],k)
    for i in reversed(range(len(kernels))):
        result[i]&=spread(result[i+1],kernels[i])
    return result


def summarize(regions, x, y, roots, event):
    rows=[]
    for region,root in zip(regions,roots,strict=True):
        ix=int(np.argmin(abs(x-root[0]))); iy=int(np.argmin(abs(y-root[1])))
        indices=np.nonzero(region)[0]
        lo=float(y[indices.min()]-CELL) if len(indices) else None
        hi=float(y[indices.max()]+CELL) if len(indices) else None
        side='inside' if lo is not None and lo>=probe.RADIUS else 'outside' if hi is not None and hi<=-probe.RADIUS else None
        rows.append(dict(root_cell_retained=bool(region[iy,ix]),cells=int(region.sum()),lo_y=lo,hi_y=hi,clear=side))
    sides=[r['clear'] for r in rows if r['clear'] is not None]
    sequence=[s for i,s in enumerate(sides) if i==0 or s!=sides[i-1]]
    if event:
        wanted=['outside','inside'] if event['direction']=='entry' else ['inside','outside']
        qualified=sequence==wanted
    else:
        start_inside=roots[0][1]>0
        wanted=['inside' if start_inside else 'outside']
        # Stronger than no false anchor: no opposite-side feasible sampled root.
        qualified=sequence==wanted and all(r['lo_y'] is not None and (r['lo_y']>=0 if start_inside else r['hi_y']<=0) for r in rows)
    return dict(valid=all(r['root_cell_retained'] for r in rows),qualified=qualified,sequence=sequence,rows=rows)


def prepare_case(row, case):
    spec=bound(row['spec_path'],case['spec_sha256'])
    folder=Path(spec['output_dir'])
    manifest=json.loads((folder/'render-manifest.json').read_bytes())
    if manifest['spec_sha256']!=case['spec_sha256']:
        raise ValueError('manifest spec differs')
    required={(a['actor_id'],s['source_frame'],role) for a in spec['actors']
              for s in a['trajectory']['samples'] if s['actor_present'] for role in ROLES}
    scheduled={(r['actor_id'],r['source_frame'],r['role']) for r in manifest['actor_masks']}
    paths=validate_mask_scope(spec,manifest,scheduled,required)
    return spec,folder,manifest,paths


def measure(row, case, geometry):
    spec,folder,manifest,paths=prepare_case(row,case)
    source_rows(folder,case['source_sha256'])
    x,y,points,valid,boxes=geometry
    n=manifest['source_frames']; times=[s['timestamp_ms'] for s in manifest['samples']]
    names=[a['actor_id'] for a in spec['actors']]
    if len(times)!=n:
        raise ValueError('manifest time coverage differs')
    per_actor={a:{'positive':[], 'combined':[]} for a in ('first','second')}
    for tick in range(n):
        shared=valid.copy()
        positives={a:valid.copy() for a in per_actor}
        for role in ROLES:
            masks={}
            for a in names:
                raw=cv2.imread(str(folder/paths[a,tick,role]),cv2.IMREAD_GRAYSCALE)
                if raw is None or raw.shape!=(spec['height'],spec['width']):
                    raise ValueError('invalid visible mask')
                masks[a]=raw>0
            foreground=np.logical_or.reduce(list(masks.values()))
            shared &= negative_region(foreground,valid,boxes[role])
            for a in per_actor:
                positives[a]&=positive_region(masks[a],spec['cameras'][role],points,valid)
        for a,p in positives.items():
            per_actor[a]['positive'].append(p)
            per_actor[a]['combined'].append(p&shared)
    results=[]
    for a,arms in per_actor.items():
        samples=next(v['trajectory']['samples'] for v in spec['actors'] if v['actor_id']==a)
        roots=np.array([s['position_m'][:2] for s in samples])
        rendered=np.array([next(v['root_m'][:2] for v in s['actors'] if v['actor_id']==a) for s in manifest['samples']])
        if not np.allclose(roots,rendered,atol=1e-6,rtol=0):
            raise ValueError('root replay differs')
        events=[e for e in row['events'] if e['actor_id']==a]
        if len(events)>1:
            raise ValueError('fixture expects at most one event per actor')
        event=events[0] if events else None
        arms['positive_temporal']=temporal_regions(arms['positive'],times)
        arms['combined_temporal']=temporal_regions(arms['combined'],times)
        results.append(dict(actor=a,event=event,arms={k:summarize(v,x,y,roots,event) for k,v in arms.items()}))
    return dict(key=row['key'],actors=results)


def load_inputs():
    prior=json.loads(PRIOR.read_bytes())
    freeze=bound(prior['freeze_path'],prior['freeze_sha256'])
    old=bound(prior['result_path'],prior['result_sha256'])
    plan=bound(freeze['plan'],freeze['bindings']['files'][freeze['plan']])
    cases={tuple(c['key']):c for c in old['cases']}
    if len(cases)!=18 or set(cases)!={tuple(r['key']) for r in plan['rows']}:
        raise ValueError('prior scope differs')
    for path,digest in prior['checkpoint_hashes'].items():
        cp=bound(path,digest)
        if cp['case']!=cases[tuple(cp['case']['key'])]:
            raise ValueError('prior checkpoint differs')
    return [(row,cases[tuple(row['key'])]) for row in plan['rows']]


def build_geometry(spec):
    x,y,points,valid=grid()
    objects=json.loads(CLASSROOM_REFERENCE.read_bytes())['objects']
    # Treat the full original opaque wall and non-glass fixture solids as
    # occluders, even though the renderer lowers the opposite wall.
    solids=[r['bounds_m'] for r in objects if r['opaque'] or r['name'] in ('camera_mount','door_lock')]
    boxes={}
    for role in ROLES:
        c=spec['cameras'][role]; w,h=spec['width'],spec['height']
        boxes[role]=core_boxes(c,w,h,points,valid,static_depth(c,w,h,solids))
    return x,y,points,valid,boxes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',type=Path,required=True)
    args=parser.parse_args()
    f=json.loads(args.freeze.read_bytes())
    for path,digest in f['bindings']['files'].items():
        if sha(path)!=digest:
            raise ValueError('frozen input differs: '+path)
    if sha(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('frozen helper differs')
    pairs=load_inputs()
    # Validate every complete schedule before any measurement.
    specs=[prepare_case(row,case)[0] for row,case in pairs]
    if any((s['cameras'],s['width'],s['height'])!=(specs[0]['cameras'],specs[0]['width'],specs[0]['height']) for s in specs):
        raise ValueError('nominal optics differ')
    geometry=build_geometry(specs[0])
    rows=[]
    for row,case in pairs:
        rows.append(measure(row,case,geometry))
        print('measured',row['key'],flush=True)
    summary={}
    for mode in ('positive','combined','positive_temporal','combined_temporal'):
        actors=[a for c in rows for a in c['actors']]
        ticks=[r for a in actors for r in a['arms'][mode]['rows']]
        families=[g for g in sorted({c['key'][0] for c in rows})
                  if all(a['arms'][mode]['valid'] and a['arms'][mode]['qualified'] for c in rows if c['key'][0]==g for a in c['actors'])]
        summary[mode]=dict(actors=len(actors),ticks=len(ticks),retained=sum(r['root_cell_retained'] for r in ticks),
                           clear_ticks=sum(r['clear'] is not None for r in ticks),
                           crossing_qualified=sum(a['event'] is not None and a['arms'][mode]['qualified'] for a in actors),
                           retreat_qualified=sum(a['event'] is None and a['arms'][mode]['qualified'] for a in actors),
                           families=families,mean_cells=float(np.mean([r['cells'] for r in ticks])))
    final=summary['combined_temporal']
    passed=final['retained']==final['ticks'] and len(final['families'])>=4
    payload=dict(freeze_sha256=sha(args.freeze),bindings=f['bindings'],decision='region_gate_passed' if passed else 'region_gate_failed',
                 certified_core_cells={r:len(geometry[-1][r]) for r in ROLES},summary=summary,cases=rows)
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as out:
        out.write(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
