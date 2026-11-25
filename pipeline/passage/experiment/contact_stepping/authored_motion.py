"""Source-only preflight for a native-clock turn, not an association fit."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
from shapely.geometry import LineString

from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor
from pipeline.passage.training.rendered_observation import discover_blender


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def root_channel(path: Path):
    raw = path.read_bytes()
    magic, version, length, size, kind = struct.unpack_from('<4sIIII', raw)
    if (magic, version, length, kind) != (b'glTF', 2, len(raw), 0x4E4F534A):
        raise ValueError('expected GLB v2 with JSON first')
    doc = json.loads(raw[20:20+size])
    length, kind = struct.unpack_from('<II', raw, 20+size)
    data = raw[28+size:]
    if kind != 0x004E4942 or length != len(data):
        raise ValueError('expected one embedded binary chunk')

    def accessor(index, shape, width):
        row = doc['accessors'][index]
        view = doc['bufferViews'][row['bufferView']]
        if (row['componentType'], row['type'], view['buffer']) != (5126, shape, 0) or 'sparse' in row or 'byteStride' in view:
            raise ValueError('expected tightly packed float accessor')
        offset = row.get('byteOffset', 0)
        count = row['count'] * width
        if offset + 4*count > view['byteLength']:
            raise ValueError('accessor exceeds buffer view')
        return np.frombuffer(data, dtype='<f4', count=count, offset=view.get('byteOffset', 0)+offset).reshape(-1, width).astype(float)

    animation, = doc['animations']
    channel, = [c for c in animation['channels'] if c['target']['path']=='translation' and doc['nodes'][c['target']['node']]['name']=='root']
    sampler = animation['samplers'][channel['sampler']]
    return accessor(sampler['input'], 'SCALAR', 1)[:, 0], accessor(sampler['output'], 'VEC3', 3)


def crossings(xy, fps):
    events = []
    for i, (a, b) in enumerate(zip(xy[:-1], xy[1:])):
        if (a[1] < 0) == (b[1] < 0):
            continue
        alpha = -a[1]/(b[1]-a[1])
        events.append(dict(time_s=(i+alpha)/fps, x_m=float(a[0]+alpha*(b[0]-a[0])), direction='exit' if b[1]<0 else 'entry'))
    return events


def placements(root, scene, fps):
    # Blender converts glTF X,Z to world X,-Y. Place once; no heading warp.
    xy = root[:, [0, 2]].copy()
    xy[:, 1] *= -1
    xy[:, 1] -= xy[:, 1].min()
    pilot = xy - [0, .25]
    first, second = crossings(pilot, fps)
    x_offset = (scene.doorway_min_x+scene.doorway_max_x-first['x_m']-second['x_m'])/2
    floor = walkable_floor(scene)
    rows = []
    for depth in (.25, .45, -.10):
        offset = [x_offset, -float(-root[:, 2].max())-depth, 0.]
        world = xy + [x_offset, -depth]
        path = LineString(world)
        events = crossings(world, fps)
        rows.append(dict(depth_m=depth, offset_m=offset, events=events,
                         clearance_m=float(path.distance(floor.boundary)), contained=bool(floor.covers(path)),
                         return_gap_s=events[1]['time_s']-events[0]['time_s'] if len(events)==2 else None,
                         crossing_dx_m=abs(events[1]['x_m']-events[0]['x_m']) if len(events)==2 else None))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze', type=Path, required=True)
    p.add_argument('--result', type=Path, required=True)
    a = p.parse_args()
    freeze = json.loads(a.freeze.read_bytes())
    for name, expected in freeze['bindings']['files'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'bound input changed: {name}')
    source = {key: Path(value) for key, value in freeze['sources'].items()}
    time, root = root_channel(source['glb'])
    amc = np.array([[float(v) for v in line.split()[1:4]] for line in source['amc'].read_text().splitlines() if line.startswith('root ')])[::2][:, [0, 2]] * (.0254/.45)
    xy = root[:, [0, 2]]
    ratio = float(np.sum(amc*xy)/np.sum(amc**2))
    error = float(np.linalg.norm(xy-ratio*amc, axis=1).max())
    clock_error = float(np.max(abs(time-np.arange(len(time))/60)))
    lo, hi = freeze['crop_frames_inclusive']
    crop = root[lo:hi+1]
    scene, _ = reference_classroom()
    arms = placements(crop, scene, 60)
    source_ok = (len(time)==660 and abs(ratio-1)<=.05 and error<=.01 and clock_error<=.0001 and np.max(abs(root[:, 1]))<=.001)
    geometry_ok = all(r['contained'] and r['clearance_m']>=.20 for r in arms) and [len(r['events']) for r in arms]==[2, 2, 0] and arms[0]['return_gap_s']<=1.3 and arms[0]['crossing_dx_m']>=.25
    result = dict(kind='passage_authored_motion_probe_v1_result', bindings={'helper_sha256':digest(Path(__file__)), 'freeze_sha256':digest(a.freeze)}, root_scale=ratio, root_error_m=error, clock_error_s=clock_error, arms=arms, source_gate=bool(source_ok), center_gate=bool(geometry_ok), decision='reject_source_or_center')
    if source_ok and geometry_ok:
        out = Path(freeze['render_output'])
        out.mkdir(parents=True, exist_ok=False)
        spec = out/'spec.json'
        spec.write_text(json.dumps(dict(glb=str(source['glb'].resolve()), lo=lo, hi=hi, offset=arms[0]['offset_m'], expected_root=(crop[:, [0,2,1]]*[1,-1,1]+arms[0]['offset_m']).tolist())), encoding='utf-8')
        subprocess.run([str(discover_blender()), '-b', '--factory-startup', '--python-exit-code', '1', '--python', str(Path(__file__).with_name('authored_motion_blender.py')), '--', str(spec)], check=True)
        measured = json.loads((out/'geometry.json').read_bytes())
        result['render'] = measured
        result['render_sha256'] = digest(out/'geometry.json')
        result['decision'] = 'native_render_ready_for_visual_review' if measured['root_error_m']<=.002 and measured['min_image_margin']>0 and measured['min_z_m']>=-.03 else 'reject_native_render_geometry'
    a.result.write_bytes((json.dumps(result, indent=2)+'\n').encode())
    print(result['decision'])


if __name__=='__main__':
    main()
