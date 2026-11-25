"""Source-only preflight for a native-clock turn, not an association fit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from shapely.geometry import LineString

from pipeline.passage.training.crowd_motion import walkable_floor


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
