"""Capture material foot vertices during the exact native mesh evaluation."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import newbee_mesh_worker as worker


def run(spec):
    original = worker.mesh_vertices
    rows = {side: [] for side in "lr"}
    ids = {}

    def capture(objects):
        vertices = original(objects)
        if not ids:
            mesh, = objects
            names = {g.index: g.name for g in mesh.vertex_groups}
            for side in "lr":
                ids[side] = np.array([v.index for v in mesh.data.vertices
                    if sum(g.weight for g in v.groups if names[g.group] in
                           (f"foot_{side}", f"ball_{side}", f"ball_leaf_{side}")) > .5])
            if not all(len(v) for v in ids.values()):
                raise ValueError("missing foot material vertices")
        for side in "lr":
            rows[side].append(vertices[ids[side]])
        return vertices

    worker.mesh_vertices = capture
    try:
        worker.run(spec)
    finally:
        worker.mesh_vertices = original
    np.savez_compressed(spec["foot_result"], **{s: np.stack(v) for s,v in rows.items()})


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[sys.argv.index("--")+1]).read_bytes()))
