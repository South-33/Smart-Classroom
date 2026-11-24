"""Native-tick evaluated surface checks for explicit static obstacle boxes.

Run in Blender. Counts are triangle intersections and interior vertices, not
penetration depth, containment of obstacles, or continuous-time clearance.
"""
import numpy as np
from mathutils.bvhtree import BVHTree


def mesh_tree(vertices, triangles):
    return BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)


def obstacle_trees(obstacles):
    boxes = []
    for obstacle in obstacles:
        lo = np.asarray(obstacle['min_m'], dtype=float)
        hi = np.asarray(obstacle['max_m'], dtype=float)
        if lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all() or np.any(lo >= hi):
            raise ValueError('invalid obstacle box')
        vertices = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        boxes.append((obstacle['id'], lo, hi, BVHTree.FromPolygons(vertices, faces)))
    return boxes


def scenery_overlaps(vertices, actor_tree, boxes):
    """Check one actor pose against prebuilt boxes, retaining evidence counts."""
    pmin, pmax = vertices.min(axis=0), vertices.max(axis=0)
    rows = []
    for name, lo, hi, tree in boxes:
        if np.any(pmax < lo) or np.any(pmin > hi):
            continue
        pairs = len(actor_tree.overlap(tree))
        inside = int(np.sum(np.all((vertices > lo) & (vertices < hi), axis=1)))
        if pairs or inside:
            rows.append(dict(obstacle=name, triangle_pairs=pairs, interior_vertices=inside))
    return rows
