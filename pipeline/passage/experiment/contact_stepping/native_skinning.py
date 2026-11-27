"""Prepared sparse linear blend skinning for repeated native rig evaluation.

Historical receipt-bound reference code remains unchanged. This computes the
same material vertices, with bind-local weighted coordinates prepared once.
"""
import numpy as np

from pipeline.passage.experiment.contact_stepping.style_material_contact import contact_metrics


class NativeSkinning:
    def __init__(self, rig):
        points = np.asarray(rig["points"], dtype=np.float64)
        indices = np.asarray(rig["indices"])
        weights = np.asarray(rig["weights"], dtype=np.float64)
        bind = np.asarray(rig["bind"], dtype=np.float64)
        if (points.ndim != 2 or points.shape[1] != 3
                or indices.shape != weights.shape or indices.ndim != 2
                or len(indices) != len(points) or bind.shape[1:] != (4, 4)
                or not np.issubdtype(indices.dtype, np.integer)
                or (indices < 0).any() or (indices >= len(bind)).any()
                or not np.isfinite(points).all() or not np.isfinite(bind).all()
                or not np.isfinite(weights).all() or (weights < 0).any()
                or not np.allclose(weights.sum(1), 1, atol=1e-5)):
            raise ValueError("invalid native skinning rig")
        self.vertex_count = len(points)
        self.joint_count = len(bind)
        homogeneous = np.column_stack((points, np.ones(len(points))))
        inverse = np.linalg.inv(bind)
        self.groups = []
        for j in range(self.joint_count):
            # Sum repeated influences of the same joint before computing a
            # unique per-vertex scatter index. Zero-weight slots cost nothing.
            weight = np.sum(np.where(indices == j, weights, 0), axis=1)
            ids = np.flatnonzero(weight)
            if len(ids):
                local = (homogeneous[ids] @ inverse[j].T) * weight[ids, None]
                self.groups.append((j, ids, local))

    def frame(self, world):
        world = np.asarray(world, dtype=np.float64)
        if world.shape != (self.joint_count, 4, 4) or not np.isfinite(world).all():
            raise ValueError("invalid native world transforms")
        out = np.zeros((self.vertex_count, 3), dtype=np.float64)
        for j, ids, local in self.groups:
            out[ids] += local @ world[j, :3, :].T
        return out


def foot_masks(rig):
    names = rig["names"].tolist()
    return {
        side: (np.isin(rig["indices"], [names.index(side+n) for n in ("Foot", "ToeBase")])
               * rig["weights"]).sum(1) > .5
        for side in ("Left", "Right")
    }


def audit(skinning, worlds, clock, masks, *, idle=False):
    """Retain only floor extrema and foot material, not the full mesh history.

    Use the existing contact gate unchanged. The retained foot arrays scale
    with clip length; callers should audit one independent motion at a time.
    """
    clock = np.asarray(clock, dtype=np.float64)
    if clock.ndim != 1 or len(clock) < 2 or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
        raise ValueError("invalid native audit clock")
    if set(masks) != {"Left", "Right"} or any(
        m.shape != (skinning.vertex_count,) or m.dtype != np.bool_ or not m.any() for m in masks.values()
    ):
        raise ValueError("invalid native foot material masks")
    floor = np.empty(len(clock))
    feet = {side: np.empty((len(clock), int(mask.sum()), 3)) for side, mask in masks.items()}
    count = 0
    for w in worlds:
        if count >= len(clock):
            raise ValueError("more poses than clock ticks")
        vertices = skinning.frame(w)
        floor[count] = vertices[:, 1].min()
        for side, mask in masks.items():
            # Native X,Y,Z to floor convention X,-Z,Y.
            feet[side][count] = vertices[mask][:, [0, 2, 1]] * [1, -1, 1]
        count += 1
    if count != len(clock):
        raise ValueError("fewer poses than clock ticks")
    return floor, contact_metrics(feet, clock, idle=idle)
