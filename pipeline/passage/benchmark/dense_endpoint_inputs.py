"""Track-free native-frame mask sets and separately constructed count targets."""
from __future__ import annotations

import torch

from pipeline.passage.benchmark.mask_state_rows import observation_rows


def frame_inputs(data: dict) -> dict:
    """Pack all mask features in frame order; retain empty frames and clocks.

    Offsets refer to the original mask indices. No identity, group or target
    enters this function. The final feature is detector confidence.
    """
    rows = observation_rows(data)
    frames = data["rows"]
    offsets = torch.as_tensor(data["offsets"], dtype=torch.long)
    if (len(offsets) != len(frames) + 1 or offsets[0] != 0
            or offsets[-1] != len(rows) or (offsets.diff() < 0).any()):
        raise ValueError("invalid frame offsets")
    roles = [f["role"] for f in frames]
    times = torch.tensor([f["timestamp_ms"] for f in frames], dtype=torch.float64)
    if set(roles) - {"inside", "outside"} or not torch.isfinite(times).all():
        raise ValueError("invalid camera frame metadata")
    for role in ("inside", "outside"):
        selected = times[torch.tensor([r == role for r in roles], dtype=torch.bool)]
        if (selected.diff() <= 0).any():
            raise ValueError("camera timestamps must increase")
    features = (torch.stack([torch.cat((r["features"], torch.tensor([r["confidence"]])))
                             for r in rows]) if rows else torch.empty((0, 19)))
    return dict(features=features, offsets=offsets, timestamps_ms=times, roles=roles)


def frame_targets(inputs: dict, evidence: dict) -> torch.Tensor:
    """Convert bound endpoint rows to integer native-frame approach/departure counts."""
    offsets = inputs["offsets"]
    times = inputs["timestamps_ms"]
    roles = inputs["roles"]
    frame_of = torch.repeat_interleave(torch.arange(len(roles)), offsets.diff())
    targets = torch.zeros((len(roles), 2), dtype=torch.long)
    used = set()
    owners = set()
    for endpoint in evidence["targets"]:
        role, actor, label = (endpoint[k] for k in ("role", "actor", "label"))
        indices = endpoint["indices"]
        key = (role, actor)
        if (label not in (1, 2) or not indices or key in owners
                or endpoint["owner_index"] not in indices
                or len(set(indices)) != len(indices)
                or any(type(i) is not int or not 0 <= i < len(frame_of) or i in used
                       for i in indices)):
            raise ValueError("invalid endpoint mask membership")
        f = int(frame_of[indices[0]])
        if (roles[f] != role or float(times[f]) != endpoint["time"]
                or any(int(frame_of[i]) != f for i in indices)):
            raise ValueError("endpoint masks do not share the bound frame")
        targets[f, label - 1] += 1
        used.update(indices)
        owners.add(key)
    if int(targets.sum()) != len(evidence["targets"]):
        raise ValueError("endpoint mass mismatch")
    return targets


def pad_camera(inputs: dict, role: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return camera-native [frame, mask, feature] and validity, with no truncation."""
    if role not in ("inside", "outside"):
        raise ValueError("invalid camera role")
    indices = [i for i, r in enumerate(inputs["roles"]) if r == role]
    offsets = inputs["offsets"]
    features = inputs["features"]
    width = max((int(offsets[i+1] - offsets[i]) for i in indices), default=0)
    padded = features.new_zeros((len(indices), width, features.shape[-1]))
    valid = torch.zeros((len(indices), width), dtype=torch.bool)
    for k, i in enumerate(indices):
        x = features[offsets[i]:offsets[i+1]]
        padded[k, :len(x)] = x
        valid[k, :len(x)] = True
    return padded, valid, inputs["timestamps_ms"][indices]
