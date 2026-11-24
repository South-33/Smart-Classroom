"""Read frozen synthetic endpoint evidence without reopening renderer sources.

Use only for consumed, hash-bound observations. Fresh source acquisition still
uses mask_observations or mask_sidecar_observations.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from pipeline.passage.benchmark.mask_observations import read_cache
from pipeline.passage.benchmark.mask_partitions import validate_partition
from pipeline.passage.benchmark.mask_state_rows import observation_rows, runtime_tracks
from pipeline.passage.training.source_binding import sha256_file


def read_bound_json(path: Path, expected: str) -> dict:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"evidence binding mismatch: {path.name}")
    return json.loads(raw)


def frozen_observations(observation: Path, expected_observation: str,
                        partition: Path, expected_partition: str) -> tuple[dict, list[list[int]]]:
    """Load exact historical mask bytes and frame metadata from bound evidence."""
    saved = read_bound_json(partition, expected_partition)
    binding = saved["binding"]
    if (binding["observation_sha256"] != expected_observation
            or sha256_file(observation) != expected_observation):
        raise ValueError("observation binding mismatch")
    rows = [dict(role=role, source_frame=frame, timestamp_ms=time)
            for role, frame, time in binding["frames"]]
    with np.load(observation, allow_pickle=False) as f:
        observation_binding = json.loads(str(f["binding"].item()))
    data = read_cache(observation, observation_binding, rows)
    if data["offsets"].tolist() != binding["offsets"]:
        raise ValueError("partition offsets differ from observations")
    groups = saved["groups"]
    validate_partition(data, groups)
    return data, groups


def pure_fragment_inputs(data: dict, runtime_groups: list[list[int]],
                         evidence: dict) -> tuple[list[dict], list[int]]:
    """Return local fragment features and separate endpoint-class targets.

    Pure split groups are an oracle diagnostic, not a runtime grouping method.
    Class 0 is no owned endpoint; classes 1/2 are approach/departure ownership.
    No actor IDs, owner indices or truth labels enter the input tracks.
    """
    if evidence["arms"]["runtime"]["groups"] != runtime_groups:
        raise ValueError("runtime partition differs from endpoint evidence")
    arm = evidence["arms"]["oracle_split"]
    groups = arm["groups"]
    validate_partition(data, groups)
    credits = evidence["credits"]
    if len(credits) != len(data["masks"]):
        raise ValueError("credit coverage mismatch")
    owner = {i: n for n, group in enumerate(runtime_groups) for i in group}
    rows = observation_rows(data)
    for group in groups:
        if len({owner[i] for i in group}) != 1:
            raise ValueError("pure split joins separate runtime groups")
        if len({a if share >= .5 else None for i in group
                for a, share in [credits[i]]}) != 1:
            raise ValueError("split group is not pure at frozen credit threshold")
    targets = [0] * len(groups)
    seen = set()
    for key, items in arm["owner_targets"].items():
        n = int(key)
        if not 0 <= n < len(groups) or len(items) != 1:
            raise ValueError("invalid pure fragment owner")
        (role, actor), label, index = items[0]
        if (label not in (1, 2) or index not in groups[n]
                or rows[index]["role"] != role
                or credits[index][0] != actor or credits[index][1] < .5
                or (role, actor) in seen):
            raise ValueError("inconsistent endpoint target")
        seen.add((role, actor))
        targets[n] = label
    return runtime_tracks(rows, groups), targets
