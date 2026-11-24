"""Cache exact, label-free observation partitions for repeated grouping audits."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Callable

from pipeline.passage.training.source_binding import sha256_file

CACHE = Path(__file__).resolve().parent / "output/mask-partitions"


def validate_partition(data: dict, groups: list[list[int]]) -> None:
    """Require every observation once, in chronological same-camera groups."""
    frames = [(r["role"], float(r["timestamp_ms"]))
              for i, r in enumerate(data["rows"])
              for _ in range(int(data["offsets"][i+1]-data["offsets"][i]))]
    if len(frames) != len(data["masks"]):
        raise ValueError("observation frame coverage mismatch")
    if not isinstance(groups, list) or any(
            not isinstance(g, list) or not g or any(type(i) is not int for i in g)
            for g in groups):
        raise ValueError("invalid group indices")
    if sorted(i for g in groups for i in g) != list(range(len(frames))):
        raise ValueError("groups must partition all observations")
    for group in groups:
        role = frames[group[0]][0]
        times = [frames[i][1] for i in group]
        if any(frames[i][0] != role for i in group):
            raise ValueError("group crosses camera boundary")
        if any(a >= b for a, b in zip(times, times[1:])):
            raise ValueError("group timestamps must strictly increase")


def partition(data: dict, observation_path: Path, expected_observation: str,
              algorithm: dict, build: Callable[[dict], list[list[int]]],
              cache: Path = CACHE) -> tuple[list[list[int]], bool, Path]:
    """Use verified observation data; bind original cache bytes and algorithm.

    The caller must pass data from the verified observation loader and bind the
    algorithm source, parameters and dependency versions. No actor credit is
    required or stored. A malformed cache fails closed rather than regenerating.
    """
    if sha256_file(observation_path) != expected_observation:
        raise ValueError("observation cache binding mismatch")
    frame_metadata = [[r["role"], r["source_frame"], float(r["timestamp_ms"])]
                      for r in data["rows"]]
    binding = dict(observation_sha256=expected_observation, algorithm=algorithm,
                   frames=frame_metadata, offsets=data["offsets"].tolist(),
                   producer_sha256=sha256_file(Path(__file__)))
    canonical = json.dumps(binding, sort_keys=True, separators=(",", ":"), allow_nan=False)
    path = cache / (hashlib.sha256(canonical.encode()).hexdigest() + ".json")
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["binding"] != binding:
            raise ValueError("partition cache binding mismatch")
        groups = payload["groups"]
        validate_partition(data, groups)
        return groups, True, path
    groups = build(data)
    validate_partition(data, groups)
    cache.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(suffix=".json", dir=cache)
    os.close(fd)
    try:
        Path(temp).write_text(json.dumps(dict(binding=binding, groups=groups),
                                        separators=(",", ":"), allow_nan=False), encoding="utf-8")
        payload = json.loads(Path(temp).read_text(encoding="utf-8"))
        if payload["groups"] != groups or payload["binding"] != binding:
            raise ValueError("partition round-trip mismatch")
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)
    return groups, False, path
