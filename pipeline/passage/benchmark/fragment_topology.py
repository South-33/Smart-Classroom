"""Synthetic-only feasibility audit of nonoverlapping fragment chains.

Actor credit is audit truth, never an association input. Coverage counts rows,
not crossings. A chain cannot repair mixed fragments or split repeated visits.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from pipeline.passage.training.source_binding import sha256_file


def audit_group(spans: list[tuple[int, int, int]], horizons: tuple[int, ...]) -> dict:
    """Each span is (first source frame, last source frame, observation count)."""
    if not spans or any(a < 0 or b < a or not 0 < n <= b - a + 1 for a, b, n in spans):
        raise ValueError("invalid fragment spans")
    if any(h < 1 for h in horizons) or len(set(horizons)) != len(horizons):
        raise ValueError("horizons must be distinct positive frame offsets")
    ordered = sorted(spans, key=lambda x: (x[1], x[0]))
    best = {}
    for horizon in (*horizons, None):
        ends = []
        for start, end, count in ordered:
            weight = count + max((value for last, value in ends
                                  if 0 < start - last and (horizon is None or start - last <= horizon)),
                                 default=0)
            ends.append((end, weight))
        best[str(horizon) if horizon is not None else "any"] = max(v for _, v in ends)
    gaps = Counter()
    for i, (_, end, _) in enumerate(ordered):
        for start, _, _ in ordered[i + 1:]:
            gaps[str(start - end) if start > end else "overlap"] += 1
    return {"fragments": len(spans), "rows": sum(n for _, _, n in spans),
            "single_best": max(n for _, _, n in spans), "chain_best": best,
            "pair_gaps": dict(gaps)}


def source_index(times: list[tuple[float, int]], timestamp: float) -> int:
    if not times or not math.isfinite(timestamp):
        raise ValueError("missing or invalid source time")
    delta, index = min((abs(t - timestamp), frame) for t, frame in times)
    if delta >= .1:
        raise ValueError(f"timestamp {timestamp} does not match a source frame")
    return index


def audit_cache(cache: Path, render_root: Path, receipt: Path, horizons: tuple[int, ...],
                *, minimum_share: float = .98) -> dict:
    import torch

    if not 0 < minimum_share <= 1:
        raise ValueError("invalid minimum actor share")
    expected_rows = json.loads(receipt.read_text(encoding="utf-8"))["rows"]
    expected = {r["scene"]: r["source_sha256"] for r in expected_rows}
    files = sorted(cache.glob("scene-*.pt"))
    if not files or len(files) != len(expected) or len(expected) != len(expected_rows):
        raise ValueError("cache and receipt scene counts differ")
    scenes = []
    seen = set()
    for file in files:
        digest = sha256_file(file)
        if digest not in expected.values():
            raise ValueError(f"unbound cache: {file}")
        data = torch.load(file, map_location="cpu", weights_only=True)
        scene = data["scene"]
        if scene in seen or expected.get(scene) != digest:
            raise ValueError(f"scene binding mismatch: {scene}")
        seen.add(scene)
        manifest = render_root / scene / "render-manifest.json"
        manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
        times = defaultdict(list)
        for row in manifest_data["images"]:
            times[row["role"]].append((float(row["timestamp_ms"]), int(row["source_frame"])))
        groups = defaultdict(list)
        unknown_rows = 0
        for track in data["tracks"]:
            ts = track["timestamps_ms"].tolist()
            if not ts:
                continue
            credit = track["actor_id"].split(":")
            if len(credit) != 3 or credit[0] != "audit" or not minimum_share <= float(credit[-1]) <= 1:
                unknown_rows += len(ts)
                continue
            role = track["role"]
            indices = [source_index(times[role], t) for t in ts]
            if indices != sorted(set(indices)):
                raise ValueError(f"non-increasing observation frames: {scene}/{role}")
            groups[(role, credit[1])].append((indices[0], indices[-1], len(indices)))
        scenes.append({"scene": scene, "cache_sha256": digest,
                       "manifest_sha256": sha256_file(manifest), "unknown_rows": unknown_rows,
                       "groups": [{"role": role, "audit_actor": actor,
                                   **audit_group(spans, horizons)}
                                  for (role, actor), spans in sorted(groups.items())]})
    groups = [group for scene in scenes for group in scene["groups"]]
    total_rows = sum(g["rows"] for g in groups)
    single = sum(g["single_best"] for g in groups)
    chains = {key: sum(g["chain_best"][key] for g in groups) for key in (*map(str, horizons), "any")}
    gaps = Counter()
    for group in groups:
        gaps.update(group["pair_gaps"])
    return {"scope": "synthetic actor-credit diagnostic; not settled event accuracy",
            "receipt_sha256": sha256_file(receipt), "minimum_share": minimum_share,
            "scenes": scenes, "summary": {"actor_roles": len(groups), "credited_rows": total_rows,
            "unknown_rows": sum(s["unknown_rows"] for s in scenes), "single_best": single,
            "chain_best": chains, "pair_gaps": dict(gaps),
            "coverage_gain": {k: (v - single) / total_rows if total_rows else None for k, v in chains.items()}}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--render-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True, help="Receipt binding scene names to source_sha256 cache hashes")
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 5, 10])
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = audit_cache(args.cache, args.render_root, args.receipt, tuple(args.horizons))
    if args.report:
        args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
