"""Receipt-bound access to the consumed rendered P065 development cohort.

Only anonymous tapes enter feature construction. Anonymous event targets,
privileged actor credit and control predictions have distinct accessors.
Held-family folds are development folds, not fresh confirmation footage.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

from pipeline.passage.benchmark.settlement_trace import read_tape
from pipeline.passage.benchmark.track_audit_snapshot import read_snapshot
from pipeline.passage.training.source_binding import sha256_file


def bound_json(path, expected_sha256):
    path = Path(path)
    if sha256_file(path) != expected_sha256:
        raise ValueError("bound file differs: " + path.as_posix())
    return json.loads(path.read_bytes())


def unique_index(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        if k in result:
            raise ValueError("duplicate scene: " + str(k))
        result[k] = row
    return result


@dataclass(frozen=True)
class Scene:
    key: tuple[str, str]
    fold: int
    layout_sha256: str
    tape_path: Path
    tape_sha256: str
    targets: tuple[tuple[str, float], ...]

    def observations(self):
        return read_tape(self.tape_path, self.tape_sha256)


class ProductionCohort:
    def __init__(self, path, expected_sha256):
        manifest = bound_json(path, expected_sha256)
        if manifest["schema_version"] != 1 or manifest["scope"] != "consumed_synthetic_training":
            raise ValueError("unexpected cohort scope")
        self._rows = unique_index(manifest["rows"], lambda r: tuple(r["key"]))
        self.scenes = tuple(Scene(tuple(r["key"]), r["fold"], r["layout_sha256"],
                                  Path(r["tape_path"]), r["tape_sha256"],
                                  tuple((e["direction"], e["timestamp_ms"]) for e in r["targets"]))
                            for r in self._rows.values())
        validate_partition(self.scenes)

    def held_fold(self, fold):
        if fold not in range(4):
            raise ValueError("unknown held fold")
        return (tuple(s for s in self.scenes if s.fold != fold),
                tuple(s for s in self.scenes if s.fold == fold))

    def audit(self, scene):
        """Explicit synthetic-only supervision/diagnosis, not model inputs."""
        row = self._rows[scene.key]
        if scene.tape_sha256 != row["tape_sha256"]:
            raise ValueError("scene tape differs")
        return read_snapshot(Path(row["audit_path"]), scene.tape_path,
                             expected_sha256=row["audit_sha256"], binding=row["audit_binding"])[1]

    def control(self, scene):
        """Original settled payload, only for comparison/diagnosis."""
        row = self._rows[scene.key]
        result = bound_json(row["checkpoint_path"], row["checkpoint_sha256"])
        if tuple(result["binding"]["key"]) != scene.key or result["tape_sha256"] != scene.tape_sha256:
            raise ValueError("control provenance differs")
        return result

    def trace(self, scene):
        row = self._rows[scene.key]
        return bound_json(row["trace_path"], row["trace_sha256"])


def validate_partition(scenes):
    families, layouts = defaultdict(set), defaultdict(set)
    for s in scenes:
        if s.fold not in range(4) or any(d not in ("entry", "exit") for d, _ in s.targets):
            raise ValueError("invalid fold or event direction")
        families[s.key[0]].add(s.fold)
        layouts[s.layout_sha256].add(s.fold)
    if any(len(v) != 1 for v in (*families.values(), *layouts.values())):
        raise ValueError("family or layout crosses held folds")
    if (len(scenes) != 104 or len(families) != 40 or len(layouts) != 40
            or Counter(s.fold for s in scenes) != {f: 26 for f in range(4)}
            or Counter(s.fold for s in scenes for _ in s.targets) != {f: 40 for f in range(4)}):
        raise ValueError("cohort extent differs")


def build_manifest(*, plan, acquisition, capacity, controls, audits, traces):
    """Join accepted source metadata and artifact references once, not per fit.

    The caller verifies the parent receipts and their frozen raw result hashes.
    No source path is discovered by glob, and no validation scene is admitted.
    """
    scene_key = lambda r: (r["group"], r["arm"])
    plans = unique_index((r for r in plan["rows"] if r["split"] == "train"), scene_key)
    acquired = unique_index((r for r in acquisition["rows"] if r["split"] == "train"), scene_key)
    folds = unique_index(capacity["cases"], lambda r: tuple(r["key"]))
    controls = unique_index(controls, lambda r: tuple(r["binding"]["key"]))
    audits = unique_index(audits, lambda r: tuple(r["key"]))
    traces = unique_index(traces, lambda r: tuple(r["key"]))
    if not set(plans) == set(acquired) == set(folds) == set(controls) == set(audits) == set(traces):
        raise ValueError("source scene scope differs")
    rows = []
    for key in sorted(plans):
        p, a, c, u, t = plans[key], acquired[key]["source"], controls[key], audits[key], traces[key]
        b = u["binding"]
        if not (p["events"] == c["truth"] == t["truth"]
                and a["spec_sha256"] == p["spec_sha256"] == b["spec_sha256"]
                and a["source_sha256"] == c["binding"]["source_sha256"] == b["source_sha256"]
                and c["tape_sha256"] == b["tape_sha256"] == t["tape_sha256"]
                and c["tape_path"] == u["tape_path"]):
            raise ValueError("scene lineage differs: " + str(key))
        rows.append(dict(key=list(key), fold=folds[key]["fold"], layout_sha256=p["layout_sha256"],
                         targets=[dict(direction=e["direction"], timestamp_ms=e["timestamp_ms"]) for e in p["events"]],
                         tape_path=c["tape_path"], tape_sha256=c["tape_sha256"],
                         checkpoint_path=c["checkpoint_path"], checkpoint_sha256=c["checkpoint_sha256"],
                         audit_path=u["snapshot_path"], audit_sha256=u["snapshot_sha256"], audit_binding=b,
                         trace_path=t["trace_path"], trace_sha256=t["trace_sha256"]))
    return dict(schema_version=1, scope="consumed_synthetic_training", rows=rows)
