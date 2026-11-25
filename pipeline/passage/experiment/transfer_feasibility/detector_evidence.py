"""Read qualified pretracker evidence without another perception replay.

Frames contain only observed detector rows and the original camera clock.
The row ordinal within a frame is its unique detection resource; equal boxes
do not imply equal resources. Actor credit remains in the cohort audit.
"""
from dataclasses import dataclass

from pipeline.passage.experiment.transfer_feasibility.production_cohort import (
    ProductionCohort, bound_json, unique_index,
)
from pipeline.passage.training.runtime_tape import CameraSample


@dataclass(frozen=True)
class DetectorFrame:
    sample: CameraSample
    rows: tuple[dict, ...]


def align_frames(tape, timelines, raw):
    """Require exact clock and row parity, including empty processed ticks."""
    by_tick = {}
    flattened = []
    for role in ("inside", "outside"):
        for tick in timelines[role]:
            key = role, tick["frame_index"]
            if key in by_tick:
                raise ValueError("duplicate detector tick")
            rows = []
            for r in tick["candidates"]:
                if r["class_id"] != 0:
                    raise ValueError("unexpected non-person detection")
                rows.append(dict(camera_role=role, frame_index=key[1],
                                 bbox=list(r["bbox_px"]), confidence=r["confidence"]))
            by_tick[key] = tick["timestamp_ms"], tuple(rows)
            flattened.extend(rows)
    if flattened != raw:
        raise ValueError("detector row parity differs")
    frames = []
    for sample in tape.camera_samples:
        key = sample.camera_role, sample.frame_index
        value = by_tick.pop(key, None)
        if value is None or value[0] != sample.timestamp_ms:
            raise ValueError("detector and tape clocks differ")
        frames.append(DetectorFrame(sample, value[1]))
    if by_tick:
        raise ValueError("extra detector ticks")
    return tuple(frames)


class DetectorEvidence:
    """Extension of the consumed cohort, bound to a completed acquisition.

    Pass historical hashes from the accepted receipt, not freshly computed
    hashes of local inputs. The verified result embeds every checkpoint.
    """
    def __init__(self, freeze_path, freeze_sha256, result_sha256):
        freeze = bound_json(freeze_path, freeze_sha256)
        result = bound_json(freeze["result_path"], result_sha256)
        if result["freeze_sha256"] != freeze_sha256 or result["bindings"] != freeze["bindings"]:
            raise ValueError("acquisition freeze differs")
        self.cohort = ProductionCohort(freeze["manifest"], freeze["manifest_sha256"])
        manifest = bound_json(freeze["manifest"], freeze["manifest_sha256"])
        rows = unique_index(manifest["rows"], lambda r: tuple(r["key"]))
        cases = unique_index(result["cases"], lambda c: tuple(c["binding"]["key"]))
        if set(cases) != {tuple(k) for k in freeze["keys"]} or not set(cases) <= set(rows):
            raise ValueError("detector acquisition scope differs")
        self.scenes = tuple(s for s in self.cohort.scenes if s.key in cases)
        self._inputs = {}
        for key, case in cases.items():
            b = case["binding"]
            row = rows[key]
            if (b["freeze_sha256"] != freeze_sha256 or b["tape_sha256"] != row["tape_sha256"]
                    or b["source_sha256"] != row["audit_binding"]["source_sha256"]):
                raise ValueError("detector scene provenance differs")
            self._inputs[key] = (row["tape_sha256"], case["raw"], {
                role: case["stats"]["roles"][role]["raw_detector_timeline"]
                for role in ("inside", "outside")})

    def read(self, scene):
        """Return original anonymous tape and aligned detector frames only."""
        digest, raw, timelines = self._inputs[scene.key]
        if scene.tape_sha256 != digest:
            raise ValueError("scene tape differs")
        tape = scene.observations()
        return tape, align_frames(tape, timelines, raw)
