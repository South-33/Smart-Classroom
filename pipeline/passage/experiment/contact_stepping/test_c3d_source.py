import json
from itertools import islice
from pathlib import Path

import numpy as np
import pytest

from pipeline.passage.experiment.contact_stepping.c3d_source import (
    read_trial, stance_polarity, zero_based_extent,
)
from pipeline.passage.experiment.contact_stepping import native_walk_source, notre_dame_source
from pipeline.passage.training.source_binding import sha256_file


def test_zero_based_extent_uses_count_not_inclusive_end_and_never_overflows():
    assert zero_based_extent(0, 644, np.uint16(645), 49, 180, 12, 975712) == 645
    for last, size in ((645, 975712), (644, 975712-1504), (644, 975712+1504)):
        with pytest.raises(ValueError, match="incomplete"):
            zero_based_extent(0, last, np.uint16(645), 49, 180, 12, size)


def test_stance_polarity_requires_sustained_load():
    force = np.full((40, 2, 5), -300.)
    assert stance_polarity(force) == -1
    assert stance_polarity(-force) == 1
    for bad in (force * 0, np.full_like(force, np.nan), force[:0]):
        with pytest.raises(ValueError):
            stance_polarity(bad)
    force[:3] = 0
    with pytest.raises(ValueError, match="loaded stance"):
        stance_polarity(force)


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"


@pytest.mark.parametrize("profile,freeze_name,old_reader,calibration", [
    ("horst", "transfer-native-walk-source-v1-freeze-20261126.json",
     native_walk_source.read, "static.c3d"),
    ("notre_dame", "transfer-notre-dame-source-v4-freeze-20261126.json",
     notre_dame_source.read, "eyes_closed_1.c3d"),
])
def test_consumed_source_adapter_parity(profile, freeze_name, old_reader, calibration):
    """Actual adapters on historical input bytes; no geometry or result scores."""
    freeze = json.loads((RECEIPTS / freeze_name).read_bytes())
    files = freeze["bindings"]["files"]
    reader = ROOT / freeze["reader_path"]
    paths = {Path(p).name: ROOT / p for p in files if p.endswith(".c3d")}
    required = [*paths.values(), reader / "c3d/__init__.py", reader / "c3d/c3d.py"]
    if not all(p.is_file() for p in required):
        pytest.skip("consumed source fixture bytes are not installed in this clone")
    for p in required:
        assert sha256_file(p) == files[p.relative_to(ROOT).as_posix()]
    for name, path in paths.items():
        new = read_trial(path, reader, profile)
        old = old_reader(path, reader)
        assert new["labels"] == old["labels"]
        np.testing.assert_array_equal(new["xyz"], old["xyz"])
        np.testing.assert_array_equal(new["corners"], old["corners"])
        np.testing.assert_array_equal(
            new["vertical_force"] * (-1 if profile == "horst" else 1), old["force"])
        # Independent iteration verifies *all* channels including moments,
        # not just the old vertical-force projection.
        import c3d
        with path.open("rb") as stream:
            r = c3d.Reader(stream)
            assert new["analog_labels"] == [str(s).strip() for s in r.analog_labels]
            assert new["analog_units"] == [str(s).strip() for s in r.get("ANALOG:UNITS").string_array]
            np.testing.assert_array_equal(new["plate_channels"] + 1,
                                          r.get("FORCE_PLATFORM:CHANNEL").int16_array)
            np.testing.assert_array_equal(new["plate_types"], r.get("FORCE_PLATFORM:TYPE").int16_array)
            np.testing.assert_allclose(new["origins"], r.get("FORCE_PLATFORM:ORIGIN").float_array *
                                       (.001 if profile == "horst" else 1.), atol=1e-7, rtol=0)
            frames = []
            for i, (frame, _, a) in enumerate(islice(r.read_frames(), len(new["xyz"]))):
                frames.append(frame)
                np.testing.assert_array_equal(new["analog"][i], a)
            assert frames == list(range(new["first_frame"], new["last_frame"]+1))
        with pytest.raises(ValueError, match="unexpected native C3D schema"):
            read_trial(path, reader, "notre_dame" if profile == "horst" else "horst")
        if name == calibration:
            assert stance_polarity(new["vertical_force"]) == -1
        if profile == "notre_dame" and name == "static.c3d":
            with pytest.raises(ValueError, match="loaded stance"):
                stance_polarity(new["vertical_force"])
