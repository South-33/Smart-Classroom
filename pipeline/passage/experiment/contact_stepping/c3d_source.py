"""Decode the two qualified C3D export formats without motion or event scoring.

Keep all scaled analog channels, native frame indices and declared plate
metadata. Plate-local wrench interpretation is deliberately a separate step.
Historical receipt-bound readers remain unchanged.
"""
from __future__ import annotations

from itertools import islice
from pathlib import Path
import sys

import numpy as np


def zero_based_extent(first, last, count, point_count, analog_count, data_start, file_bytes):
    """Validate exact float payload extent before trusting a zero-based clock."""
    first, last, count, point_count, analog_count, data_start, file_bytes = map(
        int, (first, last, count, point_count, analog_count, data_start, file_bytes))
    expected = (data_start - 1) * 512 + count * 4 * (point_count * 4 + analog_count)
    if first != 0 or last != count - 1 or count < 2 or expected != file_bytes:
        raise ValueError("incomplete zero-based native clock or payload")
    return count


def _strings(param):
    return [str(s).strip() for s in param.string_array]


def read_trial(path: Path, reader_path: Path, profile: str):
    """Return native samples in metres and declared analog units.

    `profile` must identify the known export, not an inferred motion class.
    `plate_channels` uses zero-based indices into `analog`, which has shape
    (native point frames, analog channels, native analog ticks per frame).
    `vertical_force` retains the recorded sign; no polarity is assumed.
    `origins` preserves the declared FORCE_PLATFORM:ORIGIN offsets in
    metres, not inferred world-space wrench origins.
    """
    if profile not in ("horst", "notre_dame"):
        raise ValueError("unknown C3D export profile")
    reader_path = reader_path.resolve()
    if str(reader_path) not in sys.path:
        sys.path.insert(0, str(reader_path))
    import c3d
    if c3d.__version__ != "0.6.0" or Path(c3d.__file__).resolve().parent.parent != reader_path:
        raise ValueError("unexpected C3D reader")
    with path.open("rb") as stream:
        r = c3d.Reader(stream)
        labels = [str(s).strip() for s in r.point_labels]
        analog_labels = [str(s).strip() for s in r.analog_labels]
        units = _strings(r.get("ANALOG:UNITS"))
        types = r.get("FORCE_PLATFORM:TYPE").int16_array
        channels = r.get("FORCE_PLATFORM:CHANNEL").int16_array.astype(int)
        corners = r.get("FORCE_PLATFORM:CORNERS").float_array.astype(float)
        origins = r.get("FORCE_PLATFORM:ORIGIN").float_array.astype(float)
        point_units = _strings(r.get("POINT:UNITS"))
        horst = profile == "horst"
        fps, plate_count, width, scale = (250, 2, 8, .001) if horst else (200, 6, 6, 1.)
        channel_count = plate_count * width
        ratio = 1000 // fps
        if ((r.point_rate, r.analog_rate) != (fps, 1000)
                or point_units != (["mm"] if horst else ["m"])
                or units != (["N"] * 16 if horst else (["N"] * 3 + ["N m"] * 3) * 6)
                or not np.array_equal(types, [3 if horst else 2] * plate_count)
                or channels.shape != (plate_count, width)
                or sorted(channels.ravel()) != list(range(1, channel_count + 1))
                or corners.shape != (plate_count, 4, 3)
                or origins.shape != (plate_count, 3)
                or not np.isfinite(corners).all() or not np.isfinite(origins).all()
                or not labels or len(labels) != len(set(labels))
                or len(analog_labels) != channel_count
                or len(set(analog_labels)) != channel_count):
            raise ValueError("unexpected native C3D schema")
        if horst:
            expected_frames = range(r.first_frame, r.last_frame + 1)
            rows = r.read_frames()
        else:
            h = r.header
            if (analog_labels != [f"{k}{i}" for i in range(1, 7)
                                  for k in ("Fx", "Fy", "Fz", "Mx", "My", "Mz")]
                    or not np.array_equal(channels, np.arange(1, 37).reshape(6, 6))
                    or r.point_scale != -1 or h.scale_factor != -1
                    or h.point_count != len(labels) or h.analog_count != 180
                    or h.analog_per_frame != 5 or r.get("POINT:DATA_START").uint16_value != h.data_block
                    or any(r.get(k) is not None for k in
                           ("TRIAL:ACTUAL_START_FIELD", "TRIAL:ACTUAL_END_FIELD", "POINT:LONG_FRAMES"))):
                raise ValueError("unexpected zero-based float payload schema")
            count = zero_based_extent(h.first_frame, h.last_frame,
                                      r.get("POINT:FRAMES").uint16_value,
                                      h.point_count, h.analog_count, h.data_block,
                                      path.stat().st_size)
            expected_frames = range(count)
            rows = islice(r.read_frames(), count)
        frames, points, analog = [], [], []
        for frame, p, a in rows:
            frames.append(frame)
            points.append(p.copy())
            analog.append(a.copy())
        if frames != list(expected_frames) or not frames or (
                not horst and stream.tell() != path.stat().st_size):
            raise ValueError("incomplete native clock")
    p, a = np.asarray(points, dtype=float), np.asarray(analog, dtype=float)
    if (p.shape != (len(frames), len(labels), 5)
            or a.shape != (len(frames), channel_count, ratio)
            or not np.isfinite(p).all() or not np.isfinite(a).all()
            or (p[:, :, 3] < 0).any()):
        raise ValueError("incomplete markers or analog samples")
    channels -= 1
    force = a[:, channels[:, 4:], :].sum(axis=2) if horst else a[:, channels[:, 2], :]
    # Match the historical mm conversion exactly for byte-for-byte parity.
    xyz = p[:, :, :3] / 1000 if horst else p[:, :, :3]
    if horst:
        corners = corners / 1000
    return dict(labels=labels, xyz=xyz, analog=a, analog_labels=analog_labels,
                analog_units=units, plate_channels=channels, plate_types=types,
                corners=corners, origins=origins * scale, vertical_force=force,
                first_frame=frames[0], last_frame=frames[-1], fps=fps, analog_hz=1000)


def stance_polarity(vertical_force):
    """Determine force sign from a protocol-declared instrumented stance only."""
    force = np.asarray(vertical_force, dtype=float)
    if force.ndim != 3 or not force.size or not np.isfinite(force).all():
        raise ValueError("invalid stance force array")
    total = force.sum(axis=1)
    sign = 1 if total.mean() > 0 else -1
    if sign * total.mean() <= 100 or (sign * total > 100).mean() < .95:
        raise ValueError("reference does not establish loaded stance force polarity")
    return sign
