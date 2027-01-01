"""Native calls borrow live buffers without leaving cyclic ctypes owners."""
import ctypes
import gc
from pathlib import Path
from types import SimpleNamespace
import weakref

import numpy as np
import pytest


@pytest.fixture
def no_pointer_cycles():
    gc.collect()
    previous = gc.get_debug()
    start = len(gc.garbage)
    gc.set_debug(previous | gc.DEBUG_SAVEALL)
    try:
        yield
        gc.collect()
        assert not any(type(obj) is ctypes.c_void_p for obj in gc.garbage[start:])
    finally:
        gc.set_debug(previous)
        del gc.garbage[start:]
        gc.collect()


def test_geometry_keeps_coerced_inputs_and_outputs_alive_during_native_call(monkeypatch, no_pointer_cycles):
    from pipeline.recognition import native_pose_geometry as owner

    references = []
    contiguous = np.ascontiguousarray
    def prepare(values, dtype=None):
        array = contiguous(values, dtype=dtype)
        references.append(weakref.ref(array))
        return array
    monkeypatch.setattr(owner.np, "ascontiguousarray", prepare)
    def geometry(points, boxes, count, _width, _height, _conf, _eye, _nose, *outputs):
        gc.collect()
        assert all(ref() is not None for ref in references)
        assert points[0] == 3.0 and boxes[0] == 4
        for pointer, width in zip(outputs, (6, 6, 10, 4, 1, 1, 1), strict=True):
            for index in range(count * width):
                pointer[index] = 7
        return 0
    monkeypatch.setattr(owner, "_try_library", lambda: SimpleNamespace(npg_geometry=geometry))
    outputs = owner.solve_pose_geometry(
        np.full((2, 3, 3), 3, dtype=np.float64),
        np.full((2, 4), 4, dtype=np.int64),
        frame_width=1920, frame_height=1080, min_confidence=.3,
        min_eye_ratio=.01, max_nose_ratio=None,
    )
    assert outputs is not None
    assert all(np.all(array == 7) for array in outputs)
    assert all(ref() is None for ref in references)


def test_yuyv_calls_borrow_input_and_destination_until_synchronous_return(monkeypatch, no_pointer_cycles):
    from pipeline.cameras import native_yuyv as owner

    frame = np.full((1080, 1920, 2), 8, dtype=np.uint8)
    reference = weakref.ref(frame)
    def convert(source, _source_stride, destination, _destination_stride):
        gc.collect()
        assert reference() is not None and source[0] == 8
        destination[0] = 17
        return 0
    monkeypatch.setattr(owner, "_try_library", lambda: SimpleNamespace(
        nyuv_prepare_detector_1080p_640=convert,
        nyuv_prepare_recording_1080p_960x540=convert,
    ))
    prepared = owner.prepare_detector_frame_native(frame, 640)
    destination = np.empty((540, 960, 3), dtype=np.uint8)
    recorded = owner.prepare_recording_frame_native(frame, dst=destination)
    assert prepared is not None and prepared.flat[0] == 17
    assert recorded is destination and recorded.flat[0] == 17


def test_tracker_borrows_rows_and_state_buffers_without_pointer_cycles(monkeypatch, no_pointer_cycles):
    from pipeline.tracking import native_tracktrack as owner

    def update(_handle, rows, count, output, _capacity):
        gc.collect()
        assert count == 1 and rows[0] == 3.0
        output[0] = 9.0
        return 1
    def tracked(_handle, ids, activated, associations, _capacity):
        gc.collect()
        ids[0], activated[0] = 42, 1
        associations[0], associations[1], associations[2], associations[3] = 2, .25, -.125, 0
        return 1
    def filtering(rows, count, *_args):
        gc.collect()
        assert count == 1 and rows[0] == 3.0
        return 0
    dll = SimpleNamespace(
        tt_create=lambda _config: 1, tt_destroy=lambda _handle: None,
        tt_update=update, tt_copy_tracked_state=tracked,
        tt_copy_lost_ids=lambda *_: 0, tt_filter_detector_rows=filtering,
    )
    monkeypatch.setattr(owner, "_load_library", lambda: (dll, Path("unused")))
    tracker = owner.NativeTrackTrack(SimpleNamespace(
        tracker_type="tracktrack", with_reid=False, gmc_method="none",
        track_high_thresh=.4, track_low_thresh=.1, new_track_thresh=.5,
        track_buffer=30, match_thresh=.67,
    ))
    rows = np.full((1, 6), 3, dtype=np.float64)
    filtered = owner.NativeDetectorRowFilter().filter(
        rows, confidence=.1, person_confidence=.4, person_iou=.5,
    )
    result = tracker.update(rows)
    assert result.shape == (1, 8) and result[0, 0] == 9.0
    assert tracker.tracked_stracks == (owner.NativeTrackState(42, True, "main", .25, -.125, False),)
    assert all(values.shape == (0, 6) for values in filtered)
    tracker.close()


def test_appearance_keeps_frame_and_box_buffers_alive_without_pointer_cycles(monkeypatch, no_pointer_cycles):
    from pipeline.runtime import native_appearance as owner

    frame = np.full((64, 64, 3), 120, dtype=np.uint8)
    frame_ref = weakref.ref(frame)
    def extract(frame_p, _h, _w, _stride, boxes_p, std_p, n_boxes, out_med, out_std):
        gc.collect()
        assert frame_ref() is not None and frame_p[0] == 120
        assert n_boxes == 2 and boxes_p[0] == 4 and std_p[0] == 1
        for idx in range(n_boxes):
            out_med[idx * 3 + 0] = 50
            out_med[idx * 3 + 1] = 128
            out_med[idx * 3 + 2] = 128
            out_std[idx * 3 + 0] = 4
            out_std[idx * 3 + 1] = 5
            out_std[idx * 3 + 2] = 6
        return 0
    monkeypatch.setattr(owner, "_try_library", lambda: SimpleNamespace(na_extract_lab_batch=extract))
    result = owner.extract_lab_stats_batch(
        frame,
        np.array([[4, 4, 24, 24], [24, 24, 44, 44]], dtype=np.int32),
        np.array([1, 0], dtype=np.uint8),
    )
    assert result is not None
    med, std = result
    assert med.shape == (2, 3) and int(med[0, 0]) == 50
    assert std.shape == (2, 3) and int(std[0, 0]) == 4


def test_overlay_keeps_canvas_and_pose_buffers_alive_without_pointer_cycles(monkeypatch, no_pointer_cycles):
    from pipeline.preview import native_overlay as owner

    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame_ref = weakref.ref(frame)
    def draw(frame_p, _h, _w, _stride, n_items, boxes_p, colors_p, _sb, offsets_p, kpts_p, _sp, _scale):
        gc.collect()
        assert frame_ref() is not None
        assert n_items == 1 and boxes_p[0] == 2 and colors_p[0] == 70
        assert offsets_p[0] == 0 and offsets_p[1] == 1 and kpts_p[0] == 10.0
        frame_p[0] = 99
        return 0
    monkeypatch.setattr(owner, "_try_library", lambda: SimpleNamespace(nov_draw_poses_and_boxes=draw))
    ok = owner.draw_poses_and_boxes_native(
        frame,
        boxes=[(2, 3, 20, 30)],
        box_colors=[(70, 220, 120)],
        pose_offsets=[0, 1],
        pose_kpts=[(10.0, 20.0, 0.9)],
        show_boxes=True,
        show_pose=True,
        scale=0.5,
    )
    assert ok is True
    assert int(frame[0, 0, 0]) == 99
