"""Native camera pixels stay protected only while the recording worker needs them."""

from threading import Event

import cv2
import numpy as np
import pytest

from pipeline.production.cameras.frame_lease import FrameLease
from pipeline.production.recording import publish as publishing


@pytest.mark.parametrize("resize", [True, False])
def test_recorder_release_precedes_ipc_only_after_independent_pixels(tmp_path, monkeypatch, resize):
    rng = np.random.default_rng(714)
    backing = rng.integers(0, 256, (72, 128, 3), dtype=np.uint8)
    expected = (
        cv2.resize(backing, (64, 36), interpolation=cv2.INTER_AREA)
        if resize else backing.copy()
    )
    source = backing.view()
    released = Event()
    written = Event()
    release_count = []
    observed = {}

    def on_release():
        release_count.append(True)
        backing.fill(0)  # Simulate the camera reusing the freed native ring slot.
        released.set()

    lease = FrameLease(source, on_release)

    class CapturingWriter:
        def __init__(self, *_args, **_kwargs):
            pass

        def publish(self, frame, **kwargs):
            observed["released_before_ipc"] = released.is_set()
            observed["pixels"] = frame.copy()
            observed["metadata"] = kwargs["metadata"]
            written.set()

        def close(self):
            pass

    monkeypatch.setattr(publishing, "RecordingStreamWriter", CapturingWriter)
    (tmp_path / publishing.REQUEST_FILENAME).touch()
    publisher = publishing.RecordingPublisher(
        ("A",), ipc_dir=tmp_path,
        max_width=(64 if resize else 128),
        max_height=(36 if resize else 72),
    )
    publisher.start()
    try:
        publisher.submit(
            publishing.RecordingPublishItem(
                slot_id="A", frame_index=15, captured_at=10.,
                frame=source, source_frame_size=(128, 72), snapshots=(),
                lease=lease,
            )
        )
        assert written.wait(3.0)
        assert released.wait(3.0)
        assert observed["released_before_ipc"] is resize
        np.testing.assert_array_equal(observed["pixels"], expected)
        assert observed["metadata"]["source_frame_size"] == [128, 72]
        assert len(release_count) == 1
        assert publisher.error is None
    finally:
        publisher.close()


def test_recorder_releases_native_frame_once_if_ipc_write_fails(tmp_path, monkeypatch):
    released = Event()
    write_attempted = Event()
    releases = []

    def on_release():
        releases.append(True)
        released.set()

    class FailingWriter:
        def __init__(self, *_args, **_kwargs):
            pass

        def publish(self, frame, **kwargs):
            assert released.is_set()  # Downscaled pixels are already independent.
            write_attempted.set()
            raise OSError("simulated IPC failure")

        def close(self):
            pass

    monkeypatch.setattr(publishing, "RecordingStreamWriter", FailingWriter)
    (tmp_path / publishing.REQUEST_FILENAME).touch()
    frame = np.full((72, 128, 3), 70, np.uint8)
    lease = FrameLease(frame, on_release)
    publisher = publishing.RecordingPublisher(("A",), ipc_dir=tmp_path,
                                             max_width=64, max_height=36)
    publisher.start()
    try:
        publisher.submit(publishing.RecordingPublishItem(
            slot_id="A", frame_index=4, captured_at=10.0,
            frame=frame, source_frame_size=(128, 72), snapshots=(), lease=lease,
        ))
        assert write_attempted.wait(3.0)
        assert released.wait(3.0)
        assert len(releases) == 1
    finally:
        publisher.close()
