from pathlib import Path
import io
import threading
import time
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from pipeline.preview.ipc import PreviewFrame
from pipeline.runtime.runtime_metrics import MetricSet, RollingRate
from ui.dashboard.server.media import RemotePreviewEncoder
from ui.dashboard.server.media_source import SharedPreviewSource
from ui.dashboard.server.media_ipc import media_demand_active, media_consumer_active
from ui.dashboard.server.video_encoder import CameraVideoEncoder, _quiet_shadows


class PreviewNoiseTests(unittest.TestCase):
    def test_dark_noise_is_reduced_without_bleeding_across_planes_or_bright_marks(self):
        rng = np.random.default_rng(0)
        frame = rng.integers(21, 56, (96, 96), dtype=np.uint8)
        frame[:64, 40] = 235
        frame[64:80] += 60
        frame[80:] += 125
        before = frame.copy()
        _quiet_shadows(frame, 64)
        self.assertTrue(np.all(frame[:64, 40] == 235))
        for y, x in ((slice(64), slice(30)), (slice(64, 80), slice(None)), (slice(80, 96), slice(None))):
            self.assertLess(frame[y, x].std(), before[y, x].std())
            self.assertAlmostEqual(frame[y, x].mean(), before[y, x].mean(), delta=1)

    def test_daylight_and_quiet_dark_frames_pass_through(self):
        rng = np.random.default_rng(1)
        for black in (False, True):
            frame = rng.integers(90, 200, (96, 96), dtype=np.uint8)
            if black:
                frame[:64] = 24
            before = frame.copy()
            _quiet_shadows(frame, 64)
            np.testing.assert_array_equal(frame, before)

    def test_non_multiple_of_eight_height_does_not_crash(self):
        rng = np.random.default_rng(2)
        frame = rng.integers(21, 56, (65, 64), dtype=np.uint8)
        _quiet_shadows(frame, 65)


class SharedVideoReadTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.source = SharedPreviewSource(ipc_dir=Path(self.directory.name), consumer="test")
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(self.source.close)

    def test_viewers_share_reads_until_the_poll_window_expires(self):
        ticks = [100_000_000]
        first, second = object(), object()
        reader = self.source._video_readers["A"]
        with patch("ui.dashboard.server.media_source.time.monotonic_ns", lambda: ticks[0]), patch.object(reader, "read", side_effect=[first, second]) as read:
            self.assertIs(self.source._read_video("A", reader, force=False), first)
            ticks[0] += 5_000_000
            self.assertIs(self.source._read_video("A", reader, force=False), first)
            self.assertEqual(read.call_count, 1)
            ticks[0] += 5_000_000
            self.assertIs(self.source._read_video("A", reader, force=False), second)
            self.assertEqual(read.call_count, 2)

    def test_forced_reads_do_not_reuse_a_cached_fragment(self):
        reader = self.source._video_readers["A"]
        first, second = object(), object()
        with patch("ui.dashboard.server.media_source.time.monotonic_ns", return_value=100_000_000), patch.object(reader, "read", side_effect=[first, second]) as read:
            self.assertIs(self.source._read_video("A", reader, force=False), first)
            self.assertIs(self.source._read_video("A", reader, force=True), second)
            self.assertEqual(read.call_count, 2)

    def test_camera_slots_do_not_share_cached_fragments(self):
        a, b = self.source._video_readers["A"], self.source._video_readers["B"]
        first, second = object(), object()
        with patch("ui.dashboard.server.media_source.time.monotonic_ns", return_value=100_000_000), patch.object(a, "read", return_value=first), patch.object(b, "read", return_value=second):
            self.assertIs(self.source._read_video("A", a, force=False), first)
            self.assertIs(self.source._read_video("B", b, force=False), second)

    def test_camera_demand_wakes_only_the_requested_encoder(self):
        self.source.request("A")
        self.assertTrue(media_demand_active(self.source.ipc_dir, "camera-a"))
        self.assertFalse(media_demand_active(self.source.ipc_dir, "camera-b"))
        self.assertFalse(media_demand_active(self.source.ipc_dir, "terminal"))
        self.source.request("B")
        self.assertTrue(media_demand_active(self.source.ipc_dir, "camera-a"))
        self.assertTrue(media_demand_active(self.source.ipc_dir, "camera-b"))
        self.source.request("TERMINAL")
        self.assertTrue(media_demand_active(self.source.ipc_dir, "terminal"))

    def test_shared_diagnostic_lease_is_independent_for_either_camera(self):
        shared = SharedPreviewSource(ipc_dir=self.source.ipc_dir, consumer="shared")
        self.addCleanup(shared.close)
        shared.request("B")
        self.assertTrue(media_consumer_active(self.source.ipc_dir, "camera-b", "shared"))
        self.assertFalse(media_consumer_active(self.source.ipc_dir, "camera-a", "shared"))
        self.assertFalse(media_consumer_active(self.source.ipc_dir, "camera-b", "test"))


class RemoteEncoderResilienceTests(unittest.TestCase):
    def test_video_encoder_closes_stderr_tempfile_when_popen_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            stop = threading.Event()
            encoder = CameraVideoEncoder(
                slot_id="A",
                ipc_dir=Path(directory),
                fps=15.0,
                bitrate_kbps=800,
                stop_event=stop,
                metrics=MetricSet(()),
                output_rate=RollingRate(),
                cpu_timing=False,
            )
            self.addCleanup(encoder.close)
            first = PreviewFrame(
                slot_id="A",
                sequence=2,
                frame_index=1,
                captured_at_ns=1,
                published_at_ns=1,
                frame=np.zeros((120, 160, 3), dtype=np.uint8),
            )
            created_files: list[io.BytesIO] = []

            def fake_temp():
                buf = io.BytesIO()
                created_files.append(buf)
                return buf

            with (
                patch.object(encoder, "_wait_first_frame", return_value=first),
                patch("ui.dashboard.server.video_encoder.tempfile.TemporaryFile", side_effect=fake_temp),
                patch("ui.dashboard.server.video_encoder.subprocess.Popen", side_effect=OSError("no ffmpeg")),
            ):
                with self.assertRaises(OSError):
                    encoder._run_session()
            self.assertEqual(len(created_files), 1)
            self.assertTrue(created_files[0].closed)

    def test_video_encoder_restarts_session_on_mid_session_dimension_change(self):
        with tempfile.TemporaryDirectory() as directory:
            stop = threading.Event()
            encoder = CameraVideoEncoder(
                slot_id="A",
                ipc_dir=Path(directory),
                fps=60.0,
                bitrate_kbps=800,
                stop_event=stop,
                metrics=MetricSet(()),
                output_rate=RollingRate(),
                cpu_timing=False,
            )
            self.addCleanup(encoder.close)
            first = PreviewFrame(
                slot_id="A",
                sequence=2,
                frame_index=1,
                captured_at_ns=1,
                published_at_ns=1,
                frame=np.zeros((120, 160, 3), dtype=np.uint8),
            )
            resized = PreviewFrame(
                slot_id="A",
                sequence=4,
                frame_index=2,
                captured_at_ns=2,
                published_at_ns=2,
                frame=np.zeros((240, 320, 3), dtype=np.uint8),
            )

            class _FakeProc:
                def __init__(self) -> None:
                    self.stdin = io.BytesIO()
                    self.stdout = io.BytesIO(b"")
                    self.killed = False

                def wait(self, timeout=None):
                    return 0

                def kill(self):
                    self.killed = True

            with (
                patch.object(encoder, "_wait_first_frame", return_value=first),
                patch.object(encoder.reader, "read", return_value=resized),
                patch("ui.dashboard.server.video_encoder.subprocess.Popen", return_value=_FakeProc()),
            ):
                encoder._run_session()
            self.assertIsNone(encoder.error)

    def test_remote_preview_encoder_close_wakes_status_thread_promptly(self):
        with tempfile.TemporaryDirectory() as directory:
            encoder = RemotePreviewEncoder(ipc_dir=Path(directory))
            encoder.start()
            time.sleep(0.05)
            started = time.monotonic()
            encoder.close()
            self.assertLess(time.monotonic() - started, 0.5)
