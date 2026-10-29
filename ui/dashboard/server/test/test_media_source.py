from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ui.dashboard.server.media_source import SharedPreviewSource
from ui.dashboard.server.media_ipc import media_demand_active, media_consumer_active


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
