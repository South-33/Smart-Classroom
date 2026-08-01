"""tools/record_dual_camera.py

Dual-camera raw video recorder for SmartCampus dataset collection.
Engine-free — stop smartcampus-engine.service before running this.

Applies explicit dataset-capture UVC baselines via v4l2-ctl, then lets
you adjust exposure and gain per camera. Each stream is encoded independently
with monotonic capture timestamps so variable camera cadence can be aligned
without blocking capture or growing memory.

Usage:
    python tools/record_dual_camera.py
    python tools/record_dual_camera.py --output output/dataset_recordings
"""

from __future__ import annotations

import argparse
import bisect
from dataclasses import dataclass
import json
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

# ── Defaults ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[1]

# Camera device indices on the Jetson
CAM_A_INDEX = 0   # ELP 16MP USB (MJPEG, inside)
CAM_B_INDEX = 2   # Arducam B0497 (YUYV, outside)

# Dataset-capture baselines. Adaptive exposure is intentionally inactive so the
# operator can sweep controls without production policy correcting them.
CAM_A_DEFAULTS = {
    "auto_exposure":          1,    # 1 = manual mode
    "exposure_time_absolute": 150,
    "gain":                   85,
    "saturation":             100,
    "backlight_compensation": 0,
    "exposure_dynamic_framerate": 0,
}
CAM_B_DEFAULTS = {
    "auto_exposure":          1,    # 1 = manual mode
    "exposure_time_absolute": 15,
    "gain":                   100,
    "backlight_compensation": 0,
    "power_line_frequency":   1,
}

# UVC control ranges for sliders
CAM_A_RANGES = {
    "exposure_time_absolute": (1, 5000, 1),
    "gain":                   (0, 100, 1),
}
CAM_B_RANGES = {
    "exposure_time_absolute": (5, 10000, 1),   # Full hardware range 5..10000
    "gain":                   (100, 20000, 100),
}

FRAME_W = 1920
FRAME_H = 1080
TARGET_FPS = 30.0
PREVIEW_W = 640
PREVIEW_H = 360
QUEUE_MAX = 3   # bounded; captures run ahead of display at most this many frames
# A decoded 1080p BGR frame is about 6 MiB. Twelve slots per camera absorb short
# encoder stalls while keeping the recorder below roughly 150 MiB of queue memory.
RECORD_QUEUE_MAX = 12

OUTPUT_DIR = REPO_ROOT / "output" / "dataset_recordings"


@dataclass(frozen=True, slots=True)
class CapturedFrame:
    sequence: int
    captured_at_ns: int
    frame: np.ndarray


# ── v4l2-ctl helpers ──────────────────────────────────────────────────────────

def v4l2_set(device_index: int, controls: dict[str, int]) -> str | None:
    """Apply a dict of UVC controls via v4l2-ctl. Returns error string or None."""
    ctrl_str = ",".join(f"{k}={v}" for k, v in controls.items())
    try:
        result = subprocess.run(
            ["v4l2-ctl", f"-d", f"/dev/video{device_index}", f"--set-ctrl={ctrl_str}"],
            capture_output=True, text=True, timeout=3,
        )
        if result.returncode != 0:
            return result.stderr.strip() or f"exit {result.returncode}"
        return None
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return str(exc)


def v4l2_get(device_index: int, control: str) -> int | None:
    """Read a single UVC control value. Returns None on failure."""
    try:
        result = subprocess.run(
            ["v4l2-ctl", f"-d", f"/dev/video{device_index}", f"--get-ctrl={control}"],
            capture_output=True, text=True, timeout=3,
        )
        if result.returncode == 0 and ":" in result.stdout:
            return int(result.stdout.split(":")[-1].strip())
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired, ValueError):
        return None
    return None


# ── Capture thread ────────────────────────────────────────────────────────────

class CaptureThread(threading.Thread):
    def __init__(self, index: int, label: str) -> None:
        super().__init__(name=f"capture-{label}", daemon=True)
        self.index = index
        self.label = label
        self.frame_queue: queue.Queue[CapturedFrame | None] = queue.Queue(maxsize=QUEUE_MAX)
        self.fps_actual = 0.0
        self._stop_event = threading.Event()
        self._rec_queue: queue.Queue[CapturedFrame | None] | None = None
        self._rec_lock = threading.Lock()
        self.sequence = 0
        self.recording_drops = 0
        self.error: str | None = None

    def start_recording(self, rec_queue: queue.Queue[CapturedFrame | None]) -> None:
        with self._rec_lock:
            self.recording_drops = 0
            self._rec_queue = rec_queue

    def stop_recording(self) -> None:
        with self._rec_lock:
            rq = self._rec_queue
            self._rec_queue = None
        if rq is not None:
            # A full recording queue must never freeze the GUI while the writer drains it.
            threading.Thread(target=rq.put, args=(None,), daemon=True).start()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        if self.label == "A":
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

        if not cap.isOpened():
            self.error = f"Cannot open /dev/video{self.index}"
            self.frame_queue.put(None)
            return

        ts_window: list[float] = []
        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue

                captured_at_ns = time.monotonic_ns()
                now = captured_at_ns / 1_000_000_000.0
                self.sequence += 1
                captured = CapturedFrame(self.sequence, captured_at_ns, frame)
                ts_window.append(now)
                ts_window = [t for t in ts_window if now - t <= 2.0]
                self.fps_actual = len(ts_window) / 2.0

                # Preview — drop if full (display is best-effort)
                try:
                    self.frame_queue.put_nowait(captured)
                except queue.Full:
                    try:
                        self.frame_queue.get_nowait()
                        self.frame_queue.put_nowait(captured)
                    except queue.Empty:
                        pass

                # Recording — never block physical capture; overflow is explicit metadata.
                with self._rec_lock:
                    rq = self._rec_queue
                if rq is not None:
                    try:
                        rq.put_nowait(captured)
                    except queue.Full:
                        self.recording_drops += 1
        finally:
            cap.release()


# ── Writer thread ─────────────────────────────────────────────────────────────

class WriterThread(threading.Thread):
    def __init__(
        self,
        path: Path,
        rec_queue: queue.Queue[CapturedFrame | None],
    ) -> None:
        super().__init__(name=f"writer-{path.stem}", daemon=True)
        self.path = path
        self.rec_queue = rec_queue
        self.frames_written = 0
        self.source_sequences: list[int] = []
        self.captured_at_ns: list[int] = []
        self.browser_path: Path | None = None
        self.browser_error: str | None = None
        self.error: str | None = None

    def run(self) -> None:
        writer: cv2.VideoWriter | None = None
        for codec, suffix in (("MJPG", ".avi"), ("mp4v", ".mp4"), ("XVID", ".avi")):
            p = self.path.with_suffix(suffix)
            w = cv2.VideoWriter(
                str(p),
                cv2.VideoWriter_fourcc(*codec),
                TARGET_FPS,
                (FRAME_W, FRAME_H),
            )
            if w.isOpened():
                self.path = p
                writer = w
                break
            w.release()

        if writer is None:
            self.error = "No working video encoder found"
            while self.rec_queue.get() is not None:
                pass
            return

        try:
            while True:
                captured = self.rec_queue.get()
                if captured is None:
                    break
                writer.write(captured.frame)
                self.source_sequences.append(captured.sequence)
                self.captured_at_ns.append(captured.captured_at_ns)
                self.frames_written += 1
        finally:
            writer.release()
        timestamps_path = self.path.with_suffix(".timestamps.jsonl")
        with timestamps_path.open("w", encoding="utf-8") as handle:
            for encoded_index, captured_at_ns in enumerate(self.captured_at_ns):
                handle.write(
                    json.dumps(
                        {
                            "encoded_index": encoded_index,
                            "source_sequence": self.source_sequences[encoded_index],
                            "captured_at_ns": captured_at_ns,
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )

    def make_browser_copy(self) -> None:
        """Create an H.264 MP4 without changing encoded frame indices."""
        if self.error or not self.path.exists():
            return
        if self.path.suffix.lower() == ".mp4":
            self.browser_path = self.path
            return
        destination = self.path.with_suffix(".mp4")
        try:
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(self.path),
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    str(destination),
                ],
                capture_output=True,
                text=True,
                timeout=600,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            self.browser_error = str(exc)
            return
        if result.returncode or not destination.exists() or not destination.stat().st_size:
            self.browser_error = result.stderr.strip() or f"ffmpeg exit {result.returncode}"
            return
        self.browser_path = destination


# ── Camera control widget ─────────────────────────────────────────────────────

class CameraControlBox(QGroupBox):
    def __init__(self, label: str, device_index: int, ranges: dict[str, tuple[int, int, int]]) -> None:
        super().__init__(label)
        self.device_index = device_index
        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("color: #7a8099; font-size: 11px;")

        layout = QVBoxLayout(self)
        layout.setSpacing(6)

        self.sliders: dict[str, QSlider] = {}
        self.value_labels: dict[str, QLabel] = {}
        self._apply_timers: dict[str, QTimer] = {}

        for ctrl_name, (lo, hi, step) in ranges.items():
            row = QHBoxLayout()
            lbl = QLabel(ctrl_name.replace("_", " ").title())
            lbl.setFixedWidth(170)
            lbl.setStyleSheet("color: #7a8099; font-size: 11px;")

            slider = QSlider(Qt.Horizontal)
            slider.setMinimum(lo)
            slider.setMaximum(hi)
            slider.setSingleStep(step)
            slider.setPageStep(step * 10)
            slider.setStyleSheet("""
                QSlider::groove:horizontal { height: 4px; background: #232736; border-radius: 2px; }
                QSlider::sub-page:horizontal { background: #5b7fff; border-radius: 2px; }
                QSlider::handle:horizontal {
                    width: 14px; height: 14px; margin: -5px 0;
                    border-radius: 7px; background: #5b7fff;
                }
            """)

            val_lbl = QLabel(str(lo))
            val_lbl.setFixedWidth(60)
            val_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            val_lbl.setStyleSheet("font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #e8eaf0;")

            apply_timer = QTimer(self)
            apply_timer.setSingleShot(True)
            apply_timer.setInterval(180)
            apply_timer.timeout.connect(
                lambda n=ctrl_name, s=slider: self._apply_control(n, s.value())
            )
            slider.valueChanged.connect(
                lambda value, n=ctrl_name, vl=val_lbl: self._queue_control(
                    n,
                    value,
                    vl,
                )
            )

            row.addWidget(lbl)
            row.addWidget(slider)
            row.addWidget(val_lbl)

            self.sliders[ctrl_name] = slider
            self.value_labels[ctrl_name] = val_lbl
            self._apply_timers[ctrl_name] = apply_timer
            layout.addLayout(row)

        layout.addWidget(self.status_label)

    def _queue_control(self, ctrl_name: str, value: int, val_lbl: QLabel) -> None:
        val_lbl.setText(str(value))
        self._apply_timers[ctrl_name].start()

    def _apply_control(self, ctrl_name: str, value: int) -> None:
        err = v4l2_set(self.device_index, {ctrl_name: value})
        if err:
            self.status_label.setText(f"⚠ {ctrl_name}: {err[:60]}")
            self.status_label.setStyleSheet("color: #ffb347; font-size: 11px;")
        else:
            self.status_label.setText(f"✓ {ctrl_name} = {value}")
            self.status_label.setStyleSheet("color: #3ddc84; font-size: 11px;")

    def load_defaults(self, defaults: dict[str, int]) -> None:
        for ctrl_name, slider in self.sliders.items():
            if ctrl_name in defaults:
                slider.blockSignals(True)
                slider.setValue(defaults[ctrl_name])
                self.value_labels[ctrl_name].setText(str(defaults[ctrl_name]))
                slider.blockSignals(False)


# ── Main window ───────────────────────────────────────────────────────────────

class RecorderWindow(QWidget):
    writers_finished = Signal()

    def __init__(self, cam_a: int = CAM_A_INDEX, cam_b: int = CAM_B_INDEX, output_dir: Path = OUTPUT_DIR) -> None:
        super().__init__()
        self.cam_a_index = cam_a
        self.cam_b_index = cam_b
        self.output_dir = output_dir

        self.setWindowTitle("SmartCampus Dual Camera Recorder")
        self.resize(1400, 820)
        self._apply_stylesheet()

        # Camera state
        self.cap_a = CaptureThread(self.cam_a_index, "A")
        self.cap_b = CaptureThread(self.cam_b_index, "B")
        self.recording = False
        self.rec_start_ts: float | None = None
        self.writer_a: WriterThread | None = None
        self.writer_b: WriterThread | None = None
        self.session_dir: Path | None = None
        self.session_started_at: str | None = None
        self.sessions: list[Path] = []
        self._finalizing = False
        self._close_when_saved = False

        self._build_ui()
        self.writers_finished.connect(self._finish_session)
        self._start_cameras()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)  # ~30fps display

    def _apply_stylesheet(self) -> None:
        self.setStyleSheet("""
            QWidget { background: #0a0b0e; color: #e8eaf0; font-family: Inter, sans-serif; font-size: 13px; }
            QGroupBox {
                border: 1px solid #232736; border-radius: 10px;
                margin-top: 10px; padding: 10px 10px 8px 10px;
                font-weight: 600; font-size: 12px; color: #7a8099;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
            QLabel#preview {
                background: #000; border: 1px solid #232736; border-radius: 8px;
                color: #4a5068; qproperty-alignment: AlignCenter;
            }
            QLabel#preview.recording { border-color: #ff5f72; }
            QPushButton {
                background: #17232c; border: 1px solid #315064; border-radius: 7px;
                color: #d9e7ef; font-weight: 600; padding: 8px 18px; min-height: 34px;
            }
            QPushButton:hover { background: #213440; border-color: #4a7892; }
            QPushButton:pressed { background: #0f1a21; }
            QPushButton:disabled { background: #10171c; color: #2e3447; border-color: #1a2530; }
            QPushButton#recButton {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #ff5f72,stop:1 #cc3347);
                border: none; color: #fff;
            }
            QPushButton#recButton:hover { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #ff7a8a,stop:1 #e04460); }
            QPushButton#recButton:disabled { background: #2a1520; color: #4a2530; border: 1px solid #3a1525; }
            QPushButton#stopButton {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #3ddc84,stop:1 #2ab86a);
                border: none; color: #0a1a12;
            }
            QPushButton#stopButton:hover { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #5ae898,stop:1 #3dd678); }
            QPushButton#stopButton:disabled { background: #0d2019; color: #1a4030; border: 1px solid #0a2515; }
            QLineEdit {
                background: #181c24; border: 1px solid #232736; border-radius: 7px;
                color: #e8eaf0; padding: 6px 10px;
            }
            QLineEdit:focus { border-color: #5b7fff; }
            QListWidget {
                background: #111318; border: 1px solid #232736; border-radius: 8px;
                color: #7a8099; font-size: 11px; font-family: monospace;
            }
            QListWidget::item { padding: 4px 8px; border-radius: 4px; }
            QListWidget::item:selected { background: #1e2a40; color: #e8eaf0; }
        """)

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(12)

        # ── Left: previews ────────────────────────────────────────────────────
        left = QVBoxLayout()
        left.setSpacing(10)

        title = QLabel("⬡  Dual Camera Recorder")
        title.setStyleSheet(
            "font-size: 18px; font-weight: 700; letter-spacing: -0.5px;"
            "background: qlineargradient(x1:0,y1:0,x2:1,y2:0,"
            "stop:0 #8fa8ff, stop:0.5 #5b7fff, stop:1 #3ddc84);"
            "-qt-background-clip: text; color: transparent;"
        )
        left.addWidget(title)

        # Previews side-by-side
        preview_row = QHBoxLayout()
        preview_row.setSpacing(8)

        for slot_id in ("A", "B"):
            col = QVBoxLayout()
            col.setSpacing(4)
            label = QLabel(f"CAM {slot_id}")
            label.setStyleSheet("font-size: 10px; font-weight: 700; letter-spacing: 0.1em; color: #4a5068;")
            preview = QLabel(f"Camera {slot_id}\nopening…", objectName="preview")
            preview.setMinimumSize(PREVIEW_W, PREVIEW_H)
            preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            caption = QLabel("—", )
            caption.setStyleSheet("font-size: 10px; color: #4a5068; font-family: monospace;")
            caption.setAlignment(Qt.AlignCenter)
            col.addWidget(label)
            col.addWidget(preview, 1)
            col.addWidget(caption)
            preview_row.addLayout(col, 1)
            if slot_id == "A":
                self.preview_a = preview
                self.caption_a = caption
            else:
                self.preview_b = preview
                self.caption_b = caption

        left.addLayout(preview_row, 1)

        # ── Recording controls ─────────────────────────────────────────────────
        rec_group = QGroupBox("Recording")
        rec_layout = QVBoxLayout(rec_group)
        rec_layout.setSpacing(8)

        session_row = QHBoxLayout()
        session_lbl = QLabel("Session name")
        session_lbl.setStyleSheet("color: #7a8099; font-size: 11px;")
        self.session_input = QLineEdit("doorway_session")
        session_row.addWidget(session_lbl)
        session_row.addWidget(self.session_input, 1)
        rec_layout.addLayout(session_row)

        btn_row = QHBoxLayout()
        self.rec_btn = QPushButton("⬤  Start Recording")
        self.rec_btn.setObjectName("recButton")
        self.rec_btn.clicked.connect(self.start_recording)
        self.stop_btn = QPushButton("■  Stop & Save")
        self.stop_btn.setObjectName("stopButton")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_recording)
        btn_row.addWidget(self.rec_btn)
        btn_row.addWidget(self.stop_btn)
        rec_layout.addLayout(btn_row)

        self.rec_status = QLabel("Ready — both cameras will record simultaneously at 1920×1080")
        self.rec_status.setStyleSheet("font-size: 11px; color: #7a8099;")
        self.rec_status.setWordWrap(True)
        rec_layout.addWidget(self.rec_status)

        left.addWidget(rec_group)

        # Sessions list
        sessions_group = QGroupBox("Recorded sessions")
        sessions_layout = QVBoxLayout(sessions_group)
        self.sessions_list = QListWidget()
        self.sessions_list.setMaximumHeight(120)
        sessions_layout.addWidget(self.sessions_list)
        open_btn = QPushButton("Open output folder")
        open_btn.clicked.connect(self._open_output_folder)
        sessions_layout.addWidget(open_btn)
        left.addWidget(sessions_group)

        root.addLayout(left, 3)

        # ── Right: camera controls ─────────────────────────────────────────────
        right = QVBoxLayout()
        right.setSpacing(10)

        controls_title = QLabel("Camera Controls")
        controls_title.setStyleSheet("font-size: 14px; font-weight: 700; color: #7a8099; letter-spacing: 0.05em;")
        right.addWidget(controls_title)

        apply_btn = QPushButton("↺  Apply config defaults to both cameras")
        apply_btn.clicked.connect(self._apply_defaults)
        right.addWidget(apply_btn)

        self.defaults_status = QLabel("")
        self.defaults_status.setStyleSheet("font-size: 11px; color: #7a8099;")
        self.defaults_status.setWordWrap(True)
        right.addWidget(self.defaults_status)

        self.ctrl_a = CameraControlBox(
            "Camera A — ELP 16MP (inside) · MJPEG · /dev/video0",
            self.cam_a_index, CAM_A_RANGES,
        )
        self.ctrl_b = CameraControlBox(
            "Camera B — Arducam B0497 (outside) · YUYV · /dev/video2",
            self.cam_b_index, CAM_B_RANGES,
        )
        self.ctrl_a.load_defaults(CAM_A_DEFAULTS)
        self.ctrl_b.load_defaults(CAM_B_DEFAULTS)

        right.addWidget(self.ctrl_a)
        right.addWidget(self.ctrl_b)

        note = QLabel(
            "ℹ  Controls call v4l2-ctl directly. Auto Exposure = Manual Mode (1) is\n"
            "   applied at startup. ELP shutter: 1–5000 (100 is about 10 ms).\n"
            "   Arducam exposes its full UVC range here; production uses 150/180 "
            "(15/18 ms) as the manual target/ceiling before firmware low-light."
        )
        note.setStyleSheet("font-size: 10px; color: #4a5068; line-height: 1.6;")
        note.setWordWrap(True)
        right.addWidget(note)
        right.addStretch(1)

        root.addLayout(right, 1)

    def _start_cameras(self) -> None:
        self._apply_defaults(quiet=True)
        self.cap_a.start()
        self.cap_b.start()

    def _apply_defaults(self, *, quiet: bool = False) -> None:
        msgs = []
        for label, idx, defaults in (
            ("A (ELP)", self.cam_a_index, CAM_A_DEFAULTS),
            ("B (Arducam)", self.cam_b_index, CAM_B_DEFAULTS),
        ):
            err = v4l2_set(idx, defaults)
            if err:
                msgs.append(f"Cam {label}: {err[:80]}")
            else:
                msgs.append(f"Cam {label}: defaults applied ✓")

        if not quiet:
            self.defaults_status.setText("\n".join(msgs))
            all_ok = all("✓" in m for m in msgs)
            self.defaults_status.setStyleSheet(
                f"font-size: 11px; color: {'#3ddc84' if all_ok else '#ffb347'};"
            )

    def _tick(self) -> None:
        for cap, preview_lbl, caption_lbl in (
            (self.cap_a, self.preview_a, self.caption_a),
            (self.cap_b, self.preview_b, self.caption_b),
        ):
            if cap.error:
                preview_lbl.setText(f"Error:\n{cap.error}")
                continue
            try:
                frame = cap.frame_queue.get_nowait()
            except queue.Empty:
                continue
            if frame is None:
                continue

            rgb = cv2.cvtColor(frame.frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            # Scale to fit preview label
            ph = preview_lbl.height()
            pw = preview_lbl.width()
            scale = min(pw / w, ph / h)
            nw, nh = int(w * scale), int(h * scale)
            if nw > 0 and nh > 0:
                small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
                img = QImage(small.data, nw, nh, nw * 3, QImage.Format_RGB888)
                preview_lbl.setPixmap(QPixmap.fromImage(img))

            fps_str = f"{cap.fps_actual:.1f} fps"
            if self.recording and self.rec_start_ts:
                elapsed = time.monotonic() - self.rec_start_ts
                wframes = (self.writer_a.frames_written if cap.label == "A"
                           else self.writer_b.frames_written if self.writer_b else 0)
                caption_lbl.setText(f"● REC  {elapsed:.1f}s · {wframes}f · {fps_str}")
            else:
                caption_lbl.setText(f"{w}×{h} · {fps_str}")

    def start_recording(self) -> None:
        if self.recording or self._finalizing:
            return
        if self.cap_a.error or self.cap_b.error:
            self.rec_status.setText("⚠ Cannot record — camera error. Check /dev/video0 and /dev/video2.")
            return

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = self.session_input.text().strip() or "session"
        session_dir = self.output_dir / f"{name}_{ts}"
        session_dir.mkdir(parents=True, exist_ok=True)
        self.session_dir = session_dir
        self.session_started_at = datetime.now().astimezone().isoformat()

        rq_a: queue.Queue[CapturedFrame | None] = queue.Queue(maxsize=RECORD_QUEUE_MAX)
        rq_b: queue.Queue[CapturedFrame | None] = queue.Queue(maxsize=RECORD_QUEUE_MAX)

        self.writer_a = WriterThread(session_dir / "cam_A", rq_a)
        self.writer_b = WriterThread(session_dir / "cam_B", rq_b)
        self.writer_a.start()
        self.writer_b.start()

        self.cap_a.start_recording(rq_a)
        self.cap_b.start_recording(rq_b)
        self._write_manifest(state="recording")

        self.recording = True
        self.rec_start_ts = time.monotonic()
        self.rec_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.session_input.setEnabled(False)

        for lbl in (self.preview_a, self.preview_b):
            lbl.setStyleSheet(
                "background:#000; border:2px solid #ff5f72; border-radius:8px;"
                "box-shadow: 0 0 20px rgba(255,95,114,0.3);"
            )

        self.rec_status.setText(f"● Recording → {session_dir.name}")
        self.rec_status.setStyleSheet("font-size: 11px; color: #ff5f72;")

    def stop_recording(self) -> None:
        if not self.recording:
            return
        self.recording = False
        self._finalizing = True

        self.cap_a.stop_recording()
        self.cap_b.stop_recording()

        self.rec_status.setText("Finalizing writers and browser MP4 copies…")
        self.rec_status.setStyleSheet("font-size: 11px; color: #ffb347;")

        # Wait for writers in background thread so UI stays responsive
        def finalise():
            if self.writer_a:
                self.writer_a.join(timeout=30)
            if self.writer_b:
                self.writer_b.join(timeout=30)
            for writer in (self.writer_a, self.writer_b):
                if writer and not writer.is_alive():
                    writer.make_browser_copy()
            self.writers_finished.emit()

        t = threading.Thread(target=finalise, daemon=True)
        t.start()

        self.stop_btn.setEnabled(False)

        for lbl in (self.preview_a, self.preview_b):
            lbl.setStyleSheet(
                "background:#000; border:1px solid #232736; border-radius:8px; color:#4a5068;"
            )

    def _finish_session(self) -> None:
        session_dir = self.session_dir
        wa, wb = self.writer_a, self.writer_b
        if session_dir is None:
            return

        errors = []
        if wa and wa.error:
            errors.append(f"A: {wa.error}")
        if wb and wb.error:
            errors.append(f"B: {wb.error}")
        if wa and wa.is_alive():
            errors.append("A: writer did not finish within 30 seconds")
        if wb and wb.is_alive():
            errors.append("B: writer did not finish within 30 seconds")
        warnings = [
            f"{label}: browser MP4 unavailable ({writer.browser_error})"
            for label, writer in (("A", wa), ("B", wb))
            if writer and writer.browser_error
        ]

        frames_a = wa.frames_written if wa else 0
        frames_b = wb.frames_written if wb else 0
        if not errors:
            self._write_sync_metadata()
        self._write_manifest(
            state="failed" if errors else "complete",
            errors=errors,
        )

        if errors:
            self.rec_status.setText(f"⚠ Done with errors: {'; '.join(errors)}")
            self.rec_status.setStyleSheet("font-size: 11px; color: #ffb347;")
        elif warnings:
            self.rec_status.setText(
                f"Saved raw videos; {'; '.join(warnings)}"
            )
            self.rec_status.setStyleSheet("font-size: 11px; color: #ffb347;")
        else:
            self.rec_status.setText(
                f"Saved → {session_dir.name}  ({frames_a}f cam A, {frames_b}f cam B)"
            )
            self.rec_status.setStyleSheet("font-size: 11px; color: #3ddc84;")
        self.sessions.append(session_dir)
        item = QListWidgetItem(f"{session_dir.name}  ({frames_a}f A, {frames_b}f B)")
        self.sessions_list.insertItem(0, item)
        self._finalizing = False
        self.rec_btn.setEnabled(True)
        self.session_input.setEnabled(True)
        if self._close_when_saved:
            self.close()

    def _write_sync_metadata(self) -> None:
        """Map every encoded inside frame to its nearest outside capture."""
        if self.session_dir is None or self.writer_a is None or self.writer_b is None:
            return
        master = self.writer_a.captured_at_ns
        follower = self.writer_b.captured_at_ns
        if not master or not follower:
            return

        follower_by_master: list[int] = []
        skew_ms: list[float] = []
        for captured_at_ns in master:
            insertion = bisect.bisect_left(follower, captured_at_ns)
            candidates = [min(insertion, len(follower) - 1)]
            if insertion:
                candidates.append(insertion - 1)
            nearest = min(candidates, key=lambda index: abs(follower[index] - captured_at_ns))
            follower_by_master.append(nearest)
            skew_ms.append(abs(follower[nearest] - captured_at_ns) / 1_000_000.0)

        payload = {
            "schema_version": 1,
            "method": "nearest monotonic capture timestamp",
            "master": {"camera": "A", "role": "inside", "fps": TARGET_FPS},
            "follower": {"camera": "B", "role": "outside", "fps": TARGET_FPS},
            "follower_frame_by_master": follower_by_master,
            "capture_skew_ms": {
                "mean": round(float(np.mean(skew_ms)), 3),
                "p95": round(float(np.percentile(skew_ms, 95)), 3),
                "max": round(max(skew_ms), 3),
            },
        }
        path = self.session_dir / "sync.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

    def _write_manifest(
        self,
        *,
        state: str,
        errors: list[str] | None = None,
    ) -> None:
        if self.session_dir is None:
            return

        cameras: dict[str, dict[str, Any]] = {}
        for slot, role, capture, writer, device, pixel_format in (
            ("A", "inside", self.cap_a, self.writer_a, self.cam_a_index, "MJPEG"),
            ("B", "outside", self.cap_b, self.writer_b, self.cam_b_index, "YUYV"),
        ):
            cameras[slot] = {
                "role": role,
                "device": f"/dev/video{device}",
                "pixel_format": pixel_format,
                "resolution": [FRAME_W, FRAME_H],
                "nominal_fps": TARGET_FPS,
                "video": (
                    (writer.browser_path or writer.path).name
                    if writer and writer.path.suffix
                    else None
                ),
                "raw_video": writer.path.name if writer and writer.path.suffix else None,
                "timestamps": (
                    writer.path.with_suffix(".timestamps.jsonl").name
                    if writer and writer.path.suffix
                    else None
                ),
                "encoded_frames": writer.frames_written if writer else 0,
                "capture_queue_drops": capture.recording_drops,
            }

        payload = {
            "schema_version": 1,
            "state": state,
            "started_at": self.session_started_at,
            "updated_at": datetime.now().astimezone().isoformat(),
            "source": "raw_dual_camera",
            "recording_policy": (
                "independent camera capture with bounded queues and monotonic "
                "timestamp alignment"
            ),
            "cameras": cameras,
            "sync": "sync.json" if state == "complete" else None,
            "errors": errors or [],
            "warnings": [
                f"{slot}: {writer.browser_error}"
                for slot, writer in (("A", self.writer_a), ("B", self.writer_b))
                if writer and writer.browser_error
            ],
        }
        path = self.session_dir / "manifest.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

    def _open_output_folder(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(["xdg-open", str(self.output_dir)])

    def closeEvent(self, event) -> None:
        if self.recording or self._finalizing:
            self._close_when_saved = True
            if self.recording:
                self.stop_recording()
            event.ignore()
            return
        self.cap_a.stop()
        self.cap_b.stop()
        self.timer.stop()
        event.accept()


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cam-a", type=int, default=CAM_A_INDEX, help="ELP camera device index (default: 0)")
    parser.add_argument("--cam-b", type=int, default=CAM_B_INDEX, help="Arducam device index (default: 2)")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="Output directory")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    app.setApplicationName("SmartCampus Dual Camera Recorder")
    app.setFont(QFont("Inter", 13))

    win = RecorderWindow(cam_a=args.cam_a, cam_b=args.cam_b, output_dir=args.output)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
