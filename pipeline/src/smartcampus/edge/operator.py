from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QSizePolicy,
)

from .contracts import ControlRequest
from .control import send_control_request
from .recording import (
    DualPreviewRecorder,
    default_recordings_dir,
    delete_recording,
    list_recordings,
    load_manifest,
    update_recording_label,
)
from ..preview_ipc import PreviewFrame, PreviewStreamReader, default_ipc_dir, read_status


ENGINE_SERVICE = "smartcampus-engine.service"
ENGINE_STALE_SECONDS = 3.0
LCD_MIRROR_WIDTH = 450
LCD_MIRROR_HEIGHT = 768
OPERATOR_VNC_PORT = 5901
ACTIVE_PREVIEW_INTERVAL_MS = 100
IDLE_PREVIEW_INTERVAL_MS = 1000
ACTIVE_STATUS_INTERVAL_MS = 500
IDLE_STATUS_INTERVAL_MS = 1000
VIEWER_PROBE_INTERVAL_MS = 1000

STYLESHEET = """
QMainWindow, QWidget#root {
    background: #080d12;
    color: #d9e7ef;
}
QWidget {
    color: #d9e7ef;
    font-family: "Noto Sans", "DejaVu Sans", sans-serif;
    font-size: 13px;
}
QLabel#muted, QLabel#hint {
    color: #8196a5;
}
QLabel#sectionTitle {
    color: #f4f8fa;
    font-size: 15px;
    font-weight: 700;
}
QLabel#errorBanner {
    background: #38171b;
    border: 1px solid #8c3841;
    border-radius: 5px;
    color: #ffb8bf;
    padding: 8px 12px;
}
QFrame#previewCard, QFrame#metricCard, QFrame#sectionCard {
    background: #101820;
    border: 1px solid #223441;
    border-radius: 7px;
}
QLabel#preview {
    background: #030608;
    border: 1px solid #18252e;
    border-radius: 4px;
    color: #708592;
}
QLabel#metricTitle {
    color: #8196a5;
    font-size: 11px;
    font-weight: 700;
}
QLabel#metricValue {
    color: #eff8fb;
    font-size: 24px;
    font-weight: 700;
}
QLabel#metricDetail {
    color: #89a0ae;
    font-size: 11px;
}
QPushButton {
    background: #17232c;
    border: 1px solid #315064;
    border-radius: 5px;
    color: #d9e7ef;
    font-weight: 600;
    min-height: 30px;
    padding: 2px 13px;
}
QPushButton:hover {
    background: #213440;
    border-color: #4a7892;
}
QPushButton:pressed {
    background: #0f1a21;
}
QPushButton:disabled {
    background: #10171c;
    border-color: #1c2931;
    color: #50616c;
}
QPushButton#primaryButton {
    background: #126c54;
    border-color: #20ad82;
    color: white;
}
QPushButton#primaryButton:hover {
    background: #178268;
}
QPushButton#primaryButton:disabled {
    background: #10171c;
    border-color: #1c2931;
    color: #50616c;
}
QPushButton#dangerButton {
    border-color: #71343b;
    color: #ffb8bf;
}
QPushButton#dangerButton:hover {
    background: #3a1d22;
    border-color: #a84b56;
}
QLineEdit, QComboBox, QSpinBox, QPlainTextEdit {
    background: #0b1218;
    border: 1px solid #2a3e4c;
    border-radius: 4px;
    color: #e3edf2;
    min-height: 29px;
    padding: 1px 8px;
    selection-background-color: #177b61;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QPlainTextEdit:focus {
    border-color: #2bc493;
}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled {
    background: #0c1115;
    color: #536570;
}
QComboBox QAbstractItemView {
    background: #111b22;
    border: 1px solid #315064;
    color: #d9e7ef;
    selection-background-color: #17634f;
}
QCheckBox {
    spacing: 8px;
}
QCheckBox::indicator {
    background: #0b1218;
    border: 1px solid #456072;
    border-radius: 3px;
    height: 17px;
    width: 17px;
}
QCheckBox::indicator:checked {
    background: #24bd8c;
    border-color: #24bd8c;
}
QTabWidget::pane {
    background: #0c1319;
    border: 1px solid #223441;
    border-radius: 5px;
    top: -1px;
}
QTabBar::tab {
    background: #101820;
    border: 1px solid #223441;
    color: #8297a5;
    min-width: 110px;
    padding: 9px 15px;
}
QTabBar::tab:selected {
    background: #15222b;
    border-bottom-color: #24bd8c;
    color: #f0f7fa;
}
QListWidget {
    background: #0b1218;
    border: 1px solid #263a47;
    border-radius: 4px;
    outline: none;
    padding: 4px;
}
QListWidget::item {
    border-radius: 4px;
    padding: 8px;
}
QListWidget::item:selected {
    background: #17634f;
    color: white;
}
QScrollArea {
    background: transparent;
    border: none;
}
QWidget#controlsPanel, QScrollArea QWidget#qt_scrollarea_viewport {
    background: #0b1218;
}
QScrollBar:vertical {
    background: #0b1218;
    width: 11px;
}
QScrollBar::handle:vertical {
    background: #304957;
    border-radius: 5px;
    min-height: 28px;
}
QSplitter::handle {
    background: #080d12;
    width: 8px;
}
"""


def _service_action(action: str) -> dict[str, str]:
    if action not in {"start", "stop", "restart"}:
        raise ValueError("Unsupported service action")
    result = subprocess.run(
        ["systemctl", "--user", action, ENGINE_SERVICE],
        check=False,
        capture_output=True,
        text=True,
        timeout=20.0,
    )
    state = subprocess.run(
        ["systemctl", "--user", "is-active", ENGINE_SERVICE],
        check=False,
        capture_output=True,
        text=True,
        timeout=5.0,
    ).stdout.strip()
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise RuntimeError(detail[-1] if detail else f"systemctl {action} failed")
    return {"action": action, "state": state or "unknown"}


def _number(value: Any, *, decimals: int = 1, suffix: str = "") -> str:
    if value is None:
        return "--"
    return f"{float(value):.{decimals}f}{suffix}"


def _short_camera_name(value: Any) -> str:
    name = str(value or "waiting").strip()
    if ":" in name:
        name = name.split(":", 1)[0].strip()
    if "(" in name:
        name = name.split("(", 1)[0].strip()
    if name.endswith(" Camera"):
        name = name[: -len(" Camera")].strip()
    return name or "waiting"


def _live_exposure_control_values(exposure: dict[str, Any]) -> dict[str, Any]:
    if not exposure.get("adaptive_exposure_enabled"):
        return {}
    values: dict[str, Any] = {}
    control_name = str(exposure.get("adaptive_exposure_control_name") or "")
    shutter_name = str(
        exposure.get("adaptive_exposure_shutter_control_name") or ""
    )
    control_value = exposure.get("adaptive_exposure_exposure")
    shutter_value = exposure.get("adaptive_exposure_shutter_exposure")
    if control_name and control_value is not None:
        values[control_name] = control_value
    if shutter_name and shutter_value is not None:
        values[shutter_name] = shutter_value
    return values


def _mib(value: Any) -> float | None:
    return None if value is None else float(value) / (1024 * 1024)


def _duration(seconds: Any) -> str:
    if seconds is None:
        return "--"
    total = max(0, int(float(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, _ = divmod(remainder, 60)
    return f"{hours}h {minutes:02d}m"


def _tcp_port_has_established_client(port: int) -> bool:
    """Return whether Linux reports an established local TCP connection.

    The detached operator is visible only through x11vnc on localhost:5901.
    Polling /proc avoids spawning ``ss`` once a second just to decide whether
    rendering ten previews per second would be visible to anyone.
    """

    expected_port = f"{int(port):04X}"
    for table_path in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        try:
            lines = table_path.read_text(encoding="ascii").splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) < 4 or fields[3] != "01":  # TCP_ESTABLISHED
                continue
            try:
                local_port = fields[1].rsplit(":", 1)[1].upper()
            except (IndexError, ValueError):
                continue
            if local_port == expected_port:
                return True
    return False


class OperatorWindow(QMainWindow):
    def __init__(self, *, ipc_dir: Path) -> None:
        super().__init__()
        self.ipc_dir = ipc_dir
        self.control_path = ipc_dir / "control.sock"
        self.readers = {slot: PreviewStreamReader(slot, ipc_dir=ipc_dir) for slot in ("A", "B")}
        self.sequences: dict[str, int | None] = {"A": None, "B": None}
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="operator-io")
        self.tasks: list[
            tuple[
                str,
                Future[Any],
                Callable[[Any], None] | None,
                Callable[[Exception], None] | None,
            ]
        ] = []
        self.last_status: dict[str, Any] | None = None
        self.engine_pid: int | None = None
        self.pending_controls: dict[str, dict[str, Any]] = {"A": {}, "B": {}}
        self.auto_control_pending: dict[str, dict[str, Any]] = {"A": {}, "B": {}}
        # Status polling can observe the old engine state while an exposure
        # toggle is waiting in the debounce timer or in IPC. Keep the user's
        # requested state authoritative until that request is acknowledged.
        self.exposure_toggle_pending: dict[str, bool | None] = {"A": None, "B": None}
        self.control_cache: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
        self.control_editors: dict[str, QWidget] = {}
        self.controls_loading: set[str] = set()
        self.control_retry_at: dict[str, float] = {"A": 0.0, "B": 0.0}
        self.engine_state = "offline"
        self.latest_previews: dict[str, PreviewFrame] = {}
        self.lcd_dialog: QDialog | None = None
        self.lcd_preview_label: QLabel | None = None
        self.lcd_layout: Any | None = None
        self._lcd_render_signature: tuple[Any, ...] | None = None
        self._lcd_render_pixmap: QPixmap | None = None
        self._lcd_attendance_signature: tuple[Any, ...] | None = None
        self._lcd_attendance_canvas: np.ndarray | None = None
        self._lcd_profile_images: dict[str, np.ndarray | None] = {}
        self._lcd_profile_loader: Callable[..., dict[str, np.ndarray | None]] | None = None
        self._lcd_profile_signature: int = 0
        self._lcd_profile_checked_at = 0.0
        self.recordings_dir = default_recordings_dir()
        self.recorder = DualPreviewRecorder(self.recordings_dir)
        self.selected_recording: Path | None = None

        self.setWindowTitle("SmartCampus Operator")
        # This is the only window on the deliberately panel-free VNC desktop.
        # A minimized window otherwise leaves a black screen with no taskbar
        # affordance to restore it.
        self.setWindowFlag(Qt.WindowMinimizeButtonHint, False)
        self.resize(1600, 900)
        self.setStyleSheet(STYLESHEET)
        self._build_ui()

        self._interactive_refresh = False
        self.preview_timer = QTimer(self)
        self.preview_timer.timeout.connect(self._refresh_previews)
        self.preview_timer.start(IDLE_PREVIEW_INTERVAL_MS)
        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self._refresh_status)
        self.status_timer.start(IDLE_STATUS_INTERVAL_MS)
        self.viewer_timer = QTimer(self)
        self.viewer_timer.timeout.connect(self._refresh_viewer_state)
        self.viewer_timer.start(VIEWER_PROBE_INTERVAL_MS)
        self.task_timer = QTimer(self)
        self.task_timer.timeout.connect(self._poll_tasks)
        self.control_apply_timer = QTimer(self)
        self.control_apply_timer.setSingleShot(True)
        self.control_apply_timer.timeout.connect(self._flush_auto_controls)
        self.exposure_apply_timer = QTimer(self)
        self.exposure_apply_timer.setSingleShot(True)
        self.exposure_apply_timer.timeout.connect(self._apply_exposure_mode)
        self._refresh_viewer_state(force=True)
        self._refresh_status()

    def _build_ui(self) -> None:
        root = QWidget(objectName="root")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        self.error_banner = QLabel("", objectName="errorBanner")
        self.error_banner.setWordWrap(True)
        self.error_banner.hide()
        layout.addWidget(self.error_banner)

        content_splitter = QSplitter(Qt.Horizontal)
        content_splitter.setChildrenCollapsible(False)
        preview_column = QWidget()
        preview_layout = QVBoxLayout(preview_column)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(9)
        self.preview_labels: dict[str, QLabel] = {}
        self.preview_captions: dict[str, QLabel] = {}
        for slot_id in ("A", "B"):
            panel = QFrame(objectName="previewCard")
            panel_layout = QVBoxLayout(panel)
            panel_layout.setContentsMargins(9, 8, 9, 9)
            caption = QLabel(f"CAMERA {slot_id} · waiting")
            caption.setObjectName("sectionTitle")
            frame = QLabel("Waiting for preview", objectName="preview")
            frame.setAlignment(Qt.AlignCenter)
            frame.setMinimumSize(480, 250)
            panel_layout.addWidget(caption)
            panel_layout.addWidget(frame, 1)
            preview_layout.addWidget(panel, 1)
            self.preview_labels[slot_id] = frame
            self.preview_captions[slot_id] = caption

        self.tabs = QTabWidget()
        self.tabs.addTab(self._diagnostics_tab(), "Health")
        self.camera_tab_index = self.tabs.addTab(self._camera_tab(), "Camera controls")
        self.tabs.addTab(self._identity_tab(), "Enrollment")
        self.recording_tab_index = self.tabs.addTab(self._recording_tab(), "Record dataset")
        self.tabs.currentChanged.connect(self._tab_changed)
        self.tabs.setMinimumWidth(520)
        service_controls = QWidget()
        service_layout = QHBoxLayout(service_controls)
        service_layout.setContentsMargins(6, 0, 0, 0)
        service_layout.setSpacing(5)
        start = QPushButton("Start")
        start.clicked.connect(lambda: self._run_service("start"))
        stop = QPushButton("Stop")
        stop.setObjectName("dangerButton")
        stop.clicked.connect(lambda: self._run_service("stop"))
        restart = QPushButton("Restart")
        restart.setObjectName("primaryButton")
        restart.clicked.connect(lambda: self._run_service("restart"))
        lcd_preview = QPushButton("LCD preview")
        lcd_preview.setToolTip("Open a read-only mirror of the physical 600x1024 kiosk")
        lcd_preview.clicked.connect(self._show_lcd_preview)
        service_layout.addWidget(lcd_preview)
        service_layout.addWidget(start)
        service_layout.addWidget(stop)
        service_layout.addWidget(restart)
        self.tabs.setCornerWidget(service_controls, Qt.TopRightCorner)
        content_splitter.addWidget(preview_column)
        content_splitter.addWidget(self.tabs)
        content_splitter.setStretchFactor(0, 1)
        content_splitter.setStretchFactor(1, 2)
        content_splitter.setSizes([700, 900])
        layout.addWidget(content_splitter, 1)
        self.setCentralWidget(root)

    def _diagnostics_tab(self) -> QWidget:
        panel = QWidget()
        self.metrics: dict[str, tuple[QLabel, QLabel]] = {}
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        pipeline = self._diagnostic_column(
            "Pipeline",
            "Capture, batching, inference, identity, and publication",
            [
                ("throughput", "Processed camera frames"),
                ("batching", "Paired batching"),
                ("stage_batch_total", "End-to-end batch"),
                ("stage_yolo", "YOLO detector"),
                ("stage_pose_decode", "Pose output decode"),
                ("stage_tracking", "ByteTrack"),
                ("stage_face_crop", "Face crop preparation"),
                ("stage_quality", "Face quality gate"),
                ("stage_adaface", "AdaFace embeddings"),
                ("stage_matching", "Identity matching"),
                ("stage_exposure", "Adaptive exposure"),
                ("stage_preview", "Preview publication"),
                ("stage_enrollment", "Enrollment worker"),
                ("stage_passage", "Passage shadow"),
                ("identity_registry", "Identity registry"),
            ],
        )
        jetson = self._diagnostic_column(
            "Jetson",
            "Memory, CUDA, clocks, thermals, and recovery health",
            [
                ("jetson_memory", "Memory pressure"),
                ("jetson_process", "Engine process"),
                ("jetson_cuda", "CUDA allocator"),
                ("jetson_thermal", "Temperatures"),
                ("jetson_clock", "Clocks and OC3"),
                ("jetson_swap", "Swap"),
                ("jetson_uptime", "Engine uptime"),
                ("jetson_recovery", "Recovery"),
            ],
        )
        layout.addWidget(pipeline, 1)
        layout.addWidget(jetson, 1)
        return panel

    def _diagnostic_column(
        self,
        title: str,
        subtitle: str,
        rows: list[tuple[str, str]],
    ) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget(objectName="controlsPanel")
        content.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(4, 4, 8, 4)
        layout.setSpacing(7)
        layout.addWidget(QLabel(title, objectName="sectionTitle"))
        subtitle_label = QLabel(subtitle, objectName="hint")
        subtitle_label.setWordWrap(True)
        layout.addWidget(subtitle_label)
        for key, label in rows:
            card = QFrame(objectName="metricCard")
            card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(12, 8, 12, 8)
            card_layout.setSpacing(2)
            card_layout.addWidget(QLabel(label.upper(), objectName="metricTitle"))
            value = QLabel("--", objectName="metricValue")
            detail = QLabel("Waiting for engine", objectName="metricDetail")
            detail.setWordWrap(True)
            detail.setMinimumWidth(0)
            card_layout.addWidget(value)
            card_layout.addWidget(detail)
            self.metrics[key] = (value, detail)
            layout.addWidget(card)
        layout.addStretch(1)
        scroll.setWidget(content)
        return scroll

    def _camera_tab(self) -> QWidget:
        panel = QWidget()
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(9)

        header = QHBoxLayout()
        self.camera_slot = QComboBox()
        self.camera_slot.addItem("Camera A", "A")
        self.camera_slot.addItem("Camera B", "B")
        self.camera_slot.currentIndexChanged.connect(self._camera_changed)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(lambda: self._request_controls(force=True))
        defaults = QPushButton("Restore defaults")
        defaults.clicked.connect(self._restore_defaults)
        header.addWidget(QLabel("Configure"))
        header.addWidget(self.camera_slot, 1)
        header.addWidget(refresh)
        header.addWidget(defaults)
        outer.addLayout(header)

        exposure_card = QFrame(objectName="sectionCard")
        exposure_layout = QHBoxLayout(exposure_card)
        exposure_copy = QVBoxLayout()
        exposure_title = QLabel("Adaptive exposure", objectName="sectionTitle")
        exposure_hint = QLabel(
            "Inside meters people, briefly rides through tracking gaps, then "
            "returns to the room target; outside meters the background scene. "
            "Applying a manual camera value disables this mode.",
            objectName="hint",
        )
        exposure_hint.setWordWrap(True)
        exposure_copy.addWidget(exposure_title)
        exposure_copy.addWidget(exposure_hint)
        self.exposure_enabled = QCheckBox("Enabled")
        self.exposure_enabled.stateChanged.connect(self._exposure_changed)
        exposure_layout.addLayout(exposure_copy, 1)
        exposure_layout.addWidget(self.exposure_enabled)
        outer.addWidget(exposure_card)

        controls_header = QHBoxLayout()
        controls_title = QLabel("Camera controls", objectName="sectionTitle")
        self.controls_status = QLabel("Controls load automatically", objectName="hint")
        controls_header.addWidget(controls_title)
        controls_header.addStretch(1)
        controls_header.addWidget(self.controls_status)
        outer.addLayout(controls_header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.controls_panel = QWidget(objectName="controlsPanel")
        self.controls_form = QFormLayout(self.controls_panel)
        self.controls_form.setContentsMargins(4, 3, 8, 3)
        self.controls_form.setHorizontalSpacing(18)
        self.controls_form.setVerticalSpacing(7)
        self.controls_form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        scroll.setWidget(self.controls_panel)
        outer.addWidget(scroll, 1)

        buttons = QHBoxLayout()
        auto_apply_hint = QLabel(
            "Numeric changes apply on Enter or when you leave the field.",
            objectName="hint",
        )
        self.save_profile_button = QPushButton("Save applied values as startup profile")
        self.save_profile_button.setEnabled(False)
        self.save_profile_button.clicked.connect(self._save_profile)
        buttons.addWidget(auto_apply_hint)
        buttons.addStretch(1)
        buttons.addWidget(self.save_profile_button)
        outer.addLayout(buttons)
        return panel

    def _identity_tab(self) -> QWidget:
        panel = QWidget()
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(9)

        header = QHBoxLayout()
        title = QLabel("Identity registry", objectName="sectionTitle")
        self.enrollment_state = QLabel("Enrollment sync unavailable", objectName="hint")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self.enrollment_state)
        outer.addLayout(header)

        self.identity_list = QListWidget()
        self.identity_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.identity_list.itemSelectionChanged.connect(self._select_identity)
        outer.addWidget(self.identity_list, 1)

        identity_card = QFrame(objectName="sectionCard")
        identity_layout = QHBoxLayout(identity_card)
        identity_layout.addWidget(QLabel("Selected identity"))
        self.identity_name = QLineEdit()
        self.identity_name.setPlaceholderText("Select an identity above")
        self.identity_name.setEnabled(False)
        identity_layout.addWidget(self.identity_name, 1)
        self.rename_button = QPushButton("Rename")
        self.rename_button.setEnabled(False)
        self.rename_button.clicked.connect(self._rename_identity)
        self.delete_button = QPushButton("Delete")
        self.delete_button.setObjectName("dangerButton")
        self.delete_button.setEnabled(False)
        self.delete_button.clicked.connect(self._delete_identity)
        identity_layout.addWidget(self.rename_button)
        identity_layout.addWidget(self.delete_button)
        outer.addWidget(identity_card)

        retry_card = QFrame(objectName="sectionCard")
        retry_layout = QHBoxLayout(retry_card)
        retry_copy = QVBoxLayout()
        retry_copy.addWidget(QLabel("Enrollment recovery", objectName="sectionTitle"))
        retry_copy.addWidget(
            QLabel("Retry a failed web enrollment by its session ID.", objectName="hint")
        )
        self.retry_session = QLineEdit()
        self.retry_session.setPlaceholderText("Convex enrollment session ID")
        retry = QPushButton("Retry")
        retry.clicked.connect(self._retry_enrollment)
        retry_layout.addLayout(retry_copy)
        retry_layout.addWidget(self.retry_session, 1)
        retry_layout.addWidget(retry)
        outer.addWidget(retry_card)
        return panel

    def _recording_tab(self) -> QWidget:
        panel = QWidget()
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(9)

        recording_card = QFrame(objectName="sectionCard")
        recording_layout = QHBoxLayout(recording_card)
        recording_copy = QVBoxLayout()
        recording_copy.addWidget(QLabel("Record a paired action", objectName="sectionTitle"))
        recording_copy.addWidget(
            QLabel(
                "Press Record, perform one action, then Stop. Label the completed take below.",
                objectName="hint",
            )
        )
        self.recording_status = QLabel("Ready", objectName="hint")
        recording_copy.addWidget(self.recording_status)
        self.record_button = QPushButton("Record")
        self.record_button.setObjectName("dangerButton")
        self.record_button.clicked.connect(self._toggle_recording)
        recording_layout.addLayout(recording_copy, 1)
        recording_layout.addWidget(self.record_button)
        outer.addWidget(recording_card)

        library_header = QHBoxLayout()
        library_header.addWidget(QLabel("Recorded takes", objectName="sectionTitle"))
        library_header.addStretch(1)
        open_folder = QPushButton("Open folder")
        open_folder.clicked.connect(self._open_recordings_folder)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self._refresh_recording_library)
        library_header.addWidget(open_folder)
        library_header.addWidget(refresh)
        outer.addLayout(library_header)

        self.recording_list = QListWidget()
        self.recording_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.recording_list.itemSelectionChanged.connect(self._select_recording)
        outer.addWidget(self.recording_list, 1)

        label_card = QFrame(objectName="sectionCard")
        label_layout = QVBoxLayout(label_card)
        label_layout.addWidget(QLabel("Label selected take", objectName="sectionTitle"))
        self.recording_label = QComboBox()
        self.recording_label.setEditable(True)
        self.recording_label.setPlaceholderText("Choose or type what happened")
        self.recording_label.addItems(
            [
                "Entry",
                "Exit",
                "Approach then turn away",
                "No crossing",
                "Loiter near doorway",
                "Two people crossing",
                "Other",
            ]
        )
        self.recording_subject = QLineEdit()
        self.recording_subject.setPlaceholderText(
            "Who was in the take? e.g. Phanith, unknown person, two people"
        )
        self.recording_notes = QPlainTextEdit()
        self.recording_notes.setPlaceholderText(
            "Optional plain-language detail: walked in from outside, paused, turned left..."
        )
        self.recording_notes.setMaximumHeight(80)
        form = QFormLayout()
        form.addRow("Action", self.recording_label)
        form.addRow("Person", self.recording_subject)
        form.addRow("Notes", self.recording_notes)
        label_layout.addLayout(form)
        actions = QHBoxLayout()
        self.recording_path = QLabel("Select a completed take", objectName="hint")
        self.recording_path.setWordWrap(True)
        self.save_recording_label = QPushButton("Save label")
        self.save_recording_label.setObjectName("primaryButton")
        self.save_recording_label.clicked.connect(self._save_recording_label)
        self.delete_recording_button = QPushButton("Delete take")
        self.delete_recording_button.setObjectName("dangerButton")
        self.delete_recording_button.clicked.connect(self._delete_selected_recording)
        actions.addWidget(self.recording_path, 1)
        actions.addWidget(self.delete_recording_button)
        actions.addWidget(self.save_recording_label)
        label_layout.addLayout(actions)
        outer.addWidget(label_card)

        self._set_recording_editor_enabled(False)
        self._refresh_recording_library()
        return panel

    def _refresh_viewer_state(self, *, force: bool = False) -> None:
        interactive = self.recorder.active or _tcp_port_has_established_client(OPERATOR_VNC_PORT)
        if not force and interactive == self._interactive_refresh:
            return
        self._interactive_refresh = interactive
        self.preview_timer.setInterval(
            ACTIVE_PREVIEW_INTERVAL_MS if interactive else IDLE_PREVIEW_INTERVAL_MS
        )
        self.status_timer.setInterval(
            ACTIVE_STATUS_INTERVAL_MS if interactive else IDLE_STATUS_INTERVAL_MS
        )
        if interactive:
            # A newly connected viewer should not wait for the old idle timer.
            self._refresh_previews()
            self._refresh_status()

    def _refresh_previews(self) -> None:
        for slot_id, reader in self.readers.items():
            item = reader.read(after_sequence=self.sequences[slot_id])
            if item is None:
                continue
            self.sequences[slot_id] = item.sequence
            self.latest_previews[slot_id] = item
            label_size = self.preview_labels[slot_id].size()
            if label_size.width() > 0 and label_size.height() > 0:
                self.preview_labels[slot_id].setPixmap(
                    self._pixmap(item.frame).scaled(
                        label_size,
                        Qt.KeepAspectRatio,
                        Qt.FastTransformation,
                    )
                )
        if self.recorder.active and all(slot in self.latest_previews for slot in ("A", "B")):
            self.recorder.submit(
                self.latest_previews["A"],
                self.latest_previews["B"],
                tracks=self._recording_track_metadata(),
            )
        if self.recorder.active:
            elapsed = int(self.recorder.elapsed_seconds)
            self.recording_status.setText(
                f"Recording {elapsed // 60:02d}:{elapsed % 60:02d} | "
                f"{self.recorder.written_pairs} paired frames | "
                f"{self.recorder.dropped_pairs} writer drops"
            )
            if self.recorder.error:
                self.recording_status.setText(f"Recording error: {self.recorder.error}")
        self._refresh_lcd_preview()

    def _reset_previews(self) -> None:
        self.sequences = {"A": None, "B": None}
        self.latest_previews = {}
        for reader in self.readers.values():
            reader.close()
        for label in self.preview_labels.values():
            label.clear()
            label.setText("Waiting for preview")

    def _show_lcd_preview(self) -> None:
        """Open a read-only mirror of the physical portrait kiosk display."""
        if self.lcd_layout is None:
            # Keep the normal operator startup lightweight. OpenCV and the
            # portrait renderer are loaded only when the optional mirror is
            # actually requested.
            from . import kiosk_layout
            from .profile_images import load_profile_images, profile_image_directory_signature

            self.lcd_layout = kiosk_layout
            self._lcd_profile_loader = load_profile_images
            self._lcd_profile_signature = profile_image_directory_signature()
        if self.lcd_dialog is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("SmartCampus LCD preview")
            dialog.setModal(False)
            layout = QVBoxLayout(dialog)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
            label = QLabel("Waiting for kiosk preview", objectName="preview")
            label.setAlignment(Qt.AlignCenter)
            label.setFixedSize(LCD_MIRROR_WIDTH, LCD_MIRROR_HEIGHT)
            layout.addWidget(label)
            dialog.adjustSize()
            dialog.setFixedSize(dialog.sizeHint())
            self.lcd_dialog = dialog
            self.lcd_preview_label = label
        self.lcd_dialog.show()
        self.lcd_dialog.raise_()
        self.lcd_dialog.activateWindow()
        self._refresh_lcd_preview()

    def _refresh_lcd_preview(self) -> None:
        dialog = self.lcd_dialog
        label = self.lcd_preview_label
        if dialog is None or label is None or not dialog.isVisible():
            return

        status = self.last_status
        state = str((status or {}).get("state") or "offline")
        now = time.monotonic()
        if now - self._lcd_profile_checked_at >= 0.5:
            self._lcd_profile_checked_at = now
            from .profile_images import profile_image_directory_signature

            profile_signature = profile_image_directory_signature()
            if profile_signature != self._lcd_profile_signature:
                self._lcd_profile_signature = profile_signature
                self._lcd_profile_images = {}
                self._lcd_attendance_signature = None
                self._lcd_render_signature = None
        attendance_signature = self.lcd_layout.attendance_signature(status)
        signature = (
            state,
            tuple(
                self.latest_previews[slot_id].sequence
                if slot_id in self.latest_previews
                else None
                for slot_id in ("A", "B")
            ),
            self._lcd_profile_signature,
            attendance_signature,
        )
        if signature == self._lcd_render_signature and self._lcd_render_pixmap is not None:
            return

        engine_running = status is not None and state in {"starting", "running"}
        if not engine_running:
            message = "PIPELINE STARTING" if state == "starting" else "PIPELINE OFFLINE"
            canvas = self.lcd_layout.status_canvas(
                self.lcd_layout.KIOSK_WIDTH,
                self.lcd_layout.KIOSK_HEIGHT,
                message,
            )
        else:
            frames = {
                slot_id: (
                    self.latest_previews[slot_id].frame
                    if slot_id in self.latest_previews
                    else None
                )
                for slot_id in ("A", "B")
            }
            if all(frame is None for frame in frames.values()):
                canvas = self.lcd_layout.status_canvas(
                    self.lcd_layout.KIOSK_WIDTH,
                    self.lcd_layout.KIOSK_HEIGHT,
                    "WAITING FOR CAMERA FRAMES",
                )
            else:
                canvas = self.lcd_layout.portrait_canvas(
                    frames,
                    self.lcd_layout.KIOSK_WIDTH,
                    self.lcd_layout.KIOSK_HEIGHT,
                    status,
                    attendance_frame=self._lcd_attendance_frame(
                        status,
                        attendance_signature,
                    ),
                )
        self._lcd_render_pixmap = self._pixmap(canvas).scaled(
            label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self._lcd_render_signature = signature
        label.setPixmap(self._lcd_render_pixmap)

    def _lcd_attendance_frame(
        self,
        status: dict[str, Any] | None,
        signature: tuple[Any, ...],
    ) -> np.ndarray:
        if (
            self._lcd_attendance_canvas is None
            or self._lcd_attendance_signature != signature
        ):
            attendance_height = self.lcd_layout.portrait_attendance_height(
                self.lcd_layout.KIOSK_HEIGHT
            )
            if self._lcd_profile_loader is not None:
                self._lcd_profile_images = self._lcd_profile_loader(
                    self.lcd_layout.attendance_labels(status)
                )
            self._lcd_attendance_canvas = self.lcd_layout.attendance_canvas(
                self.lcd_layout.KIOSK_WIDTH,
                attendance_height,
                status,
                profile_images=self._lcd_profile_images,
            )
            self._lcd_attendance_signature = signature
        return self._lcd_attendance_canvas

    def _toggle_recording(self) -> None:
        if self.recorder.active:
            try:
                completed = self.recorder.stop()
            except Exception as exc:
                self._error(f"Stop recording: {exc}")
                return
            self.record_button.setText("Record")
            self.record_button.setObjectName("dangerButton")
            self.record_button.style().unpolish(self.record_button)
            self.record_button.style().polish(self.record_button)
            error = self.recorder.error
            self.recording_status.setText(
                f"Stopped | {self.recorder.written_pairs} paired frames"
                + (f" | {error}" if error else " | label this take below")
            )
            self._refresh_recording_library(select_path=completed)
            self._refresh_viewer_state(force=True)
            return

        if self.last_status is None:
            self._error("Start the SmartCampus engine before recording.")
            return
        if not all(slot in self.latest_previews for slot in ("A", "B")):
            self._error("Both camera previews must be available before recording.")
            return
        stale = [
            slot
            for slot, item in self.latest_previews.items()
            if slot in ("A", "B") and item.age_seconds > ENGINE_STALE_SECONDS
        ]
        if stale:
            self._error(f"Camera {' and '.join(stale)} preview is stale.")
            return
        try:
            session_dir = self.recorder.start(
                camera_metadata=self._recording_camera_metadata()
            )
        except Exception as exc:
            self._error(f"Start recording: {exc}")
            return
        self.selected_recording = None
        self.recording_list.clearSelection()
        self._set_recording_editor_enabled(False)
        self.record_button.setText("Stop recording")
        self.record_button.setObjectName("primaryButton")
        self.record_button.style().unpolish(self.record_button)
        self.record_button.style().polish(self.record_button)
        self.recording_status.setText(f"Recording to {session_dir.name}")
        self._refresh_viewer_state(force=True)

    def _recording_camera_metadata(self) -> dict[str, Any]:
        streams = (self.last_status or {}).get("streams") or {}
        metadata: dict[str, Any] = {}
        for slot in ("A", "B"):
            stream = streams.get(slot) or {}
            camera = stream.get("camera") or {}
            preview = self.latest_previews.get(slot)
            metadata[slot] = {
                "name": camera.get("name"),
                "role": camera.get("role"),
                "preview_width": int(preview.frame.shape[1]) if preview is not None else None,
                "preview_height": int(preview.frame.shape[0]) if preview is not None else None,
            }
        return metadata

    def _recording_track_metadata(self) -> dict[str, Any]:
        """Return only status tracks that exactly match the recorded preview.

        Status snapshots are deliberately rate-limited, while previews are
        asynchronous. Recording a nearby frame as if it were exact would make
        a later evaluator invent tracking errors, so mismatches are retained
        as an explicit no-observation sample instead.
        """
        streams = (self.last_status or {}).get("streams") or {}
        payload: dict[str, Any] = {}
        for slot_id in ("A", "B"):
            preview = self.latest_previews.get(slot_id)
            stream = streams.get(slot_id) or {}
            engine_frame_index = stream.get("frame_index")
            matched = (
                preview is not None
                and int(-1 if engine_frame_index is None else engine_frame_index)
                == preview.frame_index
            )
            payload[slot_id] = {
                "matched": matched,
                "frame_index": None if preview is None else preview.frame_index,
                "frame_size": stream.get("frame_size") if matched else None,
                "tracks": list(stream.get("tracks") or []) if matched else [],
            }
        return payload

    def _refresh_recording_library(self, *, select_path: Path | None = None) -> None:
        selected = select_path or self.selected_recording
        self.recording_list.clear()
        selected_item: QListWidgetItem | None = None
        for session_dir, manifest in list_recordings(self.recordings_dir):
            label = manifest.get("label") or {}
            classification = str(label.get("classification") or "").strip()
            state = str(manifest.get("state") or "unknown")
            duration = float(manifest.get("duration_seconds") or 0)
            pairs = int(manifest.get("paired_samples") or 0)
            heading = classification or "UNLABELED"
            item = QListWidgetItem(
                f"{heading}  |  {duration:.1f}s  |  {pairs} pairs  |  "
                f"{manifest.get('started_at', session_dir.name)}"
                + (f"  |  {state.upper()}" if state != "complete" else "")
            )
            item.setData(Qt.UserRole, str(session_dir))
            self.recording_list.addItem(item)
            if selected is not None and session_dir.resolve() == Path(selected).resolve():
                selected_item = item
        if selected_item is not None:
            self.recording_list.setCurrentItem(selected_item)
        elif self.recording_list.count() == 0:
            self.selected_recording = None
            self._set_recording_editor_enabled(False)

    def _select_recording(self) -> None:
        selected = self.recording_list.selectedItems()
        if not selected:
            self.selected_recording = None
            self._set_recording_editor_enabled(False)
            return
        session_dir = Path(str(selected[0].data(Qt.UserRole)))
        try:
            manifest = load_manifest(session_dir)
        except (OSError, ValueError, TypeError) as exc:
            self._error(f"Open recording: {exc}")
            return
        self.selected_recording = session_dir
        label = manifest.get("label") or {}
        classification = str(label.get("classification") or "")
        self.recording_label.setCurrentText(classification)
        if not classification:
            self.recording_label.setEditText("")
        self.recording_subject.setText(str(label.get("subject") or ""))
        self.recording_notes.setPlainText(str(label.get("notes") or ""))
        self.recording_path.setText(str(session_dir))
        self._set_recording_editor_enabled(
            not self.recorder.active and manifest.get("state") != "recording"
        )

    def _set_recording_editor_enabled(self, enabled: bool) -> None:
        self.recording_label.setEnabled(enabled)
        self.recording_subject.setEnabled(enabled)
        self.recording_notes.setEnabled(enabled)
        self.save_recording_label.setEnabled(enabled)
        self.delete_recording_button.setEnabled(enabled)

    def _save_recording_label(self) -> None:
        if self.selected_recording is None:
            return
        classification = self.recording_label.currentText().strip()
        if not classification:
            self._error("Choose or type an action label first.")
            return
        try:
            update_recording_label(
                self.selected_recording,
                classification=classification,
                subject=self.recording_subject.text(),
                notes=self.recording_notes.toPlainText(),
            )
        except (OSError, ValueError, TypeError) as exc:
            self._error(f"Save recording label: {exc}")
            return
        self.recording_status.setText(f"Saved label: {classification}")
        self._refresh_recording_library(select_path=self.selected_recording)

    def _delete_selected_recording(self) -> None:
        if self.selected_recording is None or self.recorder.active:
            return
        answer = QMessageBox.question(
            self,
            "Delete recorded take",
            f"Delete this take and both videos?\n\n{self.selected_recording.name}",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        try:
            delete_recording(self.recordings_dir, self.selected_recording)
        except (OSError, ValueError) as exc:
            self._error(f"Delete recording: {exc}")
            return
        self.selected_recording = None
        self.recording_status.setText("Take deleted")
        self._refresh_recording_library()

    def _open_recordings_folder(self) -> None:
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.recordings_dir.resolve())))

    @staticmethod
    def _pixmap(frame: np.ndarray) -> QPixmap:
        height, width = frame.shape[:2]
        image = QImage(
            frame.data,
            width,
            height,
            int(frame.strides[0]),
            QImage.Format_BGR888,
        )
        return QPixmap.fromImage(image)

    def _refresh_status(self) -> None:
        status = read_status(ipc_dir=self.ipc_dir, max_age_seconds=ENGINE_STALE_SECONDS)
        self.last_status = status
        if status is None:
            self.engine_pid = None
            self._reset_previews()
            self._set_engine_state("offline")
            self.error_banner.hide()
            self._metric("throughput", "OFFLINE", "Engine status is unavailable")
            self._refresh_lcd_preview()
            return

        pid = int(status["pid"]) if status.get("pid") is not None else None
        if pid != self.engine_pid:
            self.engine_pid = pid
            self._reset_previews()
            self.control_cache = {"A": [], "B": []}
            self.control_retry_at = {"A": 0.0, "B": 0.0}
            self.exposure_toggle_pending = {"A": None, "B": None}
            self.exposure_apply_timer.stop()
            self.exposure_enabled.setEnabled(True)
        state = str(status.get("state") or "unknown")
        self._set_engine_state(state, pid)
        error = status.get("error")
        self.error_banner.setText(str(error or ""))
        self.error_banner.setVisible(bool(error))

        streams = status.get("streams") or {}
        for slot_id in ("A", "B"):
            stream = streams.get(slot_id) or {}
            camera = stream.get("camera") or {}
            rate = (stream.get("processed") or {}).get("current_2s")
            capture_health = stream.get("capture_health") or {}
            capture = capture_health.get("capture") or {}
            freshness = capture_health.get("capture_freshness") or {}
            camera_rate = freshness.get("current_delivered_fps")
            if camera_rate is None:
                camera_rate = freshness.get("delivered_fps")
            if camera_rate is None:
                camera_rate = capture.get("current_2s")
            role = str(camera.get("role") or "").replace("_cam", "").upper()
            camera_name = _short_camera_name(camera.get("name"))
            resolution = self._stream_resolution(capture_health)
            self.preview_captions[slot_id].setText(
                f"{role or 'UNASSIGNED'} | {camera_name} | {resolution} | "
                f"camera {_number(camera_rate)} FPS | AI {_number(rate)} FPS"
            )
            index = 0 if slot_id == "A" else 1
            self.camera_slot.setItemText(
                index,
                f"Camera {slot_id} | {role.title() or 'Unassigned'} | "
                f"{camera.get('name', 'waiting')}",
            )

        self._update_health(status)
        self._update_enrollment(status.get("enrollment") or {})
        self._sync_exposure_checkbox()
        self._sync_live_exposure_controls(streams)
        if not self.control_cache[self._selected_slot()]:
            self._request_controls()
        self._refresh_lcd_preview()

    @staticmethod
    def _stream_resolution(capture_health: dict[str, Any]) -> str:
        info = capture_health.get("capture_info") or {}
        shape = info.get("frame_shape") or []
        if len(shape) >= 2:
            return f"{int(shape[1])}x{int(shape[0])}"
        width = info.get("width")
        height = info.get("height")
        return f"{int(width)}x{int(height)}" if width and height else "resolution --"

    def _set_engine_state(self, state: str, pid: Any = None) -> None:
        self.engine_state = state.lower()

    def _update_health(self, status: dict[str, Any]) -> None:
        streams = status.get("streams") or {}
        health = status.get("health") or {}
        combined = sum(
            float(((streams.get(slot) or {}).get("processed") or {}).get("current_2s") or 0)
            for slot in ("A", "B")
        )
        self._metric(
            "throughput",
            _number(combined, suffix=" frames/s"),
            f"two streams combined | target paired inference "
            f"{_number(health.get('target_pair_fps'))} batches/s | "
            f"uptime {_duration(health.get('uptime_seconds'))}",
        )
        ratio = float(health.get("batching_ratio") or 0)
        batch_rate = (health.get("batch_rate") or {}).get("current_2s")
        batch_wait = (health.get("global_stages") or {}).get("batch_wait_ms") or {}
        self._metric(
            "batching",
            _number(ratio * 100, decimals=0, suffix="%"),
            f"{_number(batch_rate)} batches/s | wait p50 "
            f"{_number(batch_wait.get('p50_30s'))} ms | batch size 2",
        )
        stages = health.get("global_stages") or {}
        self._stage_metric(
            "stage_batch_total",
            stages.get("batch_total_ms"),
            "End-to-end batch",
        )
        self._stage_metric("stage_yolo", stages.get("yolo_ms"), "YOLO")
        yolo_detail = self._stage_detail(stages.get("yolo_ms") or {})
        detections = stages.get("detection_count") or {}
        if detections.get("lifetime_count", 0):
            yolo_detail += (
                f" | detections {_number(detections.get('current_2s'), decimals=1)}"
                " per batch"
            )
        components = []
        for key, label in (
            ("yolo_preprocess_ms", "pre"),
            ("yolo_inference_ms", "TRT"),
            ("yolo_postprocess_ms", "post"),
        ):
            metric = stages.get(key) or {}
            value = metric.get("current_2s")
            if value is not None:
                components.append(f"{label} {_number(value)}")
        if components:
            yolo_detail += " | " + " / ".join(components) + " ms"
        yolo_detail += f" | task {str(health.get('yolo_task') or 'detect')}"
        self._metric("stage_yolo", self.metrics["stage_yolo"][0].text(), yolo_detail)
        self._stage_metric("stage_pose_decode", stages.get("pose_decode_ms"), "Pose output decode")
        self._stage_metric("stage_tracking", stages.get("tracking_ms"), "ByteTrack")
        tracking = stages.get("tracking_ms") or {}
        tracking_detail = self._stage_detail(tracking)
        active_tracks = stages.get("tracker_active_count") or {}
        lost_tracks = stages.get("tracker_lost_count") or {}
        tracking_detail += (
            f" | active {_number(active_tracks.get('current_2s'), decimals=1)}"
            f" | lost {_number(lost_tracks.get('current_2s'), decimals=1)}"
        )
        tracking_current = tracking.get("current_2s")
        self._metric(
            "stage_tracking",
            f"{_number(tracking_current if tracking_current is not None else tracking.get('p50_30s'))} ms",
            tracking_detail,
        )
        self._stage_metric("stage_preview", stages.get("preview_ms"), "Preview")
        self._stage_metric("stage_enrollment", stages.get("enrollment_ms"), "Enrollment")
        passage = status.get("passage") or {}
        passage_stage = stages.get("passage_ms") or {}
        if not passage.get("enabled"):
            self._metric(
                "stage_passage",
                "Disabled",
                "Enable a calibrated motion model to collect shadow evidence",
            )
        else:
            occupancy = passage.get("occupancy") or {}
            mode = "shadow" if passage.get("shadow_only", True) else "authoritative"
            recent_events = len(passage.get("events") or [])
            self._metric(
                "stage_passage",
                f"{_number(passage_stage.get('p50_30s'))} ms",
                f"{mode} | {passage.get('pending', 0)} pending | "
                f"{recent_events} recent | inside {occupancy.get('total', 0)}",
            )
        self._face_crop_metric(streams, str(health.get("face_path_mode") or "unknown"))
        self._stage_metric_stream("stage_quality", streams, "quality_ms", "Quality")
        self._stage_metric_stream("stage_adaface", streams, "adaface_ms", "AdaFace")
        self._stage_metric_stream("stage_matching", streams, "matching_ms", "Matching")
        self._stage_metric_stream("stage_exposure", streams, "exposure_ms", "Exposure")

        gpu_clock = health.get("gpu_clock_hz")
        emc_clock = health.get("emc_clock_hz")
        self._metric(
            "jetson_memory",
            f"{_number(_mib(health.get('memory_available_bytes')), decimals=0)} MiB free",
            f"{health.get('memory_pressure', 'unknown')} | total "
            f"{_number(_mib(health.get('memory_total_bytes')), decimals=0)} MiB | "
            f"used {_number(_mib(health.get('memory_used_bytes')), decimals=0)} MiB",
        )
        self._metric(
            "jetson_process",
            f"RSS {_number(_mib(health.get('process_rss_bytes')), decimals=0)} MiB",
            f"anon {_number(_mib(health.get('process_rss_anon_bytes')), decimals=0)} | "
            f"file {_number(_mib(health.get('process_rss_file_bytes')), decimals=0)} | "
            f"shmem {_number(_mib(health.get('process_rss_shmem_bytes')), decimals=0)}",
        )
        self._metric(
            "jetson_cuda",
            f"{_number(_mib(health.get('pytorch_cuda_allocated_bytes')), decimals=0)} / "
            f"{_number(_mib(health.get('pytorch_cuda_reserved_bytes')), decimals=0)} MiB",
            f"allocated / reserved | peak "
            f"{_number(_mib(health.get('pytorch_cuda_peak_reserved_bytes')), decimals=0)} MiB",
        )
        self._metric(
            "jetson_thermal",
            f"GPU {_number(health.get('gpu_temp_c'))} C",
            f"CPU {_number(health.get('cpu_temp_c'))} C | sustained target <70 C",
        )
        self._metric(
            "jetson_clock",
            f"GPU {_number(float(gpu_clock) / 1_000_000 if gpu_clock else None, decimals=0)} MHz",
            f"EMC {_number(float(emc_clock) / 1_000_000, decimals=0) + ' MHz' if emc_clock else 'not reported'} | "
            f"OC3 {health.get('oc3_count', '--')}",
        )
        self._metric(
            "jetson_swap",
            f"{_number(_mib(health.get('swap_used_bytes')), decimals=0)} MiB used",
            f"of {_number(_mib(health.get('swap_total_bytes')), decimals=0)} MiB swap",
        )
        self._metric(
            "jetson_uptime",
            _duration(health.get("uptime_seconds")),
            f"engine PID {status.get('pid', '--')} | state {status.get('state', 'unknown')}",
        )
        restart_count = sum(
            int(((streams.get(slot) or {}).get("capture_health") or {}).get("reader_restarts") or 0)
            for slot in ("A", "B")
        )
        self._metric(
            "jetson_recovery",
            f"{restart_count} camera restarts",
            f"engine error: {status.get('error') or 'none'}",
        )

    def _stage_metric(self, key: str, stage: dict[str, Any] | None, label: str) -> None:
        stage = stage or {}
        if not stage.get("lifetime_count"):
            self._metric(key, "0.0 ms", f"{label} has no observations in this run")
            return
        current = stage.get("current_2s")
        self._metric(
            key,
            f"{_number(current if current is not None else stage.get('p50_30s'))} ms",
            self._stage_detail(stage),
        )

    def _stage_metric_stream(
        self,
        key: str,
        streams: dict[str, Any],
        stage_name: str,
        label: str,
    ) -> None:
        values: list[str] = []
        observed: list[dict[str, Any]] = []
        for slot in ("A", "B"):
            stage = ((streams.get(slot) or {}).get("stages") or {}).get(stage_name) or {}
            if stage.get("lifetime_count"):
                observed.append(stage)
                values.append(f"{slot} {_number(stage.get('p50_30s'))}/{_number(stage.get('p95_30s'))} ms")
            else:
                values.append(f"{slot} --")
        if not observed:
            self._metric(key, "0.0 ms", f"{label} has no observations in this run")
            return
        p50 = max(float(stage.get("p50_30s") or 0) for stage in observed)
        p95 = max(float(stage.get("p95_30s") or 0) for stage in observed)
        current = max(float(stage.get("current_2s") or 0) for stage in observed)
        if p50 == 0 and p95 == 0 and current == 0:
            self._metric(key, "0.0 ms", "no work in the recent window | " + " | ".join(values))
            return
        self._metric(
            key,
            f"{current:.1f} ms",
            f"p95 {p95:.1f} ms | current {current:.1f} ms | " + " | ".join(values),
        )

    def _face_crop_metric(self, streams: dict[str, Any], mode: str) -> None:
        values: list[str] = []
        observed: list[dict[str, Any]] = []
        pose_attempts = 0
        pose_accepted = 0
        for slot in ("A", "B"):
            stream = streams.get(slot) or {}
            stage = (stream.get("stages") or {}).get("face_candidate_ms") or {}
            path = stream.get("face_path") or {}
            if stage.get("lifetime_count"):
                observed.append(stage)
                values.append(
                    f"{slot} {_number(stage.get('p50_30s'))}/"
                    f"{_number(stage.get('p95_30s'))} ms"
                )
            else:
                values.append(f"{slot} --")
            pose_attempts += int(path.get("pose_attempts") or 0)
            pose_accepted += int(path.get("pose_accepted") or 0)

        path_label = {
            "pose": "YOLO pose crop",
        }.get(mode, mode.replace("_", " "))
        outcome = f"{path_label} | usable {pose_accepted}/{pose_attempts} attempts"
        if not observed:
            self._metric("stage_face_crop", "0.0 ms", outcome + " | no recent work")
            return
        p95 = max(float(stage.get("p95_30s") or 0) for stage in observed)
        current = max(float(stage.get("current_2s") or 0) for stage in observed)
        self._metric(
            "stage_face_crop",
            f"{current:.1f} ms",
            f"{outcome} | p95 {p95:.1f} ms | " + " | ".join(values),
        )

    @staticmethod
    def _stage_detail(stage: dict[str, Any]) -> str:
        return (
            f"p50/p95 30s {_number(stage.get('p50_30s'))}/"
            f"{_number(stage.get('p95_30s'))} ms | current {_number(stage.get('current_2s'))} ms"
        )

    def _update_enrollment(self, enrollment: dict[str, Any]) -> None:
        count = int(enrollment.get("identity_count") or 0)
        result = str(enrollment.get("last_result") or enrollment.get("state") or "unknown")
        self._metric(
            "identity_registry",
            f"{count} identities",
            f"sync {result} | {enrollment.get('consecutive_failures', 0)} failures",
        )
        self.enrollment_state.setText(f"Sync {result} | {count} identities")
        labels = [str(value) for value in enrollment.get("identities") or []]
        existing = [self.identity_list.item(index).text() for index in range(self.identity_list.count())]
        if labels != existing:
            selected = self.identity_name.text() if self.identity_list.selectedItems() else None
            self.identity_list.clear()
            self.identity_list.addItems(labels)
            if selected in labels:
                matches = self.identity_list.findItems(selected, Qt.MatchExactly)
                if matches:
                    self.identity_list.setCurrentItem(matches[0])

    def _metric(self, key: str, value: str, detail: str) -> None:
        value_label, detail_label = self.metrics[key]
        value_label.setText(value)
        detail_label.setText(detail)

    def _tab_changed(self, index: int) -> None:
        if index == self.camera_tab_index:
            self._request_controls()
        elif index == self.recording_tab_index and not self.recorder.active:
            self._refresh_recording_library()

    def _camera_changed(self, _index: int) -> None:
        slot_id = self._selected_slot()
        if self.control_cache[slot_id]:
            self._render_controls(self.control_cache[slot_id])
        else:
            self._clear_control_form()
            self.controls_status.setText("Loading controls…")
        self._sync_exposure_checkbox()
        self._request_controls()

    def _sync_live_exposure_controls(self, streams: dict[str, Any]) -> None:
        if self.tabs.currentIndex() != self.camera_tab_index:
            return
        slot_id = self._selected_slot()
        exposure = (streams.get(slot_id) or {}).get("exposure") or {}
        focus = QApplication.focusWidget()
        for name, value in _live_exposure_control_values(exposure).items():
            editor = self.control_editors.get(name)
            if editor is None or name in self.auto_control_pending[slot_id]:
                continue
            if editor.hasFocus() or (focus is not None and editor.isAncestorOf(focus)):
                continue
            editor.blockSignals(True)
            self._set_editor_value(editor, value)
            editor.blockSignals(False)

    def _selected_slot(self) -> str:
        return str(self.camera_slot.currentData() or "A")

    def _request_controls(self, *, force: bool = False) -> None:
        if self.last_status is None:
            self.controls_status.setText("Engine is offline")
            return
        slot_id = self._selected_slot()
        if slot_id in self.controls_loading:
            return
        if not force and time.monotonic() < self.control_retry_at[slot_id]:
            return
        if self.control_cache[slot_id] and not force and self.tabs.currentIndex() != self.camera_tab_index:
            return
        self.controls_loading.add(slot_id)
        self.controls_status.setText(f"Loading camera {slot_id} controls…")

        def loaded(result: dict[str, Any]) -> None:
            self.controls_loading.discard(slot_id)
            self.control_retry_at[slot_id] = 0.0
            controls = list(result.get("controls") or [])
            self.control_cache[slot_id] = controls
            if self._selected_slot() == slot_id:
                self._render_controls(controls)
                self.controls_status.setText(f"{len(controls)} controls · live readback")

        def failed(_error: Exception) -> None:
            self.controls_loading.discard(slot_id)
            self.control_retry_at[slot_id] = time.monotonic() + 1.0
            if self._selected_slot() == slot_id:
                self.controls_status.setText("Camera is starting; controls will retryâ€¦")
                QTimer.singleShot(1000, self._request_controls)

        self._control(
            "camera.controls.get",
            {"slot_id": slot_id},
            loaded,
            error_callback=failed,
            label=f"Load camera {slot_id} controls",
        )

    def _render_controls(self, controls: list[dict[str, Any]]) -> None:
        self._clear_control_form()
        for control in controls:
            name = str(control.get("name") or "")
            label = str(control.get("label") or name.replace("_", " ").title())
            editor = self._control_editor(control, name)
            self.control_editors[name] = editor

            field = QWidget()
            field_layout = QHBoxLayout(field)
            field_layout.setContentsMargins(0, 0, 0, 0)
            field_layout.setSpacing(10)
            field_layout.addWidget(editor, 1)
            minimum = control.get("minimum")
            maximum = control.get("maximum")
            default = control.get("default")
            if minimum is not None and maximum is not None:
                hint_text = f"{minimum}–{maximum} · default {default}"
            elif default is not None:
                hint_text = f"default {default}"
            else:
                hint_text = ""
            if control.get("inactive"):
                hint_text = f"{hint_text} · inactive".strip(" ·")
            hint = QLabel(hint_text, objectName="hint")
            hint.setMinimumWidth(190)
            field_layout.addWidget(hint)
            self.controls_form.addRow(label, field)
        self._update_save_profile_button()

    def _control_editor(self, control: dict[str, Any], name: str) -> QWidget:
        control_type = str(control.get("type") or "int")
        value = control.get("value")
        if control_type == "bool":
            editor = QCheckBox("Enabled")
            editor.setChecked(bool(value))
            editor.stateChanged.connect(
                lambda _state, control_name=name, widget=editor:
                self._camera_control_changed(control_name, widget)
            )
        elif control_type in {"menu", "integer_menu"}:
            editor = QComboBox()
            for option in control.get("options") or []:
                editor.addItem(str(option.get("label") or option.get("value")), option.get("value"))
            selected = editor.findData(value)
            if selected >= 0:
                editor.setCurrentIndex(selected)
            editor.currentIndexChanged.connect(
                lambda _index, control_name=name, widget=editor:
                self._camera_control_changed(control_name, widget)
            )
        else:
            editor = QSpinBox()
            editor.setRange(
                int(control.get("minimum") if control.get("minimum") is not None else -2_147_483_647),
                int(control.get("maximum") if control.get("maximum") is not None else 2_147_483_647),
            )
            editor.setSingleStep(max(1, int(control.get("step") or 1)))
            editor.setValue(int(value or 0))
            editor.setGroupSeparatorShown(True)
            # Defer parsing until Enter or focus-out. Qt then emits valueChanged
            # only when the committed value actually differs, so merely
            # visiting a field cannot disable adaptive exposure.
            editor.setKeyboardTracking(False)
            editor.valueChanged.connect(
                lambda _value, control_name=name, widget=editor:
                self._camera_control_changed(control_name, widget)
            )
        editor.setEnabled(not bool(control.get("inactive") or control.get("read_only")))
        return editor

    def _clear_control_form(self) -> None:
        while self.controls_form.rowCount():
            self.controls_form.removeRow(0)
        self.control_editors.clear()
        self._update_save_profile_button()

    @staticmethod
    def _editor_value(editor: QWidget) -> Any:
        if isinstance(editor, QCheckBox):
            return 1 if editor.isChecked() else 0
        if isinstance(editor, QComboBox):
            return editor.currentData()
        if isinstance(editor, QSpinBox):
            return editor.value()
        raise TypeError(f"Unsupported camera control editor: {type(editor).__name__}")

    def _update_save_profile_button(self) -> None:
        self.save_profile_button.setEnabled(bool(self.pending_controls[self._selected_slot()]))

    def _camera_control_changed(self, name: str, editor: QWidget) -> None:
        if not editor.isEnabled():
            return
        slot_id = self._selected_slot()
        self.auto_control_pending[slot_id][name] = self._editor_value(editor)
        self.controls_status.setText("Applying camera change...")
        self.control_apply_timer.start(25)

    def _flush_auto_controls(self) -> None:
        pending = {
            slot: dict(values)
            for slot, values in self.auto_control_pending.items()
            if values
        }
        for values in self.auto_control_pending.values():
            values.clear()
        for slot_id, changes in pending.items():
            def apply_all(changes=changes, slot_id=slot_id) -> dict[str, Any]:
                readbacks: dict[str, Any] = {}
                for name, value in changes.items():
                    result = self._send_control(
                        "camera.controls.set",
                        {"slot_id": slot_id, "name": name, "value": value},
                    )
                    readbacks[name] = result["readback"]
                return readbacks

            def applied(readbacks: dict[str, Any], slot_id=slot_id) -> None:
                self.pending_controls[slot_id].update(readbacks)
                self.exposure_toggle_pending[slot_id] = None
                if self._selected_slot() == slot_id:
                    self.exposure_apply_timer.stop()
                if self._selected_slot() == slot_id:
                    self.exposure_enabled.blockSignals(True)
                    self.exposure_enabled.setChecked(False)
                    self.exposure_enabled.blockSignals(False)
                    self.exposure_enabled.setEnabled(True)
                    self.controls_status.setText(
                        f"Applied {len(readbacks)} control(s); adaptive exposure disabled"
                    )
                    self._request_controls(force=True)
                self._update_save_profile_button()

            self._submit(f"Apply camera {slot_id} controls", apply_all, applied)

    def _restore_defaults(self) -> None:
        controls = self.control_cache[self._selected_slot()]
        if not controls:
            return
        answer = QMessageBox.question(
            self,
            "Restore camera defaults",
            "Restore every writable camera control to its driver default?",
        )
        if answer != QMessageBox.Yes:
            return
        slot_id = self._selected_slot()
        for control in controls:
            name = str(control.get("name") or "")
            default = control.get("default")
            editor = self.control_editors.get(name)
            if editor is None or not editor.isEnabled() or default is None:
                continue
            editor.blockSignals(True)
            self._set_editor_value(editor, default)
            editor.blockSignals(False)
            self.auto_control_pending[slot_id][name] = self._editor_value(editor)
        self.controls_status.setText("Restoring driver defaults...")
        self.control_apply_timer.start(50)

    @staticmethod
    def _set_editor_value(editor: QWidget, value: Any) -> None:
        if isinstance(editor, QCheckBox):
            editor.setChecked(bool(value))
        elif isinstance(editor, QComboBox):
            index = editor.findData(value)
            if index >= 0:
                editor.setCurrentIndex(index)
        elif isinstance(editor, QSpinBox):
            editor.setValue(int(value))

    def _sync_exposure_checkbox(self) -> None:
        if self.last_status is None:
            return
        slot_id = self._selected_slot()
        pending = self.exposure_toggle_pending.get(slot_id)
        if pending is not None:
            enabled = pending
        else:
            stream = ((self.last_status.get("streams") or {}).get(slot_id) or {})
            enabled = bool(
                (stream.get("exposure") or {}).get("adaptive_exposure_enabled", False)
            )
        self.exposure_enabled.blockSignals(True)
        self.exposure_enabled.setChecked(enabled)
        self.exposure_enabled.blockSignals(False)

    def _exposure_changed(self, _state: int) -> None:
        if self.last_status is not None:
            slot_id = self._selected_slot()
            self.exposure_toggle_pending[slot_id] = self.exposure_enabled.isChecked()
            self.controls_status.setText("Pending exposure mode; applying shortly...")
            self.exposure_apply_timer.start(350)

    def _apply_exposure_mode(self) -> None:
        slot_id = self._selected_slot()
        desired = self.exposure_toggle_pending.get(slot_id)
        if desired is None:
            desired = self.exposure_enabled.isChecked()
        desired = bool(desired)
        self.exposure_toggle_pending[slot_id] = desired
        if self._selected_slot() == slot_id:
            self.exposure_enabled.setEnabled(False)

        def applied(result: dict[str, Any], slot_id=slot_id, desired=desired) -> None:
            # A newer toggle cannot normally arrive while the checkbox is
            # disabled, but do not discard it if a future caller changes the
            # selection or queues another request during IPC.
            if self.exposure_toggle_pending.get(slot_id) != desired:
                return
            self.exposure_toggle_pending[slot_id] = None
            acknowledged = bool(result.get("enabled", desired))
            if self._selected_slot() == slot_id:
                self.exposure_enabled.blockSignals(True)
                self.exposure_enabled.setChecked(acknowledged)
                self.exposure_enabled.blockSignals(False)
                self.exposure_enabled.setEnabled(True)
                mode = "enabled" if acknowledged else "disabled"
                self.controls_status.setText(f"Adaptive exposure {mode}")

        def failed(error: Exception, slot_id=slot_id, desired=desired) -> None:
            if self.exposure_toggle_pending.get(slot_id) != desired:
                return
            self.exposure_toggle_pending[slot_id] = None
            if self._selected_slot() == slot_id:
                self.exposure_enabled.setEnabled(True)
                self._sync_exposure_checkbox()
                self.controls_status.setText(f"Exposure mode failed: {error}")

        self._control(
            "camera.exposure.set_enabled",
            {"slot_id": slot_id, "enabled": desired},
            applied,
            error_callback=failed,
            label=f"Set camera {slot_id} exposure mode",
        )

    def _save_profile(self) -> None:
        slot_id = self._selected_slot()
        controls = dict(self.pending_controls[slot_id])
        if not controls:
            return

        def saved(_result: dict[str, Any]) -> None:
            self.pending_controls[slot_id].clear()
            self.controls_status.setText("Applied values saved to the startup profile")
            self._update_save_profile_button()

        self._control(
            "camera.profile.save",
            {"slot_id": slot_id, "controls": controls},
            saved,
            label=f"Save camera {slot_id} profile",
        )

    def _select_identity(self) -> None:
        items = self.identity_list.selectedItems()
        selected = bool(items)
        self.identity_name.setEnabled(selected)
        self.rename_button.setEnabled(selected)
        self.delete_button.setEnabled(selected)
        self.identity_name.setText(items[0].text() if selected else "")

    def _rename_identity(self) -> None:
        items = self.identity_list.selectedItems()
        new_label = self.identity_name.text().strip()
        if not items:
            return
        if not new_label:
            self._error("Identity name cannot be empty")
            return
        self._control(
            "identity.rename",
            {"old_label": items[0].text(), "new_label": new_label},
            label="Rename identity",
        )

    def _delete_identity(self) -> None:
        items = self.identity_list.selectedItems()
        if not items:
            return
        label = items[0].text()
        answer = QMessageBox.question(
            self,
            "Delete identity",
            f"Delete “{label}” from this device?\n\n"
            "The deletion is tombstoned so enrollment sync will not restore it.",
        )
        if answer == QMessageBox.Yes:
            self._control("identity.delete", {"label": label}, label="Delete identity")

    def _retry_enrollment(self) -> None:
        session_id = self.retry_session.text().strip()
        if not session_id:
            self._error("Enter the failed enrollment session ID")
            return
        self._control(
            "enrollment.retry",
            {"session_id": session_id},
            label="Retry enrollment",
        )

    def _run_service(self, action: str) -> None:
        self._submit(
            f"Engine {action}",
            lambda: _service_action(action),
            lambda result: self._set_engine_state(str(result["state"])),
        )

    def _send_control(self, action: str, params: dict[str, Any]) -> dict[str, Any]:
        response = send_control_request(
            self.control_path,
            ControlRequest.create(action, params),
            timeout=35.0 if action.startswith("identity.") else 8.0,
        )
        if not response.ok:
            raise RuntimeError(response.error or "Control request failed")
        return response.result or {}

    def _control(
        self,
        action: str,
        params: dict[str, Any],
        callback: Callable[[dict[str, Any]], None] | None = None,
        *,
        error_callback: Callable[[Exception], None] | None = None,
        label: str | None = None,
    ) -> None:
        self._submit(
            label or action,
            lambda: self._send_control(action, params),
            callback,
            error_callback,
        )

    def _submit(
        self,
        label: str,
        operation: Callable[[], Any],
        callback: Callable[[Any], None] | None = None,
        error_callback: Callable[[Exception], None] | None = None,
    ) -> None:
        self.tasks.append((label, self.executor.submit(operation), callback, error_callback))
        if not self.task_timer.isActive():
            self.task_timer.start(100)

    def _poll_tasks(self) -> None:
        pending: list[
            tuple[
                str,
                Future[Any],
                Callable[[Any], None] | None,
                Callable[[Exception], None] | None,
            ]
        ] = []
        for label, task, callback, error_callback in self.tasks:
            if not task.done():
                pending.append((label, task, callback, error_callback))
                continue
            try:
                result = task.result()
                if callback is not None:
                    callback(result)
            except Exception as exc:
                if error_callback is not None:
                    error_callback(exc)
                else:
                    self._error(f"{label}: {exc}")
        self.tasks = pending
        if not pending:
            self.task_timer.stop()

    def _error(self, message: str) -> None:
        QMessageBox.warning(self, "SmartCampus", str(message))

    def changeEvent(self, event: Any) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.WindowStateChange and self.isMinimized():
            QTimer.singleShot(0, self._restore_from_minimize)

    def _restore_from_minimize(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, event: Any) -> None:
        self.preview_timer.stop()
        self.status_timer.stop()
        self.viewer_timer.stop()
        self.task_timer.stop()
        if self.recorder.active:
            try:
                self.recorder.stop()
            except Exception:
                pass
        for reader in self.readers.values():
            reader.close()
        self.executor.shutdown(wait=False, cancel_futures=True)
        event.accept()


def run_operator(*, ipc_dir: Path | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = OperatorWindow(ipc_dir=default_ipc_dir() if ipc_dir is None else ipc_dir)
    window.showMaximized()
    return app.exec()
