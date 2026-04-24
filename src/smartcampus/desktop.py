from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .backends import backend_id_for_name
from .config import default_app_config, default_config_payload
from .runtime import SmartCampusRuntime

try:  # pragma: no cover - exercised manually when PySide6 is installed
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QAction, QImage, QPixmap
    from PySide6.QtWidgets import (
        QApplication,
        QComboBox,
        QFileDialog,
        QFormLayout,
        QGridLayout,
        QGroupBox,
        QHeaderView,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QListWidget,
        QListWidgetItem,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QScrollArea,
        QSlider,
        QSplitter,
        QStatusBar,
        QTableWidget,
        QTableWidgetItem,
        QTabWidget,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )
except ImportError:  # pragma: no cover - import guard only
    QApplication = None
    QWidget = object
    QMainWindow = object


def _bool_to_index(value: bool | None) -> int:
    if value is True:
        return 1
    if value is False:
        return 2
    return 0


def _index_to_bool(index: int) -> bool | None:
    if index == 1:
        return True
    if index == 2:
        return False
    return None


class _FloatSlider(QWidget):  # pragma: no cover - exercised in manual desktop runs
    def __init__(self, label: str, *, minimum: float, maximum: float, step: float, initial: float, decimals: int = 2) -> None:
        super().__init__()
        self.minimum = minimum
        self.maximum = maximum
        self.step = step
        self.decimals = decimals
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        head = QHBoxLayout()
        self.label_widget = QLabel(label)
        self.value_widget = QLabel()
        head.addWidget(self.label_widget)
        head.addStretch(1)
        head.addWidget(self.value_widget)
        layout.addLayout(head)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(int(round((maximum - minimum) / step)))
        self.slider.valueChanged.connect(self._sync_label)
        layout.addWidget(self.slider)
        self.set_value(initial)

    def _sync_label(self) -> None:
        self.value_widget.setText(f"{self.value():.{self.decimals}f}")

    def value(self) -> float:
        return self.minimum + (self.slider.value() * self.step)

    def set_value(self, value: float) -> None:
        bounded = min(self.maximum, max(self.minimum, value))
        self.slider.setValue(int(round((bounded - self.minimum) / self.step)))
        self._sync_label()


class _IntSlider(_FloatSlider):  # pragma: no cover - exercised in manual desktop runs
    def __init__(self, label: str, *, minimum: int, maximum: int, step: int, initial: int) -> None:
        super().__init__(label, minimum=float(minimum), maximum=float(maximum), step=float(step), initial=float(initial), decimals=0)

    def value(self) -> int:
        return int(round(super().value()))

    def set_value(self, value: int) -> None:
        super().set_value(float(value))


def _set_table_item(table: QTableWidget, row: int, column: int, value: Any) -> None:
    table.setItem(row, column, QTableWidgetItem("" if value is None else str(value)))


def _choose_file(parent: QWidget, *, caption: str, filter_text: str) -> str | None:
    path, _selected = QFileDialog.getOpenFileName(parent, caption, "", filter_text)
    return path or None


def _choose_save_file(parent: QWidget, *, caption: str, filter_text: str, default_name: str) -> str | None:
    path, _selected = QFileDialog.getSaveFileName(parent, caption, default_name, filter_text)
    return path or None


def build_run_config_from_preset(
    preset_config: dict,
    *,
    base_config: dict | None = None,
    person_confidence: float,
    hold_threshold: float,
    match_threshold: float,
    match_margin: float,
    min_face_size: int,
    face_check_interval: int
) -> dict:
    base = dict(base_config or {})
    return {
        "model": {
            **dict(base.get("model") or {}),
            **dict(preset_config.get("model") or {}),
            "person_confidence": round(person_confidence, 2),
        },
        "doorway": {
            **dict(base.get("doorway") or {}),
            **dict(preset_config.get("doorway") or {}),
        },
        "face": {
            **dict(base.get("face") or {}),
            **dict(preset_config.get("face") or {}),
            "hold_threshold": round(hold_threshold, 2),
            "match_threshold": round(match_threshold, 2),
            "match_margin": round(match_margin, 2),
            "min_face_size": int(min_face_size),
            "face_check_interval": int(face_check_interval),
        },
        "camera": dict(base.get("camera") or {}),
        "liveness": dict(base.get("liveness") or {}),
    }


def format_enrollment_session_summary(session: dict | None, fallback_text: str) -> str:
    if session is None:
        return fallback_text
    parts = [
        str(session.get("status") or "unknown"),
        f"{int(session.get('accepted_count') or 0)}/{int(session.get('target_count') or 0)}",
    ]
    instruction = session.get("instruction")
    if instruction:
        parts.append(str(instruction))
    rejection = session.get("latest_rejection_reason")
    if rejection:
        parts.append(str(rejection))
    return " | ".join(parts)


def format_metric_value(value: Any, *, decimals: int = 2, suffix: str = "") -> str:
    if value is None:
        return "--"
    try:
        return f"{float(value):.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return "--"


def format_work_split_parts(detect_ms: Any, face_ms: Any, render_ms: Any) -> tuple[str, str, str]:
    def _part(label: str, value: Any) -> str:
        if value is None:
            return f"{label} --"
        return f"{label} {float(value):.1f}"

    return (
        _part("det", detect_ms),
        _part("face", face_ms),
        _part("draw", render_ms),
    )


class DesktopWindow(QMainWindow):  # pragma: no cover - exercised in manual desktop runs
    def __init__(self, runtime: SmartCampusRuntime) -> None:
        super().__init__()
        self.runtime = runtime
        self.presets: list[dict] = []
        self.events: list[dict] = []
        self.suites: list[dict] = []
        self.tracks: list[dict] = []
        self.frame_history: list[dict] = []
        self.frame_cache: dict[int, bytes] = {}
        self.current_job_id: str | None = None
        self.stopping_job_id: str | None = None
        self.current_job_payload: dict | None = None
        self.current_frame_index = 0
        self.current_video_path: str | None = None
        self.current_camera_devices: list[dict] = []
        self.preview_active = False
        self.preview_camera_index: int | None = None
        self.preview_metrics: dict[str, float | int | str | None] = {}
        self.preview_frame_times: list[float] = []
        self.display_fps_cap: int | None = None
        self.ui_refresh_frames = 0
        self.last_selected_case_id: str | None = None

        self.setWindowTitle("SmartCampus Desktop Harness")
        self.resize(1680, 980)
        self._build_ui()
        self._apply_style()
        self._create_menu()

        self.refresh_timer = QTimer(self)
        self.refresh_timer.setInterval(50)
        self.refresh_timer.timeout.connect(self._refresh_loop)
        self.refresh_timer.start()

        self.ui_timer = QTimer(self)
        self.ui_timer.setInterval(1000)
        self.ui_timer.timeout.connect(self._flush_ui_fps)
        self.ui_timer.start()

        self.preview_timer = QTimer(self)
        self.preview_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.preview_timer.setInterval(16)
        self.preview_timer.timeout.connect(self._tick_camera_preview)

        self.stage_timer = QTimer(self)
        self.stage_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.stage_timer.setInterval(16)
        self.stage_timer.timeout.connect(self._tick_live_stage)
        self.stage_timer.start()

        self._refresh_presets()
        self._refresh_runtime_state()
        self._refresh_benchmarks()

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(14, 14, 14, 14)
        root_layout.setSpacing(14)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(splitter)

        stage_panel = QWidget()
        stage_layout = QVBoxLayout(stage_panel)
        stage_layout.setSpacing(10)

        stage_head = QHBoxLayout()
        title = QLabel("SmartCampus Benchmark Harness")
        title.setObjectName("stageTitle")
        self.status_chip = QLabel("idle")
        self.status_chip.setObjectName("statusChip")
        stage_head.addWidget(title)
        stage_head.addStretch(1)
        stage_head.addWidget(self.status_chip)
        stage_layout.addLayout(stage_head)

        self.stage_label = QLabel("No run active")
        self.stage_label.setObjectName("stageLabel")
        self.stage_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.stage_label.setMinimumSize(960, 540)
        stage_layout.addWidget(self.stage_label, 1)

        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setEnabled(False)
        self.frame_slider.valueChanged.connect(self._select_frame_index)
        stage_layout.addWidget(self.frame_slider)

        self.frame_summary = QLabel("No frame selected")
        self.frame_summary.setObjectName("muted")
        stage_layout.addWidget(self.frame_summary)

        splitter.addWidget(stage_panel)

        side_panel = QWidget()
        side_layout = QVBoxLayout(side_panel)
        side_layout.setSpacing(12)
        side_panel.setMinimumWidth(520)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._wrap_tab_content(self._build_run_tab()), "Run")
        self.tabs.addTab(self._wrap_tab_content(self._build_enrollment_tab()), "Enrollment")
        self.tabs.addTab(self._wrap_tab_content(self._build_benchmark_tab()), "Benchmark")
        side_layout.addWidget(self.tabs)
        splitter.addWidget(side_panel)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([1420, 560])

        self.setCentralWidget(root)
        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        self.status_message = QLabel("Ready")
        status_bar.addPermanentWidget(self.status_message, 1)

    def _wrap_tab_content(self, content: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        return scroll

    def _build_collapsible_group(self, title: str, *, expanded: bool = False) -> tuple[QGroupBox, QVBoxLayout]:
        group = QGroupBox(title)
        layout = QVBoxLayout(group)
        header = QHBoxLayout()
        header.addStretch(1)
        toggle = QPushButton("Hide" if expanded else "Show")
        toggle.setCheckable(True)
        toggle.setChecked(expanded)
        toggle.setMinimumWidth(68)
        header.addWidget(toggle)
        layout.addLayout(header)

        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(8)
        body.setVisible(expanded)
        layout.addWidget(body)

        def _sync(visible: bool) -> None:
            body.setVisible(visible)
            toggle.setText("Hide" if visible else "Show")

        toggle.toggled.connect(_sync)
        return group, body_layout

    def _build_run_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 10, 0)
        layout.setSpacing(12)

        source_group = QGroupBox("Source")
        source_form = QFormLayout(source_group)
        self.source_mode = QComboBox()
        self.source_mode.addItems(["Camera", "Video"])
        self.source_mode.currentTextChanged.connect(self._sync_source_mode)
        source_form.addRow("Mode", self.source_mode)

        camera_row = QHBoxLayout()
        self.camera_index = QComboBox()
        self.camera_index.currentIndexChanged.connect(self._preview_selected_camera)
        self.refresh_cameras_button = QPushButton("Refresh")
        self.refresh_cameras_button.clicked.connect(self._refresh_cameras)
        camera_row.addWidget(self.camera_index, 1)
        camera_row.addWidget(self.refresh_cameras_button)
        source_form.addRow("Camera", camera_row)
        self.display_fps_cap_combo = QComboBox()
        self.display_fps_cap_combo.addItem("Auto", None)
        for fps_cap in (10, 15, 20, 24, 30, 45, 60):
            self.display_fps_cap_combo.addItem(f"{fps_cap} FPS", fps_cap)
        self.display_fps_cap_combo.currentIndexChanged.connect(self._sync_display_fps_cap)
        source_form.addRow("Display cap", self.display_fps_cap_combo)
        self.camera_hint = QLabel("Refresh cameras, then select one to identify it visually.")
        self.camera_hint.setWordWrap(True)
        self.camera_hint.setObjectName("muted")
        source_form.addRow("", self.camera_hint)

        video_row = QHBoxLayout()
        self.video_path_label = QLabel("No clip selected")
        self.video_path_label.setObjectName("muted")
        self.pick_video_button = QPushButton("Choose Clip")
        self.pick_video_button.clicked.connect(self._pick_video_file)
        video_row.addWidget(self.video_path_label, 1)
        video_row.addWidget(self.pick_video_button)
        source_form.addRow("Clip", video_row)
        layout.addWidget(source_group)

        run_actions = QHBoxLayout()
        self.start_button = QPushButton("Start Run")
        self.start_button.clicked.connect(self._start_run)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self._stop_run)
        run_actions.addWidget(self.start_button)
        run_actions.addWidget(self.stop_button)
        layout.addLayout(run_actions)

        metrics_group = QGroupBox("Live Diagnostics")
        metrics_layout = QGridLayout(metrics_group)
        self.metric_source_fps_current = QLabel("--")
        self.metric_source_fps_average = QLabel("--")
        self.metric_reported_fps_current = QLabel("--")
        self.metric_reported_fps_average = QLabel("--")
        self.metric_unique_fps_current = QLabel("--")
        self.metric_unique_fps_average = QLabel("--")
        self.metric_processed_fps_current = QLabel("--")
        self.metric_processed_fps_average = QLabel("--")
        self.metric_latency_current = QLabel("--")
        self.metric_latency_average = QLabel("--")
        self.metric_track_count = QLabel("--")
        self.metric_pacing = QLabel("--")
        self.metric_worksplit_detect = QLabel("det --")
        self.metric_worksplit_face = QLabel("face --")
        self.metric_worksplit_render = QLabel("draw --")
        self.metric_resolution = QLabel("--")
        self.metric_source_fps_title = QLabel("Delivered FPS")
        self.metric_reported_fps_title = QLabel("Camera FPS")
        metrics_layout.addWidget(QLabel("Current"), 0, 1)
        metrics_layout.addWidget(QLabel("Avg"), 0, 2)
        metrics_layout.addWidget(QLabel("Current"), 0, 4)
        metrics_layout.addWidget(QLabel("Avg"), 0, 5)
        metrics_layout.addWidget(self.metric_source_fps_title, 1, 0)
        metrics_layout.addWidget(self.metric_source_fps_current, 1, 1)
        metrics_layout.addWidget(self.metric_source_fps_average, 1, 2)
        metrics_layout.addWidget(self.metric_reported_fps_title, 1, 3)
        metrics_layout.addWidget(self.metric_reported_fps_current, 1, 4)
        metrics_layout.addWidget(self.metric_reported_fps_average, 1, 5)
        metrics_layout.addWidget(QLabel("Fresh FPS"), 2, 0)
        metrics_layout.addWidget(self.metric_unique_fps_current, 2, 1)
        metrics_layout.addWidget(self.metric_unique_fps_average, 2, 2)
        metrics_layout.addWidget(QLabel("Pipeline FPS"), 2, 3)
        metrics_layout.addWidget(self.metric_processed_fps_current, 2, 4)
        metrics_layout.addWidget(self.metric_processed_fps_average, 2, 5)
        metrics_layout.addWidget(QLabel("Visible Tracks"), 3, 0)
        metrics_layout.addWidget(self.metric_track_count, 3, 1, 1, 2)
        metrics_layout.addWidget(QLabel("Latency"), 3, 3)
        metrics_layout.addWidget(self.metric_latency_current, 3, 4)
        metrics_layout.addWidget(self.metric_latency_average, 3, 5)
        metrics_layout.addWidget(QLabel("Pacing"), 4, 0)
        metrics_layout.addWidget(self.metric_pacing, 4, 1, 1, 2)
        metrics_layout.addWidget(QLabel("Work split"), 4, 3)
        worksplit_widget = QWidget()
        worksplit_layout = QHBoxLayout(worksplit_widget)
        worksplit_layout.setContentsMargins(0, 0, 0, 0)
        worksplit_layout.setSpacing(8)
        worksplit_layout.addWidget(self.metric_worksplit_detect)
        worksplit_layout.addWidget(self.metric_worksplit_face)
        worksplit_layout.addWidget(self.metric_worksplit_render)
        worksplit_layout.addStretch(1)
        metrics_layout.addWidget(worksplit_widget, 4, 4, 1, 2)
        metrics_layout.addWidget(QLabel("Source"), 5, 0)
        metrics_layout.addWidget(self.metric_resolution, 5, 1, 1, 5)
        for metric_label in (
            self.metric_source_fps_current,
            self.metric_source_fps_average,
            self.metric_reported_fps_current,
            self.metric_reported_fps_average,
            self.metric_unique_fps_current,
            self.metric_unique_fps_average,
            self.metric_processed_fps_current,
            self.metric_processed_fps_average,
            self.metric_latency_current,
            self.metric_latency_average,
            self.metric_worksplit_detect,
            self.metric_worksplit_face,
            self.metric_worksplit_render,
        ):
            metric_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            metric_label.setMinimumWidth(82)
        layout.addWidget(metrics_group)

        tracks_group = QGroupBox("Face / Track Status")
        tracks_layout = QVBoxLayout(tracks_group)
        self.track_table = QTableWidget(0, 8)
        self.track_table.setHorizontalHeaderLabels(["Track", "Label", "Decision", "Candidate", "Score", "Fresh", "Usable", "Reason"])
        self.track_table.verticalHeader().setVisible(False)
        self.track_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.track_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.track_table.setMinimumHeight(220)
        self.track_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.track_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.track_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.track_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.track_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.track_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.track_table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        self.track_table.horizontalHeader().setSectionResizeMode(7, QHeaderView.ResizeMode.Interactive)
        self.track_table.horizontalHeader().setStretchLastSection(False)
        self.track_table.setColumnWidth(7, 220)
        self.track_table.itemSelectionChanged.connect(self._sync_selected_track)
        tracks_layout.addWidget(self.track_table)
        layout.addWidget(tracks_group)

        enrollment_group = QGroupBox("Guided Enrollment")
        enrollment_form = QFormLayout(enrollment_group)
        self.enrollment_track = QComboBox()
        self.enrollment_track.currentIndexChanged.connect(self._sync_selected_enrollment_track)
        self.enrollment_label = QLineEdit()
        enrollment_buttons = QHBoxLayout()
        self.enrollment_start = QPushButton("Start")
        self.enrollment_start.clicked.connect(self._start_guided_enrollment)
        self.enrollment_cancel = QPushButton("Cancel")
        self.enrollment_cancel.clicked.connect(self._cancel_guided_enrollment)
        self.enrollment_commit = QPushButton("Commit")
        self.enrollment_commit.clicked.connect(self._commit_guided_enrollment)
        enrollment_buttons.addWidget(self.enrollment_start)
        enrollment_buttons.addWidget(self.enrollment_cancel)
        enrollment_buttons.addWidget(self.enrollment_commit)
        self.session_summary = QLabel("No active enrollment session")
        self.session_summary.setWordWrap(True)
        self.session_summary.setObjectName("muted")
        enrollment_form.addRow("Track", self.enrollment_track)
        enrollment_form.addRow("Label", self.enrollment_label)
        enrollment_form.addRow("Actions", enrollment_buttons)
        enrollment_form.addRow("State", self.session_summary)
        layout.addWidget(enrollment_group)

        event_group = QGroupBox("Events")
        event_layout = QVBoxLayout(event_group)
        self.event_list = QListWidget()
        self.event_list.setMinimumHeight(140)
        event_layout.addWidget(self.event_list)
        layout.addWidget(event_group)

        preset_group, preset_layout = self._build_collapsible_group("Model Presets", expanded=False)
        self.preset_list = QListWidget()
        self.preset_list.setMinimumHeight(156)
        self.preset_list.setWordWrap(True)
        self.preset_list.currentRowChanged.connect(self._on_preset_selected)
        self.preset_description = QLabel("")
        self.preset_description.setWordWrap(True)
        self.preset_description.setObjectName("muted")
        preset_layout.addWidget(self.preset_list)
        preset_layout.addWidget(self.preset_description)
        layout.addWidget(preset_group)

        tune_group, tune_layout = self._build_collapsible_group("Run Config", expanded=False)
        defaults = default_app_config()
        self.person_confidence = _FloatSlider("Person confidence", minimum=0.1, maximum=0.9, step=0.01, initial=defaults.model.person_confidence)
        self.hold_threshold = _FloatSlider("Face hold threshold", minimum=0.2, maximum=0.8, step=0.01, initial=defaults.face.hold_threshold)
        self.match_threshold = _FloatSlider("Face match threshold", minimum=0.2, maximum=0.9, step=0.01, initial=defaults.face.match_threshold)
        self.match_margin = _FloatSlider("Face match margin", minimum=0.0, maximum=0.2, step=0.01, initial=defaults.face.match_margin)
        self.min_face_size = _IntSlider("Min face size", minimum=32, maximum=160, step=2, initial=defaults.face.min_face_size)
        self.face_check_interval = _IntSlider("Face check interval", minimum=1, maximum=6, step=1, initial=defaults.face.face_check_interval)
        for slider in (
            self.person_confidence,
            self.hold_threshold,
            self.match_threshold,
            self.match_margin,
            self.min_face_size,
            self.face_check_interval,
        ):
            tune_layout.addWidget(slider)
        layout.addWidget(tune_group)
        layout.addStretch(1)
        return tab

    def _build_enrollment_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 10, 0)
        layout.setSpacing(12)

        backend_group = QGroupBox("Backend Enrollment Memory")
        backend_layout = QVBoxLayout(backend_group)
        self.enrollment_backend_label = QLabel("No preset selected")
        self.enrollment_backend_label.setObjectName("muted")
        backend_actions = QHBoxLayout()
        self.import_enrollment_button = QPushButton("Import JSON")
        self.import_enrollment_button.clicked.connect(self._import_enrollment_json)
        self.export_enrollment_button = QPushButton("Export JSON")
        self.export_enrollment_button.clicked.connect(self._export_enrollment_json)
        self.clear_enrollment_button = QPushButton("Clear")
        self.clear_enrollment_button.clicked.connect(self._clear_enrollment_store)
        backend_actions.addWidget(self.import_enrollment_button)
        backend_actions.addWidget(self.export_enrollment_button)
        backend_actions.addWidget(self.clear_enrollment_button)
        backend_layout.addWidget(self.enrollment_backend_label)
        backend_layout.addLayout(backend_actions)
        layout.addWidget(backend_group)

        identities_group = QGroupBox("Registered Identities")
        identities_layout = QVBoxLayout(identities_group)
        self.identity_table = QTableWidget(0, 2)
        self.identity_table.setHorizontalHeaderLabels(["Label", "Embeddings"])
        self.identity_table.verticalHeader().setVisible(False)
        self.identity_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.identity_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.identity_table.setMinimumHeight(320)
        self.identity_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.identity_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.identity_table.itemSelectionChanged.connect(self._sync_identity_selection)
        identities_layout.addWidget(self.identity_table)
        rename_row = QHBoxLayout()
        self.identity_name = QLineEdit()
        self.rename_identity_button = QPushButton("Rename")
        self.rename_identity_button.clicked.connect(self._rename_identity)
        self.delete_identity_button = QPushButton("Delete")
        self.delete_identity_button.clicked.connect(self._delete_identity)
        rename_row.addWidget(self.identity_name, 1)
        rename_row.addWidget(self.rename_identity_button)
        rename_row.addWidget(self.delete_identity_button)
        identities_layout.addLayout(rename_row)
        layout.addWidget(identities_group)
        layout.addStretch(1)
        return tab

    def _build_benchmark_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 10, 0)
        layout.setSpacing(12)

        event_group = QGroupBox("Benchmark Events")
        event_layout = QVBoxLayout(event_group)
        self.event_title = QLineEdit()
        self.event_title.setPlaceholderText("Event title")
        self.event_notes = QTextEdit()
        self.event_notes.setPlaceholderText("Notes")
        self.create_event_button = QPushButton("Create Event")
        self.create_event_button.clicked.connect(self._create_benchmark_event)
        self.benchmark_event_list = QListWidget()
        self.benchmark_event_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.benchmark_event_list.setMinimumHeight(180)
        event_layout.addWidget(self.event_title)
        event_layout.addWidget(self.event_notes)
        event_layout.addWidget(self.create_event_button)
        event_layout.addWidget(self.benchmark_event_list)
        layout.addWidget(event_group)

        view_group = QGroupBox("Views And Suites")
        view_layout = QVBoxLayout(view_group)
        view_form = QFormLayout()
        self.view_label = QLineEdit()
        self.view_camera_role = QComboBox()
        self.view_camera_role.addItems(["standalone", "inside_cam", "outside_cam"])
        self.view_direction = QComboBox()
        self.view_direction.addItems(["entry", "exit"])
        self.add_view_button = QPushButton("Add View From Clip")
        self.add_view_button.clicked.connect(self._add_benchmark_view)
        view_form.addRow("View label", self.view_label)
        view_form.addRow("Camera role", self.view_camera_role)
        view_form.addRow("Direction", self.view_direction)
        view_layout.addLayout(view_form)
        view_layout.addWidget(self.add_view_button)

        self.suite_name = QLineEdit()
        self.suite_name.setPlaceholderText("Suite name")
        self.suite_preset_list = QListWidget()
        self.suite_preset_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.suite_preset_list.setMinimumHeight(140)
        self.stress_preset_list = QListWidget()
        self.stress_preset_list.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        self.stress_preset_list.setMinimumHeight(120)
        self.create_suite_button = QPushButton("Create Suite")
        self.create_suite_button.clicked.connect(self._create_benchmark_suite)
        view_layout.addWidget(QLabel("Suite presets"))
        view_layout.addWidget(self.suite_preset_list)
        view_layout.addWidget(QLabel("Stress presets"))
        view_layout.addWidget(self.stress_preset_list)
        view_layout.addWidget(self.suite_name)
        view_layout.addWidget(self.create_suite_button)
        layout.addWidget(view_group)

        suite_group = QGroupBox("Suites And Review")
        suite_layout = QVBoxLayout(suite_group)
        self.suite_list = QListWidget()
        self.suite_list.setMinimumHeight(140)
        self.suite_list.currentRowChanged.connect(self._on_suite_selected)
        self.case_table = QTableWidget(0, 6)
        self.case_table.setHorizontalHeaderLabels(["Case", "Preset", "View", "Status", "Events", "Known"])
        self.case_table.verticalHeader().setVisible(False)
        self.case_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.case_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.case_table.setMinimumHeight(220)
        self.case_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.case_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.case_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.case_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.case_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.case_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.case_table.itemSelectionChanged.connect(self._on_case_selected)
        review_form = QFormLayout()
        self.review_identity = QComboBox()
        self.review_direction = QComboBox()
        self.review_usable = QComboBox()
        for combo in (self.review_identity, self.review_direction, self.review_usable):
            combo.addItems(["Unset", "Yes", "No"])
        self.review_notes = QTextEdit()
        self.review_notes.setPlaceholderText("Review notes")
        self.save_review_button = QPushButton("Save Review")
        self.save_review_button.clicked.connect(self._save_case_review)
        review_form.addRow("Identity correct", self.review_identity)
        review_form.addRow("Direction correct", self.review_direction)
        review_form.addRow("Usable for prod", self.review_usable)
        review_form.addRow("Notes", self.review_notes)
        suite_layout.addWidget(self.suite_list)
        suite_layout.addWidget(self.case_table)
        suite_layout.addLayout(review_form)
        suite_layout.addWidget(self.save_review_button)
        layout.addWidget(suite_group)
        layout.addStretch(1)
        return tab

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QWidget {
              background: #171413;
              color: #efe8d6;
              font-family: 'Segoe UI';
              font-size: 13px;
            }
            QMainWindow::separator {
              background: #2a221f;
              width: 1px;
              height: 1px;
            }
            QGroupBox {
              border: 1px solid #3a302b;
              border-radius: 12px;
              margin-top: 8px;
              padding: 12px;
              font-weight: 600;
              color: #f3ecd6;
              background: #1e1a18;
            }
            QGroupBox::title {
              subcontrol-origin: margin;
              left: 10px;
              padding: 0 4px;
            }
            QPushButton {
              background: #2b2320;
              border: 1px solid #57453f;
              border-radius: 10px;
              padding: 8px 12px;
            }
            QPushButton:hover {
              border-color: #d69a4f;
            }
            QLineEdit, QTextEdit, QListWidget, QTableWidget, QComboBox {
              background: #120f0e;
              border: 1px solid #3e332f;
              border-radius: 8px;
              padding: 6px;
            }
            QScrollArea {
              border: none;
              background: transparent;
            }
            QScrollBar:vertical {
              background: #130f0e;
              width: 12px;
              margin: 2px 0 2px 0;
              border-radius: 6px;
            }
            QScrollBar::handle:vertical {
              background: #4a3a34;
              min-height: 28px;
              border-radius: 6px;
            }
            QScrollBar::handle:vertical:hover {
              background: #6b5145;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
              height: 0px;
              background: transparent;
              border: none;
            }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
              background: transparent;
            }
            QScrollBar:horizontal {
              background: #130f0e;
              height: 12px;
              margin: 0 2px 0 2px;
              border-radius: 6px;
            }
            QScrollBar::handle:horizontal {
              background: #4a3a34;
              min-width: 28px;
              border-radius: 6px;
            }
            QScrollBar::handle:horizontal:hover {
              background: #6b5145;
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
              width: 0px;
              background: transparent;
              border: none;
            }
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
              background: transparent;
            }
            QHeaderView::section {
              background: #241d1a;
              border: none;
              border-bottom: 1px solid #403530;
              padding: 6px;
            }
            QTabWidget::pane {
              border: none;
            }
            QTabWidget::tab-bar {
              alignment: right;
            }
            QTabBar::tab {
              background: #201a18;
              border: 1px solid #403530;
              border-bottom: none;
              border-top-left-radius: 10px;
              border-top-right-radius: 10px;
              padding: 8px 14px;
              margin-right: 4px;
            }
            QTabBar::tab:selected {
              background: #2d2522;
              color: #f9f1d8;
            }
            QLabel#stageTitle {
              font-size: 22px;
              font-weight: 700;
            }
            QLabel#statusChip {
              background: #40312a;
              border-radius: 11px;
              padding: 4px 10px;
              color: #ffd37b;
              font-weight: 700;
            }
            QLabel#stageLabel {
              border: 1px solid #3c322d;
              border-radius: 18px;
              background: #0f0d0c;
            }
            QLabel#muted {
              color: #b2a492;
            }
            """
        )

    def _create_menu(self) -> None:
        open_action = QAction("Open Clip", self)
        open_action.triggered.connect(self._pick_video_file)
        export_action = QAction("Export Enrollment", self)
        export_action.triggered.connect(self._export_enrollment_json)
        menubar = self.menuBar()
        file_menu = menubar.addMenu("File")
        file_menu.addAction(open_action)
        file_menu.addAction(export_action)

    def _show_error(self, message: str) -> None:
        self.status_message.setText(message)
        QMessageBox.critical(self, "SmartCampus", message)

    def _show_info(self, message: str) -> None:
        self.status_message.setText(message)

    def _refresh_presets(self) -> None:
        payload = self.runtime.get_model_presets()
        self.presets = payload["presets"]
        self.preset_list.clear()
        self.suite_preset_list.clear()
        for preset in self.presets:
            item = QListWidgetItem(f"{preset['label']}\n{preset['description']}")
            item.setData(Qt.ItemDataRole.UserRole, preset)
            if not preset["available"]:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                item.setText(f"{item.text()}\nUnavailable: {preset['reason']}")
            self.preset_list.addItem(item)
            suite_item = QListWidgetItem(preset["label"])
            suite_item.setData(Qt.ItemDataRole.UserRole, preset["id"])
            self.suite_preset_list.addItem(suite_item)

        if self.presets:
            default_index = next((index for index, preset in enumerate(self.presets) if preset["id"] == "yolo26s-bytetrack-adaface-efficient"), 0)
            self.preset_list.setCurrentRow(default_index)

        self.stress_preset_list.clear()
        for preset in self.runtime.list_stress_presets()["stress_presets"]:
            item = QListWidgetItem(f"{preset['label']} - {preset['description']}")
            item.setData(Qt.ItemDataRole.UserRole, preset["id"])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.stress_preset_list.addItem(item)

    def _refresh_runtime_state(self) -> None:
        self._stop_camera_preview()
        self._refresh_cameras()
        if not self.current_camera_devices:
            self.status_message.setText("Ready. No native camera inputs found.")
        self._refresh_active_enrollment()

    def _populate_camera_list(self, cameras: list[dict]) -> None:
        self.current_camera_devices = cameras
        self.camera_index.blockSignals(True)
        self.camera_index.clear()
        if not cameras:
            self.camera_index.addItem("Refresh cameras to enumerate native inputs", None)
            self.camera_hint.setText("Refresh cameras, then select one to start preview.")
            self.camera_index.blockSignals(False)
            return
        for camera in cameras:
            label = camera["name"]
            self.camera_index.addItem(label, camera)
        self.camera_index.blockSignals(False)
        selected = self._selected_camera()
        if selected is not None:
            self.camera_hint.setText(
                f"Selected {selected['name']} on index {selected['index']}. Choose it again to start preview."
            )

    def _refresh_cameras(self) -> None:
        self._stop_camera_preview()
        cameras = self.runtime.runtime_cameras()["cameras"]
        self._populate_camera_list(cameras)
        if cameras:
            self.status_message.setText(f"Found {len(cameras)} native camera input(s).")
            hinted = [camera.get("system_name_hint") for camera in cameras if camera.get("system_name_hint")]
            if hinted:
                self.camera_hint.setText(
                    "Windows device hint(s): " + ", ".join(hinted) + ". "
                    "Select a device to start preview."
                )
        else:
            self.status_message.setText("No native camera inputs found.")

    def _refresh_active_enrollment(self) -> None:
        backend_id = self._selected_backend_id()
        if not backend_id:
            self.enrollment_backend_label.setText("No preset selected")
            return
        payload = self.runtime.get_active_enrollment(backend_id)
        self.enrollment_backend_label.setText(f"Active backend: {payload['embedding_backend']}")
        identities = payload["identities"]
        self.identity_table.setRowCount(len(identities))
        for row, identity in enumerate(identities):
            _set_table_item(self.identity_table, row, 0, identity["label"])
            _set_table_item(self.identity_table, row, 1, identity["embedding_count"])

    def _refresh_benchmarks(self) -> None:
        selected_event_ids = set(self._selected_event_ids())
        current_suite_item = self.suite_list.currentItem()
        current_suite_id = None if current_suite_item is None else current_suite_item.data(Qt.ItemDataRole.UserRole)["id"]
        self.events = self.runtime.list_benchmark_events()["events"]
        self.benchmark_event_list.clear()
        for event in self.events:
            item = QListWidgetItem(f"{event['title']} ({len(event['views'])} views)")
            item.setData(Qt.ItemDataRole.UserRole, event)
            self.benchmark_event_list.addItem(item)
            if event["id"] in selected_event_ids:
                item.setSelected(True)
        self.suites = self.runtime.list_benchmark_suites()["suites"]
        self.suite_list.clear()
        selected_suite_row = -1
        for row, suite in enumerate(self.suites):
            item = QListWidgetItem(f"{suite['name']} | {suite['status']}")
            item.setData(Qt.ItemDataRole.UserRole, suite)
            self.suite_list.addItem(item)
            if suite["id"] == current_suite_id:
                selected_suite_row = row
        if selected_suite_row >= 0:
            self.suite_list.setCurrentRow(selected_suite_row)

    def _selected_preset(self) -> dict | None:
        current = self.preset_list.currentItem()
        return None if current is None else current.data(Qt.ItemDataRole.UserRole)

    def _selected_backend_id(self) -> str | None:
        preset = self._selected_preset()
        if preset is None:
            return None
        return backend_id_for_name(preset["config"]["model"]["face_backend"])

    def _selected_camera(self) -> dict | None:
        current = self.camera_index.currentData()
        return current if isinstance(current, dict) else None

    def _on_preset_selected(self) -> None:
        preset = self._selected_preset()
        if preset is None:
            return
        self.preset_description.setText(preset["description"])
        config = preset["config"]
        self.person_confidence.set_value(config["model"]["person_confidence"])
        self.hold_threshold.set_value(config["face"]["hold_threshold"])
        self.match_threshold.set_value(config["face"]["match_threshold"])
        self.match_margin.set_value(config["face"]["match_margin"])
        self.min_face_size.set_value(config["face"]["min_face_size"])
        self.face_check_interval.set_value(config["face"]["face_check_interval"])
        self._refresh_active_enrollment()

    def _sync_source_mode(self) -> None:
        is_video = self.source_mode.currentText() == "Video"
        self.pick_video_button.setEnabled(is_video)
        self.camera_index.setEnabled(not is_video)
        self.refresh_cameras_button.setEnabled(not is_video)
        if is_video:
            self._stop_camera_preview()

    def _apply_display_timer_policy(self) -> None:
        if self.display_fps_cap is None or self.display_fps_cap <= 0:
            interval_ms = 16
        else:
            interval_ms = max(1, int(round(1000.0 / float(self.display_fps_cap))))
        self.preview_timer.setInterval(interval_ms)
        self.stage_timer.setInterval(interval_ms)

    def _sync_display_fps_cap(self) -> None:
        self.display_fps_cap = self.display_fps_cap_combo.currentData()
        self._apply_display_timer_policy()
        self.preview_frame_times.clear()

    def _set_metric_mode(self, mode: str) -> None:
        if mode == "preview":
            self.metric_source_fps_title.setText("Display FPS")
            self.metric_reported_fps_title.setText("Camera FPS")
            return
        self.metric_source_fps_title.setText("Delivered FPS")
        self.metric_reported_fps_title.setText("Camera FPS")

    def _preview_selected_camera(self) -> None:
        if self.source_mode.currentText() != "Camera" or self.current_job_id is not None:
            return
        camera = self._selected_camera()
        if camera is None:
            return
        self.preview_active = True
        self.preview_camera_index = int(camera["index"])
        self._apply_display_timer_policy()
        if not self.preview_timer.isActive():
            self.preview_timer.start()
        self._tick_camera_preview()

    def _tick_camera_preview(self) -> None:
        if not self.preview_active or self.preview_camera_index is None or self.current_job_id is not None:
            return
        camera = next((item for item in self.current_camera_devices if item["index"] == self.preview_camera_index), None)
        if camera is None:
            return
        try:
            payload = self.runtime.preview_camera(self.preview_camera_index)
        except Exception as exc:  # pragma: no cover - UI surface
            self.camera_hint.setText(f"Preview failed for camera {camera['index']}: {exc}")
            self._stop_camera_preview()
            return
        now = time.perf_counter()
        self.preview_frame_times.append(now)
        cutoff = now - 1.5
        self.preview_frame_times = [stamp for stamp in self.preview_frame_times if stamp >= cutoff]
        preview_fps = None
        current_preview_fps = None
        if len(self.preview_frame_times) >= 2:
            duration = self.preview_frame_times[-1] - self.preview_frame_times[0]
            if duration > 0:
                preview_fps = (len(self.preview_frame_times) - 1) / duration
            latest_delta = self.preview_frame_times[-1] - self.preview_frame_times[-2]
            if latest_delta > 0:
                current_preview_fps = 1.0 / latest_delta
        self.preview_metrics = {
            "current_source_fps": current_preview_fps,
            "source_fps": preview_fps,
            "current_reported_source_fps": payload["fps"],
            "reported_source_fps": payload["fps"],
            "current_unique_fps": None,
            "unique_fps": None,
            "current_processed_fps": None,
            "processed_fps": None,
            "last_processing_ms": None,
            "average_processing_ms": None,
            "dropped_frames": None,
            "repeated_frames": None,
            "repeat_ratio": None,
            "source_width": payload["width"],
            "source_height": payload["height"],
            "source_backend": payload.get("backend"),
            "source_fourcc": payload.get("fourcc"),
            "requested_width": payload.get("requested_width"),
            "requested_height": payload.get("requested_height"),
            "requested_fps": payload.get("requested_fps"),
            "requested_backend": payload.get("requested_backend"),
            "requested_fourcc": payload.get("requested_fourcc"),
        }
        self._set_metric_mode("preview")
        self._update_metrics(self.preview_metrics)
        self._set_stage_from_frame(payload["frame"])
        sample_fps_label = "?" if preview_fps is None else f"{preview_fps:.1f}"
        reported_fps_label = "?" if payload["fps"] is None else f"{payload['fps']:.1f}"
        backend_label = payload.get("backend") or "unknown"
        fourcc_label = payload.get("fourcc") or "?"
        requested_width = payload.get("requested_width")
        requested_height = payload.get("requested_height")
        requested_fps = payload.get("requested_fps")
        requested_backend = payload.get("requested_backend") or "default"
        requested_fourcc = payload.get("requested_fourcc") or "driver-default"
        requested_mode = (
            f" Requested {requested_width}x{requested_height}"
            if requested_width and requested_height
            else " Requested driver-default resolution"
        )
        if requested_fps:
            requested_mode += f" @ {requested_fps:.1f} FPS"
        requested_mode += f" via {requested_backend}/{requested_fourcc}."
        system_hint = camera.get("system_name_hint")
        hint_line = "" if not system_hint else f" Windows hint: {system_hint}."
        cap_line = "" if self.display_fps_cap is None else f" Display cap: {self.display_fps_cap} FPS."
        self.camera_hint.setText(
            f"Previewing {camera['name']} on index {camera['index']} via {backend_label}. "
            f"Display sampling: {sample_fps_label} FPS; driver reports {reported_fps_label} FPS "
            f"for {payload['width']}x{payload['height']} ({fourcc_label})."
            f"{requested_mode}{cap_line}{hint_line}"
        )
        self.frame_summary.setText(
            f"Camera preview | {camera['name']} | index {camera['index']} | "
            f"{payload['width']}x{payload['height']} | display {sample_fps_label} FPS | driver {reported_fps_label} FPS | {backend_label}/{fourcc_label}"
        )

    def _tick_live_stage(self) -> None:
        if self.current_job_id is None or self.current_job_payload is None:
            return
        if self.current_job_payload["source_kind"] != "camera":
            return
        if self.current_job_payload["status"] != "running":
            return
        try:
            frame = self.runtime.get_latest_stage_frame(self.current_job_id)
        except KeyError:
            return
        self._set_stage_from_frame(frame)

    def _stop_camera_preview(self) -> None:
        self.preview_active = False
        self.preview_camera_index = None
        self.preview_metrics = {}
        self.preview_frame_times.clear()
        if self.preview_timer.isActive():
            self.preview_timer.stop()
        self.runtime.stop_camera_preview()
        self._set_metric_mode("run" if self.current_job_id is not None else "idle")
        if self.current_job_id is None:
            self._update_metrics({})

    def _pick_video_file(self) -> None:
        path = _choose_file(self, caption="Choose benchmark clip", filter_text="Video Files (*.mp4 *.mov *.avi *.mkv)")
        if path is None:
            return
        self.current_video_path = path
        self.video_path_label.setText(Path(path).name)

    def _build_run_config(self) -> dict:
        preset = self._selected_preset()
        if preset is None:
            raise ValueError("Choose a preset first")
        base_config = default_config_payload()
        if self.runtime.config_path is not None and self.runtime.config_path.exists():
            try:
                base_config = json.loads(self.runtime.config_path.read_text(encoding="utf-8"))
            except Exception:
                base_config = default_config_payload()
        return build_run_config_from_preset(
            preset["config"],
            base_config=base_config,
            person_confidence=self.person_confidence.value(),
            hold_threshold=self.hold_threshold.value(),
            match_threshold=self.match_threshold.value(),
            match_margin=self.match_margin.value(),
            min_face_size=self.min_face_size.value(),
            face_check_interval=self.face_check_interval.value(),
        )

    def _start_run(self) -> None:
        try:
            config = self._build_run_config()
            if self.source_mode.currentText() == "Video":
                if not self.current_video_path:
                    raise ValueError("Choose a clip first")
                payload = self.runtime.create_video_job(self.current_video_path, config)
            else:
                camera = self._selected_camera()
                if camera is None:
                    raise ValueError("No camera available")
                self._stop_camera_preview()
                payload = self.runtime.create_camera_job(int(camera["index"]), config)
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return

        self.current_job_id = payload["job_id"]
        self.current_job_payload = None
        self.frame_history = []
        self.frame_cache.clear()
        self.frame_slider.setEnabled(False)
        self.status_chip.setText(payload["status"])
        self._show_info(f"Started job {self.current_job_id}")

    def _stop_run(self) -> None:
        if self.current_job_id is None:
            return
        stopping_job_id = self.current_job_id
        try:
            payload = self.runtime.stop_job(stopping_job_id)
            self.stopping_job_id = stopping_job_id
            self.current_job_id = None
            self.current_job_payload = None
            self.status_chip.setText(payload["status"])
            self._set_metric_mode("idle")
            self._show_info(f"Stopping job {stopping_job_id}")
        except KeyError as exc:
            self._show_error(str(exc))

    def _finalize_active_job(self, payload: dict) -> None:
        terminal_status = payload.get("status") or "completed"
        finished_job_id = self.current_job_id
        source_kind = payload.get("source_kind")
        self.current_job_id = None
        self.current_job_payload = payload
        self.status_chip.setText(terminal_status)
        self._set_metric_mode("idle")
        if terminal_status == "failed":
            message = payload.get("error") or "Run failed"
            self._show_error(message)
            return
        if finished_job_id:
            self._show_info(f"Job {finished_job_id} {terminal_status}")
        if source_kind == "camera" and self.source_mode.currentText() == "Camera":
            selected_camera = self._selected_camera()
            if selected_camera is not None:
                self._preview_selected_camera()

    def _finalize_stopping_job(self, payload: dict) -> None:
        terminal_status = payload.get("status") or "completed"
        finished_job_id = self.stopping_job_id
        source_kind = payload.get("source_kind")
        self.stopping_job_id = None
        self.status_chip.setText(terminal_status)
        self._set_metric_mode("idle")
        if terminal_status == "failed":
            message = payload.get("error") or "Run failed while stopping"
            self._show_error(message)
            return
        if finished_job_id:
            self._show_info(f"Job {finished_job_id} {terminal_status}")
        if source_kind == "camera" and self.source_mode.currentText() == "Camera":
            selected_camera = self._selected_camera()
            if selected_camera is not None:
                self._preview_selected_camera()

    def _refresh_loop(self) -> None:
        self._refresh_benchmarks()
        watched_job_id = self.current_job_id or self.stopping_job_id
        if watched_job_id is None:
            return
        try:
            payload = self.runtime.get_job(watched_job_id)
        except KeyError:
            if self.current_job_id == watched_job_id:
                self.current_job_id = None
            if self.stopping_job_id == watched_job_id:
                self.stopping_job_id = None
            return
        if self.current_job_id is None:
            if payload["status"] in {"completed", "failed", "stopped"}:
                self._finalize_stopping_job(payload)
            return
        self.current_job_payload = payload
        self.status_chip.setText(payload["status"])
        self._set_metric_mode("run")
        self._update_metrics(payload.get("metrics") or {})
        self._update_tracks(payload["tracks"])
        self._update_events(payload["events"])
        self._update_stage(payload)
        if payload["status"] == "completed" and payload["source_kind"] == "video" and not self.frame_history:
            history_payload = self.runtime.get_frame_history(self.current_job_id, start=0, limit=5000)
            self.frame_history = history_payload["frames"]
            self.frame_slider.setEnabled(bool(self.frame_history))
            self.frame_slider.setMaximum(max(0, len(self.frame_history) - 1))
            if self.frame_history:
                self._select_frame_index(0)
        if payload["status"] in {"completed", "failed", "stopped"}:
            self._finalize_active_job(payload)
            return

    def _update_metrics(self, metrics: dict) -> None:
        self.metric_source_fps_current.setText(format_metric_value(metrics.get("current_source_fps", metrics.get("source_fps")), decimals=2))
        self.metric_source_fps_average.setText(format_metric_value(metrics.get("source_fps"), decimals=2))
        self.metric_reported_fps_current.setText(format_metric_value(metrics.get("current_reported_source_fps", metrics.get("reported_source_fps")), decimals=2))
        self.metric_reported_fps_average.setText(format_metric_value(metrics.get("reported_source_fps"), decimals=2))
        self.metric_unique_fps_current.setText(format_metric_value(metrics.get("current_unique_fps", metrics.get("unique_fps")), decimals=2))
        self.metric_unique_fps_average.setText(format_metric_value(metrics.get("unique_fps"), decimals=2))
        self.metric_processed_fps_current.setText(format_metric_value(metrics.get("current_processed_fps", metrics.get("processed_fps")), decimals=2))
        self.metric_processed_fps_average.setText(format_metric_value(metrics.get("processed_fps"), decimals=2))
        self.metric_latency_current.setText(format_metric_value(metrics.get("last_processing_ms"), decimals=1, suffix=" ms"))
        self.metric_latency_average.setText(format_metric_value(metrics.get("average_processing_ms"), decimals=1, suffix=" ms"))
        dropped = int(metrics.get("dropped_frames") or 0)
        repeated_frames = metrics.get("repeated_frames")
        repeat_ratio = metrics.get("repeat_ratio")
        max_repeat_run = metrics.get("max_repeat_run")
        if repeated_frames is None and dropped == 0:
            self.metric_pacing.setText("--")
        else:
            if repeat_ratio is None:
                pacing = f"dupes {repeated_frames or 0}"
            else:
                pacing = f"dupes {repeat_ratio * 100:.1f}%"
            if max_repeat_run:
                pacing += f" | run {max_repeat_run}"
            if dropped:
                pacing += f" | drop {dropped}"
            self.metric_pacing.setText(pacing)
        detect_ms = metrics.get("detect_ms")
        face_ms = metrics.get("face_ms")
        render_ms = metrics.get("render_ms")
        det_text, face_text, draw_text = format_work_split_parts(detect_ms, face_ms, render_ms)
        self.metric_worksplit_detect.setText(det_text)
        self.metric_worksplit_face.setText(face_text)
        self.metric_worksplit_render.setText(draw_text)
        width = metrics.get("source_width")
        height = metrics.get("source_height")
        backend = metrics.get("source_backend")
        fourcc = metrics.get("source_fourcc")
        requested_width = metrics.get("requested_width")
        requested_height = metrics.get("requested_height")
        requested_fps = metrics.get("requested_fps")
        if not width or not height:
            self.metric_resolution.setText("--")
        else:
            parts = [f"{width}x{height}"]
            if backend:
                parts.append(str(backend))
            if fourcc:
                parts.append(str(fourcc))
            if requested_width and requested_height:
                requested = f"req {requested_width}x{requested_height}"
                if requested_fps is not None:
                    requested += f"@{requested_fps:g}"
                parts.append(requested)
            self.metric_resolution.setText(" | ".join(parts))

    def _flush_ui_fps(self) -> None:
        self.ui_refresh_frames = 0

    def closeEvent(self, event) -> None:  # pragma: no cover - UI surface
        self._stop_camera_preview()
        return super().closeEvent(event)

    def _update_tracks(self, tracks: list[dict]) -> None:
        self.tracks = tracks
        visible_faces = sum(1 for track in tracks if track.get("face_bbox"))
        self.metric_track_count.setText(f"{visible_faces} face / {len(tracks)} track" + ("" if len(tracks) == 1 else "s"))
        self.track_table.setRowCount(len(tracks))
        selected_track_id = self.enrollment_track.currentData()
        self.enrollment_track.clear()
        for row, track in enumerate(tracks):
            _set_table_item(self.track_table, row, 0, track["track_id"])
            _set_table_item(self.track_table, row, 1, track["label"])
            _set_table_item(self.track_table, row, 2, track["decision_status"])
            _set_table_item(self.track_table, row, 3, track["candidate_label"])
            score_value = track["candidate_score"] if track["candidate_score"] is not None else track["decision_score"]
            _set_table_item(self.track_table, row, 4, f"{score_value:.2f}" if score_value is not None else None)
            _set_table_item(self.track_table, row, 5, track["sample_state"])
            _set_table_item(self.track_table, row, 6, f"{track['face_hits']}/{track['face_checks']}")
            reason_text = track["face_rejection_reason"] or track["decision_reason"] or ""
            reason_item = QTableWidgetItem(reason_text)
            reason_item.setToolTip(reason_text)
            self.track_table.setItem(row, 7, reason_item)
            self.enrollment_track.addItem(f"Track {track['track_id']} | {track['label']}", track["track_id"])
        if selected_track_id is not None:
            selected_index = self.enrollment_track.findData(selected_track_id)
            if selected_index >= 0:
                self.enrollment_track.setCurrentIndex(selected_index)
        elif self.enrollment_track.count() > 0:
            self.enrollment_track.setCurrentIndex(0)
        self._sync_selected_track()

    def _sync_selected_track(self) -> None:
        selected_items = self.track_table.selectedItems()
        if not selected_items:
            self._sync_selected_enrollment_track()
            return
        row = selected_items[0].row()
        if 0 <= row < len(self.tracks):
            track = self.tracks[row]
            index = self.enrollment_track.findData(track["track_id"])
            if index >= 0:
                self.enrollment_track.setCurrentIndex(index)
            self._apply_track_to_enrollment_panel(track)

    def _sync_selected_enrollment_track(self) -> None:
        track_id = self.enrollment_track.currentData()
        if track_id is None:
            return
        track = next((item for item in self.tracks if item["track_id"] == track_id), None)
        if track is None:
            return
        self._apply_track_to_enrollment_panel(track)

    def _apply_track_to_enrollment_panel(self, track: dict) -> None:
        # Only pre-fill when the field is empty so a user-typed name is never clobbered.
        if not self.enrollment_label.text().strip():
            suggested = track["decision_label"] or track["label"]
            self.enrollment_label.setPlaceholderText(suggested)
        self.session_summary.setText(
            format_enrollment_session_summary(track.get("enrollment_session"), track["decision_reason"])
        )

    def _update_events(self, events: list[dict]) -> None:
        self.event_list.clear()
        for event in events:
            self.event_list.addItem(f"{event['direction']} | {event['label']} | frame {event['frame_index']}")

    def _update_stage(self, payload: dict) -> None:
        if self.current_job_id is None:
            return
        if payload["source_kind"] == "camera" and payload["status"] == "running":
            return
        if payload["status"] == "completed" and payload["source_kind"] == "video" and self.frame_history:
            return
        try:
            frame_bytes = self.runtime.get_latest_frame_bytes(self.current_job_id)
        except KeyError:
            return
        self._set_stage_from_bytes(frame_bytes)

    def _set_stage_from_bytes(self, payload: bytes) -> None:
        pixmap = QPixmap()
        if not pixmap.loadFromData(payload, "JPG"):
            return
        self._set_stage_from_pixmap(pixmap)

    def _set_stage_from_frame(self, frame) -> None:
        if frame is None:
            return
        frame = np.ascontiguousarray(frame)
        height, width = frame.shape[:2]
        bytes_per_line = int(frame.strides[0])
        image = QImage(frame.data, width, height, bytes_per_line, QImage.Format.Format_BGR888).copy()
        pixmap = QPixmap.fromImage(image)
        self._set_stage_from_pixmap(pixmap)

    def _set_stage_from_pixmap(self, pixmap: QPixmap) -> None:
        transform_mode = Qt.TransformationMode.SmoothTransformation
        if self.preview_active:
            transform_mode = Qt.TransformationMode.FastTransformation
        elif (
            self.current_job_payload is not None
            and self.current_job_payload.get("source_kind") == "camera"
            and self.current_job_payload.get("status") == "running"
        ):
            transform_mode = Qt.TransformationMode.FastTransformation
        scaled = pixmap.scaled(
            self.stage_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            transform_mode,
        )
        self.stage_label.setPixmap(scaled)
        self.ui_refresh_frames += 1

    def _select_frame_index(self, index: int) -> None:
        if self.current_job_id is None or not self.frame_history:
            return
        self.current_frame_index = index
        frame = self.frame_history[index]
        self.frame_summary.setText(
            f"Frame {frame['frame_index']} | {frame['timestamp_ms']:.1f} ms | {frame['track_count']} tracks"
        )
        if frame["frame_index"] not in self.frame_cache:
            try:
                self.frame_cache[frame["frame_index"]] = self.runtime.get_job_frame_image_bytes(
                    self.current_job_id,
                    frame["frame_index"]
                )
            except Exception as exc:  # pragma: no cover - UI surface
                self._show_error(str(exc))
                return
        self._set_stage_from_bytes(self.frame_cache[frame["frame_index"]])

    def _start_guided_enrollment(self) -> None:
        if self.current_job_id is None:
            self._show_error("Start a run first")
            return
        track_id = self.enrollment_track.currentData()
        if track_id is None:
            self._show_error("Select a track first")
            return
        label = self.enrollment_label.text().strip() or self.enrollment_label.placeholderText().strip()
        if not label:
            self._show_error("Enter a label for enrollment")
            return
        try:
            payload = self.runtime.start_track_enrollment_session(self.current_job_id, int(track_id), label)
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self.session_summary.setText(
            format_enrollment_session_summary(payload["session"], "Enrollment started")
        )

    def _cancel_guided_enrollment(self) -> None:
        if self.current_job_id is None:
            return
        track_id = self.enrollment_track.currentData()
        if track_id is None:
            return
        try:
            payload = self.runtime.cancel_track_enrollment_session(self.current_job_id, int(track_id))
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self.session_summary.setText(
            format_enrollment_session_summary(payload["session"], "Enrollment canceled")
        )

    def _commit_guided_enrollment(self) -> None:
        if self.current_job_id is None:
            return
        track_id = self.enrollment_track.currentData()
        if track_id is None:
            return
        try:
            payload = self.runtime.commit_track_enrollment_session(self.current_job_id, int(track_id))
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self.session_summary.setText(f"Saved {payload['saved_embeddings']} embeddings for {payload['registered_label']}")
        self._refresh_active_enrollment()

    def _import_enrollment_json(self) -> None:
        backend_id = self._selected_backend_id()
        if backend_id is None:
            self._show_error("Choose a preset first")
            return
        path = _choose_file(self, caption="Import enrollment JSON", filter_text="JSON Files (*.json)")
        if path is None:
            return
        try:
            self.runtime.import_enrollment_file(path, fallback_backend=backend_id)
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self._refresh_active_enrollment()

    def _export_enrollment_json(self) -> None:
        backend_id = self._selected_backend_id()
        if backend_id is None:
            self._show_error("Choose a preset first")
            return
        path = _choose_save_file(
            self,
            caption="Export enrollment JSON",
            filter_text="JSON Files (*.json)",
            default_name=f"{backend_id}.json"
        )
        if path is None:
            return
        try:
            self.runtime.export_enrollment_store(backend_id, path)
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self._show_info(f"Exported enrollment store to {path}")

    def _clear_enrollment_store(self) -> None:
        backend_id = self._selected_backend_id()
        if backend_id is None:
            return
        self.runtime.clear_active_enrollment(backend_id)
        self._refresh_active_enrollment()

    def _sync_identity_selection(self) -> None:
        selected_items = self.identity_table.selectedItems()
        if not selected_items:
            return
        row = selected_items[0].row()
        label_item = self.identity_table.item(row, 0)
        if label_item is not None:
            self.identity_name.setText(label_item.text())

    def _rename_identity(self) -> None:
        backend_id = self._selected_backend_id()
        selected_items = self.identity_table.selectedItems()
        if backend_id is None or not selected_items:
            return
        row = selected_items[0].row()
        old_label = self.identity_table.item(row, 0).text()
        new_label = self.identity_name.text().strip()
        if not new_label:
            return
        try:
            self.runtime.rename_active_enrollment(old_label, new_label, backend_id)
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self._refresh_active_enrollment()

    def _delete_identity(self) -> None:
        backend_id = self._selected_backend_id()
        selected_items = self.identity_table.selectedItems()
        if backend_id is None or not selected_items:
            return
        row = selected_items[0].row()
        label = self.identity_table.item(row, 0).text()
        try:
            self.runtime.delete_active_enrollment(label, backend_id)
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self._refresh_active_enrollment()

    def _create_benchmark_event(self) -> None:
        title = self.event_title.text().strip()
        if not title:
            self._show_error("Benchmark event title cannot be empty")
            return
        notes = self.event_notes.toPlainText().strip()
        self.runtime.create_benchmark_event(title, notes)
        self.event_title.clear()
        self.event_notes.clear()
        self._refresh_benchmarks()

    def _selected_event_ids(self) -> list[str]:
        return [
            item.data(Qt.ItemDataRole.UserRole)["id"]
            for item in self.benchmark_event_list.selectedItems()
        ]

    def _add_benchmark_view(self) -> None:
        event_ids = self._selected_event_ids()
        if len(event_ids) != 1:
            self._show_error("Select exactly one event to add a view")
            return
        path = _choose_file(self, caption="Choose benchmark view clip", filter_text="Video Files (*.mp4 *.mov *.avi *.mkv)")
        if path is None:
            return
        label = self.view_label.text().strip() or Path(path).stem
        try:
            self.runtime.add_benchmark_view(
                event_id=event_ids[0],
                source_path=path,
                original_name=Path(path).name,
                label=label,
                camera_role=self.view_camera_role.currentText(),
                expected_direction=self.view_direction.currentText(),
            )
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self._refresh_benchmarks()

    def _selected_suite_preset_ids(self) -> list[str]:
        return [item.data(Qt.ItemDataRole.UserRole) for item in self.suite_preset_list.selectedItems()]

    def _selected_stress_preset_ids(self) -> list[str]:
        selected: list[str] = []
        for index in range(self.stress_preset_list.count()):
            item = self.stress_preset_list.item(index)
            if item.checkState() == Qt.CheckState.Checked:
                selected.append(item.data(Qt.ItemDataRole.UserRole))
        return selected

    def _create_benchmark_suite(self) -> None:
        event_ids = self._selected_event_ids()
        preset_ids = self._selected_suite_preset_ids()
        if not event_ids:
            self._show_error("Select at least one benchmark event")
            return
        if not preset_ids:
            self._show_error("Select at least one preset for the suite")
            return
        name = self.suite_name.text().strip() or "SmartCampus suite"
        try:
            self.runtime.create_benchmark_suite(
                name=name,
                event_ids=event_ids,
                preset_ids=preset_ids,
                stress_preset_ids=self._selected_stress_preset_ids(),
            )
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self.suite_name.clear()
        self._refresh_benchmarks()

    def _on_suite_selected(self) -> None:
        item = self.suite_list.currentItem()
        if item is None:
            return
        suite = item.data(Qt.ItemDataRole.UserRole)
        self.case_table.setRowCount(len(suite["cases"]))
        for row, case in enumerate(suite["cases"]):
            analysis = case.get("result", {}).get("analysis", {})
            tracks = analysis.get("tracks", [])
            known_count = sum(1 for track in tracks if track.get("final_is_known"))
            _set_table_item(self.case_table, row, 0, case["id"])
            _set_table_item(self.case_table, row, 1, case["preset_label"])
            _set_table_item(self.case_table, row, 2, case["view"]["label"])
            _set_table_item(self.case_table, row, 3, case["status"])
            _set_table_item(self.case_table, row, 4, case.get("result", {}).get("event_count"))
            _set_table_item(self.case_table, row, 5, known_count)
            self.case_table.item(row, 0).setData(Qt.ItemDataRole.UserRole, case)

    def _on_case_selected(self) -> None:
        selected_items = self.case_table.selectedItems()
        if not selected_items:
            return
        case = self.case_table.item(selected_items[0].row(), 0).data(Qt.ItemDataRole.UserRole)
        if case is None:
            return
        self.last_selected_case_id = case["id"]
        review = case.get("review", {})
        self.review_identity.setCurrentIndex(_bool_to_index(review.get("identity_correct")))
        self.review_direction.setCurrentIndex(_bool_to_index(review.get("direction_correct")))
        self.review_usable.setCurrentIndex(_bool_to_index(review.get("usable_for_prod")))
        self.review_notes.setPlainText(review.get("notes", ""))

    def _save_case_review(self) -> None:
        if self.last_selected_case_id is None:
            self._show_error("Select a benchmark case first")
            return
        try:
            self.runtime.update_benchmark_case_review(
                case_id=self.last_selected_case_id,
                identity_correct=_index_to_bool(self.review_identity.currentIndex()),
                direction_correct=_index_to_bool(self.review_direction.currentIndex()),
                usable_for_prod=_index_to_bool(self.review_usable.currentIndex()),
                notes=self.review_notes.toPlainText(),
            )
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self._refresh_benchmarks()


def main() -> None:  # pragma: no cover - exercised manually when desktop deps are installed
    if QApplication is None:
        raise RuntimeError("PySide6 is not installed. Run: pip install -e .[desktop]")
    app = QApplication(sys.argv)
    app.setApplicationName("SmartCampus Desktop")
    window = DesktopWindow(SmartCampusRuntime())
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":  # pragma: no cover - module entrypoint
    main()
