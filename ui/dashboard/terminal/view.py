from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QImage, QPainter, QPixmap
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ui.dashboard.terminal.layout import (
    PORTRAIT_CAMERA_ORDER,
    attendance_canvas,
    attendance_signature,
    portrait_attendance_height,
    portrait_pane_height,
)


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


class TerminalView(QWidget):
    """Portable raster portrait view used by the physical terminal fallback."""

    def __init__(self, *, width: int, height: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.display_width = int(width)
        self.display_height = int(height)
        self.pane_height = portrait_pane_height(self.display_height, self.display_width)
        self.attendance_height = portrait_attendance_height(
            self.display_height,
            self.display_width,
        )
        self._attendance_signature: tuple[Any, ...] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.camera_labels: dict[str, QLabel] = {}
        for index, slot_id in enumerate(PORTRAIT_CAMERA_ORDER):
            label = QLabel(f"CAMERA {slot_id} WAITING")
            label.setAlignment(Qt.AlignCenter)
            label.setFixedSize(self.display_width, self.pane_height)
            label.setStyleSheet(
                "background:black;color:#dce7ee;"
                + ("border-bottom:2px solid #1e3040;" if index == 0 else "")
            )
            layout.addWidget(label)
            self.camera_labels[slot_id] = label

        self.attendance_label = QLabel()
        self.attendance_label.setAlignment(Qt.AlignCenter)
        self.attendance_label.setFixedSize(self.display_width, self.attendance_height)
        self.attendance_label.setStyleSheet("background:#0c121a;")
        layout.addWidget(self.attendance_label)
        self.setFixedSize(self.display_width, self.display_height)

    def set_camera_frame(self, slot_id: str, frame: np.ndarray) -> None:
        label = self.camera_labels[slot_id]
        label.setPixmap(
            _pixmap(frame).scaled(
                self.display_width,
                self.pane_height,
                Qt.KeepAspectRatio,
                Qt.FastTransformation,
            )
        )

    def set_camera_message(self, message: str) -> None:
        for label in self.camera_labels.values():
            label.clear()
            label.setText(message)

    def set_status(self, status: dict[str, Any] | None) -> None:
        signature = attendance_signature(status)
        if signature == self._attendance_signature:
            return
        frame = attendance_canvas(
            self.display_width,
            self.attendance_height,
            status,
        )
        self.attendance_label.setPixmap(_pixmap(frame))
        self._attendance_signature = signature


class _CameraOpenGLSurface(QOpenGLWidget):
    """One GL surface for both camera panes, avoiding two GL contexts."""

    def __init__(
        self,
        *,
        width: int,
        pane_height: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.display_width = int(width)
        self.pane_height = int(pane_height)
        self._frames: dict[str, np.ndarray] = {}
        self.setFixedSize(self.display_width, self.pane_height * 2)

    def set_camera_frame(self, slot_id: str, frame: np.ndarray) -> None:
        # Keep the ndarray alive until the paint using its QImage view finishes.
        self._frames[slot_id] = frame
        self.update()

    def clear_frames(self) -> None:
        self._frames.clear()
        self.update()

    def paintGL(self) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        try:
            # Match QPixmap.FastTransformation: nearest-neighbor scaling.
            painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
            painter.fillRect(self.rect(), Qt.black)
            for index, slot_id in enumerate(PORTRAIT_CAMERA_ORDER):
                frame = self._frames.get(slot_id)
                if frame is None:
                    continue
                height, width = frame.shape[:2]
                image = QImage(
                    frame.data,
                    width,
                    height,
                    int(frame.strides[0]),
                    QImage.Format_BGR888,
                )
                painter.drawImage(
                    QRect(
                        0,
                        index * self.pane_height,
                        self.display_width,
                        self.pane_height,
                    ),
                    image,
                )
        finally:
            painter.end()


class OpenGLTerminalView(QWidget):
    """GPU-scaled camera panes with the existing raster attendance panel."""

    def __init__(self, *, width: int, height: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.display_width = int(width)
        self.display_height = int(height)
        self.pane_height = portrait_pane_height(self.display_height, self.display_width)
        self.attendance_height = portrait_attendance_height(
            self.display_height,
            self.display_width,
        )
        self._attendance_signature: tuple[Any, ...] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        camera_container = QWidget(self)
        camera_container.setFixedSize(self.display_width, self.pane_height * 2)
        camera_container.setStyleSheet("background:black;")
        self.camera_surface = _CameraOpenGLSurface(
            width=self.display_width,
            pane_height=self.pane_height,
            parent=camera_container,
        )
        self.camera_surface.move(0, 0)

        self.camera_labels: dict[str, QLabel] = {}
        for index, slot_id in enumerate(PORTRAIT_CAMERA_ORDER):
            label = QLabel(f"CAMERA {slot_id} WAITING", camera_container)
            label.setAlignment(Qt.AlignCenter)
            label.setGeometry(
                0,
                index * self.pane_height,
                self.display_width,
                self.pane_height,
            )
            label.setStyleSheet(
                "background:black;color:#dce7ee;"
                + ("border-bottom:2px solid #1e3040;" if index == 0 else "")
            )
            label.raise_()
            self.camera_labels[slot_id] = label
        layout.addWidget(camera_container)

        self.attendance_label = QLabel()
        self.attendance_label.setAlignment(Qt.AlignCenter)
        self.attendance_label.setFixedSize(self.display_width, self.attendance_height)
        self.attendance_label.setStyleSheet("background:#0c121a;")
        layout.addWidget(self.attendance_label)
        self.setFixedSize(self.display_width, self.display_height)

    def opengl_available(self) -> bool:
        return self.camera_surface.isValid()

    def set_camera_frame(self, slot_id: str, frame: np.ndarray) -> None:
        self.camera_labels[slot_id].hide()
        self.camera_surface.set_camera_frame(slot_id, frame)

    def set_camera_message(self, message: str) -> None:
        self.camera_surface.clear_frames()
        for label in self.camera_labels.values():
            label.setText(message)
            label.show()
            label.raise_()

    def set_status(self, status: dict[str, Any] | None) -> None:
        signature = attendance_signature(status)
        if signature == self._attendance_signature:
            return
        frame = attendance_canvas(
            self.display_width,
            self.attendance_height,
            status,
        )
        self.attendance_label.setPixmap(_pixmap(frame))
        self._attendance_signature = signature


__all__ = ["OpenGLTerminalView", "TerminalView"]
