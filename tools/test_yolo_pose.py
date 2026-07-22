import sys
import time
import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QWidget
from ultralytics import YOLO

from smartcampus.backends.ultralytics_pose import extract_pose_face_crop, is_facing_camera

class YoloPoseWindow(QMainWindow):
    def __init__(self, model_name: str = "yolo26n-pose.pt", cam_index: int = 0):
        super().__init__()
        self.model_name = model_name
        self.setWindowTitle(f"Next-Gen YOLO26n Pose Pipeline Preview ({model_name})")
        self.resize(1280, 720)

        print(f"Loading Pose model: {model_name}...")
        self.model = YOLO(model_name)

        print(f"Opening camera index {cam_index}...")
        self.cap = cv2.VideoCapture(cam_index)
        if not self.cap.isOpened():
            print(f"Warning: Could not open camera index {cam_index}, trying index 1...")
            self.cap = cv2.VideoCapture(1)

        self.label = QLabel("Initializing camera feed...")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setStyleSheet("background-color: #101418; color: #78909c; font-size: 16px;")

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.label)
        self.setCentralWidget(container)

        self.timer = QTimer(self)
        self.timer.setInterval(10)
        self.timer.timeout.connect(self._update_frame)
        self.fps_counter = 0
        self.last_fps_time = time.monotonic()
        self.current_fps = 0.0
        self.timer.start()

    def _update_frame(self):
        ret, frame = self.cap.read()
        if not ret or frame is None or frame.size == 0:
            return

        t0 = time.perf_counter()
        results = self.model.predict(frame, conf=0.35, verbose=False)[0]
        infer_ms = (time.perf_counter() - t0) * 1000.0

        annotated_bgr = results.plot()

        keypoints_raw = getattr(results, "keypoints", None)
        keypoints_data = keypoints_raw.data.cpu().numpy() if keypoints_raw is not None else None

        last_face_crop = None
        facing_status_text = "NO PERSON DETECTED"
        facing_color = (128, 128, 128)

        if keypoints_data is not None and len(keypoints_data) > 0:
            kpts = keypoints_data[0]
            facing, reason = is_facing_camera(kpts)
            if facing:
                facing_status_text = "FACING CAMERA [PASSED]"
                facing_color = (0, 255, 0)
                crop, _, _ = extract_pose_face_crop(frame, kpts)
                if crop is not None:
                    last_face_crop = crop
            else:
                facing_status_text = f"GATED: {reason}"
                facing_color = (0, 0, 255)

        self.fps_counter += 1
        now = time.monotonic()
        if now - self.last_fps_time >= 1.0:
            self.current_fps = self.fps_counter / (now - self.last_fps_time)
            self.fps_counter = 0
            self.last_fps_time = now
            self.setWindowTitle(f"Next-Gen YOLO26n Pose Preview | FPS: {self.current_fps:.1f} | Latency: {infer_ms:.1f} ms")

        # HUD Overlay
        cv2.putText(annotated_bgr, f"FPS: {self.current_fps:.1f} | Infer: {infer_ms:.1f} ms", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(annotated_bgr, f"Pre-Gate: {facing_status_text}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, facing_color, 2, cv2.LINE_AA)

        # Draw PIP picture-in-picture 112x112 direct pose face crop on top right
        if last_face_crop is not None and last_face_crop.shape == (112, 112, 3):
            pip_size = 112
            h, w = annotated_bgr.shape[:2]
            if w > pip_size + 30 and h > pip_size + 30:
                x1, y1 = w - pip_size - 20, 20
                annotated_bgr[y1:y1+pip_size, x1:x1+pip_size] = last_face_crop
                cv2.rectangle(annotated_bgr, (x1, y1), (x1+pip_size, y1+pip_size), (0, 255, 0), 2)
                cv2.putText(annotated_bgr, "Pose Face Crop", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

        rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        self.label.setPixmap(pixmap.scaled(self.label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation))

    def closeEvent(self, event):
        self.timer.stop()
        if self.cap and self.cap.isOpened():
            self.cap.release()
        event.accept()

def main():
    app = QApplication(sys.argv)
    model_name = sys.argv[1] if len(sys.argv) > 1 else "yolo26n-pose.pt"
    cam_index = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    window = YoloPoseWindow(model_name, cam_index)
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
