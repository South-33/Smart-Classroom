import cv2
import time
import numpy as np
from smartcampus.camera_controls import set_camera_control

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    if not cap.isOpened():
        print("Error opening /dev/video0 (Arducam B0497)")
        return

    # Set 1080p60 mode if available
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    # Manual mode and fixed gain
    set_camera_control(0, 'auto_exposure', 1)
    set_camera_control(0, 'gain', 100)

    shutter_speeds = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300]
    print("=== ARDUCAM B0497 SETTLED SHUTTER SPEED VS LUMA SWEEP ===")
    for shutter in shutter_speeds:
        try:
            set_camera_control(0, 'exposure_time_absolute', shutter)
        except Exception as exc:
            print(f"shutter = {shutter:4d} | error setting shutter: {exc}")
            continue
        # Flush V4L2 kernel frame buffer
        for _ in range(12):
            cap.read()
        time.sleep(0.05)
        ret, frame = cap.read()
        if ret and frame is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            luma = float(np.mean(gray))
            print(f"shutter = {shutter:4d} (~{shutter/10.0:4.1f}ms) | settled_luma = {luma:.1f}")

    cap.release()

if __name__ == "__main__":
    main()
