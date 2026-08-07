import cv2
import time
import numpy as np
from smartcampus.camera_controls import set_camera_control

def main():
    cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
    if not cap.isOpened():
        print("Error opening /dev/video2")
        return

    # Ensure manual mode and fixed gain
    set_camera_control(1, 'auto_exposure', 1)
    set_camera_control(1, 'gain', 100)

    shutter_speeds = [20, 50, 100, 150, 200, 250, 313, 400, 500]
    print("=== SETTLED SHUTTER SPEED VS LUMA SWEEP ===")
    for shutter in shutter_speeds:
        set_camera_control(1, 'exposure_time_absolute', shutter)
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
