# SmartCampus

**Real-time, dual-camera smart entry system on edge AI hardware.**

Most access systems treat a door as a simple face detector on a webcam. **SmartCampus** solves the physical doorway problem: it pairs synchronized inside and outside camera views with real-time tracking to know not just *who looked at a camera*, but *who actually walked through the door*.

---

<!-- System Architecture Image Placeholder: Add your generated image here once ready -->

---

## Key Highlights

- **Dual-Camera Passage Reasoning:** Reconciles spatial track handoffs between inside and outside cameras to confirm true room entries and exits, ignoring passersby and hallway queues.
- **Edge AI at ~30 paired batches/s:** Runs YOLO26n Detect, FastTracker, RTMPose-T on every processed camera pair, pose-derived face alignment, and AdaFace on an **NVIDIA Jetson Orin Nano (25W)** via TensorRT and CUDA. SCRFD is reserved for guided enrollment, not live recognition.
- **Guided Mobile Self-Enrollment:** Web-based student onboarding (React + Convex) with browser-guided head pose sweeps and automated quality checks.
- **Full Edge-to-Cloud System:** Edge inference engine with lightweight IPC sidecars powering doorway access terminals, operator monitoring dashboards, and cloud sync.

---

## Production Pipeline

```text
[Inside Camera]  ──┐
                   ├─► YOLO26n Detect + FastTracker ───► [Passage State Machine] ──┐
[Outside Camera] ──┘       │                                                       ├─► [ENTRY / EXIT Event]
                           └─► RTMPose-T ───────────► pose face crop ─► AdaFace ───┘
```

| Component | Technology | Role |
|---|---|---|
| **Person Detection** | YOLO26n Detect (TensorRT) | Multi-person detection on the dual-camera batch |
| **Tracking** | FastTracker | Stable multi-object tracking with doorway-focused occlusion/duplicate handling |
| **Body Pose** | RTMPose-T (CUDA) | Fresh per-track body/face keypoints on every processed pair |
| **Face Alignment** | RTMPose eye/nose geometry | Three-point alignment without a second live face detector |
| **Recognition** | AdaFace IR101 (WebFace12M) | High-accuracy facial feature embeddings |
| **Enrollment Face Detection** | SCRFD (320×320, TensorRT EP FP16) | Five-point alignment for guided enrollment only |
| **Passage Logic** | Spatiotemporal State Machine | Reconciles cross-camera movement into entry/exit |
| **Edge Hardware** | NVIDIA Jetson Orin Nano (25W) | Dual 1080p stream processing at ~28–30 FPS |
| **Web & Cloud** | React (Vite) + Convex | Student self-enrollment PWA & session sync |

---

## Quickstart

### Setup
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[prototype,desktop,test]"
pnpm --dir web install
.\dev.ps1 doctor
```

### Common Commands
```powershell
.\dev.ps1 test             # Run automated test suite
.\dev.ps1 check            # Verify production pipeline contracts
.\dev.ps1 client           # Launch operator monitoring UI against local IPC
powershell -File client/install_command.ps1  # One-time global launcher install
smartcampus                # Open the configured Jetson operator from any terminal
.\dev.ps1 web-build        # Build hosted enrollment app
```

---

## Deep-Dive Documentation
* **Internal Engineering Rules:** [`docs/engineering.md`](docs/engineering.md)
* **Camera Calibration & Tuning:** [`docs/cameras.md`](docs/cameras.md)
* **Jetson Deployment & Ops:** [`jetson/jetson.md`](jetson/jetson.md)
