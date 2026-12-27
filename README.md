# Smart Classroom

**2 cameras + a Jetson running vision models to track student attendance and control classroom lights/AC.**

Smart Classroom watches a room doorway with one inside camera and one outside camera, running locally on a small Jetson computer. From that single video feed, it handles attendance, room power control, and live monitoring without keycards or manual switches.

| Setup | Where It Runs | Status |
| --- | --- | --- |
| 2 cameras (inside + outside) | Locally on a Jetson Orin Nano | Active prototype tested in a real room |

```mermaid
flowchart LR
    A["2 Room Cameras
(Inside + Outside)"] --> B["Jetson Orin Nano
Video Tracking & Vision"]
    B --> C["Attendance
(Face Recognition + Liveness)"]
    B --> D["Room Power
(Lights & AC Control)"]
    B --> E["Web Dashboard
(Live Feed & Controls)"]
    B --> F["Doorway Count
(Entry / Exit Model)"]
```

## What It Does

- **Attendance:** Recognizes enrolled people from the live cameras, with a liveness check so a photo on a phone cannot fake a face.
- **Lights & AC control:** Turns front/back lights and the air conditioner on or off from the web dashboard or automatically based on room access rules.
- **Browser face enrollment:** People register their face through a guided web page instead of manual setup on the room computer.
- **Doorway entry & exit:** A custom multi-camera model (`TriPassage v8`) running live on Jetson that detects entries and exits from body movement alone, without needing face recognition.
- **Web dashboard & room screen:** Live view, attendance records, and room controls in the browser (with separate operator and viewer permissions), plus a local status screen in the room.

## What Went Into Building It

- **Hardware research & setup:** Researched, sourced, and wired the full room setup (dual 1080p cameras, Jetson Orin Nano, smart light relays, and IR air conditioner control).
- **Model benchmarking & optimization:** Tested and benchmarked different detection, tracking, pose, anti-spoofing, and face recognition combinations directly on the Jetson, built custom frame-level benchmarks to find bottlenecks, and moved slow Python steps into native code.
- **Data capture, synthetic data & custom training:** Recorded real room footage, built browser review and labeling tools, generated synthetic training scenes, and trained a custom doorway entry/exit model.
- **Full-stack software:** Built the multi-user web dashboard, guided browser face-enrollment app, local room screen UI, and automated deployment/health-check tooling.

## Current Status

Running live on real cameras in a classroom. Tracking, doorway entry/exit (`TriPassage v8`), face recognition, browser enrollment, web dashboard, and lights/AC control work on the Jetson; automatic half-enrollment profile grouping and edge-case doorway accuracy continue to be refined.

## Built With

- **Edge & Vision:** NVIDIA Jetson Orin Nano Super, TensorRT / CUDA, YOLO26n, TrackTrack, MiniFASNetV2, AdaFace
- **Web & App:** React, TypeScript, Vite, Convex, Python (Starlette / Uvicorn), Qt

<details>
<summary><strong>Developer setup & subsystem docs</strong></summary>

```powershell
.\dev.ps1 setup
pnpm install
.\dev.ps1 doctor
.\dev.ps1 test
```

- [Pipeline](pipeline/pipeline.md)
- [Passage](pipeline/passage/passage.md)
- [Cameras](pipeline/cameras/cameras.md)
- [Classroom](classroom/classroom.md)
- [Jetson](jetson/jetson.md)
- [Dashboard](ui/dashboard/dashboard.md) | [Terminal](ui/terminal/terminal.md) | [Enrollment](ui/enrollment/enrollment.md)

</details>
