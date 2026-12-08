# SmartCampus

**One live camera AI tracker that automates an entire classroom.**

At its core, SmartCampus is simple: two cameras and one small Jetson computer watch a classroom doorway and track who walks in and out. Once a room can reliably see and understand occupancy in real time, it unlocks everything else: automatic attendance, automatic lights and air conditioning, access control, and a live web dashboard.

| Setup | Where It Runs | Status |
| --- | --- | --- |
| 2 cameras (inside + outside) | 100% local on a Jetson Orin Nano | University-funded prototype (NUM) |

```mermaid
flowchart LR
    A["2 Room Cameras
(Inside + Outside)"] --> B["Jetson Orin Nano
Live AI Tracker"]
    B --> C["Attendance
(Face Recognition + Anti-Spoof)"]
    B --> D["Room Power
(Auto Lights & AC)"]
    B --> E["Web Dashboard
(Live Feed & Controls)"]
    B --> F["Doorway Count
(Entry / Exit Model)"]
```

## What It Unlocks

- **Hands-free attendance:** Recognizes enrolled students and staff from the live feed, with an anti-spoofing check so a phone photo cannot fake a face.
- **Automatic lights & AC:** Turns classroom lights and air conditioning on or off from a web dashboard or automatically based on who is in the room.
- **Self-serve face enrollment:** Students register their face in a guided browser app instead of someone setting up each account by hand.
- **Anonymous entry & exit tracking:** A custom model in active training that detects when people enter or leave using only body movement (no face required).
- **Live web dashboard & classroom screen:** Shows live status, attendance, and room controls with separate operator and viewer permissions.

## Current Status

Tested on real classroom cameras and presented in early working form to university leadership at the National University of Management (NUM). Live tracking, face recognition, browser enrollment, web dashboard, and real lights/AC control are working on the Jetson; custom doorway entry/exit accuracy and automatic profile grouping are still in progress.

## Built With

- **Edge AI:** NVIDIA Jetson Orin Nano Super, TensorRT / CUDA, YOLO26n, TrackTrack, MiniFASNetV2, AdaFace
- **Web & App:** React, TypeScript, Vite, Convex, Python (Starlette / Uvicorn), Qt

<details>
<summary><strong>Developer setup & subsystem docs</strong></summary>

```powershell
.\dev.ps1 setup
pnpm install
.\dev.ps1 doctor
.\dev.ps1 test
```

- [Pipeline & inference](pipeline/pipeline.md)
- [Doorway entry/exit (Passage)](pipeline/passage/passage.md)
- [Cameras & exposure](pipeline/cameras/cameras.md)
- [Classroom lights & AC](classroom/classroom.md)
- [Jetson deployment & operations](jetson/jetson.md)
- [Web dashboard](ui/dashboard/dashboard.md) | [Classroom terminal](ui/terminal/terminal.md) | [Enrollment app](ui/enrollment/enrollment.md)

</details>
