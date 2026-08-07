# Web rules

The hosted web app does not define the Jetson recognition pipeline.

- Enrollment browser guidance uses MediaPipe Face Landmarker for pose/quality/capture selection only.
- Do not add YOLO/AdaFace inference to standalone web/HTML previews as a shortcut. Edge inference belongs to the shared Python pipeline under `src/smartcampus`.
- The canonical edge contract is `yolo26n-pose` + Ultralytics `pose` + detector max side `608`, with SCRFD at `320x320` + AdaFace for face recognition. See `../src/smartcampus/pipeline_contract.py` and `../docs/pipeline.md`.
- If a web tool needs edge-derived information, consume an existing API/status artifact rather than reimplementing the model stack.
- Keep enrollment success authoritative: only backend `completed` state may show completion.
