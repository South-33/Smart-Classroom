This is the project's AGENTS.md

# Working memory
- The repository is domain-first: `pipeline/` owns the single production inference/runtime implementation, `entry/` owns doorway/entry evaluation and tooling, `desktop/` owns operator/kiosk launchers, `web/` owns the hosted app, and `jetson/` owns hardware/deployment glue. Do not recreate a generic root `tools/`, `models/`, `configs/`, or `src/` drawer.
- Keep exactly one tracked project `AGENTS.md`, at repository root. Put durable explanations in the small documentation set rather than nested agent files.
- `config.json` is the portable production schema. Ignored `.codex/jetson_production_config.json` owns Jetson TensorRT paths and physical camera calibration.
- The canonical pipeline contract is `yolo26n-pose` + Ultralytics `pose` at detector side 608, SCRFD 320x320 for face detection/cropping, and AdaFace IR101 WebFace12M RGB-v1 for recognition. Normal local and Jetson tools must consume this shared implementation rather than construct a second inference stack.
- The production engine is the sole camera/model owner. Operator and kiosk processes are shared-memory/status clients and must not import or instantiate inference/capture stacks.
- While both cameras are healthy, `LatestFrameScheduler` emits latest A+B batches; single batches are valid only after one capture child is explicitly down. Production `pair_rate_fraction` is 0.98; 1.0 is diagnostic-only.
- Keep BLAS/OMP at one thread in the production engine. ByteTrack's small Kalman operations otherwise oversubscribe the Orin CPU and materially reduce throughput.
- ELP MJPEG uses bounded GStreamer software decode and the reader-pinned lease buffer; the physical stream did not negotiate reliably with `nvjpegdec`.
- Capture writers never wait for inference/preview. Treat `ring_no_free_slots` as a backpressure alarm.
- AdaFace and hosted enrollment share the one SCRFD/AdaFace GPU owner. Enrollment work is low-priority between live batches; verified full enrollment replaces the label with source-backed samples plus derived templates and retains source JPEGs in R2.
- CVLFace/AdaFace IR101 production embeddings are RGB-v1. Do not mix old BGR namespaces; checkpoint/color changes require rebuilding from verified source media.
- `smartcampus-telemetry.service` owns bounded, privacy-safe Jetson health history only; it must never persist identities, tracks, passage events, frames, or images.
- Jetson validation uses the established 25W/cool-fan/816 MHz GPU/3199 MHz EMC profile. Never select the 918 MHz GPU profile, and compare OC3 before/after performance runs.
- Use `dev.ps1` as the supported laptop entry point and `dev.ps1 jetson ...` for hardware operations. Machine-specific SSH facts stay in ignored `.codex/jetson.env`.
- Normal Vercel deployment is GitHub-driven: test, commit, and push `main`; do not use manual `vercel deploy` unless the GitHub integration is unavailable or the user explicitly requests it.
- Keep archives local to their domain (`pipeline/archive/`, `jetson/archive/`, etc.). Archived code is for reproducibility, not a canonical starting point.
