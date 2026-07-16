This is the project's AGENTS.md

# Notes
- `src/smartcampus/config.py` is the portable config/schema source of truth; keep `default_app_config()`, `default_config_payload()`, and non-hardware sections of `config.example.json` aligned, while `config.json` and ignored `.codex/jetson_runtime_config.json` remain deployment-specific.
- Use `dev.ps1` for normal laptop work and `dev.ps1 jetson ...` / `tools/jetson.ps1` for remote work; machine-specific SSH facts belong only in ignored `.codex/jetson.env`, templated by `configs/jetson.env.example`.
- Documentation has one owner per concern: `README.md` is the pipeline/benchmark ledger, `camera.md` is the camera ledger, `docs/jetson.md` is the edge runbook, and `docs/development.md` is the workflow/index; update the owner instead of repeating operational instructions.
- PAD fixtures under local-only `Liveness test/` are private; rerun `tools/evaluate_pad_models.py --include-videos --sample-every 30` before changing PAD defaults, and never commit fixtures/manifests.
- Passive CNN PAD is disabled in live defaults and FaceNox is advisory/benchmark-only until local video evidence proves acceptable false rejects; keep model-specific preprocessing/class order and SCRFD landmark-guided PAD crops.
- `FaceQualityGate` runs after SCRFD and before PAD/AdaFace; a bad crop defers only that observation and must not consume face cadence/budget or poison identity evidence.
- AdaFace batches only already-scheduled same-frame candidates (including paired streams); do not delay faces to manufacture batches or move SCRFD/PAD preparation into the detector scheduler.
- Guest memory reuses the same quality/PAD/AdaFace observation after student matching fails; keep it separate from enrollment, store no raw crops, transfer liveness on valid track reuse, and resolve matching fragments when a guest becomes a student.
- Identity matching is backend-specific and uses accept/hold/unknown plus distinct-label top-two margins; never mix backend embeddings or collapse the policy to one threshold.
- Guided enrollment starts before the first usable embedding, tolerates delayed/recent evidence, and writes curated samples plus a template to the active backend registry; strict live-only or landmark-only gates stall real enrollment.
- Run full-class Ultralytics detection/tracking and post-filter people in Python; keep duplicate-person suppression before identity, doorway logic, and rendering, and tune ByteTrack with real clips rather than raising global confidence by intuition.
- Detector downscaling belongs in Ultralytics `imgsz`/`detector_max_side` on the original frame so face/PAD crops retain original coordinates; manual pre-resize/remap adds drift.
- Match benchmark harness to the proposed change and run `tools/check_runtime_acceleration.py` before trusting timings; CPU ONNX Runtime can silently shadow GPU providers and look like a pipeline regression.
- Desktop preview and live capture share `open_video_capture()`, `normalize_camera_frame()`, project camera profiles, raw-frame Qt updates, background readers, and latest-frame handoff; avoid JPEG round-trips or synchronous UI reads.
- Windows named cameras use DirectShow order and worker-thread COM initialization; enumeration must not open every camera, and hardware settings belong in matched camera profiles rather than global defaults.
- Capture freshness, AI-input freshness, and processed-frame publication are distinct metrics; diagnostics must retain stable rolling `RECENT`/`AVG`, pacing, face-gate, work-split, and all-stream fields even when zero.
- Single-camera and exactly-two-camera runs use background readers, freshness-first handoff, bounded FPS-derived wait-to-pair detection batching, and per-slot downstream workers; do not reintroduce lockstep reads, fixed sleeps, or tiled runtime canvases.
- Face-check cadence is per track and active enrollment bypasses the cap; the intended live preset is `yolo26s-bytetrack-adaface-efficient` with `face_check_interval=3`.
- The constrained Jetson pilot overrides the portable YOLO26s preset artifact with target-built `yolo26n.engine` and cached FP32 TensorRT SCRFD; regenerate caches after model/ORT/TensorRT/hardware changes and validate with real Arducam plus dual-batch harnesses.
- Jetson performance uses the reversible GPU+EMC lease while CPU DVFS/idle, the supported 25W envelope, and `nvfancontrol` remain active; manage it with `tools/install_jetson_performance_profile.sh`, not permanent blanket `jetson_clocks`.
- B0497 brightness control holds manual exposure fixed and adjusts UVC gain from live driver bounds; firmware low-light switching stays disabled until physically calibrated, and subject metering must yield to whole-scene clipping brakes.
- Arducam low-light denoise is profile-scoped, detector-only, and off by default; keep FaceID/PAD/rendering on raw frames and benchmark before changing its CPU/CUDA path.
- `Process Cap FPS` includes copies, detector-only denoise, inference, gain observation, and stage publication; validate it against `tools/benchmark_live_camera.py` after first-frame startup.
- Door passage counting is owned by `DoorPassageCounter` plus the paired-camera reconciler; validate original/mirror/reverse and near-edge growth scenarios with the doorway evaluation tools before replacing it with line/feet crossing assumptions.
- Browser enrollment lives in `web/` (`/student`, `/student2`, `/student3`) with Convex/R2 metadata/blob separation and six-view guidance; keep secrets out of git and use the shared hosted worker instead of adding a second sync path.
- Desktop Python is the active operator product; FastAPI and `student-app/` are secondary/experimental, and Jetson hardening must not force architecture choices that hurt the later stronger-GPU deployment path.
