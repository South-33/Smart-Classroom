This is the project's AGENTS.md

# Notes
- `config.json` is the portable versioned production schema; ignored `.codex/jetson_production_config.json` owns Jetson TensorRT paths and physical camera calibration.
- The production engine is the sole camera/model owner; operator and kiosk are shared-memory clients and must not import inference or capture stacks.
- While both cameras are healthy, `LatestFrameScheduler` emits only latest A+B batches; single batches are valid only after one capture child is explicitly down. Production `pair_rate_fraction` is 0.98; 1.0 is diagnostic-only because it removes delivery-jitter margin.
- Keep BLAS/OMP at one thread in the engine entry point; ByteTrack's tiny Kalman matrices otherwise spin all six Orin cores and halve person-active throughput.
- ELP MJPEG uses bounded GStreamer software decode and a reader-pinned five-slot lease buffer; the physical stream did not negotiate with `nvjpegdec`.
- The capture writer never waits for inference/preview; `ring_no_free_slots` is the backpressure alarm, and scheduler down transitions release obsolete unconsumed leases. Status publication is coalesced off the inference thread with periodically refreshed rolling metrics.
- AdaFace and browser enrollment share one SCRFD/AdaFace stack and one GPU owner; enrollment admits one job/image between live batches and atomically swaps the matcher after saving.
- Hosted enrollment holds the inference-admission transaction lock through staged cloud/local commit, and identity rename/delete uses the same admission-first lock order so controls cannot be lost to an older staged store.
- Verified full hosted enrollment is a label-level replacement: it publishes exactly the new source-backed samples plus derived centroid and retains every uploaded JPEG in R2; `mergeForWorker` remains for legacy/manual convergence only.
- Backend cleanup is disabled by default and requires persisted replacement/source-manifest, active-switch, cold-smoke, rollback, and expired-retention evidence; `purged` source media is not recoverable for migration.
- AdaFace warms SCRFD once during startup so TensorRT allocates its deferred workspace before the first live face; the replay profiler holds the same performance lease by default so cold-start allocation and DVFS differences do not masquerade as pipeline results.
- `tools/profile_pipeline_workloads.py` is an overlay over the shared model-batch executor; its contract/hash guard must fail on stream, config, adapter, or shared-seam drift instead of producing incomparable benchmark numbers.
- CVLFace IR101 checkpoints use RGB at the AdaFace boundary; persisted `-rgb-v1` namespaces are incompatible with old BGR vectors, so checkpoint changes require rebuilding from verified R2 enrollment media rather than relabeling embeddings. Missing-media audits keep the active legacy store in place.
- Calibrated pose-only matched both labeled session-4 outside entry windows and all 10 supplemental positive Phanith tracks, but retained 94.8% of SCRFD accepted snapshots; `pose_first_hybrid` is production-capable but must remain flag-off (`scrfd`) until RGB rebuild, independent impostor/liveness labels, and Jetson qualification pass.
- Jetson validation uses 25W, cool fan, 816 MHz GPU, and 3199 MHz EMC; never select 918 MHz, and compare cumulative OC3 before/after a run.
- The Jetson config generator uses a validated 608-pixel runtime detector side with the existing batch-2 pose engine; 640 remains the rollback/replay comparator.
- Exposure writes go through the camera owner and pre-write frames are rejected; ELP settle/reversal are 0.8/2.5 seconds, while B0497 uses a 150/180 (15/18 ms) manual shutter target/ceiling at 30 FPS and firmware auto handles darker scenes after gain saturation.
- Raw dual-camera passage takes use `record_dual_camera.py` capture timestamps and `sync.json`; equal media times drift because the two 30 FPS cameras do not produce equal frame counts.
- Documentation owners are `README.md` (pipeline/performance), `camera.md` (cameras), `jetson/README.md` (Jetson operations), and `docs/development.md` (workflow).
- Use `dev.ps1 jetson deploy` for the normal hardware loop; machine-specific SSH facts stay in ignored `.codex/jetson.env`.
