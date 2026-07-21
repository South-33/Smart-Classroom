# Jetson Production Hardening Plan

This is the bounded acceptance plan for the Orin Nano Super terminal. The normal runtime is the async latest-frame dual-camera scheduler backed by one isolated capture process per physical camera. The failed `d20f231` experiment was reimplemented with reader-pinned triple buffers and verified on both real cameras; do not restore its sequence-before/after copy loop.

## Completed

- Keep the supported NVIDIA `25W` mode, CPU DVFS/idle, and `nvfancontrol`. The production service uses a balanced reversible lease (612 MHz GPU floor plus 3199 MHz EMC); an OC3 monitor immediately releases it back to normal DVFS if the hardware counter increments.
- Disable guest-memory embedding collection in schema defaults, the tracked example, the laptop config, and the Jetson runtime path while retaining explicit opt-in tests.
- Stop Convex identity polling while a live job is active; serialize hosted GPU admission; defer under memory pressure; requeue interrupted downloads; bound each frame download; release hosted GPU allocations; and exponentially back off repeated transport errors.
- Isolate Windows DirectShow enumeration so native virtual-camera logs do not bury operator messages.
- Fix the Windows-to-Bash doctor transport and the finite-camera test harness reconnect hang.
- Make the generated `.codex/jetson_runtime_config.json` anchor all doorway model and scene resources to the repository config.
- Restore a tracked user-service installer with crash/OOM restart and stale performance-lease cleanup.
- Rework adaptive exposure around one timestamped post-inference observation per processed frame; reject write-pending/pre-write frames, fix completion timing and subject transitions, suppress sub-step pumping, protect weighted facial highlights, retain mixed head fallbacks, and bound Jetson shutter to cadence-safe ceilings.
- Decode the full-resolution ELP MJPEG stream through bounded GStreamer at 15 FPS, isolate both capture stacks from inference, publish through reader-pinned three-slot shared memory, and copy only when the AI process has room for one pending frame.
- Preserve original camera frames while asking Ultralytics to letterbox mixed 4:3/16:9 batches to their smallest common rectangle (`608x800`) instead of `800x800`.
- Contain the desktop service at `MemoryHigh=6G` / `MemoryMax=6.5G`; terminal failures exit for a fresh systemd process rather than reloading TensorRT repeatedly in one process.

## Acceptance

- Python unit and scheduler/UI suites pass locally.
- Web type/build checks pass.
- `dev.ps1 jetson doctor` and `dev.ps1 jetson check` pass against the deployed checkout.
- Both physical cameras negotiate their expected profiles and produce changing frames.
- A physical dual-camera run reaches processed frames on both slots without CUDA/OOM/provider fallback, repeated Convex polling errors, or a stuck first frame.
- During the run, `tegrastats` shows stable memory/temperature and no new over-current or thermal-throttle event. `oc3_event_cnt` must remain unchanged while the balanced lease is active.

The final deployment gate remains a representative multi-hour on-site soak with the production display, enclosure, power supply, and both cameras. A short remote acceptance run catches software regressions but cannot substitute for that physical evidence.

## July 21 Acceptance Evidence

- Local pinned environment: `433` tests passed; the hosted web production build passed.
- Jetson smoke and acceleration checks passed with TensorRT, CUDA, and CPU fallback providers present; the harmless DRM discovery warning no longer appears in standalone tools.
- Hardware diagnostics found both named cameras and read changing native frames at `2320x1744` MJPG and `1920x1080` YUYV. The harness now fails on zero cameras and temporarily releases an active desktop service before probing.
- The production service returned to `active/running` after the check. Guest memory remained disabled. ELP normally uses shutter `250`, startup gain `12`, and emergency ceiling `313`; B0497 meters shutter `5..35` at minimum gain and avoids immediate full-range subject jumps.
- The pre-optimization mixed-camera baseline sustained only `4.9-5.5 FPS` per stream. Isolated capture measured ELP direct OpenCV decode at `19.43 FPS` and bounded GStreamer software decode at `30.14 FPS`; `nvjpegdec` could not negotiate this camera's MJPEG stream.
- The production candidate sustained roughly `8.0-10.0 FPS` per stream (mostly `8.5-9.5`) for ten minutes with paired batches, stable `3.93 GiB` main-process RSS, about `1.94 GiB` available RAM, no restart/OOM/provider fallback/repeated Convex error, `~9.43 W` average input, and `~63 C`. OC3 stayed at `2` and the cgroup remained below its `6G` high watermark.
- Pinning GPU+EMC at the 25W-mode GPU ceiling reached `~10.5-10.8 FPS` but incremented OC3 and was rejected. MAXN Super plus the balanced lease did not increment OC3 in a short test but offered too little representative benefit to justify an experimental continuous mode; production was restored to NVIDIA `25W` mode.
- Rebuilding `yolo26n.engine` on the deployed module removed TensorRT's cross-device-plan warning. The hardware-local engine and runtime config remain ignored and must be rebuilt after JetPack/TensorRT/hardware changes.
