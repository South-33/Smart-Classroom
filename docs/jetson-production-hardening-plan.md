# Jetson Production Hardening Plan

This is the bounded acceptance plan for the Orin Nano Super terminal. The normal runtime remains the current async latest-frame dual-camera scheduler; the abandoned `d20f231` reader-process/predicate experiment is evidence only and must not be merged without a new hardware benchmark.

## Completed

- Keep the supported NVIDIA `25W` mode, DVFS, CPU idle, and `nvfancontrol` as the safe continuous default. The measured GPU+EMC clock lease is now explicit opt-in only.
- Disable guest-memory embedding collection in schema defaults, the tracked example, the laptop config, and the Jetson runtime path while retaining explicit opt-in tests.
- Stop Convex identity polling while a live job is active; serialize hosted GPU admission; defer under memory pressure; requeue interrupted downloads; bound each frame download; release hosted GPU allocations; and exponentially back off repeated transport errors.
- Isolate Windows DirectShow enumeration so native virtual-camera logs do not bury operator messages.
- Fix the Windows-to-Bash doctor transport and the finite-camera test harness reconnect hang.
- Make the generated `.codex/jetson_runtime_config.json` anchor all doorway model and scene resources to the repository config.
- Restore a tracked user-service installer with crash/OOM restart and stale performance-lease cleanup.
- Rework adaptive exposure around one timestamped post-inference observation per processed frame; reject write-pending/pre-write frames, fix completion timing and subject transitions, suppress sub-step pumping, protect weighted facial highlights, retain mixed head fallbacks, and bound Jetson shutter to cadence-safe ceilings.

## Acceptance

- Python unit and scheduler/UI suites pass locally.
- Web type/build checks pass.
- `dev.ps1 jetson doctor` and `dev.ps1 jetson check` pass against the deployed checkout.
- Both physical cameras negotiate their expected profiles and produce changing frames.
- A physical dual-camera run reaches processed frames on both slots without CUDA/OOM/provider fallback, repeated Convex polling errors, or a stuck first frame.
- During the run, `tegrastats` shows stable memory/temperature and no over-current or thermal-throttle warning. The clock lease stays inactive unless a deliberate benchmark sets `SMARTCAMPUS_JETSON_PERFORMANCE=1`.

The final deployment gate remains a representative multi-hour on-site soak with the production display, enclosure, power supply, and both cameras. A short remote acceptance run catches software regressions but cannot substitute for that physical evidence.

## July 21 Acceptance Evidence

- Local pinned environment: `414` tests passed; the hosted web production build passed.
- Jetson smoke and acceleration checks passed with TensorRT, CUDA, and CPU fallback providers present; the harmless DRM discovery warning no longer appears in standalone tools.
- Hardware diagnostics found both named cameras and read changing native frames at `2320x1744` MJPG and `1920x1080` YUYV. The harness now fails on zero cameras and temporarily releases an active desktop service before probing.
- The production service returned to `active/running` after the check. Guest memory remained disabled, the ELP generated startup gain was `25`, and shutter ceilings were `313` ELP / `100` B0497.
- A sustained dual run stabilized near `5.5 FPS` per stream and `181 ms` full processing latency with paired YOLO batches, normal memory pressure, about `2.1 GiB` available RAM, about `3.8 GiB` process RSS, temperatures below `60 C`, roughly `8 W` input power, and no observed over-current, undervoltage, thermal-throttle, OOM, provider-fallback, or repeated Convex errors.
