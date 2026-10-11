# Whole-appliance optimization review handoff — 2026-10-11

## Scope and non-negotiable contract

This pass optimized SmartCampus as a complete Jetson Orin Nano appliance: two physical cameras, capture/decode, detector/pose/recognition/PAD, Passage, preview, recording, remote streaming, physical terminal, service scheduling, memory/power telemetry, and benchmark fidelity.

The retained work does **not** intentionally skip frames, lower camera/preview/recording resolution, lower JPEG/video quality, weaken recognition/PAD thresholds, change identity semantics, hide scheduler/capture loss counters, or enlarge queues merely to conceal overload. Recording-pair drops must remain zero. The 30 FPS source cadence is a goal, not a license to falsify throughput.

## Retained changes

### Runtime architecture and inference

- Passage compute is isolated in a spawned process on Jetson so compact track/lifecycle metadata crosses the boundary instead of camera frames or CUDA state. This removes Passage CPU/GIL work from the inference process without changing Passage decisions.
- Detector/pose scheduling overlaps same-frame work where the dependency graph permits it; rejected overlap/prefetch variants that increased contention were not retained.
- Detector prepared input and decoded person boxes are reused by downstream consumers instead of rebuilding equivalent representations.
- Face harvesting is admission-driven/lazy; PAD/face-ID capacity checks are skipped when their queues are empty without changing the admission or decision rules.
- TensorRT AdaFace and MiniFAS binding objects are cached rather than rebuilt per call.
- Exact native TrackTrack filtering/association helpers replace repeated Python row work while preserving stable ordering and tracker semantics.
- Preview box drawing batches consecutive same-color boxes into one OpenCV call when pose drawing is off; pixel ordering is preserved.
- Exposure metering uses the room result first and skips face percentiles when close-face geometry proves those percentiles cannot affect the decision. Recording metadata reads only the exposure fields it actually records.

### Capture and camera ownership

- Camera child processes publish through a bounded shared-memory ring with explicit leases, visible sequence gaps, and visible ring exhaustion. No metric is suppressed to make overload look healthier.
- Identity normalization is skipped when the active camera profile has no flips; direct destination capture is reused where the backend supports it.
- Inside 1920x1080 MJPEG capture now decodes directly from `jpegdec max-threads=4` to BGR, removing the redundant `videoconvert` stage. Twelve retained physical MJPEG packets produced byte-for-byte identical BGR output through the old and new paths. See `jetson/receipts/camera-direct-bgr-20261011.json`.

### Recording and streaming

- Recording resize/publication work runs outside the engine critical thread while preserving exact A/B pair ownership. Recorded-pair drops remain zero in the accepted loaded runs.
- The recorder keeps the installed conservative resource policy (`CPUQuota=50%`, `CPUWeight=1`, `Nice=19`, `SCHED_IDLE`, idle I/O). More aggressive scheduler policies improved one metric by stealing resources from inference/enrollment and were rejected. See `jetson/receipts/recording-resource-policy-20261011.json`.
- MPEG-4 `q:v=3` is retained. x264 CRF14 was the only software H.264 sweep point with no measured quality regression on every stress clip, but used about 3.59x the storage for only about 12% encoder CPU savings; lower-CPU x264 settings regressed quality.
- Remote preview is still encoded once per camera frame and shared across viewers. The framed transport now emits header+JPEG in one ASGI body chunk. Wire bytes, JPEG quality, dimensions, and cadence are unchanged. Busy remote-process CPU fell from about 36.9% to 33.3% of one core in the matched short A/B. See `jetson/receipts/remote-onechunk-20261011.json`.

### Measurement and operations

- Benchmark/soak reporting now records capture-process CPU separately from read wall time, process attribution, service resource policy, provenance hashes, and visible scheduler/capture loss accounting.
- Expensive status percentile work is amortized rather than recomputed on every status publish.
- Jetson mutating operations are serialized so deploy/benchmark experiments cannot silently steal camera/service ownership from each other.

## Rejected or intentionally not retained

- Minimal X/GNOME removal: a dedicated minimal-session trial caused an X11 I/O failure in the recorder/runtime stack. The known-good GDM/Xorg/xcb session was restored. Desktop simplification remains a future item, not a retained production change.
- Terminal direct-paint scaling: pixel-identical locally but produced essentially no appliance-level terminal/Xorg CPU gain.
- Recorder CPUQuota=100%, higher CFS priority, and SCHED_OTHER variants: these changed contention rather than removing work and harmed enrollment/inference consistency.
- Native C++/ctypes exposure-metering replacement: numerically matched the NumPy reference but was slower on the representative 20-face batch, so the extra compiler/runtime surface was removed. See `jetson/receipts/exposure-native-metering-20261011.json`.
- Fixed-1080p native detector preparation: pixel-exact, but it did not show a repeatable whole-appliance benefit over the simpler OpenCV path. The specialization and its runtime compiler surface were removed in the final cleanup.
- Native batched pose-face geometry: output-equivalent, but slower at the common small batch and only a small win at unusually large batches. The C++/ctypes layer and batch plumbing were removed rather than carrying several hundred lines for a marginal case.
- NVIDIA preview JPEG paths on the current image: faster path was not quality-equivalent; the quality-preserving NVMM/VIC path was slower.
- Hardware recording encode: Orin Nano has no NVENC encoder. Installing another image or package cannot enable it; the tested V4L2/OMX/NVIDIA paths are not a recovery route.
- AdaFace adaptive scheduler estimator, pinned detector output/input staging, mapped-host camera input, detector prefetch streams, asynchronous PAD/AdaFace concurrency, early detector/pose overlap variants, larger queues, and naive GPU overlap: no repeatable whole-appliance gain or worse contention/coverage.
- Replacing the person detector with pose boxes: replay did not preserve detector-owned person coverage in dense scenes.
- 918 MHz GPU profile: produced OC3 over-current events. The qualified 816 MHz GPU / 1728 MHz CPU profile remains selected; see the current clock-sweep receipt.

## Measured state at consolidation

Normal/light scenes sustain about 30 FPS per camera. Recent accepted short loaded runs are roughly 25–26 FPS/camera in busy and 18–19 FPS/camera in overload. These numbers are workload measurements, not a new hard guarantee.

The remaining busy/overload fidelity limit is explicit: capture sequence misses and `LatestFrameScheduler` replacements still occur when sustained processing falls below the 30 FPS camera source. No finite queue can eliminate that indefinitely while compute remains slower than the source. Those counters remain visible and are the main reason short loaded benchmark coverage is still reported incomplete.

The largest remaining appliance costs are approximately:

- engine/benchmark parent near one CPU core in dense synthetic phases, distributed across the main thread and workers rather than one obvious Python hotspot;
- two software recording FFmpeg encoders roughly 60–80% of one core combined during event mode;
- Camera A decode roughly 11 ms CPU/frame after the direct-BGR simplification, Camera B roughly 7 ms/frame;
- demand-active remote preview roughly low-30% of one core in busy after the one-chunk transport change;
- physical terminal + Xorg + GNOME roughly 25–35% of one core, with GNOME itself only a small portion;
- Passage process roughly 10–20% of one core depending on scene activity.

Memory pressure is currently healthy by `MemAvailable` (roughly 1.9–2.0 GiB in recent live soak). Existing swap usage appears largely historical/inactive; do not treat non-zero swap occupancy alone as active pressure. Power/thermal protection and OC3 counters remain part of acceptance.

Later work reduced [polling cost](polling-cost-20261011.json) and removed
[old desktop indicator groups](desktop-indicator-cleanup-20261011.json).
Use the Jetson owner for the latest reference; the costs above describe this
earlier consolidation and must not be mixed with later full runs.

## Review result and later work

The October 11 code review retained the measured wins and removed unused camera
hooks, rejected benchmark adapters and repeated detector buffer checks. It fixed
model rollback after early rename failures, restoration after partial service
masking, shared-tensor pose item counts and unreadable source-directory reporting.
These fixes do not establish a new throughput result. Historical pose item counts
can be incomplete; the Jetson owner explains that limitation.

Identity rechecks every six seconds, introduced before this review, are a behavior
change from the earlier lock-until-retirement policy. The current policy is kept;
do not describe it as an exact-output optimization. Rejected native layers remain
removed. Generated tracker libraries now belong to `tracking/output`; old ignored
cache copies were left in place because tool policy blocked their removal.

Continue removing repeated work across the appliance. Orin Nano recording must use software encoding or separate hardware; see [NVIDIA's device guide](https://docs.nvidia.com/jetson/archives/r36.5/DeveloperGuide/SD/Multimedia/SoftwareEncodeInOrinNano.html). Any recording change must preserve 960x540 pixels, quality, cadence and playback compatibility. Investigate measurement overhead before interpreting benchmark/live differences. Native camera ingest or a smaller display stack needs new evidence beyond the rejected trials. Any detector/pose consolidation must preserve detector-owned person semantics on dense replay.

Do not “solve” the remaining misses by suppressing counters, increasing freshness-dropping, lowering FPS/quality, or accumulating an unbounded FIFO. The honest endpoint is either enough compute to consume the physical source continuously or a source-level backpressure/cadence design that is itself an explicit product decision.

## Evidence anchors

- `jetson/receipts/whole-appliance-runtime-audit-20261009.json`
- `jetson/receipts/whole-appliance-optimization-trials-20261009.json`
- `jetson/receipts/camera-direct-bgr-20261011.json`
- `jetson/receipts/remote-onechunk-20261011.json`
- `jetson/receipts/recording-resource-policy-20261011.json`
- `jetson/receipts/exposure-native-metering-20261011.json`
- `jetson/benchmark/output/camera-direct-bgr-refined-confirm-20261011`
- `jetson/benchmark/output/remote-onechunk-control-short-20261011`
- `jetson/benchmark/output/remote-onechunk-candidate-short-20261011`

This handoff intentionally distinguishes accepted implementation, rejected experiments, and unresolved load limits so the next review can resume from measured evidence rather than intuition.
