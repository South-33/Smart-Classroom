# Engineering memory

This file is for SmartCampus facts that are **useful but not obvious from reading the current code/config**.

Keep here:
- why a production choice exists when a future agent might reasonably undo it;
- what a recorded dataset is good or bad evidence for;
- rejected/not-promoted ideas and the reason they failed;
- hardware/performance facts that were expensive to learn;
- benchmark results only when they explain a durable decision.

Do not keep here:
- a tour of code that is easy to discover;
- raw benchmark logs or chronological experiment diaries;
- duplicated config values unless the value has an important non-obvious reason;
- generic engineering process advice.

Raw evidence belongs under ignored `output/`. Camera-specific knowledge belongs in `docs/cameras.md`; Jetson commands/recovery belong in `jetson/jetson.md`.

When an experiment settles an idea, add or update one row in **Rejected / not promoted / removed**. Short is better: what we tried, what happened, and what would have to change before trying it again.

## Current decisions that are easy to accidentally undo

### One production inference path

Live, replay, preview, and serious benchmarks reuse the production wrappers under `src/smartcampus/`. A quick experiment may use a reference implementation to screen a model, but it is not evidence of production equivalence until the survivor is run through the canonical path.

The production engine is the only camera/model owner. Kiosk, operator, recorder, and telemetry are IPC clients. This is primarily an ownership/memory rule: a second model or camera owner on the Orin has caused allocator/contention failures even when each workload fits by itself.

### Fresh A+B observations beat backlog

The scheduler is latest-only and bounded per camera. While both cameras are healthy, production work is an A+B batch; single-camera work is only valid after the peer reader is explicitly down. Do not introduce FIFO backlog or wait across camera ticks merely to fill a bigger model batch.

BLAS/OMP stays at one thread in the production engine. ByteTrack/FastTracker matrix work is small enough that unrestricted native threading oversubscribes the Orin CPU and reduces throughput.

### Track everyone; gate pose after tracking

Production human stack:

`YOLO26n Detect -> FastTracker -> doorway-local RTMPose-T -> pose-derived face opportunity -> deferred AdaFace`

The inside-camera pose gate is intentionally **after** FastTracker. Filtering people before tracking looked like an easy compute win, but the real overlap recording lost the rear person: exact two-person overlap fell from 11/13 frames to 5/13 (6/13 with later neighbor expansion). Keep tracking input broad and reduce pose work after association.

The inside direct pose gate uses `bbox.bottom / frame_height >= 0.76` or an image-edge-clipped track. `0.76` is site geometry, not a model constant. A direct neighboring track can be included when it overlaps vertically and is very close horizontally; do not use transitive neighbor closure because chains of classroom boxes can pull the whole room into pose.

Detector side `640` is intentional. `608` lost the rear overlap track.

### RTMPose runtime

Pose crops come from the original 1920x1080 decoded frame, never the resized detector image.

RTMPose-T uses fixed CUDA-graph runners for B1/B2/B4/B8 and greedily chunks larger ready batches. Do not wait for a future camera tick to fill a pose batch. Exact graph shapes through B10/B16 worked, but startup/memory grew sharply (~49 s startup in the experiment); the four power-of-two runners are the qualified compromise.

Do not use RTMPose TensorRT-EP FP16: same-crop parity produced catastrophic landmark-error tails. TensorRT-EP FP32 was correct but did not give a useful speed win. Ordinary dynamic ORT `session.run()` batching also had severe latency spikes.

### Observe first, recognize second

Do not make AdaFace synchronous with every observation tick. RTMPose first produces a cheap face opportunity (small ROI + solved geometry). Keep the best pending opportunity per track and consume at most the ready recognition batch when no fresher A+B observation is waiting.

AdaFace TensorRT B2 is the normal sweet spot: the second face costs little over B1, while B3/B4 are materially more expensive. B1 remains the natural fallback when only one useful face is ready.

SCRFD is for guided enrollment/reference evaluation, not a live-recognition fallback. A resident pose->SCRFD hybrid added tail latency and did not improve accepted target identity on the identity recording.

The live pose-face geometry floor is 20 px eye separation plus the current confidence/relative-span/nose-offset gates. The 20 px floor retained useful identity evidence earlier than 24/28 px without a meaningful compute benefit from the stricter floors.

Identity matching itself is cheap after template pre-normalization (still around low-single-ms even at hundreds of identities). Do not create a separate async matching service unless new measurements show this changed.

### Guided enrollment stays face-native

Hosted enrollment is intentionally different from the live doorway face path. The browser uses MediaPipe only for capture guidance and selects one sharp source frame for each of seven head-pose buckets. From the same capture canvas it encodes both the high-quality source JPEG and a max-720px JPEG processing derivative; it does not decode the source JPEG again just to create the derivative. Convex/R2 keeps the source as the verified provenance/rebuild boundary and records a separate hash/size/variant for the processing derivative. The Jetson uses the derivative only when every frame has the supported derivative contract, and falls back once to the verified source photos if derivative download/integrity or enrollment quality fails. Under the default `ENROLLMENT_SOURCE_RETENTION=retain` policy, both source and processing images remain in R2 so the exact capture can be audited or reprocessed later. Nothing is deleted unless the explicit purge policy is enabled.

Enrollment SCRFD is a pinned SHA-256-verified dynamic-batch SCRFD-10G artifact, not the fixed-B1 `buffalo_l/det_10g.onnx` graph. The measured production ceiling is deliberately B2, not the largest possible batch: on the Orin Nano Super the full-stack SCRFD forward/D2H p95 was ~9.3/13.1/16.3/20.3 ms for B1/B2/B3/B4. Seven guided frames therefore run B2+B2+B2+B1. SCRFD resize/blob preparation and postprocess/NMS/alignment stay on the enrollment worker; only the short accelerator forward/D2H occupies the engine's low-priority GPU slot. AdaFace enrollment also uses B2+B2+B2+B1 even though its resident TensorRT engine is validated through B4. This keeps each enrollment GPU quantum around the measured live-friendly sweet spot and returns control to fresh A+B work between actual accelerator calls.

The live coexistence qualification used seven real max-720px enrollment derivatives while both cameras were processing at 30 FPS. Enrollment completed 7/7 with four SCRFD slots and four AdaFace slots; both streams and paired batches stayed at 30 FPS, OC3 stayed 24 -> 24, sampled board power peaked ~11.57 W, and available memory stayed above ~2109 MiB. With the B2 SCRFD profile resident, hard session4 also qualified at ~64.2 pairs/s, ~28.42 ms cycle p95, and ~2642 MiB process PSS. Treat enrollment as a background burst workload: if live work gets harder, enrollment may finish later rather than taking priority from the camera path.

An identity can be suspended without deleting it. `enabled=false` is persisted with the enrollment record and cloud identity, excludes that record from the immutable matcher snapshot, and bumps the store revision so live track identity evidence is rebuilt. Re-enrollment preserves the administrative enabled state. Deletion remains a separate destructive/tombstoned operation; suspension does not delete vectors, source provenance, or the local profile image and does not rewrite historical passage events.

### Passage logic is model-free

Production passage detection uses `HandoffTransitionDetector`; the learned motion classifier is not the production decision path. It uses tracker trajectories, camera role, handoff-zone geometry, disappearance/emergence timing, and cross-camera reconciliation.

Identity may arrive after a person disappears from the observation frame. Passage identity resolution therefore attaches a later accepted identity to the exact saved `(slot_id, track_id, timestamp)` endpoint. Do not replace that with nearest-person or nearest-time relabeling.

### Preview / recorder ownership

The detector-prepared preview is annotated once and published through IPC for kiosk, operator, and the Tailscale remote bridge. The bridge may JPEG-encode that bounded preview only while a remote viewer is active; it must never open cameras/models or introduce another render path in the engine.

Recording has a separate **clean 960x540 IPC source** produced by the engine from the already-owned 1920x1080 camera frame. This is a real half-scale source, not an upscale of the 640x360 detector/display preview. The half-scale `INTER_AREA` resize is the measured quality/performance knee on the Orin: roughly ~0.65/0.87 ms p50/p95 in isolation and ~1.1/1.7 ms in the integrated live engine. 1280x720 cost ~3.65/6.58 ms per camera even with `INTER_LINEAR` (~5.0/8.05 ms with `INTER_AREA`), while nearest-neighbor was fast only by accepting visible aliasing risk. Keep display IPC and recording IPC separate so higher recording detail does not force kiosk/remote clients to move more pixels.

Operator timing telemetry must preserve accounting boundaries. `batch_cycle_ms` is the exact per-batch scheduler wait plus dispatched engine wall; `batch_total_ms` is the dispatched wall through frame-lease release. The dispatched wall is partitioned into manifest construction, `process_model_batch`, exposure observation, preview queue handoff, recording resize/metadata handoff, passage work, and an explicit `batch_other_ms` residual. The model wall separately exposes YOLO, RTMPose total/preprocess/inference/postprocess, tracking, recognition prepare/inline AdaFace/resolve, and `batch_model_residual_ms`. Do not "improve" the dashboard by hiding residuals or adding nested model/background timings to the outer cycle: the point is to let an operator add the same-level numbers and catch new copies/bookkeeping immediately. Preview rendering, recording shared-memory publication, status serialization, remote JPEG encoding, deferred AdaFace, and enrollment are separately labelled background/detector-idle work.

The 2026-08-21 live empty-scene validation checked the arithmetic rather than only the labels: 20.814 ms scheduler wait + 12.428 ms dispatched wall reported 33.241 ms cycle (0.001 ms rounding delta); the named hot-path partitions summed to 12.427 ms versus 12.428 ms reported, and the model substages summed to 8.763 ms versus 8.764 ms model wall. Keep this same-level add-up property as an operator-diagnostics invariant.

A 60-second live soak with the expanded accounting enabled still held 61 combined FPS median / 29.967 paired FPS, detector p50 8.044 -> 8.025 ms, engine memory growth ~0.02 MiB, OC3 24 -> 24, ~11.10 W max board power, and ~59.4 C max temperature. Observability must remain this cheap; if future diagnostic instrumentation changes those gates, move it off the inference thread or remove it.

The recorder remains a low-priority IPC sidecar, not a camera/model owner. It samples the clean source at **2 FPS background / 15 FPS event**, with a two-pair writer queue and the existing 50%-of-one-core service cap. Exact recognition/track/pose metadata is serialized atomically with each recording source frame and copied into `samples.jsonl`; do not reconstruct it from the 2 Hz engine status file. The old status join matched only ~0-0.8% of recent event samples, while the qualified recording IPC produced 450/450 exact frame-index matches at 15 FPS.

## Dataset catalog

Recorded media under `output/dataset_recordings/` is intentionally untracked and may not exist on every machine. The names below are the recordings referred to by benchmarks/docs; check local availability before assuming the files are present.

### `doorway_session4_20260730_180318` — overlap / passage stress take

What it contains:
- ~37.5 s dual-camera doorway recording;
- four human-labelled real crossings: exit, entry, backward exit, spinning/backward-sideways entry;
- long hard-negative regions with disappear/reappear behavior, pass-bys, circling, and camera-edge disappearances;
- useful partial-person/two-person overlap where the rear track is easy to lose;
- legacy A/B timing mismatch: use the tracked ground truth/timebase rules rather than assuming equal media time/frame number.

Use it for:
- detector/tracker overlap behavior;
- doorway pose gating and partial-person geometry;
- passage false-positive/duplicate/miss behavior;
- hard-scene pipeline timing.

Do **not** use it as the primary identity-quality target. The SCRFD-only control also failed to produce accepted Phanith identity there, so "no accepted identity" on this take does not isolate the live face path.

Tracked ground truth: `bench/ground_truth/doorway_session4.json`.

### `doorway_session2_20260730_174838` — sustained identity / alignment take

A longer face-bearing doorway recording used for:
- AdaFace usefulness and face-alignment comparisons;
- pose-face geometry threshold decisions (including the 20 px eye-span floor);
- SCRFD-vs-pose identity-path comparisons;
- longer-run resource/timing drift.

It does not have the same tracked event ground truth as session4, so do not call observation counts "passage recall" or "false-positive rate" unless separate labels are available.

### `doorway_session3_20260730_175931` — quiet baseline

Quiet/empty dual-camera take used as the easy workload in `bench/workloads.json`.

Use it for:
- baseline throughput/resource overhead;
- detecting regressions that exist even without people.

Do not use it to judge tracking, pose, identity, or passage quality.

### Metric naming

Observation-only metrics are not recall. Use terms such as recall, ID-switch rate, or false-positive rate only when the needed ground truth actually exists.

Original-frame person-height buckets used by human-stack reporting are `>400`, `250-400`, `150-250`, `100-150`, `75-100`, `50-75`, `30-50`, and `<30 px`.

## Evidence snapshots that still explain current choices

These are snapshots, not timeless performance promises. Rerun the appropriate harness before using the absolute values for a new claim.

- Quiet live production after the UI/recorder cleanup held about 30 paired observations/s with no scheduler replacements/repeated frames/ring exhaustion. This is why normal production is not intentionally frame-skipped or artificially paced.
- Cached session4 detections: locked FastTracker produced 11/13 exact two-person overlap frames; TrackTrack was slower/worse on the same boxes.
- Controlled detector dropout: current FastTracker and ByteTrack usually preserve ID through roughly 0.5-1.0 s and both fail around ~2 s; a much longer ByteTrack buffer can bridge 2 s but is not justified for this doorway.
- RTMPose B8 is useful: eight crops were ~25.9 ms p95 versus ~28.4 ms as B4+B4, with negligible face-landmark differences in the checked session4 crops.
- The known crowd edge is roughly 20 tracked people with only 4 posed people. With the current detector fast path, serial detector+tracker+pose was ~31.6 ms p95; adding cheap pose-face harvesting reached ~33.3 ms p95. Fully materializing/embedding faces every cycle is not viable there, which is why production stores cheap opportunities and services identity later.
- AdaFace TensorRT supports B1-B4. Current device p50 was ~8.95/10.36/16.09/17.45 ms for B1/B2/B3/B4. B2 is the production sweet spot: it nearly doubles B1 face throughput for ~1.4 ms extra call time, while B3/B4 consume too much hard-scene slack. Session4 with the production deferred B2 policy was ~32.6 ms cycle p95 over 570 timed pairs.
- Guided enrollment uses the same cooperative principle for both face models. True SCRFD batching was output-identical on the seven checked enrollment frames; B2 capped the measured detector forward/D2H p95 at ~13.1 ms versus ~20.3 ms at B4. A live seven-frame enrollment completed as four SCRFD + four AdaFace queue slots without dropping either camera below 30 FPS.
- Cheap pose-face harvesting matters: fully materializing four faces pulled the crowded synthetic case below the desired headroom; storing only cheap geometry/small ROI until AdaFace consumption kept substantially more throughput.
- Recorder event capture is 960x540 at 15 FPS. The direct recorder-path qualification wrote 450/450 pairs in 30 s with zero drops and 450/450 exact metadata matches while the engine held 30 pairs/s. After fixing the paired-source retry sleep, the real `smartcampus-recorder.service` sustained ~15.05 FPS steady-state with zero drops under its existing 50%-of-one-core quota. A 120 s live soak with the 960x540 source active at the engine's ~30 FPS processed cadence held 60 combined FPS / 29.967 paired FPS, OC3 24 -> 24, ~11.06 W max board power, ~59.8 C max temperature, and ~1.90 GiB minimum available memory. The old 640x360/20 FPS path was cheaper but materially lower-detail review video.
- YOLO26 TensorRT is end-to-end, so production does not need generic Ultralytics NMS/result plumbing. The prepared B2 path copies camera A/B directly into reusable CUDA uint8 slots, reuses CUDA RGB/model-input buffers, and does compact CPU result filtering. This removed the host `np.stack`/conversion allocations: isolated canonical B2 was ~7.83 ms p50 / ~8.17 ms p95 with ~0.95 ms prepared-input work. Checked session4 person boxes were numerically identical to the generic path.
- The forensic scheduler trace on session4 (585 timed pairs, 2026-08-20) found no CPU-affinity problem. YOLO inference was ~7.16 ms median with its caller CPU-active ~58%; RTMPose accelerator execution was ~3.72 ms with its caller CPU-active ~17%. RTMPose preprocessing worker tasks were ~3.92 ms median and naturally used all six cores. Linux may move a thread between cores across cycles, but within-stage migration stayed below 1% for YOLO/RTMPose and ~0.2% for pose-prep tasks. The dedicated AdaFace owner remained a separate host thread at ~8.99 ms median. Rich stage markers add about 4 us over the basic clock marker on this Orin, so they are cheap enough for forensic replay but remain disabled in normal production.

## Rejected / not promoted / removed

This is the easiest place to preserve an idea an agent tried. Add one row when a result changes what the next agent should do.

Use:

`| Idea | Result | Why / when to revisit |`

Keep the reason concrete. "Did not work" is not enough; say what failed or what evidence would justify another try.

| Idea | Result | Why / when to revisit |
|---|---|---|
| Pre-FastTracker doorway filter | Rejected | Saved session4 overlap dropped from 11/13 exact two-person frames to 5/13; neighbor-expanded retry only reached 6/13. Revisit only with a method that preserves association evidence. |
| Transitive doorway-neighbor closure | Rejected | Chains of boxes can drag far classroom people into pose. Direct neighbor expansion solves the observed rear-person case without that failure mode. |
| One-frame tracker/next-YOLO overlap | Not promoted | Helped the synthetic 20-track/4-pose case, but creates another in-flight pair/state boundary. The forensic replay also showed a representative 6.8 ms detector inference window still consumed ~4.2 ms of inference-thread CPU, and downstream tracking/pose needs detector output. Revisit only if real sustained crowd telemetry misses target after the synchronous fast path. |
| Async/pinned detector-input staging | Not promoted | Reusable direct CUDA slots reduced synchronous prep to ~0.95 ms. A persistent pinned host stage saved only ~0.02 ms more, and best-case double-buffered side-stream prep+TRT changed ~7.474→7.460 ms p50 while slightly worsening p95 (~7.577→7.613 ms). Not worth another in-flight CUDA batch/stream/event state machine. |
| `detect_every=2` + `pose_schedule=skip` | Not promoted | Session4 cycle p95 improved from ~32.1 to ~23.0 ms and eliminated simulated cadence overruns, but track observations fell 444→426, pose observations 406→373, production face-gate observations 174→167, and unique track IDs increased 8→9. The compute win is real but not free. |
| AdaFace B3/B4 live drain | Not promoted | B3/B4 improve per-face throughput, but device p50 is ~16.1/~17.4 ms versus ~10.4 ms for B2. Hard session4 leaves about one B2-sized idle slot; pathological eight-fresh-pose scenes are already over 33 ms before identity. Revisit only if upstream pose cost drops enough to create measured slack. |
| CPU affinity / manually pinning inference workers | Not promoted | Session4 forensic tracing showed almost no within-stage migration. YOLO was stable, RTMPose preprocessing tasks stayed on one core, and Linux already spread independent prep work across spare cores. Revisit only if a future trace shows repeated migration/descheduling correlated with latency. |
| Fill the RTMPose accelerator wait with current post-model work | Not promoted | The ~3.7 ms RTMPose window leaves its caller mostly waiting, but exposure, preview annotations, passage work, tracking, and face geometry depend on the current result. Camera workers already prepare the next detector frames independently, while AdaFace is another GPU job and is longer than this gap. There is no simple dependency-safe task to move here today. |
| Parallel A/B tracker thread pool | Not promoted | Device test had noisy tails and no median improvement. |
| YOLO temporal B4 | Not promoted | Only ~4.4 ms saved versus two B2 calls while adding buffering, ordering, and a different engine shape. |
| Detector side 608 | Rejected | Rear-overlap person regressed versus 640. |
| Hardware `nvjpegdec` on inside camera | Rejected on current hardware | Did not open the physical camera pipeline reliably; current software `jpegdec` delivered the required cadence. |
| Plain OpenCV V4L2 MJPEG path | Rejected | Physical A/B was ~28 FPS versus ~30 FPS with current GStreamer path. |
| Exact RTMPose CUDA graphs B1-B10/B16 | Rejected | Correct but startup and graph-state memory became large; B1/B2/B4/B8 gives the useful batching benefit with much less state. |
| Dynamic RTMPose `session.run()` batching | Rejected | Severe latency spikes compared with fixed CUDA graphs. |
| RTMPose TensorRT-EP FP16 | Rejected | Same-crop landmark parity had catastrophic error tails. |
| RTMPose TensorRT-EP FP32 | Not promoted | Correct, but no useful speed win over the qualified CUDA path. |
| RTMPose-S Body7 | Rejected | No downstream identity gain over T and slightly worse cost/attempt behavior. |
| RTMO-S | Rejected | One-camera compute was already outside budget; TensorRT-EP graph initialization also failed. |
| Linear pose->SCRFD landmark calibration | Rejected | Improved the landmark proxy but made independent-session embedding agreement worse. |
| Resident live pose->SCRFD fallback | Rejected | No accepted target-track gain on session2 and worse tail latency. |
| RTMPose replacing SCRFD for guided phone enrollment | Rejected | Existing paired face-path evidence found 3212 high-quality target accepts with SCRFD versus 2583 with pose, including 652 SCRFD-only useful faces versus 23 pose-only. Enrollment is only seven close-up uploaded frames and already runs in low-priority GPU gaps, so RTMPose would trade face coverage/five-point alignment for a one-off latency saving that does not improve live throughput. |
| B4/B7 SCRFD as the enrollment queue quantum | Not promoted | A true dynamic-batch SCRFD graph is useful, but the biggest batch is not the best live-system batch. Full-stack forward/D2H p95 was ~13.1 ms at B2 versus ~20.3 ms at B4; B2+B2+B2+B1 adds little total seven-frame work while yielding to A+B much sooner. Production caps enrollment SCRFD at B2. |
| Phone-side max-720px processing derivative | Promoted | The same selected capture canvas produces a high-quality source JPEG plus a derivative whose longest side is 720 px (for example, 1920x1080 becomes about 720x405; this is not standard 1280x720 “720p”). Both are retained in R2 by the default retention policy; the source remains the canonical provenance/rebuild object while the derivative records the exact fast-path input. The Jetson normally downloads only the much smaller derivative and falls back to source on derivative/inference failure. On the checked seven frames the max-720px derivative kept 7/7 accepts with AdaFace similarity to full resolution ~0.972 minimum / ~0.992 median, while the derivative payload was ~0.64 MB total. |
| Single-centroid guided enrollment gallery | Not promoted | The available phone-sweep search is effectively one enrolled subject. Some one-vector centroids score slightly better on its aggregate ranking, but they also give back useful doorway/supplemental recall dimensions. Keep the small pose-cluster gallery until multi-identity genuine/impostor evidence shows a simpler gallery is robust, not just fitted to one person. |
| Learned ONNX passage/motion classifier | Removed | The synthetic classifier failed the first real replay, while the model-free handoff detector fit the actual doorway behavior without another inference stack. The retired implementation lives in Git history rather than the working tree; production config does not accept the model switch. |
| Stricter 24/28 px pose eye-span floor | Rejected | Lost useful session2 identity frames and delayed first acceptance versus 20 px without meaningful compute gain. |
| 918 MHz GPU production profile | Promoted | NVIDIA's stock Orin Nano 8 GB Super 25 W mode permits 918 MHz. On the current CPU-1728/EMC-3199 stack, repeated session4 improved from ~60.18 to ~64.32 pairs/s and from ~30.13 to ~28.21 ms cycle p95 versus 816 MHz. Sustained session2 improved ~69.16 -> ~73.05 pairs/s and ~20.31 -> ~19.39 ms p95. A 10-minute live soak held 60 combined FPS at ~11.37 W/~59.5 C with no new OC3. The rare `hard-limit` synthetic case (30 tracks, 12 poses, 6 face/AdaFace jobs) also survived 100 iterations at 918 with OC3 24 -> 24, ~13.4 W sampled VDD_IN, and ~60.8 C peak GPU/junction temperature. Production therefore holds 918 MHz and automatically falls back to 816 MHz on a first new OC3. |
| Dynamic 816/918 MHz GPU scaling | Not promoted | `nvhost_podgov` and `tegra_wmark` stayed effectively at the 816 MHz performance point on hard session4, so neither recovered the fixed-918 gain. `simple_ondemand` failed profile verification by reporting 612 MHz despite an 816 MHz minimum. Application-driven helper transitions measured ~106-121 ms each way, too slow for a 33 ms cycle. Fixed 918 adds only about 0.1-0.15 W in the recorded A/B while improving hard-scene throughput ~5-7%, so dynamic switching adds complexity without a useful trade. |
| Persistent MAXN_SUPER / 1020 MHz GPU | Rejected | MAXN_SUPER's 1728 MHz CPU alone adds no useful benefit over the reversible 1728 MHz CPU ceiling in 25 W mode. Its 1020 MHz GPU point was faster on ordinary hard session4 (~66.66 pairs/s, ~27.15 ms p95), but the 30-track/12-pose/6-face `hard-limit` stress caused six OC3 events (18 -> 24) in one short run and triggered automatic clock restoration. Keep production at 25 W / CPU 1728 / GPU 918 / EMC 3199. |
| Exponential face retry/backoff / max face checks | Removed | It compensated for the old synchronous expensive face path. Cheap pending opportunities made it unnecessary. |
| One-face-per-live-tick recognition budget | Removed | AdaFace B2 is the useful compute shape; observation priority now decides when recognition runs. |
| Giant 600x1024 OpenCV kiosk composition | Removed | Duplicated layout/render work and cost ~7.5 ms/draw. Lightweight Qt panes replaced it. |
| 1280x720 recording source | Not promoted | More pixels are useful, but 1920x1080 -> 1280x720 cost ~3.65/6.58 ms p50/p95 per camera with `INTER_LINEAR` and ~5.0/8.05 ms with `INTER_AREA`. 960x540 is an exact half-scale and costs about ~0.65/0.87 ms in isolation, so it gives substantially more detail than 640x360 without spending several milliseconds per camera every live cycle. |
| Nearest-neighbor 1280x720 recording resize | Rejected | It makes the resize cheap (~0.74 ms median) by accepting aliasing/jagged detail. That is the wrong quality trade for evidence/review video. |
| Fragmented MPEG-4 MP4 recorder | Not promoted | GStreamer `mp4mux` fragments made an in-progress MP4 readable after completed fragments, improving abrupt-power-loss recovery, but two 960x540 streams consumed ~74% of one CPU core and exceeded the recorder's 50% safety quota. Keep plain `mp4v` and bound event loss with 60 s event chunks instead. |
| MJPEG/AVI recorder | Rejected | The file is inspectable while open, but CPU and storage were far higher than `mp4v` (about 16.7% of one core for one 640x360 stream in the checked microbench and roughly an order of magnitude more bytes on the test clip). |
| OpenCV H.264/x264 recorder | Rejected | Software H.264/x264 was significantly more CPU-expensive than `mp4v`; the current Jetson image also exposes neither `nvv4l2h264enc` nor `nvv4l2h265enc`, so there is no low-cost hardware encoder path to promote today. |

## Harness map

Prefer extending these instead of creating another one-off script:

- `bench/replay.py` — canonical recorded production-path benchmark. Its pair JSONL is the forensic source of truth: every timed pair has stage wall/process/thread CPU clocks, native thread/core placement, migrations, context switches/faults, RTMPose preprocessing-worker spans, accelerator-call spans, and deferred AdaFace owner-thread spans. CPU/GPU/memory/swap/CUDA/power/thermal/PSI telemetry shares the same monotonic timeline; heavy memory attribution is intentionally slower so instrumentation does not become the workload.
- `bench/profile.py` — named easy/hard workloads, forensic aggregation, and regression gates. `dev.ps1 jetson profile` runs the canonical manifest with production defaults; summaries are derived convenience views over replay evidence.
- `bench/forensic_report.py` — optional self-contained human explorer for a replay JSON + pair JSONL; the raw JSONL remains authoritative.
- `bench/synthetic_compute.py` — deterministic stage-cost and scheduling experiments; `scenario --preset hard-limit` is the rare overload case (30 tracked people, 12 pose jobs, 6 face/AdaFace jobs), not a normal 30-FPS acceptance workload;
- `bench/cache_yolo_detections.py` + `bench/tracker_overlap_replay.py` — association experiments on identical saved detector boxes;
- `bench/human_stack_metrics.py` + `bench/human_stack_report.py` — shared human-stack metrics/report normalization;
- `jetson/hardware/camera_diagnostics.py` — exact production camera boundary;
- `jetson/calibration/live_face_exposure.py` — physical camera/face-quality calibration;
- `jetson/services/soak.py` — live long-run stack qualification.

Candidate-specific probes are temporary evidence. If an experiment is settled, keep the conclusion above and archive the probe if its implementation is still useful context. If the same kind of probe keeps appearing, improve the shared harness instead of adding another sibling script.

## Jetson benchmark facts that are easy to forget

Production target: Orin Nano 8 GB Super, NVIDIA 25 W nvpmodel mode. The controlled-ML profile
keeps GPU 918 MHz and EMC 3199 MHz, uses CPU `performance` governors with a
reversible 1728 MHz maximum-frequency ceiling, and requires no OC3 increase.
The runtime lease falls back to 816 MHz on a first new OC3 while preserving the CPU/EMC lease.
A further OC3, sampled board input power above 25 W, or CPU/GPU temperature at 70 C restores the pre-lease clock state.

The 2026-08-20 CPU A/B isolated the gain cleanly. With the same session4 input,
816 MHz GPU, 3199 MHz EMC, and production path, stock 1344 MHz CPU runs were
~55.30 pairs/s with ~32.85 ms cycle p95; a 1728 MHz CPU ceiling in the same 25 W
nvpmodel reached ~60.16 pairs/s and ~30.18 ms p95. Direct MAXN_SUPER was
effectively identical (~60.36 pairs/s, ~29.98 ms p95), so MAXN_SUPER itself adds
no useful production benefit. YOLO TensorRT inference stayed ~7.1 ms while CPU
preprocess/tracking/pose-decode work improved, confirming the gain is CPU-side.

The 2026-08-20 GPU qualification then isolated 816 -> 918 MHz while holding the
same 25 W nvpmodel, 1728 MHz CPU ceiling, 3199 MHz EMC, code, and session4 input.
Fixed 918 MHz reached ~64.32 pairs/s and ~28.21 ms cycle p95 versus ~60.18
pairs/s and ~30.13 ms at 816 MHz. Sustained session2 improved ~69.16 -> ~73.05
pairs/s and ~20.31 -> ~19.39 ms p95. The measured board-power increase was only
~0.1-0.15 W in those A/Bs. A 10-minute live soak at 918 MHz reached ~11.37 W and
59.5 C maximum with no service/camera failures and OC3 unchanged at 18. Synthetic
20-person / 4-10-pose recognition stress also left OC3 at 18. This evidence
supersedes the older 918 MHz pilot rejection.

The final upper-limit sweep kept the CPU at its best 1728 MHz point and compared
the only GPU steps that matter for maximum throughput: 816, 918, and the
MAXN_SUPER-only 1020 MHz point. MAXN_SUPER + 1020 MHz improved ordinary hard
session4 to ~66.66 pairs/s and ~27.15 ms cycle p95, but failed the rare
`hard-limit` synthetic scene (30 tracks, 12 poses, 6 face/AdaFace jobs): OC3 rose
18 -> 24 during one short run and the safety lease restored the clocks. Fixed
918 MHz completed 100 iterations of the same hard-limit case with OC3 24 -> 24,
~13.4 W peak sampled VDD_IN, and ~60.8 C peak GPU/junction temperature. There is
no advertised GPU step between 918 and 1020 MHz, so 918 is the highest tested
stable GPU point for this workload envelope.

Offline GPU benchmarks must stop `smartcampus-engine.service`, allow CUDA/NvMap ownership to settle, run one model owner, then restore the engine and pass device health. Back-to-back owners have reproduced TensorRT/allocator failures despite each model fitting independently.

For the fixed session4 replay, the current hard gates are production-order cycle p95 <= 33.5 ms, process PSS <= 3500 MiB, available memory >= 1700 MiB, GPU <= 68 C, and board power <= 25 W. Replay uses PSS because raw `VmRSS` double-counts/shared-mapping behavior on this Jetson made it a poor regression metric (the same run was ~4335 MiB VmRSS but ~3312 MiB PSS). Live soak separately gates service stability, memory growth/availability, thermal/power state, and OC3; do not compare replay decoder memory directly with the engine service.

`batch_total_ms` starts after the scheduler returns a batch. It is compute-cycle time, not camera-to-result latency. Do not compare it as if it includes capture/synchronization wait.
