# Engineering

This is durable SmartCampus engineering memory: current production architecture, non-obvious invariants, qualified performance evidence, and experiments that should not be rediscovered casually. Keep raw benchmark reports under `output/`; keep only decision-changing numbers here.

## Pipeline invariants

- Keep one inference implementation under `pipeline/src/smartcampus/`. Live, replay, preview, and benchmarks must reuse production-owned model wrappers rather than grow a second YOLO/pose/AdaFace stack.
- The production engine is the sole camera/model owner. Kiosk, operator, recorder, and telemetry are IPC clients.
- Identity quality is the priority. The observation lane should keep seeing fresh camera pairs and preserve useful face evidence before spending time recognizing it.
- Do not optimize for 100% CPU/GPU utilization. Optimize for useful overlap, bounded queues, fresh frames, and enough slack for camera jitter, crowd bursts, OS work, and thermals.
- One engine tick is the immediate batching boundary. Batch/chunk work already available on that tick; do not wait across ticks merely to fill a larger model batch.
- The scheduler is latest-only and bounded per camera. There is no FIFO backlog and no artificial pair pacing. If compute truly falls behind camera arrival, a pending frame can be replaced; “no skipping” means no intentional cadence skip in the model schedule.
- `config.json` is portable production config. `.codex/jetson_production_config.json` and `.codex/jetson.env` are device-local ignored state.
- Dual-camera evaluation must respect capture timing metadata; equal frame numbers are not a synchronization contract.

## Production flow

The current production path is:

`camera A+B -> prepared 640 detector frames -> YOLO26n Detect TRT B2 -> FastTracker on all detections -> post-tracker doorway pose gate -> RTMPose-T CUDA -> cheap pose-face harvest -> passage/preview/status`

Identity is deliberately decoupled from that observation path:

`saved best face opportunity -> align/quality -> AdaFace TRT B2 when no fresh A+B pair is already ready -> CPU identity match/lock -> exact-track passage identity handoff`

The runtime contract is `tracker.observe.recognize/v2`. Production pose recognition normally queues a cheap face opportunity during the model batch; AdaFace is a live deferred edge rather than a mandatory synchronous stage of every observation tick.

### Camera/capture ownership

Each camera has its own capture process and continuously waits for the next hardware frame. A ~32 ms `read_ms` at 30 FPS is mostly waiting for the next frame, not 32 ms of CPU decoding. Do not try to “max out” those processes.

Detector preparation is useful parallel CPU work: each 1920x1080 frame is prepared to the detector canvas in the camera-side worker while inference handles the previous pair. Live detector-prep is roughly 4.9-5.0 ms median per camera, but the two camera workers run independently. Shared camera-ring publication is roughly 0.8 ms per camera.

Inside camera MJPEG stays on the current GStreamer software `jpegdec` path. A physical 1920x1080@30 A/B measured current `jpegdec` at ~30.07 unique FPS with zero failures; `nvjpegdec` did not open reliably with this camera/pipeline, and plain OpenCV V4L2 MJPEG delivered only ~28.02 FPS. The outside Arducam is YUYV and has no JPEG decode to offload. Do not replace the current path without a new physical-camera A/B.

## Jetson qualification rules

The deployment target is Orin Nano 8 GB in NVIDIA 25 W mode. Controlled ML benchmarks use GPU `816 MHz`, EMC `3199 MHz`, CPU performance governors, and require no OC3 increase. Do not use `918 MHz` without a new qualification campaign.

For offline GPU benchmarks, stop `smartcampus-engine.service`, allow CUDA/NvMap reclaim to settle, run one model owner, then restore the engine and pass device health. Back-to-back model owners have reproduced allocator/TensorRT failures even when the models individually fit.

Human-stack qualification gates remain:

- pair p95 `<= 33.5 ms` for a workload being claimed as 30-FPS-capable;
- production process RSS `<= 4300 MiB`;
- GPU temperature `<= 68 C`;
- board power `<= 25 W`;
- OC3 increase `= 0`.

`batch_total_ms` starts after `scheduler.next_batch()` returns. It excludes camera/synchronization wait and is not camera-to-result latency. `yolo_call_ms`/`yolo_ms` are detector-call wall time; preprocess/inference/postprocess are detector-call components. Production runs fresh YOLO every processed A+B pair, so old “staggered/amortized detector” explanations are obsolete.

A stable live empty/quiet baseline after the current UI/recorder cleanup held ~30.0 pairs/s (`~29.8` over 30 s), with batch p50/p95 around ~17.3/~23.7 ms and YOLO p50/p95 around ~15.1/~20.4 ms, zero scheduler replacements, zero repeated frames, zero camera-ring exhaustion, and temperatures around 58 C. Exposure control was only ~0.1-0.2 ms median and ~1.4 ms p95 per camera in that run, so it does not justify another worker today.

## Detection, tracking, and pose lock

Production uses:

`YOLO26n Detect TRT @ max-side 640 -> FastTracker -> RTMPose-T CUDA`

The prior YOLO26n-Pose stack is a rollback/evaluation profile, not the default.

### Detector

- Run YOLO on every processed A+B pair. The old detect/pose alternation is removed.
- Detector max side is `640`. The `608` experiment lost the rear overlap track and is rejected.
- A temporary YOLO TensorRT max-B4 build measured B1/B2/B3/B4 p95 ~8.48/~13.05/~17.48/~21.71 ms. Temporal B4 would save only ~4.4 ms versus two B2 calls while adding one-frame buffering, ordering, and a different production engine shape; it is not promoted.

### FastTracker

The locked tracker is `pipeline/config/fasttrack_live.yaml`:

- `track_high_thresh: 0.30`
- `track_low_thresh: 0.05`
- `new_track_thresh: 0.30`
- `track_buffer: 45`
- `match_thresh: 0.8`
- `fuse_score: false`
- `init_iou_suppress: 0.50`

On cached session4 YOLO26n-Detect boxes, the locked no-fuse FastTracker produced 11/13 exact two-person overlap frames without the low-threshold ByteTrack duplicate. TrackTrack was slower/worse on the same saved detections. Controlled dropout showed current FastTracker and ByteTrack both preserve ID through roughly 0.5-1.0 s detector loss and both break by ~2 s; a 90-frame ByteTrack buffer recovered 2 s but is not justified for this doorway.

Do not interpret every new ID as tracker failure. The actionable failure is a duplicate/rebirth while the prior target track should still be alive.

### Doorway pose gate: after tracking, never before

YOLO and FastTracker see everyone. Only RTMPose is doorway-local on the inside camera.

Outside camera: pose every current tracked person.

Inside camera: direct pose eligibility is intentionally simple and site-calibrated:

- `bbox.bottom / frame_height >= 0.76`, or
- image-edge clipped track.

Then include any **direct** neighboring track whose box vertically overlaps and is horizontally touching/near the direct track after a small `0.15 * smaller_bbox_width` neighbor expansion. This protects the partially occluded rear person whose box shrinks or separates by a few pixels during overlap. Do not use transitive overlap closure; a chain of classroom boxes must not drag the whole room into pose.

The `0.76` value is deployment geometry, not a portable model constant. Far-classroom evidence topped out at about `0.753`; session4's rear overlap person dropped to roughly `0.68-0.75` while the front companion stayed around `0.86-0.88`. Re-derive the gate if camera mount, crop, resolution, or room geometry changes.

**Do not move this gate before FastTracker.** It looked attractive because synthetic `4 tracked + 4 posed` core work can fit ~32 pairs/s, but real saved-detection overlap disproved it. The first strict pre-tracker gate dropped the locked tracker from 11/13 to 5/13 exact overlap frames. Retesting with the later neighbor expansion recovered only 6/13. Tracking everyone and gating pose afterward is the production lock.

With the current post-tracker neighbor expansion, integrated session4 replay posed both people on all 10/10 frames where FastTracker had both tracks active in the overlap window; replay cycle p95 was ~25.34 ms.

### RTMPose runtime

Run pose crops from the original decoded 1920x1080 frame, never the detector-resized image. Production runs fresh RTMPose for every pose-eligible track on every processed pair; the short pose cache is only continuity fallback.

RTMPose-T `256x192` uses eagerly captured ONNX Runtime CUDA graphs at `B1/B2/B4/B8`, reusable buffers, and greedy chunking without dropping work: `6 -> 4+2`, `10 -> 8+2`, `16 -> 8+8`. It never waits for another camera tick to fill a batch.

B8 is qualified. It saves roughly 2.5 ms p95 versus old B4+B4 for eight crops (~25.9 vs ~28.4 ms). On repeated real session4 doorway crops, B8 versus B1 produced 0.0 px coordinate difference for nose/eyes, max face-confidence delta ~0.00035, and worst body-joint coordinate difference ~1.05 px. B1/B2/B4/B8 runner startup was ~1.65 s in that check.

Do not eagerly capture every exact batch size. The experimental exact-shape sweep worked numerically but startup reached ~49 s; B1-B10 graph state used roughly ~1.31 GiB standalone and B1-B16 roughly ~1.60 GiB. The four power-of-two graphs are the simpler production balance.

RTMPose crop preparation uses one persistent four-worker pool only when there is more than one ROI; one ROI stays inline. Four workers cut the old 8-crop prep tail substantially. Do not force global OpenCV single-threading; it did not improve the qualified path.

Do not use RTMPose TensorRT-EP FP16: same-crop parity had catastrophic landmark-error tails. TensorRT-EP FP32 was correct but did not provide a useful speed win. Ordinary dynamic ORT `session.run()` batching also produced severe latency spikes; do not confuse it with fixed graph replay.

### Known crowd ceiling

The common hard duplicated-overlap replay with fresh YOLO + fresh pose every pair measured mean cycle ~27.39 ms, p50 ~28.39, p95 ~34.04, and ~36.5 pairs/s mean compute capacity for the roughly-one-person-per-camera case.

A synthetic crowded case with **20 tracked people but only 4 posed people** is the current known CPU/GPU balance edge: serial core capacity was roughly ~27.8 pairs/s. A benchmark-only one-frame overlap of current tracking with the next YOLO call reached roughly ~33.5 pairs/s, but that staging is **not production** because it adds another in-flight pair/state boundary. Do not claim guaranteed 30 FPS for an extreme 20-tracked-person scene from the common-case soak. If real deployment telemetry shows sustained crowd load below target, the next candidate is bounded stage overlap—not pre-tracker filtering—and it must preserve latest-frame semantics and tracker quality.

A quick two-camera FastTracker thread-parallel experiment under device contention improved some tail samples but made median no better and produced noisy absolute timings; no permanent tracker thread pool was promoted.

## Recognition lock: observe first, recognize second

AdaFace identity quality is the downstream success metric. A detected face or geometrically valid crop is not success by itself.

Production pose recognition works like this:

1. RTMPose cheaply validates eyes/nose geometry.
2. Copy only the small predicted face ROI and solved transform/landmarks from the current frame.
3. Keep at most one **best** pending opportunity per track. The per-stream pending cache is bounded to eight faces; when full, a better opportunity can replace the worst one.
4. A pending face survives track disappearance. If the track is immediately reborn and reuses the same identity evidence, its pending slot follows that state rather than duplicating work.
5. When no fresh A+B pair is already ready, materialize at most one AdaFace batch of two pending faces: align to 112x112, run image-quality gates, embed B2, match on CPU, and immediately attach a locked identity to the exact passage endpoint.

The best-face hint is deliberately cheap (`pose confidence * eye span`). Full blur/exposure/entropy quality is deferred until the opportunity is selected for recognition. Do not retain full 1080p frames just for recognition.

AdaFace TensorRT strongly favors B2 as the normal consumer shape. Current measurements were approximately B1 `9.46 ms`, B2 `10.70 ms`, B3 `16.51 ms`, B4 `17.92 ms` p95: the second face in B2 costs only ~1.2 ms extra. B1 is a natural fallback when only one useful pending face exists; B3/B4 are not the default.

The old exponential face-check backoff, max checks per track, and one-face-per-batch production budget were removed. They existed to suppress an older expensive synchronous face path. Cheap pose harvest can inspect every eligible frame; the fixed `face_check_interval=3` still spaces actual AdaFace attempts on an unlocked identity, while the pending slot can continuously improve between attempts.

Preserve the two-strong-observation track-lock policy unless labeled multi-identity evidence justifies changing it. Once locked, stop spending recognition work on that identity.

Identity matching is no longer a scaling concern after templates were pre-normalized into one matrix. With five templates per identity, p95 is roughly ~0.08 ms at 8 identities, ~0.24 ms at 64, ~0.42 ms at 128, ~0.78 ms at 256, and ~1.50 ms at 512. Do not create an async matching service for sub-ms work.

SCRFD remains the guided-enrollment five-point aligner, not a production live-recognition fallback. Enrollment keeps it resident/warmed because late lazy TensorRT workspace allocation has failed under Jetson memory pressure. Hybrid pose->SCRFD changed no accepted target-track outcome on session2 and increased tail latency; keep it as an evaluation control only.

RTMPose owns live face geometry. Require confident left eye + right eye + nose, at least 20 px raw eye separation, relative eye-span floor `0.025` of person width, and nose-offset/frontality limit `0.58` eye spans. Do not add shoulder/body-size gates or require ears. The generic `FaceQualityGate` must not re-apply pose geometry; it handles image failures such as crop cut-off, blur, flat darkness, and overexposure.

The 20 px eye-span floor beat 24/28 px on session2: 20 px retained 255 accepted target frames and first acceptance at pair 283; 24/28 px fell to 231 accepted frames and delayed first acceptance to pair 307 without a useful compute win.

Keep the WebFace12M RGB-v1 embedding namespace tied to its checkpoint/preprocessing contract. Enrollment source media/hashes are durable; embeddings/templates are derived. A failed enrollment update must not destroy a prior usable identity.

## Passage lock

Production passage detection is model-free `HandoffTransitionDetector`; `passage.model_path` is null. It consumes FastTracker/YOLO box trajectories, camera role, handoff-zone geometry, disappearance/emergence timing, and cross-camera reconciliation. RTMPose keypoints are carried on observations but are not required to decide entry/exit today.

That is why the inside pose gate may reduce pose/identity/UI work but must not remove FastTracker input. Deferred AdaFace can lock identity after the observation frame; the engine immediately calls passage identity resolution with the saved exact `(slot_id, track_id, timestamp)` so a person who just disappeared can still name the correct passage.

## Preview and display lock

Preview reuses the detector-prepared frame instead of resizing 1080p again. For a 16:9 camera the 640x384 detector canvas is cropped to its useful 640x360 content, then the preview worker draws boxes/labels/pose overlay **once** and publishes that finished frame to shared memory. Typical preview publication is ~0.17 ms p50 / ~0.28 ms p95, so removing the pose skeleton is not currently a meaningful compute optimization; it remains useful diagnostics.

Kiosk, operator, and recorder read those same annotated shared frames. They do not rerun YOLO, resize the 1080p source, or redraw vision annotations independently.

The physical kiosk is 600x1024 portrait with two complete 16:9 camera panes plus attendance. It redraws at 24 FPS. The operator uses the same lightweight `KioskView` implementation for its LCD mirror; active operator camera redraw is also ~24 FPS, while the detached operator drops to 5-second preview/status polling when no VNC viewer is connected. Final Qt pixmap scaling remains client-local because sharing a continuously rebuilt 600x1024 composed screen would reintroduce the expensive work we removed.

The old NumPy/OpenCV full 600x1024 composition cost roughly ~7.5 ms per redraw and pushed the old kiosk into the ~22-25% CPU range at only 15 FPS. It was replaced with per-pane Qt labels, cached attendance rendering, and the dead `portrait_canvas` path was removed. Do not rebuild a giant shared kiosk framebuffer unless profiling proves the tiny client-side Qt scale is the actual bottleneck.

## Automatic recorder lock

`smartcampus-recorder.service` is a low-priority IPC client. It records the existing annotated 640x360 preview and exact track/pose metadata; it never opens cameras or loads inference models. systemd constrains it with nice/idle CPU/I/O scheduling, low CPU/I/O weights, a 50% CPU quota, and bounded memory.

Defaults:

- idle/background: 2 FPS;
- event: 20 FPS;
- degraded event: 5 FPS;
- event post-roll: 10 s;
- background chunk: 5 min;
- event chunk: 5 min;
- only the immediately preceding background chunk is promoted as event context;
- retention check: 30 min; new completed manifests cache payload byte size;
- event trigger is a doorway-relevant posed track or passage pending/confirmed/expired—not every far FastTracker track in the classroom.

A live writer sweep while inference remained at 30 pairs/s wrote every requested pair at 10/15/20/24 FPS. A second sweep measured approximately 13%/24%/28% of one CPU core at 10/20/24 FPS and ~5.1/~9.8/~11.3 MiB/min for both streams. 20 FPS is the production balance.

Do not create a second “clean recording” preview merely to remove pose skeletons. That would add another shared buffer/copy/render path. Human-review video stays annotated; exact machine-readable track/pose evidence is already in `samples.jsonl`.

## Synthetic compute evidence

Use `pipeline/evaluation/synthetic_compute.py` before changing batching/scheduling policy. It keeps selected production model owners resident and measures isolated curves plus controlled scenario composition. Synthetic sums are design ingredients, not final quality/throughput qualification.

Useful current p95 curves on the Orin include:

- YOLO B1/B2 ~8.3/~12.6 ms isolated; current live content-dependent B2 call is commonly ~15-20 ms including Ultralytics preprocess/postprocess;
- FastTracker 2/4/8/20/36 people roughly ~2.4/~3.0/~4.0/~7.1/~10.9 ms;
- RTMPose 1/2/4 ~8.3/~10.2/~15.2 ms; B8 graph ~25.9 ms;
- full pose-face alignment+quality 1/2/4/8 ~3.1/~6.3/~12.0/~24.7 ms;
- AdaFace B1/B2/B3/B4 ~9.5/~10.7/~16.5/~17.9 ms.

A crowded overlap benchmark showed why cheap harvest matters: full face preparation for four faces pulled the 20-track/4-pose benchmark down to roughly ~28.8 pairs/s, while cheap geometry + small ROI copy kept the benchmark around ~32.3 pairs/s under the benchmark overlap schedule. Preserve face opportunities cheaply; materialize only what AdaFace is about to consume.

## What each dataset is allowed to prove

Use `doorway_session4_20260730_180318` for overlap, partial people, detector/tracker behavior, and pose geometry. It is not an identity-calibration target: the SCRFD-only control also produced zero accepted Phanith identity there.

Use `doorway_session2_20260730_174838` for AdaFace usefulness and alignment/identity comparisons.

Observation-only metrics are not recall. Call a metric recall, ID-switch rate, or false-positive rate only when the required ground truth exists.

Preserve review categories for partial/truncated people, blur/darkness, two-person overlap, crossing, and 3+ person clusters. Original-frame person-height buckets are `>400`, `250-400`, `150-250`, `100-150`, `75-100`, `50-75`, `30-50`, and `<30 px`.

## Rejected / not-promoted paths worth remembering

These are intentionally listed so a future agent does not repeat an expensive loop without new evidence.

| Path | Status | Why |
|---|---|---|
| Pre-FastTracker doorway filter | Rejected | Tempting compute win, but real saved overlap fell from locked 11/13 to 5/13; later expanded-neighbor retry only reached 6/13. |
| Transitive doorway overlap closure | Rejected | Can pull chains of far classroom boxes into pose. Direct neighbor only. |
| One-frame tracker/next-YOLO overlap | Not promoted | Synthetic 20-track/4-pose core improved to ~33.5 pairs/s, but it adds another in-flight stage/pair boundary. Revisit only if real sustained crowd telemetry needs it. |
| Parallel A/B tracker thread pool | Not promoted | Quick device test had noisy tails and no median win; not enough evidence for permanent threads. |
| YOLO temporal B4 | Not promoted | ~4.4 ms saved over two B2 calls but adds buffering/order/new-engine complexity. |
| Hardware `nvjpegdec` for inside camera | Rejected on current camera | Pipeline failed to open reliably; current `jpegdec` delivered ~30.07 unique FPS. |
| Plain OpenCV MJPEG capture | Rejected | ~28.02 FPS versus ~30.07 with current GStreamer path. |
| Exact RTMPose CUDA graphs B1-B10/B16 | Rejected | Works, but ~49 s startup and large graph-state memory. B1/B2/B4/B8 is simpler. |
| RTMPose ordinary dynamic `session.run()` batching | Rejected | Severe latency spikes; fixed CUDA graphs are the qualified path. |
| RTMPose TensorRT-EP FP16 | Rejected | Landmark parity failure tail. |
| RTMPose-S Body7 | Rejected | No downstream identity gain over T and slightly slower/more attempts. |
| RTMO-S | Rejected | One-camera compute already outside budget; TRT-EP graph initialization also failed. |
| Linear pose->SCRFD landmark calibration | Rejected | Improved a landmark proxy but degraded independent-session embedding agreement. |
| Resident live hybrid SCRFD fallback | Rejected | No accepted identity-track gain on session2; worse tail latency. |
| `608` detector side | Rejected | Rear-overlap quality regression versus 640. |
| `918 MHz` GPU | Rejected for production | Outside the validated device profile. |
| Exponential face retry/backoff / max face checks | Removed | Compensated for the old expensive synchronous face path; cheap harvest + bounded pending evidence makes it unnecessary. |
| One-face-per-live-tick production budget | Removed | AdaFace B2 is the compute sweet spot; observation priority now controls when recognition runs. |
| Giant 600x1024 OpenCV kiosk composition | Removed | ~7.5 ms/draw and duplicated layout work. Lightweight shared `KioskView` replaced it. |
| Separate clean recorder preview | Not promoted | Extra copy/render pipeline only to hide diagnostics; machine-readable evidence already exists separately. |
| OpenCV H.264/x264 recorder experiments | Rejected | Much more CPU-expensive than current `mp4v` and harmed engine throughput in prior device tests. |

Reconsider a rejected path only when the reason for rejection has materially changed and the new evidence targets that reason.

## Benchmark order

Use Pareto screening rather than completing a model-zoo table:

1. deployment feasibility;
2. native/ONNX correctness;
3. cheap latency screen;
4. accelerated-runtime parity;
5. dual-camera compute screen;
6. hard-footage quality screen;
7. canonical replay;
8. live soak / production integration;
9. INT8 only for finalists.

Compare fairly optimized paths. Do not reject a TensorRT production model against an unoptimized PyTorch challenger, and do not spend minutes exporting a model already outside the device budget.

Preserve benchmark evidence under `output/human_stack/` and `output/benchmarks/`; read existing artifacts before rerunning. Fixed-detection tracker replays intentionally avoid YOLO so association experiments use byte-for-byte identical detections.

## Validation and deployment

Common checks:

```powershell
.\dev.ps1 pipeline check
.\dev.ps1 test
pnpm --dir web exec tsc --noEmit
pnpm --dir web test
pnpm --dir web build
```

For Jetson-impacting changes:

```powershell
.\dev.ps1 jetson deploy
.\dev.ps1 jetson health
```

A benchmark passing unit tests is not throughput or recognition qualification. Requalify when changing detector/tracker/pose models or thresholds, pose/face geometry, recognition scheduling, batching/provider/precision, camera/exposure behavior, recorder load, or Jetson power/clock policy.

Device operations/recovery belong in `jetson/jetson.md`; physical camera/exposure knowledge belongs in `docs/cameras.md`. Keep this file about engineering decisions and expensive-to-rediscover evidence, not chronological logs.
