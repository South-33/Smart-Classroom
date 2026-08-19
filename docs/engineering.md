# Engineering

This file is durable SmartCampus engineering memory: non-obvious rules, current architecture decisions, and traps that are expensive to rediscover. Raw benchmark history belongs under `output/`, not here.

## Pipeline invariants

- Keep one inference implementation under `pipeline/src/smartcampus/`. Live, replay, preview, and benchmarks must reuse it; do not create a second YOLO/SCRFD/AdaFace stack.
- The production engine is the sole camera/model owner. Kiosk, operator, recorder, and telemetry are IPC clients.
- Use `dev.ps1` as the laptop front door and `dev.ps1 jetson ...` for device work. Run `dev.ps1 pipeline check` when production/replay equivalence matters.
- `config.json` is portable production config. `.codex/jetson_production_config.json` and `.codex/jetson.env` are ignored device state and must stay untracked.
- Dual-camera evaluation must respect recording timing metadata; equal frame numbers are not a synchronization contract.
- Treat one engine tick as the batching boundary: collect independent work already available on that tick, batch/chunk it immediately, and never wait across ticks just to fill a batch. Stateful per-camera trackers keep separate state unless profiling proves a cross-camera abstraction is worth its complexity.

## Jetson qualification rules

The deployment target is Orin Nano 8 GB in 25 W mode. Controlled ML benchmarks use GPU `816 MHz`, EMC `3199 MHz`, CPU performance governors, and require no OC3 increase. Do not use `918 MHz` without a new qualification campaign.

For offline GPU benchmarks, stop `smartcampus-engine.service`, allow the Jetson CUDA/NvMap reclaim settle, run one model owner, then restore the engine and pass `dev.ps1 jetson health`. Back-to-back owners have reproduced allocator/TensorRT failures even when the models themselves fit.

Human-stack compute gates are fail-closed when evidence is missing:

- pair p95 `<= 33.5 ms`;
- process RSS `<= 4300 MiB`;
- GPU temperature `<= 68 C`;
- board power `<= 25 W`;
- OC3 increase `= 0`.

Do not infer a kernel optimization opportunity from whole-pipeline latency. Camera preparation, postprocess, recognition, scheduling, and system pressure can dominate even when YOLO TensorRT is near its engine floor.

Operator timing must distinguish a detector call from staggered amortized cost. `yolo_call_ms` is full `model.predict()` wall time on detector batches; `yolo_ms` includes zero-valued RTMPose-only batches and is ms per pipeline batch. Keep operator stage headlines on the same per-batch basis as engine compute, and show `yolo_call_ms` only as the `ms/detect` detail; otherwise a scheduled detector call can misleadingly appear larger than the averaged batch total. `batch_total_ms` starts after `scheduler.next_batch()` returns, so it excludes camera/synchronization wait and must not be labeled camera-to-result or end-to-end latency. The preprocess/inference/postprocess breakdowns are per detector call. Both YOLO engine artifacts are dynamic FP16 batch-2 exports. At held 816 MHz and the same `2x3x384x640` tensor, Detect measured ~6.60 ms p50 / 6.74 ms p95 versus Pose ~6.83 / 6.92 ms, so Detect is slightly faster as expected. Most of the production gain came from overlapping detector-frame preparation in the capture workers and staggering Detect/RTMPose, not from a large kernel-speed difference.

## Recognition invariants

- AdaFace identity quality is the downstream success metric. A detected face or geometrically valid crop is not success by itself.
- Keep the WebFace12M RGB-v1 embedding namespace tied to its checkpoint/preprocessing contract. Do not mix embeddings produced by other checkpoints, color order, or alignment contracts.
- Enrollment source media and hashes are durable source data; embeddings/templates are derived data.
- A failed enrollment update must not destroy a prior usable identity.
- Preserve the two-strong-observation track-lock policy unless independently labeled multi-identity evidence justifies changing it.
- SCRFD remains the guided-enrollment five-point aligner, not a live-recognition fallback. It stays resident/warmed because enrollment shares the engine and prior lazy TensorRT workspace allocation could fail late under Jetson memory pressure; do not lazy-load it without a separate enrollment/memory qualification. A live SCRFD fallback must earn its work by changing correct identity/track outcomes, not by finding extra faces.

## Human detection / pose / tracking decision

Production now uses:

`YOLO26n Detect TRT @ 640 -> FastTracker -> RTMPose-T CUDA every processed pair -> pose face alignment -> AdaFace`

The prior YOLO26n-Pose stack is the rollback profile, not the default. Keep the split stack only while it continues to win the hard overlap/identity replays and Jetson qualification gates; it is not a claim that Detect+top-down pose is universally better.

Use these exact top-down rules:

- Run pose on crops from the original decoded `1920x1080` frame, never the detector-resized image.
- Detector max side is `640`. The `608` experiment lost the rear overlap track and is rejected.
- Run YOLO and RTMPose on every processed A+B pair. The old detect/pose alternation was removed after the optimized stack sustained the duplicated-hard replay at ~36.5 pairs/s capacity. Keep the 2-frame pose cache only as a short continuity fallback, not as the normal scheduling path.
- Pose scale gating is site-calibrated and deliberately simple. Outside camera pose is always eligible: the LiDAR scene has only about 1.8 m of hallway depth, so there is little genuinely distant space to optimize away. Inside, use the tracked bbox bottom as the ground-plane depth cue, not bbox width/area or person height. If any current inside track has `bbox.bottom / frame_height >= 0.76`, pose all current inside tracks on that scheduled pose batch. Also fail open when a track is clipped against an image edge. This group rule preserves a partially occluded rear person when a nearby companion is still clearly near.
- The `0.76` inside threshold is deployment geometry, not a portable model constant. On the synchronized far-classroom recording, inside person boxes topped out at about `0.753`; on session2, face-usable near-doorway evidence almost always had bbox bottoms at or below the `0.76` image-height line (numerically `>= 0.76`), with the only useful lower-ratio exception clipped at the left edge. Session4's rear overlap person fell to `0.699-0.746`, but its companion stayed at `0.866-0.881`, so the group rule keeps pose active. Re-derive this threshold if camera mount, crop, resolution, or room geometry changes.
- RTMPose gathers every pose-eligible ROI already present on one engine tick across both streams, then executes fixed CUDA-graph chunks of `B4/B2/B1`; it never waits for another tick. The old ~145 ms batch-2 result came from ordinary dynamic `session.run()` and is a rejected runtime path, not evidence that batching itself is bad.
- Keep one eagerly captured ONNX Runtime CUDA graph and reusable host/device buffers for each `B1/B2/B4` shape. Same-shape graph replay is stable; different batch shapes can select different GPU kernels, so qualify numerical parity on real crops rather than requiring bit identity across B1/B2/B4. Real-crop B4 face-landmark differences versus B1 stayed <= ~0.45 px with confidence deltas <= ~0.005.
- RTMPose crop preparation uses one persistent four-worker pool only when more than one ROI exists; one ROI stays inline. Four workers cut the 8-crop prep p95 from ~40 ms to ~14 ms. Do not add another queue or change global OpenCV threading: forcing OpenCV to one internal thread did not improve the qualified path.
- Do not use RTMPose TensorRT-EP FP16: same-crop parity had a catastrophic landmark-error tail. TensorRT-EP FP32 was correct but offered no useful speed gain.

The production passage detector is currently model-free `HandoffTransitionDetector`, not the disabled learned motion model (`passage.model_path` is null). It consumes FastTracker/YOLO bbox trajectories, camera role, handoff-zone geometry, disappearance/emergence timing, and cross-camera reconciliation. RTMPose keypoints are carried on observations but are not used to decide entry/exit today. Therefore the inside pose-scale gate cannot remove passage-counting input; it only reduces pose/identity/UI work for clearly distant classroom tracks.

The full-frame production config passed normal two-camera bring-up and live soak with no artificial pair pacing: the scheduler dispatches immediately when both healthy cameras have fresh frames and keeps only the latest pending frame per camera. A 180 s no-pacing soak held ~29.87 paired FPS median with ~30.0 processed FPS per camera, zero scheduler replacements/repeated frames, no camera/service restart or reconnect, no ring exhaustion, and normal memory/thermal pressure.

A duplicated hard overlap stream fed to both logical cameras remains the active-person stress. The graph-batched staggered baseline measured cycle p95 ~18.96 ms / p99 ~31.05 ms and ~66.4 pairs/s capacity. Running fresh YOLO + fresh RTMPose on every pair is intentionally more expensive but still sustained ~36.5 pairs/s capacity on that same duplicated-hard workload: cycle p50 ~28.39 ms, p95 ~34.04 ms, p99 ~41.86 ms, mean ~27.39 ms. That is enough headroom for a 30 FPS camera pair without adding an async model scheduler for the common roughly-one-person-per-camera case. AdaFace TensorRT still favors B2 over B3/B4 for throughput efficiency, but the current synchronous recognition path makes a blind B1->B2 policy change concentrate the second crop/quality preparation on an already-busy tick. Keep one new AdaFace attempt per live tick only as the current synchronous-path latency safeguard; do not treat B1 as the identity-optimal end state. The identity objective remains to preserve high-FPS face opportunities and then consume retained good evidence efficiently, with B2 the leading AdaFace compute shape.

Use `pipeline/evaluation/synthetic_compute.py` (front doors: `.\\dev.ps1 pipeline compute ...` locally and `.\\dev.ps1 jetson compute ...` on hardware) as the reusable compute-curve harness before changing scheduling/batch policy. It uses no recorded video or identity data and keeps all selected production model owners resident together: YOLO receives deterministic empty frames through the exact pre-letterboxed production input seam; FastTracker receives injected synthetic boxes; RTMPose receives synthetic boxes over deterministic textured frames; pose-face alignment/quality receives synthetic keypoints; AdaFace receives synthetic aligned crops; identity matching receives synthetic embeddings. Sweep load counts and model overrides to measure p50/p95/p99 stage curves, then use its `plan` command to add measured pieces against a target per-tick budget such as 33.3 ms. These sums are design ingredients, not final qualification: detector postprocessing can depend on content, and shared-GPU/cache/scheduler effects mean one canonical integrated replay/live check is still required for any promoted combination.

The canonical synthetic hardware curve is `output/benchmarks/synthetic-production-curves-v1.json` on the Jetson: qualified performance profile held, 40 timed iterations per point, deployed TensorRT/ORT models, max process RSS ~4.35 GiB. Key p95 wall times are YOLO B1/B2 ~8.34/~12.63 ms; FastTracker 2/4/8/36 people ~2.37/~2.97/~4.01/~10.92 ms; RTMPose 1/2/4/8 people ~8.25/~10.19/~15.15/~28.91 ms; full pose-derived face alignment+quality 1/2/4/8 candidates ~3.12/~6.32/~11.99/~24.66 ms; AdaFace 1/2/3/4 faces ~9.36/~10.78/~16.60/~17.98 ms. A temporary max-B4 YOLO TensorRT build measured B1/B2/B3/B4 p95 ~8.48/~13.05/~17.48/~21.71 ms, so one temporal B4 call would save only ~4.4 ms versus two B2 calls while adding buffering/ordering complexity; it is not justified before simpler full-frame scheduling is exhausted. The face-harvest curve is deliberately the full current alignment+quality path, not a cheap future opportunity scorer, and shows why preserving every good face frame should not mean running that whole path over every person every frame. Identity matching is no longer a scaling concern after snapshot templates were pre-normalized into one matrix: with five templates per identity, p95 is ~0.08 ms at 8 identities, ~0.24 ms at 64, ~0.42 ms at 128, ~0.78 ms at 256, and ~1.50 ms at 512.


### Tracker lock

The locked tracker for the quality finalist is `pipeline/config/fasttrack_live.yaml`:

- `track_high_thresh: 0.30`
- `track_low_thresh: 0.05`
- `new_track_thresh: 0.30`
- `track_buffer: 45`
- `match_thresh: 0.8`
- `fuse_score: false`
- `init_iou_suppress: 0.50`

Why it is preferred:

- On the same cached session4 YOLO26n-Detect boxes it produced 11/13 exact two-person overlap frames, zero excess tracks in the stable window, and beat TrackTrack 0.30 on both overlap count and tracker latency.
- In the longer canonical session2 top-down replay it reduced unique IDs from 7 to 5, reduced accepted target-track fragments from 5 to 3, and raised accepted target frames from 161 to 231 while slightly improving cycle p95.
- The old FastTracker 0.25 setting is superseded. Lowering thresholds below 0.25 previously bought no overlap gain, and low-threshold ByteTrack created a duplicate.
- A controlled forced-dropout harness showed both current FastTracker and ByteTrack preserve identity through roughly 0.5-1.0 s detector loss and both break by 2.0 s. A 90-frame ByteTrack buffer recovered 2 s, but that alone does not justify longer stale-track retention in the two-person doorway; keep `track_buffer: 45` unless labeled overlap evidence shows a net win.

Do not interpret every new ID as tracker failure. In the session2 trace, most old rebirths followed detector gaps; the actionable failure was a new target ID being born while the old target ID was still alive.

### Pose / face-path lock

Keep RTMPose-T `256x192` on CUDA. Production owns eagerly warmed B1/B2/B4 CUDA graphs, fixed host/device buffers, and a bounded four-worker crop-prep pool. The current session2 identity replay remains exactly 264 candidate / 255 accepted Phanith frames, 3 accepted tracks, and first-lock pairs `283/456/506`; mean pose contribution is ~2.81 ms/batch and OC3 stays 18->18. The hard session4 overlap remains exactly 8/13 correct two-person frames, 5 missing, 0 excess. Batching can move heuristic body-direction labels at threshold edges because batch shapes use different GPU kernels; in the real overlap the only observed changes were two borderline `CAMERA LEFT`/`FRONT` frames, while strong side labels and all tracking/face outcomes stayed stable. Current passage counting does not consume pose direction, so do not add smoothing/deadband logic without labeled direction evidence.

RTMPose-S Body7 was screened fairly with the locked tracker. It produced the same downstream accepted tracks as T while running slightly slower and generating more candidate attempts. Do not spend export/deployment time on a Halpe26/Body8 S variant unless new labeled occlusion evidence shows T is still pose-limited.

Use pure RTMPose pose alignment. Hybrid RTMPose->SCRFD changed no accepted target-track outcome on session2 and increased tail latency; keep hybrid as an evaluation control only.

RTMPose owns live face geometry. Require confident left eye + right eye + nose, at least 20 px raw eye separation, the existing relative eye-span floor (`0.025` of person width), and nose-offset/frontality limit (`0.58` eye spans). Do not add shoulder/body-size gates or require ears: they are less direct measures of whether AdaFace receives enough face pixels and penalize valid yaw/partial-body views. The generic `FaceQualityGate` must not re-apply size/landmark/profile geometry to pose-derived crops; it remains responsible for catastrophic image failures such as cut-off, blur, flat darkness, or overexposure. The old YOLO-Pose/SCRFD-era pre-gate was dead under Detect+RTMPose and was removed.

The 20 px floor beat 24/28 px on session2: 20 px retained 255 accepted target frames and first acceptance at pair 283; 24/28 px fell to 231 frames and delayed first acceptance to pair 307 with no useful latency win.

RTMO-S is rejected for this Orin cycle. The qualified CUDA path is about 36 ms p50 for one camera before the rest of the paired production stack; the one bounded TensorRT-EP attempt also failed initialization on the exported graph. Do not turn that into an export/TensorRT rabbit hole.

## What each dataset is allowed to prove

Use `doorway_session4_20260730_180318` for overlap, partial people, detector/tracker behavior, and pose geometry. It is not an identity-calibration target: the SCRFD-only control also produced zero accepted Phanith identity results there.

Use `doorway_session2_20260730_174838` for AdaFace usefulness and alignment/identity comparisons.

Observation-only metrics are not recall. Call a metric recall, ID-switch rate, or false-positive rate only when the required ground truth exists.

The original-frame person-height buckets for human-stack review are `>400`, `250-400`, `150-250`, `100-150`, `75-100`, `50-75`, `30-50`, and `<30 px`. Preserve explicit review categories for partial/truncated people, blur/darkness, two-person overlap, crossing, and 3+ person clusters.

## Current detector evidence

Do not assume YOLO Detect is universally better than YOLO Pose. On one close/partial session4 window they produced the same person-instance count.

The reason YOLO26n Detect remains the top-down detector is narrower and more relevant:

- disagreement mining found substantially more Detect-only small-person hypotheses below 400 px;
- in low light, YOLO26n-Pose produced many more unmatched extra hypotheses and more duplicate-box frames;
- separating `person exists` from `pose is usable` lets tracking keep a person even when landmarks are weak.

These are review/observation findings, not ground-truth recall or false-positive claims.

## Benchmark order

Use Pareto screening rather than completing a model zoo table:

1. deployment feasibility;
2. native/ONNX correctness;
3. cheap latency screen;
4. accelerated-runtime parity;
5. dual-camera compute screen;
6. hard-footage quality screen;
7. canonical replay;
8. live soak / production integration;
9. INT8 only for finalists.

Compare fairly optimized paths. Do not reject a TensorRT production model against an unoptimized PyTorch challenger, and do not spend minutes exporting a model that is already outside the device budget.

Preserve benchmark evidence under `output/human_stack/`; read existing artifacts before rerunning. The fixed-detection tracker harness intentionally does not load YOLO, so association experiments use byte-for-byte identical detections.

## Rejected paths worth remembering

- YOLO26n-Pose @ 800: meaningful latency increase for negligible quality change.
- YOLO26s-Pose batch-2 TensorRT: tactic search / memory pressure on the 8 GB Orin; do not keep retrying without strong quality evidence.
- RTMPose TensorRT-EP FP16: output parity failure.
- RTMPose ordinary dynamic `session.run()` batching: severe latency spikes; do not confuse this with the qualified fixed B1/B2/B4 CUDA-graph batching path.
- RTMPose-S Body7: no downstream ID gain over T with the locked tracker.
- RTMO-S: one-camera compute already outside budget; TensorRT-EP graph initialization failed.
- linear pose->SCRFD landmark calibration: improved a landmark proxy but degraded independent-session embedding agreement.
- resident hybrid SCRFD fallback: no identity-outcome gain on the current session2 control.
- `608` detector side: overlap quality regression versus `640`.
- `918 MHz` GPU: outside the validated device profile.

Reconsider a rejected path only when the reason for rejection has materially changed.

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

A benchmark passing unit tests is not a throughput or recognition qualification. Requalify when changing detector/tracker/pose models or thresholds, face alignment, scheduling/cadence, provider/precision, camera/exposure behavior, or Jetson power/clock policy.

Device operations and recovery belong in `jetson/jetson.md`; physical camera/exposure knowledge belongs in `docs/cameras.md`. Keep this file about engineering decisions, not operational history.
