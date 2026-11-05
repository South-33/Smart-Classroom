# Pipeline

This document owns the live pipeline and its engineering decisions. [Passage](passage/passage.md) owns model development and review. [Jetson](../jetson/jetson.md) owns deployment, services and device measurements. [Dashboard](../ui/dashboard/dashboard.md) owns its UI, API and transport behavior.

Stages live directly under `pipeline/`. `runtime/` owns the shared engine,
scheduler, IPC and configuration. Each stage owns its `test/`, temporary code
trials in `experiment/<question>/`, durable `data/` and ignored generated
`output/`. Test discovery follows the files; a stage change needs no folder registry.

## Selected settings

`runtime/config.json` selects the models, camera settings, recognition rules and recording policy. Read it through `runtime/config.py`. Paths are relative to the config folder. Model builders, startup and benchmarks use the same selection. A compatible model change does not need a second list of approved names.

Policy dataclasses own defaults, types and validation; the shared loader reads
their fields directly. Add a setting once there and put a value in JSON only
when the deployment needs to select it. AdaFace, shared-frame pose and MiniFAS's
80×80 input are implementation facts, not selectable backends. Startup loads and
validates once; the scheduler dispatches fresh frames without a second rate cap.

Stage builders own TensorRT artifacts and their build manifests. `jetson/deploy/prepare_models.py` calls those builders. A stale manifest causes a rebuild. Source weights are inputs; device engines are build products.

## Production flow

```text
Inside and outside cameras
  -> capture and decode
  -> one prepared camera tensor
  -> person detection
  -> tracking on CPU + same-frame pose on GPU
  -> acquire or recheck face identity: eligibility -> PAD -> AdaFace
     -> retain eligible anonymous evidence for known and unknown people
  -> Passage, presence and attendance
  -> preview, recording and status
```

One engine owns cameras, models and live state. The recorder, dashboard, terminal and telemetry read its published frames or status. They do not open cameras or load another live model.

Target 30 FPS on each camera. Use the newest complete pair and bounded queues. Do not wait to fill a batch. Fresh ancillary work yields to camera inference; work that has made no progress for 0.5 seconds gets one bounded turn so recognition and enrollment cannot starve. Keep BLAS/OMP at one thread unless Jetson evidence supports a change.

This document owns current behavior, rationale, measured cost, useful alternatives and open pipeline questions. Device measurements and harness limits belong in [Jetson](../jetson/jetson.md); Passage model work belongs in its own document.

## Cameras and exposure

- **Current:** two physical cameras capture outside the inference thread. Camera A decodes MJPEG directly to BGR. Qualified Camera B stays in native 1920x1080 YUYV and derives exact detector, exposure and recognition/PAD views without an always-on full-frame BGR conversion; recording materializes full color only for requested frames. The raw opener falls back to the previous BGR path if negotiation fails. Inside darkness checks run before resize and inference. Exposure uses each camera's own metering, shutter/gain bounds and settling rules. Camera A exposure uses the current recognition-owned face bbox when available; it does not solve another face or reuse stale face geometry. See [Cameras](cameras/cameras.md) and the [native-YUYV receipt](../jetson/receipts/outside-native-yuyv-20261012.json).
- **Why:** fresh frames matter more than a growing backlog. Very dark inside pixels do not give usable person evidence. Unavailable vision means unknown presence, not an empty room.
- **Measured cost:** quiet live health checks have shown about 30.5 captured FPS per camera. This does not establish processed FPS under full load. The [pose-face reuse check](../jetson/receipts/benchmark-pose-reuse-20261007.json) reduced profiled pose-face geometry from 12 to 10 calls per tracking batch and inference-thread CPU from about 39.8 to 38.3 ms per tracking batch. Its short unprofiled run moved normal processed rate only from about 18.1 to 18.4 FPS per camera and is not an accepted capacity comparison because coverage was incomplete and source changed. Use the device benchmark for capture rate, decode load, frame age and exposure cost.
- **Other attempts:** camera-specific tests and measurements stay in the camera document. Do not copy them here.

## Input preparation and frame ownership

- **Current:** capture holds one native frame and one detector letterbox. The installed 1080p images become a 384x640 canvas. Detector upload uses reusable pinned CPU staging and graph-owned raw GPU storage. Its existing CUDA graph performs the same BGR/layout conversion and normalization before TensorRT. Pose borrows the completed normalized tensor; it does not upload, recolor, normalize or resize it again. Unsupported shapes/dtypes retain the existing conversion path.
- **Why:** one preparation path removes repeated work and keeps detector and pose geometry consistent.
- **Measured cost:** measure CPU preparation, GPU conversion and model execution separately where possible. Detector graph timing now includes captured conversion; compare complete preparation/inference costs when work moves between intervals. [Exact conversion capture](../jetson/receipts/detector-conversion-accepted-20261018.json) saved about 0.21-0.25 ms caller CPU per tested call with exact normalized inputs and raw outputs. The fresh A/B/A controls exposed substantial drift; no large or sustained FPS gain is established.
- **Latest loaded check:** reusable pinned B2 staging keeps detector input exact and reduced isolated completed input conversion from 2.12 to 1.45 ms. The qualified 1920x1080 BGR -> 640x384 letterbox now also uses the exact 3:1 geometry directly: `INTER_LINEAR` lands on integer source centers `(3*x+1, 3*y+1)`, so one OpenCV nearest `warpAffine` into the existing content ROI produces byte-identical pixels without generic bilinear work. In the first matched full Jetson run, mean `input_prepare` wall time fell from 4.45 to 2.00 ms in busy and 4.68 to 1.84 ms in overload; caller CPU fell from 3.74 to about 1.41-1.45 ms. An independent full repeat kept preparation at 1.85/1.83 ms in busy/overload, completed all 176 enrollment images, wrote 1,381 recording pairs with zero drops and eight sealed sessions, and reached 29.14/23.44 FPS per camera with 29.89 FPS recovery. This is retained primarily as exact CPU work removal, not as a large FPS claim. See [detector preparation evidence](../jetson/receipts/detector-warp-accepted-20261013.json).
- **Camera B direct YUYV conversion:** the outside-camera path now converts only the 230,400 pixels that survive its exact 3:1 detector mapping, using OpenCV's integer BT.601 YUV422 coefficients/rounding in a hash-addressed native helper. It no longer converts 360x1920 pixels and then discards two thirds of the columns. The Jetson microcheck was byte-exact and reduced this operation from 4.39 to 0.95 ms median. In the deterministic matched full run, Camera B preparation fell from 6.07 to 1.64 ms in busy and 5.66 to 1.63 ms in overload. Busy throughput was flat; overload moved 23.13 -> 23.27 FPS (+0.62%), while Camera B overload frame age improved from about 32.0/59.4 ms mean/p95 to 25.0/54.8 ms and combined visible overload losses fell 399 -> 386. Both runs completed the exact 21-request / 176-image enrollment workload, recorded with zero drops and sealed all sessions. No recorder or recognition-throughput benefit is claimed. See [Camera B detector conversion evidence](../jetson/receipts/outside-native-yuyv-detector-direct-accepted-20261014.json).
- **Rates:** keep physical camera delivery, unique source images, prepared frames and processed frames separate. The capture worker's `capture.current_2s` counts frames after input preparation; physical delivery comes from `capture_freshness.current_delivered_fps`.
- **Frame ownership:** each camera reader permits two outstanding leased views in a five-slot ring. A newer frame can prepare while the prior frame remains downstream. When both leases remain held, preparation waits for release even while the camera process keeps delivering. Model/preview/recording work can therefore lower *prepared* FPS without lowering *physical* FPS. Investigate lease duration before assigning a prepared-rate loss to the sensor, GPU or tracker alone.
- **Other attempts:** the smaller 608-size trial regressed overlap behavior. Its isolated speed gain did not justify changing production geometry. An earlier fixed-1080p native preparation layer was exact but did not earn a repeatable appliance gain; the retained specialization is narrower and stays inside OpenCV's existing preparation owner. Retained dense face geometry is described under Face crops.

Source-box projection reuses exact letterbox geometry for recurring camera sizes.
[Jetson CPU comparison](../jetson/receipts/pipeline-branch-review-20261008.json)
measured 5.54 to 4.11 microseconds per box with identical coordinates.

Preview uses the already-resized detector content. Recording keeps the native-frame lease until its worker produces the requested recording image. Workers reuse resize storage; small TensorRT outputs reuse CPU buffers. Release frame leases on success and failure. Ring exhaustion is a fault.

When recording resize produces an independent image, its native camera lease
can be released before IPC serialization. If the recording image still aliases
camera memory, hold that lease through publication. Tests verify exact pixels,
lease release ordering, and cleanup after a failed writer. The full physical
benchmark must establish whether this saves processing time under load.

## Detection

- **Current:** YOLO26n detection uses FP16 TensorRT and one or two camera images per call. Person rows pass the selected confidence and overlap filter before tracking. Native rows are `[x1,y1,x2,y2,confidence,class_id]`.
- **Why:** retain the selected detector while measuring the complete workload. A compact output avoids decoding the larger raw prediction head.
- **Measured cost:** after the Ultralytics 8.4.173 export fix, an earlier quiet Jetson check measured about 7 ms median total: about 1 ms preparation, 5.2 ms inference and 0.7 ms postprocess. This is historical quiet-load evidence, not the new full-load baseline.
- **Cross-batch overlap:** after the current model batch finishes, the engine may launch the existing detector CUDA graph for one already-dispatchable next camera pair while current-batch CPU publication/exposure work completes. The scheduler still chooses the newest pair at real dispatch; prefetched results are reused only when both slot/frame keys match exactly, otherwise the one pending result is finished, counted as waste and discarded. No second detector, extra frame queue, threshold, model input, or scheduler selection rule is introduced. The exact final loaded repeat reached about 27.43 FPS/camera in overload versus 25.89 for the matched control, with capture misses falling 92 -> 43, scheduler replacements 137 -> 102, zero recorder drops, and about 91% useful overload prefetches. Recognition fairness remains a separate monitored constraint rather than an FPS correction. See [detector prefetch evidence](../jetson/receipts/detector-cross-batch-prefetch-accepted-20261014.json).
- **Other attempts:** omitting `nms: false` selected raw output after the dependency update. Both detection and pose builders now pass it explicitly. Loading options cannot change an already-exported head.

An [earlier detector launch](../jetson/receipts/earlier-detector-prefetch-rejected-20261018.json)
after pose joined improved busy throughput in one screen but left overload
throughput and recognition queue age unimproved. Keep the existing launch point;
the extra shared-batch callback did not earn its complexity.

Compact output does not guarantee correct detection. Overlap filtering can remove duplicate rows, but a nested box alone does not prove whether two boxes describe one person or overlapping people. Use exact source-frame outputs to investigate misses or duplicate tracks.

## Tracking

The Kalman covariance override was rejected after a full matched comparison:
about 0.30 FPS/camera gained under overload did not justify maintaining different
upstream floating-point math. Keep the accepted TrackTrack implementation; see
[the review](../jetson/receipts/kalman-review-20261008.json).

- **Current:** TrackTrack owns physical track continuity. Only matched tracks are published. Lost tracks can recover until their configured timeout. Pose attaches landmarks; recognition attaches names. Neither creates another tracking system.
- **Why:** the fixed-input comparison favored missing an ambiguous observation over attaching an established ID to the wrong body. The selected thresholds live in `tracking/tracktrack.yaml`.
- **Measured cost:** the earlier exact-detector comparison covered 2,316 frames from 13 stress clips and 10 reviewed controls. The stress fragmentation/churn proxy was 9 at match threshold 0.675 versus 15 at 0.625. Controls had no ghost outputs. Tracker p95 was about 1.54 ms on the laptop. This is not Jetson cost or labeled IDF1.
- **Other attempts:** customized SFSORT reproduced a raw-ID swap during a symmetric crossing. Always-on body ReID reduced the excess-ID proxy from 9 to 7 and high-overlap duplicate frames from 105 to 85, with little coverage change. Its Jetson encoder cost was about 7/10.5/16.8/30.8 ms for 1/2/4/8 people. That evidence did not justify its continuous cost. Two spawned TrackTrack processes nearly halved isolated 30-person pair wall time (24.44 to 12.34 ms), but the complete device reached 98-99% CPU, used about 0.75 GiB more memory, slowed normal/busy/overload processing and dropped recording pairs; [the process-parallel trial](../jetson/receipts/tracktrack-parallelism-20261009.json) is rejected. An exact-order batched Kalman correction cut the isolated 30-track correction kernel from 2.42 to 0.58 ms on Jetson, but [the Python whole-tracker prototype](../jetson/receipts/tracktrack-kalman-batching-20261009.json) was slower on the 2,316-frame mixed-density replay and would duplicate upstream TrackTrack logic. A later short full-appliance diagnostic reduced busy/overload tracker CPU by about 9%/11% but improved throughput only about 0.59/0.24 FPS per camera, so it is not integrated. A smaller OpenCV-LU Kalman seam kept measured tracker outputs exact but improved isolated dense Jetson tracker CPU by only about 4%; it is also rejected. Relaxed lost-track rebind remains off.
- **Native TrackTrack accepted:** the selected motion-only TrackTrack update core now runs in a same-process C++17 library behind one `ctypes` call per camera update. It matched all `2,316` frozen detector-row frames exactly on Windows and Jetson, including raw IDs and tracked/lost lifecycle ordering, and matched the crossing/dropout behavior cases. Six controlled Jetson 30-person trials reduced median tracker CPU from about `11.48` to `0.22 ms` (~`52x`). The unchanged full appliance completed all requested work with no recording drops and improved busy/overload processing to about `22.22 / 16.11 FPS` per camera. Tracking itself is now sub-millisecond (`~0.38 / 0.46 ms` p50 busy/overload), so do not add A/B tracker parallelism; continue capacity work at the new measured limiter. See [the acceptance receipt](../jetson/receipts/tracktrack-native-20261009.json) and [the feasibility research](../jetson/receipts/tracktrack-native-feasibility-20261009.json).

Recognition acquires an unknown track's identity, then rechecks confirmed tracks
at the source-time interval described below. Ordinary continuity retains the name
between checks. Both acquisition and rechecks can feed anonymous face collection;
there is no per-frame recognition loop for confirmed tracks.

The native tracker exports match cost, competing row/column margin and mutual
nearest status from the original association matrix. Iterative removal of rivals
must not make a later match appear unambiguous. Existing recognition logic uses
these fields to defer collection and start a new evidence epoch after ambiguous
continuity; assignments and tracked/lost ordering are unchanged. The October 21
Jetson replay of 1,798 recorded frames kept those outputs exact and added about
0.01 ms median per update. Its receipt is in `tracking/output`; recorded cadence
does not reproduce every live association or establish physical identity accuracy.
For Passage research, a newly created local track also retains the best lost-
track candidate from that same original motion cost matrix as a diagnostic
sidecar. The candidate can have been refound by another detection; in that case
the original reciprocal/margin fields expose the competition instead of hiding
it. It never changes TrackTrack assignment, IDs or lifecycle and is not a relaxed
rebind. Passage must reject non-reciprocal hints, and synthetic scoring must prove
the remaining gate safe before the candidate ID can become a camera-local route.

Fixed cameras do not need global motion compensation. Offline tracker comparisons stay in `tracking/benchmark`; the live factory does not import them. Reusable copied source clips live in `benchmark/data`, while generated caches, reports and review sheets live in `benchmark/output`. Replay identical detector rows when comparing trackers.

A confirmed name follows its physical track ID, including short lost states. Missing faces or turning away do not clear it. A real ID swap can carry a name to the wrong person. Recognition retention does not prove tracking accuracy.

## Pose

Health reports pose model-call time, excluding idle updates and detector result
decoding. Call counts distinguish a quiet interval from a cheaper model call.
Pose runs for camera images with person detections and ready enrollment images;
turning off the preview's Pose overlay does not disable inference.
There are no detector-spacing, pose-schedule or confirmation switches. Their
only accepted values described the fixed path and added config work.

- **Current:** YOLO26n-pose uses FP16 TensorRT on whole-camera tensors. Pose boxes associate landmarks with existing tracks. They do not replace detector boxes, create IDs or appear as another person box. Ready enrollment images can share a call, up to four total images. For camera-only calls, detector completion now launches the pose CUDA graph immediately from the detections-ready callback; the existing pose worker owns graph completion, output copy and decode while same-frame TrackTrack runs on CPU. Enrollment keeps its worker-side preparation because those uploads are useful overlap.
- **Why:** sharing the detector tensor removes another camera preparation path, and launching pose before the worker handoff removes a measured GPU-idle gap without adding a frame of delay or changing model inputs. Pose and TrackTrack still both finish before recognition and publication.
- **Measured cost:** [same-frame overlap evidence](../jetson/receipts/same-frame-tracker-pose-overlap-20261007.json) records the original accepted overlap. The later [pose-prelaunch acceptance](../jetson/receipts/pose-prelaunch-accepted-20261013.json) keeps that design but moves the camera-only CUDA-graph launch earlier. Against the accepted recorder baseline, the matched seven-phase run kept normal/busy processing effectively flat or better at 29.99/29.07 FPS per camera and raised overload 22.13 -> 23.07 FPS (+4.23%). Overload pose wall fell 9.79 -> 7.11 ms and tracking+pose 31.06 -> 27.69 ms; all 176 enrollment images completed, event recording reached 14.73 FPS with zero drops, and all eight recording sessions sealed. [Pose matching](../jetson/receipts/benchmark-pose-matching-20261007.json) still owns the separate box-association optimization.
- **Other attempts:** omitting the compact-head export option disabled CUDA graphs and left startup batch costs empty. The selected engine was rebuilt. A supported path without CUDA graphs now also measures startup costs, so enrollment does not depend on graph support alone.

Brief landmark caching follows the selected config. The engine admits enrollment images using measured pose cost and a recent CPU reserve. Empty scenes still update that reserve; an old busy-scene estimate must not block future work indefinitely.

Scoring only IoU-eligible pose associations kept 800 randomized outputs exact,
but extra indexing slowed small scenes and fully overlapping boxes. Sparse B30
saved only about 0.038 ms per camera. Keep the existing matrix path; see the
[rejected CPU trials](../jetson/receipts/remaining-cpu-rejected-20261018.json).

One NumPy conversion produces immutable Python landmark tuples. The [conversion check](../jetson/receipts/benchmark-keypoint-tuples-20261008.json) preserved 804 exact and source-ownership cases, reducing isolated Jetson process CPU from 15.30 to 4.23 microseconds. The complete workload passed with unchanged settings and no established throughput gain.

## Face crops

- **Current:** pose landmarks locate native face pixels and produce an aligned 112x112 crop. Native eye spacing, landmark confidence, frontal geometry and valid alignment decide whether a live crop is usable. A resized crop cannot create missing detail.
- **Deferred alignment:** copy the full inverse-warp footprint of the 112x112 input, including interpolation neighbors. The smaller landmark box remains a view for diagnostics; it is not the alignment footprint. The October 15 correction removed artificial black borders (7,842/12,544 pixels in the controlled reproduction) and made direct and deferred consumers use the same crop owner. Keep original measured eye/nose points separate from inferred landmarks; inferred points cannot establish head-view coverage.
- **Why:** use one geometry path for live recognition and guided enrollment. Image measurements describe recognition evidence; anonymous collection applies the stricter capture policy below before retaining it for future enrollment.
- **Measured cost:** [face geometry evidence](../jetson/receipts/benchmark-face-geometry-20261007.json) preserves 2,400 exact-output comparisons. Removing repeated point copies and normalization reduced isolated Jetson CPU time from about 0.252 to 0.210 ms/call. The complete workload finished all requested work; small FPS differences do not establish a throughput gain. The benchmark traces crop calls, rejection counts and CPU time separately from pose inference.
- **Geometry implementation:** live batches of four or more eligible tracks use the qualified C++/OpenCV batch with the default geometry model. Smaller batches, enrollment, custom landmark calibration, unsupported inputs and unavailable native libraries use the scalar OpenCV path. Both preserve boxes, scores, landmarks, transforms and rejection reasons. Startup builds/loads the source-hashed helper before camera processing.
- **Dense-load evidence:** the [matched native geometry check](../jetson/receipts/native-pose-geometry-dense-acceptance-20261012.json) improved short-screen busy/overload rates from about 27.01/18.61 to 28.73/22.09 FPS per camera. Overload model-batch caller CPU fell from 18.63 to 11.93 ms. It also beat the simpler scalar batching alternative. The earlier implementation did not earn its cost; this restricted dense path did. Use `jetson/benchmark/native_pose_geometry_probe.py` when changing either path.
- **Native batch ownership:** valid dense geometries keep views into the native result arrays until queue admission instead of copying source landmarks, predicted landmarks and transforms for every candidate. Accepted work then owns only its 5x2 landmarks plus the already-required translated transform. The exact Jetson probe kept every geometry field/rejection equal and reduced native B20/13 mean CPU from about 0.622 to 0.585 ms and B30/30 from 1.154 to 1.064 ms. This is a small leaf CPU/allocation reduction with no whole-appliance FPS claim; see [native view reuse](../jetson/receipts/native-pose-geometry-view-reuse-20261014.json).
- **Native input batching:** one float32 conversion prepares the three selected landmarks for the complete batch. Mixed or unsupported point widths retain scalar fallback. [Exact batch-input evidence](../jetson/receipts/native-face-input-batch-20261018.json) preserves 3,920 track comparisons and reduced isolated B30 caller CPU from 0.811 to 0.745 ms with fewer arrays; this is not a standalone FPS gain.
- **Candidate and rejection are different:** a traced `face_crop` call means one track was *checked*, not that one aligned face or embedding was produced. In the 30-person synthetic overload, ten tracks per camera have zero nose/eye confidence. The same existing three-point confidence gate now rejects those tracks before allocating landmarks or fitting geometry; qualifying results are unchanged, and good tracks are still evaluated every processed frame. The selected three-point-only tuple conversion preserved 1,000 randomized geometry outputs and reduced per-attempt CPU; the complete `face-landmark-selection-20261008` Jetson run finished 96/96 enrollment images, all recording/viewer work, and showed only a small, non-decisive FPS gain. Keep cheap checks before expensive operations, not new frame cadence rules.
- **Latest qualified result:** `face-gate-20261008` preserved all requested work and reduced overload check wall time from 0.426 to 0.376 ms (with processed FPS effectively unchanged at 6.82). OpenCV's three-point solver then removed its unneeded refinement iterations; 300 face landmarks, boxes and aligned pixel crops matched exactly on Jetson. The complete `face-affine-refine-recheck-20261008` run preserved all work, recorded 1,007 pairs without drops, completed 96/96 enrollments and reached 7.02 overloaded processed FPS per camera. This is a small speed gain, not proof of the 30-FPS target. The initial affine run failed a remote test-client shutdown check and was not counted; its separate evidence stays on the device.
- **Other attempts:** SCRFD, hybrid recovery and separate scene face detectors are retired. Existing embedding namespace strings retain their old spelling so saved vectors remain readable; those strings do not select a detector.

Native crop diagnostics share one histogram and use compact exact Laplacian
pixels. Decimal-boundary fallback preserves published values. The same Jetson
comparison measured 0.587 to 0.216 ms at 112x112 and 0.976 to 0.360 ms at 192x192.
These are isolated CPU costs, not added FPS. Full-workload rates still miss 30 FPS.

Enrollment permits its profile capture sweep and uses validated browser MediaPipe metadata for head-angle labels. Inferred mouth points from a three-landmark crop cannot independently validate those angles. Enrollment ranks valid samples without a lighting or blur rejection floor.

## PAD and identity

- **Current:** MiniFASNetV2 PAD checks selected crops before AdaFace identity matching. Threshold, runner-up separation and repeated strong matches confirm a new identity. Confirmed tracks keep their name through ordinary TrackTrack continuity, then request a source-timed face recheck every six seconds. A strong matching face reinforces the lock; a strong contradictory identity revokes it and returns the track to unknown. A single recheck never relabels a track directly.
- **PAD runtime:** the cached TensorRT context/binding path remains selected. A per-batch CUDA-graph trial roughly halved caller CPU for individual PAD calls, but PAD's loaded duty cycle made that only about 0.13% of one core across the busy phase and did not establish a throughput gain. The extra graph/context lifetime is not retained; see [PAD CUDA-graph evidence](../jetson/receipts/pad-cudagraph-20261012.json).
- **Why:** tracker continuity avoids redundant recognition on every frame, while sparse re-verification can still catch an ID switch. Every recheck uses fresh PAD and face evidence; a new tracker ID never inherits identity by spatial proximity.
- **Confirmation:** a strong, separated match to another identity clears pending confirmation votes. Weak or ambiguous matches add no vote. Locked identity rechecks keep their existing contradiction/reverification behavior.
- **Measured cost:** [AdaFace batch measurements](../jetson/receipts/adaface-batching-20261007.json) compare one to four faces at 612 MHz. Startup measures the device budget. [Attendance and recognition evidence](../jetson/receipts/attendance-recognition-20261005.json) records historical pixel sampling and its accuracy limits. PAD accuracy still needs labeled truth.
- **Output ownership:** AdaFace returns fresh CPU tensors through blocking copies; these finish its GPU stream without a second wait. The [device check](../jetson/receipts/adaface-output-wait-20261011.json) preserved exact outputs at batches 1/2/4. The isolated saving was about 0.01 ms per call, with no established pipeline FPS gain. PAD still waits for its asynchronous output copy.
- **Input ownership:** AdaFace now builds its final contiguous uint8 BCHW batch directly from aligned BGR crops in the checkpoint color order instead of first stacking BGR and then copying the full batch again for RGB. The [Jetson check](../jetson/receipts/adaface-input-prep-20261012.json) preserved exact TensorRT inputs, embeddings and norms at batches 1/2/4. Loaded face-ID thread CPU fell about 20% in busy/overload screens while recognition completions were maintained or improved; busy FPS was not a repeatable gain.
- **Automatic face collection:** `face_gallery.mode=capture` retains one bounded anonymous collection for everyone, including accepted and near-matching enrolled people, in `data/runtime/candidate_faces.sqlite3`. It reuses exact aligned face PNGs and their native AdaFace embeddings. The first two source faces in a recognition epoch remain fixed; later faces must agree with both, then fill or improve an observed view. The selected policy permits five retained faces per encounter, with at least 0.35 source seconds between admissions. Named recognition scores do not control collection or grouping. A confirmed track continues fresh PAD/face checks at the existing collection interval until useful center, left and right views are complete or the per-encounter cap is reached, then returns to ordinary six-second rechecks. The store owns that progress; rejected or old-epoch samples cannot finish it, and deleted encounters or exhausted protected capacity do not request extra checks. A new epoch requests its own initial samples. This can add bounded-rate resident model work for known visitors, without another model owner or queue.
- **Other attempts:** PAD shadow routes and separate calibration/cache helpers are retired. Fixed time allowances cannot replace measured device costs.

Cleared faces get the next identity slot before another PAD sample. Live identity uses at most two ready faces per call; enrollment can use up to four when time permits. The AdaFace owner sets the measured four-crop Jetson limit. Fresh PAD and identity work uses measured slack; after 0.5 seconds without progress, overdue PAD can use the already-qualified MiniFAS B2 path when two faces are ready instead of forcing B1. On the deterministic Oct 14 full run this raised overload PAD completions from 52 to 82 while oldest recognition-queue mean/p95 fell from about 5.42/8.48 s to 4.26/6.99 s; processed FPS moved 23.27 to 23.19 and recording drops stayed zero. The change is selected for freshness, not throughput. A larger async PAD-prelaunch trial was rejected because its small overlap gain worsened those queue tails. Evidence: [overdue PAD B2](../jetson/receipts/pad-overdue-b2-accepted-20261014.json) and [PAD prelaunch rejection](../jetson/receipts/pad-prelaunch-rejected-20261014.json).

Live face harvesting is two-phase. Pose geometry and candidate score are computed before pixel materialization; the existing per-stream pending-face queue then decides whether a track can be admitted or whether it improves the same-track candidate. Only an admitted/replacing candidate copies the source ROI and prepares PAD pixels. Full queues, fairness rotation, PAD/AdaFace policy and crop materialization are unchanged. This removes work that the queue would immediately discard rather than reducing recognition eligibility. On the matched `lazy-harvest-*-v7-20261010` Jetson pair, overload recognition preparation fell from about 20.6 to 13.2 ms and processed throughput rose from about 11.0 to 12.7 FPS per camera; the candidate had zero recording drops versus one in the reference. The short pair did not complete loaded enrollment and does not establish the 30-FPS target.

Within one track's queue slot, a frontal opportunity that meets the existing
native size/eye-span/confidence floors outranks a larger side view. Other pairs
retain geometric size/confidence order; PAD-approved evidence has priority over
ambiguous evidence. This is selection before pixel metering, not a new admission
gate or a calibrated 3D pose. Final image quality, PAD and identity checks remain
required. Different tracks keep their first-come slots and existing service order.

The seven-phase Jetson run `20261010T021730.066298Z` completed coverage and restored services with 1,208 recording pairs written, zero dropped, and OC3 unchanged at 82. Processed busy/overload rates were 20.78/13.39 FPS per camera; neither establishes a gain against an unmatched earlier run. In overload, 120 tracks were eligible, 94 admitted, 56 completed PAD and 55 completed identity work. These are recognition-service counters, not identity accuracy. Detector wall mean was 19.50/24.32 ms and preview-overlay mean 6.75/14.89 ms in busy/overload (overlapping stage timings, not additive). Prioritize matched loaded evidence over microbenchmarks; do not weaken queue policy, cadence, or visual output to raise reported FPS.

Enrollment uses the same bounded-progress rule. A request that has made no progress for 0.5 seconds gets one item before pending live faces, then successful work restarts the delay. Continuous face work must not block enrollment forever.

A face identity has one local owner. An enrollment revision clears stale match evidence. This rule does not improve physical tracking. Record candidate scores, margins, PAD scores, crop source frames and decision reasons; a visible face alone does not prove accepted identity.

### Candidate review and promotion

[plan.md](../plan.md) owns the four research person states and the product contract.
Automatic half enrollment must reuse both existing full identities and existing
half-enrolled profiles, improve useful views and preserve continuity when an
admin names a profile. Web enrollment stays outside this work. Human review is
development truth, not a routine product sorting step. The anonymous pilot below
does not yet implement that complete lifecycle; its rules are under evaluation.

The candidate store owns exact face pixels, native embeddings, source/run/track epochs, measured face landmarks, head/shoulder keypoints, native pixel size and image measurements. `recognition/candidate_profiles.py:sample_quality` owns capture floors for native detail, landmark confidence, sharpness, lighting and frame edges. The aligned inner region covers the canonical eyes, nose and mouth (rows 44:96, columns 32:80). The weaker left/right half owns smoothed sharpness, and both halves must meet the lighting range: surrounding texture or one clear side cannot carry a poor face. Missing half-light measurements require remeasurement from the exact saved pixels before eligibility. A high weighted rank cannot compensate for a failed floor. Admission, automatic grouping, review readiness and source-backed naming use the same eligibility decision; live recognition retains its own matching policy. `health.face_gallery.quality_rejections` counts overlapping defect reasons per camera without retaining rejected images. Selection rank and defect labels remain pilot heuristics, not recognition probabilities.

The frozen staged half-enrollment research lifecycle is evaluated with
`python -m pipeline.recognition.staged_half_eval`. It routes every retained
capture before optional reviewer truth is loaded for scoring. Uncertain or
unreviewed captures therefore remain in the automatic routing population instead
of disappearing from profile counts. The frozen enrollment registry, not the
reviewer binding, defines the full-identity routing gallery: every enabled
identity in the compatible embedding backend competes under an opaque registry
route ID. An optional binding translates a subset of those route IDs to reviewer
person codes only after routing for scoring. The command therefore also runs
without any binding as an anonymous shadow replay. It is read-only and does not
publish half identities or change the live candidate store.
The default shadow rule contract is the tracked
`recognition/staged_half_candidate_v4.json`; callers may override it with
`--candidate` for explicit research or provenance comparison, including frozen v3 and v2.
Shadow output includes
anonymous profile state, encounter IDs and the exact retained capture IDs used
as references so a future native packet can be inspected without rebuilding
profile provenance from the trace. Mature profiles may use the lower frozen
return threshold once to obtain independent confirmation. Locked profiles return
to the strict provisional/full match threshold on the ordinary path so later
weak single observations cannot contaminate an identity that has already earned
stable state. V3 adds one narrow rescue only after that strict route declines an
encounter: an already-locked top profile may accept when at least two strong crops
agree, the best score is at least 0.60, every strong crop is at least 0.54, the
existing 0.06 rival margin passes and the full-identity gray zone is clear. Legacy candidate
files without an explicit locked threshold retain their original mature-threshold
behavior when replayed for provenance.

Freeze a native evaluation window with
`python -m pipeline.recognition.freeze_half_sample --start <ISO+offset> --end
<ISO+offset> --output <new-directory>` on the Jetson. The tool refuses to
overwrite evidence, takes a consistent SQLite backup, applies only the stated
half-open capture-time filter, removes review/correction/confirmation topology
from the derived sample, and copies the point-in-time enrollment registry and
runtime status with hashes. It is a read-only evidence operation; it does not
restart production or mutate the live gallery.

The background writer reuses prepared vectors and quality results only while
their exact embedding bytes, quality JSON and face box remain unchanged. It
still reads current rows and review state, so outside edits and deletions are
observed without remeasuring every unchanged source after each small write.

`CandidateFaceStore.record_candidate` owns resolved-candidate packing for both
live inference and recorded-video replay: exact aligned pixels, native vectors,
source clocks and observed landmarks. Replay uses the same initial capture
schedule and gates in a fresh isolated SQLite gallery; warmup is excluded.
Offline synchronous persistence does not measure live writer contention or
restore detail absent from the encoded video. See [video benchmark](../jetson/jetson.md#video-benchmark).

Each queued crop carries its own PAD verdict and live score through embedding
and storage. The latest track PAD result is display state and can belong to a
different frame. A live-approved crop wins over an ambiguous crop in the ready
queue; geometry ranks crops with equal PAD status. Native eye-distance floors
use observed source eyes, including when re-evaluating older saved measurements.
Alignment-reconstructed eyes do not establish observed pixel detail.

Each recorded track can also carry `face_capture`: the latest collector result,
its source frame/time and track epoch, that crop's PAD result, and the quality
decision already computed by the collector. It also reports
`seed_reference_count` and `seed_similarity_min`: a diagnostic comparison of
that observation's AdaFace vector with the same first two immutable encounter
seeds used by capture admission. These fields are computed even when PAD rejects
the crop, but they do not change PAD, quality, association, rate or consistency
admission and do not retain a rejected crop or embedding. `queued` means admitted to the
background writer, not durably saved. Sampling can omit attempts; absent results
remain unknown. `pilot_gallery_eval runtime <recording-root> --dates YYYYMMDD`
summarizes these results once per run/camera/track/epoch/source frame, including
conflicting results and missing metadata. Its collection report also summarizes
seed-reference counts and minimum-similarity statistics, including the
PAD-rejected/two-seed subset, without exposing candidate labels. It does not
count cached snapshots as fresh attempts or establish identity accuracy. Source face boxes also come from
the queued detection, rather than mutable track display state.

Aligned quality also checks high-frequency chroma energy against luma on the
same inner face patch. A ratio above 4 rejects severe color noise that can pass
grayscale sharpness. This is a conservative pilot heuristic from inspected
corruption cases, not an occlusion detector. When opening a writer, missing
derived measurements are refreshed once from hash-verified saved PNGs; pixels,
embeddings and source clocks are unchanged. Read-only audits do not migrate data
and exclude sources whose required measurements are still missing.

The existing private `pilot_gallery_eval compare` report also consumes exact
source hashes from normal reviewed-candidate promotion provenance. These labels
can expose mixed groups and duplicate fragments without a second labeling job.
Successful naming also retains receipts for every hash in the exact dashboard
review snapshot, even when only five images become enrollment references. The
enrollment owner persists those receipts before canonical publication, so a
crash or failed local release cannot lose the reviewed snapshot after the cloud
commits. Failed publication intents stay unconfirmed; ordinary deletion creates
no identity confirmation. These optional rows contain
backend/source/session/manifest hashes and time, not names, pixels or vectors.
Older callers without an explicit source snapshot confirm only their exported
images. Later unseen images in those encounters do not receive confirmations.
To score an older frozen gallery, add `--confirmations <current-gallery.sqlite3>`
to `compare`; otherwise it reads receipts in its input gallery. A receipt must
resolve through canonical enrollment's backend/session/manifest provenance;
renames follow that binding and missing or conflicting bindings stay unknown.
Entering an already-enrolled name with an explicit source/member snapshot
confirms those sightings against its enabled, source-backed canonical record.
It creates no enrollment session, adds no vectors and does not replace the
existing identity. Legacy requests without that snapshot still reject an
existing different enrollment. This permits ordinary naming to label known
visitors and separate fragments for evaluation, without an extra admin workflow.
Guided source reuse, templates, partial confirmations and conflicting names do
not establish full profile purity. Name strings are not face-matching signals. The current anonymous grouping
does not use enrolled references; full/half identity routing remains unfinished.
These confirmations do not supply missed-visitor coverage or visit labels.
Offline encounter/visit labels must include the complete reviewed
`source_face_sha256` list. Missing hashes or changed source sets reject the audit;
an encounter label must not silently cover later unseen pixels. This remains an
optional input for existing trusted labels, not a separate human-labeling job.

The review harness has one answers format. `python -m
pipeline.recognition.label_audit prepare <snapshot.sqlite3> <new-packet>` freezes
exact native PNGs in chronological source batches without computing identity
groups or reading vectors/norms. `review.html` is a static contact
sheet; `review-index.json` exposes exact evidence paths for batch tools. There
is no browser editor, browser progress store or separate interactive entry CLI.

New captures retain one clean scene overview per camera/run/frame, shared by
that frame's admitted faces. Recognition copies the existing unpadded detector
view once when queuing faces; the gallery writer JPEG-encodes it once and
releases its raw array. `capture_scenes` uses the existing source key, original
frame dimensions and pixel hash. Its row is deleted atomically with the last
referencing capture. This preserves bounded, same-exposure context without
holding camera leases. The native 112×112 face input stays unchanged. `prepare`
automatically freezes the scene and derives body views from its saved boxes.

The human edits `answers.json`: source-bound item ID/hash, `status`
(`person`, `uncertain`, `pending`), anonymous `label`, optional crop `quality`
(`usable`, `reject`, `uncertain`) and a short `note`. Identity and usefulness are
separate judgments: a recognizable person can have a poor enrollment crop.
Compare face details, hair, clothing, carried items and motion across views;
check face/body ownership and give a short reason for difficult decisions.
Appearance across different days can mislead; unsupported identity stays unknown.
`import <packet> <answers.json>` preserves the response and produces labels and
quality-review JSONL for the existing evaluator. `report <packet>` checks source
bindings and reports mixed groups, fragments and crop-pair outcomes. Missing
judgments stay unknown. Attestation does not certify reviewer correctness or
supply physical-visit boundaries or production accuracy.
`review_method: visual_only` attests identity and quality judgments made from
visual evidence without identity-model outputs, norm rules or old passive labels.
`model_assisted` records diagnostic review; legacy `human_visual` leaves
independence unspecified. Reports distinguish human authorship from visual-only
attestation; neither a fresh file nor an attestation erases prior exposure.

`label_audit context <snapshot.sqlite3> <packet>` consumes its source-clock
`context-index.json` and preserved recording packages through the existing reader.
It adds recorded person and full-camera images with direct video access. Exact
and nearby exposures are distinct; only the recorded observation supplies a
body-box navigation hint. Missing boxes keep the scene. `review-context.json`
binds supplementary evidence and any existing full-enrollment reference images.
An attached recording cannot replace an exact saved capture scene or person
view; its separate frame key and source-clock gap remain available with the link.
It does not change native crops or prior decisions. Old reviewed datasets remain
historical evidence; a fresh review does not inherit their person assignments.

`pipeline.recognition.staged_half_eval` owns the maintained causal lifecycle
replay. It routes frozen retained sources against every compatible enabled full
identity and anonymous half profiles before optional reviewer truth is joined for
scoring. The tracked staged candidate owns the thresholds and state transitions;
do not keep a second feasibility matcher with independent routing rules. This
replay is still not the live persistent person lifecycle or native-video capture
coverage. [Plan](../plan.md#current-state) owns the result and next check. Feature
norm remains a quality proxy in [AdaFace](https://github.com/mk-minchul/AdaFace/);
its cutoff still needs independent validation.

`pilot_gallery_eval candidates` also reports the first failed automatic grouping
check for each encounter and any later withdrawal. These are policy diagnostics,
not verified false splits or predicted gains from relaxing that check. The trace
comes from the production grouping function, without a second rule implementation.
Add `--crop-labels <packet>` to score current automatic groups against the
existing supplied-label packet. Every capture ID and source hash must match the
complete frozen set; labels and frozen assignments stay unchanged. Supply several
packet paths after `--crop-labels` to score one combined gallery with shared human
person codes. Sources must be disjoint; each packet keeps its own provenance.
The crop audit
also lists `mixed_encounters`: conflicting supplied identities already inside a
tracker encounter, before cross-encounter grouping. Changing which encounters
join cannot repair that source unit. Crop labels
do not establish independent visual review, visit boundaries or return accuracy.
The private trace records each source's two leading roots, their fixed source
IDs and similarities. These explain competition without changing the matcher;
model scores nominate diagnosis cases, not identity labels.

Optional external crop-quality review uses frozen PNG hashes and JSONL rows with
`capture_id`, `source_face_sha256`, `verdict` (`usable`, `reject`, `uncertain`),
`defects` and optional `notes`. Defect tags are `blur`, `lighting`, `occlusion`,
`crop`, `noise`, `uncertain`. Run `pilot_gallery_eval candidates <snapshot>
--quality-reviews <reviews.jsonl>` to validate source bindings and report gate
disagreements. Unknown/repeated IDs, changed hashes and identity-label fields
reject evaluation. Missing and uncertain judgments remain unresolved. These
judgments describe image quality; they cannot verify group membership or people.
The report separates gate accepts/rejects against usable/reject/uncertain
judgments, both overall and per camera. Rejected-crop defect counts overlap;
their sum is not the number of bad crops. Preserve useful-image losses when
assessing stricter cutoffs, rather than reporting only rejected defects.

Coarse Forward/Left-facing/Right-facing views use measured eye/nose asymmetry.
Inferred alignment landmarks and body direction do not establish a 3D head
angle; passive capture does not promise the seven browser-guided poses. These
views describe coverage, not ordered identity tiers. Capture may start from any
eligible view; a mandatory frontal start would discard useful side-only visits.
A true 90-degree profile with a hidden eye is outside the current two-eye
alignment contract.

Before crop or embedding work, recognition compares all current tracks' observed
eyes/nose, including locked tracks. If all three points lie within one quarter
of the smaller eye span, both face associations are deferred. Separate pose
detections can claim the same head despite one-to-one pose-box assignment; the
reported October 17 scene reproduced that failure. This does not change body
tracks or establish that their identities are the same. Clear separation resumes
sampling, and an existing locked identity is not revoked by this warning alone.

[plan.md](../plan.md#current-state) owns feasibility results, completed human
adjudications, recovery provenance and the next occupied-sample check.
`recognition/output/half-enrollment-20261028` retains the source-bound packet,
restored decisions and replay. Regenerated context/reports are not original
bytes or an independent holdout. Do not repeat completed reviews or reuse old
packet person codes on fresh sources. Supported wrong joins still block matcher
deployment; historical model-assisted labels remain diagnostic.

For automatic half-profile audit, use
`python -m pipeline.recognition.half_lifecycle_review` on a frozen candidate
gallery plus its enrollment registry. The tool derives the frozen lifecycle
before review, emits exact reference/encounter sheets, includes verified
same-exposure person context when saved scenes exist, ranks all cross-profile
risks and each profile's nearest rival, and marks same-run/same-slot overlapping
profiles as physically impossible same-person pairs. It also ranks unresolved
encounters against their nearest half profile so safe false negatives can be
reviewed without changing routing. It never writes review labels or feeds visual
judgments back into routing. Assistant visual review is allowed when the user
explicitly authorizes it, but its provenance remains model-assisted and
uncertain pairs stay unresolved.

After review is complete, `--review-partition <json>` can score person-level
third-visit convergence without changing the lifecycle. The partition contains
confirmed same-person profile groups plus explicitly unresolved groups. The
scorer uses frozen encounter chronology after routing, excludes unresolved
people from the denominator, and writes `acceptance.json` beside the packet.
It is evaluation-only: it never merges profiles or changes routing decisions.
The same partition can list `audited_profile_ids` and an observed
`wrong_return_admissions` count after source-bound purity review. The scorer
then counts automatic non-creation admissions and reports the exact one-sided
zero-error binomial upper bound plus the independent sample needed for the
configured wrong-admission target. Repeated visits from the same people are not
guaranteed independent, so the bound must be reported with that caution.
Profile-wide purity scope is only safe against the exact immutable history that
was reviewed. On a growing history, use `audited_return_encounter_ids` and,
when needed, `wrong_return_encounter_ids`; otherwise later admissions to an
already-reviewed profile can be silently counted as reviewed evidence.

The same review partition may include `physical_return_visits` and
`unresolved_physical_visits` when source-bound physical-visit boundaries have
been reviewed. Each scored visit lists its encounter IDs and accepted identity
targets. A visit succeeds only when at least one encounter reuses an accepted
target and no encounter is automatically assigned to a different target.
Uncertain visits are excluded, and physical-visit scoring requires a bounded
review window so labels cannot silently reach outside the reviewed source span.

For later native windows, add `--review-start` and `--review-end` with
offset-aware ISO-8601 timestamps. Routing still consumes the complete frozen
gallery and registry, but the tool renders only automatic half returns,
unresolved cases and newly created half profiles whose encounter starts inside
the half-open review window. Start with the bounded CLI counts, the dedicated
return-purity overview, then the cross-category visit overview; open an
individual case sheet only when that coarse view is insufficient. For review
navigation only, the manifest nominates nearby encounters that share the
already-visible automatic target or nearest half profile and splits that
inspection key after a 30-minute gap. These `Vnn` groups reduce clerical visit
reconstruction and keep cross-category cases adjacent, but they explicitly do
not assert same-person identity and never feed `score_physical_return_visits`.
No-profile encounters remain visible and unassigned so the reviewer can add a
missed relation manually. A different person can share a nomination key, and a
real visit can be split if its nearest profile changes or its gap exceeds the
review bound; only explicit reviewed visit labels are evaluation truth. The
manifest keeps every window encounter in chronological `review_window.events`
order with its routing action, score, campus timestamp and half-profile age.
Unresolved encounters without a comparable half profile are still rendered
with query/context evidence instead of disappearing from visual review. When
the automatic recording archive is available, each window event
also gets a source-bound `recording_context` when possible. The reviewer first
uses the exact saved `engine_run_id:slot:source_frame_index`; older 2 FPS footage
that thinned away that exact frame may fall back only to the nearest saved frame
from the same engine run and camera within 3.0 seconds on the shared source
monotonic clock. The manifest marks that distinction as
`match_kind=exact|nearest` and records both `source_time_delta_ms` and
`frame_delta` plus video file, sample/video index and encoded time. Source time
only bounds a same-run/same-camera video fallback; it never infers identity.
This is the normal way to accumulate new purity and physical-return evidence
without separate timestamp/root-age/video-location queries or a regenerated
full profile/pair atlas.

Keypoint confidence and sharpness do not certify that a hand or glasses glare
leaves the face visible; marginal crops still need review. Two distinct eligible
images make a profile ready for review. Old rejected samples remain inspectable,
appear under **Show excluded profiles** and cannot seed a group or be published
as enrollment. The [quality and exposure receipt](../jetson/receipts/face-capture-quality-20261016.json)
retains the real-crop audit, guided-pose comparison, operating settings and limits.

The dashboard's **Profiles** payload includes the staged lifecycle whenever the candidate store has its sibling enrollment registry. Frozen v4 is the automatic anonymous identity owner. The candidate-store writer persists that derived state to sibling `half_lifecycle_state.json` with stable IDs of the form `half:<root-encounter-id>`. The sidecar stores only derived state and source capture/encounter IDs; exact face pixels and embeddings remain in `candidate_faces.sqlite3`, and names remain in the enrollment registry. The writer validates the sidecar against the exact gallery revision, registry SHA-256 and candidate SHA-256, refreshes it off the inference loop, and protects state-defining evidence from retention. A stale sidecar is exposed only as a derived read-only preview with `persisted=false` until the writer refreshes it. Full enrollments and anonymous half profiles compete in one identity space, so a new full enrollment invalidates and supersedes its old half state without consuming review labels. Same person/Separate review actions remain operator-only correction semantics and never feed automatic routing.

V4 keeps v3's strict locked-profile path and adds a narrow provisional-profile
reuse rescue only after the normal 0.64 route declines. At least two strong
crops must agree on the same provisional profile, peak similarity must be >=0.60,
every strong crop must be >=0.58, the 0.06 rival margin must still pass and the
full-identity gray zone must be clear. This path is reuse-only: it does not
mature or lock the profile and does not replace references. Because it cannot
define future lifecycle state, it also does not expand the state-defining
retention set. V3/v2/v1 remain tracked for explicit historical replay.

Locked state is encounter-evidence state, not a physical-visit label. Tracker
fragmentation can produce two encounters during one visit, so downstream
source-bound physical-visit review groups those encounters before scoring return
reuse and does not count a same-visit lock as an independent return. This keeps
runtime routing free of review labels while keeping acceptance claims honest.

The actionable review cards keep the older fixed-root 0.50 suggestion grouping because that view owns explicit correction semantics. It is not the automatic identity owner. Every retained query face must match both fixed seed faces and independently favor the same root over every rival by 0.06; added encounters never become new references. Physical or explicit different-person exclusions can veto a review suggestion but cannot hide a close rival and promote another match. A single favorable score or A≈B≈C chain cannot authorize a group. The same grouping remains the whole-group cleanup mechanism for unprotected provisional evidence. Persisted v4 state is still anonymous and does not write attendance. Real identity error rates remain insufficiently bounded, so persistence does not establish the <=0.1% population target.

Each actionable review profile shows its best observed views, native pixel counts, selection scores, defects and source encounters. The three cards are coverage summaries, not a lifetime source limit: the store retains up to five images per encounter and a suggested group can contain multiple encounters. Once an encounter has all three observed views at selection score 0.70 or better, it stops saving additions. An administrator can name a useful partial set after inspecting at least two distinct exact source images; rare views do not block assisted enrollment. The selected source snapshot stays fixed during review. Separate, Same person, clear separation and delete remain explicit recovery tools; routine reliance on them fails the product goal. Same person confirms all included encounters atomically; a conflicting different-person decision rejects the whole correction.

A trial that suppressed extra images using the current group's view scores was
rejected. On 1,286 unchanged retained sources, it saved 29 fewer images but
changed seven encounters' memberships and roughly doubled laptop flush time.
Every saved query contributes to grouping, so removing apparently redundant
queries changes admission evidence. Profile-wide replacement needs stable
admission evidence separate from best-image selection; do not deploy a retention
shortcut or hide its changed groups as a storage-only improvement.

Naming supports two explicit source authorities. Review-group naming confirms the operator-selected encounters and exact source IDs. Automatic half-profile naming requires a current persisted `half:*` profile and the exact encounter/capture snapshot displayed for that profile; the backend revalidates the stable profile against the current sidecar, registry and candidate revision before export. Review corrections are not copied into that automatic state and cannot authorize its routing. In either path, the enrollment owner selects at most five useful, distinct source images, verifies their uploaded bytes, and reuses their native embeddings. Identity publication and source-session completion commit in one Convex mutation; the ordinary registry owner then converges the same identity locally, which invalidates/rebuilds the lifecycle so the named full identity supersedes its former half profile. Only the confirmed candidate copies are released after publication. Attendance remains named-only.

Do not project `half:*` IDs onto live tracks as a second recognition result. V4 identity is derived from bounded encounter evidence and full/half competition, while the tracker already owns short-term physical continuity. A per-frame anonymous label would either weaken that evidence contract or duplicate the lifecycle matcher without improving return reuse, naming continuity or attendance.

There is no age expiry during this pilot. The 1,500-capture cap still applies: retention removes the least recently saved whole provisional suggestion groups, including their original references and admitted encounters. This prevents surviving members from becoming new references after automatic cleanup. Before deletion, a conservative staged-lifecycle evidence guard protects encounters that could define mature or locked half-profile state: mature-sized roots, possible later confirmations of those roots, and provisional roots that a later mature-sized strict return could lock. On the 1,452-capture v3 validation history the v2 and v3 protected sets are identical at 411 encounters, so the existing guard already retains a superset of the evidence needed by the v3 locked consensus rescue. The guard does not publish or link identities, read reviewer truth or replace full/half competition; it intentionally retains a superset of state-defining evidence while ordinary provisional evidence may still age out. Explicitly reviewed evidence remains protected separately. Grouping runs for retention only when storage exceeds the cap, on the background writer. Each cleanup also leaves about 10% headroom where unprotected groups permit it, so small incoming batches do not repeatedly rebuild the whole grouping at capacity. This releases some oldest provisional evidence earlier in exchange for fewer expensive cleanups; whole groups and protected lifecycle/review evidence keep their protection. Admissions are dropped when protected evidence fills storage. Indefinite retention of every visitor is not established by this bounded pilot. Deletion removes current encounter evidence and obsolete relationship rows, with a bounded tombstone preventing immediate rehydration. On POSIX, SQLite and side files are owner-only; vectors and identity similarity scores stay server-side. Pre-correction crops without the full-source alignment contract remain inspectable evidence but cannot seed current groups or be promoted.

Use `python -m pipeline.recognition.pilot_gallery_eval candidates data/runtime/candidate_faces.sqlite3` for capture/quality coverage. Add `--labels <private.jsonl>` only for independent rows containing `encounter_id`, pseudonymous `person_id`, `visit_id` and `reviewed: true`. The report reconstructs automatic groups without manual corrections or named references. Visit IDs belong to each person: exclude same-person/same-visit pairs, while different people remain comparisons even when their visit IDs match. Missing current-contract sources are counted rather than silently discarded; mixed reviewed groups and split reviewed people remain visible. The deployed candidate store already accumulates ordinary native traffic. `plan.md` owns the current lifecycle acceptance state and open evidence requirements; do not duplicate those changing counts or milestones here. Loaded Jetson checks must preserve camera freshness, enrollment and recording; synthetic data, replayed frames, pair-count inflation or additional threshold tuning cannot substitute for independent live identity evidence.

The same read-only audit reports `source_coverage`: latest retained gallery save, saves by campus date, saved scene-backed faces, distinct scene frames and orphan scene frames. These are retained-row and source-key counts, not all attempted captures or image-integrity checks. Use them after an occupied period to distinguish new, reviewable same-exposure context from older crops whose native scene was never stored. An empty day does not prove nobody visited; cross-check runtime capture rejections and camera availability.

For incremental lifecycle review, `half_lifecycle_review --review-start ... --review-end ...` keeps full-history routing but renders only the selected window. It writes exact return, unresolved and creation detail sheets plus a coarse decision-first overview: return-purity pages and cross-category visit pages built from advisory visit nominations. No-profile encounters remain visible and unassigned. Standard output reports bounded counts only; `manifest.json` keeps the complete chronological event index, nomination metadata and source-bound evidence. Review the overview pages first and use the already-rendered case sheets only for ambiguous cases. Pre-rendering detail remains intentional: representative November windows complete in only a few seconds and a few megabytes, so a second lazy-render command would add workflow complexity without useful resource savings.

The same packet now resolves representative capture frames back into retained
recordings without decoding video. It scans only recording sessions near the
reviewed encounter times, then matches the exact frame keys already stored in
`timing.jsonl`; if an old low-rate recording omitted the exact source frame, a
same-run/same-camera fallback is capped at 3.0 source-clock seconds and remains
visibly approximate. On the November 4 frozen window this reduced candidate-session
inspection from 715 to 56, attached video context to 27/27 events (0 exact, 27
nearest in the historical 2 FPS footage), and added about 0.2 seconds to a
roughly four-second Jetson packet build. The real fallback offsets were 1.46 s
median and 2.10 s maximum; none exceeded the 3.0 s gate. Return and unresolved
case sheets, plus newly created-profile sheets, print the session, camera, video
time, FPS and exact/nearest source time plus frame delta directly in the header,
so every incremental-review category can route a reviewer into video without
first opening `manifest.json`. Future useful-face 15 FPS background windows are
expected to convert more of those links from nearest to exact. Each resolved context also carries a portable dashboard path
with the session ID, recording-local second and source-wall millisecond time.
The dashboard uses session+recording-local time for the actual saved-frame seek;
wall time selects the correct campus day only. These navigation fields never
participate in identity routing or review truth.

When independently reviewed visit labels already exist, `candidates --labels`
can read private JSONL bound to exact `source_face_sha256` values. Changed sources
reject evaluation; uncertainty stays unknown and `mixed: true` identifies a
reviewed mixed encounter. No separate labeling UI is maintained. The normal
check-and-name flow supplies source confirmations to `compare`; it does not
supply independent visit labels or missed-visitor coverage. The labelled
evaluator also rebuilds retained source prefixes at each labelled
visit's last capture, reports correct/fragmented/wrong/unresolved returns and
checks for one pure useful profile by the third captured eligible visit.
Later roots and manual repairs cannot improve an earlier visit's score.
Review evidence stays private under the recognition owner's output;
normal admin naming does not require a second evaluation workflow.

The existing `registry data/runtime/enrollment_registry.json` command reports
source-pose similarities and compares a frozen pair with its frozen average.
It excludes derived templates and the two seed images from probes and keeps
model namespaces separate. Its threshold counts omit the competitor margin;
use them to diagnose coverage, not to calibrate live identity thresholds.
The same command also reports `live_admission_holdout`: source-hash-bound,
two-image queries held out from each coherent reference pair, with one frozen
pair per competing identity. It calls the live numerical admission function,
including its per-source margin, and tests rejection after withholding the
query person's reference. Rival pairs cycle deterministically; their Cartesian
product is not exhaustively tested. Missing/conflicting/reused source hashes
cannot inflate the test. Guided images are reused across correlated cases;
this does not measure passive capture, tracking, visit recall or group purity.
For image-level studies, rerun `r2:verifySourceMediaForWorker`: stored source
verification is a past audit, not proof that the objects still exist. The
receipt records the October 16 source-loss audit and partial exact-byte recovery.

[plan.md](../plan.md) owns the passive-enrollment goal, acceptance bar and work
order. Current duplicate fragmentation and source association are open failures;
code/tests/deployment completion does not finish the feature. Use existing
recordings and preserved captures first. The capture audit reports distinct
eligible source counts per encounter and profiles with usable images; neither
count means distinct people. Compare automatic groups before cleanup or manual
repairs. Ordinary check-and-name confirmation can supply evidence about its
included sources; no separate labeling workflow is part of routine operation.
Reference agreement and predicted attendance remain diagnostic proxies. Keep
score thresholds and reference aggregation unchanged until evidence supports
a change; fewer displayed groups alone is not improvement.

Freeze policy before a chronological holdout. Independent labels must cover
sources within encounters as well as returns across people, cameras and days;
include missed captures through an independent visit count. Score the state
available at each visit, not future evidence or a manually repaired gallery.
Report admission counts and uncertainty at the visit/person level: frame pairs
are correlated. A small inspected sample cannot establish a 0.1% population error
bound. The prefix replay cannot
recover evicted/replaced historical pixels or people with no captures. An
independent live holdout, capture coverage, held-out named recognition and
loaded collection remain separate evidence.

The [October 15 pilot receipt](../jetson/receipts/face-profile-pilot-20261015.json) keeps the source-footprint reproduction, full loaded regression and native capture audit. On Jetson, a 1,500-capture/512-dimension synthetic grouping check took about 253 ms median on one BLAS thread; review caches this work off the inference path. No real cross-visit identity-accuracy claim is established.

After ordinary collection, run `python -m pipeline.recognition.pilot_gallery_eval compare data/runtime/candidate_faces.sqlite3 --registry data/runtime/enrollment_registry.json --output pipeline/recognition/output/comparison-YYYY-MM-DD.json`; optional `--day YYYY-MM-DD` restricts that comparison to one day's captures. The private report compares saved vectors through the production matcher and configured thresholds, without model inference or registry writes. Profile verdicts use eligible sources only; rejected images retain individual scores for inspection. Aggregate outcomes separate below-threshold, ambiguous, incompatible and reused-source cases. Possible duplicates include partial profiles with a clear eligible reference vote, and still require review. Source-bound attendance journal events add context only. This diagnostic reconstructs the anonymous pilot without enrolled references or manual links; it does not test the required full/half identity routing. Existing full-enrollment references are legitimate matcher inputs, while reviewed capture labels remain evaluation truth only. The report excludes old crop contracts and reused enrollment source pixels and identifies its registry by hash. Similarity agreement is useful diagnosis, not independent identity accuracy or a percentage of website-enrollment quality. No class schedule is required.

## Enrollment

Published enrollment keeps the uploaded source images and processing derivatives.
Completion requires verified source media; there is no automatic purge setting
or cleanup callback after publication. Bucket lifecycle rules must retain the
`enrollment/` prefix too: the October 16 investigation found and disabled a
one-day deletion rule that conflicted with application retention. Seven exact
originals were restored; 35 originals and their derivatives remain unavailable.
Keep their existing embeddings and historical provenance; new captures cannot
replace missing historical bytes under the old hashes.

**October 30 student UX decision:** New guided phone enrollment requires
an automatically captured neutral frontal image plus chin-up, moderate left,
and moderate right images (four total). The three visible progress dots mean
up/left/right, not front/left/right. The worker derives center, left, right
and global templates from those sources and recognizes both older three-view
and seven-view sessions when finishing legacy uploads. No
weaker recognition thresholds or changes to old identity records are implied.
See [enrollment website](../ui/enrollment/enrollment.md#official-student-flow)
for the movement-first rationale, evidence limits and private local benchmark.

- **Current:** guided enrollment prepares images and finishes crop geometry on its worker. Close-up selfies with no detected body use the packaged CPU YuNet detector and five observed face landmarks; zero/multiple faces fail. Multiple detected people still fail. The engine services its one pending GPU request between camera batches using resident pose and AdaFace models. Requests can finish across smaller calls. Identity templates save through the existing registry. The [phone alignment check](../jetson/receipts/phone-enrollment-20261031.json) covers seven retained sources and their 720px derivatives; it does not establish loaded capacity or recognition accuracy.
- **Trace ownership:** the benchmark trace child observes enrollment queue admission, partial claims and request terminals through a disabled-by-default queue observer. Normal production admission and scheduling are unchanged. Each bounded benchmark enrollment request has an ID that is carried by its pose/AdaFace GPU jobs and model-call rows. Its terminal request row is emitted after the local registry save returns, so produced work is distinct from committed embeddings. This does not establish per-image identity accuracy or cloud enrollment transport.
- **Why:** reuse models and preparation rather than opening a second GPU process. Keep CPU-only preparation off the camera inference thread.
- **Measured cost:** both [fixed reference runs](../jetson/receipts/benchmark-repeat-20261007.json) and the pose-matching candidate completed all 96 requested images, including combined face phases, with no crop rejections or timeouts. The candidate processed about 17.8 normal, 11.0 busy and 6.0 overload FPS per camera. Enrollment completion does not establish the loaded 30-FPS target.
- **Other attempts:** earlier runs found missing pose startup costs, a CPU reserve that stayed at its busy-scene value and enrollment blocked by continuous live faces. Startup costs, reserve updates and one-item fairness now address those causes. Short phases can still end before enrollment finishes; preserve that result rather than counting a later completion in the earlier phase.

After 0.5 seconds without progress, enrollment gets one bounded item before pending live faces even if a camera pair is ready. Each completed item restarts the delay. The device benchmark must check completed enrollment and camera freshness together.

Convex subscriptions use the async Python iterator. Its synchronous iterator can hold the GIL while waiting and stop inference. Local synthetic enrollment does not measure cloud download, claims or subscription transport.

## Passage

- **Current:** Passage consumes anonymous observations in a bounded worker and emits crossing predictions. It adds no camera or vision model owner.
- **Why:** crossing classification has its own training and review needs; it must not block current camera work.
- **Measured cost:** its worker status reports lag, queue drops and model identity. The device benchmark measures its simultaneous load. Accuracy replay is a separate job.
- **Real replay:** fixed recording windows apply anonymous tracks, lifecycle and source times through the same production batch application and Passage runtime. Saved pairs run synchronously; live queue drops are excluded. Review scores cover complete labeled intervals only; empty initial history and clipped endings limit interpretation.
- **Other attempts:** see [Passage](passage/passage.md) for model decisions, tested alternatives and open questions. Train and calibrate on synthetic data only; real recordings are review and evaluation evidence.

Names stay out of model features and Passage settlement. After a crossing is
confirmed, the engine may attach an accepted face identity only from the exact
camera-local endpoint track that supplied that crossing's causal support. One
named endpoint is sufficient when the other camera has no usable identity; two
named endpoints must agree. A nearby person on another track never names the
crossing. This post-decision join changes attendance classification, not Passage
scores, thresholds, direction or event count.

## Attendance and presence

- **Current:** `status.presence` describes usable inside vision now. Attendance
  truth is a confirmed Passage crossing with a known student identity, automatic
  or operator-corrected. The journal persists those named crossings. Accepted
  face sightings remain saved evidence and can be opened in the dashboard, but
  a sighting by itself does not increment attendance or the calendar. Recording
  sidecars preserve exact-frame evidence.
- **Why:** keep current occupancy, historical identity and anonymous crossings distinct. Unavailable vision is unknown, not an empty room.
- **Measured cost:** the benchmark runs real local journal writes and API queries with isolated synthetic identities. It does not measure cloud transport.
- **Other attempts:** archived shadow predictions remain research evidence and do not enter attendance totals. Historical named `entered` journal records remain supported.

Journal crossings take precedence. Recording evidence can fill missing facts
but cannot replace a journal timestamp for the same fact. Sightings are merged
as supporting evidence, not attendance truth. Dashboard clients display that
resolved stream rather than applying another merge rule. A person recognized
while leaving may have entered earlier; a late sighting cannot establish that
arrival time. Missing retained footage remains unknown.

Unnamed attendance is activity evidence, not a person identity. Review-summary
intervals are written per physical recorder file, but the recording library
coalesces same-camera intervals across file rotations and short lulls into
logical activity periods. Thirty seconds without unnamed evidence starts a new
period. This absorbs storage boundaries and detector/tracker churn without
claiming that two adjacent unnamed observations belong to the same physical
person. Different cameras are never joined.

## Recording and telemetry

Writer shutdown is independent of frame-queue capacity. A stop request persists
through a caller timeout, drains accepted pairs and blocks further submissions.
Automatic recording retains a draining writer and its session metadata until
closure succeeds; it must not start another writer behind a timed-out one.
The October 27 fix removed an abandoned encoder pair while the engine stayed
running. Its exact interrupted-session files were preserved before recovery in
`recording/output/stop-timeout-20261027`. This does not resolve arbitrary storage
stalls or establish loaded capacity. The recorder's 64-task ceiling includes
FFmpeg control threads in addition to its single codec thread.

A separate recorder reads paired IPC, encodes one MPEG-4 video per camera and
saves exact-frame metadata. Its policy comes from the production config through
the same reader used by startup and device checks. Incompatible transient IPC
fails closed and is recreated when its owner restarts.

The publisher uses MessagePack v2 and batches dense box projection while
preserving exact saved observations. See the [IPC measurement](../jetson/receipts/recording-msgpack-ipc-20261012.json)
and [dense-box verification](../jetson/receipts/recorder-dense-box-projection-20261030.json).
It primes one paired source request up to one camera frame before each anchored
acquisition deadline and retains the token until served. Expired replies trigger
a fresh request. [Source-request measurements](../jetson/receipts/recorder-prerequest-accepted-20261013.json)
are historical; current written cadence, gaps, drops and stop reasons must remain
visible. Target FPS does not prove saved FPS.

Direct writes into recording IPC and a VIC-only conversion path are rejected:
neither earned another buffer or conversion owner. See the [direct-IPC trial](../jetson/receipts/recording-direct-ipc-rejected-20261013.json)
and [VIC upper bound](../jetson/receipts/recording-vic-upper-bound-20261012.json).

The recorder acquires paired clean frames at the event rate into one bounded
three-second RAM window. Paired bottom contact within two source seconds selects
high-rate saving retrospectively, including the first camera's lead-up. The
engine remembers every processed contact; status polling does not reconstruct
it. This is a recording trigger, not a Passage crossing prediction.

After that short decision delay, one writer saves background at 2 FPS or events
at 15 FPS, in 60-second files with post-roll. Frames are encoded once; there is
no continuous high-rate disk copy followed by transcoding. Full-rate saving
reuses every acquired pair rather than sampling it a second time. Source clocks
remain authoritative despite delayed writing. An earlier background file can
still be linked as wider context, without copying its pixels. Inside darkness
uses a cached placeholder while outside footage continues.

At the selected 960x540/15-FPS input, the RAM window is bounded to 47 pairs
(about 140 MiB of pixels, plus metadata and the writer queue). Health suspension
releases it; discarded pairs are reported. Normal shutdown drains it with a
bounded writer wait. The newest RAM window is not crash-durable; ordinary MP4
fragment and durability limits still apply. Research audits use this same writer
and selection path, with their independent schedule/tag rather than an encoder
subclass. Native face capture remains separate because resized video cannot
replace exact recognition input pixels.

The recorder uses idle CPU/I/O scheduling and software FFmpeg 7 MPEG-4 Q3.
This Jetson has no usable hardware encoder. x264 used about 3.6 times the storage
for about 12% encoder CPU savings; keep Q3. Raising priority did not earn a
whole-device gain. See the [resource trials](../jetson/receipts/recording-resource-policy-20261011.json).
Both source availability and encoder backpressure limit cadence; an empty queue
does not rule out a blocked encoder pipe. Shutdown sends EOF to both encoders
before waiting, with each deadline measured from EOF. See the [I/O evidence](../jetson/receipts/recorder-io-attribution-20261012.json).

One bounded durability worker handles blocking `fsync` after the writer flushes
its one-second checkpoint. Only one checkpoint may be pending; failures fail
the session, and stop waits for completion. See the [durability measurement](../jetson/receipts/recorder-durability-overlap-accepted-20261014.json).

Keep these acquisition roles separate: low-rate background reconstructs missed triggers; paired bottom contact selects candidate interactions at higher rate; periodic audit windows sample independently of Passage predictions. The audit interval is currently paused in the selected config. A paused audit cannot establish representative negative coverage. Pick controls from all usable background/audit windows, including no contact, one-camera contact, seated people and camera interruptions; candidate-only review cannot measure missed candidate acquisition. Reproduce reviewed model failures synthetically before training.

Recording acquisition and disk cadence are intentionally different. While the
recorder is healthy it already requests paired A+B source frames at up to the
selected 15 FPS event rate and holds about three seconds in RAM. Only after that
lookback does it decide which pairs are encoded. Ordinary background still
writes 2 FPS; paired bottom contact retrospectively keeps the buffered lead-up
and event/post-roll at 15 FPS. A candidate face that actually queues into the
native gallery now also keeps one bounded high-rate **background** window for
that tracker epoch: three seconds before and three seconds after the queued
source. Queue admission already requires live PAD, capture-quality eligibility
and unambiguous track association. Recognition latches that queued source
frame/epoch across later rejected crops and copies it into the existing bounded
recent-retirement record, so the recorder's 250 ms status poll cannot miss the
trigger merely because a later quality/PAD decision overwrote `face_capture` or
the tracker retired. This is review evidence only. It does not create an event
group, change Passage rules, route identity, or turn a tracker ID into permanent
identity. The high-rate background manifest records
`sampling_reasons: ["useful_face_capture"]`; if a real paired Passage follows,
the existing pre-roll linkage can still promote that segment to event context.
Repeated queued faces in the same tracker epoch do not extend the window.

The trigger is deliberately narrower than one-sided bottom contact or generic
recognition activity. In the Oct 30-Nov 4 retained archive, 819 background
sessions already showed one-sided bottom contact, and 1,640 distinct background
tracker epochs showed some face-recognition work. By contrast, only 88 tracker
epochs exposed a PAD-live, capture-quality-eligible face in retained background
metadata. Their +/-3-second windows merge to about 8.56 minutes across those
days. The November 5 incremental review exposed the limitation of reading only
the latest transient decision: 64 review encounters produced only six 15 FPS
recording contexts, with five carrying the useful-face reason, because a queued
capture could disappear from status before the next poll. The durable
queued-source latch fixes that observation race without broadening the trigger.
Historical 2 FPS metadata remains an incomplete opportunity count, so the
earlier volume estimate is not a runtime-recall measurement.
See [the recording evidence receipt](../jetson/receipts/recording-useful-face-evidence-20261105.json).

Retention protects active sessions, valid review leases and source footage with saved labels, deferred cases, retractions or frozen truth. It reads the canonical saved review rather than maintaining another list. Empty review drafts do not pin footage; unreadable saved state stays protected until repaired. Retention status reports saved-review bytes/count. Never clear labels or source pixels just to make a benchmark fit.

Treat recent footage as one logical DVR, not as background/event files. Routine cleanup preserves every background, context and event segment in the configured 48-hour continuous-review window and removes older unprotected evidence by semantic priority: background, context, candidate event, named-observation group, then Passage-evidence group. File rotation and adaptive 2/15 FPS capture remain storage details. If older disposable evidence cannot maintain the hard disk floor, safety wins: the oldest/least valuable recent DVR segments may then be removed, followed by young audit windows. Independent audit windows still have a seven-day target, but the disk floor takes priority. Keep the 24-GiB floor and 3-GiB working room. If protected evidence fills the device, copy it to the recording owner's laptop storage, verify every file and update all readers before releasing a device copy. Stop acquisition when room cannot be recovered safely.

The archive lives at `pipeline/recording/data`. The recorder, dashboard, attendance recovery and Passage review share that owner path, and normal Jetson sync protects it from deletion. Each session contains:

- `manifest.json`: session summary, selected settings and source/model records.
- `timing.jsonl`: wall time, source time and media frame alignment.
- `samples.jsonl`: saved detector, tracker, pose, PAD and identity observations.
- Paired camera videos: pixels.

Do not add another recording database or reconstruct time from filenames when source timing exists. Do not copy current settings into old missing metadata. Attendance persists independently of footage deletion. Catalog and calendar caches are derived data.

Fragmented MP4 commits about one second at a time. Interrupted-session recovery keeps only the prefix present in both videos, samples and timing. A final unfinished fragment can be lost. Exact frame review uses the timing index; approximate encoded-video seeking must not replace it silently.

`recording/timing.py` owns parsed timing and sample lookup. Review backfill and attendance recovery build one sample-time lookup per file, then use it for each saved sample. The viewer caches that index using file size and modification time. Seeking still uses the nearest source observation, with encoded order breaking ties and unsaved video tails excluded.

Paired recording frames retain capture timestamps, dispatch IDs and measured
camera skew. A shared dispatch is not hardware-synchronized exposure. Transfers
keep these source records unchanged; laptop download time is not capture time.
Playback and Passage review use the same timing reader. Neither browser arrival
order nor encoded FPS replaces source timing.

The Jetson owns recorded wall time. Keep its `Asia/Phnom_Penh` timezone and operating-system NTP. Attendance and recording day boundaries are explicitly the campus day at UTC+07:00, so Python, SQLite queries and browsers in other timezones resolve the same date. Monotonic source timing preserves media order across clock corrections. Attendance opens footage only when its exact timestamp remains covered; a nearby clip is not a substitute.

`attendance/store.py:read_attendance_day` owns the resolved day query. It reads journal and recording evidence and applies journal precedence without resolving optional footage for every observation. A missing archive does not erase journal history; incomplete or unavailable sources remain explicit.

`attendance/store.py:read_attendance_journal_day` owns the cheaper primary-
evidence view for read-only stakeholder traffic. It reads the indexed SQLite
journal and confirmed manual corrections only; it deliberately does not scan the
recording archive. Both dashboard profiles resolve one exact retained recording
only when a viewer opens that moment, so ordinary attendance page loads cannot
turn into archive-wide footage-link work.

The recording day catalog and attendance calendar reuse cached manifests on
ordinary dashboard polls. Once per minute, when requested, they recheck file
fingerprints so separate review-summary backfills cannot remain stale forever.
Library-owned operator corrections still invalidate caches immediately.

Recording review summaries do not maintain a second generic unknown-track
attendance projection. The Unnamed attendance view contains only confirmed
Passage crossings that still have no identity after automatic endpoint
resolution and operator corrections. The recording library deduplicates the
same stable Passage event across background/context/event copies and links the
best retained footage. The dashboard recording calendar uses unioned saved
coverage seconds from the same manifest index; overlapping retention classes
are not double-counted.

Manual passage identity corrections also belong to the attendance journal. The recording browser writes one correction keyed by the stable passage event ID and applies it when reading recording or attendance evidence. A confirmed correction keeps enough passage facts to remain useful after footage retention removes the clip. Unconfirmed passages stay review-only and do not become attendance. Recording manifests keep the original automatic evidence; new operator edits are not copied across event/context manifests.

The [storage measurement](../jetson/receipts/recording-storage-20261008.json) found about 165 GiB of closed recordings, 93% video. Retained background from the prior 24 hours occupied about 22 GiB. Historical background averaged about 20.8 MiB per recorded minute and events 83.3 MiB/minute; these mixed-scene retained figures are not a live write-rate guarantee. Measure encoder cost and useful visual detail before reducing coverage or adding quotas. Metadata-only cleanup cannot address the main cost. Keep enough working space above the reserve for a complete benchmark; duplicate cleanup is temporary relief.

[Codec trials](../jetson/receipts/recording-codec-20261008.json) use the production fragmented writer. H.264 ultrafast CRF28 reduced isolated current-size event encoding CPU about 16%, with about equal paired bytes and lower pixel PSNR. Both codecs recovered matching camera/sample/timing prefixes at 2 and 15 FPS; H.264 lost more unfinished frames in the 2-FPS check. Small-person regions had more pixel error. Keep MPEG-4 Q3; these re-encoded samples do not establish native quality or whole-device gains. Two complete source sessions are SHA-256 verified on the laptop under `recording/data`; the receipt owns their hashes. Preserve these reference inputs.

The recorder checks current free space with each status poll. Below the 24-GiB floor, recording pauses. One selected 3-GiB working allowance puts the early cleanup trigger at 25.5 GiB and the refill target at 27 GiB. Cleanup uses the existing worker and evidence order; unreadable free space stops deletion. Valid review claims are checked again before deletion, and recent research audits yield only below the hard floor. A measured 15.5-minute background window wrote about 24.4 MiB/minute; this is one quiet low-light scene, not a peak guarantee. See [working-space evidence](../jetson/receipts/recording-working-space-20261008.json). This allowance provides about an hour at that rate before early cleanup, while cleanup took about five seconds. Watch noisier or continuous-event scenes; refill failures and protected data remain visible rather than being silently discarded.

The [longer event check](../jetson/receipts/recording-long-load-20261008.json) completed 100 enrollment images and 2,526 saved pairs, with zero drops or failed sessions and restored services. All nine sessions decoded with matching camera, sample, timing and manifest counts. Minimum sampled free space was 26.97 GiB. Peak synthetic event writing was about 234 MiB per wall minute; half the working allowance lasts about 6.6 minutes at that observed rate. Current disk checks wake cleanup before the floor. Keep the allowance and useful event detail; five minutes of synthetic load cannot establish a maximum rate. The first check exposed a shutdown encoder fault, now fixed through the recorder service settings. Its raw evidence is retained and its rebuilt report identifies the failure.

`source_frame_sizes` describes observation geometry. Read actual encoded dimensions from the video. `saved_video_size: null` means the writer did no extra resize after recording IPC; it does not claim native camera resolution.

Memory, temperature, engine failure and camera-ring pressure can suspend recording. Queues and caches stay bounded on the 8 GiB Jetson. Telemetry stores bounded system health, run/config IDs and source frame counters. It stores no people, identities, events or pixels. Sampled health is not exact-frame evidence.

## Dashboard boundary

The dashboard reads engine IPC and resolved attendance/recording APIs. Preview is JPEG-encoded once per camera; multiple viewers reuse those bytes. Screen capture runs only on demand. See [Dashboard](../ui/dashboard/dashboard.md) for transport, overlays, reconnect behavior and the desktop wrapper.

Each stream publishes its latest processed capture time and a latched last-person
detection time. The terminal uses outside detections for display sleep/wake;
brief boxes survive slower status polls without another detector or camera read.

Measure delivered preview rate and gaps while the pipeline runs. Loopback clients measure local encoding and socket work, not external network delivery.

## Timing semantics

Dashboard and benchmark elapsed times include waiting. They are not pure CUDA kernel times. Detector timing can include previously queued conversion; pose borrows the prepared tensor. Compare batch sizes and workload before comparing models.

- `batch_cycle_ms`: scheduler wait plus dispatched work.
- `batch_total_ms`: dispatched work through frame-lease release.
- `batch_model_overlap_ms`: CPU/GPU overlap; overlapping stage times cannot be added to total elapsed time.

Use CUDA events or NVIDIA profilers for a kernel-only question. Do not add device-wide synchronization just to make a dashboard number look cleaner. Resource probes, JSON construction and percentiles stay outside the inference loop; slow memory, power, clock and temperature probes are cached.

Full Python GC can pause the engine for about 116–138 ms; the compute harness
records these collections separately, with their trigger stack. Synchronous
camera, tracker and geometry bindings now borrow typed addresses from arrays
held alive through each call, avoiding cyclic NumPy/ctypes owners. The short
allocation diagnostic fell from 78,625 unreachable objects to 165, with zero
remaining pointer cycles. Two full repeats completed all work with zero recorder
drops and about 26.82 FPS/camera in overload, versus the preceding 26.19 control;
this supports work removal, not a sustained 30 FPS or accuracy claim. Full
collections still took about 120 ms. See [buffer ownership evidence](../jetson/receipts/native-buffer-cycle-removal-20261018.json).

Keep the original GC lifecycle. Broad startup-heap freezing reduced pauses below
12 ms but lost about 3% overload throughput in matched tests; see the
[heap-freeze rejection](../jetson/receipts/startup-heap-freeze-rejected-20261018.json).

Keep CUDA's default host-wait scheduling. Forcing primary-context blocking waits
verified the requested mode but left loaded caller/process CPU and throughput
within the observed controls. The [blocking-wait screen](../jetson/receipts/cuda-blocking-wait-rejected-20261018.json)
did not earn another context-policy path.

The [October 12 appliance repeat](../jetson/receipts/whole-appliance-optimization-20261012.json) reached about 29.83 / 27.16 / 18.49 FPS per camera in normal / busy / overload in a four-phase 15-second screen. It omits the default enrollment-only, enrollment and recovery phases. Native TrackTrack has removed the earlier Python tracker CPU bottleneck. Remaining limits include detector/pose native waits, Camera A decode and event recording; the [host-wait diagnostic](../jetson/receipts/detector-host-wait-detail-20261012.json) separates caller CPU, blocking and runnable delay without proving which driver or lock causes all remaining waits. Use current matched evidence to choose work. Do not trade away source geometry, identity behavior, enrollment, recording or client delivery for a faster synthetic rate.

The complete October 8 device reference also separates the remaining plumbing:
median status-window **batch exposure** was about 2.9/6.1/17.0 ms per pair
in normal/busy/overload, versus roughly 0.09 ms for preview submission and
0.08 ms for recording submission. Asynchronous preview overlays and recording
resize/IPC do not belong in that synchronous submit cost, but recording can
retain native camera leases. Physical camera delivery stayed near 30 FPS while
prepared and processed rates collapsed under load. Improve tracking/recognition
and exposure CPU first; measure lease duration and reader-to-YOLO timing before
any further ring design. The original [multi-lease ring trial](../jetson/receipts/camera-multilease-20261009.json) raised prepared FPS to about 30 in dense phases but hurt busy/overload throughput while Python TrackTrack still dominated CPU, so it was correctly rejected for that runtime. After the accepted native TrackTrack core removed that CPU bottleneck, a bounded five-slot/two-lease design was re-tested and [accepted](../jetson/receipts/camera-multilease-native-20261009.json): the exact-source full workload completed all requested work with zero recording drops; normal/enrollment reached about `30.02/29.77` mean FPS, busy/overload improved from about `22.87/16.64` to `25.27/18.00`, and recovery improved to about `29.36`. Production therefore keeps at most two protected frame leases so one newer frame can prepare while the prior frame is still downstream; do not widen the ring or lease count without new evidence. The benchmark also injects synthetic scenes after
real capture: its `scene_input` stage is benchmark work, not an independent
production decoding cost. Never sum concurrent model stage walls as a batch.

Camera `read_ms` includes sensor wait. Capture process CPU now counts all
native decoder/converter threads and reports the included calling-thread
share per delivered frame. The [camera measurement](../jetson/receipts/camera-total-cpu-20261008.json)
keeps these separate from ring publication and parent resize/pad. A smaller
caller share may only mean work moved to native threads, not saved CPU. The
[matched instrumentation comparison](../jetson/receipts/benchmark-measurement-cost-20261008.json)
found a roughly 2.25 FPS/camera normal-scene tracing cost, while synthetic
texture also changes JPEG encoding demand. Neither permits subtracting CPU
time from raw FPS or bypassing the full loaded workload.

## Validation rules

Use the smallest useful check. Test behavior, buffer release, geometry, retained evidence and service recovery. Broaden checks when a shared interface changes. Ordinary deployment does not require a benchmark score.

A Jetson performance claim needs matching Jetson evidence. [Jetson's compute benchmark](../jetson/jetson.md#compute-benchmark) owns the current reference and measurement rules. The [October 7 repeat](../jetson/receipts/benchmark-repeat-20261007.json) is historical evidence, not the selected runtime baseline. Loaded 30 FPS remains unmet. Report requested and completed work, capture and processed FPS, freshness, memory, power, recording health and measurement limits. Isolated costs cannot be summed and called a complete device workload.

Dashboard hot path measures camera-batch work. Full cycle measures time between
camera dispatches, including fresh-frame waits and bounded recognition/enrollment
work. Background capture, preparation, recording and clients also share device
resources. Hot-path headroom alone is not free CPU/GPU capacity.

Use source-frame model outputs to investigate detection or identity. A screen recording can locate a visible fault but cannot prove detector output. Call a metric recall, false-positive rate or ID-switch rate only when the needed labels exist. Check that historical footage still exists before using an old dataset.
