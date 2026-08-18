# Engineering

This file contains SmartCampus-specific engineering rules that are easy to get wrong and costly to rediscover. It is not a general development guide.

## One production pipeline

Laptop replay and Jetson production must use the same runtime implementation under `pipeline/src/smartcampus/`. Do not build a second detector/face stack for previews, demos, or benchmarks.

The canonical production contract is:

- YOLO `yolo26n-pose`, Ultralytics task `pose`, detector max side `640`;
- ByteTrack config at `pipeline/config/bytetrack_live.yaml`;
- YOLO pose-keypoint face cropping for live recognition;
- AdaFace IR101 WebFace12M RGB-v1 embeddings;
- SCRFD at `320x320` only for guided enrollment, not the live recognition path;
- Checkpoint-bound TensorRT `.engine` artifacts accelerate YOLO and AdaFace on Jetson; portable `.pt` files remain the source of truth and the model, preprocessing, and identity namespace stay unchanged.

`pipeline/src/smartcampus/pipeline_contract.py` is the machine-checkable source of truth:

```powershell
.\dev.ps1 pipeline check
```

Experiments may override the contract only explicitly and must identify themselves as experiments. Archived tools are not production starting points.

## Runtime ownership

The production engine is the only owner of physical cameras and inference models. It owns camera capture, YOLO/ByteTrack, pose face cropping, AdaFace, guided-enrollment SCRFD, identity state, hosted enrollment processing, doorway state, and preview/status publication.

The kiosk and operator applications are IPC clients. They must not instantiate cameras, Torch, ONNX Runtime, Ultralytics, SCRFD, or AdaFace independently.

Hosted enrollment also uses the engine's existing SCRFD/AdaFace owner through bounded low-priority work rather than creating another GPU owner.

Time-based passage state must advance on normal engine cycles even when no new motion evidence is emitted. Pending handoffs have a TTL; tying expiry only to future motion evidence can leave quiet-doorway state stale indefinitely and can hold downstream event recording open. Automatic event recording therefore also uses bounded 5-minute MP4 chunks inside one logical event group rather than one unbounded active file.

Automatic recording follows the same ownership rule: `smartcampus-recorder.service` consumes only preview/status IPC and must never become a camera, model, or GPU owner. Treat recording compute as reclaimable slack rather than reserved capacity: use scheduler/resource limits and pipeline-health load shedding, not CPU affinity. The Jetson-specific codec and service limits are qualified and documented in `jetson/jetson.md`.

The qualified shared preview remains one engine-owned annotated BGR frame per camera at `960x540`, rate-limited to `10 FPS`, then fanned out through latest-only IPC to operator, kiosk, and recorder. A live 2026-08-18 sweep found no proportional publication gain at configured 15/20 FPS; `1280x720` raised preview p50 from about `3 ms` to `47 ms`, and `1920x1080` offered no kiosk benefit while increasing IPC/client cost. Do not expose camera-ring slots directly to UI clients: that would add cross-process leases to the capture backpressure boundary and separate overlay synchronization.

## Configuration boundaries

- `config.json` is the tracked portable production configuration.
- `.codex/jetson_production_config.json` is generated and ignored; it owns Jetson TensorRT paths and physical camera calibration.
- `.codex/jetson.env` is ignored laptop-side device/SSH configuration.

Do not copy machine-specific `.codex` or environment state into tracked files or deployment payloads.

## Recognition and enrollment invariants

AdaFace embeddings are tied to the checkpoint and preprocessing contract. The active production namespace is WebFace12M RGB-v1; old BGR or different-checkpoint vectors must not be mixed into it.

Enrollment source images and hashes are the durable source material. Embeddings/templates are derived data and should be rebuilt from verified source media when the checkpoint, color processing, alignment, or embedding contract changes.

A failed enrollment update must not destroy the previous usable identity. Research enrollment/evaluation may produce reports but must not silently mutate the active production identity registry.

## Replay and entry evaluation

Use the production implementation for recorded-video evaluation:

```powershell
.\dev.ps1 pipeline replay ...
.\dev.ps1 pipeline profile ...
.\dev.ps1 pipeline enrollment ...
```

For doorway work:

```powershell
.\dev.ps1 entry record ...
.\dev.ps1 entry evaluate ...
.\dev.ps1 entry raw ...
.\dev.ps1 entry calibrate ...
.\dev.ps1 entry inspect ...
```

Dual-camera recordings contain capture timing metadata. Use that mapping when aligning streams; do not assume equal media timestamps or frame indices across independent cameras.

Performance or recognition claims require the relevant replay/physical benchmark. Unit tests alone do not establish throughput or recognition quality.

## Evaluated alternatives

### PersonViT-assisted occlusion recovery

The August 14, 2026 SOMA-R investigation did not validate a production replacement for ByteTrack. No reproducible SOMA-R association implementation was public, so the controlled experiment used the released [PersonViT-S/16 S-ain-aug ONNX encoder](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/502_PersonViT) inside BoT-SORT while keeping canonical YOLO detections and the SCRFD/AdaFace identity path unchanged. This is a reconstruction of the appearance-assisted idea, not SOMA-R.

On the Jetson, forced detector gaps recovered the original track after `0.5 s` but not after `1`, `2`, or `5 s`, exactly like ByteTrack and the standard BoT-SORT control. In the full production replay, ByteTrack delivered `39.13` pairs/s with `35.11 ms` cycle p95; the PersonViT sidecar delivered `28.64` pairs/s with `48.14 ms` cycle p95 and used about `131 MiB` more RSS. Keep ByteTrack as production.

The evidence is deliberately bounded: the recording had one visible person and forced empty detections are only an occlusion proxy. Do not rerun or propose this approach based on single-person continuity. Reconsider it only when either a reproducible SOMA-R tracker is published or a held-out, labeled multi-person doorway set can reject false merges, wrong-body AdaFace transfer, and duplicate/missed passage events. Any candidate must improve recovery beyond `0.5 s` while still satisfying the existing Jetson throughput and resource gates; one wrong-body identity transfer is a rejection.

The reusable harness is `pipeline/evaluation/appearance_recovery.py`; exact benchmark tracker configurations live under `pipeline/config/experiments/appearance_recovery/`. Generated reports, recorded detections, and the `86.65 MB` PersonViT model remain ignored under `output/`. The tested model SHA256 is `2349528f4c97d519a80f99ff4d8950993de7f2e37801d4c3bc8a445448b37d23`. The surrounding repositories use Apache-2.0, but the downloaded model archive contains no separate license notice; confirm redistribution terms before shipping the model.

### Jetson runtime baseline and improvement gates

The 2026-08-15 Jetson qualification is the current performance baseline; reuse it before repeating an optimization experiment. The five-minute live soak passed with median `58` combined camera FPS, median paired rate `28.684/s` against the `29.4/s` target, minimum available memory `1,408.6 MiB`, engine RSS growth below `3 MiB`, maximum temperature `59.8 °C`, and zero service/camera/ring-buffer failures. Two identical controlled production replays processed `1,095` timed pairs at `39.312–39.816` pipeline pairs/s with cycle p50 about `25 ms`, p95 `34.54–34.90 ms`, and p99 up to `48.79 ms`; both narrowly miss the strict p95 gate of `33.5 ms` and are not multi-person identity benchmarks.

The replay profile now exposes the slowest full-pair records and a separate `slowest_pipeline_pairs` list with read, detector, tracking, recognition, per-stream SCRFD/quality, and unattributed pipeline timings. Use the pipeline-sorted list for the p95 cycle gate; full-pair records also include file-decode/read time. In the repeated run, `56/1,095` pairs exceeded `33.5 ms`; the `15` face-candidate pairs reached about `50–57 ms`, while many of the remaining over-gate pairs spent `10–18 ms` in per-stream SCRFD/quality preparation and only about `0.1 ms` unattributed. Do not change model thresholds, tracker settings, model resolution, face cadence, or GPU clocks based on the p95 miss alone. The current nighttime readings (`13.8` inside luma versus target `95`; `40.8` outside versus target `225`, with exposure/low-light limits reached) require camera/lighting calibration before any ML change. The replay had only one visible person, peak face batch `1`, and no overlap; false merges, identity switches, and multi-person scaling remain unproven.

Keep the Jetson reports with the device run: `output/jetson_investigation_20260815/comparison.json` and `output/jetson_investigation_20260815_soak.json`. Requalify after changes to camera/exposure configuration, detector/tracker/recognition code or models, Jetson power/clock policy, or when refreshing the baseline after an extended operational interval.

### 2026-08-18 Jetson optimization ledger

Use this section before starting another performance pass. Record every material experiment here with its workload, measured result, and disposition; a plausible optimization that lost on-device is a useful result and must not be rediscovered by trial and error.

The first 2026-08-18 controlled real-video baseline on `doorway_session2_20260730_174838` completed `570` timed pairs at `40.143` pipeline pairs/s with cycle p95 `26.201 ms`. After the retained off-critical-path detector-frame preparation change, the same workload measured about `60.305` pipeline pairs/s and `19.127 ms` cycle p95 with SCRFD. It still had a median of one tracked person, peak face batch `1`, and only four timed face-candidate pairs, so use the newer number as the low-contention performance baseline but not as a crowded-scene capacity result.

A benchmark-only crowded replay was constructed from real face-bearing doorway pixels to exercise production compute without claiming recognition accuracy. The initial pre-optimization two-face workload sustained a cycle p95 of about `69.549 ms`; the four-face workload reached about `104.161 ms`. In that initial four-face case, YOLO pre/infer/post remained about `22 ms`, while four serial SCRFD candidate checks consumed about `50–55 ms` and AdaFace batch-4 consumed about `18–21 ms`. After the retained detector-preparation and SCRFD-FP16 changes, the controlled four-face SCRFD run reached `84.79 ms` cycle p95 and `12.203` pairs/s. The scaling bottleneck is still repeated SCRFD, not AdaFace batching or the YOLO TensorRT kernel. Keep the synthetic clips/report under `/tmp/smartcampus-crowd-stress` only as capacity evidence; they duplicate one real subject and are not an identity-quality dataset.

AdaFace TensorRT batching on the Jetson is already effective. Fresh-process measurements on a real aligned face produced batch p50 of `12.54 ms` for one face, `14.59 ms` for two, and `20.79 ms` for four, corresponding to about `12.54`, `7.29`, and `5.20 ms/face`. Do not replace batching with per-face forwards. Any future AdaFace optimization must beat the total batch latency while preserving embedding parity.

SCRFD TensorRT-EP FP16 is a qualified performance keeper. A controlled 120-pair four-face saturation A/B changed only the ONNX Runtime TensorRT provider precision/cache. FP32 (`smartcampus_scrfd_fp32_mem256_v2`) measured SCRFD `49.06 ms` p50 / `50.49 ms` p95 for four candidates, cycle `93.37 / 95.56 ms`, and `10.683` pipeline pairs/s. FP16 (`smartcampus_scrfd_fp16_mem256_v1`, `trt_fp16_enable=True`) measured SCRFD `37.22 / 38.76 ms`, cycle `81.55 / 84.79 ms`, and `12.203` pairs/s: about `24%` lower SCRFD latency, `11–13%` lower saturated cycle latency, and `14%` higher saturated throughput. YOLO, quality-gate, and AdaFace timings remained effectively unchanged; both runs produced exactly `480` identity candidate scores. Mean identity decision score was `0.742702` FP16 versus `0.742710` FP32, and mean face-quality score was `0.920039` versus `0.919911`, so no material score shift was observed on this controlled workload. Keep FP16; do not restore the older FP32 cache for production performance.

The pose-derived face path was qualified as the live recognition path on 2026-08-18. On the four-face saturation workload, pure pose reduced cycle p95 from the old SCRFD baseline of about `104.161 ms` to `52.950 ms`; the then-candidate pose-first hybrid measured `54.575 ms`. Both still exercised batch-4 AdaFace. Real session-4 comparison produced `106` shared SCRFD/pose observations, quality agreement on `102/106`, SCRFD identity acceptance `104/106`, pose acceptance `106/106`, and median embedding cosine `0.955`. Independent session 2 produced `179` shared observations, SCRFD acceptance `177/179`, pose acceptance `178/179`, and median embedding cosine `0.949`. This establishes strong genuine-match evidence and a large compute win, but the recorded set still contains one enrolled identity and does not establish multi-identity impostor behavior.

Do not reuse the 2026-08-18 session-4 linear pose-landmark calibration as a production candidate. Its held-out session-4 landmark residual improved from median `0.106` to `0.060` SCRFD-eye-span units, but applying that calibration to independent session 2 made the actual embedding agreement materially worse: median SCRFD↔pose cosine fell from `0.949` to `0.897`, mean cosine from `0.926` to `0.886`, and mean identity match score from `0.721` to `0.698`. The accepted-count happened to remain `178/179`, but that does not rescue a cross-session representation regression. Prefer the direct pose geometry unless a future calibration is trained and validated across genuinely independent cameras/sessions/identities.

YOLO TensorRT itself does not look like the primary optimization target. The earlier 608-side crowded and normal replay records repeatedly showed about `6.6–7.1 ms` inference for the two-camera batch, with roughly `10.8–11.1 ms` preprocessing and commonly `4–8 ms` postprocessing around it. A direct engine-floor probe at the qualified 816 MHz GPU / 3199 MHz EMC state fed a pre-normalized FP16 CUDA tensor of shape `2x3x352x608` directly into Ultralytics `AutoBackend`; across 200 iterations it measured `6.462 ms` CUDA-event p50 / `6.494 ms` p95 and `6.519 / 6.555 ms` host-wall p50/p95. Replay inference near `6.68 ms` was therefore only about `0.2 ms` above that direct engine floor. Do not infer a multi-millisecond TensorRT-kernel opportunity from the move to 640 without a new direct probe.

Keep YOLO at detector max side `640`. An older matched 585-pair replay slightly favored `608`: `61.145` versus `59.463` pipeline pairs/s, `17.114` versus `17.586 ms` cycle p95, and `924/866` detector-positive/tracked frames versus `919/858`. The installed far-seat view is the deciding workload, however: live operator review found materially steadier acquisition at `640`, while a 30-second live window retained `28.367` paired batches/s, `20.763 ms` cycle p50, and `30.979 ms` p95. The production replay resolver was corrected during the earlier test: `--face-path production` uses the exact deployed `pose` mode instead of translating every non-SCRFD mode to the retired hybrid path. Production config rejects SCRFD and hybrid live modes; those paths remain evaluation controls only, and SCRFD remains active only for guided enrollment.

An isolated test that pre-letterboxed both 1080p frames to `352x608` before `model.predict()` reduced Ultralytics preprocessing from about `14.60 ms` to `4.29 ms` and wall time from `37.55 ms` to `28.16 ms` for that probe. Two-thread letterboxing reduced the standalone median from about `8.79 ms` sequential to `5.14 ms` parallel. This became a retained architecture change: the two capture workers now prepare detector frames concurrently before batch dispatch, and boxes/keypoints are restored to original coordinates. Current real session-2 replay improved from the earlier ~`26.2 ms` cycle p95 / `40.1` pairs/s baseline to about `19.1 ms` / `60.3` pairs/s with SCRFD, while live cameras still deliver about `30` unique FPS with zero repeats/replacements. Detector preparation is about `4.5–4.7 ms` p50 per camera but is overlapped off the inference critical path.

Do not retry the naive prebuilt Torch-tensor input path as an optimization. Although it cut Ultralytics-reported preprocessing to about `1.37 ms`, the same isolated probe regressed wall time to about `33.10 ms` because postprocessing rose to about `13.00 ms` versus about `6.45 ms` for pre-letterboxed NumPy input. Revisit only if the Results/postprocess path is bypassed or replaced and parity is tested end-to-end.

Do not set the production engine's global OpenCV thread count to `1` based only on the isolated resize microbenchmark. With two synthetic concurrent 1080p→608 detector preparations, OpenCV's default six-thread setting measured `6.59 ms` median / `8.06 ms` p95 while `cv2.setNumThreads(1)` measured `4.40 / 4.80 ms`. However, applying that setting only to the live engine process did not improve the real capture-worker metric or total CPU: detector preparation remained about `4.46–4.67 ms` p50 and `6.79–7.16 ms` p95, engine CPU stayed about `75%`, and both streams still processed about `29.1 FPS`. The change was reverted. Treat this as a microbenchmark-only effect unless a future whole-pipeline A/B demonstrates a live win.

Memory pressure is a real Jetson constraint. The live engine has been observed around `3.6–3.7 GiB` RSS, with two camera child processes around `0.45–0.48 GiB` RSS each and approximately `1 GiB` of compressed zram swap in use on the 8 GiB system. Back-to-back fresh benchmark owners reproduced `NvMapMemAlloc` failures, AdaFace TensorRT stream allocation OOM, and a PyTorch CUDA allocator/NVML assertion; a clean isolated sustained replay succeeded. Standalone `trtexec` also aborts in TensorRT plugin/LLVM startup with `LLVM ERROR: out of memory` even after the engine is stopped and a five-second reclaim settle is used, so do not use `trtexec` failure as evidence that the 10 MiB YOLO engine cannot run; the direct `AutoBackend` floor probe above is the valid low-overhead measurement on this image. Treat allocator/startup failures as system-pressure evidence, not proof that the models themselves cannot fit, and do not hide them with periodic `empty_cache()` or GC in the frame loop.

TensorRT warns that the current `yolo26n-pose.engine` was serialized on a non-identical GPU model; NVIDIA documents that same-compute-capability/non-identical-device plans can lose performance or fail. The source `.pt`, Ultralytics version (`8.4.87`), TensorRT version (`10.3.0`), export metadata (dynamic FP16, batch 2, imgsz 800), and current runtime all match. A supervised exact-Orin rebuild was completed on 2026-08-18 while holding the validated 816 MHz GPU / 3199 MHz EMC profile for the entire TensorRT tactic search. It did **not** provide a meaningful speed win: direct `2x3x352x608` backend timing was `6.449 ms` GPU p50 / `6.497 ms` p95 for the existing engine versus `6.435 / 6.586 ms` for the exact-device rebuild. The rebuilt execution context allocated about `171 MiB` versus `174 MiB`, but that ~3 MiB reduction does not justify replacing a qualified production engine without an output-parity campaign. Keep the current engine; do not repeat the expensive exact-device rebuild for performance alone. The first bounded-SSH rebuild attempt that orphaned its builder is also rejected as a procedure; long TensorRT builds must use a supervised long-running session with cleanup ownership.

The profiling harness now includes a Jetson-only `3 s` CUDA/unified-memory reclaim settle after stopping the live engine and after every fresh replay subprocess. This addresses the reproduced failure mode where process exit preceded NvMap/CUDA reclamation and the next TensorRT/AdaFace owner failed during initialization. A stopped-engine device recovered to about `4.8 GiB` available RAM after the settle and isolated replays succeeded. This delay is benchmark-only; never add it to the production frame loop.

The 2026-08-18 appliance audit found the intended validated compute clocks already active: NVIDIA 25 W mode, all six CPUs online with `performance` governors at `1.344 GHz` during the audit, GPU pinned to `816 MHz`, EMC at `3199 MHz`, and nvfancontrol active. Do not raise the GPU to `918 MHz`; the existing qualification explicitly rejects that ceiling. The remaining system-level optimization target is background load and memory pressure, not an unvalidated overclock. At audit time GNOME Shell/Xorg, the physical kiosk, the independent operator Xvfb/XFWM stack, automatic recorder, PackageKit, fwupd, Docker/containerd, Bluetooth, ModemManager, Avahi, and other desktop defaults were all resident. Remove or disable a service only after confirming it is outside the required appliance roles (pipeline, physical kiosk, SSH/Tailscale, and explicitly retained recording/operator functions), and benchmark the before/after live stack rather than assuming RSS savings translate to pipeline latency.

A dedicated-appliance service trim was qualified and applied on 2026-08-18. The device had no Docker containers, no paired Bluetooth devices, no modem, and no configured printers; Avahi was only browsing unrelated LAN services. A temporary stop of Docker/containerd, Bluetooth, ModemManager, Avahi, PackageKit, fwupd, and power-profiles-daemon left the production engine, kiosk, operator, recorder, telemetry, OpenSSH, Tailscale, and NetworkManager healthy, kept the validated 25 W / 816 MHz GPU / 3199 MHz EMC state unchanged, and retained about `29` processed FPS with `~30` unique capture FPS on both streams. Available RAM increased by roughly `180 MiB` immediately and zram use fell from about `1.0 GiB` to `0.83 GiB`. The proven-unused set is therefore disabled persistently: `docker.service`, `docker.socket`, `containerd.service`, `bluetooth.service`, `ModemManager.service`, `avahi-daemon.service`, `avahi-daemon.socket`, and `power-profiles-daemon.service`; `packagekit.service` and `fwupd.service` are masked to prevent on-demand activation. Do not extend this list to GDM/Xorg, the physical kiosk, operator stack, recorder, NetworkManager, SSH, or Tailscale without a separate live A/B proving that their appliance role is unnecessary. If one of the disabled capabilities becomes intentionally required later, re-enable that service explicitly rather than undoing unrelated performance settings.

Automatic-recorder retention maintenance was also a measurable background contention source. On 2026-08-18 the local recording root contained about `2,611` session directories, `10,444` files, and `18 GiB`; the recorder was walking this tree every `60 s`, and `RecordingRetention.enforce()` then walked the surviving sessions a second time through `snapshot()`. A short-window CPU sample caught the low-priority recorder spiking to about `85%` of one core during maintenance even when the recorder had previously been suspended. With the recorder stopped, the unchanged tree took `1.814 s` for one retention pass. The retained implementation sizes every session once, derives the post-enforcement snapshot from that same scan, and changes the default audit cadence to `300 s` (`SMARTCAMPUS_RECORDING_RETENTION_CHECK_SECONDS`, minimum `30 s`); budgets, deletion ordering, minimum-free-space behavior, and active-session protection are unchanged. The same tree then measured `0.976 s`, a `46%` reduction per audit and roughly a `90%` reduction in average full-tree maintenance frequency/cost combined. Keep this implementation; do not restore one-minute double scans unless disk-safety requirements materially change.

The earlier conclusion that pose keypoints were intrinsically too unavailable for recognition is superseded, not erased. In the old liveness evaluation, `652` frames had high-quality accepted SCRFD evidence without equivalent pose evidence, but about `325` were rejected by the old nose-offset gate and `262` by calibration-disagreement gating; only about `19` were genuine low-confidence eye/nose failures. A new every-native-frame run across 12 liveness videos evaluated `7,334` YOLO calls and `7,690` person detections. SCRFD produced `3,255` high-quality target-accepted observations; direct pose produced `3,581`, with `3,070` shared, `511` pose-only, and `185` SCRFD-only. Pose candidate preparation was about `2.08 ms` p50 versus `10.49 ms` for SCRFD. These are strong positive genuine-match crop results for the one enrolled identity (`Phanith`), not multi-identity false-accept qualification; do not claim equal impostor rejection from them. The paired harness also executes both paths together, so its aggregate AdaFace timings are not standalone production capacity evidence.

The safety-biased production pose gates are keypoint confidence `0.45`, eye span/person width `0.025`, and raw nose offset/eye span `0.58`, with no learned calibration or calibration-disagreement gate. An offline sweep over stored raw keypoints retained `3,420` identity-usable pose observations, including `359` pose-only and `194` SCRFD-only, while attempting pose on about `65%` of person detections. Loosening the nose gate to `0.75` or unlimited recovered only about 24 additional useful pose observations at confidence `0.45`; lowering confidence or eye-span gates admitted substantially more weak geometry for little useful recognition gain. The `194` SCRFD-only observations were per-frame disagreements, not track outcomes: `139` had usable pose geometry/quality but a weak pose identity score, `28` failed keypoint confidence, `26` failed pose quality, and only one lacked a pose candidate. They do not by themselves justify a resident live fallback because recognition needs two strong observations per track, not success on every frame.

A fresh outcome-level ablation on 2026-08-18 used the current code, `.45/.025/.58` gates, native 30 FPS replay, production face cadence, two-hit locking, and the global one-attempt scheduler. Across 570 timed pairs from session 2, hybrid invoked SCRFD `12` times but pure pose and hybrid accepted the same `3/3` target tracks at the exact same pair indices and scores, with `231` accepted target snapshots each; cycle p95 was `17.310 ms` pose versus `17.546 ms` hybrid. Across 570 timed pairs from session 4, hybrid invoked SCRFD `18` times but both accepted the same `2/2` tracks at the exact same pair indices and scores, with `120` accepted snapshots each; cycle p95 was `17.292 ms` pose versus `18.978 ms` hybrid. On the retained evidence, all `30` recovery calls were outcome-neutral work. Production recognition therefore uses pure pose. SCRFD remains only for guided enrollment, whose five-point alignment contract is separate from live track locking.

Removing the duplicate YOLO box GPU-to-CPU decode before ByteTrack is a small retained win. On four-face saturation it reduced tracker-call p50 from `20.560` to `19.876 ms`, pose decode from `1.102` to `0.701 ms`, cycle p95 from `84.790` to `83.370 ms`, and raised throughput from `12.203` to `12.370` pairs/s. It is not the main capacity change, but it removes avoidable synchronization without changing detections.

The production-cadence crowded benchmark is empirical rather than inferred. With four sustained unlocked faces, `face_check_interval=3`, 180 timed pairs, and qualified 816 MHz GPU / 3199 MHz EMC clocks, optimized SCRFD sustained `24.608` pairs/s with `81.376 ms` cycle p95. Unbounded direct pose-first processing sustained `32.778` pairs/s, but still had `50.620 ms` cycle p95. A global one-attempt scheduler, rotating fairly across both cameras and then across each stream's unlocked tracks, bounded the same pose workload to face batch `1`, sustained `29.713` pairs/s, and reduced cycle p95 to `34.252 ms`. This is close to, but not a claim of a hard sub-33.3 ms deadline. With the normal two-strong-hit lock policy, four synthetic tracks locked on post-reset cycles 5–8 (about `167–267 ms` at 30 Hz); the 60-pair run then measured `45.678` pairs/s overall and `33.025 ms` cycle p95 because identity work stopped after lock. The one-attempt scheduler is the retained stopping point: it removes the linear crowded spike with a small, explicit identity-delay tradeoff. Do not introduce asynchronous CUDA/model work unless a future real deployment proves this bounded synchronous result insufficient.

Disagreement images from `face_paths.py` now spend their bounded example budget only where `SCRFD identity_usable != pose identity_usable`. Raw face-found or quality-only differences are still counted diagnostically but no longer crowd out the aligned AdaFace inputs that explain a recognition outcome. Future SCRFD-teacher work should optimize held-out identity acceptance, genuine similarity, impostor margin, and crop quality—not landmark residual. The failed calibration above is the concrete warning: it improved the proxy while degrading the downstream representation.

| Stage | Current reference | Remaining practical headroom | Priority |
|---|---:|---|---|
| Camera capture | about `30` unique FPS/camera | essentially at device target | monitor |
| Detector-frame preparation | `4.5–4.7 ms`/camera, overlapped in capture workers | small | low |
| YOLO TensorRT kernel | about `6.45 ms` for batch 2 | about `0.2 ms` to measured floor | very low |
| YOLO postprocess/decode/tracking | tracker call about `19.9 ms` total in crowd stress | a few possible milliseconds; parity-sensitive | low |
| Pose candidate | about `2.08 ms`/person | small geometry/alignment tuning only | low |
| SCRFD | about `9–10 ms`/person FP16 | excluded from live recognition; retained for guided enrollment | enrollment only |
| AdaFace | B1 `12.54`, B2 `14.59`, B4 `20.79 ms` p50 | input/copy micro-optimization is unproven | low |
| Registry matching | negligible beside models | none material | very low |
| Recognition scheduling | bounded p95 `34.25 ms`, four locks in `167–267 ms` | async only if real evidence requires it | monitor |
| Recorder/services | retention `0.976 s` every `300 s`; unused services trimmed | role-dependent | monitor |
| Memory | engine about `3.1–3.7 GiB` RSS; zram pressure present | avoid duplicate owners; no frame-loop GC | high-risk monitor |

Final pose qualification is three-dimensional: throughput, tail latency, and identity quality must each be reported. A throughput win does not erase a latency spike, and positive evidence for one enrolled identity does not establish impostor behavior. Preserve the current two-hit lock policy. Reintroduce live SCRFD recovery only if independently labeled multi-identity/camera/session data proves it changes correct track locks or passage outcomes—not because it finds additional faces or wins isolated frames.

Commit `eec080a` was deployed to the live Jetson with the then-current hybrid path, the gates above, and `max_face_attempts_per_batch=1`. Two consecutive six-minute cold-recorder soak windows crossed the `300 s` retention boundary with stable engine RSS (about `+1.2 MiB` then `+0.8 MiB`), `57 camera frames/s` median across the two streams (about `28.5` paired batches/s), no PID/restart/camera/ring/runtime/OC3 changes, TensorRT active for YOLO and AdaFace, maximum temperature `55.4 °C`, and about `1.8 GiB` available memory. Those windows correctly failed the recorder service-growth gate while its `mp4v` writer/allocator rose from about `72` to `227 MiB`. A third three-minute window starting from the established writer state passed every gate: `57 camera frames/s` median, final pair rate `28.47` against the `29.4` target, engine growth `0.25 MiB`, recorder growth `27.9 MiB`, and no failures. Post-soak recorder memory settled at its systemd `MemoryHigh` (`~256 MiB`, `MemoryMax=320 MiB`) with zero restarts and healthy event writing. Treat the cold ramp as bounded codec/writer allocation, but keep monitoring the hard cgroup limit; growth beyond this plateau or a recorder restart is a regression.

## Validation and deployment

Use the root harness rather than depending on remembered internal paths:

```powershell
.\dev.ps1 doctor
.\dev.ps1 test
pnpm --dir web exec tsc --noEmit
pnpm --dir web test
pnpm --dir web build
```

For Jetson-impacting work, verify the real device:

```powershell
.\dev.ps1 jetson deploy
.\dev.ps1 jetson health
```

`jetson deploy` intentionally has one deterministic path: sync source, regenerate production config, refresh service launchers, run smoke/acceleration/camera checks, wait for the engine to become ready, and reload the desktop clients. Device-local model artifacts and credentials are not part of the normal source payload.

Vercel production deploys normally come from pushing tested `main` through the GitHub integration. Do not run a manual Vercel production deploy during the normal workflow. Deploy Convex separately only when Convex production functions or schema changed. Hosted pilot enrollment also requires `PILOT_ACCESS_CODE` in the Convex environment; it must never be a `VITE_*` client variable.

See [`../jetson/jetson.md`](../jetson/jetson.md) for device operations and recovery. See [`cameras.md`](cameras.md) for all physical camera, exposure, and calibration knowledge.

## Repository hygiene

The tracked tree is domain-first. Do not recreate generic root `src/`, `tools/`, `models/`, or `configs/` directories. Historical code belongs in the owning domain's `archive/` directory.

Generated outputs, local recordings, runtime state, private environment files, and large local face checkpoints stay ignored. Keep one tracked project `AGENTS.md` at the repository root.
