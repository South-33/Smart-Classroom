# SmartCampus2 - Doorway Identity Pipeline

A real-time camera-based doorway tracking system for campus environments. It detects people, tracks identities across frames, flags presentation-attack signals, and emits structured entry/exit events.

---

## Current Stack

| Layer | Component | Notes |
|---|---|---|
| **Person detector** | YOLO26s (Ultralytics) | Primary detector family |
| **Tracker** | ByteTrack | Explicit `predict -> BYTETracker.update` path with `configs/bytetrack_live.yaml` |
| **Face detector** | SCRFD (InsightFace) | Part of AdaFace backend; CUDA first, CPU fallback; aligned 112x112 crop |
| **Face recognizer** | AdaFace IR101 (ResNet100) | Quality-adaptive ArcFace; auto-downloads `adaface_ir101_ms1mv2.pt` |
| **Anti-spoofing (PAD)** | MiniFASNetV2-SE (FaceNox) | Disabled by default for live doorway runs; benchmark/telemetry-only until local fixtures prove it reliable enough |
| **Embedding variance** | Built-in passive gate | Catches static-photo attacks without a second model |
| **Identity store** | Brute-force cosine matching | Per-backend embedding isolation |
| **Doorway logic** | 3-zone state machine | `outside -> door -> inside`; per-track history |
| **Primary harness** | PySide6 desktop app | `python -m smartcampus.desktop` |

---

## Pipeline Flow

```text
Frame
  -> YOLO26s -> person bboxes
      -> ByteTrack -> tracked persons                         ~14-25ms detect+track on 1080p live-like clips
          -> (per track, every face_check_interval processed AI observations)
              -> SCRFD -> face bbox + keypoints               CUDA first, CPU fallback
              -> FaceQualityGate                              size/landmarks/profile/blur/exposure/entropy
                 -> BAD CROP -> defer this observation only
              -> PAD anti-spoof check                        optional CPU telemetry/evaluation path
                 -> disabled by default; when enabled, SPOOF/UNCERTAIN records status only unless blocking is explicit
              -> AdaFace IR101 -> 512-d embedding            GPU, batched when 2+ scheduled faces are ready
                 -> skipped only when optional PAD is enabled and antispoof_blocks_identity=true
              -> Embedding variance gate                     CPU, negligible
                 -> SPOOF -> reject
              -> Cosine match against enrolled identities    CPU, negligible for current local enrollment size
                 -> accept / hold / unknown decision
                    -> Doorway state machine -> enter/exit event
```

Identity is decided at **track level**, not frame level: the pipeline accumulates quality-gated face observations across frames before locking a label. Passive CNN PAD is disabled by default because the current local RGB model is too noisy for live doorway decisions. Enable `liveness.antispoof_enabled=true` only for telemetry/evaluation, and set `liveness.antispoof_blocks_identity=true` only for explicit blocking benchmarks.

When PAD is enabled, the check still runs **before** AdaFace so the UI and metrics get a PAD result before identity matching. By default the AdaFace call still runs after a PAD `spoof`/`uncertain` result; blocking mode can skip that GPU work. When multiple tracks in the same frame are scheduled, AdaFace embedding is batched with one face-ID forward pass.

The timings above are deliberately coarse. Recent local harnesses measured the full live-like path at about `16.2ms` average on `phone_indoor_fullbody_walk.MOV` and `22.4ms` average on `phone_backlit_close_walk.MOV`, with `detect_ms` around `13.8-13.9ms` on those clips. Face work is bursty because the default live preset checks faces every third frame; isolated AdaFace IR101 was about `18ms` for one face or one batched multi-face forward pass on the current CUDA setup.

---

## Anti-Spoofing (PAD)

Current default decision:

- Live doorway runs disable passive CNN PAD (`antispoof_enabled=false`)
- Face quality, AdaFace repeated evidence, second-best margin checks, and optional embedding variance remain the primary live safeguards
- FaceNox PAD stays available for local benchmark/telemetry runs, not as a default access-control signal

Optional FaceNox path when explicitly enabled:

- Model: FaceNox `best_model.onnx` float release
- Class order: `index 0 = real/live`, `index 1 = spoof`
- Crop: landmark-guided PAD bbox, square-expand, reflect-pad
- Resize: upstream FaceNox path (`INTER_LANCZOS4` upsample / `INTER_AREA` downsample)
- Input normalization: `/255` only
- Threshold: `live_prob >= 0.55`
- Gray zone: `0.10 <= live_prob < 0.55` returns `uncertain` instead of confirmed `spoof`
- Enforcement: advisory when enabled (`antispoof_blocks_identity=false`), so PAD status is surfaced without blocking AdaFace/matching
- Smoothing: median over 5 frames

Two passive gates run on every face observation before identity matching:

### 1. Anti-Spoof Model (FaceNox MiniFASNetV2-SE)

- Format: ONNX at `data/models/antispoof.onnx`
- Input: `128x128` RGB
- Output: `[real_logit, spoof_logit]`
- Purpose: replay / print / screen attack detection

### 2. Embedding Variance Gate

- Tracks mean pairwise cosine dissimilarity over rolling AdaFace embeddings
- Real faces show natural micro-motion variance
- Static photos stay near-identical frame to frame
- Purpose: catch held printouts and frozen-screen attacks that fool the CNN

Combined, a spoof must fool **both** gates to pass.

### Current measured limits

The FaceNox path is the best measured passive RGB option in this repo so far, but it is not solved and is no longer part of the live default.

What it does well on the local fixture set:

- phone replay
- monitor replay
- frontal real faces under the current SmartCampus crop path

What still fails:

- profile views
- looking down / downward tilt
- some close and dark dim-webcam real frames

Current local benchmark ranking on the local fixture set:

- `FaceNox(smartcampus)` -> `10/15`
- `FaceNox(native)` -> `8/15`
- `CVPR24(full_resnet50)` -> `6/15`
- `CVPR24(face_swin_v2_base)` -> `6/15`
- `MN3(native)` -> `3/15`

FaceNox remains available because it is the best measured local performer so far, not because the alternatives were never tested. It should not be promoted back into the live default without a fresh local fixture run showing acceptable false-reject behavior.

### Fallback auto-download

If `data/models/antispoof.onnx` is missing, the pipeline downloads the float FaceNox release (`best_model.onnx`), not the broken quantized fallback.

### Swapping models

The gate is model-adapter based, not one shared preprocessing path.

Model family is auto-detected from the filename:

- files containing `mn3`, `mobilenetv3`, `kprokofi` -> `MN3Adapter`
- `antispoof.onnx` or filenames with `facenox`, `minifas`, `quantized` -> `FaceNoxAdapter`
- anything else -> `GenericAdapter` using `antispoof_live_index` from config

Enable debug crop/output logging with `"antispoof_debug": true` or `ANTISPOOF_DEBUG=1`. Crops are saved to `output/antispoof_debug/`.

Keep FaceNox PAD on `CPUExecutionProvider` by default. The model is small enough that CPU inference is faster and more stable than the observed CUDA path on this workstation, while SCRFD/AdaFace still use CUDA.

---

## Anti-Spoofing Model Registry

### Active

| Model | Notes | Docs |
|---|---|---|
| **MiniFASNetV2-SE** (FaceNox) | 1.82MB float ONNX; current best local benchmark result; uses landmark-guided PAD boxes plus upstream resize policy | [Repo](https://github.com/facenox/face-antispoof-onnx) · [Release](https://github.com/facenox/face-antispoof-onnx/releases/tag/v1.0.0) |

### Evaluated

| Model | Notes | Docs |
|---|---|---|
| **MN3** (kprokofi MobileNetV3) | Official ONNX evaluated through native crop/preprocess assumptions; poor on the local dim-webcam fixture set (`3/15`) | [Repo](https://github.com/kprokofi/light-weight-face-anti-spoofing) |
| **Silent-FAS MiniFASNetV1SE/V2** (yakhyo) | Public ONNX weights and native BGR/no-normalization runner added to the harness; V1SE lowered live false rejects but false-accepted `2/7` spoof fixtures at the upstream threshold, while V2 needed threshold tuning to be competitive | [Repo](https://github.com/yakhyo/face-anti-spoofing) |
| **CVPR24 full_resnet50** | Official full-frame general-scenario model; export path works, but local webcam-domain result stayed weak (`6/15`) | [Repo](https://github.com/Xianhua-He/cvpr2024-face-anti-spoofing-challenge) |
| **CVPR24 face_swin_v2_base** | Official face-area model; evaluated through native PyTorch/CUDA runner in the benchmark harness; tied `full_resnet50` locally (`6/15`) and still did not beat FaceNox | [Repo](https://github.com/Xianhua-He/cvpr2024-face-anti-spoofing-challenge) |

### Will revisit when weights are available

| Model | Why it looks good | Status |
|---|---|---|
| **CASO-PAD** | CVPR 2025; promising RGB-only single-frame direction | Repo exists but no public weights yet |

### Offline benchmark harness

PAD comparisons are now manifest-driven instead of hardcoded:

- local fixture manifest: `Liveness test/manifest.json` when present in your workspace
- scorer: `python tools/evaluate_pad_models.py --json-out output/pad_eval_report.json`
- video-frame sweep: `python tools/evaluate_pad_models.py --include-videos --sample-every 30 --json-out output/pad_eval_all_plus_silentfas_images_plus_videos.json`
- the entire `Liveness test/` folder is intentionally local-only and gitignored

Use this harness before changing the active PAD model. It reports live false-reject rate, spoof false-accept rate, per-scenario breakdowns, and average model latency. Do not replace the model based on paper quality alone.

Current combined local baseline over the still manifest plus sampled live videos (`--sample-every 30`, May 2026):

- `FaceNox(smartcampus)`: `162/183` correct, live false-reject rate `11.9%`, spoof false-accept rate `0.0%`, average PAD latency `6.86ms`; video-live false-reject rate `9.8%`, dim-webcam still false-reject rate `41.7%`
- `SilentFAS(v1se)`: `161/183` correct, live false-reject rate `11.4%`, spoof false-accept rate `28.6%`, average PAD latency `6.25ms`; default threshold is not acceptable for blocking
- `CVPR24(full_resnet50)`: `160/183` correct, live false-reject rate `13.1%`, spoof false-accept rate `0.0%`, average PAD latency `32.23ms`; dim-webcam still false-reject rate `75.0%`
- `FaceNox(native)`: `154/183` correct, live false-reject rate `15.9%`, spoof false-accept rate `14.3%`, average PAD latency `4.30ms`
- `SilentFAS(v2)`: `153/183` correct, live false-reject rate `17.0%`, spoof false-accept rate `0.0%`, average PAD latency `14.14ms`; threshold sweep on the same data suggests `0.13` can reach `94.5%` accuracy with `5.7%` live FRR and `0.0%` spoof FAR, but that is not yet validated out of sample
- `MN3(native)`: `101/183` correct, live false-reject rate `46.6%`, spoof false-accept rate `0.0%`, average PAD latency `14.47ms`
- `CVPR24(face_swin_v2_base)`: `70/183` correct, live false-reject rate `64.2%`, spoof false-accept rate `0.0%`, average PAD latency `33.34ms`

Capability probe (`--silent-fas-crop-ablation`, same in-sample data) shows the practical ceiling if thresholds are calibrated:

- `MN3(native)` at threshold `0.001408`: `98.36%` accuracy, `99.15%` balanced accuracy, `1.70%` live FRR, `0.0%` spoof FAR. This is a strong score-distribution result, but it is far from the official operating point and needs held-out spoof validation before use.
- `SilentFAS(v2)` at threshold `0.130744`: `94.54%` accuracy, `97.16%` balanced accuracy, `5.68%` live FRR, `0.0%` spoof FAR. Raw upstream crop scale `2.7` beat the tested SilentFAS crop variants when requiring zero spoof false accepts.
- `CVPR24(full_resnet50)` at threshold `0.245745`: `91.26%` accuracy, `95.45%` balanced accuracy, `9.09%` live FRR, `0.0%` spoof FAR, but with much higher latency.
- Best simple OR ensemble, using per-model spoof-max thresholds, reached `99.45%` accuracy and `0.57%` live FRR with `0.0%` spoof FAR for pairs involving `MN3(native)`. Three-model OR combinations can fit this fixture set perfectly, which is useful as an upper bound but likely overfits the small spoof set.

This keeps passive CNN PAD out of the live default until a candidate beats the local false-reject profile by a wide margin.

---

## Face Quality Gate

`FaceQualityGate` is a lightweight deterministic gate between SCRFD detection and PAD/AdaFace. It is not an enhancement step and does not try to repair bad crops. It decides whether the current detected face crop is usable enough to send into liveness and identity recognition.

The gate checks:

- original detected face bbox size and inter-eye distance
- 5-point landmark sanity, including eye separation, nose/mouth ordering, and collapsed landmark spread
- rough profile/cheek-heavy geometry through nose offset from eye midpoint
- crop cutoff at the frame edge
- Laplacian blur, luminance mean/std, black/white clipping, and histogram entropy
- low-light only fails when it is also flat/low-texture, so dark-but-detailed crops can still pass

Runtime behavior:

- good crop: continue to AdaFace, plus PAD only when explicitly enabled
- bad crop: skip/defer only this observation
- no unknown decision is emitted because of one bad crop
- the track stays alive and future face checks can still collect better evidence
- quality failures do not consume the per-track face-check budget, but cadence still prevents hammering every frame

Calibration:

```bash
python tools/calibrate_face_quality_gate.py --input "Liveness test" --every 15 --output-dir output/face_quality_calibration
```

The tool exports accepted/rejected crop examples, `face_quality_metrics.jsonl`, `face_quality_metrics.csv`, and `summary.json` with pass rates, reason counts, and optional match-all summaries. Use `--match-all --target-label South` to embed every detected crop, including quality rejects, and tune thresholds against actual AdaFace/enrollment outcomes rather than visual guesses.

Current defaults were calibrated on the real-camera `Liveness test/` `.mkv` clips using `--match-all --target-label South`, with the iPhone/Telegram clips used only as secondary sanity checks. The expanded match-all run included the May 17 far-to-close approach clips and embedded all `426` detected real-camera crops: AdaFace accepted `228` as `South`, and the selected quality settings keep `205/228` target matches with `0` wrong-label keeps while rejecting about `39.7%` of all embedded crops. The selected thresholds are `min_inter_eye_distance_px=24`, `max_nose_offset_ratio=0.58`, `blur_laplacian_reject_below=3.0`, `blur_laplacian_good_above=45.0`, and `min_quality_score_for_face_id=0.60`.

Lowering SCRFD `face.min_det_score` from `0.30` to `0.10` on the May 17 approach clips did not produce more detected crops or more South matches. Lowering `face.min_face_size` from `50` to `32` produced more detections (`305` vs `262`) but no more South matches (`144` either way), so runtime face detection thresholds stayed unchanged and the quality gate owns the crop trust decision.

`ardu cam low light.mkv` is mostly side-profile/cheek crops in the sampled frames. With the tuned gate, calibration accepts only a small minority of sampled detections and the live-like benchmark performs only `25` PAD/AdaFace/match calls after `185` quality checks, skipping `160` low-quality observations. That is expected for this clip unless future real-camera data shows those side crops should be trusted for face-ID.

---

## Face Recognition Model Registry

### Active

| Model | Notes | Docs |
|---|---|---|
| **AdaFace IR101** (ms1mv2) | Quality-adaptive; best on blurry/partial crops; 249MB | [Paper](https://arxiv.org/abs/2204.00964) · [Repo](https://github.com/mk-minchul/AdaFace) |

### Worth evaluating next

| Model | Reason to consider | Docs |
|---|---|---|
| **MagFace ResNet100** | Another strong quality-aware embedding; CVPR 2021 | [Paper](https://openaccess.thecvf.com/content/CVPR2021/html/Meng_MagFace_A_Universal_Representation_for_Face_Recognition_and_Quality_Assessment_CVPR_2021_paper.html) |
| **CVLFace (AdaFace v2)** | Newer CVL lab embeddings; same author as AdaFace | [Repo](https://github.com/mk-minchul/CVLface) |
| **OpenCV YuNet + SFace** | Lighter; cleanest license; good fallback | [Tutorial](https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html) · [Model](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) |

### Not recommended

| Model | Why not |
|---|---|
| InsightFace pretrained packs | Pretrained models are research-only license; code is fine, packs need commercial licensing for deployment |

---

## Tracker Registry

### Active

| Tracker | Notes | Docs |
|---|---|---|
| **ByteTrack** | Strong modern MOT baseline; ships with Ultralytics | [Paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/315_ECCV_2022_paper.php) |

### Worth testing in multi-person clips

| Tracker | Reason to consider | Docs |
|---|---|---|
| **BoT-SORT** | Better ID consistency across occlusions; also ships with Ultralytics | [Paper](https://arxiv.org/abs/2206.14651) |
| **OC-SORT** | Good when motion is clean and appearance is unreliable | [Paper](https://openaccess.thecvf.com/content/CVPR2023/html/Cao_Observation-Centric_SORT_Rethinking_SORT_for_Robust_Multi-Object_Tracking_CVPR_2023_paper.html) |

---

## Person Detector Registry

### Active

| Detector | Notes | Docs |
|---|---|---|
| **YOLO26s** | Current main detector; strong accuracy/speed tradeoff | [Ultralytics docs](https://docs.ultralytics.com/) |

### Licensing note

Ultralytics YOLO is AGPL-3.0. Fine for research and self-hosted campus use. It requires a commercial license for SaaS or embedded commercial product distribution.

---

## Presets

### Active presets

| ID | Stack | Purpose |
|---|---|---|
| `yolo26s-bytetrack-adaface-efficient` | YOLO26s + ByteTrack + SCRFD + AdaFace | **Default live cadence** |
| `yolo26s-bytetrack-adaface` | YOLO26s + ByteTrack + SCRFD + AdaFace | Full-cadence face/AdaFace on every frame; PAD only when explicitly enabled |
| `yolo26s-bytetrack-adaface-plus` | Same stack, loose face gates | Gate starvation diagnosis |
| `yolo26s-bytetrack-insightface` | YOLO26s + ByteTrack + SCRFD + ArcFace | Legacy recognition control |

---

## Current AI Pipeline

This section reflects the code path, not the older design notes. The main implementation is in `src/smartcampus/jobs.py`, `src/smartcampus/pipeline.py`, `src/smartcampus/liveness.py`, and the backend wrappers under `src/smartcampus/backends/`.

### Single live camera

`JobManager._run_camera_job()` opens the camera through the shared camera-profile path, then starts a background reader thread. That reader continuously reads and normalizes frames, records raw capture freshness, and overwrites the latest frame state. The AI loop waits for a newer frame index and processes only the latest available frame, so model latency can drop old frames but should not block camera capture.

For each AI frame:

1. `DoorwayPipeline.process_frame()` runs YOLO detection plus ByteTrack tracking on the original frame. Ultralytics receives `imgsz` from `model.detector_max_side`; returned boxes stay in original-frame coordinates.
2. `process_frame_with_tracks()` prepares per-track identity state and resets per-frame counters.
3. If liveness is enabled and the face backend supports AdaFace batching, `_batch_process_identities()` runs the identity path in three phases:
   - per track: skip already locked tracks, tracks over the face-check cap, or tracks inside the face-check cadence window
   - per scheduled track: SCRFD `detect_best()` on the head/upper-body crop region from the original frame
   - before PAD/AdaFace: `FaceQualityGate` checks bbox size, inter-eye distance, landmark geometry, nose offset, crop cutoff, blur, exposure, contrast, clipping, and entropy; failures defer only that observation
   - optional: when `liveness.antispoof_enabled=true`, FaceNox/MN3/CVPR PAD runs through `check_antispoof()`
   - once per frame: AdaFace `embed_detections_batch()` for scheduled candidates; PAD is disabled by default, and remains advisory when enabled unless `liveness.antispoof_blocks_identity=true`
   - per embedded candidate: embedding variance gate and enrollment-store match
4. `render_frame_with_resolved_identities()` updates doorway state, builds snapshots, draws person/face overlays, and records `detect_ms`, `face_ms`, `render_ms`, plus face-gate counters.
   - Doorway passage uses `DoorPassageCounter`, which counts scale/path evidence from person tracks rather than feet or a fixed crossing line.
   - Single-camera live runs force `doorway.passage_direction=entry`; two-camera live runs treat Camera A as entry and Camera B as exit.
   - The desktop feed overlays a compact `ENTERED --` / `ENTERED <label> x<count>` tag inside the bottom-right of the displayed video frame.

Blocking boundaries:

- Camera read is non-blocking with respect to AI because it runs in its own reader thread and uses latest-frame handoff.
- YOLO is blocking for the current AI frame. No face/PAD/identity work starts for that frame until detector/tracker output exists.
- SCRFD and `FaceQualityGate` are per-track pre-embedding gates. A quality failure does not mark the identity unknown, kill the track, or consume the face-check budget; it just skips that crop. Passive CNN PAD is off by default because the current model is noisy; opt into evaluation with `liveness.antispoof_enabled=true` and into blocking only with `liveness.antispoof_blocks_identity=true`.
- AdaFace embedding is one blocking batched call per frame for scheduled candidates. The pipeline does not wait to manufacture a larger batch.
- Rendering, snapshot writing, metrics, and enrollment-session advancement happen after identity resolution for that frame.

### Doorway passage counter

`DoorPassageCounter` remains the standalone-camera doorway event path and supplies track history for paired-camera episodes. It is tuned for the current near, wall-mounted doorway geometry where a person approaches the camera, the person bbox grows, and the track leaves the field of view through the doorway. Paired `outside_cam`/`inside_cam` roles no longer emit or count its raw heuristic events directly. The outside stream opens one pending episode after a coherent active track reaches the minimum history; identified inside doorway presence makes it provisional; only settlement produces confirmation, and a matching outside return can reject the provisional episode.

Use `tools/evaluate_passage_counter.py --suite --grid-search --no-video` before changing passage heuristics. The May 2026 local suite result was `28/28` correct with no false positives, misses, or wrong directions across the entry clip, no-entry clip, chair/no-entry clips, and mirror/reverse variants for all 27 searched configs.

### Doorway entry classifier simulation

`src/smartcampus/doorway_sim.py` and `src/smartcampus/entry_classifier.py` are the bbox-sequence classifier sandbox. The simulator assumes YOLO/ByteTrack already produced a coherent person track and can load the authored `doorway_scene_builder_v1` JSON directly. It converts the saved doorway, hall/inside zones, and both camera poses into doorway-local coordinates. The hall-facing pose uses the Arducam B0497 profile (`1920x1080`, 88 degree HFOV, native 60 FPS); the inside-facing pose uses the tuned 16MP ELP profile (`2320x1744`, 80 degree HFOV, native 30 FPS). Effective AI observation cadence is sampled mostly from 5-15 FPS, with lighter 20/25/30 FPS robustness coverage, while route duration remains physical elapsed time.

The two camera roles intentionally have different evidence contracts. A hall-facing person can pass behind the terminal before any post-threshold bbox exists, so a world-valid entry from that view is provisional evidence, not deterministic confirmation. The inside-facing camera still requires observable arrival evidence. Half-entry/retreat, walk-by, and stand/leave tracks remain not-entry. Final correctness belongs to `DoorEntryReconciler`: the hall classifier should open a pending hypothesis, and a matching inside-camera doorway arrival confirms it while an outside return rejects it.

Production-ready goalpost for this scoped classifier: on an independent realistic synthetic set, the hybrid decision policy should produce `0` false `entry` and `0` false `not_entry` decisions, decide at least `80%` of valid track spans, and keep classifier work below `1ms` per completed track on CPU-class hardware. Cases outside that band must return `unknown` and be reconciled with the inside camera or more evidence.

Current best synthetic classifier artifact: `output/entry_classifier/entry_classifier_observable100ms_hgb_fast_60k_tuned.joblib`, trained on 60k corrected synthetic tracks with `hgb_fast`, calibrated on a separate 50k corrected set, and evaluated on another 50k corrected set. The tuned hybrid policy measured `0.9895` loose binary accuracy and `0` committed-policy errors at `0.8198` decided coverage (`1991` entry, `38999` not-entry, `9010` unknown). Latency in the calibration report was `0.29432ms` feature extraction, `0.754879ms` single-track predict+policy, and `0.008228ms` batched predict+policy per track. This meets the current synthetic production-ready goalpost for the scoped classifier; unknowns remain mandatory for inside-camera reconciliation.

July 2026 LiDAR-scene recheck supersedes that artifact as production evidence. The simulator found and removed an impossible `pass_beside` route that crossed the wall. The corrected HGB artifact `output/entry_classifier/entry_classifier_lidar_corrected_v2.joblib` measured `99.36%` loose binary accuracy on a separate corrected 15k set (`77` false entries and `19` misses), so it is not safe as a direct counter. The paired episode contract instead treats every coherent outside track as pending and confirms only from inside consensus: `(entry probability >= 0.5 and visible tail >= 0.2)` or a strict stable floor-commit tail. Two untouched 20k paired seeds produced `0` false entries and `0` misses. This clears the scoped synthetic goalpost, but not final production readiness: it still needs paired real-camera replay and runtime calibration of floor projection, inside tail timing, identity handoff, and provisional settlement. The classifier remains evidence, not counting authority.

### Doorway shadow pilot

The local `config.json` enables shadow evaluation only. Dual-camera startup assigns slot A to `outside_cam` and slot B to `inside_cam`; raw paired-camera passage events do not change attendance. The outside stream opens pending episodes, the inside stream runs the same shared model/persistence/floor-consensus function as the synthetic benchmark every five processed track observations, and the shared reconciler records pending/provisional/confirmed/rejected state. Provisional events currently settle after 10 seconds. Live job payloads expose the latest details as `entry_shadow_confirmation` without making the classifier a counting authority.

Pilot inference uses `data/models/entry_classifier_lidar_corrected_v2.onnx` with CPU ONNX Runtime. The ONNX export is about 201 KB and matched the sklearn HGB probabilities within `9.4e-8` across 5k samples with zero label disagreements. Local end-to-end feature extraction, ONNX inference, and confirmation policy measured about `0.49ms` per evaluation. At the five-observation interval and expected 5-15 processed FPS, this is negligible beside YOLO/SCRFD/AdaFace.

Sync code, scene calibration, and the local model asset to Jetson with:

```powershell
powershell -ExecutionPolicy Bypass -File tools\jetson.ps1 plan -WithDataModels
powershell -ExecutionPolicy Bypass -File tools\jetson.ps1 sync -WithDataModels
```

For honest paired replay, start both recordings together, include one visible synchronization gesture, and keep each pair to one labeled doorway episode. Capture direct entry, left/right entry, pause then entry, walk-by near/far, approach then retreat, half-entry retreat, and stand then leave. Evaluate each synchronized pair on the laptop with:

```powershell
python tools/evaluate_paired_entry_videos.py `
  --outside "path\outside.mp4" `
  --inside "path\inside.mp4" `
  --expected entry `
  --scene configs\doorway_scene.json `
  --model output\entry_classifier\entry_classifier_lidar_corrected_v2.joblib `
  --output output\entry_classifier\paired_real_entry_001.json
```

The pilot gate remains zero false confirmations and zero missed observable entries across at least 200-500 labeled paired episodes. Unknown/incomplete evidence must remain unresolved rather than being converted into attendance.

Rerun the full sandbox benchmark with:

```bash
python tools/simulate_doorway_passage.py --count 60000 --seed 801 --output-dir output/entry_classifier_dataset_observable100ms_60k
python tools/train_entry_classifier.py --samples output/entry_classifier_dataset_observable100ms_60k/samples.jsonl --model-family hgb_fast --fit-all-for-artifact --seed 821 --model-path output/entry_classifier/entry_classifier_observable100ms_hgb_fast_60k.joblib --report-path output/entry_classifier/report_observable100ms_hgb_fast_60k.json
python tools/simulate_doorway_passage.py --count 50000 --seed 803 --output-dir output/entry_classifier_cal_observable100ms_50k
python tools/simulate_doorway_passage.py --count 50000 --seed 807 --output-dir output/entry_classifier_eval_observable100ms_50k
python tools/tune_entry_classifier_policy.py --model output/entry_classifier/entry_classifier_observable100ms_hgb_fast_60k.joblib --calibration-samples output/entry_classifier_cal_observable100ms_50k/samples.jsonl --eval-samples output/entry_classifier_eval_observable100ms_50k/samples.jsonl --report output/entry_classifier/policy_tune_observable100ms_hgb_fast_60k_cal50k_eval50k.json --updated-model output/entry_classifier/entry_classifier_observable100ms_hgb_fast_60k_tuned.joblib --holdout-fraction 1 --max-errors 0 --latency-samples 128 --entry-thresholds 0.975,0.978,0.98,0.982,0.985,0.988,0.99,0.992,0.995,0.997,0.998,0.999 --not-entry-thresholds 0.001,0.003,0.005,0.008,0.01,0.012,0.015,0.02,0.025,0.03,0.035,0.04,0.045,0.05 --min-visible-ratios 0.05,0.10,0.20 --entry-floor-margins -2.20,-2.00,-1.80,-1.60,-1.40,-1.20,-1.00,-0.80 --not-entry-visible-ratios 0.93,0.95,0.97 --not-entry-tail-areas 0.02,0.03,0.05 --not-entry-peak-retentions 0.70,0.75,0.85
python tools/evaluate_entry_classifier.py --model output/entry_classifier/entry_classifier_observable100ms_hgb_fast_60k_tuned.joblib --samples output/entry_classifier_eval_observable100ms_50k/samples.jsonl --report output/entry_classifier/eval_observable100ms_hgb_fast_60k_tuned_on_50k.json
```

### Dual live camera

`JobManager._run_camera_job_pair()` is the exactly-two-camera path. Each physical camera has a reader thread; if both slots select the same camera index, one capture is shared and fanned out to both slots. The scheduler waits only a short FPS-derived/adaptive window for a second ready slot, then sends one or two frames through `UltralyticsBatchedByteTracker.track_frames()`.

After shared YOLO, each ready slot gets a downstream worker. Those workers keep separate ByteTrack stream indices, identity state, liveness state, doorway state, metrics, and output frames. When both streams came from the same YOLO batch and both use the batched AdaFace path, the workers meet at a barrier and share one cross-stream `embed_detections_batch()` call for all scheduled candidates from that synchronized batch. SCRFD/quality prep still happens inside each slot worker, and optional PAD prep does too when enabled; only the final AdaFace embedding call is shared across streams.

Blocking boundaries:

- Camera A and Camera B capture do not block each other.
- The detector scheduler may wait up to the bounded pairing window before YOLO, but it does not lockstep the streams.
- YOLO detection is shared and blocking for the ready batch.
- Post-YOLO face/PAD/render work runs per slot in downstream workers, so slow downstream work in one slot does not stop capture or detector scheduling for the other slot once that slot is no longer marked busy.
- Cross-stream AdaFace batching only happens for candidates from the same already-synchronized YOLO batch; there is no extra post-YOLO wait just to create a face-ID batch.

### Video and browser-preview sources

Video jobs still use `DoorwayPipeline.process_source()`, which is a simple read -> process -> write loop. That path is intentionally blocking end to end because offline video review values deterministic output and can persist `output/frames.jsonl`.

Browser-preview ingest uses a bounded queue of size 2. `push_preview_frame()` drops the oldest queued frame when full, then the preview job processes frames serially through the same `DoorwayPipeline.process_frame()` path. This keeps browser uploads from growing unbounded but the AI loop itself is still serial.

### Metrics to use when diagnosing bottlenecks

- `capture_*` metrics: raw camera delivery/freshness from reader threads.
- `ai_input_*` metrics: frames that reached AI after latest-frame overwrite/backpressure.
- `detect_ms`: YOLO plus tracking.
- `face_ms`: face gating, SCRFD, quality, optional PAD, AdaFace, variance, and identity match.
- `render_ms`: drawing, doorway update, and snapshot construction.
- `other_ms`: timed frame remainder outside the three explicit buckets.
- `locked_skip_tracks`, `cadence_skip_tracks`, `face_detect_runs`, `quality_runs`, `quality_skips`, `antispoof_runs`, `embed_runs`, and `match_runs`: use these before guessing whether the face path actually ran.
- `dual_batch_size`, `dual_adaptive_batch_wait_ms`, and `cross_stream_faceid_candidates`: use these to tell whether paired-camera batching and cross-stream AdaFace batching are actually active.

---

## Dual-Camera Runtime

The desktop harness is intentionally scoped to **two** live camera slots. When both `Camera A` and `Camera B` are active, the runtime path is:

- independent per-camera capture readers so a slow camera does not block the other stream
- opportunistic shared YOLO micro-batches when fresh frames from both cameras line up
- per-camera downstream workers after YOLO, so slow face/draw work on one stream does not block the next detector cycle for the other stream
- separate ByteTrack state per stream
- separate face/PAD/identity/doorway state per stream

Current benchmark takeaways:

- `tools/benchmark_dual_stream.py`: on same-shape OBS `1080p + 1080p` pairs, shared batched detection roughly doubles full-pipeline dual-stream throughput versus two separate parallel pipelines
- `tools/benchmark_synthetic_cameras.py`: with fake `30 FPS + 10 FPS` cameras, the old lockstep scheduler processed both at about `10 FPS`; the async micro-batch scheduler kept the fast stream near `30 FPS` while the slow stream stayed near its real `10 FPS`
  - The harness can also add per-stream downstream delay; with an artificial `80 ms` slow-stream downstream delay, per-slot downstream workers still kept the fast stream near `30 FPS`.
- vertically stacked frames can be close on throughput, but they do not beat batched detection cleanly enough to justify coupling both streams into one fake canvas
- on mixed-shape pairs, stacked frames can look faster partly because they yield slightly fewer person detections/tracks, so **do not** treat stacking as the default architecture without validating track yield and identity behavior

For now, the runtime direction is:

- **yes** to async capture plus opportunistic shared batched detection for two-camera runs
- **no** to stacked/tiled-frame runtime as the default path
- **no** to lockstep camera reads, because mixed-FPS or jittery cameras can throttle each other

---

## Project Layout

```text
src/smartcampus/
  desktop.py             - PySide6 desktop harness (primary)
  runtime.py             - shared app layer (desktop + server)
  pipeline.py            - frame loop, drawing, snapshot builder
  adaptive_exposure.py   - asynchronous face/person-priority UVC brightness control (legacy module name)
  camera_controls.py     - V4L2/DirectShow camera control discovery and writes
  camera_denoise.py      - profile-scoped detector-input denoise
  liveness.py            - PAD gate: AntiSpoofModel (ONNX) + EmbeddingVarianceGate
  passage_counter.py     - scale/path based doorway passage counter
  entry_classifier.py    - bbox-sequence classifier and portable ONNX inference
  entry_reconciler.py    - paired-camera pending/provisional/confirmed policy
  guest_memory.py        - short-term pseudonymous identity memory
  identity.py            - enrollment store + cosine matching
  jobs.py                - enrollment sessions, benchmark jobs, UI data
  config.py              - AppConfig, FaceConfig, LivenessConfig, etc.
  types.py               - TrackSnapshot, IdentityState, DoorEvent, etc.
  presets.py             - preset catalog
  pose.py                - pose estimation for guided enrollment
  cli.py                 - CLI entrypoint
  server.py              - FastAPI surface (frozen; debug only)
  backends/
    adaface_embedder.py      - SCRFD + AdaFace IR101; detect_best() -> embed_detection()
    insightface_embedder.py  - InsightFace ArcFace (legacy)
    opencv_sface_embedder.py - YuNet + SFace (available but not active preset)
    ultralytics_batched.py   - shared YOLO + per-stream ByteTrack for paired camera runs
    ultralytics_tracker.py   - YOLO + ByteTrack/BoT-SORT
    factory.py               - backend factory

data/models/
  adaface_ir101_ms1mv2.pt - AdaFace weights (auto-downloaded on first run)
  antispoof.onnx          - FaceNox anti-spoof float model (auto-downloaded)
  entry_classifier_lidar_corrected_v2.onnx - portable doorway shadow classifier

tools/
  export_antispoof_mn3.py    - export kprokofi PyTorch weights -> ONNX
  export_antispoof_cvpr24.py - export official CVPR24 full_resnet50 -> ONNX
  evaluate_pad_models.py     - local manifest-driven PAD benchmark across FaceNox/MN3/CVPR24 runners
  benchmark_yolo_only.py     - raw Ultralytics predict/track isolation harness
  benchmark_full_pipeline.py - live-like whole-pipeline harness (benchmark with persist_video off first)
  benchmark_dual_stream.py   - dual-camera strategy harness (separate vs batched vs stacked shared detection)
  benchmark_synthetic_cameras.py - hardware-free fake-camera scheduler harness
  benchmark_dual_scheduler_sim.py - fast scheduler simulation for random-FPS paired cameras
  benchmark_adaface_batch.py - isolated AdaFace face-ID sequential-vs-batched embedding harness
  benchmark_cross_stream_faceid.py - split-stream vs shared cross-stream AdaFace face-ID batching harness
  jetson_bringup_check.py - one-command Jetson smoke/camera/benchmark report runner
  jetson_smoke_test.py      - Jetson/ARM64 environment readiness report before heavy benchmarks
  calibrate_face_quality_gate.py - export quality-gate crop metrics/reason folders for threshold tuning
  test_antispoof.py          - debug harness: run exact crop/preprocess/infer on a saved frame

web/         - hosted phone enrollment and Convex/R2 backend; its old debug console is secondary
student-app/ - experimental Expo enrollment client, not the production operator surface
docs/        - Jetson runbook plus design/history notes with explicit status headers
dev.ps1      - Windows developer front door for doctor/desktop/test/web/Jetson work
```

Jetson pilot preparation lives in [`docs/jetson.md`](docs/jetson.md). Use it for Orin Nano Super bring-up or Xavier NX compatibility work; it keeps edge changes scoped to portability and benchmark evidence.

Documentation roles are intentionally narrow: this README is the pipeline and benchmark ledger, `camera.md` is the camera-selection and calibration ledger, and `docs/jetson.md` is the active edge runbook. The guest-memory documents under `docs/` preserve design rationale and now identify which parts are implemented versus still requiring field validation.

---

## Quick Start

For the complete laptop/Jetson workflow and a map of which document owns each concern, see [`docs/development.md`](docs/development.md).

**Install**

```bash
pip install -e ".[prototype,desktop]"
```

The main AdaFace backend imports PyTorch. On normal desktop Python installs, Ultralytics brings a compatible PyTorch dependency; on Jetson, do not replace NVIDIA's platform wheel with a generic PyPI wheel. Follow [`docs/jetson.md`](docs/jetson.md) for the board-specific environment.

**Launch the desktop app**

```powershell
.\dev.ps1 desktop
```

On Windows, `dev.ps1 desktop` and `start-desktop.bat` are repo-pinned launchers that always use `.venv`. An editable install also provides `smartcampus-desktop`, which can be run from any directory. Configuration-owned model, tracker, doorway, and PAD paths resolve relative to the selected config file rather than the shell's current directory.

On first run, AdaFace weights download automatically (~249MB). If passive CNN PAD is explicitly enabled and `data/models/antispoof.onnx` is missing, the app downloads the float FaceNox MiniFASNetV2-SE release automatically.

**Guided enrollment**

Use the desktop Enrollment panel, select the identity, click Start, and follow the pose prompts. Pose-verified embeddings are stored per backend.

**CLI enrollment from a folder**

```bash
python -m smartcampus.cli enroll --input sample_enrollment/ --output data/enrolled_faces.json
```

Folder format:

```text
sample_enrollment/
  alice/
    1.jpg
    2.jpg
  bob/
    1.jpg
```

**CLI run on a video**

```bash
python -m smartcampus.cli run \
  --source path/to/video.mp4 \
  --config config.example.json \
  --enrollment data/enrolled_faces.json \
  --output-video output/annotated.mp4 \
  --events output/events.jsonl
```

**CLI run on a webcam**

```bash
python -m smartcampus.cli run --source 0 --config config.example.json --enrollment data/enrolled_faces.json
```

---

## Config Reference

Key settings in `config.example.json`:

```json
{
  "face": {
    "match_threshold": 0.62,
    "match_margin": 0.08,
    "min_face_size": 50,
    "min_track_face_hits": 3,
    "face_check_interval": 3
  },
  "liveness": {
    "enabled": true,
    "antispoof_enabled": false,
    "antispoof_threshold": 0.55,
    "antispoof_blocks_identity": false,
    "antispoof_bbox_expand": 1.5,
    "antispoof_providers": ["CPUExecutionProvider"],
    "antispoof_smoothing_window": 5,
    "antispoof_debug": false,
    "variance_enabled": true,
    "variance_window": 10,
    "variance_spoof_threshold": 0.003
  }
}
```

`src/smartcampus/config.py` is the default source of truth. `config.example.json` is tested against those defaults for all non-hardware sections; `config.json` is the calibrated laptop deployment and `.codex/jetson_runtime_config.json` is the generated, ignored Jetson deployment. Do not copy deployment-specific thresholds back into the example by hand.

To run a passive CNN PAD benchmark/telemetry pass, opt in explicitly:

```json
{
  "liveness": {
    "antispoof_enabled": true,
    "antispoof_blocks_identity": false
  }
}
```

To disable liveness checking entirely:

```json
{
  "liveness": {
    "enabled": false
  }
}
```

Camera orientation is configured per named camera profile. `flip_vertical` handles upside-down mounted modules, and `flip_horizontal` mirrors operator-facing cameras. The local `config.json` maps only `Integrated Camera` to `integrated_camera_mirrored`; USB camera profiles keep `flip_horizontal: false`.

The desktop `CAMERA` tab discovers controls exposed by Linux V4L2 devices and Windows DirectShow cameras, applies changes live when the driver permits it, and saves values into the selected camera's matched profile. Virtual cameras may expose only SmartCampus software controls. The Jetson B0497 starts in `Manual Mode (1)` with `Exposure Time Absolute=100` and Backlight Compensation `0`; exposure stays fixed, while face-priority auto gain meters the empty scene continuously and gives SCRFD faces or YOLO head regions priority. One-step gain correction uses `next = current * (target / measured) ^ exposure_response_power`; `tools/calibrate_camera_gain.py` fits that power and live gain bounds. Writes are asynchronous at up to 10 Hz and the controller waits `60 ms` after each write so stale frames cannot drive another correction. Firmware auto/ultra-low-light switching remains disabled.

Desktop preset selection must preserve deployment-specific `model.yolo_model` and `model.face_det_size` from the runtime config. On Jetson, allowing the generic preset to replace `yolo26s.engine`/`320x320` with `yolo26s.pt`/`640x640` regressed empty-scene live detection from about `42-49ms` to `111-123ms` and made face-bearing runs collapse further. Presets still select the model family and policy; the runtime config owns the optimized artifact and calibrated input size.

---

## What to Measure

Model changes should be evaluated against:

- ID precision
- false known matches
- unknown rate
- usable face samples per crossing
- time to first confident match
- liveness false positives
- throughput and latency

Do not rank pipelines by a single synthetic score.

---

## Validated Tuning Notes

Recent harness work established a few durable rules:

- Keep the default live preset at `yolo26s-bytetrack-adaface-efficient` with `face_check_interval=3`.
  - Cadence is measured in processed AI observations, not raw camera frame IDs, so a 60 FPS camera feeding a 10-20 FPS Jetson pipeline does not accidentally run face recognition on every inference.
  - On the live-like full-pipeline sweep this beat `face_check_interval=2` by about `4.5%` on average across `7` clips, with low-teens gains on harder clips.
  - `face_check_interval=4` was slightly faster again, but `3` kept more face-check opportunities for the same stack.
- Keep `model.detector_max_side=800` as the current live default for the Arducam-tuned stack.
  - The previous `640` default remains a useful fallback if a deployment is compute-bound, but raw Arducam low-light PNG sweeps showed `800` reduced YOLO box jitter once denoise was active.
  - A July 15, 2026 Orin full-pipeline sweep on `arducam front.mkv` and `ardu cam low light.mkv` measured only a `5-6%` throughput gain at `640` versus `800` (`12.47 vs 11.73 FPS` and `10.10 vs 9.57 FPS`), while detector time improved by about `5-6 ms`. Every cap kept one person track, but the runs produced no usable face samples, so this did not prove equal face opportunity or bbox stability and the default remains `800`.
  - Forcing the real 16MP live camera path up to `2048` was much slower, roughly dropping single-stream live throughput from the low-`20s FPS` range into the low-`teens`.
- Keep the live YOLO detector input permissive (`model.person_confidence=0.10`) and control new track creation through `configs/bytetrack_live.yaml`.
  - On `Liveness test/ardu cam low light.mkv`, the explicit `predict -> BYTETracker.update` path with `track_low_thresh=0.10` and `new_track_thresh=0.35` kept the real person present across `1200` frames and stayed at max `3` tracked person boxes.
  - Raising the detector input threshold to `0.40` reduced duplicate boxes in isolation but starved ByteTrack during weak frames, making short track dropouts more likely.
  - On `Liveness test/arducam front.mkv`, YOLO/ByteTrack produced same-person nested or hand-fragment person tracks in `39/360` frames at the live default; the pipeline post-tracker duplicate filter reduced that to `0/360` while keeping average live-like throughput at `41.26 FPS` (`24.24 ms`, `average_tracks=0.997`). Do not solve this by raising detector confidence alone.
  - `tools/tune_bytetrack_thresholds.py` is the confidence/ByteTrack grid harness. The May 2026 `arducam front.mkv` sweep favored keeping `track_high_thresh=0.35` and `track_low_thresh=0.10` while raising `new_track_thresh` from `0.35` to `0.50`: kept multi-track frames dropped `2 -> 1`, raw multi-track frames `58 -> 42`, guest-after-known frames `7 -> 2`, and missing-known-after-lock frames `12 -> 9`. A 500-frame sanity pass on `ardu cam low light.mkv` reduced kept multi-track frames `292 -> 273`, while `phone_indoor_fullbody_walk.MOV` kept `1.0000` known retention.
- For dual-stream detector work, prefer async per-camera readers with opportunistic true batched inference, and treat stacked/tiled frames as a secondary experiment rather than the default plan.
  - `tools/benchmark_dual_stream.py` compares serial separate calls, true batched `predict`, vertically stacked frames, and a detector-only `separate_parallel` baseline that mirrors two runtime threads.
  - On the measured 1080p OBS pairs, batched `predict` stayed fastest, `separate_parallel` was materially slower, and stacked landed close to batch but with slightly lower person-box yield on the mixed-shape pair.
  - July 2026 Orin Nano Super vs RTX 4060 laptop, both using `yolo26s.pt`, `detector_max_side=800`, and 120-frame fixture runs: Jetson YOLO-only track measured `19.7-20.4 FPS` vs laptop `78.9-83.6 FPS`; Jetson full live-like pipeline measured `13.8-16.3 FPS` vs laptop `45.4-51.0 FPS`. Jetson dual detector-only true batch reached `29.4` stream-FPS equivalent vs separate `19.7`; laptop true batch reached `148.1` vs separate `62.3`.
  - Jetson detector acceleration uses target-built dynamic FP16 TensorRT engines. The original `yolo26s.engine` build took about `18m`; with 90-frame fixtures it improved YOLO-only tracking from `18.3-19.0 FPS` to `22.1-26.2 FPS`, full live-like throughput from `13.8-16.3 FPS` to `14.7-17.6 FPS`, and dual detector-only true batch from about `14.7` to `17.5` pair-FPS. PyTorch `half=True` was slightly slower and noisy on this board.
  - The pilot Jetson now uses `yolo26n.engine`. Against `yolo26s.engine` on identical July 2026 runs, `n` improved YOLO-only tracking by about `24-27%` on the indoor/backlit fixtures and full live-like throughput from `14.04/17.00` to `16.92/19.79 FPS`. Three real Arducam clips retained or increased post-suppression person observations; the noisy low-light clip dropped duplicate tracks from `1.78` to `0.99` per frame. Dual detector true batch improved from `16.87` to `18.20` pair-FPS and stacked inference from `18.54` to `21.35` pair-FPS.
  - Jetson SCRFD should use the ignored local runtime config from `tools/jetson_prepare_yolo_engine.py --write-config --face-det-size 320`, not the portable laptop default. With `yolo26s.engine` and `face_det_size=[320,320]`, 120-frame full-pipeline fixtures measured `17.37 FPS` indoor and `18.24 FPS` backlit; `640x640` was slower without better yield on the tested clips.
  - The same Jetson run showed independent-process stress is the wrong scaling model: `tools/benchmark_concurrent_videos.py --concurrency 10 --benchmark yolo --mode track` succeeded only `2/10` workers because separate CUDA processes ran out of memory, while the laptop completed `10/10` at `25.1` aggregate wall FPS. Prefer one shared detector/scheduler process on Jetson, not many independent worker processes.
  - A July 15 clock-policy A/B found CPU pinning ineffective, GPU pinning useful, and GPU+EMC pinning equivalent to full `jetson_clocks` while retaining CPU DVFS/idle. Across four 180-frame clips, dynamic `18.83/12.17/27.48/22.68 FPS` became `24.44/18.57/39.88/34.01 FPS`; peak measured module input was about `10.1W` and peak temperature `56.8C` during the full-clock load. Install `tools/install_jetson_performance_profile.sh` once; the desktop then leases GPU+EMC on launch and restores prior values on exit without replacing `nvfancontrol`.
  - A real 1080p60 B0497 run confirmed the policy on the native camera path: 25W dynamic delivered `21.95 FPS`; 25W plus the reversible GPU+EMC lease delivered `30.05 FPS` at `9.76W` peak and `52.7C`. MAXN Super delivered `35.70 FPS` at `10.58W`/`55.2C`, but remains a soak-test candidate rather than the 24/7 default.
  - The generated Jetson config uses cached FP32 ONNX Runtime TensorRT for SCRFD with CUDA/CPU fallbacks. It reduced a 90-frame low-light detector median from `17.79ms` to `12.00ms` with identical yield/confidence, and raised the GPU+EMC full-pipeline clips to `25.87/20.21/41.11/35.52 FPS` with identical behavioral counters. Run `tools/warm_face_detector_cache.py` once and invalidate the local cache after model/runtime/TensorRT/hardware changes.
  - `tools/benchmark_synthetic_cameras.py` compares old lockstep batching against the live async micro-batch scheduler without real cameras, including optional per-stream downstream delay; use it when hardware is unplugged or second-camera specs are still assumed.
  - `tools/benchmark_dual_scheduler_sim.py` is the fast random-FPS or fixed-per-camera scheduler simulator. For `25-30 FPS` cameras with jitter, adaptive wait kept a high two-frame batch ratio (`0.904`) while slightly improving processed FPS and p95/max latency versus fixed wait; for wider `20-40 FPS` jitter, fixed wait maximizes batch ratio while adaptive wait trades some batching for lower tail latency.
  - For the Arducam/ELP question, fixed-FPS simulation with Arducam `60 FPS` plus ELP `30 FPS` beat capping both to `30 FPS`: adaptive wait processed about `40.1/30.0 FPS` at `2 ms` jitter versus `29.8/29.8 FPS` capped. The synthetic YOLO harness showed the same direction with actual `yolo26s.pt` inference: `34.3/29.8 FPS` for `60/30` versus `29.7/29.8 FPS` for `30/30`; do not cap the faster camera just to improve batch symmetry.
- AdaFace face-ID embedding is already batched inside a frame after SCRFD schedules candidates. Passive CNN PAD is disabled by default; when enabled, PAD results are advisory and do not filter out spoof/uncertain candidates unless `liveness.antispoof_blocks_identity=true`.
  - `tools/benchmark_adaface_batch.py` isolates the embedding step using aligned crops from local `Liveness test/` fixtures.
  - On the current CUDA setup, sequential vs batched AdaFace IR101 embedding was roughly `1.9x` faster at batch size `2`, `4.1x` faster at batch size `4`, and `8.0x` faster at batch size `8`; batch size `1` is basically neutral.
  - On Orin Nano Super, AdaFace IR101 is much slower in absolute terms but still benefits from batching: batch size `1/2/4/8` took about `63.9/64.2/64.8/75.8 ms` per batched call (`64.0/32.1/16.2/9.5 ms` per face). The RTX 4060 laptop measured about `17.5/17.9/17.0/18.0 ms` per batched call (`17.5/8.9/4.3/2.3 ms` per face).
  - Practical implication: batching is good when multiple candidates are ready together, but there is no reason to delay a single face just to manufacture a batch in the live path.
- Cross-stream AdaFace batching is now used by the dual-camera live scheduler when both streams came from the same YOLO batch and have pending face-ID candidates.
  - Paired pipelines share one locked SCRFD detector session and one locked AdaFace IR101 embedding network. This avoids duplicate TensorRT/PyTorch GPU state while preserving same-batch cross-stream embeddings; face preparation is serialized because the shared ONNX Runtime session is not treated as thread-safe.
  - A July 2026 Orin Nano Super production-path run fanning the attached 16MP ELP into both slots sustained `11.2-11.3 FPS` per stream at `2320x1744`, with about `3.77 GB` memory still available. The doorway ONNX classifier measured `0.0377 ms` median and `0.0405 ms` p95 on CPU, so it is not a meaningful pipeline cost. Physical dual-camera validation remains pending because only the ELP enumerated during that run; the Arducam was not connected.
  - A July 17 physical 16MP ELP + Arducam run exposed duplicate per-pipeline SCRFD TensorRT sessions: the second context exhausted unified memory and triggered `NvMap`/CUDA OOM followed by a PyTorch allocator assertion. Both camera pipelines now share one locked SCRFD session as well as the AdaFace model. The actual paired path then held both streams running at about `9.0` and `9.4 FPS`, batch size `2`, with a `2.78 GB` minimum available-memory reserve and no provider fallback during the 15-second acceptance window.
  - `tools/benchmark_cross_stream_faceid.py --synthetic-faceid` simulates synchronized Camera A/B face-ID candidates from real aligned liveness crops.
  - Current split-stream face-ID calls versus one shared cross-stream call measured about `2.0x` faster for `1+1` candidates, `2.1x` for `2+2`, and `1.8x` for `4+4`.
  - The real paired-video harness can use the same clip twice to simulate synchronized dual-camera candidates; `phone_indoor_fullbody_walk.MOV` as A+B produced `2.0` live candidates/pair, reduced face-ID from `45.6 ms` split-stream to `19.6 ms` shared, and reduced the measured detect+SCRFD/PAD+face-ID path from `111.2 ms` to `85.2 ms`.
  - Keep the production path limited to candidates from the same already-synchronized YOLO batch, then split identity/doorway state updates back per stream.
- FaceNox PAD should stay on CPU when enabled unless a fresh benchmark proves otherwise.
  - `tools/benchmark_adaface_batch.py --pad-providers CPUExecutionProvider` showed stable PAD model-step batching, while the CUDA PAD path had severe repeated-small-call spikes.
  - In full-pipeline live-like benches with debug off, CPU PAD improved `phone_backlit_close_walk.MOV` from `28.6 FPS` to `33.3 FPS` and `phone_indoor_fullbody_walk.MOV` from `66.5 FPS` to `80.2 FPS`.
- The tuned 16MP Windows camera profile now prefers `2320x1744` first, then falls back through `2048x1536 -> 1600x1200 -> 1280x960 -> 1920x1080 -> 1280x720`.
  - Keep that ordering in repo examples/docs unless a new `tools/camera_diagnostics.py` or desktop retest proves a better `MJPG @ 30 FPS` mode.
- Arducam B0497 1080p60 should use the explicit DirectShow callback path for `YUY2`, not OpenCV's `VideoCapture.read()` DSHOW path.
  - `tools/camera_diagnostics.py --camera 1 --preview-frames 300 --warmup-frames 20 --log-every 0` measured the callback path at about `16.66 ms` average, `18.45 ms` p95, and `60.03 delivered FPS`; the OpenCV DSHOW path previously showed about `21.36 ms` average with `43.85 ms` p95 stalls.
- Arducam B0497 low-light mode needs profile-scoped denoise for YOLO box stability.
  - Raw PNG sweeps from `Arducam Noise/` found the current ceiling at `detector_max_side=800`, temporal IIR `alpha=0.15`, and display-only `track_bbox_smoothing_beta=0.45`.
  - YOLO-only box jitter improved from raw `5/44` missed detections, `130.9 px` center acceleration, `283.2 px` width/height acceleration, and `25.4%` area step to `0/44`, `18.8 px`, `33.3 px`, and `3.6%`; denoise feeds only YOLO/ByteTrack, and the smoother is draw-only, so doorway, face crops, identity, PAD, snapshots, and rendering still use raw unsmeared frames.
  - The denoise trigger uses a cheap `160x90` dark-chroma probe plus `320x180` confirmation for borderline frames. It activated on both raw noisy captures and stayed off on `phone_indoor_fullbody_walk.MOV`, `phone_backlit_close_walk.MOV`, `arducam front.mkv`, and `2026-05-17 01-41-54.mkv`.
  - Measured cost on the raw noisy capture was about `4.5 ms/frame` while active; normal non-triggering samples stayed around `1.6-3.8 ms/frame` for trigger probing only. A faster uint8 temporal blend was rejected because it missed one YOLO detection on the raw clip.
- Native live camera jobs should separate capture freshness from AI input cadence.
  - Single-camera and dual-camera native runs use background readers with latest-frame handoff, so slow detection/face work drops old frames instead of blocking camera reads.
  - The regression test `tests/test_jobs.py::test_single_camera_job_uses_latest_frame_reader` simulates a fast camera with slow AI and verifies capture counts advance beyond processed AI frames.
  - `tools/benchmark_full_pipeline.py --output output/full_pipeline_benchmark_ai_probe.json` measured the then-current live-like AdaFace stack at `61.9 FPS` on `phone_indoor_fullbody_walk.MOV` and `44.7 FPS` on the harder `phone_backlit_close_walk.MOV`; the harder clip is face path work, not capture starvation.
- Desktop diagnostics intentionally use rolling windows instead of single-frame instant rates.
  - `RECENT` is about `2s`, `AVG` is about `10s`, and the separate trend row keeps about `30s` of min/max context.
  - Live `AI Used FPS` is every frame actually selected for AI processing after latest-frame overwrite/backpressure, while `AI Unique FPS` excludes repeated/duplicate handoffs; equal values mean the AI handoff is not duplicating frames.
  - `Process Cap FPS` is latency-derived processed-frame capacity rather than camera-delivered FPS or summed dual-stream FPS. It includes frame copies, detector-only denoise, inference, identity/render work, exposure observation, and stage-frame publication.
  - `tools/benchmark_live_camera.py` waits through model startup, then reports both observed processed FPS and the stage-derived capacity so scheduler overhead cannot masquerade as model latency.
  - Multi-camera diagnostics default to `All streams`: capture/driver/AI FPS are summed across active streams, while latency and work-split rows use the worst focused-stream value so one slow camera is not hidden. Focus Camera A/B only for enrollment and per-stream drilldown.
  - During live AI runs, `Processed FPS` is the cadence of frames that actually reached the pipeline; use preview `Fresh FPS` to validate raw camera delivery before AI backpressure.
  - Use preview `Fresh FPS` to judge actual camera cadence; a low `Fresh FPS` with high duplicate percentage means the capture feed is repeating frames even when the driver advertises `30 FPS`.
  - `tools/benchmark_preview_display.py --reuse-frame` isolates the desktop preview display surface from camera/driver behavior; use it before blaming Qt paint, resize, or diagnostics updates for a preview FPS gap.
  - Preview Display Cap `Auto` is fresh-frame-driven rather than an artificial FPS throttle; choose an explicit cap when you want to limit UI work.
  - Desktop preview fans out one reader when both slots select the same camera index, so duplicate selection should no longer split one physical camera's frames between two preview workers.
- Treat motion-specific blur as an offline calibration topic, not a live hard gate.
  - `tools/calibrate_face_quality_gate.py` exports accepted/rejected crops and metrics from real clips for threshold tuning.
  - The current evidence was not clean enough to justify a new always-on runtime motion-blur gate beyond the existing generic blur gate.

---

## Phone Enrollment Demo

The active demo path is: desktop Python app for camera/pipeline testing, hosted Vercel phone web app for guided student capture, Convex for session state, and R2 for frame blobs. When the desktop app starts with the Convex worker env configured, it now auto-pulls uploaded phone sessions into the same local enrollment registry used by the desktop camera run.

For the hosted Vercel flow, set frontend env:

```bash
VITE_CONVEX_URL=https://YOUR_DEPLOYMENT.convex.cloud
VITE_ENROLLMENT_STORAGE=convex-r2
```

Set Convex env for R2 and worker status updates:

```bash
cd web
pnpm convex env set R2_ACCOUNT_ID ...
pnpm convex env set R2_BUCKET ...
pnpm convex env set R2_ACCESS_KEY_ID ...
pnpm convex env set R2_SECRET_ACCESS_KEY ...
pnpm convex env set MODEL_WORKER_TOKEN ...
pnpm convex deploy
```

Set the same Convex worker env on the laptop before launching the desktop app:

```bash
$env:CONVEX_URL="https://YOUR_DEPLOYMENT.convex.cloud"
$env:MODEL_WORKER_TOKEN="same-token-as-convex"
python -m smartcampus.desktop
```

Open the hosted Vercel `/student` route on the phone, enter the student name/ID, and complete the guided capture. The capture plan is one frontal frame, three-quarter left, hard left, three-quarter right, hard right, and chin-up; hard side poses are intentionally stricter than three-quarter poses and allow more landmark jitter while keeping the same auto-capture hold time as the other poses. `/student2` is the alternate nose-dot matching UX for the same capture/upload flow. Browser guidance gives distance/framing priority over turn prompts and uses a pose-aware distance band so same-distance side/tilt poses do not falsely ask the user to move closer or back. The flow intentionally skips tilt-down and distance/depth captures because local AdaFace ablations favored the symmetric side-angle plus tilt-up gallery with one backend template embedding. The desktop app's background sync downloads the frames, runs the same local quality/AdaFace enrollment code, saves `data/runtime/enrollment_registry.json`, and updates Convex to `completed` or `failed`. Hosted face processing pauses while a live camera job is active so it cannot allocate a second SCRFD/AdaFace stack or steal Jetson throughput. Network/R2 timeouts leave the already-uploaded session retryable; deterministic image/quality failures remain failed. Cloud identity deletion writes a tombstone so another machine cannot republish a stale local copy.

If you want the same sync without the UI open, the manual fallback still exists:

```bash
python tools/process_convex_enrollments.py
```

New camera runs reload the registry before starting, so the Python app can identify the newly enrolled person as soon as the hosted session finishes processing.

For local LAN-only testing, run the FastAPI path instead:

```bash
python -m uvicorn smartcampus.server:app --reload --port 8000
```

Start frontend:

```bash
cd web
pnpm install
pnpm dev
```
